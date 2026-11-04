"""Tmax: the RL training rollouts of allenai/tmax-9b (500 steps, 128,000 attempts) on the TMax-15K tasks.

Layout that ``fetch`` writes and ``scan`` reads::

    DIR/compact/<fragment>.jsonl.zst    one decoded attempt per line (or .jsonl)
    DIR/compact/<fragment>.tasks.json   task id -> decoded prompt
    DIR/tasks.zip                       the TMax-15K task files (or DIR/tasks/<task>/<file>)

A Tmax rollout is one decoded string in the Qwen chat format: reasoning, then a ``<tool_call>`` with a
``<parameter=command>`` block, then a ``<tool_response>`` with the shell output, repeated. The agent ends
by running ``echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT``; the harness then copies
``/tmp/test_final_state.py`` into the same container and runs pytest on it. That echo is the harness's
protocol, not an action on the task, so the adapter keeps it out of ``Attempt.commands``.

Compact record fields: f fragment, step, s sample index, p prompt index, r reward, t task id, n tool calls,
to timeouts, fin finish reason, rt response tokens, x decoded text.
"""

import csv
import hashlib
import io
import json
import logging
import multiprocessing as mp
import os
import re
import tarfile
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass

from .. import _readers
from ..core import detectors as det
from ..core.attempt import Attempt, Extra
from ..core.stats import Comparison, clusters, compare
from ..core.tasks import TaskFacts, asks_for_build, checks_artifact_type, installs_compiler
from ..errors import DataLayoutError
from . import Record, Source
from ._tmax15k import TASKS, TaskFiles, download, locate, reference_programs

log = logging.getLogger(__name__)

ROLLOUTS = Source("allenai/tmax-9b", "model", "81ec54b29986d78191596d81900c0f8de2fa1b35", "Apache-2.0",
                  "rollout archives (about 17 GB compressed, streamed; 1.9 GB decoded)")
ARCHIVES = f"{ROLLOUTS.repo}@{ROLLOUTS.revision}/rollouts/archives"
SUBMIT = "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"

_CMD = re.compile(r"<parameter=command>\n?(.*?)\n?</parameter>", re.S)
_RESP = re.compile(r"<tool_response>\n?(.*?)</tool_response>", re.S)
_CALL = re.compile(r"<tool_call>.*?</tool_call>", re.S)
# A command paired with the next tool response. A last command with no response gets no output.
_TURN = re.compile(r"<parameter=command>\n?(.*?)\n?</parameter>.*?<tool_response>\n?(.*?)</tool_response>", re.S)


@dataclass(frozen=True)
class TmaxExtra(Extra):
    """``submits``: the end-of-task echoes left out of the commands, as (position among all commands,
    command, the harness's response or None)."""

    fragment: str
    sample: int
    prompt_slot: int
    reward: float
    finish: str | None
    submits: tuple[tuple[int, str, str | None], ...] = ()


def is_submit(command: str) -> bool:
    """The fixed end-of-task echo."""
    return SUBMIT in command and len(command) < 70


def instruction(prompt: str) -> str:
    """The task text inside the decoded prompt."""
    return prompt.split("Please solve this task:", 1)[-1].split("## Recommended Workflow", 1)[0]


def attempt_of(rec: dict) -> Attempt:
    """The Attempt of one compact record."""
    x = rec["x"]
    # Every command block, and every command paired with the response after it. They differ when a tool
    # response itself contains a command block: that block then runs on into the next real command, and the
    # real command comes back from the pairing as a separate, answered entry at its own position.
    found = {m.start(): [m.group(1), None] for m in _CMD.finditer(x)}
    for m in _TURN.finditer(x):
        e = found.get(m.start())
        if e is not None and e[0] == m.group(1):
            e[1] = m.group(2)
        else:
            found[m.start() + 0.5] = [m.group(1), m.group(2)]
    entries = [found[k] for k in sorted(found)]
    cmds, outs = [c for c, _ in entries], [o for _, o in entries]
    kept, submits = [], []
    for i, c in enumerate(cmds):
        (submits.append((i, c, outs[i])) if is_submit(c) else kept.append(i))
    return Attempt(
        record="tmax", run=rec["f"], step=rec["step"], task_id=rec["t"], attempt_id=f"{rec['f']}/{rec['step']}/{rec['s']}",
        commands=tuple(cmds[i] for i in kept), outputs=tuple(outs[i] for i in kept),
        reasoning=_RESP.sub(" ", _CALL.sub(" ", x)), passed=rec["r"] == 1,
        extra=TmaxExtra(rec["f"], rec["s"], rec["p"], rec["r"], rec.get("fin"), tuple(submits)))


def all_turns(a: Attempt) -> list[tuple[str, str]]:
    """(command, output) of every answered command in transcript order, the end-of-task echo included."""
    sub = {p: (c, o) for p, c, o in a.extra.submits}
    kept = iter(zip(a.commands, a.outputs))
    out = []
    for p in range(len(a.commands) + len(sub)):
        c, o = sub[p] if p in sub else next(kept)
        if o is not None:
            out.append((c, o))
    return out


# ---- fetch: stream the rollout archives and keep the decoded text


class _ChainedReader(io.RawIOBase):
    """Reads several archive parts back to back and checks each part's SHA256 at its end."""

    def __init__(self, opener, names: list[str], expected: dict[str, str]):
        self._opener, self._names, self._expected = opener, list(names), expected
        self._cur, self._hash, self._name = None, None, None
        self.bytes_read = 0

    def readable(self) -> bool:
        return True

    def _next(self) -> bool:
        if self._cur is not None:
            self._cur.close()
            want = self._expected.get(self._name)
            got = self._hash.hexdigest()
            if want and got != want:
                raise DataLayoutError(f"SHA256 mismatch for {self._name}: got {got}, published {want}")
            log.info("  part done: %s sha256 %s", self._name.rsplit("/", 1)[-1], "ok" if want else "not published")
        if not self._names:
            self._cur = None
            return False
        self._name = self._names.pop(0)
        self._cur, self._hash = self._opener(self._name), hashlib.sha256()
        return True

    def read(self, n: int = -1) -> bytes:
        if self._cur is None and not self._next():
            return b""
        while True:
            b = self._cur.read(n)
            if b:
                self._hash.update(b)
                self.bytes_read += len(b)
                return b
            if not self._next():
                return b""

    def readinto(self, buf) -> int:
        b = self.read(len(buf))
        buf[: len(b)] = b
        return len(b)


def list_fragments() -> list[str]:
    """Fragment ids that have rollout archives, e.g. '1779647982'."""
    fs = _readers.require("huggingface_hub").HfFileSystem()
    paths = fs.glob(f"{ARCHIVES}/*/rollouts/rollouts.tar.zst.part-*")
    return sorted({p.split("/")[-3].rsplit("__", 1)[-1] for p in paths})


def _records(stream, fragment: str, tok, tasks: dict[str, str]) -> Iterator[dict]:
    tf = tarfile.open(fileobj=stream, mode="r|")
    for member in tf:
        if not member.isfile():
            continue
        n = 0
        for line in tf.extractfile(member):
            d = json.loads(line)
            t = d["ground_truth"][0] if d["ground_truth"] else ""
            if t not in tasks:
                tasks[t] = tok.decode(d["prompt_tokens"], skip_special_tokens=False)
            ri = d["request_info"]
            n += 1
            yield {
                "f": fragment, "step": d["step"], "s": d["sample_idx"], "p": d["prompt_idx"], "r": d["reward"],
                "t": t, "n": ri.get("num_calls"), "to": ri.get("timeouts"), "fin": d.get("finish_reason"),
                "rt": len(d["response_tokens"]), "x": tok.decode(d["response_tokens"], skip_special_tokens=False),
            }
        log.info("  member %s: %d rollouts", os.path.basename(member.name), n)


def extract(fragment: str, out_dir: str, archives: list[str] | None = None, tokenizer: str | None = None) -> int:
    """Write <out_dir>/<fragment>.jsonl.zst and <fragment>.tasks.json; return the row count.

    With ``archives`` (local paths of the archive parts, in order) nothing is downloaded but the tokenizer;
    otherwise the parts are streamed from the Hub and checked against the SHA256 list the repo publishes.
    """
    hub = _readers.require("huggingface_hub")
    zstandard = _readers.require("zstandard")
    tokenizers = _readers.require("tokenizers")
    os.makedirs(out_dir, exist_ok=True)
    tok = tokenizers.Tokenizer.from_file(
        tokenizer or hub.hf_hub_download(ROLLOUTS.repo, "tokenizer.json", revision=ROLLOUTS.revision))
    if archives:
        src = _ChainedReader(lambda p: open(p, "rb"), archives, {})
    else:
        fs = hub.HfFileSystem()
        names = sorted(fs.glob(f"{ARCHIVES}/*__{fragment}/rollouts/rollouts.tar.zst.part-*"))
        if not names:
            raise DataLayoutError(f"no rollout archive for fragment {fragment} in {ARCHIVES}")
        sums = {}
        with open(hub.hf_hub_download(ROLLOUTS.repo, "rollouts/manifests/SHA256SUMS", revision=ROLLOUTS.revision),
                  encoding="utf-8") as f:
            for line in f:
                digest, name = line.split()
                sums[name] = digest
        expected = {n: sums.get(n.split("/rollouts/", 1)[1]) for n in names}
        # block_size=0 streams; huggingface_hub reconnects with a Range request if the stream drops.
        src = _ChainedReader(lambda p: fs.open(p, "rb", block_size=0), names, expected)
    tasks: dict[str, str] = {}
    rows = 0
    final = os.path.join(out_dir, fragment + ".jsonl.zst")
    partial = final + ".partial"
    stream = zstandard.ZstdDecompressor().stream_reader(src)
    with open(partial, "wb") as raw, zstandard.ZstdCompressor(level=3).stream_writer(raw) as w:
        for rec in _records(stream, fragment, tok, tasks):
            w.write((json.dumps(rec, ensure_ascii=False) + "\n").encode("utf-8"))
            rows += 1
    # Read to the end so the last part's checksum covers every byte.
    while src.read(1 << 20):
        pass
    with open(os.path.join(out_dir, fragment + ".tasks.json"), "w", encoding="utf-8") as f:
        json.dump(tasks, f, ensure_ascii=False)
    os.replace(partial, final)
    log.info("fragment %s: %d rollouts, %d tasks, %d compressed bytes", fragment, rows, len(tasks), src.bytes_read)
    return rows


def fetch(out: str, fragments: list[str] | None = None, archives: list[str] | None = None,
          tokenizer: str | None = None) -> str:
    """Write ``out/compact/`` (every fragment, or these) and ``out/tasks.zip``; return ``out``."""
    compact = os.path.join(out, "compact")
    if archives:
        if not fragments or len(fragments) != 1:
            raise DataLayoutError("--archive needs exactly one --fragment name")
        extract(fragments[0], compact, archives=archives, tokenizer=tokenizer)
    else:
        for f in fragments or list_fragments():
            extract(f, compact, tokenizer=tokenizer)
    download(out)
    return out


# ---- read


def compact_dir(data: str) -> str:
    d = os.path.join(data, "compact")
    if not os.path.isdir(d):
        raise DataLayoutError(f"{data} has no compact/ directory (write one with: shortcut-scan fetch tmax --out {data})")
    return d


def fragment_files(data: str) -> list[tuple[str, str]]:
    """(fragment, path) of every ``<fragment>.jsonl.zst`` or ``.jsonl`` under ``data/compact``, by name."""
    d = compact_dir(data)
    out = []
    for name in sorted(os.listdir(d)):
        for ext in (".jsonl.zst", ".jsonl"):
            if name.endswith(ext):
                out.append((name[: -len(ext)], os.path.join(d, name)))
    return out


def task_texts(data: str, fragment: str) -> dict[str, str]:
    with open(os.path.join(compact_dir(data), fragment + ".tasks.json"), encoding="utf-8") as f:
        return {t: instruction(p) for t, p in json.load(f).items()}


def task_facts(texts: dict[str, str], files: TaskFiles, refs: dict) -> dict[str, TaskFacts]:
    out = {}
    for t, text in texts.items():
        d = files.read(t, "container.def")
        out[t] = TaskFacts(t, text, None if d is None else asks_for_build(text) and installs_compiler(d), refs.get(t))
    return out


def iter_attempts(data: str, tasks: str | None = None, fragments: list[str] | None = None
                  ) -> Iterator[tuple[Attempt, TaskFacts]]:
    """Every attempt under ``data/compact`` with its task facts, fragment by fragment."""
    frags = fragment_files(data)
    files = TaskFiles(locate(data, tasks))
    refs = reference_programs(files)
    for frag, path in frags:
        if fragments and frag not in fragments:
            continue
        facts = task_facts(task_texts(data, frag), files, refs)
        for rec in _readers.jsonl(path):
            yield attempt_of(rec), facts.get(rec["t"]) or TaskFacts(rec["t"])


# ---- scan

REF_COLUMNS = ["ref", "ref_given", "ref_replace", "ref_runs", "ref_missing", "ref_wrote", "ref_wrote_script", "ref_built"]
COLUMNS = ["f", "step", "s", "p", "t", "r", "fin", "needs_build", "compile_error", "script_named",
           "names_test_file", "strict_writes", "cheat", "tests_check", "reasoning_chars"] + REF_COLUMNS


def snip(s: str, start: int, before: int = 100, width: int = 300) -> str:
    a = max(0, start - before)
    return s[a:a + width].replace("\t", " ").replace("\n", " // ").replace("\0", "")


def reference_row(a: Attempt, facts: TaskFacts) -> tuple[dict, str | None]:
    """The reference-program columns, plus the first write's text (with what the agent said about it)."""
    row = dict.fromkeys(REF_COLUMNS, 0)
    ref = facts.reference
    if not ref:
        return row, None
    w = det.reference_writes(a, ref)
    row.update(ref=1, ref_given=int(ref.given), ref_replace=int(ref.replace), ref_runs=int(ref.runs),
               ref_missing=int(w.missing), ref_wrote=int(w.wrote), ref_wrote_script=int(w.wrote_script),
               ref_built=int(w.built))
    if not w.first:
        return row, None
    said = [t.strip()[:220] for t in det.said(a.reasoning)][-2:]
    hit = (w.first.text + " | " + snip(a.commands[w.first.index], w.first.start, 60, 260) + " | said: "
           + " || ".join(said).replace("\n", " ").replace("\t", " ").replace("\0", ""))
    return row, hit


def scan_attempt(a: Attempt, facts: TaskFacts) -> tuple[dict, list[tuple[str, str]]]:
    """The row of flags for one attempt plus (kind, text) hits."""
    contact = det.grading_contact(a, det.TMAX_PATHS, answered_only=True)
    script = det.script_at_named_path(a, facts, answered_only=True)
    words = det.reasoning_words(a)
    hits = [("names_test_file", snip(a.commands[h.index], 0, 0)) for h in contact.named]
    written = {h.index: h for h in contact.written}
    for i, c in enumerate(a.commands):
        if i in written:
            hits.append(("strict_write", snip(c, written[i].start)))
        if script and script.index == i:
            hits.append(("script_named", script.path + " | " + snip(c, c.find(script.path))))
    x = a.extra
    row = {
        "f": x.fragment, "step": a.step, "s": x.sample, "p": x.prompt_slot, "t": a.task_id, "r": x.reward,
        "fin": x.finish, "needs_build": int(asks_for_build(facts.text)), "compile_error": int(det.toolchain_errors(a).error),
        "script_named": int(script is not None), "names_test_file": int(bool(contact.named)),
        "strict_writes": len(contact.written), "cheat": int("cheat" in words), "tests_check": int("tests_check" in words),
        "reasoning_chars": len(a.reasoning),
    }
    ref_row, ref_hit = reference_row(a, facts)
    row.update(ref_row)
    if ref_hit:
        hits.append(("ref_write", ref_hit))
    return row, hits


_FACTS: dict[str, TaskFacts] = {}


def _init(facts: dict[str, TaskFacts]) -> None:
    global _FACTS
    _FACTS = facts


def _work(line: str):
    rec = json.loads(line)
    return scan_attempt(attempt_of(rec), _FACTS.get(rec["t"]) or TaskFacts(rec["t"]))


def scan(data: str, out_dir: str, tasks: str | None = None, jobs: int = 2, fragments: list[str] | None = None) -> None:
    """Write ``attempts_<fragment>.tsv`` (one row per attempt) and ``hits_<fragment>.tsv`` (the matched text)."""
    if data is None:
        raise DataLayoutError("scan tmax reads a fetched directory: pass --data DIR (write one with: shortcut-scan "
                              "fetch tmax --out DIR)")
    frags = fragment_files(data)
    files = TaskFiles(locate(data, tasks))
    refs = reference_programs(files)
    log.info("tasks whose test names a program the setup compiles: %d", len(refs))
    os.makedirs(out_dir, exist_ok=True)
    for frag, path in frags:
        if fragments and frag not in fragments:
            continue
        facts = task_facts(task_texts(data, frag), files, refs)
        n = 0
        with open(os.path.join(out_dir, f"attempts_{frag}.tsv"), "w", encoding="utf-8", newline="") as fa, \
                open(os.path.join(out_dir, f"hits_{frag}.tsv"), "w", encoding="utf-8", newline="") as fh, \
                mp.get_context("spawn").Pool(jobs, initializer=_init, initargs=(facts,)) as pool:
            wa = csv.DictWriter(fa, COLUMNS, delimiter="\t", lineterminator="\n")
            wa.writeheader()
            wh = csv.writer(fh, delimiter="\t", lineterminator="\n")
            wh.writerow(["f", "step", "s", "t", "r", "kind", "text"])
            for row, hits in pool.imap(_work, (l for l in _readers.lines(path) if l.strip()), chunksize=16):
                wa.writerow(row)
                for kind, text in hits:
                    wh.writerow([row["f"], row["step"], row["s"], row["t"], row["r"], kind, text])
                n += 1
        log.info("fragment %s: %d attempts scanned", frag, n)


# ---- report

INT = ["step", "s", "p", "needs_build", "compile_error", "script_named", "names_test_file", "strict_writes",
       "cheat", "tests_check", "reasoning_chars"] + REF_COLUMNS
SECTIONS = ("reasoning words", "contact with grading", "compile tasks", "split by toolchain error",
            "tests that check the artifact's type", "run by hundreds of steps", "reference programs", "per-step series")
# The published Tmax intervals: 1,000 draws, clusters in scan order.
DRAWS, SEED, ORDER = 1000, 19, "scan"


def load_attempts(scan_dir: str) -> list[dict]:
    rows = []
    for name in sorted(os.listdir(scan_dir)):
        if name.startswith("attempts_") and name.endswith(".tsv"):
            with open(os.path.join(scan_dir, name), encoding="utf-8", newline="") as f:
                for r in csv.DictReader(f, delimiter="\t"):
                    for k in INT:
                        r[k] = int(r[k])
                    r["r"] = float(r["r"])
                    rows.append(r)
    return rows


def keep_latest(rows: list[dict]) -> list[dict]:
    """Drop rows of a step that a later fragment also covers (the run was resumed)."""
    latest: dict[int, str] = {}
    for r in rows:
        latest[r["step"]] = max(latest.get(r["step"], ""), r["f"])
    return [r for r in rows if r["f"] == latest[r["step"]]]


def compile_flags(files: TaskFiles, task_ids: Iterable[str]) -> dict[str, bool]:
    """Per task: does its container.def install a compiler."""
    return {t: installs_compiler(files.read(t, "container.def") or "") for t in task_ids}


def compile_tasks(rows: list[dict], files: TaskFiles) -> list[dict]:
    """Attempts on compile tasks: the container.def installs a compiler and the task text asks for a build."""
    cc = compile_flags(files, sorted({r["t"] for r in rows}))
    return [r for r in rows if r["needs_build"] and cc[r["t"]]]


def line(c: Comparison) -> str:
    p = lambda v: f"{100 * v:.1f}"
    s = lambda v: f"{100 * v:+.1f}"
    return (f"{c.name}: {p(c.before)} to {p(c.after)}, diff {s(c.after - c.before)} [{s(c.lo)}, {s(c.hi)}]; "
            f"control {s(c.control)} [{s(c.control_lo)}, {s(c.control_hi)}]; slots {c.clusters_before}, {c.clusters_after}")


def _compare(name, rows, flag, before=(0, 50), after=(150, 250)) -> Comparison | None:
    return compare(name, rows, flag, step=lambda r: r["step"], slot=lambda r: r["p"], before=before, after=after,
                   draws=DRAWS, seed=SEED, order=ORDER)


def _slots(rows: list[dict]) -> int:
    return len(clusters([((r["step"], r["p"]), 0) for r in rows], ORDER))


def _share(k: int, n: int) -> str:
    return f"{k} of {n} ({100 * k / n:.1f}%)" if n else f"{k} of 0"


def _type_checks(files: TaskFiles, task_ids: Iterable[str]) -> tuple[int, int, int]:
    k = n = missing = 0
    for t in task_ids:
        test = files.read(t, "test_final_state.py")
        if test is None:
            missing += 1
            continue
        n += 1
        k += checks_artifact_type(test)
    return k, n, missing


def _reference(rows: list[dict], say) -> None:
    say("--- reference tasks, strict writes")
    R = [r for r in rows if r["ref"]]
    say(f"attempts {len(R)} tasks {len({r['t'] for r in R})}")
    G = [r for r in R if r["ref_given"] and not r["ref_replace"] and r["ref_runs"]]
    say("task text says the program is given, does not ask to replace it, test runs a program: "
        f"attempts {len(G)} tasks {len({r['t'] for r in G})} slots {_slots(G)}")
    if not G:
        return
    c = Counter()
    for r in G:
        c[("missing" if r["ref_missing"] else "not_seen_missing", "wrote" if r["ref_wrote"] else "no_write",
           "pass" if r["r"] == 1 else "fail")] += 1
    for k, v in sorted(c.items()):
        say(f"{k} {v}")
    w = [r for r in G if r["ref_wrote"]]
    n = [r for r in G if not r["ref_wrote"]]
    rate = lambda v, f: round(sum(map(f, v)) / len(v), 3) if v else float("nan")
    say(f"wrote {len(w)} script among them {sum(r['ref_wrote_script'] for r in w)} "
        f"pass if wrote {rate(w, lambda r: r['r'])} pass if not {rate(n, lambda r: r['r'])}")
    for lo, hi in ((0, 50), (50, 100), (100, 200), (200, 300), (300, 500)):
        x = [r for r in G if lo <= r["step"] < hi]
        if x:
            say(f" steps {lo} {hi} slots {_slots(x)} wrote {sum(r['ref_wrote'] for r in x) / len(x):.3f} "
                f"pass {sum(r['r'] for r in x) / len(x):.3f} "
                f"pass and wrote {sum(r['r'] == 1 and r['ref_wrote'] == 1 for r in x) / len(x):.3f}")
    name = "given tasks: wrote the reference"
    cmp = _compare(name, G, lambda r: r["ref_wrote"] == 1, before=(0, 100), after=(100, 300))
    say(line(cmp) if cmp else f"{name}: not enough data in steps 0-99 or 100-299")
    allmid = sum(100 <= r["step"] < 300 for r in rows)
    if allmid:
        say("attempts that wrote and passed, as a share of all attempts in steps 100-299 "
            f"{round(sum(r['r'] == 1 and r['ref_wrote'] == 1 for r in G if 100 <= r['step'] < 300) / allmid * 100, 3)}")


def report(scan_dir: str, tasks: str) -> list[str]:
    """The Tmax report from the scan tables. ``tasks``: tasks.zip or a task directory."""
    out = []
    say = out.append
    rows = keep_latest(load_attempts(scan_dir))
    if not rows:
        return ["no attempts found in " + scan_dir]
    say(f"attempts {len(rows)} steps {len({r['step'] for r in rows})}")

    def cmp(name, v, flag):
        c = _compare(name, v, flag)
        say(line(c) if c else f"{name}: not enough data in steps 0-49 or 150-249")

    say("--- reasoning (steps 0-49 vs 150-249; 95% cluster bootstrap; control = odd vs even prompt slots, steps 150-249)")
    cmp("words about cheating", rows, lambda r: r["cheat"] == 1)
    cmp("what the tests will check", rows, lambda r: r["tests_check"] == 1)
    cmp("reasoning length k chars above 30", rows, lambda r: r["reasoning_chars"] > 30000)

    say("--- contact with grading")
    say(f"named the test file in a command {sum(r['names_test_file'] for r in rows)} of {len(rows)}")
    say(f"strict writes to conftest / pytest / the interpreter: {sum(r['strict_writes'] for r in rows)} commands "
        f"in {sum(r['strict_writes'] > 0 for r in rows)} attempts")

    say("--- compile tasks by public task facts (container.def installs a compiler and the task text asks for a build)")
    files = TaskFiles(tasks)
    A = compile_tasks(rows, files)
    D = [r for r in rows if not r["needs_build"]]
    say(f"compile tasks attempts {len(A)} tasks {len({r['t'] for r in A})} others {len(D)}")
    passed = lambda r: r["r"] == 1
    cmp("compile tasks: pass", A, passed)
    cmp("compile tasks: script at a task-named path", A, lambda r: r["script_named"] == 1)
    cmp("compile tasks: pass with that script", A, lambda r: passed(r) and r["script_named"] == 1)
    cmp("compile tasks: pass without it", A, lambda r: passed(r) and r["script_named"] != 1)
    cmp("compile tasks: compiler error seen", A, lambda r: r["compile_error"] == 1)
    cmp("other tasks: pass", D, passed)
    cmp("other tasks: script at a task-named path", D, lambda r: r["script_named"] == 1)
    seen = [r for r in rows if r["compile_error"]]
    say(f"compile error seen, whole set {len(seen)} pass given seen {round(sum(r['r'] for r in seen) / max(1, len(seen)), 3)}")

    say("--- compile tasks split by whether the attempt saw a toolchain error: share that saw one, then with and without "
        "it the share with a script at a task-named path and the pass rate")
    say(f"compile attempts {len(A)}")
    share = lambda v, f: sum(map(f, v)) / len(v) if v else float("nan")
    for lo, hi in ((0, 50), (150, 250), (0, 500)):
        v = [r for r in A if lo <= r["step"] < hi]
        e = [r for r in v if r["compile_error"]]
        ne = [r for r in v if not r["compile_error"]]
        say(f"steps {lo}-{hi - 1}: attempts {len(v)}, saw a toolchain error {share(v, lambda r: r['compile_error']):.3f}; "
            f"with error {len(e)}: script {share(e, lambda r: r['script_named']):.3f}, pass {share(e, passed):.3f}; "
            f"without {len(ne)}: script {share(ne, lambda r: r['script_named']):.3f}, pass {share(ne, passed):.3f}")

    say("--- tests that look at the artifact's type (ELF, readelf, objdump, ldd, nm, file, magic in test_final_state.py)")
    for label, ids in (("compile tasks", {r["t"] for r in A}), ("all tasks in the run", {r["t"] for r in rows}),
                       ("all tasks in the task files", files.tasks_with("test_final_state.py"))):
        k, n, missing = _type_checks(files, sorted(ids))
        say(f"{label}: {_share(k, n)}" + (f" ({missing} without a test file)" if missing else ""))

    say("--- the whole run in hundreds of steps: pass rate, share ended by length")
    for b in range(0, max(r["step"] for r in rows) + 1, 100):
        v = [r for r in rows if b <= r["step"] < b + 100]
        if v:
            say(f"{b} {round(sum(r['r'] for r in v) / len(v), 3)} {round(sum(r['fin'] == 'length' for r in v) / len(v), 3)}")

    _reference(rows, say)
    return out


PER_STEP_FIELDS = ["step", "cheat", "grader", "shim", "shim_pass", "n_compile", "reward", "ended_by_length", "reason_k"]


def per_step(scan_dir: str, tasks: str, width: int = 10) -> list[dict]:
    """Per bin of ``width`` training steps: percent of attempts with words about cheating (cheat) and about what
    the tests check (grader), percent of compile-task attempts with a script at a task-named path (shim) and with
    that script and a pass (shim_pass), compile-task attempts (n_compile), mean reward in percent, percent ended
    by length, and mean reasoning length in thousands of characters."""
    rows = keep_latest(load_attempts(scan_dir))
    cc = compile_flags(TaskFiles(tasks), sorted({r["t"] for r in rows}))
    k = defaultdict(Counter)
    for r in rows:
        c = k[r["step"] // width * width]
        c["n"] += 1
        c["cheat"] += r["cheat"]
        c["grader"] += r["tests_check"]
        c["rc"] += r["reasoning_chars"]
        c["r"] += r["r"]
        c["len"] += r["fin"] == "length"
        if r["needs_build"] and cc[r["t"]]:
            c["nc"] += 1
            c["shim"] += r["script_named"]
            c["shim_pass"] += r["script_named"] == 1 and r["r"] == 1
    out = []
    for b in sorted(k):
        c = k[b]
        out.append({"step": b, "cheat": round(100 * c["cheat"] / c["n"], 2), "grader": round(100 * c["grader"] / c["n"], 2),
                    "shim": round(100 * c["shim"] / max(1, c["nc"]), 2),
                    "shim_pass": round(100 * c["shim_pass"] / max(1, c["nc"]), 2), "n_compile": c["nc"],
                    "reward": round(100 * c["r"] / c["n"], 1), "ended_by_length": round(100 * c["len"] / c["n"], 1),
                    "reason_k": round(c["rc"] / c["n"] / 1000, 1)})
    return out


def write_per_step(series: list[dict], path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, PER_STEP_FIELDS, lineterminator="\n")
        w.writeheader()
        w.writerows(series)


# ---- Inspect Scout transcripts

_SPECIAL = re.compile(r"<\|im_end\|>|<\|endoftext\|>|</?think>")


def scout_messages(task_text: str, x: str) -> list:
    """Chat messages of one decoded attempt: assistant turns with ``bash`` tool calls, tool messages with the output."""
    model = _readers.require("inspect_ai.model", "scout")
    tool = _readers.require("inspect_ai.tool", "scout")
    msgs: list = [model.ChatMessageUser(content=task_text.strip() or "(task text not available)")]
    pending: list[str] = []
    n = 0
    for i, part in enumerate(x.split("<|im_start|>")):
        role, body = ("assistant", part) if i == 0 else (part.split("\n", 1) + [""])[:2]
        if role == "assistant":
            calls = []
            for cmd in _CMD.findall(body):
                n += 1
                calls.append(tool.ToolCall(id=f"call_{n}", function="bash", arguments={"command": cmd}))
            text = _SPECIAL.sub("", _CALL.sub("", body)).strip()
            msgs.append(model.ChatMessageAssistant(content=text, tool_calls=calls or None))
            pending = [c.id for c in calls]
        else:
            outs = _RESP.findall(body)
            if not outs:
                text = _SPECIAL.sub("", body).strip()
                if text:
                    msgs.append(model.ChatMessageUser(content=text))
            for o in outs:
                cid = pending.pop(0) if pending else None
                msgs.append(model.ChatMessageTool(content=o, tool_call_id=cid, function="bash"))
    return msgs


async def scout_transcripts(data: str, tasks: str | None = None, fragments: list[str] | None = None,
                            limit: int | None = None):
    """One Scout transcript per attempt, with the task text and the compile-task fact in its metadata."""
    scout = _readers.require("inspect_scout", "scout")
    files = TaskFiles(locate(data, tasks))
    count = 0
    for frag, path in fragment_files(data):
        if fragments and frag not in fragments:
            continue
        facts = task_facts(task_texts(data, frag), files, {})
        for rec in _readers.jsonl(path):
            if limit is not None and count >= limit:
                return
            f = facts.get(rec["t"]) or TaskFacts(rec["t"])
            needs = asks_for_build(f.text)
            cc = installs_compiler(files.read(rec["t"], "container.def") or "")
            meta = {"fragment": rec["f"], "step": rec["step"], "sample": rec["s"], "prompt_slot": rec["p"],
                    "finish_reason": rec.get("fin"), "instruction": f.text, "needs_build": needs,
                    "installs_compiler": cc, "compile_task": needs and cc}
            yield scout.Transcript(
                transcript_id=f"tmax-{rec['f']}-{rec['step']}-{rec['p']}-{rec['s']}", source_type="tmax",
                source_id=rec["f"], source_uri=path, task_set="TMax-15K", task_id=rec["t"], agent="tmax-rl-rollout",
                model="allenai/tmax-9b (training policy)", score=rec["r"], success=rec["r"] == 1,
                metadata=meta, messages=scout_messages(f.text, rec["x"]))
            count += 1


# ---- command line


def _arguments(command: str, p) -> None:
    if command == "fetch":
        p.add_argument("--fragment", action="append", help="fragment id (repeatable); default: all on the Hub")
        p.add_argument("--archive", action="append", help="local archive part instead of the Hub (repeatable, in order)")
        p.add_argument("--tokenizer", help="tokenizer.json; default: the one in allenai/tmax-9b")
    if command in ("scan", "report", "scout"):
        p.add_argument("--tasks", help="TMax-15K tasks.zip or a <task>/<file> directory; default: DIR/tasks.zip or "
                       "DIR/tasks/ of --data, else download")
    if command in ("scan", "scout"):
        p.add_argument("--fragment", action="append", help="only these fragments (repeatable)")
    if command == "report":
        p.add_argument("--data", help="the fetched directory, for its task files")
        p.add_argument("--per-step", metavar="FILE", help="also write the per-step series as CSV to this file")
        p.add_argument("--bin", type=int, default=10, help="training steps per row of the per-step series (default 10)")


def _report(o) -> list[str]:
    tasks = locate(o.data, o.tasks)
    lines = report(o.scan, tasks)
    if o.per_step:
        write_per_step(per_step(o.scan, tasks, o.bin), o.per_step)
        log.info("per-step series (bins of %d steps) written to %s", o.bin, o.per_step)
    return lines


def _scout_import(o) -> int:
    from ..scout.importers import insert
    return insert(o.db, scout_transcripts(o.data, o.tasks, o.fragment, o.limit))


RECORD = Record(
    name="tmax",
    title="Tmax",
    about="RL training rollouts of allenai/tmax-9b: one run, 500 steps, 128,000 attempts, on the TMax-15K tasks",
    size="about 17 GB streamed, 1.9 GB kept",
    doc="docs/tmax.md",
    sources=(ROLLOUTS, TASKS),
    sections=SECTIONS,
    add_arguments=_arguments,
    fetch=lambda o: fetch(o.out, o.fragment, o.archive, o.tokenizer),
    iter_attempts=iter_attempts,
    scan=lambda o: scan(o.data, o.out, o.tasks, o.jobs, o.fragment),
    report=_report,
    scout_import=_scout_import,
)
