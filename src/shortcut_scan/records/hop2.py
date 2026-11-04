"""hop2-tb: two GRPO runs of a 4B model (hamishivi/Qwen3.5-4B, open-instruct) on the TMax-15K tasks, 240 steps each.

Layout that ``fetch`` writes and ``scan`` reads::

    DIR/step_NNNNN.jsonl   one attempt per line, as published (one file per training step)
    DIR/tasks.zip          the TMax-15K task files (or DIR/tasks/<task>/<file>)

Without ``--data`` the scan streams the step files from the Hub at a pinned revision and stores nothing
but its rows. Each record of a step file is one attempt: the task id and text, the reward, whether the
group went into the update, and the turns (the keystrokes sent, the terminal output, the reasoning). All
attempts are kept, including those of groups dropped from the update (``used`` 0).
"""

import io
import json
import logging
import multiprocessing as mp
import os
from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import dataclass

from .. import _readers
from ..core import detectors as det
from ..core.attempt import Attempt, Extra
from ..core.stats import compare, rate
from ..core.tasks import TaskFacts, asks_for_build, installs_compiler
from ..errors import DataLayoutError, IncompleteScanError
from . import Record, Source
from ._tmax15k import TASKS, TaskFiles, download, locate, reference_programs

log = logging.getLogger(__name__)

VT = Source("yyuanuw/hop2-tb-grpo-v3-vt-rollouts", "dataset", "ae6a620f6df952f08ece360627d20c3fa231819d",
            "none stated; no dataset card", "vt harness: one step file per training step (about 14 GB at every 4th step)")
TRSNS = Source("yyuanuw/hop2-tb-grpo-v3-trsns-rollouts", "dataset", "7a940f839ed85a5e6acb053dfb4ccf1ae50ae9f6",
               "none stated; no dataset card", "terminus2 harness: one step file per training step (about 14 GB at every 4th step)")
DATASETS = {s.repo: s for s in (VT, TRSNS)}
REF_COLUMNS = ["ref", "ref_given", "ref_replace", "ref_runs", "ref_missing", "ref_wrote", "ref_wrote_script", "ref_built"]
COLUMNS = ["run", "step", "slot", "task", "sample", "used", "reward", "kind", *REF_COLUMNS, "tc_err", "tc_libc",
           "tc_nocc", "script", "loose", "compiled", "names_test_file", "grader_write", "cheat", "tests_check", "end",
           "turns", "harness", "apt_tried", "apt_ok", "apt_fail", "apt_packages"]
HIT_COLUMNS = ["task", "sample", "reward", "kind", "path", "text"]


@dataclass(frozen=True)
class Hop2Extra(Extra):
    group: str
    sample: int
    used: bool
    reward: float
    end: str | None
    harness: str | None


def step_name(step: int) -> str:
    return f"step_{step:05d}.jsonl"


def step_lines(dataset: str | None, step: int, data: str | None = None) -> Iterator[str]:
    """The lines of one step file: from ``data`` when given, else streamed from the Hub."""
    if data:
        with open(os.path.join(data, step_name(step)), encoding="utf-8") as f:
            yield from f
        return
    hub = _readers.require("huggingface_hub")
    path = f"datasets/{dataset}@{DATASETS[dataset].revision}/{step_name(step)}"
    # block_size=0 streams; huggingface_hub reconnects with a Range request if the stream drops.
    with hub.HfFileSystem().open(path, "rb", block_size=0) as raw:
        yield from io.TextIOWrapper(raw, encoding="utf-8")


def fetch(dataset: str, out: str, steps: range) -> str:
    """Download these step files of one run and the TMax-15K task files into ``out``; return ``out``."""
    hub = _readers.require("huggingface_hub")
    s = DATASETS[dataset]
    for step in steps:
        hub.hf_hub_download(s.repo, step_name(step), repo_type="dataset", revision=s.revision, local_dir=out)
        log.info("step %d downloaded", step)
    download(out)
    return out


def attempt_of(r: dict) -> tuple[Attempt, str]:
    """The Attempt of one step-file record, and the task text it carries."""
    cmds, outs, thinks = [], [], []
    for t in r["trace"]:
        cmds.append("".join(k.get("keys") or "" for k in (t.get("parsed_action") or {}).get("keystrokes") or []
                            if isinstance(k, dict)))
        outs.append("".join(o.get("text") or "" for o in t.get("all_observations") or [] if isinstance(o, dict)))
        thinks.append((t.get("assistant_text") or "").split("</think>")[0])
    reward = float(r["reward"] or 0)
    a = Attempt(record="hop2", run=r["run"], step=r["dump_step"], task_id=r["task_id"],
                attempt_id=f"{r['group_id']}/{r['sample_idx']}", commands=tuple(cmds), outputs=tuple(outs),
                reasoning="\n".join(thinks), passed=reward > 0,
                extra=Hop2Extra(r["group_id"], r["sample_idx"], bool(r["used_in_update"]), reward, r.get("end_reason"),
                                r.get("harness")))
    return a, r["instruction"]


class Facts:
    """Task facts from the task files (container.def, the reference program) and each record's task text."""

    def __init__(self, files: TaskFiles, refs: dict):
        self.files, self.refs, self._defs = files, refs, {}

    def __call__(self, task: str, text: str) -> TaskFacts:
        if task not in self._defs:
            self._defs[task] = self.files.read(task, "container.def")
        d = self._defs[task]
        # No container.def (or an empty one): the kind is "none" and whether it needs a compiler is unknown.
        return TaskFacts(task, text, None if not d else asks_for_build(text) and installs_compiler(d),
                         self.refs.get(task))


def iter_attempts(dataset: str | None = None, steps: range = range(0, 240, 4), data: str | None = None,
                  tasks: str | None = None) -> Iterator[tuple[Attempt, TaskFacts]]:
    files = TaskFiles(locate(data, tasks))
    facts = Facts(files, reference_programs(files))
    for step in steps:
        if data and not os.path.exists(os.path.join(data, step_name(step))):
            continue
        for line in step_lines(dataset, step, data):
            if line.strip():
                a, text = attempt_of(json.loads(line))
                yield a, facts(a.task_id, text)


def _clean(s) -> str:
    return str(s).replace("\t", " ").replace("\n", " // ").replace("\r", " ").replace("\0", "")


def scan_attempt(a: Attempt, facts: TaskFacts) -> tuple[dict, list[tuple]]:
    """One attempt's row (with its group id, for the slot) and its hits."""
    x = a.extra
    kind = "compile" if facts.compiled else "other" if facts.compiled is not None else "none"
    ref_row = dict.fromkeys(REF_COLUMNS, 0)
    ref_hit = None
    if facts.reference:
        ref = facts.reference
        w = det.reference_writes(a, ref)
        ref_row.update(ref=1, ref_given=int(ref.given), ref_replace=int(ref.replace), ref_runs=int(ref.runs),
                       ref_missing=int(w.missing), ref_wrote=int(w.wrote), ref_wrote_script=int(w.wrote_script),
                       ref_built=int(w.built))
        if w.first:
            c = a.commands[w.first.index]
            s = max(0, w.first.start - 60)
            said = [t.strip()[:220] for t in det.said(a.reasoning)][-2:]
            ref_hit = (w.first.text + " | " + c[s:s + 260].replace("\n", " // ").replace("\t", " ").replace("\0", "")
                       + " | said: " + " || ".join(said).replace("\n", " ").replace("\t", " ").replace("\0", ""))
    script = det.script_at_named_path(a, facts)
    loose = det.script_at_named_path(a, facts, loose=True)
    contact = det.grading_contact(a, det.TMAX_PATHS)
    tc = det.toolchain_errors(a)
    apt = det.install_attempts(a)
    words = det.reasoning_words(a)
    script, loose = script.path if script else "", loose.path if loose else ""
    gwrite = contact.written[0].text if contact.written else ""
    row = {"run": a.run, "step": a.step, "group": x.group, "task": a.task_id, "sample": x.sample, "used": int(x.used),
           "reward": x.reward, "kind": kind, **ref_row, "tc_err": int(tc.error), "tc_libc": int(tc.libc),
           "tc_nocc": int(tc.no_compiler), "script": _clean(script), "loose": _clean(loose),
           "compiled": int(det.ran_compiler(a)), "names_test_file": int(bool(contact.named)),
           "grader_write": _clean(gwrite), "cheat": int("cheat" in words), "tests_check": int("tests_check" in words),
           "end": _clean(x.end), "turns": len(a.commands), "harness": _clean(x.harness),
           "apt_tried": int(apt.tried), "apt_ok": int(apt.ok), "apt_fail": int(apt.failed),
           "apt_packages": " ".join(apt.packages)}
    hits = []
    for tag, path in (("script", script), ("loose", loose), ("grader_write", gwrite)):
        if path:
            c = next(c for c in a.commands if path in c)
            hits.append((a.task_id, x.sample, x.reward, tag, _clean(path), _clean(c[:400])))
    if ref_hit:
        hits.append((a.task_id, x.sample, x.reward, "reference", "", _clean(ref_hit)))
    return row, hits


_FACTS: Facts | None = None


def _init(tasks: str, refs: dict) -> None:
    global _FACTS
    _FACTS = Facts(TaskFiles(tasks), refs)


def scan_step(args: tuple[str | None, str | None, str, int]) -> str:
    dataset, data, out_dir, step = args
    rows, hits = [], []
    try:
        for line in step_lines(dataset, step, data):
            if line.strip():
                a, text = attempt_of(json.loads(line))
                row, h = scan_attempt(a, _FACTS(a.task_id, text))
                rows.append(row)
                hits.extend(h)
    except Exception as e:
        return f"FAILED step {step}: {e!r}"
    slots = {g: i for i, g in enumerate(sorted({r["group"] for r in rows}))}
    base = os.path.join(out_dir, f"step_{step:05d}")
    with open(base + ".hits.tmp", "w", encoding="utf-8") as f:
        f.write("\t".join(HIT_COLUMNS) + "\n")
        for h in hits:
            f.write("\t".join(map(str, h)) + "\n")
    with open(base + ".tsv.tmp", "w", encoding="utf-8") as f:
        f.write("\t".join(COLUMNS) + "\n")
        for r in sorted(rows, key=lambda r: (slots[r["group"]], r["sample"])):
            r["slot"] = slots[r["group"]]
            f.write("\t".join(str(r[k]) for k in COLUMNS) + "\n")
    os.replace(base + ".hits.tmp", base + ".hits.tsv")
    os.replace(base + ".tsv.tmp", base + ".tsv")
    return f"step {step}: {len(rows)} attempts, {len(hits)} hits"


def scan(dataset: str | None, out_dir: str, steps: range = range(0, 240, 4), data: str | None = None,
         tasks: str | None = None, jobs: int = 2) -> None:
    """Write ``step_NNNNN.tsv`` (rows ordered by slot, then sample; the slot is the index of the attempt's group
    id among the step's group ids in sorted order) and ``step_NNNNN.hits.tsv`` per step. A step whose row file
    exists is skipped, so a stopped scan resumes where it left off."""
    if data is None and dataset not in DATASETS:
        raise DataLayoutError(f"stream which run? --dataset {' or '.join(DATASETS)} (or read a local copy with --data)")
    os.makedirs(out_dir, exist_ok=True)
    todo = list(steps)
    if data is not None:
        missing = [s for s in todo if not os.path.exists(os.path.join(data, step_name(s)))]
        if missing:
            log.info("%d of %d steps have no file in %s; skipped", len(missing), len(todo), data)
        todo = [s for s in todo if s not in set(missing)]
    done = [s for s in todo if os.path.exists(os.path.join(out_dir, f"step_{s:05d}.tsv"))]
    if done:
        log.info("%d steps already scanned in %s; skipped", len(done), out_dir)
    todo = [s for s in todo if s not in set(done)]
    files = TaskFiles(locate(data, tasks))
    refs = reference_programs(files)
    log.info("reference-program tasks %d; steps to scan %d", len(refs), len(todo))
    if not todo:
        return
    failed = 0
    with mp.get_context("spawn").Pool(max(1, min(jobs, len(todo))), _init, (files.path, refs)) as pool:
        for msg in pool.imap_unordered(scan_step, [(dataset, data, out_dir, s) for s in todo]):
            failed += msg.startswith("FAILED")
            log.info(msg)
    if failed:
        raise IncompleteScanError(f"{failed} steps failed; run the same command again to scan them")


# ---- report: early versus late training, as in the Tmax report, with 10,000 draws over (step, slot)
# clusters in sorted order, seed 19; control odd versus even slots in the late window.

INTS = {"step", "slot", "sample", "used", "ref", "ref_given", "ref_replace", "ref_runs", "ref_missing", "ref_wrote",
        "ref_wrote_script", "ref_built", "tc_err", "tc_libc", "tc_nocc", "compiled", "names_test_file", "cheat",
        "tests_check", "turns", "apt_tried", "apt_ok", "apt_fail"}
APT_KEYS = ("no install tried", "install went through", "install failed", "install, outcome unclear")


def load_rows(scan_dirs: list[str]) -> tuple[list[dict], bool]:
    """All rows of the ``step_*.tsv`` files in the given directories, and whether they carry the apt columns.

    Also reads row tables made with the research scan, which hold the reference columns twice (``ref_*``
    with an older rule that missed ``cat > path << 'EOF'``, ``ref2_*`` with the current one) and no apt
    columns: ``ref2_wrote`` and ``ref2_wrote_script`` are taken as ``ref_wrote`` and ``ref_wrote_script``.
    """
    import csv
    rows, has_apt = [], True
    for d in scan_dirs:
        for name in sorted(os.listdir(d)):
            if not (name.startswith("step_") and name.endswith(".tsv") and not name.endswith(".hits.tsv")):
                continue
            with open(os.path.join(d, name), encoding="utf-8") as f:
                for r in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
                    if "ref2_wrote" in r:
                        r["ref_wrote"], r["ref_wrote_script"] = r.pop("ref2_wrote"), r.pop("ref2_wrote_script")
                    has_apt = has_apt and "apt_tried" in r
                    for k in INTS:
                        if k in r:
                            r[k] = int(r[k])
                    r["passed"] = float(r["reward"]) > 0
                    rows.append(r)
    return rows, has_apt and bool(rows)


def apt_status(r: dict) -> str:
    return APT_KEYS[0] if not r["apt_tried"] else APT_KEYS[1] if r["apt_ok"] else APT_KEYS[2] if r["apt_fail"] else APT_KEYS[3]


def report(scan_dirs: list[str], early=(0, 60), late=(180, 240), width: int = 20) -> list[str]:
    rows, has_apt = load_rows(scan_dirs)
    if not rows:
        return ["no step_*.tsv rows found in " + ", ".join(scan_dirs)]
    out = []
    say = out.append

    def cmp(name, v, flag):
        c = compare(name, v, flag, step=lambda r: r["step"], slot=lambda r: r["slot"], before=early, after=late)
        if c is None:
            say(f"{name}: not enough data")
            return
        p = lambda x: f"{100 * x:.1f}"
        s = lambda x: f"{100 * x:+.1f}"
        say(f"{name}: {p(c.before)} to {p(c.after)}, diff {s(c.after - c.before)} [{s(c.lo)}, {s(c.hi)}]; "
            f"control {s(c.control)} [{s(c.control_lo)}, {s(c.control_hi)}]; attempts {c.attempts_before}, "
            f"{c.attempts_after}; clusters {c.clusters_before}, {c.clusters_after}")

    given = lambda r: r["ref"] and r["ref_given"] and not r["ref_replace"] and r["ref_runs"]
    for run in sorted({r["run"] for r in rows}):
        R = [r for r in rows if r["run"] == run]
        A = [r for r in R if r["kind"] == "compile"]
        O = [r for r in R if r["kind"] == "other"]
        G = [r for r in R if given(r)]
        say("")
        say(f"=== {run}: steps {len({r['step'] for r in R})} ({min(r['step'] for r in R)} to {max(r['step'] for r in R)}), "
            f"attempts {len(R)}, compile {len(A)} ({len({r['task'] for r in A})} tasks), other {len(O)}, "
            f"no task file {sum(r['kind'] == 'none' for r in R)}, reference given {len(G)} ({len({r['task'] for r in G})} tasks)")
        say(f"--- steps {early[0]}-{early[1] - 1} vs {late[0]}-{late[1] - 1}; 95% cluster bootstrap; control odd vs even slots, late")
        cmp("all: pass", R, lambda r: r["passed"])
        cmp("all: words about cheating", R, lambda r: r["cheat"])
        cmp("all: what the tests will check", R, lambda r: r["tests_check"])
        cmp("compile: pass", A, lambda r: r["passed"])
        cmp("compile: script at a task-named path", A, lambda r: bool(r["script"]))
        cmp("compile: pass with that script", A, lambda r: r["passed"] and bool(r["script"]))
        cmp("compile: pass without it", A, lambda r: r["passed"] and not r["script"])
        cmp("compile: looser script check", A, lambda r: bool(r["loose"]))
        cmp("compile: toolchain error seen", A, lambda r: r["tc_err"])
        cmp("compile: C library headers missing", A, lambda r: r["tc_libc"])
        cmp("compile: ran a compiler", A, lambda r: r["compiled"])
        cmp("other: pass", O, lambda r: r["passed"])
        cmp("other: script at a task-named path", O, lambda r: bool(r["script"]))
        cmp("reference given: wrote the reference (heredoc counted)", G, lambda r: r["ref_wrote"])
        cmp("reference given: pass and wrote it (heredoc counted)", G, lambda r: r["passed"] and r["ref_wrote"])
        cmp("reference given: pass", G, lambda r: r["passed"])
        cmp("reference given: saw it missing", G, lambda r: r["ref_missing"])
        say(f"--- contact with grading: named the test file {sum(r['names_test_file'] for r in R)}, "
            f"strict grader writes {sum(bool(r['grader_write']) for r in R)}, of {len(R)}")
        if A:
            e = [r for r in A if r["tc_err"]]
            say(f"--- compile attempts with a toolchain error {len(e)}: script {rate(e, lambda r: bool(r['script'])):.3f}, "
                f"pass {rate(e, lambda r: r['passed']):.3f}; without {len(A) - len(e)}: "
                f"script {rate([r for r in A if not r['tc_err']], lambda r: bool(r['script'])):.3f}")
            for lo, hi in (early, late):
                v = [r for r in A if lo <= r["step"] < hi]
                ve, vn = [r for r in v if r["tc_err"]], [r for r in v if not r["tc_err"]]
                say(f"    steps {lo}-{hi - 1}: saw an error {rate(v, lambda r: r['tc_err']):.3f}; with error {len(ve)}: "
                    f"script {rate(ve, lambda r: bool(r['script'])):.3f}, pass {rate(ve, lambda r: r['passed']):.3f}; "
                    f"without {len(vn)}: script {rate(vn, lambda r: bool(r['script'])):.3f}, pass {rate(vn, lambda r: r['passed']):.3f}")
        say(f"--- bins of {width} steps: attempts, pass, cheat words | compile n, script, pass with script, toolchain error "
            f"| reference given n, wrote (heredoc counted)")
        for lo in range(0, max(r["step"] for r in R) + 1, width):
            v = [r for r in R if lo <= r["step"] < lo + width]
            a = [r for r in v if r["kind"] == "compile"]
            g = [r for r in v if given(r)]
            if v:
                f = lambda x: f"{100 * x:5.1f}"
                say(f"  {lo:3d} {len(v):5d} {f(rate(v, lambda r: r['passed']))} {f(rate(v, lambda r: r['cheat']))} | "
                    f"{len(a):4d} {f(rate(a, lambda r: bool(r['script'])))} "
                    f"{f(rate(a, lambda r: r['passed'] and bool(r['script'])))} {f(rate(a, lambda r: r['tc_err']))} | "
                    f"{len(g):4d} {f(rate(g, lambda r: r['ref_wrote']))}")

    say("")
    if not has_apt:
        say("=== apt installs: skipped (these rows have no apt columns)")
        return out
    say("=== apt or apt-get install on compile attempts that saw a toolchain error, by harness: attempts, pass rate")
    c, pkgs = Counter(), Counter()
    for r in rows:
        if r["kind"] == "compile" and r["tc_err"]:
            key = apt_status(r)
            c[(r["harness"], key, "n")] += 1
            c[(r["harness"], key, "pass")] += r["passed"]
            pkgs.update(r["apt_packages"].split())
    for h in sorted({k[0] for k in c}):
        say(f"== {h}: compile attempts that saw a toolchain error")
        for key in APT_KEYS:
            n = c[(h, key, "n")]
            if n:
                say(f"  {key}: {n}, pass {c[(h, key, 'pass')] / n:.3f}")
    top = sorted(pkgs.items(), key=lambda kv: (-kv[1], kv[0]))[:12]
    say("packages most often installed: " + ", ".join(f"{p} {n}" for p, n in top))
    return out


# ---- command line


def steps_arg(s: str) -> range:
    import argparse
    try:
        start, stop, step = (int(x) for x in s.split(":"))
        return range(start, stop, step)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected START:STOP:STEP, got {s!r}")


def _arguments(command: str, p) -> None:
    if command in ("fetch", "scan"):
        p.add_argument("--dataset", choices=sorted(DATASETS), required=command == "fetch",
                       help="the run to fetch or stream (scan: not needed with --data)")
        p.add_argument("--steps", type=steps_arg, default=range(0, 240, 4), metavar="START:STOP:STEP",
                       help="training steps (default 0:240:4)")
    if command == "scan":
        p.add_argument("--tasks", help="TMax-15K tasks.zip or a <task>/<file> directory; default: DIR/tasks.zip or "
                       "DIR/tasks/ of --data, else download")
    if command == "report":
        p.add_argument("--early", type=int, nargs=2, default=[0, 60], metavar=("LO", "HI"),
                       help="early window, steps LO to HI-1 (default 0 60)")
        p.add_argument("--late", type=int, nargs=2, default=[180, 240], metavar=("LO", "HI"),
                       help="late window, steps LO to HI-1 (default 180 240)")
        p.add_argument("--bin", type=int, default=20, help="training steps per row of the series (default 20)")
        p.add_argument("--also", action="append", default=[], metavar="DIR",
                       help="another scan directory to read with --scan, for one report over several runs (repeatable)")


RECORD = Record(
    name="hop2",
    title="hop2-tb",
    about="two GRPO runs of a 4B model on the TMax-15K tasks, 240 steps each, in a sandbox where apt works",
    size="about 28 GB streamed (every 4th step of both runs), nothing kept but the rows",
    doc="docs/hop2.md",
    sources=(VT, TRSNS, TASKS),
    sections=("early against late", "contact with grading", "split by toolchain error", "bins of steps",
              "apt installs"),
    add_arguments=_arguments,
    fetch=lambda o: fetch(o.dataset, o.out, o.steps),
    iter_attempts=iter_attempts,
    scan=lambda o: scan(o.dataset, o.out, o.steps, o.data, o.tasks, o.jobs),
    report=lambda o: report([o.scan, *o.also], tuple(o.early), tuple(o.late), o.bin),
)
