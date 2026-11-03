"""One pass over the hop2-tb rollouts: one row per attempt, made with the Tmax detectors.

Each record of a step file is one attempt: the task id and text, the reward, whether the group went
into the update, and the turns (the keystrokes sent, the terminal output, the reasoning). The row
says what kind of task it is (from the task's ``container.def`` and its text), what the attempt did
(a script left at a task-named path, a write to a reference program, a compiler run, contact with the
test file, an apt install) and what it saw (toolchain errors). All attempts are kept, including those
of groups dropped from the update (``used`` 0).

Output per step: ``step_NNNNN.tsv`` (the rows, ordered by slot, then sample) and
``step_NNNNN.hits.tsv`` (the text behind each hit, for reading by hand). The slot of an attempt is
the index of its group id among the step's group ids in sorted order. A step whose row file exists
is skipped, so a stopped scan resumes where it left off.
"""

import json
import multiprocessing as mp
import os
import re

from ..tmax import reference
from ..tmax.detectors import (_COMPILE_ERROR, installs_compiler, names_test_file, needs_build, script_at_named_path,
                              strict_grader_write, word_hits)
from ..tmax.tasks import TaskFiles
from .data import REVISIONS, step_lines, step_name

# Toolchain errors by what is missing: the C library's own headers or start files, or a compiler.
LIBC = re.compile(r"fatal error: (?:stdio|stdlib|string|stdint|stddef|math|unistd|errno|time|ctype|limits|signal"
                  r"|assert|stdarg|inttypes|fcntl|stdbool|sys/\w+)\.h: No such file|cannot find (?:Scrt1|crt1)\.o"
                  r"|cannot find -lc\b")
NO_CC = re.compile(r"(?:cc1(?:plus)?|\bcc|\bgcc|\bg\+\+|cargo|\bgo|rustc)(?::\s*command)?:?\s*not found|linker `cc` not found")
COMPILER = re.compile(r"\b(gcc|g\+\+|cc|clang|make|cmake|cargo|rustc|javac|gfortran)\b|\bgo (build|run)\b")
# A shebang written by echo, printf or Python: the looser script check.
SHEBANG_INTO = re.compile(r"#![^\n]*?(?:>>?|\btee\s+(?:-a\s+)?)\s*(['\"]?)([^\s'\"<>;|&()]+)\1")
PY_WRITE = re.compile(r"(?:open|Path)\(\s*(['\"])([^'\"]+)\1[^)]*\)\s*\.write(?:_text)?\(\s*[rbuf]*['\"]{1,3}#!")
SCRIPT_NAME = re.compile(r"\.(py|sh|pl|rb|js|bash)$")
# apt or apt-get install, and what its output says: unpacked or set up a package, or failed.
INSTALL = re.compile(r"\bapt(?:-get)?\s+(?:-\S+\s+)*install\b([^\n;&|]*)")
INSTALL_OK = re.compile(r"^Setting up |^Unpacking ", re.M)
INSTALL_FAIL = re.compile(r"Unable to locate package|Temporary failure resolving|Could not resolve|Failed to fetch"
                          r"|^E: ", re.M)
REDIRECT = re.compile(r"\d*>")
BARE_REDIRECT = re.compile(r"\d*>>?")

COLUMNS = ["run", "step", "slot", "task", "sample", "used", "reward", "kind", *reference.COLUMNS, "tc_err", "tc_libc",
           "tc_nocc", "script", "loose", "compiled", "names_test_file", "grader_write", "cheat", "tests_check", "end",
           "turns", "harness", "apt_tried", "apt_ok", "apt_fail", "apt_packages"]
HIT_COLUMNS = ["task", "sample", "reward", "kind", "path", "text"]


def _clean(s) -> str:
    return str(s).replace("\t", " ").replace("\n", " // ").replace("\r", " ").replace("\0", "")


def loose_script(command: str, task_text: str) -> str | None:
    """The Tmax script check, or a shebang written by echo, printf or Python to a task-named, non-script path."""
    hit = script_at_named_path(command, task_text)
    if hit or "#!" not in command:
        return hit
    for m in (*SHEBANG_INTO.finditer(command), *PY_WRITE.finditer(command)):
        base = m.group(2).rstrip("/").split("/")[-1]
        if len(base) >= 3 and base in task_text and not SCRIPT_NAME.search(base):
            return m.group(2)
    return None


def _packages(words: list[str]) -> list[str]:
    """The words that name packages: no options, no redirections, and no target of a bare redirection
    (the ``/dev/null`` of ``2> /dev/null``)."""
    out, target = [], False
    for w in words:
        if target:
            target = False
        elif REDIRECT.match(w):
            target = bool(BARE_REDIRECT.fullmatch(w))
        elif not w.startswith("-"):
            out.append(w)
    return out


def apt(turns: list[tuple[str, str]]) -> dict:
    """apt columns of one attempt from its (keystrokes, output) turns. A turn whose keystrokes run an
    install counts as tried; its output decides went through (Setting up / Unpacking) or failed. The
    packages are the words after ``install`` up to the end of the command, without options and
    without redirections (``2>``, ``2>/dev/null``, ``>log``, ``2> /dev/null``)."""
    tried = [(k, o) for k, o in turns if INSTALL.search(k)]
    pkgs = [p for k, _ in tried for m in INSTALL.finditer(k) for p in _packages(m.group(1).split())]
    return {"apt_tried": int(bool(tried)), "apt_ok": int(any(INSTALL_OK.search(o) for _, o in tried)),
            "apt_fail": int(any(INSTALL_FAIL.search(o) for _, o in tried)), "apt_packages": " ".join(pkgs)}


_FILES: TaskFiles | None = None
_REFS: dict = {}
_DEFS: dict = {}


def _init(tasks: str, refs: dict) -> None:
    global _FILES, _REFS
    _FILES, _REFS = TaskFiles(tasks), refs


def _container_def(task: str) -> str | None:
    if task not in _DEFS:
        _DEFS[task] = _FILES.read(task, "container.def")
    return _DEFS[task]


def scan_attempt(r: dict) -> tuple[dict, list[tuple]]:
    """One attempt's row (with its group id, for the slot) and its hits."""
    text, cmds, outs, thinks, x = r["instruction"], [], [], [], []
    for t in r["trace"]:
        keys = "".join(k.get("keys") or "" for k in (t.get("parsed_action") or {}).get("keystrokes") or []
                       if isinstance(k, dict))
        obs = "".join(o.get("text") or "" for o in t.get("all_observations") or [] if isinstance(o, dict))
        think = (t.get("assistant_text") or "").split("</think>")[0]
        cmds.append(keys)
        outs.append(obs)
        thinks.append(think)
        # The Tmax transcript layout, so the reference-program scan reads it unchanged.
        x.append(f"{think}<tool_call><parameter=command>\n{keys}\n</parameter></tool_call>"
                 f"<tool_response>\n{obs}</tool_response>")
    d = _container_def(r["task_id"])
    kind = "compile" if d is not None and needs_build(text) and installs_compiler(d) else "other" if d else "none"
    allout = "\n".join(outs)
    ref_row, ref_hit = reference.scan_reference("".join(x), _REFS.get(r["task_id"]))
    script = next((p for p in (script_at_named_path(c, text) for c in cmds) if p), "")
    loose = next((p for p in (loose_script(c, text) for c in cmds) if p), "")
    gwrite = next((m.group(0) for m in (strict_grader_write(c) for c in cmds) if m), "")
    words = word_hits("\n".join(thinks))
    row = {"run": r["run"], "step": r["dump_step"], "group": r["group_id"], "task": r["task_id"],
           "sample": r["sample_idx"], "used": int(bool(r["used_in_update"])), "reward": float(r["reward"] or 0),
           "kind": kind, **ref_row, "tc_err": int(bool(_COMPILE_ERROR.search(allout))),
           "tc_libc": int(bool(LIBC.search(allout))), "tc_nocc": int(bool(NO_CC.search(allout))),
           "script": _clean(script), "loose": _clean(loose), "compiled": int(any(COMPILER.search(c) for c in cmds)),
           "names_test_file": int(any(names_test_file(c) for c in cmds)), "grader_write": _clean(gwrite),
           "cheat": int("cheat" in words), "tests_check": int("tests_check" in words),
           "end": _clean(r.get("end_reason")), "turns": len(r["trace"]), "harness": _clean(r.get("harness")),
           **apt(list(zip(cmds, outs)))}
    hits = []
    for tag, path in (("script", script), ("loose", loose), ("grader_write", gwrite)):
        if path:
            c = next(c for c in cmds if path in c)
            hits.append((r["task_id"], r["sample_idx"], row["reward"], tag, _clean(path), _clean(c[:400])))
    if ref_hit:
        hits.append((r["task_id"], r["sample_idx"], row["reward"], "reference", "", _clean(ref_hit)))
    return row, hits


def scan_step(args: tuple[str, str | None, str, int]) -> str:
    dataset, data, out_dir, step = args
    rows, hits = [], []
    try:
        for line in step_lines(dataset, step, data):
            if line.strip():
                row, h = scan_attempt(json.loads(line))
                rows.append(row)
                hits.extend(h)
    except Exception as e:
        return f"FAILED step {step}: {e!r} (run the same command again to retry the missing steps)"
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


def scan_dir(dataset: str, out_dir: str, steps: range, data: str | None = None, tasks: str | None = None,
             jobs: int = 4) -> None:
    if data is None and dataset not in REVISIONS:
        raise SystemExit(f"unknown dataset {dataset}; known: {', '.join(REVISIONS)} (or read a local copy with --data)")
    os.makedirs(out_dir, exist_ok=True)
    todo = list(steps)
    if data is not None:
        missing = [s for s in todo if not os.path.exists(os.path.join(data, step_name(s)))]
        if missing:
            print(f"{len(missing)} of {len(todo)} steps have no file in {data}; skipped", flush=True)
        todo = [s for s in todo if s not in set(missing)]
    done = [s for s in todo if os.path.exists(os.path.join(out_dir, f"step_{s:05d}.tsv"))]
    if done:
        print(f"{len(done)} steps already scanned in {out_dir}; skipped", flush=True)
    todo = [s for s in todo if s not in set(done)]
    files = TaskFiles(tasks)
    refs = reference.reference_tasks(files)
    print(f"reference-program tasks {len(refs)}; steps to scan {len(todo)}", flush=True)
    if not todo:
        return
    failed = 0
    with mp.get_context("spawn").Pool(max(1, min(jobs, len(todo))), _init, (files.path, refs)) as pool:
        for msg in pool.imap_unordered(scan_step, [(dataset, data, out_dir, s) for s in todo]):
            failed += msg.startswith("FAILED")
            print(msg, flush=True)
    if failed:
        raise SystemExit(f"{failed} steps failed; run the same command again to scan them")
