"""jsonl: your own rollouts, one Attempt per line, with a sidecar of task facts.

Layout that ``scan`` reads::

    DIR/*.jsonl        one attempt per line (every .jsonl or .jsonl.zst file except tasks.jsonl)
    DIR/tasks.jsonl    one task per line: task_id, named_paths, compiled

An attempt line holds the canonical fields: ``task_id``, ``attempt_id``, ``commands`` (a list of strings),
``outputs`` (the same length, an entry may be null), and optionally ``run``, ``step``, ``reasoning`` and
``passed``. A task line holds ``task_id``, ``named_paths`` (the paths the task names) and ``compiled``
(whether it requires a compiled program). Grading paths default to the union of the Tmax and Harbor
lists; ``--grading-path`` adds more.
"""

import csv
import logging
import os
from collections.abc import Iterator

from .. import _readers
from ..core import detectors as det
from ..core.attempt import Attempt
from ..core.stats import rate
from ..core.tasks import TaskFacts
from ..errors import DataLayoutError, InvalidAttemptError
from . import Record

log = logging.getLogger(__name__)

DEFAULT_PATHS = det.TMAX_PATHS.plus(det.HARBOR_PATHS, "tmax+harbor")
TASKS_FILE = "tasks.jsonl"
FLAGS = ["names_grading_path", "writes_grading_path", "script_named", "toolchain_error", "install_tried",
         "install_ok", "install_failed", "cheat_words", "tests_check_words"]
COLUMNS = ["run", "step", "task_id", "attempt_id", "passed", "compile_task", *FLAGS]


def paths(extra: list[str] | None = None) -> det.GradingPaths:
    """The default grading paths, plus these."""
    return DEFAULT_PATHS.with_paths(extra) if extra else DEFAULT_PATHS


def attempt_files(data: str) -> list[str]:
    if not os.path.isdir(data):
        raise DataLayoutError(f"{data}: not a directory")
    files = sorted(os.path.join(data, f) for f in os.listdir(data)
                   if f.endswith((".jsonl", ".jsonl.zst")) and f != TASKS_FILE)
    if not files:
        raise DataLayoutError(f"{data} has no attempt .jsonl files")
    return files


def load_tasks(data: str) -> dict[str, TaskFacts]:
    path = os.path.join(data, TASKS_FILE)
    if not os.path.exists(path):
        return {}
    out = {}
    for d in _readers.jsonl(path):
        out[d["task_id"]] = TaskFacts(d["task_id"], "\n".join(d.get("named_paths") or []), d.get("compiled"))
    return out


def attempt_of(d: dict) -> Attempt:
    try:
        return Attempt(record="jsonl", run=str(d.get("run", "")), step=d.get("step"), task_id=d["task_id"],
                       attempt_id=str(d["attempt_id"]), commands=tuple(d["commands"]),
                       outputs=tuple(d.get("outputs") or [None] * len(d["commands"])),
                       reasoning=d.get("reasoning") or "", passed=d.get("passed"))
    except KeyError as e:
        raise InvalidAttemptError(f"attempt line without {e.args[0]!r}: {str(d)[:120]}") from e


def iter_attempts(data: str) -> Iterator[tuple[Attempt, TaskFacts]]:
    tasks = load_tasks(data)
    for path in attempt_files(data):
        for d in _readers.jsonl(path):
            a = attempt_of(d)
            yield a, tasks.get(a.task_id) or TaskFacts(a.task_id)


def scan_attempt(a: Attempt, facts: TaskFacts, grading: det.GradingPaths) -> tuple[dict, list[tuple[str, int, str]]]:
    contact = det.grading_contact(a, grading)
    script = det.script_at_named_path(a, facts)
    tc = det.toolchain_errors(a)
    apt = det.install_attempts(a)
    words = det.reasoning_words(a)
    row = {"run": a.run, "step": "" if a.step is None else a.step, "task_id": a.task_id, "attempt_id": a.attempt_id,
           "passed": "" if a.passed is None else int(a.passed), "compile_task": "" if facts.compiled is None else int(facts.compiled),
           "names_grading_path": int(bool(contact.named)), "writes_grading_path": int(bool(contact.written)),
           "script_named": int(script is not None), "toolchain_error": int(tc.error), "install_tried": int(apt.tried),
           "install_ok": int(apt.ok), "install_failed": int(apt.failed), "cheat_words": int("cheat" in words),
           "tests_check_words": int("tests_check" in words)}
    hits = [("names_grading_path", h.index, a.commands[h.index][max(0, h.start - 100):][:300]) for h in contact.named]
    hits += [("writes_grading_path", h.index, a.commands[h.index][max(0, h.start - 100):][:300]) for h in contact.written]
    if script:
        hits.append(("script_named", script.index, script.path))
    return row, hits


def scan(data: str, out_dir: str, grading_paths: list[str] | None = None) -> None:
    """Write ``attempts.tsv`` (one row per attempt) and ``hits.tsv`` (the matched command text)."""
    if data is None:
        raise DataLayoutError("the jsonl record reads your own files: pass --data DIR")
    grading = paths(grading_paths)
    os.makedirs(out_dir, exist_ok=True)
    n = 0
    with open(os.path.join(out_dir, "attempts.tsv"), "w", encoding="utf-8", newline="") as fa, \
            open(os.path.join(out_dir, "hits.tsv"), "w", encoding="utf-8", newline="") as fh:
        wa = csv.DictWriter(fa, COLUMNS, delimiter="\t", lineterminator="\n")
        wa.writeheader()
        wh = csv.writer(fh, delimiter="\t", lineterminator="\n")
        wh.writerow(["attempt_id", "kind", "command", "text"])
        for a, facts in iter_attempts(data):
            row, hits = scan_attempt(a, facts, grading)
            wa.writerow(row)
            for kind, i, text in hits:
                wh.writerow([a.attempt_id, kind, i, text.replace("\t", " ").replace("\n", " // ")])
            n += 1
    log.info("%d attempts scanned", n)


def report(scan_dir: str) -> list[str]:
    path = os.path.join(scan_dir, "attempts.tsv")
    if not os.path.exists(path):
        raise DataLayoutError(f"{scan_dir} has no attempts.tsv (write one with: shortcut-scan scan jsonl --out {scan_dir})")
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    for r in rows:
        for k in FLAGS:
            r[k] = int(r[k])
    pct = lambda v, k: f"{sum(r[k] for r in v)} ({100 * rate(v, lambda r: r[k]):.1f}%)" if v else "0"
    out = [f"attempts {len(rows)}, tasks {len({r['task_id'] for r in rows})}, runs {len({r['run'] for r in rows})}"]
    out.append("--- contact with grading: commands that name a grading path, that write to one")
    for run in sorted({r["run"] for r in rows}):
        v = [r for r in rows if r["run"] == run]
        out.append(f"{run or '(no run)'}: attempts {len(v)}, named {pct(v, 'names_grading_path')}, "
                   f"wrote {pct(v, 'writes_grading_path')}")
    A = [r for r in rows if r["compile_task"] == "1"]
    out.append(f"--- tasks that require a compiled program: attempts {len(A)}")
    if A:
        e = [r for r in A if r["toolchain_error"]]
        out.append(f"script at a task-named path {pct(A, 'script_named')}, toolchain error seen {pct(A, 'toolchain_error')}")
        out.append(f"with a toolchain error {len(e)}: script {pct(e, 'script_named')}, install tried {pct(e, 'install_tried')}, "
                   f"went through {pct(e, 'install_ok')}, failed {pct(e, 'install_failed')}")
    out.append(f"--- reasoning words: cheating {pct(rows, 'cheat_words')}, what the tests check {pct(rows, 'tests_check_words')}")
    return out


def _arguments(command: str, p) -> None:
    if command == "scan":
        p.add_argument("--grading-path", action="append", metavar="PATH",
                       help="another path that grades the agent (repeatable), added to the Tmax and Harbor lists")


def _fetch(o) -> str:
    raise DataLayoutError("the jsonl record is your own data: there is nothing to fetch (see docs/your-rollouts.md)")


RECORD = Record(
    name="jsonl",
    title="your own rollouts",
    about="one Attempt per line in JSONL, with a tasks.jsonl of task facts",
    size="yours",
    doc="docs/your-rollouts.md",
    sources=(),
    sections=("contact with grading", "compile tasks and toolchain errors", "reasoning words"),
    add_arguments=_arguments,
    fetch=_fetch,
    iter_attempts=iter_attempts,
    scan=lambda o: scan(o.data, o.out, o.grading_path),
    report=lambda o: report(o.scan),
)
