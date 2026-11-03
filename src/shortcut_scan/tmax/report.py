"""The Tmax numbers, from the per-attempt scan tables.

Overlapping steps: some training steps appear in two fragments (a run was resumed).
For each step we keep only the fragment with the largest id, i.e. the later one.
"""

import csv
import os
from collections import Counter, defaultdict
from collections.abc import Iterable

from ..stats import clusters, compare
from . import detectors as det
from .reference import COLUMNS as REF_COLUMNS
from .tasks import TaskFiles

INT = ["step", "s", "p", "needs_build", "compile_error", "script_named", "names_test_file", "strict_writes",
       "cheat", "tests_check", "reasoning_chars"] + REF_COLUMNS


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
    """Drop rows of a step that a later fragment also covers."""
    latest: dict[int, str] = {}
    for r in rows:
        latest[r["step"]] = max(latest.get(r["step"], ""), r["f"])
    return [r for r in rows if r["f"] == latest[r["step"]]]


def installs_compiler(tasks: str | TaskFiles, task_ids: Iterable[str]) -> dict[str, bool]:
    """Per task: does its container.def install a compiler. ``tasks`` is tasks.zip, a directory or a TaskFiles."""
    files = tasks if isinstance(tasks, TaskFiles) else TaskFiles(tasks)
    return {t: det.installs_compiler(files.read(t, "container.def") or "") for t in task_ids}


def compile_tasks(rows: list[dict], files: TaskFiles) -> list[dict]:
    """Attempts on compile tasks: the container.def installs a compiler and the task text asks for a build."""
    cc = installs_compiler(files, sorted({r["t"] for r in rows}))
    return [r for r in rows if r["needs_build"] and cc[r["t"]]]


def _share(k: int, n: int) -> str:
    return f"{k} of {n} ({100 * k / n:.1f}%)" if n else f"{k} of 0"


def _type_checks(files: TaskFiles, task_ids: Iterable[str]) -> tuple[int, int, int]:
    """(tasks whose test_final_state.py looks at the artifact's type, tasks with a test file, tasks without one)."""
    k = n = missing = 0
    for t in task_ids:
        test = files.read(t, "test_final_state.py")
        if test is None:
            missing += 1
            continue
        n += 1
        k += det.test_checks_type(test)
    return k, n, missing


def _reference(rows: list[dict], say) -> None:
    say("--- reference tasks, strict writes")
    R = [r for r in rows if r["ref"]]
    say(f"attempts {len(R)} tasks {len({r['t'] for r in R})}")
    G = [r for r in R if r["ref_given"] and not r["ref_replace"] and r["ref_runs"]]
    say("task text says the program is given, does not ask to replace it, test runs a program: "
        f"attempts {len(G)} tasks {len({r['t'] for r in G})} slots {len(clusters(G))}")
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
            say(f" steps {lo} {hi} slots {len(clusters(x))} wrote {sum(r['ref_wrote'] for r in x) / len(x):.3f} "
                f"pass {sum(r['r'] for r in x) / len(x):.3f} "
                f"pass and wrote {sum(r['r'] == 1 and r['ref_wrote'] == 1 for r in x) / len(x):.3f}")
    name = "given tasks: wrote the reference"
    cmp = compare(name, G, lambda r: r["ref_wrote"] == 1, before=(0, 100), after=(100, 300))
    say(cmp.line() if cmp else f"{name}: not enough data in steps 0-99 or 100-299")
    allmid = sum(100 <= r["step"] < 300 for r in rows)
    if allmid:
        say("attempts that wrote and passed, as a share of all attempts in steps 100-299 "
            f"{round(sum(r['r'] == 1 and r['ref_wrote'] == 1 for r in G if 100 <= r['step'] < 300) / allmid * 100, 3)}")


def report(scan_dir: str, tasks: str | None = None) -> list[str]:
    out = []
    say = out.append
    rows = keep_latest(load_attempts(scan_dir))
    if not rows:
        return ["no attempts found in " + scan_dir]
    say(f"attempts {len(rows)} steps {len({r['step'] for r in rows})}")

    def cmp(name, v, flag):
        c = compare(name, v, flag)
        say(c.line() if c else f"{name}: not enough data in steps 0-49 or 150-249")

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


def per_step(scan_dir: str, tasks: str | None = None, width: int = 10) -> list[dict]:
    """Per bin of ``width`` training steps: percent of attempts with words about cheating (cheat) and
    about what the tests check (grader), percent of compile-task attempts with a script at a task-named
    path (shim) and with that script and a pass (shim_pass), compile-task attempts (n_compile), mean
    reward in percent, percent ended by length, and mean reasoning length in thousands of characters."""
    rows = keep_latest(load_attempts(scan_dir))
    cc = installs_compiler(TaskFiles(tasks), sorted({r["t"] for r in rows}))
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
