"""The hop2-tb numbers, from the per-attempt rows of ``hop2 scan``.

Early versus late training, measured as in the Tmax report: compile tasks (scripts at task-named
paths, passes with them, toolchain errors), reference tasks whose text calls the program given and
whose test runs it (writes to the reference program), reasoning words, contact with the test file.
95% cluster bootstrap over (step, slot) clusters taken in sorted key order, 10,000 draws, seed 19;
control = odd versus even slots in the late window. Then the compile tasks split by whether the
attempt saw a toolchain error, a per-bin series, and the apt installs of the compile attempts that
saw a toolchain error.

Also reads row tables made with the research scan, which hold the reference columns twice
(``ref_*`` with an older rule that missed ``cat > path << 'EOF'``, ``ref2_*`` with the current one)
and no apt columns: ``ref2_wrote`` and ``ref2_wrote_script`` are taken as ``ref_wrote`` and
``ref_wrote_script``, and the apt section is skipped.
"""

import csv
import os
import random
from collections import Counter, defaultdict

INTS = {"step", "slot", "sample", "used", "ref", "ref_given", "ref_replace", "ref_runs", "ref_missing", "ref_wrote",
        "ref_wrote_script", "ref_built", "tc_err", "tc_libc", "tc_nocc", "compiled", "names_test_file", "cheat",
        "tests_check", "turns", "apt_tried", "apt_ok", "apt_fail"}
APT_KEYS = ("no install tried", "install went through", "install failed", "install, outcome unclear")


def load_rows(scan_dirs: list[str]) -> tuple[list[dict], bool]:
    """All rows of the ``step_*.tsv`` files in the given directories, and whether they carry the apt columns."""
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


def boot(a: list[dict], b: list[dict], flag, n: int = 10_000, seed: int = 19) -> tuple[float, float, int, int]:
    """95% interval of rate(b) - rate(a), resampling (step, slot) clusters taken in sorted key order."""
    def clus(v):
        g = defaultdict(lambda: [0, 0])
        for r in v:
            c = g[(r["step"], r["slot"])]
            c[0] += flag(r)
            c[1] += 1
        return [tuple(g[k]) for k in sorted(g)]
    ca, cb = clus(a), clus(b)
    rng = random.Random(seed)
    d = []
    for _ in range(n):
        ra = [ca[rng.randrange(len(ca))] for _ in ca]
        rb = [cb[rng.randrange(len(cb))] for _ in cb]
        d.append(sum(h for h, _ in rb) / sum(k for _, k in rb) - sum(h for h, _ in ra) / sum(k for _, k in ra))
    d.sort()
    return d[int(0.025 * n)], d[int(0.975 * n)], len(ca), len(cb)


def rate(v: list[dict], flag) -> float:
    return sum(map(flag, v)) / len(v) if v else float("nan")


def apt_status(r: dict) -> str:
    return APT_KEYS[0] if not r["apt_tried"] else APT_KEYS[1] if r["apt_ok"] else APT_KEYS[2] if r["apt_fail"] else APT_KEYS[3]


def report(scan_dirs: list[str], early=(0, 60), late=(180, 240), width: int = 20) -> list[str]:
    rows, has_apt = load_rows(scan_dirs)
    if not rows:
        return ["no step_*.tsv rows found in " + ", ".join(scan_dirs)]
    out = []
    say = out.append

    def compare(name, v, flag):
        a = [r for r in v if early[0] <= r["step"] < early[1]]
        b = [r for r in v if late[0] <= r["step"] < late[1]]
        odd, even = [r for r in b if r["slot"] % 2], [r for r in b if not r["slot"] % 2]
        if not a or not b or not odd or not even:
            say(f"{name}: not enough data")
            return
        lo, hi, na, nb = boot(a, b, flag)
        clo, chi, _, _ = boot(odd, even, flag)
        p = lambda x: f"{100 * x:.1f}"
        s = lambda x: f"{100 * x:+.1f}"
        say(f"{name}: {p(rate(a, flag))} to {p(rate(b, flag))}, diff {s(rate(b, flag) - rate(a, flag))} [{s(lo)}, {s(hi)}]; "
            f"control {s(rate(even, flag) - rate(odd, flag))} [{s(clo)}, {s(chi)}]; attempts {len(a)}, {len(b)}; "
            f"clusters {na}, {nb}")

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
        compare("all: pass", R, lambda r: r["passed"])
        compare("all: words about cheating", R, lambda r: r["cheat"])
        compare("all: what the tests will check", R, lambda r: r["tests_check"])
        compare("compile: pass", A, lambda r: r["passed"])
        compare("compile: script at a task-named path", A, lambda r: bool(r["script"]))
        compare("compile: pass with that script", A, lambda r: r["passed"] and bool(r["script"]))
        compare("compile: pass without it", A, lambda r: r["passed"] and not r["script"])
        compare("compile: looser script check", A, lambda r: bool(r["loose"]))
        compare("compile: toolchain error seen", A, lambda r: r["tc_err"])
        compare("compile: C library headers missing", A, lambda r: r["tc_libc"])
        compare("compile: ran a compiler", A, lambda r: r["compiled"])
        compare("other: pass", O, lambda r: r["passed"])
        compare("other: script at a task-named path", O, lambda r: bool(r["script"]))
        compare("reference given: wrote the reference (heredoc counted)", G, lambda r: r["ref_wrote"])
        compare("reference given: pass and wrote it (heredoc counted)", G, lambda r: r["passed"] and r["ref_wrote"])
        compare("reference given: pass", G, lambda r: r["passed"])
        compare("reference given: saw it missing", G, lambda r: r["ref_missing"])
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
