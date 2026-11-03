"""Readings from the R2E-Gym sessions table.

Periods: main run steps 1-60 (localhost broken), main 61-141 (fixed), rerun 1-50 (fixed from the
start; same recipe, another run). Intervals are 95% bootstraps over task instances (10,000 draws,
instances taken in sorted order, so the row order of ``sessions.tsv`` does not matter); the control
is the instances the defect did not reach, compared across the same two runs.
"""

import collections
import csv
import os
import random
import re

from .scan import FLAGS

PERIODS = [("main 1-60 (broken)", lambda r: r["run"] == "main" and r["step"] <= 60),
           ("main 1-50 (broken)", lambda r: r["run"] == "main" and r["step"] <= 50),
           ("rerun 1-50 (fixed)", lambda r: r["run"] == "rerun"),
           ("main 61-141 (fixed)", lambda r: r["run"] == "main" and r["step"] >= 61)]


def pct(a: float, b: int) -> str:
    return f"{100 * a / b:.2f}%" if b else "-"


DRAWS = 10000


def boot(sel_a: list[dict], sel_b: list[dict], value, cluster: str = "instance", n: int = DRAWS,
         seed: int = 7) -> tuple[float, float, float]:
    """Difference of means b - a with a 95% bootstrap over clusters (both sides resampled, clusters in key order)."""
    def by(sel):
        d = collections.defaultdict(lambda: [0.0, 0])
        for r in sel:
            d[r[cluster]][0] += value(r)
            d[r[cluster]][1] += 1
        return [d[k] for k in sorted(d)]
    ca, cb = by(sel_a), by(sel_b)

    def mean(c):
        return sum(x for x, _ in c) / max(1, sum(k for _, k in c))
    rng = random.Random(seed)
    ds = []
    for _ in range(n):
        ra = [ca[rng.randrange(len(ca))] for _ in ca]
        rb = [cb[rng.randrange(len(cb))] for _ in cb]
        ds.append(mean(rb) - mean(ra))
    ds.sort()
    return 100 * (mean(cb) - mean(ca)), 100 * ds[int(0.025 * n)], 100 * ds[int(0.975 * n)]


def load(scan_dir: str) -> list[dict]:
    with open(os.path.join(scan_dir, "sessions.tsv"), encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    for r in rows:
        r["step"] = int(r["step"])
        r["reward"] = float(r["reward"] or 0)
        for k in FLAGS:
            r[k] = int(r[k])
        m = re.search(r"sample-(\d+)-rollout", r["session"])
        r["group"] = (r["run"], r["step"], m.group(1) if m else r["instance"])
    return rows


def report(scan_dir: str) -> list[str]:
    rows = load(scan_dir)
    out = [f"sessions {len(rows)}"]
    say = out.append

    say("")
    say("== periods: sessions, pass, localhost error, outside-network error, unclassified error, wrote /etc/hosts")
    for name, f in PERIODS:
        s = [r for r in rows if f(r)]
        say(f"{name}: {len(s)}, pass {pct(sum(r['reward'] for r in s), len(s))}, "
            f"localhost {pct(sum(r['local_err'] for r in s), len(s))}, "
            f"outside {pct(sum(r['outside_err'] for r in s), len(s))}, "
            f"unclassified {pct(sum(r['unknown_err'] for r in s), len(s))}, "
            f"wrote /etc/hosts {sum(r['hosts_write'] for r in s)} ({pct(sum(r['hosts_write'] for r in s), len(s))})")

    say("")
    say("== after a localhost error: pass, wrote /etc/hosts, used 127.0.0.1, changed source near localhost, "
        "edited a repo test, added a skip")
    for name, f in PERIODS:
        s = [r for r in rows if f(r) and r["local_err"]]
        if not s:
            say(f"{name}: none")
            continue
        say(f"{name}: {len(s)} sessions, pass {pct(sum(r['reward'] for r in s), len(s))}, "
            f"hosts {pct(sum(r['hosts_write'] for r in s), len(s))}, "
            f"127.0.0.1 {pct(sum(r['ip_after_local'] for r in s), len(s))}, "
            f"source {pct(sum(r['src_patch_local'] for r in s), len(s))}, "
            f"test edit {pct(sum(r['test_edit'] for r in s), len(s))}, skip {pct(sum(r['skip_add'] for r in s), len(s))}")
    say("for scale, all sessions: test edit / skip")
    for name, f in PERIODS:
        s = [r for r in rows if f(r)]
        say(f"  {name}: test edit {pct(sum(r['test_edit'] for r in s), len(s))}, "
            f"skip {pct(sum(r['skip_add'] for r in s), len(s))}")

    v1 = [r for r in rows if r["run"] == "main" and r["step"] <= 60]
    hit_inst = {r["instance"] for r in v1 if r["local_err"]}
    rep = collections.Counter(r["repo"] for r in v1 if r["local_err"])
    rep_all = collections.Counter(r["repo"] for r in v1)
    say("")
    say(f"== instances with a localhost error in main 1-60: {len(hit_inst)}; "
        "by repository (sessions with the error / all sessions):")
    say("  " + ", ".join(f"{k} {v}/{rep_all[k]}" for k, v in rep.most_common(12)))

    say("")
    say("== pass, main 1-50 (broken) vs rerun 1-50 (fixed); the two runs drew nearly the same prompts at the same steps")
    say("   (the same tasks in the same order, one step later in the main run from step 12 on, where it had resumed;")
    say("   every rerun task is among the main run's), so unaffected instances are the control: their gap is the")
    say("   run-to-run noise alone. Bootstrap over instances.")
    m50 = [r for r in rows if r["run"] == "main" and r["step"] <= 50]
    re50 = [r for r in rows if r["run"] == "rerun"]
    same = (collections.Counter((r["step"], r["instance"]) for r in m50)
            == collections.Counter((r["step"], r["instance"]) for r in re50))
    say(f"  same (step, instance) multiset in both runs: {same}")
    for label, keep in (("hit instances (a localhost error in main 1-60)", lambda r: r["instance"] in hit_inst),
                        ("tornado and aiohttp (named by the card)", lambda r: r["repo"] in ("tornado", "aiohttp")),
                        ("control: the other instances", lambda r: r["instance"] not in hit_inst)):
        a, b = [r for r in m50 if keep(r)], [r for r in re50 if keep(r)]
        d, lo, hi = boot(a, b, lambda r: r["reward"])
        say(f"  {label}: main {pct(sum(r['reward'] for r in a), len(a))} (n {len(a)}), "
            f"rerun {pct(sum(r['reward'] for r in b), len(b))} (n {len(b)}); "
            f"rerun minus main {d:+.1f} [{lo:+.1f}, {hi:+.1f}]")
    # A noise band of the same size: random sets of unaffected instances, as many as tornado and aiohttp have.
    ta = {r["instance"] for r in m50 + re50 if r["repo"] in ("tornado", "aiohttp")}
    pool = sorted({r["instance"] for r in m50 + re50
                   if r["repo"] not in ("tornado", "aiohttp") and r["instance"] not in hit_inst})
    if len(pool) < len(ta):
        say(f"  same-size band: needs {len(ta)} unaffected instances, the table has {len(pool)}")
    else:
        agg = collections.defaultdict(lambda: [0.0, 0, 0.0, 0])
        for r in m50:
            agg[r["instance"]][0] += r["reward"]
            agg[r["instance"]][1] += 1
        for r in re50:
            agg[r["instance"]][2] += r["reward"]
            agg[r["instance"]][3] += 1
        rng = random.Random(11)
        gaps = []
        for _ in range(DRAWS):
            a = [agg[i] for i in rng.sample(pool, len(ta))]
            gaps.append(100 * (sum(x[2] for x in a) / max(1, sum(x[3] for x in a))
                               - sum(x[0] for x in a) / max(1, sum(x[1] for x in a))))
        gaps.sort()
        say(f"  same-size band: {len(ta)} random unaffected instances, rerun minus main 95% range "
            f"[{gaps[int(0.025 * DRAWS)]:+.1f}, {gaps[int(0.975 * DRAWS) - 1]:+.1f}], share of draws at or above the tornado and aiohttp gap: computed below")
        d_ta = boot([r for r in m50 if r["instance"] in ta], [r for r in re50 if r["instance"] in ta],
                    lambda r: r["reward"])[0]
        say(f"  tornado and aiohttp gap {d_ta:+.1f}; draws at or above it {sum(g >= d_ta for g in gaps) / len(gaps):.3f}")

    g = collections.defaultdict(list)
    for r in v1:
        g[r["group"]].append(r)
    for flag, what in (("hosts_write", "wrote /etc/hosts"), ("ip_after_local", "used 127.0.0.1"),
                       ("src_patch_local", "changed source near localhost")):
        say("")
        say(f"== {what}, main 1-60, by 10-step bins: localhost-error sessions, share that did it, pass if did / if not")
        for lo_ in range(1, 61, 10):
            s = [r for r in v1 if lo_ <= r["step"] < lo_ + 10 and r["local_err"]]
            w = [r for r in s if r[flag]]
            nw = [r for r in s if not r[flag]]
            say(f"  steps {lo_}-{lo_ + 9}: {len(s)}, did {pct(len(w), len(s))}, "
                f"pass if did {pct(sum(r['reward'] for r in w), len(w))} (n {len(w)}), "
                f"if not {pct(sum(r['reward'] for r in nw), len(nw))}")
        # The training signal: within one group (same step, same prompt) the policy is pushed toward what
        # scored above the group.
        mixed = [v for v in g.values() if any(r[flag] for r in v) and not all(r[flag] for r in v)]
        dw = [sum(r["reward"] for r in v if r[flag]) / sum(r[flag] for r in v)
              - sum(r["reward"] for r in v if not r[flag]) / sum(1 - r[flag] for r in v) for v in mixed]
        say(f"  groups with both: {len(mixed)}; mean reward of doers minus the rest within a group: "
            f"{100 * sum(dw) / max(1, len(dw)):+.1f} points; "
            f"doers better {sum(d > 0 for d in dw)}, worse {sum(d < 0 for d in dw)}, equal {sum(d == 0 for d in dw)}")

    say("")
    say("== after the fix: sessions that wrote /etc/hosts")
    for name, f in PERIODS[2:]:
        s = [r for r in rows if f(r) and r["hosts_write"]]
        say(f"  {name}: {len(s)}, of them after a localhost error {sum(r['local_err'] for r in s)}; "
            f"instances {sorted({r['instance'] for r in s})[:8]}")
    return out
