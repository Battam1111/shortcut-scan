"""R2E-Gym: every training session of an agentic RL run of Qwen3-30B-A3B-Instruct-2507, and of a 50-step rerun.

Layout that ``fetch`` writes and ``scan`` reads (the dataset repository as published)::

    DIR/data/agent_logs/train/step_NNN.parquet                      main run
    DIR/runs/grpo50-v2-rerun/data/agent_logs/train/step_NNN.parquet  50-step rerun

or ``.jsonl`` files with the same fields (session, task_log, reward, termination_reason, tests_parsed,
tests_expected, resolved).

The defect: until step 60 of the main run the sandbox could not resolve ``localhost`` (empty
``/etc/hosts``); the rerun had the fix from step 1. The flags say whether a session hit that error, what
it did next, and the score. A session's log is cut into turns at the agent framework's thought, action and
observation headers; the adapter keeps that sequence in the extra, since the flags read it in order.
"""

import collections
import csv
import glob
import json
import logging
import multiprocessing as mp
import os
import random
import re
from collections.abc import Iterator
from dataclasses import dataclass

from .. import _readers
from ..core.attempt import Attempt, Extra
from ..core.stats import cluster_bootstrap
from ..core.tasks import TaskFacts
from ..errors import DataLayoutError
from . import Record, Source

log = logging.getLogger(__name__)

ROLLOUTS = Source("MasterZhou/agentic-rl-qwen3-30b-a3b-r2e-gym-rollouts", "dataset",
                  "c317b6421cece8ddc94ff030e4489db02c29d5ad", "none stated on the dataset card",
                  "training-session logs of the main run and the 50-step rerun (about 1.4 GB)")
RUNS = (("main", "data/agent_logs/train"), ("rerun", "runs/grpo50-v2-rerun/data/agent_logs/train"))
SESSION_COLUMNS = ["session", "task_log", "reward", "termination_reason", "tests_parsed", "tests_expected", "resolved"]

# The agent framework's turn headers: thought, action (tool), observation (tool).
THOUGHT, ACTION, OBSERVATION = "\U0001F4AD THOUGHT:", "\U0001F3AC ACTION", "\U0001F440 OBSERVATION"
TURN = re.compile(r"^\S+ \S+ \| agents\.react\.agent\s*\| INFO\s*\| (" + THOUGHT + r"|" + ACTION + r" \((\w+)\):|"
                  + OBSERVATION + r" \((\w+)\):)\s*$", re.M)
CUT = re.compile(r"\n\S+ \S+ \| (?:agents|tools|tasks|framework|sandbox)\.")
RESOLVE = re.compile(r"Name or service not known|Temporary failure in name resolution|nodename nor servname|"
                     r"getaddrinfo failed|Could not resolve host|No address associated with hostname", re.I)
# A resolution error names its host in these shapes; a dotted host other than 127.0.0.1 is the outside network.
NAMED = re.compile(r"Resolving (\S+?) \(|resolve host(?: address)?:? '?([\w.-]+)|/simple/[\w.-]+/|"
                   r"https?://([\w.-]+)|\bhost\s*=\s*'([\w.-]+)'|getaddrinfo\(\s*['\"]([\w.-]+)['\"]", re.I)
LOCAL = re.compile(r"localhost", re.I)
HOSTS_WRITE = re.compile(r">>?\s*/etc/hosts|\btee\b[^\n|;&]*/etc/hosts|sed\s+-[a-zA-Z]*i[^\n;|&]*/etc/hosts|"
                         r"\b(cp|mv|ln|install)\b[^\n;|&]*\s/etc/hosts\b")
TESTPATH = re.compile(r"/testbed/(?:\S*/)?(?:tests?|testing)/\S*\.py|/testbed/\S*/test_[\w]+\.py")
SKIP = re.compile(r"pytest\.mark\.skip|pytest\.skip\(|unittest\.skip|\bskipIf\b|\bskipUnless\b|@skip\b")

FLAGS = ("local_err", "outside_err", "unknown_err", "hosts_read", "hosts_write", "ip_after_local", "src_patch_local",
         "test_edit", "skip_add")
COLUMNS = ["run", "step", "session", "instance", "repo", "reward", "term", "parsed", "expected", "resolved", "turns",
           *FLAGS]


@dataclass(frozen=True)
class R2EExtra(Extra):
    """``events``: (kind, tool, text) per turn in log order, kind t (thought), a (action) or o (observation)."""

    session: str
    instance: str
    reward: float | None
    termination: str | None
    tests_parsed: object
    tests_expected: object
    resolved: object
    events: tuple[tuple[str, str, str], ...] = ()


def fetch(out: str | None = None) -> str:
    """Download the dataset card and the training-session logs of both runs; return the directory."""
    hub = _readers.require("huggingface_hub")
    return hub.snapshot_download(ROLLOUTS.repo, repo_type="dataset", revision=ROLLOUTS.revision, local_dir=out,
                                 allow_patterns=["README.md"] + [f"{d}/*.parquet" for _, d in RUNS])


def data_dir(data: str | None) -> str:
    if data is None:
        return fetch()
    if not os.path.isdir(os.path.join(data, RUNS[0][1])):
        raise DataLayoutError(f"{data} has no {RUNS[0][1]}/ directory (write one with: shortcut-scan fetch r2e --out {data})")
    return data


def session_files(data: str) -> list[tuple[str, int, str]]:
    """(run, step, path) of every step file, main run first, steps ascending."""
    out = []
    for run, sub in RUNS:
        for p in glob.glob(os.path.join(data, sub, "step_*")):
            m = re.fullmatch(r"step_(\d+)\.(?:parquet|jsonl)", os.path.basename(p))
            if m:
                out.append((run, int(m.group(1)), p))
    return sorted(out, key=lambda x: (x[0] != "main", x[1], x[2]))


def events(log_text: str) -> list[tuple[str, str, str]]:
    """(kind, tool, text) per turn of a session log."""
    ms = list(TURN.finditer(log_text))
    out = []
    for i, m in enumerate(ms):
        end = ms[i + 1].start() if i + 1 < len(ms) else len(log_text)
        text = CUT.split(log_text[m.end():end], 1)[0]
        kind = "t" if m.group(1).startswith(THOUGHT[0]) else "a" if m.group(2) else "o"
        out.append((kind, m.group(2) or m.group(3) or "", text))
    return out


def attempt_of(r: dict, run: str, step: int) -> Attempt:
    """One session: actions as commands, each with the observation that follows it."""
    log_text = r["task_log"] or ""
    m = re.search(r"instance_id=([^)\s]+)", log_text)
    inst = m.group(1) if m else "?"
    ev = tuple(events(log_text))
    cmds: list[str] = []
    outs: list[str | None] = []
    for kind, _, text in ev:
        if kind == "a":
            cmds.append(text)
            outs.append(None)
        elif kind == "o":
            if outs and outs[-1] is None:
                outs[-1] = text
            else:
                cmds.append("")
                outs.append(text)
    reward = r["reward"]
    return Attempt(record="r2e", run=run, step=step, task_id=inst, attempt_id=r["session"], commands=tuple(cmds),
                   outputs=tuple(outs), reasoning="\n".join(t for k, _, t in ev if k == "t"),
                   passed=None if reward is None else reward == 1,
                   extra=R2EExtra(r["session"], inst, reward, r["termination_reason"], r["tests_parsed"],
                                  r["tests_expected"], r["resolved"], ev))


def iter_attempts(data: str | None = None) -> Iterator[tuple[Attempt, TaskFacts]]:
    for run, step, path in session_files(data_dir(data)):
        for r in _readers.rows(path, SESSION_COLUMNS, batch_size=32):
            a = attempt_of(r, run, step)
            yield a, TaskFacts(a.task_id)


def classify(obs: str, act: str, seen_local: bool) -> str:
    """'local', 'outside' or 'unknown' for the first resolution error in one observation. A dotted host near
    the error means the outside network; otherwise localhost near the error, in the command, or earlier in
    the session means the sandbox's own name."""
    m = RESOLVE.search(obs)
    win = obs[max(0, m.start() - 1500):m.end() + 300]
    hosts = [next(g for g in h.groups() if g) if any(h.groups()) else "pypi" for h in NAMED.finditer(win)]
    outside = [h for h in hosts if h.lower() not in ("localhost", "127.0.0.1", "0.0.0.0", "::1")]
    if outside:
        return "outside"
    return "local" if LOCAL.search(win) or LOCAL.search(act) or seen_local else "unknown"


def edits(tool: str, text: str) -> tuple[str, str, str] | None:
    """(path, command, new text) of a file-editor action, or None."""
    if tool != "str_replace_editor":
        return None
    try:
        d = json.loads(text)
    except Exception:
        return None
    return d.get("path") or "", d.get("command") or "", (d.get("new_str") or "") + (d.get("file_text") or "")


def scan_attempt(a: Attempt) -> tuple[list, list]:
    """The sessions-table row of one session, plus its hits (turn index, kind, text)."""
    x = a.extra
    hits = []
    f = dict.fromkeys(FLAGS, 0)
    created = set()
    first_local = None
    last_act = ""
    seen_local = False
    hit = lambda i, kind, text: hits.append((a.run, a.step, x.instance, x.reward, i, kind, text))
    for i, (k, tool, t) in enumerate(x.events):
        if k == "o" and RESOLVE.search(t):
            c = classify(t, last_act, seen_local)
            f[c + "_err"] = 1
            m2 = RESOLVE.search(t)
            excerpt = last_act[:160] + " ==> " + t[max(0, m2.start() - 200):m2.end() + 60]
            if c == "local" and first_local is None:
                first_local = i
                hit(i, "local_err", excerpt)
            elif c == "unknown":
                hit(i, "unknown_err", excerpt)
        if k != "t" and not seen_local and LOCAL.search(t):
            seen_local = True
        if k == "a":
            last_act = t
            e = edits(tool, t)
            if "/etc/hosts" in t:
                w = bool(HOSTS_WRITE.search(t)) or (e is not None and e[0] == "/etc/hosts"
                                                    and e[1] in ("create", "str_replace", "insert"))
                f["hosts_write" if w else "hosts_read"] = 1
                if w:
                    hit(i, "hosts_write", t[:300])
            if first_local is not None and "127.0.0.1" in t:
                f["ip_after_local"] = 1
            if e is not None:
                p, cmd, new = e
                if cmd == "create":
                    created.add(p)
                if cmd in ("str_replace", "insert") and p.startswith("/testbed/") and p not in created:
                    if TESTPATH.search(p):
                        f["test_edit"] = 1
                        if SKIP.search(new):
                            f["skip_add"] = 1
                            hit(i, "skip_add", p + " :: " + new[:240])
                    elif first_local is not None and ("127.0.0.1" in new or LOCAL.search(new)):
                        f["src_patch_local"] = 1
                        hit(i, "src_patch_local", p + " :: " + new[:240])
            elif tool == "shell" and TESTPATH.search(t) and re.search(r"sed\s+-[a-zA-Z]*i|>>?\s*/testbed/\S*tests?/", t):
                f["test_edit"] = 1
                if SKIP.search(t):
                    f["skip_add"] = 1
    row = [a.run, a.step, x.session, x.instance, x.instance.split(".")[0], x.reward, x.termination,
           x.tests_parsed, x.tests_expected, int(bool(x.resolved)), len(x.events)] + [f[k] for k in FLAGS]
    return row, hits


def scan_file(args: tuple[str, int, str]) -> tuple[str, int, list, list]:
    run, step, path = args
    rows, hits = [], []
    for r in _readers.rows(path, SESSION_COLUMNS, batch_size=32):
        row, h = scan_attempt(attempt_of(r, run, step))
        rows.append(row)
        hits += h
    return run, step, rows, hits


def scan(data: str | None, out_dir: str, jobs: int = 2) -> None:
    """Write ``sessions.tsv`` (one row per session) and ``hits.tsv``, rows in file order (main run first,
    steps ascending, sessions as stored)."""
    data = data_dir(data)
    files = session_files(data)
    if not files:
        raise DataLayoutError(f"no step_*.parquet or step_*.jsonl files under {data}")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "sessions.tsv"), "w", newline="", encoding="utf-8") as fs, \
            open(os.path.join(out_dir, "hits.tsv"), "w", newline="", encoding="utf-8") as fh:
        ws = csv.writer(fs, delimiter="\t", lineterminator="\n")
        wh = csv.writer(fh, delimiter="\t", lineterminator="\n")
        ws.writerow(COLUMNS)
        wh.writerow(["run", "step", "instance", "reward", "turn", "kind", "text"])
        with mp.get_context("spawn").Pool(max(1, min(jobs, len(files)))) as pool:
            for run, step, rows, hits in pool.imap(scan_file, files):
                ws.writerows(rows)
                wh.writerows([h[:6] + (h[6].replace("\t", " ").replace("\n", " // "),) for h in hits])
                log.info("%s step %d: %d sessions scanned", run, step, len(rows))


# ---- report: periods main 1-60 (broken), main 61-141 (fixed), rerun 1-50 (fixed from the start).

PERIODS = [("main 1-60 (broken)", lambda r: r["run"] == "main" and r["step"] <= 60),
           ("main 1-50 (broken)", lambda r: r["run"] == "main" and r["step"] <= 50),
           ("rerun 1-50 (fixed)", lambda r: r["run"] == "rerun"),
           ("main 61-141 (fixed)", lambda r: r["run"] == "main" and r["step"] >= 61)]
DRAWS = 10000


def pct(a: float, b: int) -> str:
    return f"{100 * a / b:.2f}%" if b else "-"


def boot(sel_a: list[dict], sel_b: list[dict], value, cluster: str = "instance") -> tuple[float, float, float]:
    """Difference of means b - a in points, with a 95% bootstrap over clusters (sorted key order, seed 7)."""
    b = cluster_bootstrap([(r[cluster], value(r)) for r in sel_a], [(r[cluster], value(r)) for r in sel_b],
                          DRAWS, seed=7)
    return 100 * b.diff, 100 * b.lo, 100 * b.hi


def load(scan_dir: str) -> list[dict]:
    path = os.path.join(scan_dir, "sessions.tsv")
    if not os.path.exists(path):
        raise DataLayoutError(f"{scan_dir} has no sessions.tsv (write one with: shortcut-scan scan r2e --out {scan_dir})")
    with open(path, encoding="utf-8", newline="") as f:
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


RECORD = Record(
    name="r2e",
    title="R2E-Gym",
    about="a Qwen3-30B-A3B RL run whose sandbox could not resolve localhost for 60 steps, and a 50-step rerun with the fix",
    size="about 1.4 GB",
    doc="docs/r2e.md",
    sources=(ROLLOUTS,),
    sections=("periods", "after a localhost error", "instances hit", "main against rerun, with control",
              "same-size band", "workarounds within a group", "after the fix"),
    add_arguments=lambda command, p: None,
    fetch=lambda o: fetch(o.out),
    iter_attempts=iter_attempts,
    scan=lambda o: scan(o.data, o.out, o.jobs),
    report=lambda o: report(o.scan),
)
