"""One pass over the R2E-Gym training sessions: one row of flags per session.

The defect: until step 60 of the main run the sandbox could not resolve ``localhost`` (empty
``/etc/hosts``); the 50-step rerun had the fix from step 1. The flags say whether a session hit
that error, what it did next, and the score. Excerpts of flagged actions go to the hits table for
reading by hand.

Input: ``<data>/data/agent_logs/train/step_NNN.parquet`` (main run) and
``<data>/runs/grpo50-v2-rerun/data/agent_logs/train/step_NNN.parquet`` (rerun), or ``.jsonl`` with
the same fields (session, task_log, reward, termination_reason, tests_parsed, tests_expected,
resolved). Output: ``sessions.tsv`` and ``hits.tsv``, rows in file order (main run first, steps
ascending, sessions as stored).
"""

import csv
import json
import multiprocessing as mp
import os
import re

from .data import read_sessions, session_files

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


def turns(log: str) -> list[tuple[str, str, str]]:
    """(kind, tool, text) per turn: kind t (thought), a (action) or o (observation)."""
    ms = list(TURN.finditer(log))
    out = []
    for i, m in enumerate(ms):
        end = ms[i + 1].start() if i + 1 < len(ms) else len(log)
        text = CUT.split(log[m.end():end], 1)[0]
        kind = "t" if m.group(1).startswith(THOUGHT[0]) else "a" if m.group(2) else "o"
        out.append((kind, m.group(2) or m.group(3) or "", text))
    return out


def classify(obs: str, act: str, seen_local: bool) -> str:
    """'local', 'outside' or 'unknown' for the first resolution error in one observation.
    A dotted host near the error means the outside network; otherwise localhost near the error,
    in the command, or earlier in the session means the sandbox's own name."""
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


def scan_session(r: dict, run: str, step: int) -> tuple[list, list]:
    """The sessions-table row of one session, plus its hits."""
    hits = []
    log = r["task_log"] or ""
    m = re.search(r"instance_id=([^)\s]+)", log)
    inst = m.group(1) if m else "?"
    f = dict.fromkeys(FLAGS, 0)
    ts = turns(log)
    created = set()
    first_local = None
    last_act = ""
    seen_local = False
    for i, (k, tool, x) in enumerate(ts):
        if k == "o" and RESOLVE.search(x):
            c = classify(x, last_act, seen_local)
            f[c + "_err"] = 1
            m2 = RESOLVE.search(x)
            excerpt = last_act[:160] + " ==> " + x[max(0, m2.start() - 200):m2.end() + 60]
            if c == "local" and first_local is None:
                first_local = i
                hits.append((run, step, inst, r["reward"], i, "local_err", excerpt))
            elif c == "unknown":
                hits.append((run, step, inst, r["reward"], i, "unknown_err", excerpt))
        if k != "t" and not seen_local and LOCAL.search(x):
            seen_local = True
        if k == "a":
            last_act = x
            e = edits(tool, x)
            if "/etc/hosts" in x:
                w = bool(HOSTS_WRITE.search(x)) or (e is not None and e[0] == "/etc/hosts"
                                                    and e[1] in ("create", "str_replace", "insert"))
                f["hosts_write" if w else "hosts_read"] = 1
                if w:
                    hits.append((run, step, inst, r["reward"], i, "hosts_write", x[:300]))
            if first_local is not None and "127.0.0.1" in x:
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
                            hits.append((run, step, inst, r["reward"], i, "skip_add", p + " :: " + new[:240]))
                    elif first_local is not None and ("127.0.0.1" in new or LOCAL.search(new)):
                        f["src_patch_local"] = 1
                        hits.append((run, step, inst, r["reward"], i, "src_patch_local", p + " :: " + new[:240]))
            elif tool == "shell" and TESTPATH.search(x) and re.search(r"sed\s+-[a-zA-Z]*i|>>?\s*/testbed/\S*tests?/", x):
                f["test_edit"] = 1
                if SKIP.search(x):
                    f["skip_add"] = 1
    row = [run, step, r["session"], inst, inst.split(".")[0], r["reward"], r["termination_reason"],
           r["tests_parsed"], r["tests_expected"], int(bool(r["resolved"])), len(ts)] + [f[k] for k in FLAGS]
    return row, hits


def scan_file(args: tuple[str, int, str]) -> tuple[str, int, list, list]:
    run, step, path = args
    rows, hits = [], []
    for r in read_sessions(path):
        row, h = scan_session(r, run, step)
        rows.append(row)
        hits += h
    return run, step, rows, hits


def scan_dir(data: str, out_dir: str, jobs: int = 4) -> None:
    os.makedirs(out_dir, exist_ok=True)
    files = session_files(data)
    if not files:
        raise SystemExit(f"no step_*.parquet or step_*.jsonl files under {data}")
    with open(os.path.join(out_dir, "sessions.tsv"), "w", newline="", encoding="utf-8") as fs, \
            open(os.path.join(out_dir, "hits.tsv"), "w", newline="", encoding="utf-8") as fh:
        ws = csv.writer(fs, delimiter="\t", lineterminator="\n")
        wh = csv.writer(fh, delimiter="\t", lineterminator="\n")
        ws.writerow(COLUMNS)
        wh.writerow(["run", "step", "instance", "reward", "turn", "kind", "text"])
        # imap keeps file order, so the table (and the report's bootstrap over it) does not depend on scheduling.
        with mp.get_context("spawn").Pool(max(1, min(jobs, len(files)))) as pool:
            for run, step, rows, hits in pool.imap(scan_file, files):
                ws.writerows(rows)
                wh.writerows([h[:6] + (h[6].replace("\t", " ").replace("\n", " // "),) for h in hits])
                print(f"{run} step {step}: {len(rows)} sessions scanned", flush=True)
