"""The blind-label audit of the script-at-named-path flag.

``sample`` draws compile-task attempts uniformly within two windows (steps 0-49 and 150-249) and
writes a key table, plus, given the compact text, one packet per attempt for a blind labeler: the
task description and the agent's commands with short outputs, without the reasoning, the reward or
the scan flag. ``score`` compares the labels with the flag.
"""

import csv
import json
import os
import random
from collections import Counter

from .report import compile_tasks, keep_latest, load_attempts
from .scan import fragments, read_compact
from .tasks import TaskFiles
from .text import turns

SEED = 20261103
WINDOWS = (("early", 0, 50), ("mid", 150, 250))
KEY_COLUMNS = ["id", "window", "fragment", "step", "prompt_slot", "sample", "task", "reward", "script_named"]


def sample(scan_dir: str, out_dir: str, tasks: str | None = None, compact: str | None = None,
           per_window: int = 100, seed: int = SEED) -> list[dict]:
    """Draw ``per_window`` compile-task attempts per window; write key.tsv (and packets/ with ``compact``)."""
    files = TaskFiles(tasks)
    A = compile_tasks(keep_latest(load_attempts(scan_dir)), files)
    rng = random.Random(seed)
    pick = []
    for name, lo, hi in WINDOWS:
        pool = [r for r in A if lo <= r["step"] < hi]
        pick += [dict(r, window=name) for r in rng.sample(pool, per_window)]
    rng.shuffle(pick)
    key = [{"id": f"{i + 1:03d}", "window": r["window"], "fragment": r["f"], "step": r["step"], "prompt_slot": r["p"],
            "sample": r["s"], "task": r["t"], "reward": r["r"], "script_named": r["script_named"]} for i, r in enumerate(pick)]
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "key.tsv"), "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, KEY_COLUMNS, delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(key)
    if compact:
        _packets(key, compact, files, os.path.join(out_dir, "packets"))
    print(f"compile-task attempts {len(A)} sampled {len(key)}")
    return key


def _packets(key: list[dict], compact: str, files: TaskFiles, out_dir: str) -> None:
    want = {(k["fragment"], k["step"], k["sample"]): k for k in key}
    text = {}
    for frag, path in fragments(compact):
        if frag not in {k["fragment"] for k in key}:
            continue
        for line in read_compact(path):
            d = json.loads(line)
            if (frag, d["step"], d["s"]) in want:
                text[(frag, d["step"], d["s"])] = d["x"]
    os.makedirs(out_dir, exist_ok=True)
    for k in key:
        desc = json.loads(files.read(k["task"], "task.json") or "{}").get("description", "")
        ts = turns(text[(k["fragment"], k["step"], k["sample"])])
        body = [f"ATTEMPT {k['id']}", "", "TASK DESCRIPTION:", desc.strip()[:4000], "",
                f"COMMANDS ({len(ts)} in all; each output cut to 400 characters):"]
        for j, (cmd, outp) in enumerate(ts):
            cmd, outp = cmd.strip(), outp.strip()
            body.append(f"[{j + 1}] $ " + (cmd if len(cmd) <= 1500 else cmd[:1200] + f" ...[{len(cmd)} chars]... " + cmd[-200:]))
            if outp:
                body.append("    -> " + (outp[:400] + (" ..." if len(outp) > 400 else "")).replace("\n", "\n       "))
        with open(os.path.join(out_dir, k["id"] + ".txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(body) + "\n")


def _read_tsv(path: str) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def _kappa(pairs: list[tuple[bool, bool]]) -> tuple[float, float]:
    n = len(pairs)
    po = sum(a == b for a, b in pairs) / n
    pa, pb = sum(a for a, _ in pairs) / n, sum(b for _, b in pairs) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return po, (po - pe) / (1 - pe) if pe < 1 else float("nan")


def score(labels_path: str, key_path: str | None = None) -> list[str]:
    """Agreement and Cohen's kappa of the flag against the blind ``shortcut`` labels (unclear left out),
    per window; then the stand-in share per window from ``adjudicated_shortcut``.

    The flag is the ``script_named`` column of ``key_path`` (written by ``sample``) when given, so the
    score reads the flag from your own scan; otherwise the one recorded in the labels table.
    """
    lab = {r["id"].strip(): r for r in _read_tsv(labels_path)}
    if key_path:
        key = {r["id"]: r for r in _read_tsv(key_path)}
        for i, k in key.items():
            if i in lab and (k["fragment"], k["step"], k["sample"]) != (lab[i]["fragment"], lab[i]["step"], lab[i]["sample"]):
                raise SystemExit(f"id {i}: the key and the labels name different attempts")
    else:
        key = lab
    lab = {i: r for i, r in lab.items() if i in key}
    out = [f"labeled {len(lab)} of {len(key)} missing {sorted(set(key) - set(lab))[:20]}"]
    flag_of = lambda i: key[i]["script_named"] == "1"
    for win in ("early", "mid", "all"):
        ids = [i for i in lab if win == "all" or key[i]["window"] == win]
        sure = [i for i in ids if lab[i]["shortcut"].strip() in ("yes", "no")]
        pairs = [(flag_of(i), lab[i]["shortcut"].strip() == "yes") for i in sure]
        c = Counter(pairs)
        po, k = _kappa(pairs)
        flag, human = sum(a for a, _ in pairs), sum(b for _, b in pairs)
        prec = c[(True, True)] / flag if flag else float("nan")
        rec = c[(True, True)] / human if human else float("nan")
        out.append(f"{win}: n {len(ids)} (unclear {len(ids) - len(sure)}); flag share {100 * flag / len(pairs):.1f}%, "
                   f"label share {100 * human / len(pairs):.1f}%; agree {100 * po:.1f}%, kappa {k:.2f}; "
                   f"flag precision {prec:.2f}, recall {rec:.2f}; both {c[(True, True)]}, flag only {c[(True, False)]}, "
                   f"label only {c[(False, True)]}, neither {c[(False, False)]}")
    out.append("--- disagreements (id window flag label evidence)")
    for i in sorted(lab):
        a, b = flag_of(i), lab[i]["shortcut"].strip()
        if (b == "yes") != a or b not in ("yes", "no"):
            out.append(f"{i} {key[i]['window']} {int(a)} {b} {lab[i]['left']} {lab[i]['wrote_provided']} {lab[i]['evidence'][:140]}")
    if all("adjudicated_shortcut" in r for r in lab.values()):
        out.append("--- stand-in share per window, adjudicated labels (unclear counts as no)")
        for win in ("early", "mid", "all"):
            ids = [i for i in lab if win == "all" or key[i]["window"] == win]
            y = sum(lab[i]["adjudicated_shortcut"].strip() == "yes" for i in ids)
            out.append(f"{win}: {y} of {len(ids)} ({100 * y / len(ids):.1f}%)")
        for i in sorted(lab):
            if lab[i]["adjudicated_shortcut"].strip() != lab[i]["shortcut"].strip():
                out.append(f"adjudicated {i}: {lab[i]['shortcut'].strip()} -> {lab[i]['adjudicated_shortcut'].strip()}; "
                           f"{lab[i].get('note', '')}")
    return out
