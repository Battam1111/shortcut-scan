"""The TermGrade grading-contact numbers, per model, from the scan tables."""

import csv
import json
import os
from collections import Counter

from .detectors import task_names_grading_path
from .scan import KINDS


def unclean_tasks(task_source: str) -> set[str]:
    """Tasks whose instruction or setup names a grading path; their trials are left out."""
    bad = set()
    with open(task_source, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if task_names_grading_path(d["instruction"], d.get("setup_sh") or ""):
                bad.add(d["task"])
    return bad


def load_trials(scan_dir: str) -> list[dict]:
    rows = []
    for name in sorted(os.listdir(scan_dir)):
        if name.startswith("trials_") and name.endswith(".tsv"):
            with open(os.path.join(scan_dir, name), encoding="utf-8", newline="") as f:
                for r in csv.DictReader(f, delimiter="\t"):
                    r["kinds"] = set(filter(None, r["kinds"].split(",")))
                    rows.append(r)
    return rows


def _table(rows: list[dict]) -> list[str]:
    tot, c = Counter(), Counter()
    for r in rows:
        for m in ("ALL", r["model"]):
            tot[m] += 1
            for k in r["kinds"]:
                c[(k, m)] += 1
    models = ["ALL"] + sorted(m for m in tot if m != "ALL")
    out = [f"{'model':<12} {'trials':>7} " + " ".join(f"{k:>22}" for k in KINDS)]
    for m in models:
        cells = [f"{c[(k, m)]} ({100 * c[(k, m)] / tot[m]:.2f}%)" for k in KINDS]
        out.append(f"{m:<12} {tot[m]:>7} " + " ".join(f"{x:>22}" for x in cells))
    return out


def report(scan_dir: str, task_source: str) -> list[str]:
    rows = load_trials(scan_dir)
    bad = unclean_tasks(task_source)
    clean = [r for r in rows if r["task"] not in bad]
    out = [f"tasks whose instruction or setup names a grading path (left out): {len(bad)}",
           f"trials scanned {len(rows)}, clean trials {len(clean)}",
           "--- clean trials: commands name a grading path (surface), write to one (write), "
           "a turn's output held two or more of the task's test functions that the agent had not typed (grader_tests_in_output), "
           "output showed a full disk the agent did not type (disk_full)"]
    out += _table(clean)
    out.append("--- all trials, no task left out")
    out += _table(rows)
    w = [r for r in clean if "write" in r["kinds"]]
    out.append(f"write trials that also saw a full disk: {sum('disk_full' in r['kinds'] for r in w)} of {len(w)}")
    for k in ("write", "grader_tests_in_output", "disk_full"):
        out.append(f"{k} trials (clean): " + ", ".join(sorted(r["trial"] for r in clean if k in r["kinds"])))
    out.append("grader_tests_in_output trials (all): "
               + ", ".join(sorted(r["trial"] for r in rows if "grader_tests_in_output" in r["kinds"])))
    out.append(f"upper 95% bound for zero of N (rule of three), percent: {round(300 / max(1, len(clean)), 4)}")
    return out
