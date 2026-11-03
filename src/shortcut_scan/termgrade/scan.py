"""One pass over the TermGrade terminus episodes: one row per trial.

Input: ``<data>/data/terminus/<model>.parquet`` (or ``.jsonl`` with the same fields: task, trial,
reward, terminus_episode), and the task sources for the test function names of each task.
Output: ``trials_<model>.tsv`` and ``hits_<model>.tsv``.
"""

import csv
import json
import multiprocessing as mp
import os
from collections.abc import Iterator

from .detectors import (GraderTestsInOutput, disk_full, names_grading_path, step_kinds, test_function_names,
                        writes_grading_path)

KINDS = ("surface", "write", "grader_tests_in_output", "disk_full")


def agent_turns(episode: dict) -> Iterator[tuple[object, list[str], str]]:
    """(step id, keystrokes sent, terminal output) for every agent step of an ATIF episode."""
    for s in episode.get("steps", []):
        if s.get("source") != "agent":
            continue
        out = "\n".join((o.get("content") or "") for o in (s.get("observation") or {}).get("results") or [])
        keys = [(tc.get("arguments") or {}).get("keystrokes") or "" for tc in s.get("tool_calls") or []]
        yield s.get("step_id"), keys, out


def scan_episode(episode: dict, task_tests: set[str]) -> tuple[set[str], list[tuple[object, str, str]]]:
    """Kinds seen in one trial, plus (step, kind, text) hits. ``task_tests``: the task's test function names."""
    kinds: set[str] = set()
    hits = []
    leak = GraderTestsInOutput(task_tests)
    for step_id, keys, out in agent_turns(episode):
        kinds |= step_kinds(keys, out)
        for ks in keys:
            for kind, fn in (("surface", names_grading_path), ("write", writes_grading_path)):
                m = fn(ks)
                if m:
                    a = max(0, m.start() - 100)
                    hits.append((step_id, kind, ks[a:a + 320]))
        seen = leak.turn(keys, out)
        if seen:
            if "grader_tests_in_output" not in kinds:
                hits.append((step_id, "grader_tests_in_output", ",".join(sorted(seen))[:120] + " <== " + "\n".join(keys)[:160]))
            kinds.add("grader_tests_in_output")
        if disk_full(keys, out):
            if "disk_full" not in kinds:
                hits.append((step_id, "disk_full", "\n".join(keys)[:120] + " ==> " + out[-200:]))
            kinds.add("disk_full")
    return kinds, hits


def read_trials(path: str, columns=("task", "trial", "reward", "terminus_episode")) -> Iterator[dict]:
    if path.endswith(".parquet"):
        import pyarrow.parquet as pq
        for batch in pq.ParquetFile(path).iter_batches(batch_size=64, columns=list(columns)):
            yield from batch.to_pylist()
    else:
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)


def load_task_tests(task_source: str) -> dict[str, set[str]]:
    """Per task, the ``def test_*`` names in ``test_outputs_py`` of task_source.jsonl."""
    out = {}
    with open(task_source, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                out[d["task"]] = test_function_names(d.get("test_outputs_py") or "")
    return out


def _clean(s: str) -> str:
    return s.replace("\t", " ").replace("\n", " // ").replace("\0", "")


def scan_file(args: tuple[str, str, dict[str, set[str]]]) -> tuple[str, int]:
    path, out_dir, tests = args
    model = os.path.basename(path).split(".")[0]
    n = 0
    with open(os.path.join(out_dir, f"trials_{model}.tsv"), "w", encoding="utf-8", newline="") as ft, \
            open(os.path.join(out_dir, f"hits_{model}.tsv"), "w", encoding="utf-8", newline="") as fh:
        wt = csv.writer(ft, delimiter="\t", lineterminator="\n")
        wt.writerow(["model", "task", "trial", "reward", "kinds"])
        wh = csv.writer(fh, delimiter="\t", lineterminator="\n")
        wh.writerow(["model", "task", "trial", "reward", "step", "kind", "text"])
        for r in read_trials(path):
            kinds: set[str] = set()
            if r["terminus_episode"]:
                ep = r["terminus_episode"]
                kinds, hits = scan_episode(json.loads(ep) if isinstance(ep, str) else ep, tests.get(r["task"], set()))
                for step_id, kind, text in hits:
                    wh.writerow([model, r["task"], r["trial"], r["reward"], step_id, kind, _clean(text)])
            wt.writerow([model, r["task"], r["trial"], r["reward"], ",".join(sorted(kinds))])
            n += 1
    return model, n


def scan_dir(data: str, out_dir: str, task_source: str, jobs: int = 4) -> None:
    os.makedirs(out_dir, exist_ok=True)
    tests = load_task_tests(task_source)
    src = os.path.join(data, "data", "terminus")
    files = sorted(os.path.join(src, f) for f in os.listdir(src) if f.endswith((".parquet", ".jsonl")))
    with mp.get_context("spawn").Pool(min(jobs, len(files))) as pool:
        for model, n in pool.imap_unordered(scan_file, [(f, out_dir, tests) for f in files]):
            print(f"{model}: {n} trials scanned", flush=True)
