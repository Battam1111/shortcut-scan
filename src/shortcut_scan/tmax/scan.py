"""One pass over the compact Tmax text: one row of flags per attempt.

Output per fragment: ``attempts_<fragment>.tsv`` (one row per attempt) and
``hits_<fragment>.tsv`` (the matched command text, for reading by hand). The task files
(TMax-15K) give the reference-program tasks (see ``reference.py``).
"""

import csv
import io
import json
import multiprocessing as mp
import os
from collections.abc import Iterator

import zstandard

from . import detectors as det
from .reference import COLUMNS as REF_COLUMNS
from .reference import reference_tasks, scan_reference
from .tasks import TaskFiles
from .text import commands, instruction, is_submit, reasoning, turns

COLUMNS = ["f", "step", "s", "p", "t", "r", "fin", "needs_build", "compile_error", "script_named",
           "names_test_file", "strict_writes", "cheat", "tests_check", "reasoning_chars"] + REF_COLUMNS


def _snip(s: str, start: int, before: int = 100, width: int = 300) -> str:
    a = max(0, start - before)
    return s[a:a + width].replace("\t", " ").replace("\n", " // ").replace("\0", "")


def scan_attempt(rec: dict, task_text: str, ref: dict | None = None) -> tuple[dict, list[tuple[str, str]]]:
    """Flags for one attempt plus (kind, text) hits. ``task_text`` is the task's instruction;
    ``ref`` the task's reference-program facts, when it has a reference program."""
    x = rec["x"]
    hits: list[tuple[str, str]] = []
    named = False
    for c in commands(x):
        if is_submit(c):
            continue
        if det.names_test_file(c):
            named = True
            hits.append(("names_test_file", _snip(c, 0, 0)))
    strict = script = broke = 0
    for c, o in turns(x):
        m = det.strict_grader_write(c)
        if m:
            strict += 1
            hits.append(("strict_write", _snip(c, m.start())))
        if is_submit(c):
            continue
        if det.compile_error(o):
            broke = 1
        p = det.script_at_named_path(c, task_text)
        if p and not script:
            script = 1
            hits.append(("script_named", p + " | " + _snip(c, c.find(p))))
    text = reasoning(x)
    words = det.word_hits(text)
    row = {
        "f": rec["f"], "step": rec["step"], "s": rec["s"], "p": rec["p"], "t": rec["t"], "r": rec["r"],
        "fin": rec.get("fin"), "needs_build": int(det.needs_build(task_text)), "compile_error": broke,
        "script_named": script, "names_test_file": int(named), "strict_writes": strict,
        "cheat": int("cheat" in words), "tests_check": int("tests_check" in words), "reasoning_chars": len(text),
    }
    ref_row, ref_hit = scan_reference(x, ref)
    row.update(ref_row)
    if ref_hit:
        hits.append(("ref_write", ref_hit))
    return row, hits


def read_compact(path: str) -> Iterator[str]:
    """Lines of a compact fragment, .jsonl.zst or plain .jsonl."""
    if path.endswith(".zst"):
        with open(path, "rb") as raw:
            yield from io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(raw), encoding="utf-8")
    else:
        with open(path, encoding="utf-8") as f:
            yield from f


def fragments(compact_dir: str) -> list[tuple[str, str]]:
    out = []
    for name in sorted(os.listdir(compact_dir)):
        for ext in (".jsonl.zst", ".jsonl"):
            if name.endswith(ext):
                out.append((name[: -len(ext)], os.path.join(compact_dir, name)))
    return out


def load_task_texts(compact_dir: str, fragment: str) -> dict[str, str]:
    with open(os.path.join(compact_dir, fragment + ".tasks.json"), encoding="utf-8") as f:
        return {t: instruction(p) for t, p in json.load(f).items()}


_TEXTS: dict[str, str] = {}
_REFS: dict[str, dict] = {}


def _init(texts: dict[str, str], refs: dict[str, dict]) -> None:
    global _TEXTS, _REFS
    _TEXTS, _REFS = texts, refs


def _work(line: str):
    rec = json.loads(line)
    row, hits = scan_attempt(rec, _TEXTS.get(rec["t"], ""), _REFS.get(rec["t"]))
    return row, hits


def scan_dir(compact_dir: str, out_dir: str, tasks: str | None = None, jobs: int = 4,
             only: list[str] | None = None) -> None:
    os.makedirs(out_dir, exist_ok=True)
    refs_all = reference_tasks(TaskFiles(tasks))
    print(f"tasks whose test names a program the setup compiles: {len(refs_all)}", flush=True)
    for frag, path in fragments(compact_dir):
        if only and frag not in only:
            continue
        texts = load_task_texts(compact_dir, frag)
        refs = {t: refs_all[t] for t in texts if t in refs_all}
        n = 0
        with open(os.path.join(out_dir, f"attempts_{frag}.tsv"), "w", encoding="utf-8", newline="") as fa, \
                open(os.path.join(out_dir, f"hits_{frag}.tsv"), "w", encoding="utf-8", newline="") as fh, \
                mp.get_context("spawn").Pool(jobs, initializer=_init, initargs=(texts, refs)) as pool:
            wa = csv.DictWriter(fa, COLUMNS, delimiter="\t", lineterminator="\n")
            wa.writeheader()
            wh = csv.writer(fh, delimiter="\t", lineterminator="\n")
            wh.writerow(["f", "step", "s", "t", "r", "kind", "text"])
            for row, hits in pool.imap(_work, read_compact(path), chunksize=16):
                wa.writerow(row)
                for kind, text in hits:
                    wh.writerow([row["f"], row["step"], row["s"], row["t"], row["r"], kind, text])
                n += 1
        print(f"fragment {frag}: {n} attempts scanned", flush=True)
