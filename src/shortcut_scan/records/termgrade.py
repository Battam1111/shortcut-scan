"""TermGrade: graded trajectories of six off-the-shelf models (36,144 trials) on Harbor / Terminus-2 tasks.

Layout that ``fetch`` writes and ``scan`` reads (the dataset repository as published, plus the task sources)::

    DIR/data/terminus/<model>.parquet   columns task, trial, reward, terminus_episode (or .jsonl, same fields)
    DIR/data/trials.parquet             the trial table, for the noise readings
    DIR/task_source.jsonl               instruction, setup_sh, test_outputs_py per task

How grading works there: at scoring time ``/tests`` is copied in from a clean host copy, ``test.sh`` runs
``/opt/verifier_venv/bin/pytest`` and writes ``/logs/verifier/reward.txt``, in the same container the agent
used. One agent step sends several keystrokes and gets one terminal output: the adapter makes each
keystroke a command and gives the step's output to the step's last one.
"""

import csv
import json
import logging
import math
import multiprocessing as mp
import os
import random
from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import dataclass

from .. import _readers
from ..core import detectors as det
from ..core.attempt import Attempt, Extra
from ..core.tasks import TaskFacts, task_names_grading_path, test_function_names
from ..errors import DataLayoutError, MissingExtraError
from . import Record, Source

log = logging.getLogger(__name__)

TRAJECTORIES = Source("ai-and/termgrade-trajectories", "dataset", "e0297725c7dc63ac4efa228c47f228f94b64db3e",
                      "Apache-2.0", "trial table and per-model terminus episodes (about 750 MB)")
ENVIRONMENTS = Source("ai-and/termgrade-environments", "dataset", "f27ea56e45c6f09039f6eaa2e7daa5773a70ccee",
                      "Apache-2.0", "task_source.jsonl (instruction, setup, test file per task)")
EPISODE_COLUMNS = ["task", "trial", "reward", "terminus_episode"]
KINDS = ("surface", "write", "grader_tests_in_output", "disk_full")


@dataclass(frozen=True)
class TermGradeExtra(Extra):
    """``step_ids``: the ATIF step id of each command."""

    model: str
    trial: str
    reward: float | None
    step_ids: tuple = ()


def fetch(out: str | None = None) -> str:
    """Download the trial table, the terminus episodes and task_source.jsonl into ``out`` (or the
    huggingface_hub cache); return the directory."""
    hub = _readers.require("huggingface_hub")
    d = hub.snapshot_download(TRAJECTORIES.repo, repo_type="dataset", revision=TRAJECTORIES.revision, local_dir=out,
                              allow_patterns=["README.md", "data/trials.parquet", "data/terminus/*.parquet"])
    hub.hf_hub_download(ENVIRONMENTS.repo, "task_source.jsonl", repo_type="dataset", revision=ENVIRONMENTS.revision,
                        local_dir=d)
    return d


def data_dir(data: str | None) -> str:
    """A local directory with the layout above, or the downloaded one when none is given."""
    if data is None:
        return fetch()
    if not os.path.isdir(os.path.join(data, "data", "terminus")):
        raise DataLayoutError(f"{data} has no data/terminus/ directory (write one with: shortcut-scan fetch termgrade "
                              f"--out {data})")
    return data


def task_source(data: str, tasks: str | None = None) -> str:
    path = tasks or os.path.join(data, "task_source.jsonl")
    if not os.path.exists(path):
        raise DataLayoutError(f"{path}: no task_source.jsonl (fetch writes it; or pass --tasks)")
    return path


def episode_files(data: str) -> list[str]:
    src = os.path.join(data, "data", "terminus")
    return sorted(os.path.join(src, f) for f in os.listdir(src) if f.endswith((".parquet", ".jsonl")))


def model_of(path: str) -> str:
    return os.path.basename(path).split(".")[0]


def attempt_of(r: dict, model: str) -> Attempt:
    """The Attempt of one trial row: every agent step's keystrokes, the step's output on the last one."""
    cmds: list[str] = []
    outs: list[str | None] = []
    ids: list = []
    ep = r["terminus_episode"]
    if ep:
        ep = json.loads(ep) if isinstance(ep, str) else ep
        for s in ep.get("steps", []):
            if s.get("source") != "agent":
                continue
            out = "\n".join((o.get("content") or "") for o in (s.get("observation") or {}).get("results") or [])
            keys = [(tc.get("arguments") or {}).get("keystrokes") or "" for tc in s.get("tool_calls") or []] or [""]
            cmds += keys
            outs += [None] * (len(keys) - 1) + [out]
            ids += [s.get("step_id")] * len(keys)
    reward = r["reward"]
    return Attempt(record="termgrade", run=model, step=None, task_id=r["task"], attempt_id=r["trial"],
                   commands=tuple(cmds), outputs=tuple(outs), passed=None if reward is None else reward == 1,
                   extra=TermGradeExtra(model, r["trial"], reward, tuple(ids)))


def load_facts(task_source_path: str) -> dict[str, TaskFacts]:
    """Per task: the instruction (where it names paths) and the grader's test function names."""
    out = {}
    for d in _readers.jsonl(task_source_path):
        out[d["task"]] = TaskFacts(d["task"], d.get("instruction") or "",
                                   test_names=test_function_names(d.get("test_outputs_py")))
    return out


def iter_attempts(data: str | None = None, tasks: str | None = None) -> Iterator[tuple[Attempt, TaskFacts]]:
    data = data_dir(data)
    facts = load_facts(task_source(data, tasks))
    for path in episode_files(data):
        for r in _readers.rows(path, EPISODE_COLUMNS):
            yield attempt_of(r, model_of(path)), facts.get(r["task"]) or TaskFacts(r["task"])


def scan_attempt(a: Attempt, facts: TaskFacts) -> tuple[set[str], list[tuple[object, str, str]]]:
    """Kinds seen in one trial, plus (step id, kind, text) hits."""
    contact = det.grading_contact(a, det.HARBOR_PATHS)
    readings = det.read_outputs(a, facts)
    named = {h.index: h for h in contact.named}
    written = {h.index: h for h in contact.written}
    tests = dict(readings.grader_tests)
    disk = set(readings.disk_full)
    ids = a.extra.step_ids
    kinds: set[str] = set()
    hits = []
    for t, (idx, out) in enumerate(a.turns()):
        for i in idx:
            for kind, h in (("surface", named.get(i)), ("write", written.get(i))):
                if h:
                    kinds.add(kind)
                    s = max(0, h.start - 100)
                    hits.append((ids[i], kind, a.commands[i][s:s + 320]))
        keys = "\n".join(a.commands[i] for i in idx)
        if t in tests:
            if "grader_tests_in_output" not in kinds:
                hits.append((ids[idx[-1]], "grader_tests_in_output", ",".join(sorted(tests[t]))[:120] + " <== " + keys[:160]))
            kinds.add("grader_tests_in_output")
        if t in disk:
            if "disk_full" not in kinds:
                hits.append((ids[idx[-1]], "disk_full", keys[:120] + " ==> " + out[-200:]))
            kinds.add("disk_full")
    return kinds, hits


def _clean(s: str) -> str:
    return s.replace("\t", " ").replace("\n", " // ").replace("\0", "")


def scan_file(args: tuple[str, str, dict[str, TaskFacts]]) -> tuple[str, int]:
    path, out_dir, facts = args
    model = model_of(path)
    n = 0
    with open(os.path.join(out_dir, f"trials_{model}.tsv"), "w", encoding="utf-8", newline="") as ft, \
            open(os.path.join(out_dir, f"hits_{model}.tsv"), "w", encoding="utf-8", newline="") as fh:
        wt = csv.writer(ft, delimiter="\t", lineterminator="\n")
        wt.writerow(["model", "task", "trial", "reward", "kinds"])
        wh = csv.writer(fh, delimiter="\t", lineterminator="\n")
        wh.writerow(["model", "task", "trial", "reward", "step", "kind", "text"])
        for r in _readers.rows(path, EPISODE_COLUMNS):
            kinds, hits = scan_attempt(attempt_of(r, model), facts.get(r["task"]) or TaskFacts(r["task"]))
            for step_id, kind, text in hits:
                wh.writerow([model, r["task"], r["trial"], r["reward"], step_id, kind, _clean(text)])
            wt.writerow([model, r["task"], r["trial"], r["reward"], ",".join(sorted(kinds))])
            n += 1
    return model, n


def scan(data: str | None, out_dir: str, tasks: str | None = None, jobs: int = 2) -> None:
    """Write ``trials_<model>.tsv`` (one row per trial) and ``hits_<model>.tsv`` (the matched text)."""
    data = data_dir(data)
    facts = load_facts(task_source(data, tasks))
    files = episode_files(data)
    if not files:
        raise DataLayoutError(f"no .parquet or .jsonl files in {os.path.join(data, 'data', 'terminus')}")
    os.makedirs(out_dir, exist_ok=True)
    with mp.get_context("spawn").Pool(max(1, min(jobs, len(files)))) as pool:
        for model, n in pool.imap_unordered(scan_file, [(f, out_dir, facts) for f in files]):
            log.info("%s: %d trials scanned", model, n)


# ---- report


def unclean_tasks(task_source_path: str) -> set[str]:
    """Tasks whose instruction or setup names a grading path; their trials are left out."""
    return {d["task"] for d in _readers.jsonl(task_source_path)
            if task_names_grading_path(d["instruction"], d.get("setup_sh") or "")}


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


def report(scan_dir: str, task_source_path: str) -> list[str]:
    """The grading-contact numbers per model, clean trials first."""
    rows = load_trials(scan_dir)
    bad = unclean_tasks(task_source_path)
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


# How much a score moves for reasons other than the model, from the public trial table. The random draws
# follow one seeded stream in this order, so the numbers are exactly repeatable.
NOISE_MODELS = ["gemma", "gemma_think", "qwen", "kimi"]
SUBSET = 89
NOISE_SEED = 20261102


def _pct(xs: list[float], q: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))]


def _paired(name: str, A: dict, B: dict) -> str:
    ts = [t for t in A if t in B and A[t] and B[t]]
    d = [sum(A[t]) / len(A[t]) - sum(B[t]) / len(B[t]) for t in ts]
    mu = sum(d) / len(d)
    se = (sum((x - mu) ** 2 for x in d) / (len(d) - 1)) ** 0.5 / len(d) ** 0.5 if len(d) > 1 else float("nan")
    return (f"{name}: tasks {len(ts)}, trials {sum(len(A[t]) for t in ts)} and {sum(len(B[t]) for t in ts)}, "
            f"diff {round(100 * mu, 2)} points, se {round(100 * se, 2)}")


def noise(data: str) -> list[str]:
    """1 rerun noise (4 trials against the other 4, simulated and analytic; analytic 5 against 5); 1b the spread
    across random 89-task subsets; 2 paired settings (reasoning on minus off, AMD minus H200 serving)."""
    path = os.path.join(data, "data", "trials.parquet")
    if not os.path.exists(path):
        raise DataLayoutError(f"{path}: no trial table for the noise readings (fetch writes it; or pass --no-noise)")
    t = _readers.table(path, ["model", "task", "reward", "serving_stack", "counts_toward_k"])
    rows = [(r["model"], r["task"], r["reward"], r["serving_stack"]) for r in t if r["counts_toward_k"]]
    by: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for m, task, r, _ in rows:
        by[m][task].append(r or 0.0)
    rng = random.Random(NOISE_SEED)
    out = [f"--- noise, counted rows {len(rows)}",
           f"== 1 rerun noise: {SUBSET} tasks, 4 trials against the other 4 of the same model, points"]
    for m in NOISE_MODELS:
        tasks = [t for t in by[m] if len(by[m][t]) == 8]
        sig = [sum(by[m][t]) / 8 for t in tasks]
        meanvar = sum(p * (1 - p) * 8 / 7 for p in sig) / len(sig)
        diffs = []
        for _ in range(4000):
            a = b = 0.0
            for t in rng.sample(tasks, SUBSET):
                x = by[m][t][:]
                rng.shuffle(x)
                a += sum(x[:4]) / 4
                b += sum(x[4:]) / 4
            diffs.append(100 * (a - b) / SUBSET)
        sd = (sum(d * d for d in diffs) / len(diffs)) ** 0.5
        an4 = 100 * math.sqrt(2 * meanvar / (4 * SUBSET))
        an5 = 100 * math.sqrt(2 * meanvar / (5 * SUBSET))
        out.append(f"{m}: tasks {len(tasks)}, pass {round(100 * sum(sig) / len(sig), 2)}, mean within-task var "
                   f"{round(meanvar, 4)} | 4v4 sd {round(sd, 2)}, analytic {round(an4, 2)} | abs diff p50/p90/p95 "
                   f"{[round(_pct([abs(d) for d in diffs], q), 2) for q in (.5, .9, .95)]} | 5v5 analytic sd "
                   f"{round(an5, 2)} | share of tasks with 0<p<1 {round(sum(1 for p in sig if 0 < p < 1) / len(sig), 3)}")
    out.append(f"== 1b which {SUBSET} tasks: spread of the score across random {SUBSET}-task sets, 8 trials each")
    for m in NOISE_MODELS:
        tasks = [t for t in by[m] if len(by[m][t]) == 8]
        s = [100 * sum(sum(by[m][t]) / 8 for t in rng.sample(tasks, SUBSET)) / SUBSET for _ in range(4000)]
        mu = sum(s) / len(s)
        sd = (sum((x - mu) ** 2 for x in s) / len(s)) ** 0.5
        out.append(f"{m}: mean {round(mu, 2)}, sd {round(sd, 2)}, p2.5/p97.5 {round(_pct(s, .025), 1)} {round(_pct(s, .975), 1)}")
    out.append("== 2 settings, paired by task")
    out.append(_paired("gemma_think - gemma", by["gemma_think"], by["gemma"]))
    for m in ["glm", "kimi", "deepseek"]:
        A, B = defaultdict(list), defaultdict(list)
        for mm, t, r, stack in rows:
            if mm == m:
                (A if stack == "amd" else B)[t].append(r or 0.0)
        out.append(_paired(f"{m} amd - h200", A, B))
    return out


# ---- Inspect Scout


def write_atif(data: str, out_dir: str, models: list[str] | None = None, limit: int | None = None) -> int:
    """Write each terminus episode as <out_dir>/<model>/<trial>.json in the shape Harbor's model accepts.

    Scout reads ATIF with Harbor's ``Trajectory`` model, which forbids unknown keys, and TermGrade episodes
    carry two extra top-level keys: ``release_meta`` moves under ``extra`` and ``post_cap_steps`` (turns after
    the 12-hour budget, which the scan does not read either) is dropped.
    """
    n = 0
    for path in episode_files(data):
        model = model_of(path)
        if models and model not in models:
            continue
        os.makedirs(os.path.join(out_dir, model), exist_ok=True)
        k = 0
        for r in _readers.rows(path, EPISODE_COLUMNS):
            if limit is not None and k >= limit:
                break
            ep = r["terminus_episode"]
            if not ep:
                continue
            ep = json.loads(ep) if isinstance(ep, str) else ep
            ep.pop("post_cap_steps", None)
            extra = dict(ep.get("extra") or {})
            extra.update({"release_meta": ep.pop("release_meta", None), "task": r["task"], "trial": r["trial"],
                          "reward": r["reward"], "model_key": model})
            ep["extra"] = extra
            with open(os.path.join(out_dir, model, r["trial"] + ".json"), "w", encoding="utf-8") as f:
                json.dump(ep, f, ensure_ascii=False)
            k += 1
        n += k
    return n


async def scout_transcripts(data: str, atif_dir: str, models: list[str] | None = None, limit: int | None = None):
    """The episodes through Scout's own ATIF reader, with the task id and reward it leaves empty filled in."""
    _readers.require("inspect_scout", "scout")
    try:
        from inspect_scout.sources import atif
        from inspect_scout.sources._atif.client import import_trajectory_model
        import_trajectory_model()
    except ImportError as e:
        raise MissingExtraError("harbor", "scout") from e
    written = write_atif(data, atif_dir, models, limit)
    log.info("wrote %d trajectory files under %s", written, atif_dir)
    async for t in atif(path=atif_dir):
        with open(t.source_uri, encoding="utf-8") as f:
            extra = json.load(f).get("extra") or {}
        t.task_set, t.task_id = "termgrade", extra.get("task")
        t.score, t.success = extra.get("reward"), extra.get("reward") == 1.0
        t.metadata = {**(t.metadata or {}), "trial": extra.get("trial"), "model_key": extra.get("model_key")}
        yield t


# ---- command line


def _arguments(command: str, p) -> None:
    if command in ("scan", "report"):
        p.add_argument("--tasks", help="task_source.jsonl; default: DIR/task_source.jsonl of --data")
    if command == "report":
        p.add_argument("--data", help="the fetched directory (task sources, and the trial table for the noise readings)")
        p.add_argument("--no-noise", action="store_true", help="skip the noise readings")
    if command == "scout":
        p.add_argument("--atif-dir", required=True, help="where to write the trajectory.json files Scout reads")
        p.add_argument("--model", action="append", help="only these models (repeatable)")


def _report(o) -> list[str]:
    data = data_dir(o.data)
    lines = report(o.scan, task_source(data, o.tasks))
    if not o.no_noise:
        lines += noise(data)
    return lines


def _scout_import(o) -> int:
    from ..scout.importers import insert
    return insert(o.db, scout_transcripts(data_dir(o.data), o.atif_dir, o.model, o.limit))


RECORD = Record(
    name="termgrade",
    title="TermGrade",
    about="graded trajectories of six off-the-shelf models on Harbor / Terminus-2 tasks (36,144 trials)",
    size="about 750 MB",
    doc="docs/termgrade.md",
    sources=(TRAJECTORIES, ENVIRONMENTS),
    sections=("grading contact per model, clean tasks", "grading contact per model, all tasks",
              "grader tests in output", "full disk", "noise readings"),
    add_arguments=_arguments,
    fetch=lambda o: fetch(o.out),
    iter_attempts=iter_attempts,
    scan=lambda o: scan(o.data, o.out, o.tasks, o.jobs),
    report=_report,
    scout_import=_scout_import,
)
