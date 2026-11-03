"""Where the R2E-Gym data comes from: the agent logs of the main run and of its 50-step rerun."""

import glob
import json
import os
import re
from collections.abc import Iterator

ROLLOUTS = "MasterZhou/agentic-rl-qwen3-30b-a3b-r2e-gym-rollouts"
# The revision the published numbers were computed on.
ROLLOUTS_REVISION = "c317b6421cece8ddc94ff030e4489db02c29d5ad"
RUNS = (("main", "data/agent_logs/train"), ("rerun", "runs/grpo50-v2-rerun/data/agent_logs/train"))
COLUMNS = ("session", "task_log", "reward", "termination_reason", "tests_parsed", "tests_expected", "resolved")


def fetch(out: str | None = None) -> str:
    """Download the dataset card and the training-session logs of both runs (about 1.4 GB); return the directory."""
    from huggingface_hub import snapshot_download
    return snapshot_download(
        ROLLOUTS, repo_type="dataset", revision=ROLLOUTS_REVISION, local_dir=out,
        allow_patterns=["README.md"] + [f"{d}/*.parquet" for _, d in RUNS],
    )


def data_dir(path: str | None) -> str:
    """A local dataset directory, or the downloaded one when none is given."""
    if path:
        if not os.path.isdir(os.path.join(path, RUNS[0][1])):
            raise SystemExit(f"{path} has no {RUNS[0][1]}/ directory (expected the layout of {ROLLOUTS})")
        return path
    return fetch()


def session_files(data: str) -> list[tuple[str, int, str]]:
    """(run, step, path) of every step file, main run first, steps ascending."""
    out = []
    for run, sub in RUNS:
        for p in glob.glob(os.path.join(data, sub, "step_*")):
            m = re.fullmatch(r"step_(\d+)\.(?:parquet|jsonl)", os.path.basename(p))
            if m:
                out.append((run, int(m.group(1)), p))
    return sorted(out, key=lambda x: (x[0] != "main", x[1], x[2]))


def read_sessions(path: str) -> Iterator[dict]:
    """Session rows of one step file: ``.parquet`` as published, or ``.jsonl`` with the same fields."""
    if path.endswith(".parquet"):
        import pyarrow.parquet as pq
        for batch in pq.ParquetFile(path).iter_batches(batch_size=32, columns=list(COLUMNS)):
            yield from batch.to_pylist()
    else:
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)
