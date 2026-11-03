"""Where the TermGrade data comes from. Everything goes through huggingface_hub, which caches and resumes."""

import os

from huggingface_hub import hf_hub_download, snapshot_download

TRAJECTORIES = "ai-and/termgrade-trajectories"
ENVIRONMENTS = "ai-and/termgrade-environments"
# The revisions the published numbers were computed on.
TRAJECTORIES_REVISION = "e0297725c7dc63ac4efa228c47f228f94b64db3e"
ENVIRONMENTS_REVISION = "f27ea56e45c6f09039f6eaa2e7daa5773a70ccee"


def fetch(out: str | None = None) -> str:
    """Download the trial table and the per-model terminus episodes (about 750 MB); return the directory."""
    return snapshot_download(
        TRAJECTORIES, repo_type="dataset", revision=TRAJECTORIES_REVISION, local_dir=out,
        allow_patterns=["README.md", "data/trials.parquet", "data/terminus/*.parquet"],
    )


def data_dir(path: str | None) -> str:
    """A local dataset directory, or the downloaded one when none is given."""
    if path:
        if not os.path.isdir(os.path.join(path, "data")):
            raise SystemExit(f"{path} has no data/ directory (expected the layout of {TRAJECTORIES})")
        return path
    return fetch()


def task_source(path: str | None) -> str:
    """task_source.jsonl: instruction, setup script and Dockerfile of every task."""
    if path:
        return path
    return hf_hub_download(ENVIRONMENTS, "task_source.jsonl", repo_type="dataset", revision=ENVIRONMENTS_REVISION)
