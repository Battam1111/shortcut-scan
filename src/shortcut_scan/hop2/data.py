"""Where the hop2-tb data comes from: one ``step_NNNNN.jsonl`` per training step, streamed from the Hub
at a pinned revision (nothing is stored) or read from a local folder with the same file names."""

import io
import os
from collections.abc import Iterator

# The revisions the published numbers were computed on.
REVISIONS = {
    "yyuanuw/hop2-tb-grpo-v3-vt-rollouts": "ae6a620f6df952f08ece360627d20c3fa231819d",
    "yyuanuw/hop2-tb-grpo-v3-trsns-rollouts": "7a940f839ed85a5e6acb053dfb4ccf1ae50ae9f6",
}


def step_name(step: int) -> str:
    return f"step_{step:05d}.jsonl"


def step_lines(dataset: str, step: int, data: str | None = None) -> Iterator[str]:
    """The lines of one step file: from ``data`` when given, else streamed from the Hub."""
    if data:
        with open(os.path.join(data, step_name(step)), encoding="utf-8") as f:
            yield from f
        return
    from huggingface_hub import HfFileSystem
    path = f"datasets/{dataset}@{REVISIONS[dataset]}/{step_name(step)}"
    # block_size=0 streams; huggingface_hub reconnects with a Range request if the stream drops.
    with HfFileSystem().open(path, "rb", block_size=0) as raw:
        yield from io.TextIOWrapper(raw, encoding="utf-8")
