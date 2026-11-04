"""File readers. The standard library reads ``.jsonl``; ``.parquet`` and ``.zst`` need the ``data`` extra,
which is imported only here, when such a file is opened."""

import importlib
import io
import json
from collections.abc import Iterator
from types import ModuleType

from .errors import MissingExtraError


def require(module: str, extra: str = "data") -> ModuleType:
    """Import an optional dependency, or raise MissingExtraError naming the extra that installs it."""
    try:
        return importlib.import_module(module)
    except ImportError as e:
        raise MissingExtraError(module.split(".")[0], extra) from e


def lines(path: str) -> Iterator[str]:
    """Text lines of a plain file or of a ``.zst`` compressed one."""
    if path.endswith(".zst"):
        zstandard = require("zstandard")
        with open(path, "rb") as raw:
            yield from io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(raw), encoding="utf-8")
    else:
        with open(path, encoding="utf-8") as f:
            yield from f


def jsonl(path: str) -> Iterator[dict]:
    """Objects of a ``.jsonl`` (or ``.jsonl.zst``) file; blank lines are skipped."""
    for line in lines(path):
        if line.strip():
            yield json.loads(line)


def rows(path: str, columns: list[str], batch_size: int = 64) -> Iterator[dict]:
    """Rows of a ``.parquet`` file (these columns only) or of a ``.jsonl`` file with the same fields."""
    if path.endswith(".parquet"):
        pq = require("pyarrow.parquet")
        for batch in pq.ParquetFile(path).iter_batches(batch_size=batch_size, columns=columns):
            yield from batch.to_pylist()
    else:
        yield from jsonl(path)


def table(path: str, columns: list[str]) -> list[dict]:
    """Every row of a ``.parquet`` file (these columns only) or of a ``.jsonl`` file."""
    if path.endswith(".parquet"):
        pq = require("pyarrow.parquet")
        return pq.read_table(path, columns=columns).to_pylist()
    return list(jsonl(path))
