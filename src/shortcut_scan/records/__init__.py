"""The record registry: one module per record, one line per record in ``_MODULES``.

A record module defines ``RECORD``, a :class:`Record`: its sources, how to fetch them, how to read them
into :class:`~shortcut_scan.core.attempt.Attempt` objects with their task facts, how to scan and report,
and which report sections apply. The command line reads everything from here and holds no per-record code.
"""

import argparse
import importlib
from collections.abc import Callable, Iterator
from dataclasses import dataclass

from ..core.attempt import Attempt
from ..core.tasks import TaskFacts
from ..errors import UnknownRecordError

# name -> module; adding a record is one module plus one line here.
_MODULES = {
    "tmax": "shortcut_scan.records.tmax",
    "termgrade": "shortcut_scan.records.termgrade",
    "r2e": "shortcut_scan.records.r2e",
    "hop2": "shortcut_scan.records.hop2",
    "jsonl": "shortcut_scan.records.jsonl",
}


@dataclass(frozen=True)
class Source:
    """One upstream dataset or model repository, at the revision the published numbers were computed on."""

    repo: str
    kind: str
    revision: str | None
    license: str
    holds: str

    @property
    def url(self) -> str:
        return f"https://huggingface.co/{'datasets/' if self.kind == 'dataset' else ''}{self.repo}"


Options = argparse.Namespace


@dataclass(frozen=True)
class Record:
    """A registered record.

    ``add_arguments(command, parser)`` adds the record's own options to the ``fetch``, ``scan`` or
    ``report`` command. The callables taking ``Options`` are the command-line bindings; each record
    module also exposes plain functions with explicit arguments for library use.
    """

    name: str
    title: str
    about: str
    size: str
    doc: str
    sources: tuple[Source, ...]
    sections: tuple[str, ...]
    add_arguments: Callable[[str, argparse.ArgumentParser], None]
    fetch: Callable[[Options], str]
    iter_attempts: Callable[..., Iterator[tuple[Attempt, TaskFacts | None]]]
    scan: Callable[[Options], None]
    report: Callable[[Options], list[str]]
    scout_import: Callable[[Options], int] | None = None

    @property
    def licenses(self) -> str:
        return "; ".join(sorted({s.license for s in self.sources})) or "your own"


def names() -> list[str]:
    """Registered record names, in registry order."""
    return list(_MODULES)


def get(name: str) -> Record:
    """The record registered under ``name``."""
    if name not in _MODULES:
        raise UnknownRecordError(name, names())
    return importlib.import_module(_MODULES[name]).RECORD


def all_records() -> list[Record]:
    return [get(n) for n in names()]
