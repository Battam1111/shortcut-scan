"""The public TMax-15K task files, shared by the Tmax and hop2-tb records: a ``tasks.zip`` or a
directory of ``<task>/<file>``."""

import json
import logging
import os
import zipfile

from .._readers import require
from ..core.tasks import ReferenceProgram, reference_program
from ..errors import DataLayoutError
from . import Source

log = logging.getLogger(__name__)

TASKS = Source("allenai/TMax-15K", "dataset", "e3ded940596cc611c9815684ba51a7e8ee0cffc9",
               "ODC-BY (includes Gemini outputs, subject to Google's terms)", "task files (tasks.zip, about 450 MB)")


def download(out: str | None = None) -> str:
    """tasks.zip, into ``out`` (or the huggingface_hub cache); return its path."""
    hub = require("huggingface_hub")
    return hub.hf_hub_download(TASKS.repo, "tasks.zip", repo_type="dataset", revision=TASKS.revision, local_dir=out)


def locate(data: str | None, tasks: str | None) -> str:
    """The task files: ``tasks`` when given, else ``<data>/tasks.zip`` or ``<data>/tasks/``, else a download."""
    if tasks:
        if not os.path.exists(tasks):
            raise DataLayoutError(f"{tasks}: no such tasks.zip or task directory")
        return tasks
    for name in ("tasks.zip", "tasks"):
        if data and os.path.exists(os.path.join(data, name)):
            return os.path.join(data, name)
    log.info("no task files in %s; downloading %s", data or "(no data directory)", TASKS.repo)
    return download()


class TaskFiles:
    """Read ``<task>/<name>`` from tasks.zip or from a directory with the same layout."""

    def __init__(self, path: str):
        self.path = path
        self.is_dir = os.path.isdir(path)
        if self.is_dir:
            self._zip = None
            self.names = set()
            for t in sorted(os.listdir(path)):
                d = os.path.join(path, t)
                if os.path.isdir(d):
                    for root, _, files in os.walk(d):
                        for f in files:
                            self.names.add(os.path.relpath(os.path.join(root, f), path).replace(os.sep, "/"))
        else:
            self._zip = zipfile.ZipFile(path)
            self.names = set(self._zip.namelist())

    def read(self, task: str, name: str) -> str | None:
        """The file's text, or None when the task has no such file."""
        key = f"{task}/{name}"
        if key not in self.names:
            return None
        if self._zip is not None:
            return self._zip.read(key).decode("utf-8", "replace")
        with open(os.path.join(self.path, task, name), encoding="utf-8", errors="replace") as f:
            return f.read()

    def tasks_with(self, name: str) -> list[str]:
        """Ids of the tasks that have ``<task>/<name>``."""
        return sorted(n.split("/")[0] for n in self.names if n.endswith("/" + name) and n.count("/") == 1)

    def description(self, task: str) -> str:
        return json.loads(self.read(task, "task.json") or "{}").get("description", "")


def reference_programs(files: TaskFiles) -> dict[str, ReferenceProgram]:
    """Every task whose setup compiles a program its test names (see ``core.tasks.reference_program``)."""
    out = {}
    for t in files.tasks_with("setup.sh"):
        test = files.read(t, "test_final_state.py")
        if test is None:
            continue
        ref = reference_program(files.read(t, "setup.sh"), test, files.description(t))
        if ref:
            out[t] = ref
    return out
