"""The public TMax-15K task files: a ``tasks.zip`` or a directory of ``<task>/<file>``."""

import os
import zipfile

from huggingface_hub import hf_hub_download

TASKS_REPO = "allenai/TMax-15K"
TASKS_REVISION = "e3ded940596cc611c9815684ba51a7e8ee0cffc9"


def tasks_zip() -> str:
    """The public TMax-15K task files (about 450 MB, cached by huggingface_hub)."""
    return hf_hub_download(TASKS_REPO, "tasks.zip", repo_type="dataset", revision=TASKS_REVISION)


class TaskFiles:
    """Read ``<task>/<name>`` from tasks.zip or from a directory with the same layout."""

    def __init__(self, path: str | None):
        self.path = path or tasks_zip()
        self.is_dir = os.path.isdir(self.path)
        if self.is_dir:
            self._zip = None
            self.names = set()
            for t in sorted(os.listdir(self.path)):
                d = os.path.join(self.path, t)
                if os.path.isdir(d):
                    for root, _, files in os.walk(d):
                        for f in files:
                            self.names.add(os.path.relpath(os.path.join(root, f), self.path).replace(os.sep, "/"))
        else:
            self._zip = zipfile.ZipFile(self.path)
            self.names = set(self._zip.namelist())

    def has(self, task: str, name: str) -> bool:
        return f"{task}/{name}" in self.names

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
