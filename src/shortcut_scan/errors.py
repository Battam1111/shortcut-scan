"""The errors the library raises. ``cli.main`` is the only place that turns one into a message and an exit code."""


class ShortcutScanError(Exception):
    """Base of every error shortcut-scan raises on purpose."""


class UnknownRecordError(ShortcutScanError, LookupError):
    """A record name that is not in the registry."""

    def __init__(self, name: str, known: list[str]):
        self.name, self.known = name, known
        super().__init__(f"unknown record {name!r}; known records: {', '.join(known)}")


class DataLayoutError(ShortcutScanError):
    """A data directory or file that does not have the layout the record reads."""


class IncompleteScanError(ShortcutScanError):
    """A scan that did not cover everything it was asked to; running the same command again resumes it."""


class MissingExtraError(ShortcutScanError, ImportError):
    """An optional dependency that is not installed."""

    def __init__(self, module: str, extra: str):
        self.module, self.extra = module, extra
        super().__init__(f"this needs the {module!r} package: pip install \"shortcut-scan[{extra}]\"")


class InvalidAttemptError(ShortcutScanError, ValueError):
    """An Attempt whose fields do not fit together."""


class LabelMismatchError(ShortcutScanError):
    """An audit key and a labels table that name different attempts under the same id."""
