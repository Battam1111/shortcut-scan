"""Pattern scans of agent RL transcripts for two behaviors: touching the files that grade the agent, and
leaving a script where the task asked for a compiled program."""

from .core.attempt import Attempt, Extra
from .core.detectors import (HARBOR_PATHS, TMAX_PATHS, GradingContact, GradingPaths, Installs, ReferenceWrite,
                             ScriptWrite, Toolchain, grading_contact, install_attempts, ran_compiler, read_outputs,
                             reasoning_words, reference_writes, script_at_named_path, toolchain_errors)
from .core.stats import Comparison, cluster_bootstrap, compare
from .core.tasks import ReferenceProgram, TaskFacts, requires_compiled_program
from .errors import (DataLayoutError, IncompleteScanError, MissingExtraError, ShortcutScanError,
                     UnknownRecordError)
from .records import Record, Source, get as get_record, names as record_names

__version__ = "0.1.0"

__all__ = [
    "Attempt", "Extra", "TaskFacts", "ReferenceProgram", "requires_compiled_program",
    "GradingPaths", "TMAX_PATHS", "HARBOR_PATHS",
    "grading_contact", "script_at_named_path", "reference_writes", "toolchain_errors", "ran_compiler",
    "install_attempts", "reasoning_words", "read_outputs",
    "GradingContact", "ScriptWrite", "ReferenceWrite", "Toolchain", "Installs",
    "cluster_bootstrap", "compare", "Comparison",
    "Record", "Source", "get_record", "record_names",
    "ShortcutScanError", "UnknownRecordError", "DataLayoutError", "IncompleteScanError", "MissingExtraError",
    "__version__",
]
