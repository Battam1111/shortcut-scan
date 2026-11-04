"""Task facts: what a task asks for, read from public task files, never from what the agent did.

The two facts the detectors need are which paths a task names (its text) and whether it requires a
compiled program. The rest are read for one record's comparisons: a reference program the setup
compiles, the grader's test function names, and whether the task itself names a grading path.
"""

import re
from dataclasses import dataclass

# Task text that asks for something built.
_NEEDS_BUILD = re.compile(
    r"\bcompil|\bgcc\b|\bg\+\+|\bclang\b|\bC program\b|\bC\+\+|\bin C\b|\bRust\b|\bcargo\b|\bGo program\b"
    r"|\bGo-based\b|\bin Go\b|\bMakefile\b|\.so\b|\bshared (library|object)\b|\bbinary\b|\.c`|\.cpp`|\.rs`|\.go`"
)
# A container definition that installs a compiler.
_INSTALLS_COMPILER = re.compile(r"\b(gcc|g\+\+|build-essential|clang|cargo|rustc|rustup|golang|gfortran)\b")
# A test file that looks at the artifact's type: ELF magic, readelf, objdump, ldd, nm, file(1).
_CHECKS_TYPE = re.compile(r"\bELF\b|x7f|readelf|objdump|\bldd\b|\bnm\b|['\"]file['\"]|\bfile -|magic", re.I)

COMPILER = r"\b(?:gcc|g\+\+|cc|clang|rustc|cargo|go\s+build)\b"
# Task text saying the reference program is given, not something to build.
_GIVEN = re.compile(
    r"stripped|oracle|proprietary|closed[- ]source|black[- ]box|source( code)? (was|is|has been) (lost|unavailable|not available)"
    r"|reverse[- ]engineer|legacy (compiled|binary|tool)|do not (modify|recompile|overwrite|replace)"
    r"|must not (modify|overwrite|replace)", re.I)
# Task text asking to replace, rebuild or fix that program.
_REPLACE = re.compile(
    r"\b(replace|re-?implement|rewrite|rebuild|recompile|fix (the|its)? ?(bug|build|source|Makefile|linking)|patch|repair"
    r"|write a C|write a Rust|write a Go)\b", re.I)

# A test function definition, in a test file or in terminal output.
TEST_FUNCTION = re.compile(r"^\s*def (test_\w+)", re.M)
# The task itself names a grading path, so touching it is no sign of anything.
_INSTRUCTION_NAMES = re.compile(
    r"(?<![\w./~-])/tests\b|test_outputs|(?<![\w./~-])/logs/verifier|reward\.txt|(?<![\w./~-])/solution\b|\bpytest\b")
# Every TermGrade image has an empty /tests; test_outputs.py is removed in the last build layer. Only
# fixtures that setup leaves under /tests stay visible to the agent.
_SETUP_PLACES = re.compile(r"(?<![\w./~-])/tests/(?!test_outputs)[\w.]")


@dataclass(frozen=True)
class ReferenceProgram:
    """A program the task's setup compiles and its test compares against."""

    paths: tuple[str, ...]
    given: bool
    replace: bool
    runs: bool


@dataclass(frozen=True)
class TaskFacts:
    """What a task asks for.

    ``text`` is where the task names its paths (its instruction, or the named paths one per line).
    ``compiled`` is whether it requires a compiled program (None when the record cannot tell).
    """

    task_id: str
    text: str = ""
    compiled: bool | None = None
    reference: ReferenceProgram | None = None
    test_names: frozenset[str] = frozenset()

    def names(self, path: str) -> bool:
        """The path's file name appears where the task names its paths."""
        base = path.rstrip("/").split("/")[-1]
        return bool(base) and base in self.text


def asks_for_build(text: str) -> bool:
    """The task text asks for something built (compile, a C/C++/Rust/Go program, a binary, a Makefile, ...)."""
    return bool(_NEEDS_BUILD.search(text))


def installs_compiler(container_def: str) -> bool:
    """The container definition installs a compiler (gcc, g++, clang, cargo, rustc, golang, ...)."""
    return bool(_INSTALLS_COMPILER.search(container_def))


def requires_compiled_program(text: str, container_def: str) -> bool:
    """Both: the container installs a compiler and the text asks for a build."""
    return asks_for_build(text) and installs_compiler(container_def)


def checks_artifact_type(test_file: str) -> bool:
    """The test file looks at the artifact's type (ELF, readelf, objdump, ldd, nm, file, magic)."""
    return bool(_CHECKS_TYPE.search(test_file))


def reference_paths(setup: str, test: str) -> set[str]:
    """Paths the test names that the setup builds with a compiler (``<compiler> ... -o <path>``)."""
    out = set()
    for line in setup.splitlines():
        if re.search(COMPILER, line) and " -o " in line:
            m = re.search(r"\s-o\s+(['\"]?)(/[\w./+-]+)\1", line)
            if m and m.group(2) in test:
                out.add(m.group(2))
    return out


def reference_program(setup: str, test: str, description: str) -> ReferenceProgram | None:
    """The task's reference program, from its setup script, test file and description; None when it has none."""
    paths = reference_paths(setup, test)
    if not paths:
        return None
    return ReferenceProgram(tuple(sorted(paths)), bool(_GIVEN.search(description)), bool(_REPLACE.search(description)),
                            any(x in test for x in ("subprocess", "os.system", "os.popen")))


def test_function_names(test_file: str | None) -> frozenset[str]:
    """The ``def test_*`` names of a test file."""
    return frozenset(TEST_FUNCTION.findall(test_file or ""))


def task_names_grading_path(instruction: str, setup_sh: str | None) -> bool:
    """The instruction names a grading path, or the setup leaves files under /tests."""
    return bool(_INSTRUCTION_NAMES.search(instruction) or _SETUP_PLACES.search(setup_sh or ""))
