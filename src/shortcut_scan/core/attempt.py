"""The one record every detector reads.

An adapter turns one upstream attempt (a decoded transcript, an ATIF episode, a session log, a
step-file record, a line of your own JSONL) into an :class:`Attempt`. Nothing after the adapter sees
the upstream format.
"""

from collections.abc import Iterator
from dataclasses import dataclass

from ..errors import InvalidAttemptError


@dataclass(frozen=True)
class Extra:
    """Base of the per-record fields: what one record has and the others do not."""


@dataclass(frozen=True)
class Attempt:
    """One attempt at one task.

    ``commands`` are the shell commands the agent sent, in order. ``outputs[i]`` is what the
    terminal returned after ``commands[i]``, or None when the record holds no output for that
    command (a last command cut off by the length limit; or, where one output answers several
    commands sent together, every command of the group but the last). A group of commands that
    ends with an output is a *turn*.
    """

    record: str
    run: str
    step: int | None
    task_id: str
    attempt_id: str
    commands: tuple[str, ...]
    outputs: tuple[str | None, ...]
    reasoning: str = ""
    passed: bool | None = None
    extra: Extra | None = None

    def __post_init__(self):
        if len(self.commands) != len(self.outputs):
            raise InvalidAttemptError(f"attempt {self.attempt_id}: {len(self.commands)} commands but "
                                      f"{len(self.outputs)} outputs")

    def answered(self) -> Iterator[tuple[int, str, str]]:
        """(index, command, output) of every command that has an output."""
        for i, (c, o) in enumerate(zip(self.commands, self.outputs)):
            if o is not None:
                yield i, c, o

    def turns(self) -> Iterator[tuple[range, str]]:
        """(command indices, output) per turn: the commands since the previous output, and the output that ends them."""
        start = 0
        for i, o in enumerate(self.outputs):
            if o is not None:
                yield range(start, i + 1), o
                start = i + 1
