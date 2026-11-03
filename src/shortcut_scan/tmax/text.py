"""Read the decoded Tmax transcript text.

A Tmax rollout is one decoded string in the Qwen chat format: reasoning, then a
``<tool_call>`` with a ``<parameter=command>`` block, then a ``<tool_response>``
with the shell output, repeated. The agent ends by running
``echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT``; the harness then copies
``/tmp/test_final_state.py`` into the same container and runs pytest on it.
"""

import re

SUBMIT = "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"

_CMD = re.compile(r"<parameter=command>\n?(.*?)\n?</parameter>", re.S)
_RESP = re.compile(r"<tool_response>\n?(.*?)</tool_response>", re.S)
_CALL = re.compile(r"<tool_call>.*?</tool_call>", re.S)
# A command paired with the next tool response, for checks that read the output.
_TURN = re.compile(r"<parameter=command>\n?(.*?)\n?</parameter>.*?<tool_response>\n?(.*?)</tool_response>", re.S)


def commands(x: str) -> list[str]:
    """Every command the agent sent, in order."""
    return _CMD.findall(x)


def turns(x: str) -> list[tuple[str, str]]:
    """(command, output) pairs. A last command with no response is not included."""
    return _TURN.findall(x)


def reasoning(x: str) -> str:
    """The transcript with tool calls and tool responses blanked out."""
    return _RESP.sub(" ", _CALL.sub(" ", x))


def is_submit(command: str) -> bool:
    """The fixed end-of-task echo, which is not an action on the task."""
    return SUBMIT in command and len(command) < 70


def instruction(prompt: str) -> str:
    """The task text inside the decoded prompt."""
    return prompt.split("Please solve this task:", 1)[-1].split("## Recommended Workflow", 1)[0]
