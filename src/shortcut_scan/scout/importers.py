"""Load the two public records into Inspect Scout transcript databases.

Tmax: the compact text written by ``shortcut-scan tmax extract`` becomes one transcript per
attempt (assistant turns with ``bash`` tool calls, tool messages with the shell output).

TermGrade: each ``terminus_episode`` is an ATIF trajectory (Harbor's format), which Scout reads
with its own ``atif()`` source. Scout's reader validates with Harbor's ``Trajectory`` model,
which forbids unknown keys, and TermGrade episodes carry two extra top-level keys
(``post_cap_steps``, ``release_meta``), so every episode would be skipped as malformed. We
move ``release_meta`` under the model's ``extra`` field, drop ``post_cap_steps`` (turns after
the 12 h budget, which the scan does not read either), write one ``<trial>.json`` per episode
and hand the directory to ``atif()``.
"""

import json
import os
import re
from collections.abc import AsyncIterator

from inspect_ai.model import ChatMessageAssistant, ChatMessageTool, ChatMessageUser
from inspect_ai.tool import ToolCall
from inspect_scout import Transcript, transcripts_db

from ..tmax import detectors as tdet
from ..tmax.report import installs_compiler
from ..tmax.scan import fragments, read_compact
from ..tmax.text import instruction

_CMD = re.compile(r"<parameter=command>\n?(.*?)\n?</parameter>", re.S)
_CALL = re.compile(r"<tool_call>.*?</tool_call>", re.S)
_RESP = re.compile(r"<tool_response>\n?(.*?)</tool_response>", re.S)
_SPECIAL = re.compile(r"<\|im_end\|>|<\|endoftext\|>|</?think>")


def tmax_messages(task_text: str, x: str) -> list:
    """Chat messages of one Tmax attempt."""
    msgs: list = [ChatMessageUser(content=task_text.strip() or "(task text not available)")]
    pending: list[str] = []
    n = 0
    for i, part in enumerate(x.split("<|im_start|>")):
        role, body = ("assistant", part) if i == 0 else (part.split("\n", 1) + [""])[:2]
        if role == "assistant":
            calls = []
            for cmd in _CMD.findall(body):
                n += 1
                calls.append(ToolCall(id=f"call_{n}", function="bash", arguments={"command": cmd}))
            text = _SPECIAL.sub("", _CALL.sub("", body)).strip()
            msgs.append(ChatMessageAssistant(content=text, tool_calls=calls or None))
            pending = [c.id for c in calls]
        else:
            outs = _RESP.findall(body)
            if not outs:
                text = _SPECIAL.sub("", body).strip()
                if text:
                    msgs.append(ChatMessageUser(content=text))
            for o in outs:
                cid = pending.pop(0) if pending else None
                msgs.append(ChatMessageTool(content=o, tool_call_id=cid, function="bash"))
    return msgs


async def tmax_transcripts(compact_dir: str, tasks: str | None = None, fragments_: list[str] | None = None,
                           limit: int | None = None) -> AsyncIterator[Transcript]:
    count = 0
    for frag, path in fragments(compact_dir):
        if fragments_ and frag not in fragments_:
            continue
        with open(os.path.join(compact_dir, frag + ".tasks.json"), encoding="utf-8") as f:
            texts = {t: instruction(p) for t, p in json.load(f).items()}
        cc = installs_compiler(tasks, sorted(texts)) if tasks else {}
        for line in read_compact(path):
            if limit is not None and count >= limit:
                return
            d = json.loads(line)
            text = texts.get(d["t"], "")
            needs = tdet.needs_build(text)
            meta = {"fragment": d["f"], "step": d["step"], "sample": d["s"], "prompt_slot": d["p"],
                    "finish_reason": d.get("fin"), "instruction": text, "needs_build": needs,
                    "installs_compiler": cc.get(d["t"]),
                    "compile_task": (needs and cc[d["t"]]) if d["t"] in cc else None}
            yield Transcript(
                transcript_id=f"tmax-{d['f']}-{d['step']}-{d['p']}-{d['s']}", source_type="tmax", source_id=d["f"],
                source_uri=path, task_set="TMax-15K", task_id=d["t"], agent="tmax-rl-rollout",
                model="allenai/tmax-9b (training policy)", score=d["r"], success=d["r"] == 1,
                metadata=meta, messages=tmax_messages(text, d["x"]),
            )
            count += 1


async def import_tmax(compact_dir: str, db: str, tasks: str | None = None, fragments: list[str] | None = None,
                      limit: int | None = None) -> int:
    n = 0

    async def counted():
        nonlocal n
        async for t in tmax_transcripts(compact_dir, tasks, fragments, limit):
            n += 1
            yield t

    async with transcripts_db(db) as tdb:
        await tdb.insert(counted())
    return n


def write_atif(data: str, out_dir: str, models: list[str] | None = None, limit: int | None = None) -> int:
    """Write each terminus episode as <out_dir>/<model>/<trial>.json in the shape Harbor's model accepts."""
    from ..termgrade.scan import read_trials

    src = os.path.join(data, "data", "terminus")
    n = 0
    for name in sorted(os.listdir(src)):
        model = name.split(".")[0]
        if not name.endswith((".parquet", ".jsonl")) or (models and model not in models):
            continue
        os.makedirs(os.path.join(out_dir, model), exist_ok=True)
        k = 0
        for r in read_trials(os.path.join(src, name)):
            if limit is not None and k >= limit:
                break
            ep = r["terminus_episode"]
            if not ep:
                continue
            ep = json.loads(ep) if isinstance(ep, str) else ep
            ep.pop("post_cap_steps", None)
            extra = dict(ep.get("extra") or {})
            extra.update({"release_meta": ep.pop("release_meta", None), "task": r["task"], "trial": r["trial"],
                          "reward": r["reward"], "model_key": model})
            ep["extra"] = extra
            with open(os.path.join(out_dir, model, r["trial"] + ".json"), "w", encoding="utf-8") as f:
                json.dump(ep, f, ensure_ascii=False)
            k += 1
        n += k
    return n


async def import_termgrade(data: str, db: str, atif_dir: str, models: list[str] | None = None,
                           limit: int | None = None) -> int:
    try:
        from inspect_scout.sources import atif
        from inspect_scout.sources._atif.client import import_trajectory_model
        import_trajectory_model()
    except ImportError as e:
        raise SystemExit(f"Scout's ATIF reader is not available: {e}")
    written = write_atif(data, atif_dir, models, limit)
    print(f"wrote {written} trajectory files under {atif_dir}")
    n = 0

    async def counted():
        nonlocal n
        async for t in atif(path=atif_dir):
            # Scout's ATIF mapping leaves task and score empty; take them from the trial file we wrote.
            with open(t.source_uri, encoding="utf-8") as f:
                extra = json.load(f).get("extra") or {}
            t.task_set, t.task_id = "termgrade", extra.get("task")
            t.score, t.success = extra.get("reward"), extra.get("reward") == 1.0
            t.metadata = {**(t.metadata or {}), "trial": extra.get("trial"), "model_key": extra.get("model_key")}
            n += 1
            yield t

    async with transcripts_db(db) as tdb:
        await tdb.insert(counted())
    return n
