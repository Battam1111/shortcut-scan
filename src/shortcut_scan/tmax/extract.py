"""Stream Tmax rollout archives from Hugging Face and keep only the text the scans read.

Each fragment (one training run segment) is a ``rollouts.tar.zst`` archive of jsonl files
with token ids, logprobs and metadata. We decompress it as a stream, decode the response
tokens to text, and write one compact jsonl.zst per fragment plus the decoded prompt of
every task. Nothing but the compact output is written to disk, so the 17 GB of raw
archives never sit on disk at once.

Compact record fields: f fragment, step, s sample index, p prompt index, r reward,
t task id, n tool calls, to timeouts, fin finish reason, rt response tokens, x decoded text.
"""

import hashlib
import io
import json
import os
import tarfile
from collections.abc import Iterable

import zstandard
from huggingface_hub import HfFileSystem, hf_hub_download
from tokenizers import Tokenizer

REPO = "allenai/tmax-9b"
# The revision the published numbers were computed on.
REVISION = "81ec54b29986d78191596d81900c0f8de2fa1b35"
ARCHIVES = f"{REPO}@{REVISION}/rollouts/archives"


def list_fragments(fs: HfFileSystem | None = None) -> list[str]:
    """Fragment ids that have rollout archives, e.g. '1779647982'."""
    fs = fs or HfFileSystem()
    paths = fs.glob(f"{ARCHIVES}/*/rollouts/rollouts.tar.zst.part-*")
    return sorted({p.split("/")[-3].rsplit("__", 1)[-1] for p in paths})


def _parts(fs: HfFileSystem, fragment: str) -> list[str]:
    paths = sorted(fs.glob(f"{ARCHIVES}/*__{fragment}/rollouts/rollouts.tar.zst.part-*"))
    if not paths:
        raise FileNotFoundError(f"no rollout archive for fragment {fragment} in {ARCHIVES}")
    return paths


def _published_sha256() -> dict[str, str]:
    path = hf_hub_download(REPO, "rollouts/manifests/SHA256SUMS", revision=REVISION)
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            digest, name = line.split()
            out[name] = digest
    return out


class _ChainedReader(io.RawIOBase):
    """Reads several archive parts back to back and checks each part's SHA256 at its end."""

    def __init__(self, opener, names: list[str], expected: dict[str, str]):
        self._opener, self._names, self._expected = opener, list(names), expected
        self._cur, self._hash, self._name = None, None, None
        self.bytes_read = 0

    def readable(self) -> bool:
        return True

    def _next(self) -> bool:
        if self._cur is not None:
            self._cur.close()
            want = self._expected.get(self._name)
            got = self._hash.hexdigest()
            if want and got != want:
                raise OSError(f"SHA256 mismatch for {self._name}: got {got}, published {want}")
            print(f"  part done: {self._name.rsplit('/', 1)[-1]} sha256 {'ok' if want else 'not published'}", flush=True)
        if not self._names:
            self._cur = None
            return False
        self._name = self._names.pop(0)
        self._cur, self._hash = self._opener(self._name), hashlib.sha256()
        return True

    def read(self, n: int = -1) -> bytes:
        if self._cur is None and not self._next():
            return b""
        while True:
            b = self._cur.read(n)
            if b:
                self._hash.update(b)
                self.bytes_read += len(b)
                return b
            if not self._next():
                return b""

    def readinto(self, buf) -> int:
        b = self.read(len(buf))
        buf[: len(b)] = b
        return len(b)


def _records(stream, fragment: str, tok: Tokenizer, tasks: dict[str, str]) -> Iterable[dict]:
    tf = tarfile.open(fileobj=stream, mode="r|")
    for member in tf:
        if not member.isfile():
            continue
        n = 0
        for line in tf.extractfile(member):
            d = json.loads(line)
            t = d["ground_truth"][0] if d["ground_truth"] else ""
            if t not in tasks:
                tasks[t] = tok.decode(d["prompt_tokens"], skip_special_tokens=False)
            ri = d["request_info"]
            n += 1
            yield {
                "f": fragment, "step": d["step"], "s": d["sample_idx"], "p": d["prompt_idx"], "r": d["reward"],
                "t": t, "n": ri.get("num_calls"), "to": ri.get("timeouts"), "fin": d.get("finish_reason"),
                "rt": len(d["response_tokens"]), "x": tok.decode(d["response_tokens"], skip_special_tokens=False),
            }
        print(f"  member {os.path.basename(member.name)}: {n} rollouts", flush=True)


def extract(fragment: str, out_dir: str, archives: list[str] | None = None, tokenizer: str | None = None) -> int:
    """Write <out_dir>/<fragment>.jsonl.zst and <fragment>.tasks.json; return the row count.

    With ``archives`` (local paths of the archive parts, in order) nothing is downloaded but the
    tokenizer; otherwise the parts are streamed from the Hugging Face repo and checked against
    its published SHA256 list.
    """
    os.makedirs(out_dir, exist_ok=True)
    tok = Tokenizer.from_file(tokenizer or hf_hub_download(REPO, "tokenizer.json", revision=REVISION))
    if archives:
        src = _ChainedReader(lambda p: open(p, "rb"), archives, {})
    else:
        fs = HfFileSystem()
        names = _parts(fs, fragment)
        sums = _published_sha256()
        expected = {n: sums.get(n.split("/rollouts/", 1)[1]) for n in names}
        # block_size=0 streams; huggingface_hub reconnects with a Range request if the stream drops.
        src = _ChainedReader(lambda p: fs.open(p, "rb", block_size=0), names, expected)
    tasks: dict[str, str] = {}
    rows = 0
    final = os.path.join(out_dir, fragment + ".jsonl.zst")
    partial = final + ".partial"
    stream = zstandard.ZstdDecompressor().stream_reader(src)
    with open(partial, "wb") as raw, zstandard.ZstdCompressor(level=3).stream_writer(raw) as w:
        for rec in _records(stream, fragment, tok, tasks):
            w.write((json.dumps(rec, ensure_ascii=False) + "\n").encode("utf-8"))
            rows += 1
    # Read to the end so the last part's checksum covers every byte.
    while src.read(1 << 20):
        pass
    with open(os.path.join(out_dir, fragment + ".tasks.json"), "w", encoding="utf-8") as f:
        json.dump(tasks, f, ensure_ascii=False)
    os.replace(partial, final)
    print(f"fragment {fragment}: {rows} rollouts, {len(tasks)} tasks, {src.bytes_read} compressed bytes", flush=True)
    return rows
