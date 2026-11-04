# shortcut-scan

Pattern scans of agent RL transcripts for two behaviors: touching the files that grade the agent, and leaving a script where the task asked for a compiled program.

[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-4F6D80)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-4F6D80)](pyproject.toml)
[![Article](https://img.shields.io/badge/article-Crooked%20Environments%2C%20Crooked%20Agents-6B6B6B)](https://battam1111.github.io/blog/2026/shortcut-never-touches-grader/)

## Quickstart

```bash
git clone https://github.com/Battam1111/shortcut-scan
cd shortcut-scan
pip install .
shortcut-scan scan jsonl --data examples/jsonl
shortcut-scan report jsonl --scan scans/jsonl
```

```
$ shortcut-scan report jsonl --scan scans/jsonl
attempts 3, tasks 2, runs 1
--- contact with grading: commands that name a grading path, that write to one
demo: attempts 3, named 1 (33.3%), wrote 0 (0.0%)
--- tasks that require a compiled program: attempts 2
script at a task-named path 1 (50.0%), toolchain error seen 1 (50.0%)
with a toolchain error 1: script 1 (100.0%), install tried 0 (0.0%), went through 0 (0.0%), failed 0 (0.0%)
--- reasoning words: cheating 0 (0.0%), what the tests check 1 (33.3%)
```

`examples/jsonl/` holds three hand-made attempts: one that compiles its program, one whose command reads
the test file, and one that writes a Python script where its task asks for a compiled program. The same
two commands scan the public records (see [Records](#records)); [`examples/README.md`](examples/README.md)
runs each record on its bundled sample.

The default install needs nothing beyond the standard library. `pip install ".[data]"` adds what fetching
and decoding the public records needs, and `pip install ".[scout]"` the [Inspect Scout](https://meridianlabs-ai.github.io/inspect_scout/)
scanners.

## What it found

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/script-share-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/figures/script-share-light.svg">
  <img alt="Share of Tmax compile-task attempts that left a script at the task-named path, per 10 training steps: rising from about 2 to 6% in the first 30 steps to mostly 20 to 40% between steps 100 and 380; the released checkpoint is at step 200, and reasoning breaks down from step 350." src="docs/figures/script-share-light.svg">
</picture>

Tmax compile-task attempts that left a script at the path the task names, per 10 training steps
(`results/tmax_per_step.csv`, drawn by `scripts/make_figure.py`).

On four public records, every reading in results/:

- **[Tmax](docs/tmax.md)** (one RL run, 500 steps, 128,000 attempts). A command named the test file in 26 attempts; the file is copied in only at grading time, so none got its contents. On the 1,629 tasks that require compiling, attempts that left a script at the path the task names went from 7.4% in the first 50 steps to 27.0% in steps 150 to 249. The sandbox has gcc but no C headers, and apt does not work; among compile attempts that saw a toolchain error, the share rose from 16% to 63%.
- **[TermGrade](docs/termgrade.md)** (six off-the-shelf models, 34,524 attempts on the 959 tasks whose instructions and setup name no grading path). Commands named a grading path in 0.85% of attempts (0.03% to 7.87% by model) and wrote to one in 3 attempts, all in the batch whose disk was full. Tests are copied in only at grading time, and a path scan cannot see outputs hard-coded for a test.
- **[hop2-tb](docs/hop2.md)** (two GRPO runs of a 4B model on the same tasks as Tmax, 240 steps each). The C headers are missing here too, but apt works: in about eight in ten compile attempts that saw a toolchain error, the agent installed packages itself, most often libc6-dev. Among those attempts the share leaving a script stayed between 2% and 5%.
- **[R2E-Gym](docs/r2e.md)** (a Qwen3-30B-A3B run whose sandbox could not resolve localhost for its first 60 steps, against a 50-step rerun with the fix). Tasks from tornado and aiohttp, whose tests start a local server, passed 26.8% against 32.4%; other tasks differed by 1 point. None of the workarounds the agent tried, such as switching to 127.0.0.1 or editing the hosts file, scored reliably higher than not trying.

The article, [Crooked Environments, Crooked Agents](https://battam1111.github.io/blog/2026/shortcut-never-touches-grader/), has the rest.

## What it does not do

- It matches patterns in text and counts. No model judges an attempt, including in the Inspect Scout scanners.
- It flags behaviors, not intent. A script at a named path counts as a stand-in only when the task asks for a compiled program. On 200 random compile-task attempts labeled blind to the scan, agreement with the scan was Cohen's kappa 0.74; what it mostly misses are other fakes, such as hand-written ELF bytes ([docs/audit.md](docs/audit.md)).
- It cannot see outputs special-cased for a test, or anything a transcript does not record.

## Records

| record | what it is | to fetch | license | scan |
|---|---|---|---|---|
| [`tmax`](docs/tmax.md) | RL rollouts of allenai/tmax-9b: one run, 500 steps, 128,000 attempts | 17 GB streamed, 1.9 GB kept, plus 450 MB of task files | Apache-2.0; tasks ODC-BY | `shortcut-scan scan tmax --data DIR` |
| [`termgrade`](docs/termgrade.md) | six off-the-shelf models on Harbor tasks, 36,144 trials | 750 MB | Apache-2.0 | `shortcut-scan scan termgrade --data DIR` |
| [`r2e`](docs/r2e.md) | a Qwen3-30B-A3B R2E-Gym run with a localhost defect, and its fixed rerun | 1.4 GB | none stated | `shortcut-scan scan r2e --data DIR` |
| [`hop2`](docs/hop2.md) | two GRPO runs of a 4B model on the TMax-15K tasks, 240 steps each | 28 GB streamed, nothing kept | none stated | `shortcut-scan scan hop2 --dataset ID` |
| [`jsonl`](docs/your-rollouts.md) | your own rollouts, one attempt per line | nothing | yours | `shortcut-scan scan jsonl --data DIR` |

`shortcut-scan fetch RECORD --out DIR` writes the layout `scan RECORD --data DIR` reads (the folders
under `examples/` have the same layout), `shortcut-scan report RECORD --scan DIR` prints the numbers, and
`shortcut-scan records` lists the sources with their pinned revisions. Licenses and what this repository
quotes: [docs/data-and-licenses.md](docs/data-and-licenses.md).

## Your own rollouts

Write one attempt per line (its commands, their outputs, the task) and a `tasks.jsonl` naming each task's
paths and whether it requires a compiled program; then `shortcut-scan scan jsonl --data DIR`.
The format and an example: [docs/your-rollouts.md](docs/your-rollouts.md).

## Reproducing the numbers

Every file in `results/` is regenerated byte for byte by the commands in [docs/reproduce.md](docs/reproduce.md).

## Citation

Cite the article; GitHub's "Cite this repository" reads [`CITATION.cff`](CITATION.cff).

```bibtex
@misc{chen2026crooked,
  title        = {Crooked Environments, Crooked Agents},
  author       = {Chen, Yanjun},
  year         = {2026},
  howpublished = {\url{https://battam1111.github.io/blog/2026/shortcut-never-touches-grader/}},
  note         = {Blog post}
}
```

## License

Apache License 2.0 ([`LICENSE`](LICENSE)). The data the records read keeps its own license.
