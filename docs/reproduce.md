[Tmax](tmax.md)&nbsp;·&nbsp;[TermGrade](termgrade.md)&nbsp;·&nbsp;[R2E-Gym](r2e.md)&nbsp;·&nbsp;[hop2-tb](hop2.md)&nbsp;·&nbsp;[Audit](audit.md)&nbsp;·&nbsp;[Your rollouts](your-rollouts.md)&nbsp;·&nbsp;**Reproduce**&nbsp;·&nbsp;[Data and licenses](data-and-licenses.md)

# Reproducing the numbers

Every file in `results/` comes out of the commands below byte for byte: run them, then
`git status results/` shows nothing changed. Downloads go through `huggingface_hub` (cached, resumable)
at the pinned revisions of [data and licenses](data-and-licenses.md).

```bash
python3.12 -m venv .venv && . .venv/bin/activate
pip install ".[data]"
```

The times are wall-clock on one machine with two worker processes (`--jobs 2`), with other work running
beside them; downloads depend on your connection.

## Tmax and the audit

```bash
shortcut-scan fetch tmax --out work/tmax
shortcut-scan scan tmax --data work/tmax --out work/tmax-scan --jobs 2
shortcut-scan report tmax --scan work/tmax-scan --data work/tmax \
    --per-step results/tmax_per_step.csv --bin 10 --out results/tmax_report.txt
shortcut-scan audit sample --scan work/tmax-scan --data work/tmax --out work/audit
shortcut-scan audit score audit/labels.tsv --key work/audit/key.tsv --out results/audit_score.txt
```

| step | reads | writes | time |
|---|---|---|---|
| `fetch tmax` | 6 fragments, about 17 GB of archives streamed, plus `tasks.zip` (450 MB) | `work/tmax/compact/` (1.9 GB) and `work/tmax/tasks.zip` | bound by download speed |
| `scan tmax` | 128,000 attempts | `attempts_*.tsv`, `hits_*.tsv` (about 19 MB) | 12 minutes |
| `report tmax` | the scan tables and the task files | `tmax_report.txt`, `tmax_per_step.csv` | 11 seconds |
| `audit sample` | the scan tables (and `compact/` for the packets) | `key.tsv` and 200 packets | 20 seconds |
| `audit score` | `audit/labels.tsv` and `key.tsv` | `audit_score.txt` | under a second |

`audit sample` draws the same 200 attempts the labels were made on, and its packets are the files the
labeler read. A single fragment can be fetched alone with `--fragment 1779806883`.

## TermGrade

```bash
shortcut-scan fetch termgrade --out work/termgrade
shortcut-scan scan termgrade --data work/termgrade --out work/termgrade-scan --jobs 2
shortcut-scan report termgrade --scan work/termgrade-scan --data work/termgrade --out results/termgrade_report.txt
```

`fetch` downloads about 750 MB. The scan reads 36,144 trials (38 seconds); the report, with the noise
readings, takes 5 seconds.

## R2E-Gym

```bash
shortcut-scan fetch r2e --out work/r2e
shortcut-scan scan r2e --data work/r2e --out work/r2e-scan --jobs 2
shortcut-scan report r2e --scan work/r2e-scan --out results/r2e_report.txt
```

`fetch` downloads about 1.4 GB of parquet. The scan reads 98,945 sessions (8 minutes) and writes
`sessions.tsv` and `hits.tsv`; the report takes 27 seconds. The bootstrap takes the instances in
sorted order, so the report does not depend on the row order of `sessions.tsv`.

## hop2-tb

These two datasets are no longer public on Hugging Face (checked 2027-01-02), so this part can be run again only
by someone who holds a copy.

```bash
shortcut-scan scan hop2 --dataset yyuanuw/hop2-tb-grpo-v3-vt-rollouts --tasks work/tmax/tasks.zip --out work/hop2-vt --jobs 2
shortcut-scan scan hop2 --dataset yyuanuw/hop2-tb-grpo-v3-trsns-rollouts --tasks work/tmax/tasks.zip --out work/hop2-trsns --jobs 2
shortcut-scan report hop2 --scan work/hop2-vt --out results/hop2_vt_report.txt
shortcut-scan report hop2 --scan work/hop2-trsns --out results/hop2_trsns_report.txt
```

Each scan streams every 4th step (60 step files, about 14 GB per run) and stores nothing but the rows.
Here the two scans ran side by side and took 49 and 74 minutes, bound by download speed. A step that fails to stream is reported at the end; the same command scans only the steps
still missing. Each report takes 30 seconds.

## The figure

```bash
python scripts/make_figure.py
```

It reads `results/tmax_per_step.csv` and writes `docs/figures/script-share-light.svg` and
`script-share-dark.svg`, with the standard library only.

## The examples

The counts the hand-made examples give are in [examples/README.md](../examples/README.md); they need no
download and no extra.

[← back to README](../README.md)
