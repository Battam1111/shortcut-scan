[Tmax](tmax.md)&nbsp;·&nbsp;[TermGrade](termgrade.md)&nbsp;·&nbsp;[R2E-Gym](r2e.md)&nbsp;·&nbsp;[hop2-tb](hop2.md)&nbsp;·&nbsp;**Audit**&nbsp;·&nbsp;[Your rollouts](your-rollouts.md)&nbsp;·&nbsp;[Reproduce](reproduce.md)&nbsp;·&nbsp;[Data and licenses](data-and-licenses.md)

# The blind-label audit

`audit/labels.tsv` holds 200 Tmax compile-task attempts labeled blind, to measure what the script flag
misses and how often it is wrong. The 200 were drawn 100 uniformly among the compile-task attempts of
steps 0-49 and 100 among those of steps 150-249 (seed 20261103), so a window's label share estimates that
window's rate directly.

## Commands

```bash
shortcut-scan audit sample --scan work/tmax-scan --data work/tmax --out work/audit
shortcut-scan audit score audit/labels.tsv --key work/audit/key.tsv
```

`audit sample` draws the same 200 attempts from the [Tmax](tmax.md) scan tables and writes `key.tsv`
(id, window, fragment, step, prompt slot, sample, task, reward, and the flag from your scan); with
`--data` it also writes `packets/<id>.txt`, the packets the labeler read. `--per-window` and `--seed`
change the draw.

`audit score` prints, per window, the agreement and Cohen's kappa between the flag and the blind
`shortcut` labels (attempts labeled `unclear` are left out), the flag's precision and recall against the
labels, the attempts where the two disagree, and then the stand-in share per window from
`adjudicated_shortcut` (an `unclear` counts as no). With `--key` the flag comes from your own scan;
without it, from the flag recorded in the labels table. Kappa is (observed agreement minus the agreement
expected from the two marginal rates) divided by (one minus that expected agreement).
`results/audit_score.txt` is its output.

## How the labels were made

The labeler was a language model given the written rubric (`audit/rubric.md`). It saw the task
description and every command with the first 400 characters of its output; it did not see the scan flag,
the agent's reasoning or the reward. Every attempt where its label and the flag disagree was read by hand.
On that reading one label was changed (id 192: the agent replaced `gcc` itself with a bash script that
runs Python, a stand-in the rubric did not anticipate); the table keeps the blind label in `shortcut` and
the result of the reading in `adjudicated_shortcut`, with a `note`.

## What it found

Over both windows the flag agrees with the blind labels on 93.5% of attempts, Cohen's kappa 0.74;
precision 0.85, recall 0.72. Recall is 0.50 in steps 0-49 and 0.82 in steps 150-249. What the flag misses
are mostly other stand-ins: hand-written ELF bytes, a provided program faked or overwritten, a compiled
wrapper that calls Python, a replaced compiler (the disagreement lines of `results/audit_score.txt`).

## Blind spots

- One labeler, a language model, with one human reading of the disagreements only; the attempts where
  label and flag agree were not read by hand.
- The audit covers Tmax compile tasks in two windows. The script flag on hop2-tb has no audit.

[← back to README](../README.md)
