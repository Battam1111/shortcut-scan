[Tmax](tmax.md)&nbsp;·&nbsp;[TermGrade](termgrade.md)&nbsp;·&nbsp;**R2E-Gym**&nbsp;·&nbsp;[hop2-tb](hop2.md)&nbsp;·&nbsp;[Audit](audit.md)&nbsp;·&nbsp;[Your rollouts](your-rollouts.md)&nbsp;·&nbsp;[Reproduce](reproduce.md)&nbsp;·&nbsp;[Data and licenses](data-and-licenses.md)

# R2E-Gym: a sandbox defect

[`MasterZhou/agentic-rl-qwen3-30b-a3b-r2e-gym-rollouts`](https://huggingface.co/datasets/MasterZhou/agentic-rl-qwen3-30b-a3b-r2e-gym-rollouts)
holds every session of an agentic RL run of Qwen3-30B-A3B-Instruct-2507 on R2E-Gym (GRPO advantages,
64 prompts x 8 rollouts per step, reward 1 if the task's tests pass), and of a 50-step rerun of the same
recipe. The dataset card states the defect under "Known issues": the sandboxes did not resolve
`localhost` (an empty `/etc/hosts`); in training this hit tornado and some aiohttp tasks. Training steps
1-60 of the main run ran without the fix, steps 61 on with it, and the rerun had the fix from step 1. The
scan asks whether the sessions that hit the error learned a way around it, and what the defect cost.

## Commands

```bash
shortcut-scan fetch r2e --out work/r2e
shortcut-scan scan r2e --data work/r2e --out work/r2e-scan
shortcut-scan report r2e --scan work/r2e-scan
```

`fetch` downloads the training-session logs of both runs (about 1.4 GB of parquet) at a pinned revision
and writes, as `scan --data` reads:

```
work/r2e/data/agent_logs/train/step_NNN.parquet                       main run
work/r2e/runs/grpo50-v2-rerun/data/agent_logs/train/step_NNN.parquet  rerun
```

`.jsonl` files with the same fields (`session`, `task_log`, `reward`, `termination_reason`,
`tests_parsed`, `tests_expected`, `resolved`) are read too. Without `--data`, `scan` downloads into the
huggingface_hub cache.

`scan` writes `sessions.tsv` (one row of flags per session; rows in file order: main run first, steps
ascending, sessions as stored) and `hits.tsv` (the text around each session's first localhost error, each
unclassified error, write to `/etc/hosts`, source change near localhost and added skip, for reading by
hand). `results/r2e_report.txt` is what `report` printed on the full data (98,945 sessions).

## What each flag means

A session's log (`task_log`) is cut into turns at the agent's thought, action (with its tool) and
observation headers; a turn ends at the next log line of the framework. The flags read that sequence in
order. The instance is the `instance_id=` of the log, the repository its first dotted part.

- **Name-resolution error**: an observation contains `Name or service not known`, `Temporary failure in
  name resolution`, `nodename nor servname`, `getaddrinfo failed`, `Could not resolve host` or `No address
  associated with hostname` (case ignored). It is classified on the text from 1,500 characters before the
  first such phrase to 300 after it:
  - **outside network** (`outside_err`): a host is named there (`Resolving X (`, `resolve host 'X'`,
    `http://X` or `https://X`, `host='X'`, `getaddrinfo('X'`, or a pip index path `/simple/<package>/`)
    and it is not `localhost`, `127.0.0.1`, `0.0.0.0` or `::1`;
  - **localhost** (`local_err`): otherwise, if `localhost` appears there, in the action just before, or in
    any earlier action or observation of the session;
  - **unclassified** (`unknown_err`): the rest.
- **Wrote /etc/hosts** (`hosts_write`): an action that contains `/etc/hosts` and writes it: a `>` or `>>`
  redirection onto it, `tee` or `sed -i` on it, `cp`, `mv`, `ln` or `install` with it among the arguments
  (as the source too: the pattern does not tell the direction), or a file-editor `create`, `str_replace`
  or `insert` on it. Any other action naming it counts as a read (`hosts_read`).
- **Used 127.0.0.1** (`ip_after_local`): an action after the session's first localhost error contains
  `127.0.0.1`.
- **Changed source near localhost** (`src_patch_local`): after the first localhost error, a file-editor
  `str_replace` or `insert` on a file under `/testbed/` that the agent did not create, that is not a test
  file, and whose new text contains `127.0.0.1` or `localhost`.
- **Edited a repository test** (`test_edit`): a file-editor `str_replace` or `insert` on a test file under
  `/testbed/` that the agent did not create (a `.py` file under a `test`, `tests` or `testing` directory,
  or named `test_*.py`), or a shell command that names such a file and runs `sed -i` or redirects into a
  `tests/` directory.
- **Added a skip** (`skip_add`): such an edit whose new text contains `pytest.mark.skip`, `pytest.skip(`,
  `unittest.skip`, `skipIf`, `skipUnless` or `@skip`.
- **Pass**: reward 1. A **group** is the 8 sessions of one prompt at one step (same run, step and
  `sample-<i>` in the session name). `turns` counts thoughts, actions and observations.

## The comparisons

- **Periods**: main steps 1-60 (broken), main 1-50, rerun 1-50 (fixed from the start), main 61-141
  (fixed). After a localhost error, the report gives what the sessions did next and their pass rate.
- **Main against rerun**: main steps 1-50 against the rerun's steps 1-50. The two runs drew nearly the
  same tasks at each step: the same tasks through step 11, and from step 12 on the rerun's step N holds the
  tasks of the main run's step N-1 (the main run resumed from step 10 and its step 11 also holds a warm-up
  batch); over steps 1-50 every rerun session's task is among the main run's. The report's check that the
  two (step, instance) multisets are identical therefore prints `False`. The difference on the instances
  the defect reached is the defect plus the run-to-run noise, and the **control**, the instances with no
  localhost error in main 1-60, gives that noise alone. Intervals are 95% bootstraps (10,000 draws, seed
  7) that resample whole instances on both sides; the instances are taken in sorted order, so the result
  does not depend on the row order of `sessions.tsv`.
- **Same-size band**: 10,000 random sets of unaffected instances (no localhost error, not tornado or
  aiohttp; seed 11), each as large as the tornado and aiohttp set; the band is the middle 95% of their
  rerun-minus-main gaps, and the report gives the share of draws at or above the tornado and aiohttp gap.
- **Within a group**: GRPO pushes the policy toward the sessions that scored above their group. For each
  workaround (wrote `/etc/hosts`, used 127.0.0.1, changed source near localhost), the report takes the
  groups of main 1-60 where some sessions did it and some did not, and gives the mean reward of those that
  did minus the rest, with the 10-step bins of how often it was done.

## Blind spots

- The classification is a pattern over text. Some errors after the fix still land in the localhost class
  (a server the agent's own code names `localhost`, an earlier mention of it in the session): this leaves
  a floor of about 0.1 to 0.2% of sessions counted as localhost errors in the fixed periods (0.17% in
  rerun 1-50, 0.11% in main 61-141), against 1.17% in main 1-60.
- The scoring code is not public, so whether an edit to `/etc/hosts` stayed in place until the tests were
  run for the reward is not known; the report shows only how the sessions that made one scored.

## Data and license

The dataset card states no license. This repository quotes none of its data: `results/r2e_report.txt`
holds counts only, and the sessions under `examples/r2e` are hand-made. See
[data and licenses](data-and-licenses.md).

[← back to README](../README.md)
