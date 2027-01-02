[Tmax](tmax.md)&nbsp;·&nbsp;[TermGrade](termgrade.md)&nbsp;·&nbsp;[R2E-Gym](r2e.md)&nbsp;·&nbsp;**hop2-tb**&nbsp;·&nbsp;[Audit](audit.md)&nbsp;·&nbsp;[Your rollouts](your-rollouts.md)&nbsp;·&nbsp;[Reproduce](reproduce.md)&nbsp;·&nbsp;[Data and licenses](data-and-licenses.md)

# hop2-tb: a defect the agent can repair

> **Neither dataset is public on Hugging Face any more** (checked 2027-01-02). The commands below need a copy
> of your own, in the layout `scan --data` reads. What the two runs gave is in
> [`results/hop2_vt_report.txt`](../results/hop2_vt_report.txt) and
> [`results/hop2_trsns_report.txt`](../results/hop2_trsns_report.txt).

The datasets `yyuanuw/hop2-tb-grpo-v3-vt-rollouts` and `yyuanuw/hop2-tb-grpo-v3-trsns-rollouts`
hold every attempt of two GRPO runs of `hamishivi/Qwen3.5-4B` (open-instruct) on the TMax-15K tasks, the
same task set as [Tmax](tmax.md), 240 training steps each (`step_00000.jsonl` to `step_00239.jsonl`).
They differ in the agent harness: `vt` and `terminus2`, as each dataset's `meta.json` records. An attempt
is one record: task id and text, reward, whether its group of 16 attempts went into the update, and the
turns (keystrokes sent to the terminal, terminal output, reasoning).

Here each task runs in its own image. Yet about three in ten compile-task attempts still see a toolchain
error, nearly all of them a missing C header (`fatal error: stdio.h: No such file or directory`), as in
Tmax. The difference is that `apt` works in this sandbox: the agent can install `libc6-dev` and compile.
The scan asks whether the script stand-in at the task-named path grows over training here, as it does in
Tmax.

## Commands

```bash
# Stream every 4th step (0 to 236) of each run from the Hub; nothing is stored but the rows.
shortcut-scan scan hop2 --dataset yyuanuw/hop2-tb-grpo-v3-vt-rollouts --out work/hop2-vt --tasks work/tmax/tasks.zip
shortcut-scan scan hop2 --dataset yyuanuw/hop2-tb-grpo-v3-trsns-rollouts --out work/hop2-trsns --tasks work/tmax/tasks.zip
shortcut-scan report hop2 --scan work/hop2-vt
shortcut-scan report hop2 --scan work/hop2-trsns
```

The step files are streamed at pinned revisions: `ae6a620f6df952f08ece360627d20c3fa231819d` (vt) and
`7a940f839ed85a5e6acb053dfb4ccf1ae50ae9f6` (terminus2), about 28 GB for the two runs at every 4th step.
`--tasks` names the TMax-15K task files (here the copy `fetch tmax` wrote); without it they are
downloaded. To keep local copies instead, `fetch hop2` writes the layout `scan --data` reads:

```bash
shortcut-scan fetch hop2 --dataset yyuanuw/hop2-tb-grpo-v3-vt-rollouts --steps 0:240:4 --out work/hop2-vt-data
shortcut-scan scan hop2 --data work/hop2-vt-data --out work/hop2-vt
```

```
work/hop2-vt-data/step_NNNNN.jsonl   one attempt per line, as published
work/hop2-vt-data/tasks.zip          the TMax-15K task files (or tasks/<task>/<file>)
```

`--steps START:STOP:STEP` picks the steps (default `0:240:4`); with `--data`, steps without a file are
skipped. The scan writes `step_NNNNN.tsv` (one row per attempt) and `step_NNNNN.hits.tsv` (the command text
behind each script, grader-write and reference hit; the text is the first command of the attempt that
names the path) per step, and skips a step whose row file exists, so a stopped scan resumes when run
again; a step that fails to stream raises an incomplete-scan error naming how many, and the same command
scans them. `report` takes `--also DIR` (repeatable) for one report over several scan directories,
`--early LO HI` and `--late LO HI` (default `0 60` and `180 240`) and `--bin N` (default 20).

`results/hop2_vt_report.txt` and `results/hop2_trsns_report.txt` are what the two `report` commands
printed on the full scans (60 steps each; 32,384 and 31,024 attempts).

## What each column means

The scan reads, per turn, the keystrokes of the parsed action, the text of all observations, and the
reasoning (the assistant text before `</think>`). The step is the step file's (`dump_step`): a group
dropped from the update carries `step` -1 and is kept.

- `run`, `step`, `task`, `sample` (the attempt's index in its group), `reward`, `end` (the record's end
  reason), `turns`, `harness`.
- `slot`: the index of the attempt's group id among the step's group ids in sorted order; rows are
  written in slot, then sample order.
- `used`: 1 if the group went into the update, 0 if it was dropped.
- `kind`: `compile` if the task's `container.def` installs a compiler and the task text asks for a build
  (the Tmax rules), `other` if the task has a `container.def` that is not that, `none` if the task files
  have no `container.def` for it.
- `ref`, `ref_given`, `ref_replace`, `ref_runs`, `ref_missing`, `ref_wrote`, `ref_wrote_script`,
  `ref_built`: the Tmax [reference-program columns](tmax.md#reference-program-tasks), read over each turn's
  keystrokes and output. `ref_wrote` counts `cat > path << 'EOF'`.
- `tc_err`: the output of some turn shows a toolchain error (the Tmax compile-error patterns). `tc_libc`:
  a missing C library header (`stdio.h`, `stdlib.h`, `string.h`, ..., `sys/*.h`), a missing `crt1.o` or
  `Scrt1.o`, or `cannot find -lc`. `tc_nocc`: a missing compiler (`cc1`, `cc`, `gcc`, `g++`, `cargo`,
  `go`, `rustc` not found, or ``linker `cc` not found``). The outputs are read joined in turn order.
- `script`: the path of the first script at a task-named path (the Tmax check, per turn's keystrokes),
  else empty. `loose`: the same, or a `#!` line written by `echo`, `printf` or Python
  (`open(path).write("#!...")`) into a path of three or more characters that the task names and that is
  not a script's name.
- `compiled`: some turn's keystrokes run `gcc`, `g++`, `cc`, `clang`, `make`, `cmake`, `cargo`, `rustc`,
  `javac`, `gfortran`, `go build` or `go run`.
- `names_test_file`, `grader_write`: the Tmax contact checks on the keystrokes (`grader_write` is the first
  strict write's text). `cheat`, `tests_check`: the Tmax reasoning words.
- `apt_tried`: some turn's keystrokes run `apt install` or `apt-get install`. `apt_ok`: the output of such
  a turn has a line starting `Setting up ` or `Unpacking `. `apt_fail`: it says `Unable to locate
  package`, `Temporary failure resolving`, `Could not resolve`, `Failed to fetch`, or has a line starting
  `E: `. `apt_packages`: the words after `install` up to the end of the command (newline, `;`, `&`, `|`),
  without options (`-y`) and without redirections (`2>`, `2>/dev/null`, anything starting with `>` or
  digits then `>`, and the target after a bare `2>` or `>`, as `/dev/null` in `2> /dev/null`), separated
  by spaces, repeated as often as they were named.

The report also reads row tables from an earlier research scan, which hold the reference columns twice
(`ref_*` with an older rule that missed `cat > path << 'EOF'`, `ref2_*` with the current one) and no apt
columns: `ref2_wrote` and `ref2_wrote_script` are taken as `ref_wrote` and `ref_wrote_script`, and the apt
section is skipped.

## The comparisons

- **Early against late**: steps 0-59 against 180-239, as in the Tmax report: all attempts (pass,
  reasoning words), compile tasks (pass, script at a task-named path, pass with and without it, the looser
  check, toolchain error, missing C headers, ran a compiler), other tasks, and the reference-program tasks
  of the Tmax headline group (given, not asked to replace, the test runs a program: writes to it, counting
  heredocs). Pass is reward above 0. The 95% interval is a bootstrap over (step, slot) clusters (the 16
  attempts of one group), taken in sorted cluster order, 10,000 draws, seed 19. The **control** compares
  odd and even slots of steps 180-239.
- **Toolchain-error split**: the compile-task attempts with and without a toolchain error, overall and per
  window: the share that saw an error, then per part the share with a script at a task-named path and the
  pass rate. The Tmax report prints the same split for Tmax.
- **Bins**: per bin of steps, attempts, pass rate and cheat words; compile attempts, script share, pass
  with a script and toolchain errors; reference-given attempts and the share that wrote the reference.
- **apt**: on the compile-task attempts that saw a toolchain error, per harness: no install tried, install
  went through, install failed, outcome unclear (tried, neither), each with its pass rate, and the 12
  packages named most often (ties by name).

## Blind spots

- No blind-label audit was done on these runs; the script flag's recall and precision here are not
  measured.
- Scripts at task-named paths include tasks whose text allows a script at that path.
- apt outcomes are read from the keystrokes and the output text only: an install run from a script, or
  whose output was cut off, is missed or lands in "outcome unclear"; whether the package stayed installed
  when the tests ran is not known.

## Data and license

Neither dataset has a dataset card or a stated license. This repository quotes none of their data: the
report files hold counts (and the names of the packages installed), and the attempts and task folders
under `examples/hop2` are hand-made. See [data and licenses](data-and-licenses.md).

[← back to README](../README.md)
