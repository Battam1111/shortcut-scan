# Changelog

## 0.1.0 (2026-11-04)

The first public release.

- **Two detectors over one record type.** Every adapter turns an upstream attempt into an `Attempt`
  (commands, outputs, reasoning, pass); the detectors read only that: grading-path contact, a script at
  the path the task names, writing the reference program, a compile error seen, install attempts and
  their outcomes, and reasoning words. Records that grade in different places differ only in the
  `GradingPaths` they pass.
- **Five records**, each one module in a registry: Tmax (allenai/tmax-9b RL rollouts), TermGrade
  (ai-and/termgrade-trajectories), R2E-Gym (the localhost-defect run and its rerun), hop2-tb (two GRPO
  runs on the TMax-15K tasks) and `jsonl` (your own rollouts, one attempt per line with a sidecar of task
  facts).
- **Command line**: `shortcut-scan records`, `fetch`, `scan`, `report`, `audit sample|score` and
  `scout import|results`. `fetch` writes the layout `scan --data` reads, and `examples/` uses the same
  layouts.
- **Statistics**: a cluster bootstrap with an odd/even same-run control, and for R2E-Gym a
  same-size noise band and within-group comparisons.
- **The blind-label audit** of the script flag: 200 labeled compile-task attempts, the rubric, and the
  scorer.
- **Inspect Scout** importers and two pattern scanners (the `scout` extra).
- **`results/`**: the reports of the full runs, which the code regenerates byte for byte
  (`docs/reproduce.md`).
- No required dependencies: the examples, the `jsonl` record and plain `.jsonl` copies of every record
  scan with the standard library. The `data` extra reads the published `.parquet` and `.zst` files and
  fetches them; the `scout` extra adds Inspect Scout.
