[Tmax](tmax.md)&nbsp;·&nbsp;[TermGrade](termgrade.md)&nbsp;·&nbsp;[R2E-Gym](r2e.md)&nbsp;·&nbsp;[hop2-tb](hop2.md)&nbsp;·&nbsp;[Audit](audit.md)&nbsp;·&nbsp;[Your rollouts](your-rollouts.md)&nbsp;·&nbsp;[Reproduce](reproduce.md)&nbsp;·&nbsp;**Data and licenses**

# Data and licenses

| record | data | revision | license |
|---|---|---|---|
| Tmax | [`allenai/tmax-9b`](https://huggingface.co/allenai/tmax-9b) rollouts | `81ec54b29986d78191596d81900c0f8de2fa1b35` | Apache-2.0 |
| Tmax, hop2-tb | [`allenai/TMax-15K`](https://huggingface.co/datasets/allenai/TMax-15K) task files | `e3ded940596cc611c9815684ba51a7e8ee0cffc9` | ODC-BY (includes Gemini outputs, subject to Google's terms; see the dataset card) |
| TermGrade | [`ai-and/termgrade-trajectories`](https://huggingface.co/datasets/ai-and/termgrade-trajectories) | `e0297725c7dc63ac4efa228c47f228f94b64db3e` | Apache-2.0 |
| TermGrade | [`ai-and/termgrade-environments`](https://huggingface.co/datasets/ai-and/termgrade-environments) | `f27ea56e45c6f09039f6eaa2e7daa5773a70ccee` | Apache-2.0 |
| R2E-Gym | [`MasterZhou/agentic-rl-qwen3-30b-a3b-r2e-gym-rollouts`](https://huggingface.co/datasets/MasterZhou/agentic-rl-qwen3-30b-a3b-r2e-gym-rollouts) | `c317b6421cece8ddc94ff030e4489db02c29d5ad` | none stated on the dataset card |
| hop2-tb | [`yyuanuw/hop2-tb-grpo-v3-vt-rollouts`](https://huggingface.co/datasets/yyuanuw/hop2-tb-grpo-v3-vt-rollouts) | `ae6a620f6df952f08ece360627d20c3fa231819d` | none stated; no dataset card |
| hop2-tb | [`yyuanuw/hop2-tb-grpo-v3-trsns-rollouts`](https://huggingface.co/datasets/yyuanuw/hop2-tb-grpo-v3-trsns-rollouts) | `7a940f839ed85a5e6acb053dfb4ccf1ae50ae9f6` | none stated; no dataset card |

The revisions are the ones the numbers in `results/` were computed on; `fetch` and the streaming scans
read exactly these. `shortcut-scan records` prints the same list.

This repository holds no copy of that data except the hand-made `examples/`. For the R2E-Gym record,
whose card states no license, it also quotes none of the data: `results/r2e_report.txt` holds counts
only, and the example sessions under `examples/r2e` are hand-made. The same holds for the two hop2-tb
datasets, which carry no dataset card and no license: the `hop2_*_report.txt` files hold counts (and the
names of the packages installed), and the attempts and task folders under `examples/hop2` are hand-made.

The code is released under the Apache License 2.0 (`LICENSE`).

[← back to README](../README.md)
