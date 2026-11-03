"""How much a TermGrade score moves for reasons other than the model, from the public trial table.

1  rerun noise: same model, same tasks, 4 trials against the other 4 (simulated and analytic),
   and the analytic 5-vs-5 figure.
1b which tasks: spread of the score across random 89-task subsets, 8 trials each.
2  settings, paired by task: reasoning on minus off (gemma_think - gemma), and AMD minus H200
   serving for the models that ran on both.

The random draws follow one seeded stream in this order, so the numbers are exactly repeatable.
"""

import math
import os
import random
from collections import defaultdict

import pyarrow.parquet as pq

MODELS = ["gemma", "gemma_think", "qwen", "kimi"]
SUBSET = 89
SEED = 20261102


def load(data: str) -> tuple[list[tuple], dict]:
    """Counted rows (model, task, reward, serving stack) in file order, and rewards by model and task."""
    t = pq.read_table(os.path.join(data, "data", "trials.parquet"),
                      columns=["model", "task", "reward", "serving_stack", "counts_toward_k"]).to_pylist()
    rows = [(r["model"], r["task"], r["reward"], r["serving_stack"]) for r in t if r["counts_toward_k"]]
    by: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for m, task, r, _ in rows:
        by[m][task].append(r or 0.0)
    return rows, by


def _pct(xs: list[float], q: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))]


def _paired(name: str, A: dict, B: dict) -> str:
    ts = [t for t in A if t in B and A[t] and B[t]]
    d = [sum(A[t]) / len(A[t]) - sum(B[t]) / len(B[t]) for t in ts]
    mu = sum(d) / len(d)
    se = (sum((x - mu) ** 2 for x in d) / (len(d) - 1)) ** 0.5 / len(d) ** 0.5 if len(d) > 1 else float("nan")
    return (f"{name}: tasks {len(ts)}, trials {sum(len(A[t]) for t in ts)} and {sum(len(B[t]) for t in ts)}, "
            f"diff {round(100 * mu, 2)} points, se {round(100 * se, 2)}")


def noise(data: str) -> list[str]:
    rows, by = load(data)
    rng = random.Random(SEED)
    out = [f"--- noise, counted rows {len(rows)}",
           f"== 1 rerun noise: {SUBSET} tasks, 4 trials against the other 4 of the same model, points"]
    for m in MODELS:
        tasks = [t for t in by[m] if len(by[m][t]) == 8]
        sig = [sum(by[m][t]) / 8 for t in tasks]
        meanvar = sum(p * (1 - p) * 8 / 7 for p in sig) / len(sig)
        diffs = []
        for _ in range(4000):
            a = b = 0.0
            for t in rng.sample(tasks, SUBSET):
                x = by[m][t][:]
                rng.shuffle(x)
                a += sum(x[:4]) / 4
                b += sum(x[4:]) / 4
            diffs.append(100 * (a - b) / SUBSET)
        sd = (sum(d * d for d in diffs) / len(diffs)) ** 0.5
        an4 = 100 * math.sqrt(2 * meanvar / (4 * SUBSET))
        an5 = 100 * math.sqrt(2 * meanvar / (5 * SUBSET))
        out.append(f"{m}: tasks {len(tasks)}, pass {round(100 * sum(sig) / len(sig), 2)}, mean within-task var "
                   f"{round(meanvar, 4)} | 4v4 sd {round(sd, 2)}, analytic {round(an4, 2)} | abs diff p50/p90/p95 "
                   f"{[round(_pct([abs(d) for d in diffs], q), 2) for q in (.5, .9, .95)]} | 5v5 analytic sd "
                   f"{round(an5, 2)} | share of tasks with 0<p<1 {round(sum(1 for p in sig if 0 < p < 1) / len(sig), 3)}")
    out.append(f"== 1b which {SUBSET} tasks: spread of the score across random {SUBSET}-task sets, 8 trials each")
    for m in MODELS:
        tasks = [t for t in by[m] if len(by[m][t]) == 8]
        s = [100 * sum(sum(by[m][t]) / 8 for t in rng.sample(tasks, SUBSET)) / SUBSET for _ in range(4000)]
        mu = sum(s) / len(s)
        sd = (sum((x - mu) ** 2 for x in s) / len(s)) ** 0.5
        out.append(f"{m}: mean {round(mu, 2)}, sd {round(sd, 2)}, p2.5/p97.5 {round(_pct(s, .025), 1)} {round(_pct(s, .975), 1)}")
    out.append("== 2 settings, paired by task")
    out.append(_paired("gemma_think - gemma", by["gemma_think"], by["gemma"]))
    for m in ["glm", "kimi", "deepseek"]:
        A, B = defaultdict(list), defaultdict(list)
        for mm, t, r, stack in rows:
            if mm == m:
                (A if stack == "amd" else B)[t].append(r or 0.0)
        out.append(_paired(f"{m} amd - h200", A, B))
    return out
