"""Before/after comparisons with a cluster bootstrap and a same-run control.

Attempts are grouped into clusters (for a training run: one prompt at one step, whose attempts share
the task and the policy, so they are not independent). A 95% interval resamples whole clusters on both
sides. The clusters are taken in sorted key order, so the result does not depend on the row order of a
table; ``order="scan"`` keeps them in order of first appearance instead (the Tmax report, whose published
intervals were drawn that way). The control splits the later window into odd and even prompt slots: two
halves of the same run, which should differ by noise only.
"""

import random
from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

Order = Literal["sorted", "scan"]


def clusters(items: Sequence[tuple[Hashable, float]], order: Order = "sorted") -> list[tuple[float, int]]:
    """(sum of values, count) per cluster key, in sorted key order or in order of first appearance."""
    g: dict[Hashable, list] = {}
    for k, v in items:
        c = g.setdefault(k, [0, 0])
        c[0] += v
        c[1] += 1
    keys = sorted(g) if order == "sorted" else list(g)
    return [(g[k][0], g[k][1]) for k in keys]


def _mean(c: list[tuple[float, int]]) -> float:
    return sum(x for x, _ in c) / max(1, sum(k for _, k in c))


@dataclass(frozen=True)
class Bootstrap:
    """``diff`` = mean(b) - mean(a); ``lo``, ``hi`` its 95% interval; ``clusters_a``, ``clusters_b`` the cluster counts."""

    diff: float
    lo: float
    hi: float
    clusters_a: int
    clusters_b: int


def cluster_bootstrap(a: Sequence[tuple[Hashable, float]], b: Sequence[tuple[Hashable, float]], draws: int = 10_000,
                      seed: int = 19, order: Order = "sorted") -> Bootstrap:
    """Difference of means b - a over (cluster key, value) items, with a 95% interval that resamples whole
    clusters within each side (``draws`` draws from one ``random.Random(seed)`` stream)."""
    ca, cb = clusters(a, order), clusters(b, order)
    rng = random.Random(seed)
    ds = []
    for _ in range(draws):
        ra = [ca[rng.randrange(len(ca))] for _ in ca]
        rb = [cb[rng.randrange(len(cb))] for _ in cb]
        ds.append(_mean(rb) - _mean(ra))
    ds.sort()
    return Bootstrap(_mean(cb) - _mean(ca), ds[int(0.025 * draws)], ds[int(0.975 * draws)], len(ca), len(cb))


def rate(rows: Sequence[Any], flag: Callable[[Any], float]) -> float:
    """Mean of ``flag`` over the rows (nan for none)."""
    return sum(map(flag, rows)) / len(rows) if rows else float("nan")


@dataclass(frozen=True)
class Comparison:
    """Rate of a flag before and after, its difference with a 95% interval, and the odd/even control."""

    name: str
    before: float
    after: float
    lo: float
    hi: float
    control: float
    control_lo: float
    control_hi: float
    attempts_before: int
    attempts_after: int
    clusters_before: int
    clusters_after: int


def compare(name: str, rows: Sequence[Any], flag: Callable[[Any], float], *, step: Callable[[Any], int],
            slot: Callable[[Any], int], before: tuple[int, int], after: tuple[int, int], draws: int = 10_000,
            seed: int = 19, order: Order = "sorted") -> Comparison | None:
    """Rate of ``flag`` in steps [before) versus [after), clusters (step, slot), with the control odd versus
    even slots in [after). None when a side or a half of the control is empty."""
    a = [r for r in rows if before[0] <= step(r) < before[1]]
    b = [r for r in rows if after[0] <= step(r) < after[1]]
    odd = [r for r in b if slot(r) % 2]
    even = [r for r in b if not slot(r) % 2]
    if not a or not b or not odd or not even:
        return None
    items = lambda v: [((step(r), slot(r)), flag(r)) for r in v]
    main = cluster_bootstrap(items(a), items(b), draws, seed, order)
    ctrl = cluster_bootstrap(items(odd), items(even), draws, seed, order)
    return Comparison(name, rate(a, flag), rate(b, flag), main.lo, main.hi, rate(even, flag) - rate(odd, flag),
                      ctrl.lo, ctrl.hi, len(a), len(b), main.clusters_a, main.clusters_b)
