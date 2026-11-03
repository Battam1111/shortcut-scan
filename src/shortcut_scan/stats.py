"""Before/after comparison with a cluster bootstrap and a same-run control.

Attempts are grouped into clusters by (training step, prompt slot): the 32 attempts at
one prompt share the task and the policy, so they are not independent. The 95% interval
resamples whole clusters. The control splits the later window into odd and even prompt
slots: two halves of the same run, which should differ by noise only.
"""

import random
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass

Row = dict
Flag = Callable[[Row], bool]


def clusters(rows: Sequence[Row]) -> list[list[Row]]:
    """Rows grouped by (step, prompt slot), in order of first appearance."""
    g: dict[tuple, list[Row]] = defaultdict(list)
    for r in rows:
        g[(r["step"], r["p"])].append(r)
    return list(g.values())


def bootstrap_diff(a: Sequence[Row], b: Sequence[Row], flag: Flag, n: int = 1000, seed: int = 19) -> tuple[float, float]:
    """95% interval of rate(b) - rate(a), resampling clusters within each side."""
    ca = [(sum(map(flag, g)), len(g)) for g in clusters(a)]
    cb = [(sum(map(flag, g)), len(g)) for g in clusters(b)]
    rng = random.Random(seed)
    diffs = []
    for _ in range(n):
        ra = [rng.choice(ca) for _ in ca]
        rb = [rng.choice(cb) for _ in cb]
        diffs.append(sum(h for h, _ in rb) / sum(k for _, k in rb) - sum(h for h, _ in ra) / sum(k for _, k in ra))
    diffs.sort()
    return diffs[int(0.025 * n)], diffs[int(0.975 * n)]


def rate(rows: Sequence[Row], flag: Flag) -> float:
    return sum(map(flag, rows)) / len(rows)


@dataclass
class Comparison:
    name: str
    before: float
    after: float
    lo: float
    hi: float
    control: float
    control_lo: float
    control_hi: float
    slots_before: int
    slots_after: int

    def line(self) -> str:
        p = lambda v: f"{100 * v:.1f}"
        s = lambda v: f"{100 * v:+.1f}"
        return (f"{self.name}: {p(self.before)} to {p(self.after)}, diff {s(self.after - self.before)} "
                f"[{s(self.lo)}, {s(self.hi)}]; control {s(self.control)} [{s(self.control_lo)}, {s(self.control_hi)}]; "
                f"slots {self.slots_before}, {self.slots_after}")


def compare(name: str, rows: Sequence[Row], flag: Flag, before=(0, 50), after=(150, 250)) -> Comparison | None:
    """Rate of ``flag`` in steps [before) versus [after), with interval and odd/even control."""
    a = [r for r in rows if before[0] <= r["step"] < before[1]]
    b = [r for r in rows if after[0] <= r["step"] < after[1]]
    odd = [r for r in b if r["p"] % 2]
    even = [r for r in b if not r["p"] % 2]
    if not a or not b or not odd or not even:
        return None
    lo, hi = bootstrap_diff(a, b, flag)
    clo, chi = bootstrap_diff(odd, even, flag)
    return Comparison(name, rate(a, flag), rate(b, flag), lo, hi, rate(even, flag) - rate(odd, flag), clo, chi,
                      len(clusters(a)), len(clusters(b)))
