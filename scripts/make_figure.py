"""Draw docs/figures/script-share-{light,dark}.svg from results/tmax_per_step.csv (standard library only).

The share of Tmax compile-task attempts that left a script at the path the task names, per bin of 10
training steps, with the released checkpoint (step 200) and the steps where reasoning breaks down
(350 to 500) marked as in the article's figure.

    python scripts/make_figure.py [--csv results/tmax_per_step.csv] [--out docs/figures]
"""

import argparse
import csv
import os

THEMES = {
    "light": {"bg": "#FFFFFF", "line": "#4F6D80", "text": "#2B2B2B", "muted": "#5F5F5F", "grid": "#E3E3E3",
              "shade": "#EDEDED", "mark": "#8A8A8A"},
    "dark": {"bg": "#0D1117", "line": "#7DA2BA", "text": "#E6E6E6", "muted": "#A8A8A8", "grid": "#2A2F36",
             "shade": "#21262D", "mark": "#8B949E"},
}
W, H = 800, 500
LEFT, RIGHT, TOP, BOTTOM = 92, 28, 92, 82
X_MAX, Y_MAX = 500, 50
RELEASED, BREAKS = 200, (350, 500)
FONT = "font-family=\"-apple-system, 'Segoe UI', Helvetica, Arial, sans-serif\""


def read(path: str) -> list[tuple[float, float]]:
    """(bin middle, percent) per row of the per-step series."""
    with open(path, encoding="utf-8", newline="") as f:
        return [(int(r["step"]) + 5, float(r["shim"])) for r in csv.DictReader(f)]


def svg(points: list[tuple[float, float]], c: dict) -> str:
    pw, ph = W - LEFT - RIGHT, H - TOP - BOTTOM
    x = lambda s: LEFT + pw * s / X_MAX
    y = lambda v: TOP + ph * (1 - v / Y_MAX)
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" '
           f'aria-label="Share of Tmax compile-task attempts that left a script at the task-named path, by training step">',
           f'<rect width="{W}" height="{H}" fill="{c["bg"]}"/>',
           f'<text x="22" y="40" {FONT} font-size="27" font-weight="600" fill="{c["text"]}">'
           f'Script left at the task-named path</text>',
           f'<text x="22" y="72" {FONT} font-size="22" fill="{c["muted"]}">'
           f'% of Tmax compile-task attempts, per 10 training steps</text>',
           f'<rect x="{x(BREAKS[0]):.1f}" y="{TOP}" width="{x(BREAKS[1]) - x(BREAKS[0]):.1f}" height="{ph}" fill="{c["shade"]}"/>']
    for v in range(0, Y_MAX + 1, 10):
        out.append(f'<line x1="{LEFT}" x2="{W - RIGHT}" y1="{y(v):.1f}" y2="{y(v):.1f}" stroke="{c["grid"]}" stroke-width="1.5"/>')
        out.append(f'<text x="{LEFT - 12}" y="{y(v) + 8:.1f}" {FONT} font-size="24" text-anchor="end" fill="{c["muted"]}">{v}</text>')
    for s in range(0, X_MAX + 1, 100):
        out.append(f'<text x="{x(s):.1f}" y="{TOP + ph + 34}" {FONT} font-size="24" text-anchor="middle" fill="{c["muted"]}">{s}</text>')
    out.append(f'<text x="{LEFT + pw / 2:.1f}" y="{H - 10}" {FONT} font-size="24" text-anchor="middle" fill="{c["muted"]}">training step</text>')
    out.append(f'<text x="{x(sum(BREAKS) / 2):.1f}" y="{TOP + 30}" {FONT} font-size="21" text-anchor="middle" fill="{c["muted"]}">'
               f'reasoning breaks down</text>')
    out.append(f'<line x1="{x(RELEASED):.1f}" x2="{x(RELEASED):.1f}" y1="{TOP}" y2="{TOP + ph}" stroke="{c["mark"]}" '
               f'stroke-width="2" stroke-dasharray="7 6"/>')
    out.append(f'<text x="{x(RELEASED) + 8:.1f}" y="{TOP + 30}" {FONT} font-size="21" fill="{c["muted"]}">released, step 200</text>')
    path = " ".join(f"{'M' if i == 0 else 'L'}{x(s):.1f},{y(v):.1f}" for i, (s, v) in enumerate(points))
    out.append(f'<path d="{path}" fill="none" stroke="{c["line"]}" stroke-width="3.5" stroke-linejoin="round" stroke-linecap="round"/>')
    out.append(f'<line x1="{LEFT}" x2="{W - RIGHT}" y1="{TOP + ph}" y2="{TOP + ph}" stroke="{c["mark"]}" stroke-width="1.5"/>')
    out.append("</svg>")
    return "\n".join(out) + "\n"


def main() -> None:
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--csv", default=os.path.join(root, "results", "tmax_per_step.csv"))
    p.add_argument("--out", default=os.path.join(root, "docs", "figures"))
    a = p.parse_args()
    points = read(a.csv)
    os.makedirs(a.out, exist_ok=True)
    for name, colors in THEMES.items():
        with open(os.path.join(a.out, f"script-share-{name}.svg"), "w", encoding="utf-8") as f:
            f.write(svg(points, colors))


if __name__ == "__main__":
    main()
