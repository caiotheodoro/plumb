#!/usr/bin/env python3
"""Draw the README figure from docs/PATH_A_PAIRED.json. Standard library only.

    python3 scripts/make_readme_figure.py           write both SVGs
    python3 scripts/make_readme_figure.py --check   exit 1 if the committed SVGs are stale

The figure is the verdict accuracy of each trained Path A arm minus the
always-FLAG floor, with its 95% paired-bootstrap interval. Every number drawn
is formatted from a key of the result file, with the same formats as
eval/plumb_eval/status.py. Nothing is typed by hand.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "docs" / "PATH_A_PAIRED.json"
OUT = ROOT / "docs" / "assets"
ARMS = [("handseeded", "hand-seeded"), ("ornith", "Ornith-only"), ("blended", "blend")]
THEMES = {
    "light": {"ink": "#111111", "muted": "#666660"},
    "dark": {"ink": "#fffff5", "muted": "#9a9a90"},
}
FONT = "-apple-system,BlinkMacSystemFont,'Segoe UI',Helvetica,Arial,sans-serif"
W, H = 880, 320
SIZE = 23                    # 10 px when the README shows the figure 390 px wide
PLOT_L, PLOT_R = 190, 560    # the interval axis
ROW_Y = [128, 184, 240]


def render(data: dict, theme: str) -> str:
    c = THEMES[theme]
    floor = data["always_flag_floor"]["verdict_accuracy"]
    rows = [(label, data["vs_always_flag_verdict_accuracy"][key]) for key, label in ARMS]
    lo = min(min(r["ci95"][0], 0.0) for _, r in rows)
    hi = max(max(r["ci95"][1], 0.0) for _, r in rows)
    pad = (hi - lo) * 0.06
    lo, hi = lo - pad, hi + pad

    def x(v: float) -> str:
        return f"{PLOT_L + (v - lo) / (hi - lo) * (PLOT_R - PLOT_L):.1f}"

    def text(px, py, s, fill, anchor="start"):
        return (f'<text x="{px}" y="{py}" fill="{fill}" font-size="{SIZE}" '
                f'text-anchor="{anchor}">{s}</text>')

    title = "Verdict accuracy minus the always-FLAG floor"
    sub = f"{data['n']} tasks, 95% paired-bootstrap intervals"
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" role="img" '
        f'font-family="{FONT}">',
        f"<title>{title}: " + "; ".join(
            f"{label} {r['diff']:+.3f} [{r['ci95'][0]:.3f}, {r['ci95'][1]:.3f}]"
            for label, r in rows) + "</title>",
        text(8, 34, title, c["ink"]),
        text(8, 66, sub, c["muted"]),
        f'<path fill="{c["ink"]}" d="M{float(x(0.0)) - 1:.1f} 96h2v172h-2z"/>',
        text(x(0.0), 302, f"always FLAG, {floor:.3f}", c["muted"], "middle"),
    ]
    for (label, r), y in zip(rows, ROW_Y):
        a, b = x(r["ci95"][0]), x(r["ci95"][1])
        out += [
            text(8, y + 8, label, c["ink"]),
            f'<path fill="none" stroke="{c["muted"]}" stroke-width="3" '
            f'd="M{a} {y}H{b}M{a} {y - 9}v18M{b} {y - 9}v18"/>',
            f'<circle cx="{x(r["diff"])}" cy="{y}" r="7" fill="{c["ink"]}"/>',
            text(W - 8, y + 8,
                 f"{r['diff']:+.3f} [{r['ci95'][0]:.3f}, {r['ci95'][1]:.3f}]",
                 c["ink"], "end"),
        ]
    out.append("</svg>")
    return "\n".join(out) + "\n"


def main() -> int:
    data = json.loads(SOURCE.read_text())
    stale = []
    for theme in THEMES:
        path = OUT / f"fig-verdict-floor-{theme}.svg"
        svg = render(data, theme)
        if "--check" in sys.argv[1:]:
            if not path.exists() or path.read_text() != svg:
                stale.append(path.name)
        else:
            OUT.mkdir(parents=True, exist_ok=True)
            path.write_text(svg)
            print(f"wrote {path.relative_to(ROOT)}")
    if stale:
        print("stale: " + ", ".join(stale) + "; run python3 scripts/make_readme_figure.py")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
