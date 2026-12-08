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
    "light": {"loud": "#111111", "muted": "#666660", "hairline": "#d9d8cb", "stroke": 2},
    "dark": {"loud": "#fffff5", "muted": "#9a9a90", "hairline": "#2f3742", "stroke": 1.8},
}
FONT = "-apple-system,BlinkMacSystemFont,'Segoe UI',Helvetica,Arial,sans-serif"
W, H = 880, 244
SIZE = 23                    # 10 px when the README shows the figure 390 px wide
LEFT = 8                     # arm names and the note share this edge
PLOT_L, PLOT_R = 200, 560    # the interval axis
DIFF_R, CI_R = 664, W - 8    # right edges of the two number columns
ROW_Y = [74, 122, 170]
FLOOR_Y = (46, 194)          # the floor line runs past the first and last row
NOTE_Y = 230


def render(data: dict, theme: str) -> str:
    c = THEMES[theme]
    sw = c["stroke"]
    floor = data["always_flag_floor"]["verdict_accuracy"]
    rows = [(label, data["vs_always_flag_verdict_accuracy"][key]) for key, label in ARMS]
    lo = min(min(r["ci95"][0], 0.0) for _, r in rows)
    hi = max(max(r["ci95"][1], 0.0) for _, r in rows)
    pad = (hi - lo) * 0.06
    lo, hi = lo - pad, hi + pad

    def x(v: float) -> str:
        return f"{PLOT_L + (v - lo) / (hi - lo) * (PLOT_R - PLOT_L):.1f}"

    def text(px, py, s, fill, anchor="start"):
        return f'<text x="{px}" y="{py}" fill="{fill}" text-anchor="{anchor}">{s}</text>'

    def line(d, stroke):
        return f'<path fill="none" stroke="{stroke}" stroke-width="{sw}" d="{d}"/>'

    title = "Verdict accuracy minus the always-FLAG floor"
    note = f"verdict accuracy minus the floor, {data['n']} tasks; line is the 95% interval"
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" role="img" '
        f'font-family="{FONT}" font-size="{SIZE}" style="font-variant-numeric:tabular-nums">',
        f"<title>{title}: " + "; ".join(
            f"{label} {r['diff']:+.3f} [{r['ci95'][0]:.3f}, {r['ci95'][1]:.3f}]"
            for label, r in rows) + "</title>",
        line("".join(f"M{PLOT_L} {y}H{PLOT_R}" for y in ROW_Y), c["hairline"]),
        line(f"M{x(0.0)} {FLOOR_Y[0]}V{FLOOR_Y[1]}", c["loud"]),
        text(x(0.0), FLOOR_Y[0] - 16, f"always FLAG, {floor:.3f}", c["muted"], "middle"),
    ]
    for (label, r), y in zip(rows, ROW_Y):
        a, b = x(r["ci95"][0]), x(r["ci95"][1])
        out += [
            text(LEFT, y + 8, label, c["loud"]),
            line(f"M{a} {y}H{b}M{a} {y - 7}v14M{b} {y - 7}v14", c["muted"]),
            f'<circle cx="{x(r["diff"])}" cy="{y}" r="6" fill="{c["loud"]}"/>',
            text(DIFF_R, y + 8, f"{r['diff']:+.3f}", c["loud"], "end"),
            text(CI_R, y + 8, f"[{r['ci95'][0]:.3f}, {r['ci95'][1]:.3f}]", c["muted"], "end"),
        ]
    out.append(text(LEFT, NOTE_Y, note, c["muted"]))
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
