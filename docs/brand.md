# Brand

A plumb line and its bob: the tool that tells you whether a wall is true. Here the wall is a pay application.

## Palette

| Role | Light ground `#ffffff` | Dark ground `#0d1117` |
|---|---|---|
| Loud: lines, labels, the flagged amount | `#111111` | `#fffff5` |
| Mass: description cells | `#ecebe0` | `#212830` |
| Mass, second step: amount cells, figure hairlines | `#d9d8cb` | `#2f3742` |
| Muted: secondary labels, thin rules | `#666660` | `#9a9a90` |
| Brass (the bob only) | `#a97a0c` (3.83:1) | `#dcae32` (9.14:1) |

Flat fills, square corners, no background. Light and dark files share every shape; only the tones change, and the dark strokes are a tenth thinner. Brass appears on the bob and nowhere else.

## Mark

`docs/assets/mark-light.svg`, `mark-dark.svg`. Drawn on a 64 grid, cropped to `viewBox="8 0 48 64"`:

- the line: a 4-wide bar on x = 32, from y = 3 to y = 24, in ink;
- the bob: a kite with vertices (32, 21), (47, 34), (32, 62), (17, 34), in brass.

It carries no letters. In one colour, fill both shapes with ink.

## Hero

`docs/assets/hero-light.svg`, `hero-dark.svg`, an 880 x 312 box. No build step: both are static files.
A pay application is five ledger rows, 22 high on a 34 pitch, under a thin header rule. Each row is a
description cell on the left edge and an amount cell, right aligned, that stops 10 short of the plumb
line. The line hangs from the end of the rule and ends in the mark's kite at 1.3 times its size. The
fourth amount runs 52 past the line, and that excess is loud. Two stroke weights, 2 and 4. Three labels
in outlined Satoshi Medium at one size: `pay application`, `adds up` and `flagged`.

## Figure

`docs/assets/fig-verdict-floor-*.svg` is drawn from `docs/PATH_A_PAIRED.json`. Loud for the floor line, the arm names and the differences; muted for intervals and the note.

    python3 scripts/make_readme_figure.py            # write both themes
    python3 scripts/make_readme_figure.py --check    # fail if they are stale
