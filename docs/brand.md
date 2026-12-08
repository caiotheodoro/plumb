# Brand

A plumb line and its bob: the tool that tells you whether a wall is true. Here the wall is a pay application.

## Palette

| Role | Light ground `#ffffff` | Dark ground `#0d1117` |
|---|---|---|
| Ink | `#111111` | `#fffff5` |
| Muted | `#666660` | `#9a9a90` |
| Brass (the bob only) | `#a97a0c` (3.83:1) | `#dcae32` (9.14:1) |

Flat fills only. Brass appears on the bob and nowhere else; the figure is ink and muted.

## Mark

`docs/assets/mark-light.svg`, `mark-dark.svg`. Drawn on a 64 grid, cropped to `viewBox="8 0 48 64"`:

- the line: a 4-wide bar on x = 32, from y = 3 to y = 24, in ink;
- the bob: a kite with vertices (32, 21), (47, 34), (32, 62), (17, 34), in brass.

It carries no letters. In one colour, fill both shapes with ink.

## Hero

`docs/assets/hero-light.svg`, `hero-dark.svg`. A 900 x 300 box built from the
same two shapes. A schedule of values is drawn as eight ledger rows under a
header rule. Each row is a set of bars 6 high: item, description, and five
figure cells that are right aligned in their columns. The plumb line hangs
from the end of the header rule, 14 off the right edge of the rows, and ends
in the mark's kite at 1.5 times its size. Five rows are true and muted. Three
are shifted sideways by +28, -34 and +18, drawn in ink, and stand off the
line. Mark and hero are static files; edit the paths to change them.

## Figure

`docs/assets/fig-verdict-floor-*.svg` is drawn from `docs/PATH_A_PAIRED.json`:

    python3 scripts/make_readme_figure.py            # write both themes
    python3 scripts/make_readme_figure.py --check    # fail if they are stale
