"""Benchmark version, and the stamp every scored row carries.

0.1: gold figures printed with `:g` (lossy). 0.2: gold figures at cent
precision. Tasks, signatures, images and exception types are identical
between the two; only the free-text `observed` / `corrected` / `correction`
strings differ - and with them `corrected_figure_exact_match`.

A score is only meaningful next to the gold it was computed against, and the
eval scripts resume. So every eval record, scored row and eval artifact
carries `benchmark_version`, and a resume refuses rows that carry another
version or none (rows written before the stamp existed were scored against
gold of unknown version).
"""

from __future__ import annotations

from typing import Iterable

BENCHMARK_VERSION = "0.2"
VERSION_KEY = "benchmark_version"


class BenchmarkVersionError(ValueError):
    """Rows scored (or built) against another benchmark version, or unstamped."""


def stamp(row: dict) -> dict:
    """Return `row` with `benchmark_version` set to the current version."""
    row[VERSION_KEY] = BENCHMARK_VERSION
    return row


def require_current(rows: Iterable[dict], source: str) -> int:
    """Raise unless every row carries the current `benchmark_version`.

    Returns the number of rows checked. `source` names the file in the error.
    """
    n = 0
    bad: dict[str, int] = {}
    for r in rows:
        n += 1
        v = r.get(VERSION_KEY)
        if v != BENCHMARK_VERSION:
            key = "unstamped" if v is None else f"v{v}"
            bad[key] = bad.get(key, 0) + 1
    if bad:
        detail = ", ".join(f"{c} {k}" for k, c in sorted(bad.items()))
        raise BenchmarkVersionError(
            f"{source}: {sum(bad.values())}/{n} rows are not benchmark "
            f"v{BENCHMARK_VERSION} ({detail}). Scores against different gold "
            "versions must not be mixed: rebuild the eval records / start a "
            "new output file instead of resuming this one.")
    return n
