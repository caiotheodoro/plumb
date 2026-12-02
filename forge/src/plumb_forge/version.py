"""Benchmark version, and the stamp every scored row carries.

0.1: gold figures printed with `:g` (lossy). 0.2: gold figures at cent
precision. Tasks, signatures, images and exception types are identical
between the two; only the free-text `observed` / `corrected` / `correction`
strings differ - and with them `corrected_figure_exact_match`.

0.3: the position twin of 0.2. Same seed, same main draw sequence, same task
ids and the same gold exception types per task; the line that carries a
MATH_ERROR, OVERPAYMENT or PERCENT_OVERSTATED injection and the source and
insertion index of a DOUBLE_COUNT line are drawn from a separate
`random.Random(position_seed)` instead of being the first or last line.
A 0.3 task carries `benchmark_version` and `position_seed`; a 0.2 task
carries neither. 0.2 stays the default: 0.3 exists to be scored *beside* 0.2
(the paired difference is the shortcut gap), not to replace it.

A score is only meaningful next to the gold it was computed against, and the
eval scripts resume. So every eval record, scored row and eval artifact
carries `benchmark_version`, and a resume refuses rows that carry another
version or none (rows written before the stamp existed were scored against
gold of unknown version).
"""

from __future__ import annotations

from typing import Iterable

BENCHMARK_VERSION = "0.2"
POSITION_TWIN_VERSION = "0.3"
KNOWN_VERSIONS = (BENCHMARK_VERSION, POSITION_TWIN_VERSION)
VERSION_KEY = "benchmark_version"


class BenchmarkVersionError(ValueError):
    """Rows scored (or built) against another benchmark version, or unstamped."""


def _known(version: str) -> str:
    if version not in KNOWN_VERSIONS:
        raise BenchmarkVersionError(
            f"unknown benchmark version {version!r}; known: {KNOWN_VERSIONS}")
    return version


def task_version(task) -> str:
    """The benchmark version a task belongs to. Tasks written before the
    position mode existed carry no stamp and are fixed-position, i.e. 0.2."""
    v = getattr(task, VERSION_KEY, None)
    return BENCHMARK_VERSION if v is None else _known(v)


def tasks_version(tasks: Iterable, source: str = "tasks") -> str:
    """The single version of a task file. A file mixing versions is refused:
    one summary over fixed- and random-position tasks is not a score on
    either benchmark."""
    seen = sorted({task_version(t) for t in tasks})
    if len(seen) > 1:
        raise BenchmarkVersionError(
            f"{source}: tasks of several benchmark versions "
            f"({', '.join('v' + v for v in seen)}) in one file")
    return seen[0] if seen else BENCHMARK_VERSION


def stamp(row: dict, version: str = BENCHMARK_VERSION) -> dict:
    """Return `row` with `benchmark_version` set to `version` (default: the
    current default version). Pass the version of the tasks the row was
    scored against; see `tasks_version`."""
    row[VERSION_KEY] = _known(version)
    return row


def require_current(rows: Iterable[dict], source: str,
                    version: str = BENCHMARK_VERSION) -> int:
    """Raise unless every row carries `benchmark_version == version`.

    Returns the number of rows checked. `source` names the file in the error.
    """
    _known(version)
    n = 0
    bad: dict[str, int] = {}
    for r in rows:
        n += 1
        v = r.get(VERSION_KEY)
        if v != version:
            key = "unstamped" if v is None else f"v{v}"
            bad[key] = bad.get(key, 0) + 1
    if bad:
        detail = ", ".join(f"{c} {k}" for k, c in sorted(bad.items()))
        raise BenchmarkVersionError(
            f"{source}: {sum(bad.values())}/{n} rows are not benchmark "
            f"v{version} ({detail}). Scores against different gold "
            "versions must not be mixed: rebuild the eval records / start a "
            "new output file instead of resuming this one.")
    return n
