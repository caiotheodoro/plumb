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

0.4: the cue twin of 0.3 (docs/DECISIONS.md R13). Same seed, same main and
position draw sequences, same task ids and the same gold exception types per
task. A third stream, `random.Random(cue_seed)`, gives every form applied
change orders and a waiver coverage that is not the amount due, so "a change
order has an applied amount" and "waiver coverage differs from the amount
due" no longer mark an exception. 0.4 is also the first version whose gold
retainage is rounded half-up in decimal (`ROUNDING` below); 0.2 and 0.3 keep
the binary-float `round` their published numbers were computed against.
A 0.4 task carries `benchmark_version`, `position_seed` and `cue_seed`.

0.5: the narrow-band cue twin (docs/DECISIONS.md R15). Same three streams
and the same ten cue draws per task as 0.4, same ids, same gold types. Only
the size of the gap between the two figures a rule compares changes: a clean
applied amount is 95% to 100% of the approved one and an injected one 100%
to 105% (0.4: 70-99% and 101-115%); a clean waiver is up to 5% above the
amount due and an injected one at most 5% below (0.4: up to 25% above,
80-99%). 0.4 left a threshold on one printed amount with a measurable,
transferable signal; 0.5 exists to shrink it. 0.4 is not edited.

0.6: the scan-multidoc lane (R28). It is not a twin of earlier versions: five
page images, a nine-class taxonomy with PERCENT_INCONSISTENT replacing
PERCENT_OVERSTATED, prior-payment evidence validation, and a separate layout
stream. Rows are never pooled with earlier versions as identical-taxonomy rows.

0.7: the trade-name repair twin of 0.5 (the dated 2026-12-10
v07-generator-prefreeze decision; issue #6). Same main, position and cue
streams, same draw sequence, decimal retainage rounding, same ids and same
gold types as 0.5. One vocabulary string at the same list position changes:
`Speculaing` becomes `Specialties`. Because `random.sample` draws list
positions, the random draws are unchanged; payloads, signatures and image
hashes differ only when the corrected string is emitted. Versions 0.1
through 0.6 keep the historical string byte-for-byte.


A score is only meaningful next to the gold it was computed against, and the
eval scripts resume. So every eval record, scored row and eval artifact
carries `benchmark_version`, and a resume refuses rows that carry another
version or none (rows written before the stamp existed were scored against
gold of unknown version).
"""

from __future__ import annotations

from collections.abc import Iterable

BENCHMARK_VERSION = "0.2"
POSITION_TWIN_VERSION = "0.3"
CUE_TWIN_VERSION = "0.4"
NARROW_CUE_TWIN_VERSION = "0.5"
SCAN_MULTIDOC_VERSION = "0.6"
TRADE_NAME_FIX_VERSION = "0.7"
CUE_VERSIONS = (CUE_TWIN_VERSION, NARROW_CUE_TWIN_VERSION, TRADE_NAME_FIX_VERSION)
KNOWN_VERSIONS = (BENCHMARK_VERSION, POSITION_TWIN_VERSION, CUE_TWIN_VERSION,
                  NARROW_CUE_TWIN_VERSION, SCAN_MULTIDOC_VERSION,
                  TRADE_NAME_FIX_VERSION)
# Rounding rule of the gold retainage figure, per version. "float" is
# Python's round() on a binary float product; "decimal" is ROUND_HALF_UP on
# the exact decimal product of the printed figures.
ROUNDING = {BENCHMARK_VERSION: "float", POSITION_TWIN_VERSION: "float",
            CUE_TWIN_VERSION: "decimal", NARROW_CUE_TWIN_VERSION: "decimal",
            SCAN_MULTIDOC_VERSION: "decimal", TRADE_NAME_FIX_VERSION: "decimal"}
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


def task_rounding(task) -> str:
    """The retainage rounding rule the task's gold was built with."""
    return ROUNDING[task_version(task)]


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
