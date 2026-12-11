"""Path A adapter re-score command skeleton.

Real adapter re-scoring is deliberately fail-closed: public Hub revisions and
weight digests are now pinned in docs/artifacts/adapters/MANIFEST.json, but
owner-approved Apple/MLX execution is not available in this lane.  The fixture
mode exercises deterministic manifest and row-comparison plumbing without
contacting a hub or running inference.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

REAL_BLOCKER = (
    "path-a-rescore is blocked: adapter pins exist, but there is no owner-approved "
    "AWS Apple/MLX execution in this lane, and no adapter outcome may be invented"
)


def sha_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_fixture(fixture_dir: Path) -> dict:
    manifest = json.loads((fixture_dir / "manifest.json").read_text())
    adapters = manifest.get("adapters", [])
    mismatches = []
    for adapter in adapters:
        got = sha_file(fixture_dir / adapter["weight_file"])
        if got != adapter["sha256"]:
            mismatches.append({"arm": adapter.get("arm"), "field": "sha256"})
    expected = json.loads((fixture_dir / "rows.expected.json").read_text())
    actual = json.loads((fixture_dir / "rows.actual.json").read_text())
    if actual != expected:
        mismatches.append({"field": "rows", "expected": expected[:1], "actual": actual[:1]})
    return {
        "schema": "plumb.path_a_rescore_fixture/0",
        "status": "fixture_match" if not mismatches else "fixture_mismatch",
        "adapters": len(adapters),
        "mismatches": mismatches,
        "measurement": False,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixture-dir", type=Path, help="offline fixture directory; no Hub/network/inference")
    ap.add_argument("--check", action="store_true", help="exit nonzero on fixture mismatch")
    args = ap.parse_args(argv)
    if args.fixture_dir is None:
        print(REAL_BLOCKER, file=sys.stderr)
        return 2
    result = check_fixture(args.fixture_dir)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 1 if args.check and result["mismatches"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
