"""Rewrite (or check) the generated status block in README.md.

    uv run python scripts/render_status.py          # rewrite
    uv run python scripts/render_status.py --check  # exit 1 if stale
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "eval"))

from plumb_eval import status  # noqa: E402


def main() -> int:
    readme = ROOT / "README.md"
    text = readme.read_text()
    block = status.render()
    if "--check" in sys.argv:
        if status.current_block(text) != block:
            print("README status block is stale; run `make status`.")
            return 1
        print("README status block is current.")
        return 0
    readme.write_text(status.splice(text, block))
    print("README status block rewritten.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
