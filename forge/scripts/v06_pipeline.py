#!/usr/bin/env python3
"""Compatibility shim for the v0.6 pipeline CLI.

The implementation lives in ``plumb_forge.v06_cli`` so it is importable and
installed with the package. This script preserves the historical invocation
path used by existing documentation and automation. It also pins the repository
root for non-editable installs before importing the package; the frozen glue
uses checkout paths for source provenance and comparator inputs.
"""

from __future__ import annotations

import os
from pathlib import Path


def main() -> None:
    os.environ.setdefault("PLUMB_REPO_ROOT", str(Path(__file__).resolve().parents[2]))
    from plumb_forge.v06_cli import main as module_main

    module_main()


if __name__ == "__main__":
    main()
