#!/usr/bin/env python3
"""Compatibility shim for the v0.6 pipeline CLI.

The implementation lives in ``plumb_forge.v06_cli`` so it is importable and
installed with the package.  This script preserves the historical invocation
path used by existing documentation and automation.
"""

from plumb_forge.v06_cli import main


if __name__ == "__main__":
    main()
