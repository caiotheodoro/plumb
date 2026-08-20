"""Put forge on sys.path so model tests can import plumb_forge.

pyproject already sets pythonpath = ["src", "../forge/src"]; this is a
fallback so tests also run outside the uv-managed pytest.
"""

import sys
from pathlib import Path

_forge_src = Path(__file__).resolve().parents[2] / "forge" / "src"
if str(_forge_src) not in sys.path:
    sys.path.insert(0, str(_forge_src))
