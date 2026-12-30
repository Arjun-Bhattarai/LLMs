"""Make src/, the repository root, and scripts/ importable for every test.

Tests import both the ``llm`` package (src/) and top-level/script-package
modules under scripts/. Putting all three locations on sys.path here makes
collection independent of the invocation mode (prepend vs importlib) and
of the current working directory.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

for _path in (ROOT / "src", ROOT, ROOT / "scripts"):
    _entry = str(_path)
    if _entry not in sys.path:
        sys.path.insert(0, _entry)
