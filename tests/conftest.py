"""pytest configuration: ensure ``src/hqp`` is importable in editable / non-installed runs."""

from __future__ import annotations

import sys
from pathlib import Path

_SRC = (Path(__file__).resolve().parent.parent / "src").resolve()
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
