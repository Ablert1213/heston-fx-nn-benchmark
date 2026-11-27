#!/usr/bin/env python3
"""Convenience exports for the standalone training loop.

This keeps the public package friendly to external imports without exposing the
older monolithic layout.
"""

from __future__ import annotations

import sys
from pathlib import Path

_THIS = Path(__file__).resolve()
_SRC = _THIS.parents[1] / "src"
if str(_SRC) not in sys.path:
    # Allow direct script-style imports from the repository root.
    sys.path.insert(0, str(_SRC))

from heston_nn.training.loop import *  # noqa: F401,F403
