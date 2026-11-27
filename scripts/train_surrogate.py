#!/usr/bin/env python3
"""Standalone training and evaluation entrypoint.

Both this wrapper and the `heston-train` console script route into the
packaged application under `src/heston_nn/apps/train_surrogate.py`.
"""

from __future__ import annotations

import sys
from pathlib import Path

_THIS = Path(__file__).resolve()
_SRC = _THIS.parents[1] / "src"
if str(_SRC) not in sys.path:
    # Prefer the in-repo package so a fresh checkout behaves like the
    # documented editable-install workflow.
    sys.path.insert(0, str(_SRC))

from heston_nn.apps.train_surrogate import main


if __name__ == "__main__":
    main()
