#!/usr/bin/env python3
"""Standalone market-evaluation calibration entrypoint.

Both this wrapper and the `heston-calibrate` console script route into the
packaged application under `src/heston_nn/apps/calibrate_market_panel.py`.
"""

from __future__ import annotations

import sys
from pathlib import Path

_THIS = Path(__file__).resolve()
_SRC = _THIS.parents[1] / "src"
if str(_SRC) not in sys.path:
    # Resolve the local package first so shipped fixtures and artifacts work
    # directly from the repository root.
    sys.path.insert(0, str(_SRC))

from heston_nn.apps.calibrate_market_panel import main


if __name__ == "__main__":
    main()
