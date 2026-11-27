"""I/O helpers for JSON-safe serialization and simple path utilities."""

from __future__ import annotations

from pathlib import Path

from ..apps.calibrate_market_panel import json_default


def ensure_dir(path: str | Path) -> Path:
    out = Path(path).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    return out


__all__ = ["json_default", "ensure_dir"]
