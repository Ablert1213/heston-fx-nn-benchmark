"""Top-level application entrypoints for the standalone package."""

from .calibrate_market_panel import main as calibrate_main
from .train_surrogate import main as train_main

__all__ = ["train_main", "calibrate_main"]
