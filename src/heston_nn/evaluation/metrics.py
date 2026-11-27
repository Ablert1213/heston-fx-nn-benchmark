"""Metrics and summary helpers for surface and parameter diagnostics."""

from __future__ import annotations

from ..apps.train_surrogate import (
    evaluate_metrics,
    log_surface_errors,
    print_surface_error_summary,
    surface_error_stats_all,
)

__all__ = [
    "evaluate_metrics",
    "surface_error_stats_all",
    "print_surface_error_summary",
    "log_surface_errors",
]
