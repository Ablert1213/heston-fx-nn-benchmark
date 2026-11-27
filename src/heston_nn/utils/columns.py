"""IV grid column parsing/ordering helpers."""

from __future__ import annotations

from ..apps.train_surrogate import (
    _build_iv_key_map as build_iv_key_map,
    _build_tau_delta_order_from_cols as build_tau_delta_order_from_cols,
    _delta_to_put as delta_to_put,
    _parse_iv_name_to_key as parse_tau_delta_from_col,
)


def build_iv_col_names(unique_tau: list[float], unique_delta: list[float]) -> list[str]:
    """Return canonical IV column names with tau-major, delta-minor ordering."""
    cols: list[str] = []
    for tau in unique_tau:
        for delta in unique_delta:
            cols.append(f"IV_tau_{tau:.4f}_delta_{delta:.4f}")
    return cols


__all__ = [
    "parse_tau_delta_from_col",
    "build_iv_key_map",
    "build_tau_delta_order_from_cols",
    "delta_to_put",
    "build_iv_col_names",
]
