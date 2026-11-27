#!/usr/bin/env python3
"""Convert generator CSVs to five-parameter, maturity-major neural training arrays.

Synthetic Date values are surface identifiers, not features or calendar dates.
The put-ATM copy (-0.5), if present, is discarded; call-ATM (+0.5) is retained.
Malformed, duplicate or incomplete surfaces raise an error instead of being filled.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

PARAMS = ["kappa", "vbar", "sigma", "rho", "v0"]
DELTAS = [-0.05, -0.1, -0.15, -0.25, -0.35, 0.5, 0.35, 0.25, 0.15, 0.1, 0.05]


def convert(surface_csv: Path, parameter_csv: Path, out_dir: Path, *, overwrite: bool = False) -> dict:
    surface = pd.read_csv(surface_csv)
    parameters = pd.read_csv(parameter_csv)
    for data, columns, label in [
        (surface, ["Date", "Maturity", "Delta", "ImpliedVol"], "surface CSV"),
        (parameters, ["Date", *PARAMS], "parameter CSV"),
    ]:
        missing = set(columns) - set(data.columns)
        if missing:
            raise ValueError(f"Missing {label} columns: {sorted(missing)}")
        if data["Date"].isna().any():
            raise ValueError(f"Missing surface identifiers in {label}.")
    if parameters.empty or parameters["Date"].duplicated().any():
        raise ValueError("Parameter identifiers must be non-empty and unique.")
    for column in ["Maturity", "Delta", "ImpliedVol"]:
        surface[column] = pd.to_numeric(surface[column], errors="raise")
    if not np.isfinite(surface[["Maturity", "Delta", "ImpliedVol"]].to_numpy()).all():
        raise ValueError("Surface nodes must be finite.")
    if (surface["Maturity"] <= 0).any() or (surface["ImpliedVol"] <= 0).any():
        raise ValueError("Maturities and IVs must be positive.")
    surface = surface.loc[~np.isclose(surface["Delta"], -0.5, atol=1e-10, rtol=0)].copy()
    delta_values = surface["Delta"].to_numpy()
    matches = np.isclose(delta_values[:, None], np.array(DELTAS)[None, :], atol=1e-10, rtol=0)
    if not (matches.sum(axis=1) == 1).all():
        raise ValueError("Unsupported delta labels; expected the eleven signed quote labels.")
    surface["Delta"] = np.array(DELTAS)[matches.argmax(axis=1)]
    surface["Maturity"] = surface["Maturity"].round(12)
    if surface.duplicated(["Date", "Maturity", "Delta"]).any():
        raise ValueError("Duplicate surface nodes (after dropping the put-ATM copy).")
    if set(surface["Date"]) != set(parameters["Date"]):
        raise ValueError("Surface and parameter identifiers do not match.")
    parameters = parameters.sort_values("Date").set_index("Date")
    taus = sorted(surface["Maturity"].unique().tolist())
    columns = pd.MultiIndex.from_product([taus, DELTAS], names=["Maturity", "Delta"])
    wide = surface.pivot(index="Date", columns=["Maturity", "Delta"], values="ImpliedVol")
    wide = wide.reindex(index=parameters.index, columns=columns)
    if wide.isna().any().any():
        raise ValueError("Incomplete surface grid; no IVs are filled or fabricated.")
    x = parameters[PARAMS].to_numpy(dtype=np.float32)
    y = wide.to_numpy(dtype=np.float32)
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Parameter/IV arrays contain non-finite values.")
    if np.any(x[:, [0, 1, 2, 4]] <= 0) or np.any(np.abs(x[:, 3]) >= 1):
        raise ValueError("Parameters must have positive variance coefficients and |rho|<1.")
    meta = {
        "X_columns": PARAMS,
        "Y_columns": [f"IV_tau_{t:.12g}_delta_{d:g}" for t, d in columns],
        "unique_tau": taus, "unique_delta": DELTAS,
        "n_rows": len(x), "input_dim": 5, "output_dim": y.shape[1],
        "surface_ids": parameters.index.tolist(),
        "layout": "maturity-major; puts -0.05 to -0.35, ATM +0.5, calls +0.35 to +0.05",
        "atm_policy": "retain call-ATM (+0.5); discard put-ATM (-0.5)",
        "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in [surface_csv, parameter_csv]},
    }
    destinations = [out_dir / name for name in ["X.npy", "Y.npy", "meta.json"]]
    if not overwrite and any(p.exists() for p in destinations):
        raise FileExistsError("Training arrays already exist; choose another out_dir or use --overwrite.")
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(destinations[0], x)
    np.save(destinations[1], y)
    destinations[2].write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--surface_csv", required=True, type=Path)
    parser.add_argument("--parameter_csv", required=True, type=Path)
    parser.add_argument("--out_dir", required=True, type=Path)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    meta = convert(args.surface_csv, args.parameter_csv, args.out_dir, overwrite=args.overwrite)
    print(f"Saved {meta['n_rows']} pairs: 5 parameters -> {meta['output_dim']} IV nodes in {args.out_dir}")


if __name__ == "__main__":
    main()
