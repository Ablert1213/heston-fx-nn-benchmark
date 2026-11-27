#!/usr/bin/env python3
"""Audit parameter CSVs for the p=3 call / p=-4 put damping moment conditions."""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from heston_nn.calibration.moments import explosion_times


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--parameter_csv", type=Path, required=True)
    p.add_argument("--maturity", type=float, default=5.0, help="Maximum maturity in years; must be strictly below explosion time.")
    a = p.parse_args()
    if not np.isfinite(a.maturity) or a.maturity <= 0:
        p.error("--maturity must be finite and positive.")
    df = pd.read_csv(a.parameter_csv)
    if df.empty:
        p.error("Parameter CSV is empty.")
    failed = np.zeros(len(df), dtype=bool)
    report = {"rows": len(df), "maximum_maturity": a.maturity, "orders": {}}
    for order in [3.0, -4.0]:
        t = explosion_times(df.kappa.to_numpy(), df.sigma.to_numpy(), df.rho.to_numpy(), order)
        bad = t <= a.maturity
        failed |= bad
        report["orders"][str(order)] = {"failures": int(bad.sum()),
            "minimum_explosion_time": None if np.isinf(t).all() else float(t.min())}
    report["failing_rows"] = int(failed.sum())
    print(json.dumps(report, indent=2, allow_nan=False))
    raise SystemExit(1 if failed.any() else 0)


if __name__ == "__main__":
    main()
