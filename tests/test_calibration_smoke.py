from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


BASE = Path(__file__).resolve().parents[1]
SRC = BASE / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from heston_nn.apps import calibrate_market_panel
from heston_nn.calibration.objectives import clip_params_to_bounds


class TestCalibrationSmoke(unittest.TestCase):
    def test_clip_bounds_finite(self) -> None:
        p = np.array([100.0, -1.0, 10.0, -2.0, 5.0], dtype=np.float64)
        lo = np.array([1e-4, 1e-5, 1e-4, -0.999, 1e-5], dtype=np.float64)
        hi = np.array([20.0, 2.0, 5.0, 0.999, 2.0], dtype=np.float64)
        out = clip_params_to_bounds(p, lo, hi)
        self.assertTrue(np.isfinite(out).all())
        self.assertTrue((out >= lo).all())
        self.assertTrue((out <= hi).all())

    def test_direct_iv2param_row_template_and_metrics(self) -> None:
        row = calibrate_market_panel.build_result_row_template(pd.Timestamp("2024-01-02"), "direct_iv2param")
        self.assertEqual(row["mode"], "direct_iv2param")

        y_true = np.array([[0.2, 0.25], [0.22, 0.26]], dtype=np.float64)
        y_pred = np.array([[0.21, 0.24], [0.23, 0.27]], dtype=np.float64)
        metrics = calibrate_market_panel.compute_scalar_metrics(y_true, y_pred)
        self.assertTrue(np.isfinite(metrics["mse"]))
        self.assertTrue(np.isfinite(metrics["rmse"]))
        self.assertTrue(np.isfinite(metrics["mae"]))


if __name__ == "__main__":
    unittest.main()
