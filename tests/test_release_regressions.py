from __future__ import annotations
import importlib.util
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.integrate import quad

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from heston_nn.apps.calibrate_market_panel import build_daily_bounds, load_surrogate_bundle, forward_param2iv, forward_iv2param
from heston_nn.apps import train_surrogate
from heston_nn.calibration.moments import explosion_times

spec = importlib.util.spec_from_file_location("prepare_synthetic", ROOT / "scripts/data/prepare_synthetic_dataset.py")
prep = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prep)


class TestReleaseRegressions(unittest.TestCase):
    def test_shared_bounds_and_historical_override(self):
        lo, hi = build_daily_bounds(np.array([0.08, 0.12]))
        self.assertEqual(hi[3], 0.99)
        self.assertEqual(lo[1], lo[4])
        old, old_hi = build_daily_bounds(np.array([0.08, 0.12]), -0.01, 1.0)
        self.assertEqual(old[4], 2*old[1])
        self.assertEqual(old_hi[3], -0.01)
        with self.assertRaises(ValueError): build_daily_bounds(np.array([np.nan]))

    def test_models_load_without_original_training_directory(self):
        f = load_surrogate_bundle(str(ROOT / "artifacts/reference_models/forward_lhs_200k_2x"), "param2iv", train_surrogate)
        inv = load_surrogate_bundle(str(ROOT / "artifacts/reference_models/inverse_tmvn_200k_2x"), "iv2param", train_surrogate)
        x = np.array([0.8, 0.009, 0.18, -0.3, 0.006])
        y = forward_param2iv(x, f)
        self.assertEqual(y.shape, (99,))
        self.assertTrue(np.isfinite(y).all())
        result = forward_iv2param(y, inv)
        self.assertEqual(result.shape, (5,))
        self.assertTrue(np.isfinite(result).all())

    def test_converter_grid_order_atm_and_failure_on_missing_node(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            rows = []
            for surface_id in [2, 1]:
                for t in [1.0, 0.5]:
                    for delta in prep.DELTAS + [-0.5]:
                        rows.append([surface_id, t, delta, 0.1 + t/100 + surface_id/1000 + delta/10000])
            df = pd.DataFrame(rows, columns=["Date","Maturity","Delta","ImpliedVol"])
            df.to_csv(root/'s.csv', index=False)
            pd.DataFrame([[i,1,0.01,0.2,-0.3,0.01] for i in [2,1]], columns=["Date",*prep.PARAMS]).to_csv(root/'p.csv',index=False)
            meta = prep.convert(root/'s.csv', root/'p.csv', root/'arrays')
            self.assertEqual(meta['surface_ids'], [1,2])
            self.assertEqual(np.load(root/'arrays/X.npy').shape, (2,5))
            y = np.load(root/'arrays/Y.npy')
            self.assertEqual(y.shape, (2,22))
            self.assertAlmostEqual(float(y[0,5]), 0.1+0.5/100+1/1000+0.5/10000, places=7)
            with self.assertRaises(FileExistsError): prep.convert(root/'s.csv',root/'p.csv',root/'arrays')
            df.iloc[1:].to_csv(root/'s.csv', index=False)
            with self.assertRaisesRegex(ValueError, 'Incomplete'): prep.convert(root/'s.csv',root/'p.csv',root/'bad')

    def test_moment_time_agrees_with_independent_riccati_integral(self):
        for k,s,r,p in [(0.5,0.8,-0.6,-4.),(0.2,0.5,0.8,3.)]:
            t = float(explosion_times(k,s,r,p))
            a,b,c = s*s/2, r*s*p-k, p*(p-1)/2
            independent, _ = quad(lambda u: 1/(a*u*u+b*u*(1-u)+c*(1-u)**2), 0, 1)
            self.assertAlmostEqual(t, independent, places=8)
        self.assertTrue(math.isinf(float(explosion_times(0.2,0.5,0.8,1.))))


if __name__ == '__main__': unittest.main()
