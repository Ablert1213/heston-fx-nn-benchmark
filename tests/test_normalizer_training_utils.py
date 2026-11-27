"""Tests for ZScoreNormalizer, compute_train_mean_std, EarlyStopping, set_seed,
_align_market_eval_iv_columns_to_training_grid (INTERSECT policy), and delta convention."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import TensorDataset

BASE = Path(__file__).resolve().parents[1]
SRC = BASE / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from heston_nn.apps.train_surrogate import (
    ZScoreNormalizer,
    _align_market_eval_iv_columns_to_training_grid,
    _delta_to_put,
    compute_train_mean_std,
    set_seed,
)
from heston_nn.training.loop import EarlyStopping


class TestZScoreNormalizerRoundTrip(unittest.TestCase):
    def _make(self, d: int):
        rng = np.random.default_rng(0)
        mean = rng.standard_normal(d).astype(np.float32)
        std = np.abs(rng.standard_normal(d)).astype(np.float32) + 0.1
        return ZScoreNormalizer(mean, std)

    def test_numpy_round_trip(self):
        norm = self._make(8)
        rng = np.random.default_rng(1)
        x = rng.standard_normal((50, 8)).astype(np.float32)
        recovered = norm.inverse_np(norm.forward_np(x))
        np.testing.assert_allclose(recovered, x, atol=1e-5)

    def test_tensor_round_trip_cpu(self):
        norm = self._make(8)
        rng = np.random.default_rng(2)
        x = torch.from_numpy(rng.standard_normal((50, 8)).astype(np.float32))
        recovered = norm.inverse_t(norm.forward_t(x))
        np.testing.assert_allclose(recovered.numpy(), x.numpy(), atol=1e-5)

    def test_tensor_cache_reused(self):
        norm = self._make(4)
        x = torch.zeros(3, 4)
        norm.forward_t(x)
        t1_mean = norm._t_mean
        norm.forward_t(x)
        # Same object — cache was not recreated
        self.assertIs(norm._t_mean, t1_mean)


class TestComputeTrainMeanStd(unittest.TestCase):
    def test_matches_numpy_mean_std(self):
        rng = np.random.default_rng(42)
        X = rng.standard_normal((1000, 5)).astype(np.float32)
        Y = rng.standard_normal((1000, 3)).astype(np.float32)
        ds = TensorDataset(torch.from_numpy(X), torch.from_numpy(Y))

        mean_x, std_x, mean_y, std_y = compute_train_mean_std(ds, batch_size=256)

        np.testing.assert_allclose(mean_x, X.mean(axis=0), atol=1e-4)
        np.testing.assert_allclose(mean_y, Y.mean(axis=0), atol=1e-4)
        # std uses biased (population) formula — compare against that
        np.testing.assert_allclose(std_x, X.std(axis=0), atol=1e-4)
        np.testing.assert_allclose(std_y, Y.std(axis=0), atol=1e-4)


class TestSetSeedDeterminism(unittest.TestCase):
    def test_cpu_reproducibility(self):
        set_seed(123)
        a = torch.randn(10)
        set_seed(123)
        b = torch.randn(10)
        self.assertTrue(torch.allclose(a, b), "set_seed must produce identical CPU tensors")

    def test_cudnn_flags_on_cuda(self):
        if not torch.cuda.is_available():
            self.skipTest("No CUDA device available")
        set_seed(0)
        self.assertFalse(torch.backends.cudnn.benchmark,
                         "cudnn.benchmark must be False for reproducibility")
        self.assertTrue(torch.backends.cudnn.deterministic,
                        "cudnn.deterministic must be True for reproducibility")


class TestEarlyStopping(unittest.TestCase):
    def test_triggers_after_patience(self):
        es = EarlyStopping(patience=3, delta=0.0, min_epochs=0)
        es(1.0, epoch=0)  # seed best_loss
        es(1.1, epoch=1)  # no improvement
        es(1.2, epoch=2)  # no improvement
        self.assertFalse(es.early_stop)
        es(1.3, epoch=3)  # patience exhausted
        self.assertTrue(es.early_stop)

    def test_resets_counter_on_improvement(self):
        es = EarlyStopping(patience=3, delta=0.0, min_epochs=0)
        es(1.0, epoch=0)
        es(1.1, epoch=1)
        es(1.2, epoch=2)
        es(0.5, epoch=3)  # improvement — counter resets
        self.assertFalse(es.early_stop)
        self.assertEqual(es.counter, 0)

    def test_min_epochs_defers_stopping(self):
        es = EarlyStopping(patience=2, delta=0.0, min_epochs=5)
        for ep in range(6):
            es(1.0 + ep * 0.1, epoch=ep)  # monotonically worsening
        # Should not have stopped before min_epochs=5 was reached
        # After epoch 5 (6th call) counter starts; only 1 non-improving step since
        # the first post-warmup call seeds best_loss, so still not triggered.
        self.assertFalse(es.early_stop)

    def test_best_loss_updated_during_warmup(self):
        es = EarlyStopping(patience=3, delta=0.0, min_epochs=3)
        es(2.0, epoch=0)
        es(1.0, epoch=1)  # better — should update best_loss during warmup
        es(3.0, epoch=2)
        self.assertAlmostEqual(es.best_loss, 1.0)


class TestMarketEvalAlignIntersectPolicy(unittest.TestCase):
    def _make_cols(self, taus, deltas):
        cols = []
        for t in taus:
            for d in deltas:
                cols.append(f"IV_tau_{t:.4f}_delta_{d:.4f}")
        return cols

    def test_intersect_silently_drops_missing_taus(self):
        train_cols = self._make_cols([0.25, 0.5, 1.0], [0.25, 0.50])
        market_eval_cols = self._make_cols([0.25, 1.0], [0.25, 0.50])  # tau=0.5 missing

        result = _align_market_eval_iv_columns_to_training_grid(
            train_cols, market_eval_cols, context="test", market_eval_policy="INTERSECT"
        )

        self.assertEqual(result["policy"], "INTERSECT")
        self.assertEqual(len(result["eval_cols_train"]), 4)  # 2 taus * 2 deltas
        self.assertNotIn("IV_tau_0.5000_delta_0.2500", result["eval_cols_train"])

    def test_strict_raises_on_missing(self):
        train_cols = self._make_cols([0.25, 0.5], [0.25])
        market_eval_cols = self._make_cols([0.25], [0.25])  # tau=0.5 missing

        with self.assertRaises(ValueError):
            _align_market_eval_iv_columns_to_training_grid(
                train_cols, market_eval_cols, context="test", market_eval_policy="STRICT"
            )

    def test_intersect_raises_when_no_overlap(self):
        train_cols = self._make_cols([0.25], [0.25])
        market_eval_cols = self._make_cols([1.0], [0.25])

        with self.assertRaises(ValueError):
            _align_market_eval_iv_columns_to_training_grid(
                train_cols, market_eval_cols, context="test", market_eval_policy="INTERSECT"
            )

    def test_full_overlap_same_for_both_policies(self):
        train_cols = self._make_cols([0.25, 0.5], [0.25, 0.50])
        market_eval_cols = self._make_cols([0.25, 0.5], [0.25, 0.50])

        r_strict = _align_market_eval_iv_columns_to_training_grid(
            train_cols, market_eval_cols, "test", "STRICT"
        )
        r_inter = _align_market_eval_iv_columns_to_training_grid(
            train_cols, market_eval_cols, "test", "INTERSECT"
        )
        self.assertEqual(r_strict["eval_cols_train"], r_inter["eval_cols_train"])


class TestDeltaConventions(unittest.TestCase):
    """Verify that _delta_to_put and the putmag convention are negations."""

    def _putmag(self, d: float) -> float:
        # Inline the inner-function logic so we can test the relationship.
        return -d if d < 0.0 else (1.0 - d)

    def test_delta_to_put_puts(self):
        self.assertAlmostEqual(_delta_to_put(-0.25), -0.25)

    def test_delta_to_put_calls(self):
        self.assertAlmostEqual(_delta_to_put(0.25), -0.75)

    def test_putmag_puts(self):
        self.assertAlmostEqual(self._putmag(-0.25), 0.25)

    def test_putmag_calls(self):
        self.assertAlmostEqual(self._putmag(0.25), 0.75)

    def test_conventions_are_negations(self):
        for d in [-0.4, -0.25, -0.1, 0.1, 0.25, 0.4, 0.5]:
            self.assertAlmostEqual(
                _delta_to_put(d), -self._putmag(d),
                msg=f"sign convention mismatch at d={d}",
            )


if __name__ == "__main__":
    unittest.main()
