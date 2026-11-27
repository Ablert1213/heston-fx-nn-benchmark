from __future__ import annotations

import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


class TestToyReferenceFixture(unittest.TestCase):
    def setUp(self) -> None:
        self.base = Path(__file__).resolve().parents[1] / 'examples' / 'fixtures' / 'synthetic_dataset_toy_reference'

    def test_shapes_and_metadata_match(self) -> None:
        X = np.load(self.base / 'X.npy')
        Y = np.load(self.base / 'Y.npy')
        meta = json.loads((self.base / 'meta.json').read_text(encoding='utf-8'))
        self.assertEqual(X.shape, (256, 5))
        self.assertEqual(Y.shape, (256, 99))
        self.assertEqual(len(meta['X_columns']), 5)
        self.assertEqual(len(meta['Y_columns']), 99)
        self.assertEqual(meta['n_rows'], 256)

    def test_best_examples_have_tiny_roundtrip_error(self) -> None:
        df = pd.read_csv(self.base / 'roundtrip_best_examples.csv')
        self.assertEqual(len(df), 8)
        self.assertTrue((df['surface_rmse_roundtrip'] < 1e-3).all())
        self.assertTrue((df['param_rmse_roundtrip'] < 1e-2).all())


if __name__ == '__main__':
    unittest.main()
