from __future__ import annotations

import sys
import unittest
from pathlib import Path


BASE = Path(__file__).resolve().parents[1]
SRC = BASE / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from heston_nn.utils.columns import (
    build_iv_col_names,
    build_iv_key_map,
    build_tau_delta_order_from_cols,
    delta_to_put,
    parse_tau_delta_from_col,
)


class TestUtilsParity(unittest.TestCase):
    def test_iv_column_parsers_on_mixed_grid(self) -> None:
        cols = [
            "IV_tau_0.0833_delta_0.1000",
            "IV_tau_0.0833_delta_0.2500",
            "IV_tau_0.4166_delta_-0.1000",
            "IV_tau_1.0000_delta_0.5000",
        ]

        self.assertEqual(parse_tau_delta_from_col(cols[0]), (0.0833, 0.1))
        self.assertEqual(parse_tau_delta_from_col(cols[2]), (0.4166, -0.1))

        key_map = build_iv_key_map(cols)
        self.assertEqual(key_map[(0.0833, 0.1)], "IV_tau_0.0833_delta_0.1000")
        tau_list, delta_list, is_rectangular = build_tau_delta_order_from_cols(cols)
        self.assertEqual(tau_list, [0.0833, 0.4166, 1.0])
        self.assertEqual(delta_list, [0.1, 0.25])
        self.assertFalse(is_rectangular)

    def test_build_iv_col_names_shape(self) -> None:
        taus = [0.0833, 0.25]
        deltas = [0.1, 0.5, -0.25]
        cols = build_iv_col_names(taus, deltas)
        self.assertEqual(len(cols), len(taus) * len(deltas))
        self.assertEqual(cols[0], "IV_tau_0.0833_delta_0.1000")
        self.assertEqual(cols[-1], "IV_tau_0.2500_delta_-0.2500")

    def test_delta_put_conversion_bounds(self) -> None:
        self.assertAlmostEqual(delta_to_put(0.25), -0.75)
        self.assertAlmostEqual(delta_to_put(-0.25), -0.25)
        self.assertAlmostEqual(delta_to_put(0.5), -0.5)


if __name__ == "__main__":
    unittest.main()
