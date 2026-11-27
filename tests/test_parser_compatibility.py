from __future__ import annotations

import sys
import unittest
from pathlib import Path


BASE = Path(__file__).resolve().parents[1]
SRC = BASE / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from heston_nn.apps import calibrate_market_panel, train_surrogate


class TestParserCompatibility(unittest.TestCase):
    def _parse(self, module, argv: list[str]):
        original = sys.argv
        try:
            sys.argv = ["prog", *argv]
            return module.parse_args()
        finally:
            sys.argv = original

    def test_train_defaults_match_package_contract(self) -> None:
        args = self._parse(train_surrogate, ["--data_dir", "/tmp/fake_data"])
        self.assertEqual(args.mapping, "param2iv")
        self.assertEqual(args.batch_size, 4096)
        self.assertEqual(args.num_workers, 4)
        self.assertEqual(args.tune_epochs, 3)
        self.assertEqual(args.train_epochs, 30)
        self.assertEqual(args.surface_weight, 0.2)
        self.assertEqual(Path(args.matlab_dir).name, "matlab")
        self.assertTrue(Path(args.matlab_dir).is_absolute())

    def test_calibration_defaults_match_package_contract(self) -> None:
        args = self._parse(calibrate_market_panel, ["--mode", "direct_iv2param"])
        self.assertEqual(args.market_eval_input_csv, "")
        self.assertEqual(args.market_eval_output_csv, "")
        self.assertEqual(args.matlab_max_iters, 50)
        self.assertEqual(args.solver_verbose, 0)
        self.assertEqual(args.max_nfev, 10000)
        self.assertEqual(args.unsafe_rescue_max_attempts, 0)
        self.assertEqual(args.eval_maturities, "")
        self.assertEqual(Path(args.matlab_dir).name, "matlab")
        self.assertTrue(Path(args.matlab_dir).is_absolute())


if __name__ == "__main__":
    unittest.main()
