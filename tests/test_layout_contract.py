from __future__ import annotations

import unittest
from pathlib import Path


class TestLayoutContract(unittest.TestCase):
    def setUp(self) -> None:
        self.base = Path(__file__).resolve().parents[1]

    def test_required_paths_exist(self) -> None:
        required = [
            "src/heston_nn/apps/train_surrogate.py",
            "src/heston_nn/apps/calibrate_market_panel.py",
            "src/heston_nn/models/network.py",
            "src/heston_nn/training/loop.py",
            "src/heston_nn/data/datasets.py",
            "src/heston_nn/data/normalization.py",
            "src/heston_nn/evaluation/market_eval_param2iv.py",
            "src/heston_nn/evaluation/market_eval_iv2param.py",
            "src/heston_nn/evaluation/metrics.py",
            "src/heston_nn/evaluation/plots.py",
            "src/heston_nn/matlab/bridge.py",
            "src/heston_nn/calibration/bundles.py",
            "src/heston_nn/calibration/objectives.py",
            "src/heston_nn/calibration/solvers.py",
            "src/heston_nn/calibration/modes.py",
            "src/heston_nn/utils/io.py",
            "src/heston_nn/utils/columns.py",
            "src/heston_nn/utils/logging.py",
            "src/heston_nn/utils/seed.py",
            "scripts/train_surrogate.py",
            "scripts/calibrate_market_panel.py",
            "scripts/training_loop.py",
            "scripts/data/prepare_market_eval_panel.py",
            "matlab/heston_iv_surface_from_params.m",
            "matlab/buildIVSInputFromHeston.m",
            "matlab/buildIVSInputFromHeston_synthetic.m",
            "matlab/Heston_Calibration_LogFwdPrice.m",
            "matlab/Heston_Calibration_LogFwdPrice_BatchMarketEval.m",
            "matlab/check_constraints_effect_Lorenzo.m",
            "matlab/generate_synthetic_dataset_Heston_constraints_logfwd_batched_pa.m",
            "matlab/europeanPricing.m",
            "matlab/README_external_dependency.txt",
            "examples/fixtures/synthetic_dataset_tiny/X.npy",
            "examples/fixtures/synthetic_dataset_tiny/Y.npy",
            "examples/fixtures/synthetic_dataset_tiny/meta.json",
            "examples/fixtures/synthetic_dataset_toy_reference/X.npy",
            "examples/fixtures/synthetic_dataset_toy_reference/Y.npy",
            "examples/fixtures/synthetic_dataset_toy_reference/meta.json",
            "examples/fixtures/synthetic_dataset_toy_reference/roundtrip_best_examples.csv",
            "examples/fixtures/synthetic_dataset_toy_reference/best_params.csv",
            "examples/fixtures/synthetic_dataset_toy_reference/best_surface.csv",
            "examples/fixtures/market_eval_public/market_quotes_tiny.csv",
            "examples/fixtures/market_eval_public/benchmark_calibration_tiny.csv",
            "examples/fixtures/market_eval_public/market_eval_input_public.csv",
            "examples/fixtures/market_eval_public/market_eval_output_public.csv",
            "examples/fixtures/market_eval_toy_2024/market_eval_input_toy_2024.csv",
            "examples/fixtures/market_eval_toy_2024/market_eval_output_toy_2024.csv",
            "examples/fixtures/market_eval_public/README.md",
            "examples/fixtures/market_eval_toy_2024/README.md",
            "artifacts/reference_models/forward_lhs_200k_2x/models/DNN.pth",
            "artifacts/reference_models/forward_lhs_200k_2x/models/model_meta.json",
            "artifacts/reference_models/inverse_tmvn_200k_2x/models/DNN.pth",
            "artifacts/reference_models/inverse_tmvn_200k_2x/models/model_meta.json",
            "artifacts/paper_results/artifact_manifest.json",
            "README.md",
            "docs/terminology.md",
            "pyproject.toml",
            "requirements.txt",
            "MANIFEST.txt",
            "LICENSE",
        ]
        missing = [p for p in required if not (self.base / p).exists()]
        self.assertFalse(missing, f"Missing required paths: {missing}")

    def test_package_no_longer_ships_legacy_loader(self) -> None:
        self.assertFalse((self.base / "src/heston_nn/_legacy.py").exists())

    def test_matlab_manifest_mentions_bundled_runtime_files(self) -> None:
        txt = (self.base / "matlab/README_external_dependency.txt").read_text(encoding="utf-8")
        self.assertIn("europeanPricing.m", txt)
        self.assertIn("Heston_Calibration_LogFwdPrice.m", txt)
        self.assertIn("generate_synthetic_dataset_Heston_constraints_logfwd_batched_pa.m", txt)
        self.assertIn("buildIVSInputFromHeston_synthetic.m", txt)
        self.assertIn("check_constraints_effect_Lorenzo.m", txt)


if __name__ == "__main__":
    unittest.main()
