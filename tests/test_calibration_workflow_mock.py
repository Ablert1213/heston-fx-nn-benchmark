from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd


BASE = Path(__file__).resolve().parents[1]
SRC = BASE / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from heston_nn.apps import calibrate_market_panel


class _DummyEngine:
    def __init__(self) -> None:
        self.closed = False

    def quit(self) -> None:
        self.closed = True


class TestCalibrationWorkflowMock(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="heston_nn_calibration_mock_"))
        self.output_root = self.tmp / "runs"
        self.output_root.mkdir(parents=True, exist_ok=True)

        self.input_csv = self.tmp / "market_eval_input_2024.csv"
        self.output_csv = self.tmp / "market_eval_output_2024.csv"
        self.input_csv.write_text("Date\n2024-01-02\n", encoding="utf-8")
        self.output_csv.write_text("Date\n2024-01-02\n", encoding="utf-8")

        self.param2iv_run_dir = self.tmp / "param2iv_run"
        self.iv2param_run_dir = self.tmp / "iv2param_run"
        self.param2iv_run_dir.mkdir(parents=True, exist_ok=True)
        self.iv2param_run_dir.mkdir(parents=True, exist_ok=True)

        self.surface_cols = [
            "IV_tau_0.333333333333_delta_-0.25",
            "IV_tau_0.333333333333_delta_0.5",
            "IV_tau_1_delta_-0.25",
            "IV_tau_1_delta_0.5",
        ]
        self.eval_col_names = [
            "IV_tau_0.333333333333_putdelta_0.25",
            "IV_tau_0.333333333333_putdelta_0.5",
            "IV_tau_1_putdelta_0.25",
            "IV_tau_1_putdelta_0.5",
        ]
        self.market_grid = np.full((2, len(self.surface_cols)), 0.2, dtype=np.float64)
        self.market_df = pd.DataFrame(
            {
                "Date": pd.to_datetime(["2024-01-02", "2024-01-03"]),
                "kappa": [1.2, 1.4],
                "vbar": [0.04, 0.05],
                "sigma": [0.35, 0.38],
                "rho": [-0.55, -0.50],
                "v0": [0.06, 0.07],
            }
        )

    def _make_bundle(self, mapping: str) -> calibrate_market_panel.SurrogateBundle:
        run_dir = self.param2iv_run_dir if mapping == "param2iv" else self.iv2param_run_dir
        return calibrate_market_panel.SurrogateBundle(
            run_dir=run_dir,
            mapping=mapping,
            model_path=run_dir / "models" / "DNN.pth",
            meta_path=run_dir / "models" / "model_meta.json",
            model=object(),
            feature_cols_train=list(self.surface_cols),
            output_cols_train=list(self.surface_cols),
            x_norm=None,
            y_norm=None,
            meta={"mapping": mapping},
        )

    def _mock_load_surrogate_bundle(self, run_dir: str, expected_mapping: str, ad_nn_m: object) -> calibrate_market_panel.SurrogateBundle:
        del run_dir, ad_nn_m
        return self._make_bundle(expected_mapping)

    def _mock_init_matlab_bundle(
        self,
        args,
        logger,
        ad_nn_m,
        merged,
        param2iv_bundle,
        iv2param_bundle,
    ):
        del args, logger, ad_nn_m, merged, param2iv_bundle, iv2param_bundle
        bundle = calibrate_market_panel.MatlabBundle(
            engine=_DummyEngine(),
            tau_arr=np.asarray([4.0 / 12.0, 1.0], dtype=np.float64),
            delta_row_for_matlab=np.asarray([-0.25, 0.5], dtype=np.float64),
            delta_put_axis=np.asarray([0.25, 0.5], dtype=np.float64),
            max_iters=5,
            source_cols=list(self.surface_cols),
            eval_col_names=list(self.eval_col_names),
        )
        return bundle, self.market_grid.copy(), self.market_grid.copy()

    def _mock_run_all(self, context: calibrate_market_panel.RunContext) -> pd.DataFrame:
        rows: list[dict[str, object]] = []
        for idx, date_value in enumerate(context.merged["Date"]):
            row = calibrate_market_panel.build_result_row_template(pd.Timestamp(date_value), context.args.mode)
            true_params = context.true_params[idx]
            for param_idx, name in enumerate(calibrate_market_panel.PARAM_NAMES):
                value = float(true_params[param_idx])
                row[f"{name}_true"] = value
                row[f"{name}_calib"] = value
                row[f"{name}_err"] = 0.0
                if context.args.mode in {"direct_iv2param", "iv2_seed_surrogate_no", "iv2_seed_no"}:
                    row[f"{name}_pred_raw"] = value
            row["success"] = True
            row["seed_source"] = "mock"
            row["solver_algorithm"] = "mock_solver"
            row["seed_time_sec"] = 0.0
            row["calibration_time_sec"] = 0.01
            row["nfev"] = 1
            row["njev"] = 0
            row["status"] = 0
            row["message"] = "mock calibration completed"
            row["objective_resnorm"] = 0.0
            row["objective_rmse_iv"] = 0.0
            row["matlab_final_surface_safe"] = True
            rows.append(row)
        return pd.DataFrame(rows)

    def _mock_evaluate_iv_space(self, results_df: pd.DataFrame, context: calibrate_market_panel.RunContext):
        del context
        updated = results_df.copy()
        updated["iv_error_calib_rmse"] = 0.0
        if "kappa_pred_raw" in updated.columns:
            updated["iv_error_pred_raw_rmse"] = 0.0
        return updated, {"market": self.market_grid.copy()}, {}

    def _mock_save_group_outputs(
        self,
        group_df: pd.DataFrame,
        context: calibrate_market_panel.RunContext,
        group_iv_blocks,
        plot_selection,
        group_key: str,
        total_time_seconds: float | None = None,
    ) -> dict[str, object]:
        del group_iv_blocks, plot_selection
        payload = {
            "group_key": group_key,
            "mode": context.args.mode,
            "n_dates": int(len(group_df)),
            "successful_dates": int(group_df["success"].sum()),
            "total_time_seconds": 0.0 if total_time_seconds is None else float(total_time_seconds),
        }
        for name in ["summary.json", "summary_compact.json", f"{group_key}_summary.mock.json"]:
            (context.run_dir / name).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return payload

    def _run_mode(self, mode: str) -> Path:
        argv = [
            "prog",
            "--mode",
            mode,
            "--market_eval_input_csv",
            str(self.input_csv),
            "--market_eval_output_csv",
            str(self.output_csv),
            "--matlab_dir",
            str(BASE / "matlab"),
            "--output_root",
            str(self.output_root),
            "--eval_maturities",
            "4M,1Y",
        ]
        if mode in {"surrogate_no", "iv2_seed_surrogate_no"}:
            argv.extend(["--param2iv_run_dir", str(self.param2iv_run_dir)])
        if mode in {"direct_iv2param", "iv2_seed_surrogate_no", "iv2_seed_no"}:
            argv.extend(["--iv2param_run_dir", str(self.iv2param_run_dir)])

        before = set(self.output_root.glob("calibration_*"))
        original_argv = sys.argv
        try:
            sys.argv = argv
            with patch.object(calibrate_market_panel, "import_ad_nn_m", return_value=SimpleNamespace()), \
                patch.object(calibrate_market_panel, "load_market_eval_data", return_value=self.market_df.copy()), \
                patch.object(calibrate_market_panel, "load_surrogate_bundle", side_effect=self._mock_load_surrogate_bundle), \
                patch.object(calibrate_market_panel, "align_iv_surface_to_model_grid", return_value=self.market_grid.copy()), \
                patch.object(calibrate_market_panel, "init_matlab_bundle", side_effect=self._mock_init_matlab_bundle), \
                patch.object(calibrate_market_panel, "run_all", side_effect=self._mock_run_all), \
                patch.object(calibrate_market_panel, "evaluate_iv_space_and_update_results", side_effect=self._mock_evaluate_iv_space), \
                patch.object(calibrate_market_panel, "generate_mode_plots", return_value=[]), \
                patch.object(calibrate_market_panel, "save_group_outputs", side_effect=self._mock_save_group_outputs):
                calibrate_market_panel.main()
        finally:
            logger = calibrate_market_panel.logging.getLogger("ad_nn_calibration")
            for handler in list(logger.handlers):
                handler.close()
                logger.removeHandler(handler)
            sys.argv = original_argv

        after = set(self.output_root.glob("calibration_*"))
        created = sorted(after - before)
        self.assertEqual(len(created), 1, f"Expected exactly one run directory for mode={mode}")
        return created[0]

    def test_all_calibration_modes_run_through_packaged_main(self) -> None:
        modes = [
            "surrogate_no",
            "matlab_no",
            "direct_iv2param",
            "iv2_seed_surrogate_no",
            "iv2_seed_no",
        ]
        for mode in modes:
            with self.subTest(mode=mode):
                run_dir = self._run_mode(mode)
                self.assertTrue((run_dir / "config.json").exists())
                self.assertTrue((run_dir / "per_date_results.csv").exists())
                self.assertTrue((run_dir / "summary.json").exists())
                self.assertTrue((run_dir / "summary_compact.json").exists())
                self.assertTrue((run_dir / "run.log").exists())

                config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
                self.assertEqual(config["args"]["mode"], mode)
                if mode in {"surrogate_no", "iv2_seed_surrogate_no"}:
                    self.assertIn("param2iv_run", config)
                if mode in {"direct_iv2param", "iv2_seed_surrogate_no", "iv2_seed_no"}:
                    self.assertIn("iv2param_run", config)


if __name__ == "__main__":
    unittest.main()
