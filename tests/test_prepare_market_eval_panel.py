from __future__ import annotations

import csv
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class TestPrepareMarketEvalPanel(unittest.TestCase):
    def setUp(self) -> None:
        self.base = Path(__file__).resolve().parents[1]
        self.script = self.base / "scripts" / "data" / "prepare_market_eval_panel.py"

    def test_prepare_market_eval_panel_smoke(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            market_csv = tmp / "market.csv"
            calibration_csv = tmp / "calibration.csv"
            input_out = tmp / "market_eval_input.csv"
            output_out = tmp / "market_eval_output.csv"

            market_rows = [
                ["2025-01-02", 0.5, -0.05, 0.12, 1.10, 0.01, 0.02],
                ["2025-01-02", 0.5, 0.5, 0.11, 1.10, 0.01, 0.02],
                ["2025-01-02", 1.0, -0.05, 0.13, 1.10, 0.015, 0.025],
                ["2025-01-02", 1.0, 0.5, 0.115, 1.10, 0.015, 0.025],
                ["2025-01-03", 0.5, -0.05, 0.121, 1.20, 0.01, 0.02],
                ["2025-01-03", 0.5, 0.5, 0.111, 1.20, 0.01, 0.02],
                ["2025-01-03", 1.0, -0.05, 0.131, 1.20, 0.015, 0.025],
                ["2025-01-03", 1.0, 0.5, 0.116, 1.20, 0.015, 0.025],
            ]
            with market_csv.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow([
                    "Date",
                    "Maturity",
                    "Delta",
                    "ImpliedVol",
                    "SpotRate",
                    "DomesticInterestRate",
                    "ForeignInterestRate",
                ])
                writer.writerows(market_rows)

            with calibration_csv.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(["Date", "kappa", "vbar", "sigma", "rho", "v0"])
                writer.writerow(["2025-01-02", 1.0, 0.2, 0.3, -0.4, 0.25])
                writer.writerow(["2025-01-03", 1.1, 0.21, 0.31, -0.35, 0.26])

            proc = subprocess.run(
                [
                    sys.executable,
                    str(self.script),
                    "--market_csv",
                    str(market_csv),
                    "--calibration_csv",
                    str(calibration_csv),
                    "--input_out",
                    str(input_out),
                    "--output_out",
                    str(output_out),
                    "--delta_order=-0.05,0.5",
                ],
                cwd=str(self.base),
                capture_output=True,
                text=True,
                timeout=180,
            )
            self.assertEqual(proc.returncode, 0, msg=f"stdout:\n{proc.stdout}\n\nstderr:\n{proc.stderr}")
            self.assertTrue(input_out.exists())
            self.assertTrue(output_out.exists())

            input_header = input_out.read_text(encoding="utf-8").splitlines()[0]
            output_header = output_out.read_text(encoding="utf-8").splitlines()[0]
            self.assertIn("DomesticRate_tau_0.5", input_header)
            self.assertIn("ForeignRate_tau_1.0", input_header)
            self.assertIn("IV_tau_0.5_delta_-0.05", output_header)
            self.assertIn("IV_tau_1.0_delta_0.5", output_header)


if __name__ == "__main__":
    unittest.main()
