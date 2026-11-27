from __future__ import annotations

import os
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class TestCliSmoke(unittest.TestCase):
    def setUp(self) -> None:
        self.base = Path(__file__).resolve().parents[1]

    def _run_help(self, script_path: Path) -> str:
        cmd = [sys.executable, str(script_path), "--help"]
        proc = subprocess.run(
            cmd,
            cwd=str(self.base),
            env={**os.environ, "PYTHONUNBUFFERED": "1"},
            capture_output=True,
            text=True,
            timeout=180,
        )
        self.assertEqual(proc.returncode, 0, msg=f"stdout:\n{proc.stdout}\n\nstderr:\n{proc.stderr}")
        return proc.stdout + "\n" + proc.stderr

    def test_train_help(self) -> None:
        out = self._run_help(self.base / "scripts" / "train_surrogate.py")
        self.assertIn("--data_dir", out)
        self.assertIn("--mapping", out)
        self.assertIn("--market_eval_input_csv", out)

    def test_calibration_help(self) -> None:
        out = self._run_help(self.base / "scripts" / "calibrate_market_panel.py")
        self.assertIn("--mode", out)
        self.assertIn("--param2iv_run_dir", out)
        self.assertIn("--iv2param_run_dir", out)
        self.assertIn("--cold_start_each_date", out)

    def test_prepare_market_eval_panel_help(self) -> None:
        out = self._run_help(self.base / "scripts" / "data" / "prepare_market_eval_panel.py")
        self.assertIn("--market_csv", out)
        self.assertIn("--calibration_csv", out)
        self.assertIn("--output_out", out)

    def test_only_canonical_public_scripts_are_needed(self) -> None:
        cal_out = self._run_help(self.base / "scripts" / "calibrate_market_panel.py")
        self.assertIn("--mode", cal_out)
        prep_out = self._run_help(self.base / "scripts" / "data" / "prepare_market_eval_panel.py")
        self.assertIn("--market_csv", prep_out)

    def test_five_workflow_dry_run_resolves_caller_paths_without_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proc = subprocess.run(
                [sys.executable, str(self.base / 'scripts/run_workflow_comparison.py'),
                 '--market_eval_input_csv', 'inputs.csv', '--market_eval_output_csv', 'ivs.csv',
                 '--forward_model', 'forward', '--inverse_model', 'inverse',
                 '--output_root', 'results', '--limit', '1', '--dry_run'],
                cwd=tmp, capture_output=True, text=True, timeout=30,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            commands = json.loads(proc.stdout)['commands']
            self.assertEqual(len(commands), 5)
            self.assertEqual({c[c.index('--mode')+1] for c in commands},
                             {'matlab_no', 'iv2_seed_no', 'surrogate_no',
                              'iv2_seed_surrogate_no', 'direct_iv2param'})
            for command in commands:
                self.assertEqual(Path(command[command.index('--market_eval_input_csv')+1]),
                                 Path(tmp).resolve()/'inputs.csv')
                mode = command[command.index('--mode')+1]
                self.assertEqual('--param2iv_run_dir' in command,
                                 mode in {'surrogate_no', 'iv2_seed_surrogate_no'})
                self.assertEqual('--iv2param_run_dir' in command,
                                 mode in {'iv2_seed_no', 'iv2_seed_surrogate_no', 'direct_iv2param'})
            self.assertFalse((Path(tmp)/'results').exists())


if __name__ == "__main__":
    unittest.main()
