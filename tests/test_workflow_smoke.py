from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np


@unittest.skipUnless(os.getenv("HESTON_NN_ENABLE_WORKFLOW_SMOKE") == "1", "Set HESTON_NN_ENABLE_WORKFLOW_SMOKE=1")
class TestWorkflowSmoke(unittest.TestCase):
    def setUp(self) -> None:
        self.base = Path(__file__).resolve().parents[1]
        self.tmp = Path(tempfile.mkdtemp(prefix="heston_nn_smoke_"))
        self.data_dir = self.tmp / "tiny_data"
        self.out_dir = self.tmp / "out"
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.out_dir.mkdir(parents=True, exist_ok=True)

        n = 128
        taus = [0.0833, 0.1666, 0.25]
        deltas = [0.05, 0.1, 0.15, 0.25, 0.35, 0.5, 0.65, 0.75, 0.85, 0.9, 0.95]
        iv_cols = [f"IV_tau_{t:.4f}_delta_{d:.4f}" for t in taus for d in deltas]

        rng = np.random.default_rng(42)
        X = np.column_stack([
            rng.uniform(0.5, 3.0, size=n),
            rng.uniform(0.02, 0.5, size=n),
            rng.uniform(0.05, 1.0, size=n),
            rng.uniform(-0.9, -0.1, size=n),
            rng.uniform(0.02, 0.6, size=n),
        ]).astype(np.float32)
        Y = (0.15 + 0.05 * rng.normal(size=(n, len(iv_cols)))).astype(np.float32)

        np.save(self.data_dir / "X.npy", X)
        np.save(self.data_dir / "Y.npy", Y)
        meta = {
            "X_columns": ["kappa", "vbar", "sigma", "rho", "v0"],
            "Y_columns": iv_cols,
            "unique_tau": taus,
            "unique_delta": deltas,
        }
        (self.data_dir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")

    def _run_train(self, mapping: str) -> Path:
        cmd = [
            sys.executable,
            str(self.base / "scripts" / "train_surrogate.py"),
            "--data_dir", str(self.data_dir),
            "--mapping", mapping,
            "--out_base", str(self.out_dir),
            "--run_name", f"smoke_{mapping}",
            "--batch_size", "32",
            "--num_workers", "0",
            "--tune_epochs", "1",
            "--train_epochs", "1",
            "--patience", "1",
        ]
        proc = subprocess.run(
            cmd,
            cwd=str(self.base),
            env={
                **os.environ,
                "OMP_NUM_THREADS": "1",
                "PYTHONUNBUFFERED": "1",
                "MPLCONFIGDIR": str(self.tmp / "mplconfig"),
            },
            capture_output=True,
            text=True,
            timeout=600,
        )
        self.assertEqual(proc.returncode, 0, msg=f"stdout:\n{proc.stdout}\n\nstderr:\n{proc.stderr}")

        runs = sorted(self.out_dir.glob(f"smoke_{mapping}_{mapping}_*"))
        self.assertTrue(runs, f"No run folder found for mapping={mapping}")
        run = runs[-1]
        self.assertTrue((run / "models" / "DNN.pth").exists())
        self.assertTrue((run / "models" / "model_meta.json").exists())
        return run

    def test_param2iv_and_iv2param_smoke(self) -> None:
        run_p = self._run_train("param2iv")
        run_i = self._run_train("iv2param")
        self.assertTrue((run_p / "logs" / "run.log").exists())
        self.assertTrue((run_i / "logs" / "run.log").exists())


if __name__ == "__main__":
    unittest.main()
