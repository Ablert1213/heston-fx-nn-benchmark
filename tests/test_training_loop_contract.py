from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset


BASE = Path(__file__).resolve().parents[1]
SRC = BASE / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from heston_nn.models.network import HestonIVANN, MSEWithLevelPenalty
from heston_nn.training.loop import evaluate, train_and_evaluate


class TestTrainingLoopContract(unittest.TestCase):
    def _run_case(self, mapping: str, input_dim: int, output_dim: int) -> None:
        torch.manual_seed(123)
        n = 64
        x = torch.randn(n, input_dim)
        # Keep target small to avoid unstable losses in tiny smoke.
        y = 0.1 * torch.randn(n, output_dim)

        train_ds = TensorDataset(x[:48], y[:48])
        val_ds = TensorDataset(x[48:], y[48:])
        train_loader = DataLoader(train_ds, batch_size=16, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=16, shuffle=False)

        model = HestonIVANN(
            input_dim=input_dim,
            output_dim=output_dim,
            num_layers=2,
            hidden_dim=32,
            dropout_rate=0.0,
            expansion=2,
        )
        criterion = MSEWithLevelPenalty(lambda_level=0.1) if mapping == "param2iv" else torch.nn.SmoothL1Loss(beta=0.5)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

        train_losses, val_losses = train_and_evaluate(
            model=model,
            criterion=criterion,
            optimizer=optimizer,
            scheduler=None,
            train_loader=train_loader,
            val_loader=val_loader,
            num_epochs=2,
            early_stopping=None,
            device=torch.device("cpu"),
            mapping=mapping,
            surface_weight=0.0,
            amp=False,
        )

        self.assertGreaterEqual(len(train_losses), 1)
        self.assertGreaterEqual(len(val_losses), 1)
        self.assertTrue(all(math.isfinite(v) for v in train_losses))
        self.assertTrue(all(math.isfinite(v) for v in val_losses))

        avg_loss, out, pred = evaluate(model, criterion, val_loader, device=torch.device("cpu"))
        self.assertTrue(math.isfinite(avg_loss))
        self.assertEqual(out.shape, pred.shape)

    def test_param2iv_contract(self) -> None:
        self._run_case(mapping="param2iv", input_dim=5, output_dim=12)

    def test_iv2param_contract(self) -> None:
        self._run_case(mapping="iv2param", input_dim=12, output_dim=5)


if __name__ == "__main__":
    unittest.main()
