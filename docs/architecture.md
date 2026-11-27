# Architecture

## Main applications

- `src/heston_nn/apps/train_surrogate.py`
  - training/evaluation orchestration
  - forward and inverse mappings
  - market-evaluation hooks
  - optional MATLAB surface comparison

- `src/heston_nn/apps/calibrate_market_panel.py`
  - market-evaluation calibration workflows
  - surrogate loading
  - surface alignment
  - calibration-mode routing
  - MATLAB bridge integration

## Support modules

- `src/heston_nn/training/`: loops and early stopping
- `src/heston_nn/models/`: residual network and loss helpers
- `src/heston_nn/data/`: datasets and normalization
- `src/heston_nn/evaluation/`: metrics and plotting helpers
- `src/heston_nn/calibration/`: objectives, solvers, model loading and moment checks
- `src/heston_nn/utils/`: shared IO, column, logging, and seed helpers
- `src/heston_nn/matlab/`: MATLAB bridge helpers

## Public wrappers

- `scripts/train_surrogate.py`
- `scripts/calibrate_market_panel.py`
- `scripts/data/prepare_market_eval_panel.py`

The wrappers keep the public launch surface small while the package code carries the implementation.

## Data and release utilities

- `scripts/data/prepare_synthetic_dataset.py`: validates and aligns generator
  CSVs, removes the duplicate put-ATM entry and writes five-parameter arrays.
- `heston_nn/calibration/moments.py`: independent read-only moment-domain check.
- `scripts/validation/run_toy_calibration_validation.py`: all-five-mode toy
  integration, with a fresh output directory and optional plots.
- `scripts/run_workflow_comparison.py`: five-method comparison on supplied data.
- `scripts/validation/check_package.py`: non-generating folder/metadata checks.
- `matlab/tests/`: price-family fixtures and small pricing/configuration checks.

Models and numerical runtime live alongside `src/`; retain the source checkout
when installing with `pip install -e .`. A Python wheel alone is not the full
MATLAB/data/model release.
