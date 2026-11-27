# Public Command Manifest

## Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

## CLI sanity

```bash
heston-train --help
heston-calibrate --help
python scripts/data/prepare_market_eval_panel.py --help
python scripts/run_workflow_comparison.py --help
python scripts/validation/check_package.py
```

## Test suite

```bash
python -m unittest discover -s tests -p 'test_*.py' -v
HESTON_NN_ENABLE_WORKFLOW_SMOKE=1 python -m unittest discover -s tests -p 'test_workflow_smoke.py' -v
python -m unittest discover -s tests -p 'test_calibration_workflow_mock.py' -v
```

## Training smoke commands

```bash
heston-train --data_dir examples/fixtures/synthetic_dataset_tiny --mapping param2iv --out_base ./runs --run_name forward_tiny --batch_size 32 --num_workers 0 --tune_epochs 1 --train_epochs 1 --patience 1
heston-train --data_dir examples/fixtures/synthetic_dataset_tiny --mapping iv2param --out_base ./runs --run_name inverse_tiny --batch_size 32 --num_workers 0 --tune_epochs 1 --train_epochs 1 --patience 1
```

## Market-evaluation fixture rebuild

```bash
python scripts/data/prepare_market_eval_panel.py --market_csv examples/fixtures/market_eval_public/market_quotes_tiny.csv --calibration_csv examples/fixtures/market_eval_public/benchmark_calibration_tiny.csv --input_out /tmp/market_eval_input_public.csv --output_out /tmp/market_eval_output_public.csv
```

## Calibration examples

```bash
heston-calibrate --mode direct_iv2param --iv2param_run_dir artifacts/reference_models/inverse_tmvn_200k_2x --market_eval_input_csv examples/fixtures/market_eval_public/market_eval_input_public.csv --market_eval_output_csv examples/fixtures/market_eval_public/market_eval_output_public.csv --matlab_dir ./matlab --output_root ./runs

heston-calibrate --mode surrogate_no --param2iv_run_dir artifacts/reference_models/forward_lhs_200k_2x --market_eval_input_csv examples/fixtures/market_eval_public/market_eval_input_public.csv --market_eval_output_csv examples/fixtures/market_eval_public/market_eval_output_public.csv --matlab_dir ./matlab --output_root ./runs

heston-calibrate --mode iv2_seed_surrogate_no --param2iv_run_dir artifacts/reference_models/forward_lhs_200k_2x --iv2param_run_dir artifacts/reference_models/inverse_tmvn_200k_2x --market_eval_input_csv examples/fixtures/market_eval_public/market_eval_input_public.csv --market_eval_output_csv examples/fixtures/market_eval_public/market_eval_output_public.csv --matlab_dir ./matlab --output_root ./runs
```

## MATLAB synthetic configuration check (no generation)

```matlab
addpath('matlab');
generate_synthetic_dataset_Heston_constraints_logfwd_batched_pa( ...
    'lhs',20,2,66,'empirical','forward-normalised',10,false,[],20,'DryRun',true);
```

## Complete synthetic-data path

See `docs/quickstart.md` for configurable MATLAB source files, candidate intervals
and non-generating `DryRun` examples. Generation is expensive and opt-in.

```bash
python scripts/data/prepare_synthetic_dataset.py --surface_csv /path/to/surfaces.csv --parameter_csv /path/to/parameters.csv --out_dir ./runs/training_data
python scripts/validation/check_fourier_moments.py --parameter_csv /path/to/parameters.csv --maturity 5
```

## One-date, five-workflow check (MATLAB required; no training)

```bash
python scripts/validation/run_toy_calibration_validation.py --limit 1 --skip_plots --output_root ./runs/toy_one_date
```

Current common defaults and the historical `--rho_upper`, `--v0_lower_factor`,
`--parameter_guard_margin` settings are distinguished in `docs/reproducibility.md`.
No command here promises exact historical timings or all-paper reproduction.

## Five-method comparison with existing models

```bash
python scripts/run_workflow_comparison.py --market_eval_input_csv /path/to/market_input.csv --market_eval_output_csv /path/to/market_output.csv --output_root ./runs --dry_run
```

Remove `--dry_run` only to start the comparison. Full generation and training
recipes are in [paper workflows](../docs/paper_workflows.md).
