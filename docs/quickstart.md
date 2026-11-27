See [paper workflows](paper_workflows.md) for research-scale generation, training and comparison commands.

# Quickstart

Install and check prerequisites using the main [README](../README.md). All paths
below are relative to this source checkout. Run outputs belong under `runs/`. For research-scale generation, training settings
and the five-method comparison, see [paper workflows](paper_workflows.md).

## 1. Check existing data and models (no training)

```bash
python -m unittest discover -s tests -p 'test_*.py' -v
python scripts/data/prepare_market_eval_panel.py --help
python scripts/data/prepare_synthetic_dataset.py --help
```

With MATLAB and its matching Python engine installed:

```bash
python scripts/validation/run_toy_calibration_validation.py --limit 1 --skip_plots --output_root ./runs/toy_one_date
```

All five modes are tested. Toy results are not market-performance evidence.
To inspect pre-existing toy plots without running anything, see
`examples/toy_calibration_validation/plots/`.

## 2. Prepare market-evaluation inputs

```bash
python scripts/data/prepare_market_eval_panel.py \
  --market_csv examples/fixtures/market_eval_public/market_quotes_tiny.csv \
  --calibration_csv examples/fixtures/market_eval_public/benchmark_calibration_tiny.csv \
  --input_out ./runs/market_input.csv --output_out ./runs/market_output.csv
```

The market columns `Date, Maturity, Delta, ImpliedVol, SpotRate,
DomesticInterestRate, ForeignInterestRate` use decimal IVs/rates and years.
The legacy rate names represent EUR/base and USD/terms rates respectively;
see [numerical conventions](numerical_conventions.md). Reference parameter CSVs
need `Date,kappa,vbar,sigma,rho,v0`. Missing reference parameters may be blank;
they are comparison labels, not required model inputs for prediction.

## 3. Configure synthetic generation without running it

In MATLAB, from this checkout:

```matlab
addpath('matlab');
cfg = generate_synthetic_dataset_Heston_constraints_logfwd_batched_pa( ...
    'lhs', 20, 2, 66, 'empirical', 'forward-normalised', 10, false, [], 20, 'DryRun', true);
```

This reads only the bundled synthetic fixtures and validates configuration.
For research runs, pass `MarketDataFile` and `ParameterFile` containing the 2023
market grid and benchmark parameters. They determine the IV seed, maturities,
empirical ranges and TMVN mean/covariance. The fixture defaults do not reproduce
the 2023 empirical distribution. `ParameterLower` and `ParameterUpper` override
all five candidate intervals in order `[kappa,vbar,sigma,rho,v0]`.

Generation is a separate, explicit operation: change `DryRun` to false and set
`OutputDir` to a fresh directory. The generator writes long surface and parameter
CSVs plus a JSON manifest. It refuses existing outputs unless `Overwrite=true`.
`MaxCandidates` caps draws (default: max(1000,100*target)); a stopped run may leave
partial CSVs. Four methods are supported: `uniform`, `lhs`, `qmc`, `tmvn`.
The default generation guard requires kappa>rho*sigma+1e-6 for positive rho;
price filtering uses tolerance 1e-5. Neither is the analytic Fourier moment test.

For the paper's retrospective designs, override bounds using the published
values, do not infer them from later data in a prospective training experiment:

```matlab
% EC: other four candidate intervals unchanged from LHS-C
lo = [0.05124755698148353,0.00633976865565925,0.033348362811334464,-0.75,0.0008918926611803995];
hi = [1.6072880609901055,0.01273692635826665,0.35254171315508853,0.75,0.0122056622807192];
% ES changes all five intervals (it is not a nested enlargement in every coordinate):
% lo = [0.25,0.005,0.075,-0.75,0.002];
% hi = [1.75,0.015,0.45,0.75,0.015];
cfg = generate_synthetic_dataset_Heston_constraints_logfwd_batched_pa( ...
    'lhs',20,2,66,'empirical','forward-normalised',10,false,[],20, ...
    'ParameterLower',lo,'ParameterUpper',hi,'DryRun',true);
```

## 4. Convert generated CSVs to training arrays

```bash
python scripts/data/prepare_synthetic_dataset.py \
  --surface_csv /path/to/synthetic_surfaces.csv \
  --parameter_csv /path/to/synthetic_parameters.csv --out_dir ./runs/training_data
```

This writes X.npy (five parameters), Y.npy (maturity-major IVs), and meta.json.
The put-ATM duplicate is removed and the call-ATM value retained. IDs are never
neural inputs. Every surface must have the complete common grid; malformed,
duplicate or non-finite values raise an error. No surface is filled or generated.
This strict public converter does not promise byte-identical historical splits.

Before interpreting a generated dataset as analytically valid for the Fourier
contour, audit it (exit status 1 indicates failing rows):

```bash
python scripts/validation/check_fourier_moments.py --parameter_csv /path/to/synthetic_parameters.csv --maturity 5
```

## 5. Optional toy training

These commands train NEW toy networks; skip them when using the shipped models.
The tiny random fixture checks the software only and is not a calibrated model.

```bash
heston-train --data_dir examples/fixtures/synthetic_dataset_tiny --mapping param2iv --out_base ./runs --run_name forward_tiny --batch_size 32 --num_workers 0 --tune_epochs 1 --train_epochs 1 --patience 1
heston-train --data_dir examples/fixtures/synthetic_dataset_tiny --mapping iv2param --out_base ./runs --run_name inverse_tiny --batch_size 32 --num_workers 0 --tune_epochs 1 --train_epochs 1 --patience 1
```

Full end-to-end toy training checks are opt-in:

```bash
HESTON_NN_ENABLE_WORKFLOW_SMOKE=1 python -m unittest discover -s tests -p 'test_workflow_smoke.py' -v
```
