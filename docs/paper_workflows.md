# Running the paper's generation, training and calibration methods

Run commands from the repository root. This guide uses example paths such as
`data/market_2023.csv`; replace them with your files. Commands for generation,
training and annual calibration are instructions, not operations run at install.

## Required data

A cleaned market CSV has one row per date/maturity/delta with columns:

`Date, SpotRate, Maturity, Delta, ImpliedVol, DomesticInterestRate, ForeignInterestRate`.

- IVs and yields are decimal values, not percentages; maturity is in years.
- The legacy rate columns mean EUR/base yield and USD/terms yield respectively,
  despite their names. See [the convention definitions](numerical_conventions.md).
- Quote order: -0.05, -0.10, -0.15, -0.25, -0.35, ATM (+0.5 label),
  +0.35, +0.25, +0.15, +0.10, +0.05.
- The study uses 4M, 6M, 9M, 1Y, 1.5Y, 2Y, 3Y, 4Y and 5Y: 99 IVs per date.
- The corresponding benchmark parameter CSV needs `Date,kappa,vbar,sigma,rho,v0`.
  It is obtained by numerical calibration or supplied with the research data.

These are cleaned-data interfaces. No Bloomberg downloader, bid/ask reconstruction
or undocumented expiry/calendar inference is performed by this package.

## 1. Obtain benchmark parameter estimates

In MATLAB, with the required toolboxes:

```matlab
addpath('matlab');
Heston_Calibration_LogFwdPrice_BatchMarketEval( ...
    'data/market_2023.csv','runs/benchmark_2023.csv','matlab_no');
```

Repeat for 2024 and 2025 when constructing comparison labels. Current defaults
use common correlation bounds [-0.99,0.99], variance lower factor 0.5 and guard
margin zero. To match saved historical settings, specify the optional arguments
as explained in [reproducibility notes](reproducibility.md). The reported fit
excludes the small parameter penalty used during optimisation.

## 2. Generate synthetic surfaces using 2023 only

```matlab
addpath('matlab');
generate_synthetic_dataset_Heston_constraints_logfwd_batched_pa( ...
    'lhs',200000,2,66,'empirical','forward-normalised',200,false,[],1000, ...
    'MarketDataFile','data/market_2023.csv', ...
    'ParameterFile','runs/benchmark_2023.csv', ...
    'OutputDir','runs/synthetic_lhs_c');
```

Choose `uniform`, `lhs`, `qmc` (scrambled Sobol), or `tmvn`. The source 2023
parameter sample determines the empirical box and TMVN mean/covariance. The
multiplier is 2. Use `ConstraintFilter=false` for the unfiltered comparison;
this disables price filtering, not the separate generation guard. Change sample
count and output directory for training-size comparisons. Generation is expensive.

For a non-generating configuration check, add `DryRun=true` and use a small target.
Outputs are a long surface CSV, a parameter CSV and a configuration manifest.
Existing outputs are refused unless `Overwrite=true`. See the
[quickstart](quickstart.md) for explicit LHS-EC/ES interval overrides. Those designs
are retrospective 2025 diagnostics, not part of the original model selection.

## 3. Prepare training arrays

```bash
python scripts/data/prepare_synthetic_dataset.py \
  --surface_csv runs/synthetic_lhs_c/SURFACE_FILE.csv \
  --parameter_csv runs/synthetic_lhs_c/PARAMETER_FILE.csv \
  --out_dir runs/lhs_c_arrays
```

Use the filenames printed by the generator. Repeat for TMVN and other designs.
The converter writes `X.npy`, `Y.npy`, `meta.json`; IDs are not neural inputs.
It retains one call-ATM column, giving five parameters and 99 IV targets. It raises
an error for incomplete/duplicate surfaces instead of fabricating IVs.

## 4. Train the forward and inverse maps

The supplied trainer uses the selected architecture for each direction. Model
metadata records architecture, column order and fitted normalisation. The
following settings are based on the saved training logs and repeated-seed launchers;
they are reconstruction recipes, not verbatim original command records.

```bash
heston-train --mapping param2iv --data_dir runs/lhs_c_arrays \
  --out_base runs --run_name lhs_c_forward --seed 66 \
  --batch_size 4096 --num_workers 0 --train_frac 0.7 --val_frac 0.1 \
  --train_epochs 2000 --patience 2500
```

The forward network has four residual blocks of width 512, peak learning rate
2e-4, no dropout and no weight decay. Its loss combines MSE and a surface-level
bias penalty of weight 0.2. No architecture search is performed by the current
single-configuration trainer. All normalisation statistics use the synthetic
training split only.

```bash
heston-train --mapping iv2param --data_dir runs/tmvn_c_arrays \
  --out_base runs --run_name tmvn_c_inverse --seed 66 \
  --batch_size 4096 --num_workers 0 --train_frac 0.7 --val_frac 0.1 \
  --train_epochs 1600 --patience 300 \
  --teacher_param2iv_ckpt artifacts/reference_models/forward_lhs_200k_2x/models/DNN.pth \
  --surface_weight 0.4
```

The inverse network has five residual blocks of width 384, peak rate 2.5e-4,
dropout 0.06 and weight decay 2e-4. Its implemented loss is SmoothL1(beta=0.5)
plus surface consistency through a frozen forward network. The teacher argument
and weight 0.4 are essential for this recipe; omitting them trains a different
inverse objective. For a fully regenerated experiment, point the teacher argument
to the forward run produced above. Extra sensitivity weighting and second-phase
fine-tuning are optional features, not enabled by these commands.

To assess candidate networks on the 2024 observations, add the prepared 2024
`--market_eval_input_csv` and `--market_eval_output_csv` paths to the training
command. Add `--plot_heston_compare --matlab_dir matlab` to enable numerical
Heston surface evaluation; without this flag the inverse evaluation compares
parameters only. This numerical evaluation requires the MATLAB Python engine.
The audit launchers used `--market_eval_policy INTERSECT` for forward evaluation
and `--market_eval_policy STRICT` for inverse evaluation. These observations do
not supply normalisation statistics or training examples. Compare market-fit
errors after numerical evaluation for inverse selection. Reserve 2025 for the
selected workflows. New training runs are
stochastic; using the original arrays/seeds/environment is necessary for closer
reproduction, and the two bundled trained models avoid retraining for evaluation.

## 5. Prepare each year's market-evaluation files

```bash
python scripts/data/prepare_market_eval_panel.py \
  --market_csv data/market_2024.csv --calibration_csv runs/benchmark_2024.csv \
  --input_out runs/market_input_2024.csv --output_out runs/market_output_2024.csv
```

Repeat for 2025. The input CSV carries spot, rates and benchmark parameters;
the output CSV carries the market IVs. Both have matching Date rows.

## 6. Compare all five methods

```bash
python scripts/run_workflow_comparison.py \
  --market_eval_input_csv runs/market_input_2024.csv \
  --market_eval_output_csv runs/market_output_2024.csv --output_root runs
```

This uses the bundled selected networks unless `--forward_model` and
`--inverse_model` point to your trained run directories. It starts all five
methods with the same supplied data and common current bounds. For historical
settings add `--rho_upper`, `--v0_lower_factor`, `--parameter_guard_margin` as
specified in the reproducibility notes. Add `--dry_run` to print the five commands
without running them, or `--limit 1` for a small operational check.

Repeat with the 2025 files. Keep the selected network weights fixed between the
years. For EC/ES comparisons, supply a forward model trained on the corresponding
expanded design while holding the remaining evaluation settings fixed.

Each workflow writes `per_date_results.csv`, `summary_compact.json` and plots.
The summaries contain mean daily market IV RMSE and timing; CSVs provide daily
parameters, fit errors, optimiser evaluation counts and failure flags. All final
parameters are scored through the same numerical Heston pricer and Black IV
inversion. Calibration times exclude that extra scoring and offline training.
These outputs are sufficient for the core accuracy/cost comparisons; reproducing
every manuscript figure is not a requirement of this package.

## Numerical checks

Run the documented Python and MATLAB fixtures before expensive experiments.
The price filter does not certify the analytic moment domain of the retained
Fourier contour. Use the supplied read-only moment audit and consult
[numerical limitations](numerical_conventions.md); this package does not silently
change the historical dataset/pricing protocol to resolve that issue.
