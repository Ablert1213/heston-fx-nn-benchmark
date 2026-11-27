# Forward-Normalised Heston FX Neural Calibration Benchmark

Junyi Yin, Carolyn E. Phelan and Guido Germano — University College London.

Companion code for the single-Heston EUR/USD neural-calibration study.
The package provides synthetic-data generation, forward and inverse
network training, and comparison of five calibration workflows. Two selected
trained networks and small synthetic examples are included. Market data and the
full training datasets must be supplied separately.

**Forward-normalised** describes the removal of spot scale and deterministic FX
carry from the pricing dynamics. The numerical pricer evaluates the Heston
characteristic function in log-price coordinates. MATLAB entrypoints containing
`LogFwdPrice` implement this forward-normalised formulation.

## Install

Python 3.11 and MATLAB R2024a were used for the package checks.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
heston-train --help
heston-calibrate --help
```

MATLAB is needed for generation, numerical calibration and final numerical
scoring. Install its matching Python engine into the same environment:

```bash
python -m pip install /path/to/MATLAB/extern/engines/python
```

The MATLAB routines require Optimization, Statistics and Machine Learning, and
Financial Toolboxes. Parallel Computing Toolbox is optional. Neural training
and inference alone do not require MATLAB. Keep this source folder intact when
using the editable installation: models, fixtures and MATLAB files sit alongside
`src/`. See [MATLAB setup](matlab/README_external_dependency.txt) and the
[tested environment](docs/tested_environment.txt).

## Reproduce the calibration comparisons

There are two routes:

1. **Evaluate the supplied trained networks.** Supply the same cleaned market
   observations and benchmark parameters, prepare the evaluation files, and run
   all five workflows. Retraining is unnecessary for this comparison.
2. **Repeat generation and training.** Use the 2023 data to construct the training
   distributions, generate surfaces, convert them to arrays, and train the two
   network types. Use 2024 for model selection and 2025 for evaluation. Generation
   and training are separate, potentially expensive operations.

The complete commands and input formats are in
[the paper-workflow guide](docs/paper_workflows.md). It includes sampler/filter
choices, training settings, the frozen forward network used in inverse training,
and commands for the main calibration comparison. Exact numerical agreement also
depends on the original data, accepted synthetic samples, seeds and software;
wall-clock timings depend on hardware. Current defaults and the settings recorded
with the historical results are distinguished in
[reproducibility notes](docs/reproducibility.md).

### Included scripts

| Purpose | Script / function |
| --- | --- |
| Generate Uniform, LHS, Sobol QMC or TMVN synthetic surfaces | `matlab/generate_synthetic_dataset_Heston_constraints_logfwd_batched_pa.m` |
| Apply the price-space no-arbitrage checks | `matlab/check_constraints_effect_Lorenzo.m` |
| Convert synthetic CSVs to training arrays | `scripts/data/prepare_synthetic_dataset.py` |
| Train a forward or inverse neural network | `scripts/train_surrogate.py` (`heston-train`) |
| Calibrate the numerical Heston benchmark | `matlab/Heston_Calibration_LogFwdPrice.m` and `Heston_Calibration_LogFwdPrice_BatchMarketEval.m` |
| Prepare market-evaluation inputs | `scripts/data/prepare_market_eval_panel.py` |
| Run one calibration workflow | `scripts/calibrate_market_panel.py` (`heston-calibrate`) |
| Run all five workflows on the same supplied data | `scripts/run_workflow_comparison.py` |
| Check installation and toy examples | `scripts/validation/` and `matlab/tests/` |

The numerical pricer, Black IV inversion, surface builders, neural architecture,
normalisers, losses and training loop are bundled under `matlab/` and
`src/heston_nn/`. Detailed figure-by-figure analysis is outside this package's
scope; it is not needed to run generation, training and calibration.

### Five calibration workflows

| CLI mode | Method |
| --- | --- |
| `matlab_no` | Numerical Heston pricing inside MATLAB SQP |
| `iv2_seed_no` | Numerical Heston SQP initialised by the inverse network |
| `surrogate_no` | Forward-network pricing inside SciPy SLSQP |
| `iv2_seed_surrogate_no` | Forward-network SLSQP initialised by the inverse network |
| `direct_iv2param` | Direct inverse-network prediction, without optimisation |

Unseeded optimisation starts from a moment-based estimate on the first date,
then uses the previous day's fit. All five workflows calculate numerical Heston
IVs from their final parameters for a common market-fit evaluation. Consequently,
the calibration CLI requires MATLAB even for Direct inverse. The two networks
can also be loaded for inference without numerical scoring.

## Small checks before using your data

```bash
python scripts/validation/check_package.py
python -m unittest discover -s tests -p 'test_*.py' -v
```

With MATLAB installed, test all five workflows on one existing toy surface:

```bash
python scripts/validation/run_toy_calibration_validation.py \
  --limit 1 --skip_plots --output_root ./runs/toy_one_date
```

This does not generate a dataset or retrain the supplied models. Omit
`--skip_plots` to inspect surface and smile comparisons. Toy examples demonstrate
the software; they are not market-performance results. MATLAB-only fixture checks:

```matlab
addpath('matlab/tests');
run_package_smoke_tests;
```

## Data conventions and numerical scope

Inputs use decimal IVs and rates, and maturities in years. ATM uses the
delta-neutral-straddle convention. Non-ATM market strikes use spot delta below
one year and forward delta from one year onward. Legacy rate-column names and
all conversion details are explained in [numerical conventions](docs/numerical_conventions.md).
The price filter uses the five price-space checks with tolerance 1e-5; IV-space
diagnostics do not determine generator acceptance.

The retained Fourier damping has known higher/negative-moment limitations for
some historical synthetic parameters, and the historical rate preprocessing has
an unresolved conversion concern. These are documented with the implemented
conventions; passing software tests does not resolve them. The optional
`check_fourier_moments.py` audits parameters without modifying data or changing
the historical pricing protocol.

## Folder layout

- `matlab/`: pricing, generation, constraints and numerical calibration.
- `src/heston_nn/`: neural training, inference and calibration implementation.
- `scripts/`: preparation and workflow entrypoints.
- `artifacts/reference_models/`: the selected LHS-C forward and TMVN-C inverse networks.
- `artifacts/paper_results/`: saved compact results, including EC/ES comparisons.
- `examples/`: small synthetic inputs and illustrative outputs.
- `docs/`: workflow instructions, conventions and validation notes.
- `tests/`: Python tests; `.github/` runs these automatically on GitHub.

Generated outputs belong in `runs/`. The `.gitignore` excludes local environments,
IDE settings, caches, external files in `data/` and generated run folders.
