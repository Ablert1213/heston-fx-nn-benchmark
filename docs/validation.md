# Validation

Checks completed on 27 November 2026 from a fresh source copy:

- 45 Python tests: 44 passed; the CUDA check was skipped because no CUDA device
  was available. This run included one-epoch forward and inverse toy training.
- MATLAB pricing/filter fixtures and all four sampler configuration checks passed.
- All five calibration workflows completed successfully on one existing toy
  surface, with finite IV errors after numerical evaluation.
- A temporary editable installation and both console entrypoints passed.
- Required files, model dimensions and documentation links passed the package
  check. Supplied models, fixtures and saved research results were unchanged.

These are software checks, not new market-performance results. Licensed MATLAB
checks were run locally; the included GitHub workflow runs the Python checks.

Run from the repository root after installation:

```bash
python scripts/validation/check_package.py
python -m unittest discover -s tests -p 'test_*.py' -v
```

The tests cover model loading, grid ordering, normalisation, training-loop
contracts, calibration routing with a mock numerical engine, CSV conversion and
Fourier moment calculations. The package check verifies required source/model/
fixture files, model dimensions and documentation links.

For a one-epoch training check of both mappings on a temporary 128-row fixture:

```bash
HESTON_NN_ENABLE_WORKFLOW_SMOKE=1 python -m unittest discover -s tests -p 'test_workflow_smoke.py' -v
```

This writes new toy models in a temporary directory and leaves the supplied
reference models unchanged. It does not reproduce the research training runs.

With licensed MATLAB and the matching Python engine installed:

```matlab
addpath('matlab/tests');
run_package_smoke_tests;
```

```bash
python scripts/validation/run_toy_calibration_validation.py \
  --limit 1 --skip_plots --output_root ./runs/toy_one_date
```

The MATLAB fixtures check the five price-space constraint families, coordinate
normalisation, DNS ATM strikes, 99-node pricing and configuration of all four
samplers without generating a dataset. The integration command runs all five
calibration methods on one existing toy surface and scores final parameters
using the numerical Heston pricer. Use a fresh output directory for each run.

These checks establish software behaviour on the stated fixtures. They do not
validate every parameter state or reproduce annual market results. The known
Fourier moment-domain and rate-preprocessing limitations are described in
[numerical conventions](numerical_conventions.md). See
[tested environment](tested_environment.txt) for dependency versions.
