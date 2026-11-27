Bundled MATLAB runtime notes
============================

Bundled files
-------------
This package includes the MATLAB files currently used by the packaged Python
training, calibration, benchmarking, and data-generation workflows:
- `heston_iv_surface_from_params.m`
- `buildIVSInputFromHeston.m`
- `buildIVSInputFromHeston_synthetic.m`
- `Heston_Calibration_LogFwdPrice.m`
- `Heston_Calibration_LogFwdPrice_BatchMarketEval.m`
- `generate_synthetic_dataset_Heston_constraints_logfwd_batched_pa.m`
- `check_constraints_effect_Lorenzo.m`
- `europeanPricing.m`
- `black_iv_normalised.m`

External requirements
---------------------
No extra source file is needed for `europeanPricing.m`; it is already bundled.
The remaining requirements are MATLAB itself and the toolboxes used by these
scripts.

Bundled fixture defaults
------------------------
`Heston_Calibration_LogFwdPrice.m` and
`generate_synthetic_dataset_Heston_constraints_logfwd_batched_pa.m` now default
to the tiny public fixtures under `examples/fixtures/market_eval_public/` so the
package can be exercised on a clean checkout.

The synthetic-data generator also supports an optional post-build constraint
gate via `check_constraints_effect_Lorenzo.m`. It is enabled by default and
can be disabled with `'ConstraintFilter', false`.

Expected MATLAB capabilities
----------------------------
1. Optimization Toolbox for `lsqnonlin`, `fmincon`, and related solvers.
2. Statistics and Machine Learning Toolbox for `norminv`.
3. Financial Toolbox support for `blsimpv` and related helpers.
4. Parallel Computing Toolbox if you explicitly enable MATLAB-side parallel workers (calibration defaults are serial).

Validation checklist
--------------------
1. Start MATLAB.
2. Add this folder to path.
3. Run `which heston_iv_surface_from_params -all`
4. Run `which Heston_Calibration_LogFwdPrice -all`
5. Run `which Heston_Calibration_LogFwdPrice_BatchMarketEval -all`
6. Run `which buildIVSInputFromHeston_synthetic -all`
7. Run `which check_constraints_effect_Lorenzo -all`
8. Run `which generate_synthetic_dataset_Heston_constraints_logfwd_batched_pa -all`
9. Run `which europeanPricing -all`

Black IV inversion
------------------
Calibration objectives use one array call to the same `blsimpv` Jackel2016
method via `black_iv_normalised.m`. If MATLAB rejects the array call, the
helper falls back to the historical per-quote calls. Existing non-finite-IV
penalties, Fourier pricing, solver settings and parameter bounds are unchanged.
Historical paper timings refer to the implementation measured at the time;
this change does not replace those saved timing measurements.

Current versus historical calibration settings
---------------------------------------------
The public Python and MATLAB defaults share rho upper 0.99, v0 lower factor 0.5
and parameter-guard margin zero. The batch function accepts v0_lower_factor and
parameter_guard_margin after cold_start_each_date. Historical paper runs used
factor 1 and margin 1e-10; the original 2024 neural bound was rho_upper=-0.01.
The guard is an additional parameter restriction, not a moment-explosion test.

Generator source files and candidate bounds are named options; see
../docs/quickstart.md. DryRun=true validates configuration without generating
surfaces. Output overwriting requires explicit Overwrite=true. CSV-to-NPY
conversion is supplied by scripts/data/prepare_synthetic_dataset.py.

Numerical scope
---------------
Price-space surface acceptance does not guarantee the higher/negative moment
conditions for the retained Fourier damping. Known historical failures and
the read-only audit are documented in ../docs/numerical_conventions.md.
Run addpath('matlab/tests'); run_package_smoke_tests from the package root
for small fixtures; this neither generates datasets nor performs calibrations.
