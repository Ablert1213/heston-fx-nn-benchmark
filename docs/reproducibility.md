# Reproducibility

## Scope

The package supports two core reproduction tasks: rerunning calibration with the
supplied selected networks and your cleaned market data, and regenerating
synthetic datasets to train new forward/inverse networks. See the executable
[paper-workflow recipes](paper_workflows.md) and [coverage map](coverage.md).
Detailed figure-by-figure analysis scripts are outside this package's scope.

The immutable historical model weights, summaries and toy fixtures are separate
from the release's updated implementation defaults. A new run does not silently
replace a saved result. Generation, training, evaluation and final numerical
scoring must be distinguished when reporting costs.

## Calibration settings

| Setting | Current public default | Historical paper comparison |
| --- | --- | --- |
| rho interval | [-0.99,0.99] in both Python and MATLAB | Original 2024 neural comparison used [-0.99,-0.01]; 2025 used [-0.99,0.99] |
| vbar interval | [0.5 min(IV^2),2 max(IV^2)] | Same rule |
| v0 interval | [0.5 min(IV^2),2 max(IV^2)] | [min(IV^2),2 max(IV^2)] |
| Additional guard | kappa-rho*sigma >= 0 | Margin 1e-10 |
| MATLAB parallel workers | Off by default | Saved timings used the measured historical implementation |

The Python CLI forwards the same settings to MATLAB batch calibration. Use
`--v0_lower_factor 1 --parameter_guard_margin 1e-10` for the historical variance
bound and guard margin, and `--rho_upper -0.01` for the original 2024 neural bound
(or 0.99 for 2025). The batch MATLAB function accepts the corresponding optional
arguments after `cold_start_each_date`. These reproduce settings, not necessarily
bitwise outputs, solver paths or historical timings. A separate common-rho audit
found unchanged rounded mean market-fit RMSEs but some changed parameter paths;
that does not make the original runs prospectively identical.

Other fixed bounds are kappa=[1e-4,10], sigma=[0.005,1.5]. Objectives use equally
weighted market-IV RMSE plus 1e-5*sum(parameters^2). Synthetic no-arbitrage checks
are not imposed during market calibration. The additional parameter restriction
is not a test preventing first-moment explosion in standard Heston.

## Synthetic generation

The empirical design uses only the supplied source parameter sample. Supply the
2023 inputs to reproduce the paper's domain construction; shipped tiny defaults
are synthetic demonstrations. All four samplers are available, with optional
price filtering. The historical positive-rho generation guard is applied before
pricing. Passing price checks does not guarantee analytic Fourier moment
finiteness. No analytic moment gate is silently introduced in this release.
See [numerical limitations](numerical_conventions.md).

To reproduce the full experiments requires original source data, exact accepted
training arrays, split/seeds, architecture and loss configurations, selected
model weights, dependency versions and hardware. The public CSV-to-NPY converter
uses a strict complete-grid policy and five parameter features; historical CSV
preprocessing also carried auxiliary columns that the trainer selected/dropped.
Unshipped repeated-seed and expanded-domain models must be regenerated explicitly
or obtained separately. No such regeneration is needed for the two shipped models.

## Data and units

Proprietary Bloomberg observations are excluded. The fixtures are synthetic and
must not be described as actual quotes or executable bid/ask markets. The project
cleaner retained mid IVs only. Provider spread units, expiry cut, holiday/fixing
and delivery conventions cannot be inferred from these files. No claim of full
provider-metadata reconstruction is made. Legacy base/terms rate naming and a
separate unresolved historical rate-conversion concern are explained in
[numerical conventions](numerical_conventions.md).

## Tests and folder checks

Ordinary Python tests include small training-loop contract checks but do not
retrain the reference models. Full toy training is opt-in. MATLAB fixture tests
perform pricing, algebra and generator dry runs, not dataset generation. The
one-date integration command runs actual optimisers on an existing toy surface;
it checks execution, not annual calibration performance.

`scripts/validation/check_package.py` checks the core files, model metadata and
documentation links without generating outputs. The GitHub workflow runs Python
checks; licensed MATLAB and GPU checks are local. See [validation](validation.md)
for the tested environment, checks performed and their limits.
