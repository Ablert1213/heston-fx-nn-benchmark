# Toy Calibration Validation

This folder stores a packaged calibration validation run on the toy market-evaluation panel.

Contents:
- `workflow_summaries/`: compact copied outputs from each packaged calibration mode
- `plots/`: shared best/mid/worst overlay plots for full surfaces and per-maturity smiles
- `selection_summary.csv`: per-date final RMSE table across workflows
- `workflow_summary.csv`: workflow-level calibrated surface RMSE and timing summary
- `selection_manifest.json`: selected best/mid/worst toy dates used for the plots

Workflows run:
- surrogate_no
- matlab_no
- direct_iv2param
- iv2_seed_surrogate_no
- iv2_seed_no

Selected toy dates:
- best: 2024-02-06
- mid: 2024-02-05
- worst: 2024-02-04

Workflow ranking on this toy panel:
- matlab_no: calibrated surface RMSE = 7.79e-06
- iv2_seed_no: calibrated surface RMSE = 7.79e-06
- iv2_seed_surrogate_no: calibrated surface RMSE = 2.77e-05
- surrogate_no: calibrated surface RMSE = 2.96e-05
- direct_iv2param: calibrated surface RMSE = 5.57e-05
