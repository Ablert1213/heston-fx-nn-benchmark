# Examples And Fixtures

## Synthetic training fixture

`fixtures/synthetic_dataset_tiny/` contains:

- `X.npy`
- `Y.npy`
- `meta.json`

It is used by the training smoke tests and by the quick local training commands.

## Toy dataset

`fixtures/synthetic_dataset_toy_reference/` contains:

- `X.npy`
- `Y.npy`
- `meta.json`
- `roundtrip_best_examples.csv`
- `best_params.csv`
- `best_surface.csv`

This fixture is the recommended starting point for readers. It contains toy
parameter-surface examples for quick package experiments.

Why it is useful:

- it is small and easy to run
- `best_surface.csv` and `best_params.csv` provide a single easy demo point
- `roundtrip_best_examples.csv` records example pairs and their RMSE values

Suggested first uses:

1. train a tiny forward or inverse model on `synthetic_dataset_toy_reference/`
2. inspect `best_params.csv` and `best_surface.csv` side by side
3. use the shipped inverse reference model on `best_surface.csv`
4. compare the recovered parameters with `best_params.csv`

## Public market-evaluation fixture set

`fixtures/market_eval_public/` contains:

- `market_quotes_tiny.csv`
- `benchmark_calibration_tiny.csv`
- `market_eval_input_public.csv`
- `market_eval_output_public.csv`

These files are synthetic and safe to ship. They demonstrate the panel formats expected by the calibration and market-evaluation workflows.

## Toy calibration validation outputs

`toy_calibration_validation/` contains packaged workflow-validation artefacts generated from the toy fixture:

- `workflow_summaries/`: copied compact outputs for each calibration mode
- `workflow_summary.csv`: workflow-level RMSE and timing summary
- `selection_summary.csv`: per-date final RMSE table across workflows
- `plots/`: shared best/mid/worst surface and smile comparison figures

Readers can run a new validation using the current defaults with:

```bash
python scripts/validation/run_toy_calibration_validation.py --output_root ./runs/toy_validation
```

New outputs go to the chosen `runs/` directory and do not replace the bundled
historical toy outputs. Toy rankings are not evidence of market performance.
