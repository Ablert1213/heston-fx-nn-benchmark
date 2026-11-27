#!/usr/bin/env python3
"""Run packaged calibration workflows on the toy dataset and save comparison plots.

This script does four things:
1. builds a small calibration-ready market-evaluation CSV pair from the toy NPY fixture
2. runs all packaged calibration workflows on that toy panel
3. copies compact workflow outputs into a stable examples folder
4. creates shared best/mid/worst surface and smile plots with all workflows overlaid
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

_THIS = Path(__file__).resolve()
PACKAGE_ROOT = _THIS.parents[2]
SRC_DIR = PACKAGE_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from heston_nn.apps import calibrate_market_panel as cal_app

TOY_ROWS = 9
TOY_START_DATE = pd.Timestamp("2024-02-01")
MATLAB_MAX_ITERS = 50
MODES = [
    "surrogate_no",
    "matlab_no",
    "direct_iv2param",
    "iv2_seed_surrogate_no",
    "iv2_seed_no",
]
STYLE_BY_MODE = {
    "surrogate_no": {"label": cal_app.PLOT_LABEL_SURROGATE, "style": {"color": "forestgreen", "linestyle": "--", "linewidth": 2.0}},
    "matlab_no": {"label": cal_app.PLOT_LABEL_NUMERICAL, "style": {"color": "navy", "linestyle": "--", "linewidth": 2.0}},
    "direct_iv2param": {"label": cal_app.PLOT_LABEL_DIRECT, "style": {"color": "green", "linestyle": "-.", "linewidth": 1.8}},
    "iv2_seed_surrogate_no": {"label": cal_app.PLOT_LABEL_SURROGATE_SEEDED, "style": {"color": "darkorange", "linestyle": "--", "linewidth": 2.2}},
    "iv2_seed_no": {"label": cal_app.PLOT_LABEL_NUMERICAL_SEEDED, "style": {"color": "crimson", "linestyle": "--", "linewidth": 2.2}},
}


@dataclass
class WorkflowRun:
    mode: str
    run_dir: Path
    per_date_results: pd.DataFrame
    summary_compact: dict


def format_rmse(value: float) -> str:
    """Keep tiny toy-surface RMSE values readable in plot legends."""
    if not np.isfinite(value):
        return "n/a"
    value = float(value)
    if value < 1e-4:
        return f"{value:.2e}"
    return f"{value:.6f}"


def fixture_paths(market_eval_root: Path | None = None) -> dict[str, Path]:
    fixtures = PACKAGE_ROOT / "examples" / "fixtures"
    toy_root = fixtures / "synthetic_dataset_toy_reference"
    market_eval_root = market_eval_root or fixtures / "market_eval_toy_2024"
    return {
        "toy_root": toy_root,
        "market_eval_root": market_eval_root,
        "input_csv": market_eval_root / "market_eval_input_toy_2024.csv",
        "output_csv": market_eval_root / "market_eval_output_toy_2024.csv",
        "readme": market_eval_root / "README.md",
    }


def build_toy_market_eval_csvs(destination: Path | None = None, limit: int = TOY_ROWS) -> tuple[Path, Path]:
    paths = fixture_paths(destination)
    toy_root = paths["toy_root"]
    market_eval_root = paths["market_eval_root"]
    market_eval_root.mkdir(parents=True, exist_ok=True)

    X = np.load(toy_root / "X.npy")[:limit]
    Y = np.load(toy_root / "Y.npy")[:limit]
    meta = json.loads((toy_root / "meta.json").read_text(encoding="utf-8"))

    param_cols = list(meta["X_columns"])
    iv_cols = list(meta["Y_columns"])
    taus = [float(x) for x in meta["unique_tau"]]

    dates = [(TOY_START_DATE + pd.Timedelta(days=i)).strftime("%Y-%m-%d") for i in range(len(X))]

    input_df = pd.DataFrame(X, columns=param_cols)
    input_df.insert(0, "Date", dates)
    input_df.insert(1, "SpotRate", 1.0)

    for tau in taus:
        tau_tag = f"{tau:.12g}"
        input_df[f"DomesticRate_tau_{tau_tag}"] = 0.0
        input_df[f"ForeignRate_tau_{tau_tag}"] = 0.0

    output_df = pd.DataFrame(Y, columns=iv_cols)
    output_df.insert(0, "Date", dates)

    input_df.to_csv(paths["input_csv"], index=False)
    output_df.to_csv(paths["output_csv"], index=False)

    readme = f"""# Toy Market-Evaluation Calibration Fixture

This folder contains a small toy calibration panel built from the packaged toy NPY dataset.

Files:
- `market_eval_input_toy_2024.csv`: toy input panel with `Date`, `SpotRate`, parameter columns, and zero rate curves
- `market_eval_output_toy_2024.csv`: toy IV surface panel on the packaged 9x11 grid

The panel contains {len(X)} toy dates and is intended for calibration examples, not market-performance comparisons.
"""
    paths["readme"].write_text(readme, encoding="utf-8")
    return paths["input_csv"], paths["output_csv"]


def mode_output_slug(mode: str) -> str:
    return cal_app.mode_output_slug(mode)


def run_one_mode(mode: str, input_csv: Path, output_csv: Path, output_root: Path) -> WorkflowRun:
    before = set(output_root.glob("calibration_*"))
    cmd = [
        sys.executable,
        str(PACKAGE_ROOT / "scripts" / "calibrate_market_panel.py"),
        "--mode", mode,
        "--market_eval_input_csv", str(input_csv),
        "--market_eval_output_csv", str(output_csv),
        "--matlab_dir", str(PACKAGE_ROOT / "matlab"),
        "--output_root", str(output_root),
    ]
    if mode in {"surrogate_no", "iv2_seed_surrogate_no"}:
        cmd += ["--param2iv_run_dir", str(PACKAGE_ROOT / "artifacts" / "reference_models" / "forward_lhs_200k_2x")]
    if mode in {"direct_iv2param", "iv2_seed_surrogate_no", "iv2_seed_no"}:
        cmd += ["--iv2param_run_dir", str(PACKAGE_ROOT / "artifacts" / "reference_models" / "inverse_tmvn_200k_2x")]

    subprocess.run(cmd, cwd=str(PACKAGE_ROOT), check=True)

    after = set(output_root.glob("calibration_*"))
    new_dirs = sorted(after - before, key=lambda p: p.name)
    if not new_dirs:
        slug = mode_output_slug(mode)
        new_dirs = sorted(output_root.glob(f"calibration_{slug}_*"), key=lambda p: p.name)
    if not new_dirs:
        raise RuntimeError(f"Could not find output directory for mode={mode}.")

    run_dir = new_dirs[-1]
    per_date = pd.read_csv(run_dir / "per_date_results.csv")
    summary_compact = json.loads((run_dir / "summary_compact.json").read_text(encoding="utf-8"))
    return WorkflowRun(mode=mode, run_dir=run_dir, per_date_results=per_date, summary_compact=summary_compact)


def final_rmse_series(df: pd.DataFrame) -> pd.Series:
    calib = pd.to_numeric(df.get("iv_error_calib_rmse"), errors="coerce")
    raw = pd.to_numeric(df.get("iv_error_pred_raw_rmse"), errors="coerce")
    final = calib.copy()
    final = final.where(np.isfinite(final), raw)
    return final.astype(float)


def build_selection_table(runs: list[WorkflowRun]) -> pd.DataFrame:
    merged: pd.DataFrame | None = None
    for run in runs:
        df = run.per_date_results[["Date"]].copy()
        df[f"rmse_{run.mode}"] = final_rmse_series(run.per_date_results)
        merged = df if merged is None else merged.merge(df, on="Date", how="outer")
    assert merged is not None
    rmse_cols = [col for col in merged.columns if col.startswith("rmse_")]
    merged["rmse_mean"] = merged[rmse_cols].mean(axis=1, skipna=True)
    merged["n_modes"] = merged[rmse_cols].notna().sum(axis=1)
    merged = merged.sort_values("rmse_mean").reset_index(drop=True)
    return merged


def build_workflow_summary(runs: list[WorkflowRun]) -> pd.DataFrame:
    rows = []
    for run in runs:
        compact = run.summary_compact
        surface = compact.get("iv_surface_fit_average_per_surface", {})
        calibrated = surface.get("calibrated", {})
        pred_raw = surface.get("pred_raw", {})
        timing = compact.get("timing", {})
        rows.append(
            {
                "mode": run.mode,
                "n_dates_success": compact.get("n_dates_success"),
                "surface_rmse_calibrated": calibrated.get("rmse"),
                "surface_rmse_pred_raw": pred_raw.get("rmse"),
                "surface_mae_calibrated": calibrated.get("mae"),
                "surface_r2_calibrated": calibrated.get("r2"),
                "calibration_total_seconds": timing.get("calibration_total_seconds"),
                "calibration_mean_seconds": timing.get("calibration_mean_seconds"),
                "total_time_seconds": timing.get("total_time_seconds"),
            }
        )
    df = pd.DataFrame(rows)
    if "surface_rmse_calibrated" in df.columns:
        df = df.sort_values("surface_rmse_calibrated", na_position="last").reset_index(drop=True)
    return df


def create_matlab_context(input_csv: Path, output_csv: Path):
    args = SimpleNamespace(
        matlab_dir=str(PACKAGE_ROOT / "matlab"),
        matlab_genpath=False,
        matlab_max_iters=MATLAB_MAX_ITERS,
    )

    class _Logger:
        def info(self, *args, **kwargs):
            return None
    logger = _Logger()

    ad_nn_m = cal_app.import_ad_nn_m()
    merged = cal_app.load_market_eval_data(SimpleNamespace(market_eval_input_csv=str(input_csv), market_eval_output_csv=str(output_csv)))
    merged = cal_app.filter_dates(merged, SimpleNamespace(start_date=None, end_date=None, limit=None))
    param2iv_bundle = cal_app.load_surrogate_bundle(
        str(PACKAGE_ROOT / "artifacts" / "reference_models" / "forward_lhs_200k_2x"),
        "param2iv",
        ad_nn_m,
    )
    iv2param_bundle = cal_app.load_surrogate_bundle(
        str(PACKAGE_ROOT / "artifacts" / "reference_models" / "inverse_tmvn_200k_2x"),
        "iv2param",
        ad_nn_m,
    )
    matlab_bundle, matlab_market, matlab_market_unsorted = cal_app.init_matlab_bundle(
        args,
        logger,
        ad_nn_m,
        merged,
        param2iv_bundle,
        iv2param_bundle,
    )
    return ad_nn_m, merged, matlab_bundle, matlab_market, matlab_market_unsorted


def repriced_surface_for_row(params: np.ndarray, row_idx: int, ad_nn_m, merged: pd.DataFrame, matlab_bundle, matlab_market_unsorted: np.ndarray) -> np.ndarray:
    S0, rd_vec, rf_vec = cal_app.extract_spot_rates_for_row(merged, row_idx, matlab_bundle.tau_arr)
    return cal_app.forward_matlab_surface(
        np.asarray(params, dtype=np.float64),
        matlab_bundle,
        ad_nn_m,
        matlab_market_unsorted[row_idx],
        S0,
        rd_vec,
        rf_vec,
    )


def build_overlay_plots(runs: list[WorkflowRun], input_csv: Path, output_csv: Path, destination: Path) -> dict[str, str]:
    ad_nn_m, merged, matlab_bundle, matlab_market, matlab_market_unsorted = create_matlab_context(input_csv, output_csv)
    destination.mkdir(parents=True, exist_ok=True)

    selection_table = build_selection_table(runs)
    candidate = selection_table[selection_table["n_modes"] >= 3].reset_index(drop=True)
    if candidate.empty:
        candidate = selection_table.copy()
    if candidate.empty:
        raise RuntimeError("No toy calibration rows were available for plotting.")

    positions = {
        "best": 0,
        "mid": len(candidate) // 2,
        "worst": len(candidate) - 1,
    }

    plot_selection: dict[str, str] = {}
    for tag, pos in positions.items():
        row = candidate.iloc[int(pos)]
        date_label = str(row["Date"])
        row_idx = int(np.where(merged["Date"].dt.strftime("%Y-%m-%d") == date_label)[0][0])
        market_flat = matlab_market[row_idx]

        overlays = []
        for run in runs:
            run_row = run.per_date_results.loc[run.per_date_results["Date"] == date_label]
            if run_row.empty:
                continue
            rr = run_row.iloc[0]
            params = np.asarray([rr.get(f"{name}_calib", np.nan) for name in cal_app.PARAM_NAMES], dtype=np.float64)
            if not np.isfinite(params).all():
                params = np.asarray([rr.get(f"{name}_pred_raw", np.nan) for name in cal_app.PARAM_NAMES], dtype=np.float64)
            if not np.isfinite(params).all():
                continue
            flat = repriced_surface_for_row(params, row_idx, ad_nn_m, merged, matlab_bundle, matlab_market_unsorted)
            rmse_value = rr.get("iv_error_calib_rmse", np.nan)
            if not np.isfinite(rmse_value):
                rmse_value = rr.get("iv_error_pred_raw_rmse", np.nan)
            label_base = STYLE_BY_MODE[run.mode]["label"]
            label = f"{label_base} (RMSE={format_rmse(float(rmse_value))})" if np.isfinite(rmse_value) else label_base
            overlays.append({"label": label, "style": STYLE_BY_MODE[run.mode]["style"], "flat": flat})

        title = f"Toy calibration {tag} example ({date_label})"
        cal_app.save_multi_surface_wireframe(
            ad_nn_m,
            matlab_bundle.tau_arr,
            matlab_bundle.delta_put_axis,
            market_flat,
            overlays,
            destination / f"surface_{tag}.png",
            title,
        )
        cal_app.save_multi_curves_panel(
            ad_nn_m,
            matlab_bundle.tau_arr,
            matlab_bundle.delta_put_axis,
            market_flat,
            overlays,
            destination / f"curves_{tag}.png",
            title,
            date_label,
        )
        plot_selection[tag] = date_label

    matlab_bundle.engine.quit()
    return plot_selection


def copy_run_outputs(runs: list[WorkflowRun], validation_root: Path) -> None:
    summaries_dir = validation_root / "workflow_summaries"
    summaries_dir.mkdir(parents=True, exist_ok=True)
    for run in runs:
        shutil.copy2(run.run_dir / "per_date_results.csv", summaries_dir / f"{run.mode}_per_date_results.csv")
        shutil.copy2(run.run_dir / "summary.json", summaries_dir / f"{run.mode}_summary.json")
        shutil.copy2(run.run_dir / "summary_compact.json", summaries_dir / f"{run.mode}_summary_compact.json")
        if (run.run_dir / "surface_fit_summary.json").exists():
            shutil.copy2(run.run_dir / "surface_fit_summary.json", summaries_dir / f"{run.mode}_surface_fit_summary.json")


def write_validation_readme(
    validation_root: Path,
    selection_table: pd.DataFrame,
    workflow_summary: pd.DataFrame,
    plot_selection: dict[str, str],
) -> None:
    ranking_lines = []
    for _, row in workflow_summary.iterrows():
        rmse = row.get("surface_rmse_calibrated")
        ranking_lines.append(f"- {row['mode']}: calibrated surface RMSE = {format_rmse(rmse) if pd.notna(rmse) else 'n/a'}")
    readme = f"""# Toy Calibration Validation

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
- best: {plot_selection.get('best', 'n/a')}
- mid: {plot_selection.get('mid', 'n/a')}
- worst: {plot_selection.get('worst', 'n/a')}

Workflow ranking on this toy panel:
{chr(10).join(ranking_lines)}
"""
    (validation_root / "README.md").write_text(readme, encoding="utf-8")
    selection_table.to_csv(validation_root / "selection_summary.csv", index=False)
    workflow_summary.to_csv(validation_root / "workflow_summary.csv", index=False)
    (validation_root / "workflow_summary.json").write_text(
        workflow_summary.to_json(orient="records", indent=2),
        encoding="utf-8",
    )
    (validation_root / "selection_manifest.json").write_text(json.dumps(plot_selection, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output_root", type=Path, default=PACKAGE_ROOT / "runs" / "toy_validation")
    parser.add_argument("--limit", type=int, default=TOY_ROWS)
    parser.add_argument("--skip_plots", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.limit <= TOY_ROWS:
        parser.error(f"--limit must lie between 1 and {TOY_ROWS}.")
    validation_root = args.output_root.expanduser().resolve()
    if validation_root.exists() and any(validation_root.iterdir()):
        raise FileExistsError("Validation output is non-empty; choose a new --output_root. Existing examples are never removed.")
    validation_root.mkdir(parents=True, exist_ok=True)
    input_csv, output_csv = build_toy_market_eval_csvs(validation_root / "input", args.limit)
    raw_root = validation_root / "workflow_runs"
    raw_root.mkdir(parents=True, exist_ok=True)

    runs = [run_one_mode(mode, input_csv, output_csv, raw_root) for mode in MODES]
    selection_table = build_selection_table(runs)
    workflow_summary = build_workflow_summary(runs)
    copy_run_outputs(runs, validation_root)
    plot_selection = {} if args.skip_plots else build_overlay_plots(runs, input_csv, output_csv, validation_root / "plots")
    write_validation_readme(validation_root, selection_table, workflow_summary, plot_selection)

    print("Toy calibration validation saved under:")
    print(validation_root)


if __name__ == "__main__":
    main()
