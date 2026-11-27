#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Standalone market-evaluation calibration driver for the packaged Heston surrogate runs.

The implementation mirrors the current working calibration script while loading
its training-side helpers from this package layout.

Five canonical modes are supported:
  1) surrogate_no             : param2iv surrogate + numerical optimization
  2) matlab_no                : MATLAB Heston IV surface + numerical benchmark
  3) direct_iv2param          : direct iv2param prediction
  4) iv2_seed_surrogate_no    : iv2param seed, then param2iv surrogate + numerical optimization
  5) iv2_seed_no              : iv2param seed, then MATLAB Heston + numerical optimization

The calibration world matches the log-forward setup from the MATLAB benchmark:
  - S0 = 1
  - rd = 0
  - rf = 0

The market-factor columns from the market-evaluation input CSV are still loaded for traceability,
but they are intentionally not passed into the calibration objective.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import re
import sys
import tempfile
import time
import traceback
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from scipy.optimize import OptimizeResult, curve_fit, least_squares, minimize


PACKAGE_ROOT = Path(__file__).resolve().parents[3]
PARAM_NAMES = ["kappa", "vbar", "sigma", "rho", "v0"]
CANONICAL_MODES = [
    "surrogate_no",
    "matlab_no",
    "direct_iv2param",
    "iv2_seed_surrogate_no",
    "iv2_seed_no",
]
MODE_ALIASES = {}
MODES = CANONICAL_MODES
DEFAULT_INPUT_CSV = ""
DEFAULT_OUTPUT_CSV = ""
DEFAULT_OUTPUT_ROOT = str((PACKAGE_ROOT / "runs").resolve())
DEFAULT_MATLAB_DIR = str((PACKAGE_ROOT / "matlab").resolve())
PENALTY_VALUE = 10.0
LATENT_SEED_EPS = 1e-4
BATCH_MATLAB_FUNCTION = "Heston_Calibration_LogFwdPrice_BatchMarketEval"
IV_ERROR_METRICS = ["count", "mse", "rmse", "mae", "mape", "r2", "median_abs", "max_abs", "bias"]
IV_IMPROVEMENT_METRICS = [
    "rmse_drop",
    "mae_drop",
    "mape_drop",
    "r2_gain",
    "median_abs_drop",
    "max_abs_drop",
    "bias_change",
    "rmse_drop_pct",
    "mae_drop_pct",
    "mape_drop_pct",
]
PLOT_LABEL_MARKET = "Market"
PLOT_LABEL_NUMERICAL = "Numerical calibration (SQP)"
PLOT_LABEL_NUMERICAL_SEEDED = "Inverse-seeded numerical calibration (SQP)"
PLOT_LABEL_SURROGATE = "Surrogate calibration (SQP)"
PLOT_LABEL_SURROGATE_SEEDED = "Inverse-seeded surrogate calibration (SQP)"
PLOT_LABEL_DIRECT = "Direct inverse prediction"
PLOT_LABEL_DIRECT_RESCUE = "Direct inverse rescue (LM)"
LAMBDA2_REG = 1e-5
SQP_CONSTRAINT_TOL = 1e-7
SQP_OPTIMALITY_TOL = 1e-6
SQP_STEP_TOL = 1e-8
SQP_MAXITER = 2000
SQP_MAXFUN = 40000
SQP_FTOL = 1e-8
SQP_EPS = 1e-5
EPS_MOMENT = 0.0  # Additional parameter guard; not a Heston moment-explosion test.
SURROGATE_FIRSTPASS_OBJECTIVE_MAX = 1.0e-2
SURROGATE_MATLAB_IV_MAX = 1.0
SURROGATE_MATLAB_IV_MIN = 0.0
SURROGATE_MATLAB_ABS_ERROR_EXPLODE = 0.50
SURROGATE_MATLAB_BAD_QUOTE_FRAC_MAX = 0.20
SURROGATE_RESCUE_ACCEPT_RMSE_MAX = 0.05
SURROGATE_RESCUE_ACCEPT_MAX_ABS = 0.50
SURROGATE_SHAPE_MAX_ABS_PER_TAU = 0.025
SURROGATE_SHAPE_RMSE_PER_TAU = 0.015
SURROGATE_SHAPE_MIN_IV_DROP = 0.015
SURROGATE_SHAPE_MAX_ADJUMP_ABS = 0.020
SURROGATE_SHAPE_ADJUMP_RATIO = 3.0
SURROGATE_SHAPE_CURVATURE_RATIO = 4.0
SURROGATE_SHAPE_LOCAL_DIP_ABS = 0.006
SURROGATE_SHAPE_LOCAL_DIP_RATIO = 3.0
SURROGATE_RESCUE_TRUST_RADII = np.asarray([0.30, 0.004, 0.08, 0.08, 0.003], dtype=np.float64)
SURROGATE_RESCUE_KAPPA_FLOOR = 0.25
SURROGATE_RESCUE_PRIOR_WEIGHT = 0.05
DIRECT_IV_RESCUE_MAX_CANDIDATES = 3
SWITCH_DATE_2025 = pd.Timestamp("2025-04-10")
PATH_LIKE_CONFIG_KEYS = {
    "cwd",
    "run_dir",
    "output_root",
    "market_eval_input_csv",
    "market_eval_output_csv",
    "param2iv_run_dir",
    "iv2param_run_dir",
    "matlab_dir",
    "python_executable",
    "dir",
    "model_path",
    "meta_path",
    "market_panel_file",
    "seed_file",
    "core_results_file",
    "diagnostics_file",
}


@dataclass
class SurrogateBundle:
    run_dir: Path
    mapping: str
    model_path: Path
    meta_path: Path
    model: Any
    feature_cols_train: list[str]
    output_cols_train: list[str]
    x_norm: Any | None
    y_norm: Any | None
    meta: dict[str, Any]


@dataclass
class MatlabBundle:
    engine: Any
    tau_arr: np.ndarray
    delta_row_for_matlab: np.ndarray
    delta_put_axis: np.ndarray
    max_iters: int
    source_cols: list[str]
    eval_col_names: list[str]


@dataclass
class EvalSelection:
    requested_tokens: list[str]
    tau_arr_full: np.ndarray
    tau_arr_selected: np.ndarray
    delta_put_axis: np.ndarray
    col_indices: np.ndarray
    col_names: list[str]


@dataclass
class RunContext:
    ad_nn_m: Any
    args: argparse.Namespace
    logger: logging.Logger
    run_dir: Path
    plots_dir: Path
    merged: pd.DataFrame
    true_params: np.ndarray
    dates: np.ndarray
    param2iv_bundle: SurrogateBundle | None
    iv2param_bundle: SurrogateBundle | None
    param2iv_market: np.ndarray | None
    iv2param_market: np.ndarray | None
    matlab_market: np.ndarray | None
    matlab_market_unsorted: np.ndarray | None
    matlab_bundle: MatlabBundle | None
    eval_selection: EvalSelection
    eval_year: int


def canonicalize_mode(mode: str) -> str:
    mode_clean = str(mode).strip()
    return MODE_ALIASES.get(mode_clean, mode_clean)


def mode_output_slug(mode: str) -> str:
    canonical_mode = canonicalize_mode(mode)
    mapping = {
        "surrogate_no": "surrogate",
        "matlab_no": "numerical",
        "direct_iv2param": "direct_inverse",
        "iv2_seed_surrogate_no": "inverse_seeded_surrogate",
        "iv2_seed_no": "inverse_seeded_numerical",
    }
    if canonical_mode not in mapping:
        raise ValueError(f"Unsupported canonical mode: {canonical_mode}")
    return mapping[canonical_mode]


def sanitize_tag(raw: str, max_len: int = 56) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "-", str(raw).strip()).strip("-_")
    if not cleaned:
        cleaned = "na"
    if len(cleaned) <= max_len:
        return cleaned
    return cleaned[:max_len]


def dataset_output_slug(path_value: str) -> str:
    stem = Path(path_value).stem
    for prefix in ("market_eval_input_", "market_eval_output_", "input_", "output_"):
        if stem.startswith(prefix):
            stem = stem[len(prefix):]
            break
    return sanitize_tag(stem, max_len=48)


def display_path(path_value: str | Path) -> str:
    text = str(path_value)
    if not text:
        return text

    candidate = Path(text).expanduser()
    try:
        resolved = candidate.resolve(strict=False)
    except Exception:
        resolved = candidate

    try:
        rel = resolved.relative_to(PACKAGE_ROOT.resolve())
        rel_text = rel.as_posix()
        return rel_text if rel_text else "."
    except Exception:
        pass

    if candidate.is_absolute():
        return candidate.name or text
    return candidate.as_posix()


def sanitize_logged_text(text: str) -> str:
    cleaned = str(text)
    package_root_text = str(PACKAGE_ROOT.resolve())
    cleaned = cleaned.replace(package_root_text + os.sep, "")
    cleaned = cleaned.replace(package_root_text, ".")
    return cleaned


def sanitize_config_value(value: Any, key: str | None = None) -> Any:
    if isinstance(value, dict):
        return {sub_key: sanitize_config_value(sub_value, sub_key) for sub_key, sub_value in value.items()}
    if isinstance(value, list):
        return [sanitize_config_value(item, key) for item in value]
    if isinstance(value, tuple):
        return [sanitize_config_value(item, key) for item in value]
    if isinstance(value, Path):
        return display_path(value)
    if isinstance(value, str) and key in PATH_LIKE_CONFIG_KEYS:
        if key == "python_executable":
            return Path(value).name or value
        return display_path(value)
    return value


def matlab_quote(value: str) -> str:
    return str(value).replace("'", "''")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Calibrate Heston parameters on a market-evaluation panel using the packaged surrogate utilities."
    )
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--market_eval_input_csv", default=DEFAULT_INPUT_CSV)
    parser.add_argument("--market_eval_output_csv", default=DEFAULT_OUTPUT_CSV)
    parser.add_argument("--param2iv_run_dir", default=None)
    parser.add_argument("--iv2param_run_dir", default=None)
    parser.add_argument("--matlab_dir", default=DEFAULT_MATLAB_DIR)
    parser.add_argument("--matlab_genpath", action="store_true")
    parser.add_argument("--matlab_max_iters", type=int, default=50)
    parser.add_argument("--start_date", default=None)
    parser.add_argument("--end_date", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--solver_verbose", type=int, choices=[0, 1, 2], default=0)
    parser.add_argument("--output_root", default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--ftol", type=float, default=1e-8)
    parser.add_argument("--gtol", type=float, default=1e-8)
    parser.add_argument("--xtol", type=float, default=1e-12)
    parser.add_argument("--max_nfev", type=int, default=10000)
    parser.add_argument(
        "--unsafe_rescue_max_attempts",
        type=int,
        default=0,
        help="Maximum number of additional full-surface rescue reruns after an unsafe "
             "surrogate calibration. Rescue time and function evaluations are recorded "
             "separately from the main calibration timing. Use 0 to disable.",
    )
    parser.add_argument(
        "--rho_upper",
        type=float,
        default=0.99,
        help="Upper bound for rho in the daily calibration box. "
             "The default 0.99 is shared across years; -0.01 reproduces the original 2024 search bound.",
    )
    parser.add_argument("--v0_lower_factor", type=float, default=0.5,
                        help="Lower v0 bound as a multiple of min(market IV squared); use 1 for historical paper runs.")
    parser.add_argument("--parameter_guard_margin", type=float, default=0.0,
                        help="Margin in kappa-rho*sigma >= margin; historical paper runs used 1e-10.")
    parser.add_argument(
        "--cold_start_each_date",
        action="store_true",
        help="For exact MATLAB modes, initialise every date independently instead of "
             "rolling the preceding calibrated parameters. Numerical mode uses the "
             "deterministic moment-matched seed; inverse-seeded mode uses that date's "
             "inverse prediction. Existing rolling behaviour remains the default.",
    )
    parser.add_argument(
        "--eval_maturities",
        default="",
        help="Comma-separated maturity filter for evaluation/reporting/plots only. "
             "Accepts exact tau values or labels like 1M,6M,1Y,1.5Y,5Y.",
    )
    args = parser.parse_args()
    if not np.isfinite(args.parameter_guard_margin) or args.parameter_guard_margin < 0:
        parser.error("--parameter_guard_margin must be finite and non-negative.")
    args.mode = canonicalize_mode(str(args.mode))
    return args


def ensure_mode_requirements(args: argparse.Namespace) -> None:
    if args.mode in {"surrogate_no", "iv2_seed_surrogate_no"} and not args.param2iv_run_dir:
        raise ValueError("--param2iv_run_dir is required for surrogate numerical-optimization modes.")
    if args.mode in {"direct_iv2param", "iv2_seed_surrogate_no", "iv2_seed_no"} and not args.iv2param_run_dir:
        raise ValueError("--iv2param_run_dir is required for iv2param-based modes.")


def setup_logging(run_dir: Path) -> logging.Logger:
    logger = logging.getLogger("ad_nn_calibration")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False

    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    file_handler = logging.FileHandler(run_dir / "run.log", encoding="utf-8")
    file_handler.setFormatter(formatter)
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    return logger


def json_default(value: Any) -> Any:
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (datetime, pd.Timestamp)):
        return value.isoformat()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def import_ad_nn_m() -> Any:
    # The packaged training app imports matplotlib during module import.
    # Point MPLCONFIGDIR at a writable temp location first so startup stays
    # stable in sandboxed or locked-down environments.
    mpl_dir = Path(tempfile.gettempdir()) / "ad_nn_calibration_mplconfig"
    mpl_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(mpl_dir))
    try:
        from . import train_surrogate as module
    except Exception as exc:  # pragma: no cover - startup failure path
        raise RuntimeError(
            "Failed to import the packaged training application. "
            "Run this command with the package installed or from the "
            "heston-fx-nn-benchmark project root."
        ) from exc
    return module


def create_run_dir(args: argparse.Namespace) -> tuple[Path, Path]:
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    workflow_tag = mode_output_slug(args.mode)
    data_tag = dataset_output_slug(args.market_eval_input_csv)
    run_name = f"calibration_{workflow_tag}_{data_tag}_{timestamp}"
    run_dir = Path(args.output_root).expanduser().resolve() / run_name
    plots_dir = run_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    return run_dir, plots_dir


def load_market_eval_data(args: argparse.Namespace) -> pd.DataFrame:
    input_path = Path(args.market_eval_input_csv).expanduser().resolve()
    output_path = Path(args.market_eval_output_csv).expanduser().resolve()
    if not input_path.exists():
        raise FileNotFoundError(f"market-evaluation input CSV not found: {input_path}")
    if not output_path.exists():
        raise FileNotFoundError(f"market-evaluation output CSV not found: {output_path}")

    df_in = pd.read_csv(input_path)
    df_out = pd.read_csv(output_path)

    if "Date" not in df_in.columns or "Date" not in df_out.columns:
        raise ValueError("Both market-evaluation CSVs must contain a Date column.")

    merged = pd.merge(df_in, df_out, on="Date", how="inner")
    if merged.empty:
        raise ValueError("Inner join on Date produced zero rows.")

    merged["Date"] = pd.to_datetime(merged["Date"], format="%Y-%m-%d")
    merged = merged.sort_values("Date").reset_index(drop=True)
    return merged


def filter_dates(merged: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    out = merged.copy()
    if args.start_date:
        start = pd.to_datetime(args.start_date)
        out = out[out["Date"] >= start]
    if args.end_date:
        end = pd.to_datetime(args.end_date)
        out = out[out["Date"] <= end]
    out = out.sort_values("Date").reset_index(drop=True)
    if args.limit is not None:
        out = out.head(args.limit).reset_index(drop=True)
    if out.empty:
        raise ValueError("No market-evaluation rows remain after applying date filters and limit.")
    return out


def infer_year_from_filename(path_value: str | None) -> int | None:
    if not path_value:
        return None
    basename = Path(path_value).name
    matches = re.findall(r"(?<!\d)(20\d{2})(?!\d)", basename)
    if not matches:
        return None
    years = {int(match) for match in matches}
    if len(years) == 1:
        return next(iter(years))
    return None


def infer_eval_year(args: argparse.Namespace, merged: pd.DataFrame) -> int:
    filename_years = {
        year
        for year in (
            infer_year_from_filename(args.market_eval_input_csv),
            infer_year_from_filename(args.market_eval_output_csv),
        )
        if year is not None
    }
    if len(filename_years) == 1:
        return next(iter(filename_years))

    date_years = sorted({int(year) for year in merged["Date"].dt.year.unique()})
    if len(date_years) == 1:
        return int(date_years[0])

    raise ValueError(
        "Could not infer a single evaluation year from the input filenames or Date column. "
        f"Filename years={sorted(filename_years)} Date years={date_years}"
    )


def build_eval_groups(eval_year: int, dates: pd.Series) -> list[tuple[str, str, np.ndarray]]:
    date_series = pd.to_datetime(dates)
    all_mask = np.ones(len(date_series), dtype=bool)
    if int(eval_year) == 2025:
        pre_switch_mask = (date_series < SWITCH_DATE_2025).to_numpy(dtype=bool)
        post_switch_mask = (date_series >= SWITCH_DATE_2025).to_numpy(dtype=bool)
        return [
            ("overall", "2025 overall", all_mask),
            ("pre_switch", "2025 pre-switch", pre_switch_mask),
            ("post_switch", "2025 post-switch", post_switch_mask),
        ]
    return [("overall", f"{int(eval_year)} overall", all_mask)]


def baseline_plot_label(eval_year: int) -> str:
    return f"{int(eval_year)} baseline"


def load_surrogate_bundle(
    run_dir: str,
    expected_mapping: str,
    ad_nn_m: Any,
) -> SurrogateBundle:
    # A public run directory is self-contained: the checkpoint plus
    # model_meta.json are enough to rebuild the surrogate exactly for
    # evaluation and calibration.
    root = Path(run_dir).expanduser().resolve()
    model_path = root / "models" / "DNN.pth"
    meta_path = root / "models" / "model_meta.json"
    if not model_path.exists():
        raise FileNotFoundError(f"Missing model checkpoint: {model_path}")
    if not meta_path.exists():
        raise FileNotFoundError(f"Missing model metadata: {meta_path}")

    with meta_path.open("r", encoding="utf-8") as handle:
        meta = json.load(handle)

    mapping = str(meta.get("mapping", "")).strip().lower()
    if mapping != expected_mapping:
        raise ValueError(f"Run {root} has mapping={mapping}, expected {expected_mapping}.")

    input_dim = int(meta["input_dim"])
    output_dim = int(meta["output_dim"])
    best_cfg = meta.get("best_config", {}) or {}

    model = ad_nn_m.HestonIVANN(
        input_dim=input_dim,
        hidden_dim=int(best_cfg.get("hidden_dim", 384)),
        num_layers=int(best_cfg.get("num_layers", 5)),
        output_dim=output_dim,
        dropout_rate=float(best_cfg.get("dropout_rate", 0.0)),
        expansion=4,
    )
    state = torch.load(str(model_path), map_location="cpu")
    model.load_state_dict(state, strict=True)
    if mapping == "param2iv":
        # The direct surrogate-calibration modes finite-difference through the
        # network during optimization. Double precision keeps those small
        # perturbations visible to the local optimizer.
        model = model.double()
    model.eval()

    norm_meta = meta.get("normalization", {}) or {}
    norm_type = str(norm_meta.get("type", "none")).lower()
    x_norm = None
    y_norm = None
    if norm_type == "zscore":
        x_norm = ad_nn_m.ZScoreNormalizer(
            np.asarray(norm_meta["x_mean"], dtype=np.float32),
            np.asarray(norm_meta["x_std"], dtype=np.float32),
        )
        y_norm = ad_nn_m.ZScoreNormalizer(
            np.asarray(norm_meta["y_mean"], dtype=np.float32),
            np.asarray(norm_meta["y_std"], dtype=np.float32),
        )

    return SurrogateBundle(
        run_dir=root,
        mapping=mapping,
        model_path=model_path,
        meta_path=meta_path,
        model=model,
        feature_cols_train=list(meta.get("feature_cols_train", [])),
        output_cols_train=list(meta.get("output_cols_train", [])),
        x_norm=x_norm,
        y_norm=y_norm,
        meta=meta,
    )


def align_iv_surface_to_model_grid(
    merged: pd.DataFrame,
    train_iv_cols: list[str],
    ad_nn_m: Any,
) -> np.ndarray:
    if not train_iv_cols:
        raise ValueError("Training IV grid is empty.")

    market_eval_iv_cols = [col for col in merged.columns if isinstance(col, str) and col.startswith("IV_tau_")]
    if not market_eval_iv_cols:
        raise ValueError("No IV_tau_* columns found in merged market-evaluation data.")

    # Match by parsed (tau, delta) keys rather than by raw CSV order so a
    # The rebuilt market-evaluation file can still be aligned to the trained surrogate grid.
    market_eval_map = ad_nn_m._build_iv_key_map(market_eval_iv_cols, ndigits=12)
    aligned_cols: list[str] = []
    for train_col in train_iv_cols:
        key = ad_nn_m._parse_iv_name_to_key(train_col, ndigits=12)
        if key is None:
            raise ValueError(f"Could not parse training IV column: {train_col}")
        if key not in market_eval_map:
            raise ValueError(f"Market-evaluation data is missing IV column matching {train_col}")
        aligned_cols.append(market_eval_map[key])

    values = merged[aligned_cols].to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("Aligned market-evaluation IV grid contains NaN/Inf.")
    return values


def extract_rectangular_grid(cols: list[str], ad_nn_m: Any) -> tuple[np.ndarray, np.ndarray]:
    keys: list[tuple[float, float]] = []
    for col in cols:
        key = ad_nn_m._parse_iv_name_to_key(col, ndigits=12)
        if key is None:
            raise ValueError(f"Could not parse IV column: {col}")
        keys.append((float(key[0]), float(key[1])))

    if not keys:
        raise ValueError("No IV columns were provided for grid extraction.")

    first_tau = keys[0][0]
    delta_list: list[float] = []
    for tau, delta in keys:
        if tau != first_tau:
            break
        delta_list.append(delta)
    if not delta_list:
        raise ValueError("Could not infer delta ordering from IV columns.")

    block = len(delta_list)
    if len(keys) % block != 0:
        raise ValueError("IV grid is not rectangular.")

    tau_list: list[float] = []
    for start in range(0, len(keys), block):
        chunk = keys[start : start + block]
        tau_here = chunk[0][0]
        if any(tau != tau_here for tau, _ in chunk):
            raise ValueError("IV columns are not grouped by tau.")
        if [delta for _, delta in chunk] != delta_list:
            raise ValueError("IV columns do not share a consistent delta ordering across tau.")
        tau_list.append(tau_here)

    return np.asarray(tau_list, dtype=float), np.asarray(delta_list, dtype=float)


def mixed_delta_to_put_magnitude(delta: float) -> float:
    return -delta if delta < 0.0 else (1.0 - delta)


def build_matlab_market_from_cols(
    merged: pd.DataFrame,
    cols: list[str],
    ad_nn_m: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str], np.ndarray]:
    raw = align_iv_surface_to_model_grid(merged, cols, ad_nn_m)
    tau_arr, delta_row = extract_rectangular_grid(cols, ad_nn_m)
    n_tau = tau_arr.shape[0]
    n_delta = delta_row.shape[0]
    cube = raw.reshape(raw.shape[0], n_tau, n_delta)

    delta_put_unsorted = np.asarray([mixed_delta_to_put_magnitude(val) for val in delta_row], dtype=float)
    col_order = np.argsort(delta_put_unsorted)
    delta_put_axis = np.sort(delta_put_unsorted)
    sorted_flat = cube[:, :, col_order].reshape(raw.shape[0], -1)
    eval_col_names = [
        f"IV_tau_{float(tau):.12g}_putdelta_{float(delta_put):.12g}"
        for tau in tau_arr
        for delta_put in delta_put_axis
    ]
    return sorted_flat, tau_arr, delta_row, delta_put_axis, eval_col_names, raw


def tau_to_label(tau: float) -> str:
    tau = float(tau)
    months = tau * 12.0
    if abs(months - round(months)) < 1e-8 and months >= (1.0 - 1e-8) and months < (12.0 - 1e-8):
        return f"{int(round(months))}M"
    if abs(tau - round(tau)) < 1e-8:
        return f"{int(round(tau))}Y"
    return f"{tau:.12g}Y"


def parse_eval_maturity_value(token: str) -> float:
    text = token.strip()
    if not text:
        raise ValueError("Empty evaluation maturity token.")

    text_upper = text.upper()
    if text_upper.endswith("M"):
        months = float(text_upper[:-1])
        if months <= 0.0:
            raise ValueError(f"Evaluation maturity must be positive, got {token!r}.")
        return months / 12.0

    if text_upper.endswith("Y"):
        years = float(text_upper[:-1])
        if years <= 0.0:
            raise ValueError(f"Evaluation maturity must be positive, got {token!r}.")
        return years

    value = float(text)
    if value <= 0.0:
        raise ValueError(f"Evaluation maturity must be positive, got {token!r}.")
    return value


def build_eval_selection(raw_value: str, matlab_bundle: MatlabBundle) -> EvalSelection:
    tau_arr_full = np.asarray(matlab_bundle.tau_arr, dtype=np.float64).reshape(-1)
    delta_put_axis = np.asarray(matlab_bundle.delta_put_axis, dtype=np.float64).reshape(-1)
    requested_tokens = [token.strip() for token in str(raw_value or "").split(",") if token.strip()]

    if not requested_tokens:
        selected_tau_arr = tau_arr_full.copy()
    else:
        matched_indices: set[int] = set()
        available = ", ".join(f"{tau_to_label(tau)} ({tau:.12g})" for tau in tau_arr_full)
        for token in requested_tokens:
            requested_tau = parse_eval_maturity_value(token)
            idx = np.where(np.isclose(tau_arr_full, requested_tau, atol=1e-10, rtol=0.0))[0]
            if idx.size == 0:
                raise ValueError(
                    f"--eval_maturities token {token!r} does not match the fixed market-evaluation tau grid. "
                    f"Available maturities: {available}"
                )
            matched_indices.update(int(i) for i in idx.tolist())

        ordered = [idx for idx in range(len(tau_arr_full)) if idx in matched_indices]
        selected_tau_arr = tau_arr_full[np.asarray(ordered, dtype=int)]

    n_delta = int(delta_put_axis.size)
    tau_mask = np.isin(np.round(tau_arr_full, 12), np.round(selected_tau_arr, 12))
    tau_indices = np.flatnonzero(tau_mask)
    col_indices = np.asarray(
        [tau_idx * n_delta + delta_idx for tau_idx in tau_indices for delta_idx in range(n_delta)],
        dtype=int,
    )
    col_names = [matlab_bundle.eval_col_names[idx] for idx in col_indices.tolist()]

    return EvalSelection(
        requested_tokens=requested_tokens,
        tau_arr_full=tau_arr_full,
        tau_arr_selected=selected_tau_arr,
        delta_put_axis=delta_put_axis,
        col_indices=col_indices,
        col_names=col_names,
    )


def apply_eval_selection_to_flat(values: np.ndarray, eval_selection: EvalSelection) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    expected = int(eval_selection.tau_arr_full.size * eval_selection.delta_put_axis.size)
    if arr.size != expected:
        raise ValueError(f"Expected {expected} IV values on the full evaluation grid, got {arr.size}.")
    return arr[eval_selection.col_indices].astype(np.float64, copy=False)


def build_eval_selection_payload(eval_selection: EvalSelection) -> dict[str, Any]:
    full_quote_count = int(eval_selection.tau_arr_full.size * eval_selection.delta_put_axis.size)
    return {
        "requested_tokens": list(eval_selection.requested_tokens),
        "resolved_tau": eval_selection.tau_arr_selected.tolist(),
        "resolved_labels": [tau_to_label(tau) for tau in eval_selection.tau_arr_selected],
        "full_tau": eval_selection.tau_arr_full.tolist(),
        "full_labels": [tau_to_label(tau) for tau in eval_selection.tau_arr_full],
        "delta_put_axis": eval_selection.delta_put_axis.tolist(),
        "full_quote_count": full_quote_count,
        "selected_quote_count": int(eval_selection.col_indices.size),
    }


def params_array_to_named_dict(params: np.ndarray) -> dict[str, float]:
    return {name: float(params[idx]) for idx, name in enumerate(PARAM_NAMES)}


def map_params_to_model_order(params: np.ndarray, target_order: list[str]) -> np.ndarray:
    named = params_array_to_named_dict(params)
    return np.asarray([named[name] for name in target_order], dtype=np.float32)


def map_model_output_to_param_order(values: np.ndarray, source_order: list[str]) -> np.ndarray:
    named = {name: float(values[idx]) for idx, name in enumerate(source_order)}
    return np.asarray([named[name] for name in PARAM_NAMES], dtype=np.float64)


def forward_param2iv(params: np.ndarray, bundle: SurrogateBundle) -> np.ndarray:
    x = map_params_to_model_order(params, bundle.feature_cols_train)[None, :]
    if bundle.x_norm is not None:
        x = bundle.x_norm.forward_np(x)
    model_param = next(bundle.model.parameters(), None)
    torch_dtype = model_param.dtype if model_param is not None else torch.float32
    x = x.astype(np.float64 if torch_dtype == torch.float64 else np.float32, copy=False)
    with torch.no_grad():
        pred = bundle.model(torch.from_numpy(x).to(dtype=torch_dtype)).detach().cpu().numpy()
    if bundle.y_norm is not None:
        pred = bundle.y_norm.inverse_np(pred.astype(np.float64 if torch_dtype == torch.float64 else np.float32))
    return np.asarray(pred[0], dtype=np.float64)


def forward_iv2param(iv_values: np.ndarray, bundle: SurrogateBundle) -> np.ndarray:
    x = np.asarray(iv_values, dtype=np.float32).reshape(1, -1)
    if bundle.x_norm is not None:
        x = bundle.x_norm.forward_np(x)
    model_param = next(bundle.model.parameters(), None)
    torch_dtype = model_param.dtype if model_param is not None else torch.float32
    x = x.astype(np.float64 if torch_dtype == torch.float64 else np.float32, copy=False)
    with torch.no_grad():
        pred = bundle.model(torch.from_numpy(x).to(dtype=torch_dtype)).detach().cpu().numpy()
    if bundle.y_norm is not None:
        pred = bundle.y_norm.inverse_np(pred.astype(np.float64 if torch_dtype == torch.float64 else np.float32))
    return map_model_output_to_param_order(pred[0], bundle.output_cols_train)


def forward_matlab_surface(
    params: np.ndarray,
    matlab_bundle: MatlabBundle,
    ad_nn_m: Any,
    market_iv_unsorted: np.ndarray,
    S0: float,
    rd_vec: np.ndarray,
    rf_vec: np.ndarray,
) -> np.ndarray:
    market_vol = np.asarray(market_iv_unsorted, dtype=np.float64).reshape(
        len(matlab_bundle.tau_arr),
        len(matlab_bundle.delta_row_for_matlab),
    )
    tau_out, delta_put_out, iv_out = ad_nn_m.heston_iv_surface_matlab(
        eng=matlab_bundle.engine,
        p5=np.asarray(params, dtype=float),
        tau=matlab_bundle.tau_arr,
        delta=matlab_bundle.delta_row_for_matlab,
        S0=float(S0),
        rd_vec=np.asarray(rd_vec, dtype=float),
        rf_vec=np.asarray(rf_vec, dtype=float),
        market_vol=market_vol,
        mode="MarketVol",
        max_iters=int(matlab_bundle.max_iters),
    )
    aligned = ad_nn_m.align_heston_surface_to_axis(
        tau_target=matlab_bundle.tau_arr,
        delta_put_target=matlab_bundle.delta_put_axis,
        tau_out=tau_out,
        delta_put_out=delta_put_out,
        iv_out=iv_out,
        ndigits=6,
        allow_interp=True,
        debug=False,
        tag="calibration",
    )
    return aligned.reshape(-1).astype(np.float64)


def extract_spot_rates_for_row(
    merged: pd.DataFrame,
    row_idx: int,
    tau_arr: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray]:
    if "SpotRate" not in merged.columns:
        raise ValueError("Merged market-evaluation data must contain SpotRate for MarketVol repricing.")

    tau_arr = np.asarray(tau_arr, dtype=float).reshape(-1)
    rate_pattern = re.compile(
        r"^(DomesticRate|DomesticInterestRate|ForeignRate|ForeignInterestRate)_tau_([0-9.\-eE]+)$"
    )
    rate_maps: dict[str, dict[float, str]] = {"domestic": {}, "foreign": {}}
    for col in merged.columns:
        match = rate_pattern.match(str(col))
        if match is None:
            continue
        side = "domestic" if match.group(1).startswith("Domestic") else "foreign"
        rate_maps[side][round(float(match.group(2)), 12)] = str(col)

    domestic_cols: list[str] = []
    foreign_cols: list[str] = []
    for tau in tau_arr:
        key = round(float(tau), 12)
        if key not in rate_maps["domestic"] or key not in rate_maps["foreign"]:
            raise ValueError(f"Missing domestic/foreign rate column for tau={tau:.12g}.")
        domestic_cols.append(rate_maps["domestic"][key])
        foreign_cols.append(rate_maps["foreign"][key])

    row = merged.iloc[int(row_idx)]
    S0 = float(row["SpotRate"])
    rd_vec = row[domestic_cols].to_numpy(dtype=np.float64)
    rf_vec = row[foreign_cols].to_numpy(dtype=np.float64)
    if not (np.isfinite(S0) and np.isfinite(rd_vec).all() and np.isfinite(rf_vec).all()):
        raise ValueError(f"Non-finite SpotRate/rate curve detected for row {row_idx}.")
    return S0, rd_vec, rf_vec


def build_daily_bounds(iv_flat: np.ndarray, rho_upper: float = 0.99,
                       v0_lower_factor: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    iv = np.asarray(iv_flat, dtype=np.float64)
    if iv.size == 0 or not np.isfinite(iv).all() or np.any(iv <= 0):
        raise ValueError("Market IVs must be finite and positive.")
    if not np.isfinite(rho_upper) or not -0.99 < rho_upper <= 0.99:
        raise ValueError("rho_upper must be greater than -0.99 and at most 0.99.")
    if not np.isfinite(v0_lower_factor) or not 0 < v0_lower_factor < 2:
        raise ValueError("v0_lower_factor must lie strictly between 0 and 2.")
    iv_sq = np.square(iv)
    iv_min = float(np.min(iv_sq))
    iv_max = float(np.max(iv_sq))

    lower = np.asarray([1e-4, 0.5 * iv_min, 0.005, -0.99, v0_lower_factor * iv_min], dtype=np.float64)
    upper = np.asarray([10.0, 2.0 * iv_max, 1.5, float(rho_upper), 2.0 * iv_max], dtype=np.float64)
    return lower, upper


def clip_params_to_bounds(params: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
    return np.minimum(np.maximum(np.asarray(params, dtype=np.float64), lower), upper)


def sigmoid(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    out = np.empty_like(values)
    pos = values >= 0.0
    out[pos] = 1.0 / (1.0 + np.exp(-values[pos]))
    exp_values = np.exp(values[~pos])
    out[~pos] = exp_values / (1.0 + exp_values)
    return out


def latent_to_params(latent: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
    width = np.maximum(upper - lower, 1e-12)
    return lower + width * sigmoid(latent)


def params_to_latent(params: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
    width = np.maximum(upper - lower, 1e-12)
    scaled = (np.asarray(params, dtype=np.float64) - lower) / width
    # Keep seeds slightly inside the box so the logistic mapping stays
    # responsive. If the seed sits exactly on a bound, the optimizer can see an almost
    # flat latent-to-parameter transform and stop after one evaluation.
    scaled = np.clip(scaled, LATENT_SEED_EPS, 1.0 - LATENT_SEED_EPS)
    return np.log(scaled / (1.0 - scaled))


def finite_or_penalty(values: np.ndarray, target_shape: tuple[int, ...]) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.shape != target_shape or not np.isfinite(arr).all():
        return np.full(target_shape, PENALTY_VALUE, dtype=np.float64)
    return arr


def residual_rmse(residual: np.ndarray) -> float:
    arr = np.asarray(residual, dtype=np.float64).reshape(-1)
    if arr.size == 0 or not np.isfinite(arr).all():
        return float("inf")
    return float(math.sqrt(np.mean(np.square(arr))))


def params_within_bounds(
    params: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    tol: float = 1e-8,
) -> bool:
    arr = np.asarray(params, dtype=np.float64)
    lo = np.asarray(lower, dtype=np.float64)
    hi = np.asarray(upper, dtype=np.float64)
    return bool(np.isfinite(arr).all() and np.all(arr >= lo - tol) and np.all(arr <= hi + tol))


def make_strictly_feasible(params: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
    width = np.maximum(upper - lower, 1e-12)
    eps = 1e-6 * width
    clipped = clip_params_to_bounds(params, lower, upper)
    return np.minimum(np.maximum(clipped, lower + eps), upper - eps)


def fit_evd_curve(tau: np.ndarray, evd: np.ndarray) -> tuple[float, float, float]:
    def ev_func(t: np.ndarray, a: float, b: float, c: float) -> np.ndarray:
        return a - b * np.exp(-c * t)

    a0 = max(float(evd[-1]), 1e-4)
    b0 = max(float(evd[-1] - evd[0]), 1e-4)
    mid_idx = len(tau) // 2
    num = float(evd[-1] - evd[0])
    den = float(evd[-1] - evd[mid_idx])
    if num <= 0.0 or den <= 0.0 or not np.isfinite(num) or not np.isfinite(den):
        c0 = 1.0
    else:
        dt = float(tau[mid_idx] - tau[0])
        c0 = float(np.log(num / den) / dt) if dt > 0.0 else 1.0
        if not np.isfinite(c0) or c0 <= 0.0:
            c0 = 1.0

    try:
        popt, _ = curve_fit(
            ev_func,
            tau,
            evd,
            p0=[a0, b0, c0],
            bounds=([1e-6, 1e-6, 1e-6], [np.inf, np.inf, np.inf]),
            maxfev=10000,
        )
        a_fit, b_fit, c_fit = [float(val) for val in popt]
    except Exception:
        a_fit, b_fit, c_fit = a0, b0, c0
    return a_fit, b_fit, max(c_fit, 1e-6)


def fit_vvd_scale(tau: np.ndarray, vvd: np.ndarray, a: float, b: float, c: float) -> float:
    c_safe = max(float(c), 1e-6)

    def vv_func(t: np.ndarray, d: float) -> np.ndarray:
        term1 = ((a - b) * d / c_safe) * np.exp(-c_safe * t) * (1.0 - np.exp(-c_safe * t))
        term2 = (a * d / (2.0 * c_safe)) * np.square(1.0 - np.exp(-c_safe * t))
        return term1 + term2

    try:
        popt, _ = curve_fit(
            vv_func,
            tau,
            vvd,
            p0=[0.01],
            bounds=([1e-8], [np.inf]),
            maxfev=10000,
        )
        return max(float(popt[0]), 1e-8)
    except Exception:
        return 0.01


def build_feller_seed_from_market_surface(
    market_iv_flat: np.ndarray,
    tau_arr: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
) -> np.ndarray:
    surface = np.asarray(market_iv_flat, dtype=np.float64).reshape(tau_arr.shape[0], -1)
    evd = np.mean(np.square(surface), axis=1)
    a_fit, b_fit, c_fit = fit_evd_curve(tau_arr, evd)

    expected_var = a_fit - b_fit * np.exp(-c_fit * tau_arr)
    vvd = np.mean(np.square(np.square(surface) - expected_var[:, None]), axis=1)
    d_fit = fit_vvd_scale(tau_arr, vvd, a_fit, b_fit, c_fit)

    seed = np.asarray(
        [
            c_fit,
            a_fit,
            math.sqrt(max(d_fit, 1e-8)),
            -0.3,
            a_fit - b_fit,
        ],
        dtype=np.float64,
    )
    return clip_params_to_bounds(seed, lower, upper)


def normalize_message_text(value: Any) -> str:
    text = "" if value is None else str(value)
    return " ".join(text.split())


def normalize_optional_text(value: Any) -> str:
    if value is None or pd.isna(value):
        return ""
    return str(value)


def to_float_or_nan(value: Any) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return out if np.isfinite(out) else float("nan")


def to_bool_or_default(value: Any, default: bool = False) -> bool:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return bool(default)
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return bool(int(value))
    if isinstance(value, (float, np.floating)):
        return bool(int(value))

    text = str(value).strip().lower()
    if text in {"true", "t", "1", "yes", "y"}:
        return True
    if text in {"false", "f", "0", "no", "n"}:
        return False
    return bool(default)


def to_optional_bool_or_nan(value: Any) -> bool | float:
    if value is None or pd.isna(value):
        return np.nan
    return to_bool_or_default(value)


def build_matlab_batch_market_panel(merged: pd.DataFrame, ad_nn_m: Any) -> pd.DataFrame:
    market_cols = [col for col in merged.columns if isinstance(col, str) and col.startswith("IV_tau_")]
    if not market_cols:
        raise ValueError("No IV_tau_* columns were found for MATLAB batch market panel export.")
    if "SpotRate" not in merged.columns:
        raise ValueError("Merged market-evaluation data must contain SpotRate for MATLAB batch calibration.")

    tau_arr, delta_row = extract_rectangular_grid(market_cols, ad_nn_m)
    iv_cube = merged[market_cols].to_numpy(dtype=np.float64).reshape(len(merged), len(tau_arr), len(delta_row))

    rate_pattern = re.compile(r"^(DomesticRate|ForeignRate)_tau_([0-9.\-eE]+)$")
    rate_maps: dict[str, dict[float, str]] = {"DomesticRate": {}, "ForeignRate": {}}
    for col in merged.columns:
        match = rate_pattern.match(str(col))
        if match is None:
            continue
        rate_maps[match.group(1)][round(float(match.group(2)), 12)] = str(col)

    domestic_cols: list[str] = []
    foreign_cols: list[str] = []
    for tau in tau_arr:
        key = round(float(tau), 12)
        if key not in rate_maps["DomesticRate"] or key not in rate_maps["ForeignRate"]:
            raise ValueError(f"Missing DomesticRate/ForeignRate column for tau={tau:.12g} in market-evaluation input.")
        domestic_cols.append(rate_maps["DomesticRate"][key])
        foreign_cols.append(rate_maps["ForeignRate"][key])

    domestic_values = [merged[col].to_numpy(dtype=np.float64) for col in domestic_cols]
    foreign_values = [merged[col].to_numpy(dtype=np.float64) for col in foreign_cols]
    dates = merged["Date"].dt.strftime("%Y-%m-%d").to_numpy()
    spot_values = merged["SpotRate"].to_numpy(dtype=np.float64)

    rows: list[dict[str, Any]] = []
    for row_idx, date_value in enumerate(dates):
        spot = float(spot_values[row_idx])
        for tau_idx, tau in enumerate(tau_arr):
            domestic_rate = float(domestic_values[tau_idx][row_idx])
            foreign_rate = float(foreign_values[tau_idx][row_idx])
            for delta_idx, delta in enumerate(delta_row):
                iv = float(iv_cube[row_idx, tau_idx, delta_idx])
                rows.append(
                    {
                        "Date": date_value,
                        "SpotRate": spot,
                        "Maturity": float(tau),
                        "Delta": float(delta),
                        "ImpliedVol": iv,
                        "DomesticInterestRate": domestic_rate,
                        "ForeignInterestRate": foreign_rate,
                    }
                )

    panel = pd.DataFrame.from_records(
        rows,
        columns=[
            "Date",
            "SpotRate",
            "Maturity",
            "Delta",
            "ImpliedVol",
            "DomesticInterestRate",
            "ForeignInterestRate",
        ],
    )
    if not np.isfinite(panel[["SpotRate", "Maturity", "Delta", "ImpliedVol", "DomesticInterestRate", "ForeignInterestRate"]].to_numpy(dtype=np.float64)).all():
        raise ValueError("MATLAB batch market panel contains NaN/Inf values.")
    return panel


def compute_iv2param_raw_predictions(context: RunContext) -> tuple[np.ndarray, np.ndarray]:
    if context.iv2param_market is None or context.iv2param_bundle is None:
        raise RuntimeError("iv2param market grid is required to prepare seeded MATLAB batch calibration inputs.")

    raw_preds = np.full((len(context.merged), len(PARAM_NAMES)), np.nan, dtype=np.float64)
    seed_times = np.full(len(context.merged), np.nan, dtype=np.float64)

    for idx in range(len(context.merged)):
        date_label = context.merged.iloc[idx]["Date"].strftime("%Y-%m-%d")
        t0 = time.perf_counter()
        try:
            raw_preds[idx] = forward_iv2param(context.iv2param_market[idx], context.iv2param_bundle)
        except Exception as exc:
            context.logger.warning("iv2param seed prediction failed for %s: %s", date_label, exc)
        finally:
            seed_times[idx] = float(time.perf_counter() - t0)

    return raw_preds, seed_times


def run_matlab_batch_calibration(context: RunContext) -> pd.DataFrame:
    if context.matlab_bundle is None:
        raise RuntimeError("MATLAB bundle is required for MATLAB batch calibration modes.")

    batch_dir = context.run_dir / "matlab_batch"
    batch_dir.mkdir(parents=True, exist_ok=True)

    market_panel_path = batch_dir / "market_panel.csv"
    build_matlab_batch_market_panel(context.merged, context.ad_nn_m).to_csv(market_panel_path, index=False)
    context.logger.info("Saved MATLAB batch market panel: %s", display_path(market_panel_path))

    raw_preds: np.ndarray | None = None
    seed_times: np.ndarray | None = None
    seed_path = batch_dir / "seed_params.csv"
    if context.args.mode == "iv2_seed_no":
        raw_preds, seed_times = compute_iv2param_raw_predictions(context)
        seed_df = pd.DataFrame(raw_preds, columns=PARAM_NAMES)
        seed_df.insert(0, "Date", context.merged["Date"].dt.strftime("%Y-%m-%d").to_numpy())
        seed_df.to_csv(seed_path, index=False)
        context.logger.info("Saved MATLAB batch seed file: %s", display_path(seed_path))

    core_results_path = batch_dir / "batch_core_results.csv"
    details_path = batch_dir / "batch_diagnostics.csv"

    matlab_seed_arg = str(seed_path) if seed_path.exists() else ""
    batch_start = time.perf_counter()
    context.logger.info("Running MATLAB batch calibration via %s.", BATCH_MATLAB_FUNCTION)
    matlab_cmd = (
        f"{BATCH_MATLAB_FUNCTION}("
        f"'{matlab_quote(str(market_panel_path))}', "
        f"'{matlab_quote(str(core_results_path))}', "
        f"'{matlab_quote(str(context.args.mode))}', "
        f"'{matlab_quote(matlab_seed_arg)}', "
        f"'{matlab_quote(str(details_path))}', "
        f"{float(context.args.rho_upper):.12g}, "
        f"{int(bool(context.args.cold_start_each_date))}, "
        f"{float(context.args.v0_lower_factor):.12g}, "
        f"{float(context.args.parameter_guard_margin):.12g});"
    )
    matlab_output = context.matlab_bundle.engine.evalc(matlab_cmd)
    matlab_output = sanitize_logged_text(matlab_output).strip()
    if matlab_output:
        for line in matlab_output.splitlines():
            context.logger.info("%s", line.rstrip())
    context.logger.info(
        "MATLAB batch calibration finished in %.2f secs. Core=%s Details=%s",
        time.perf_counter() - batch_start,
        display_path(core_results_path),
        display_path(details_path),
    )

    if not core_results_path.exists():
        raise FileNotFoundError(f"MATLAB batch core result file was not created: {core_results_path}")
    if not details_path.exists():
        raise FileNotFoundError(f"MATLAB batch diagnostics file was not created: {details_path}")

    core_df = pd.read_csv(core_results_path)
    details_df = pd.read_csv(details_path)
    if "Date" not in core_df.columns or "Date" not in details_df.columns:
        raise ValueError("MATLAB batch result files must both contain a Date column.")

    core_map = core_df.drop_duplicates(subset="Date", keep="last").set_index("Date")
    details_map = details_df.drop_duplicates(subset="Date", keep="last").set_index("Date")

    rows: list[dict[str, Any]] = []
    for idx in range(len(context.merged)):
        date_value = context.merged.iloc[idx]["Date"]
        date_label = date_value.strftime("%Y-%m-%d")
        row = build_result_row_template(date_value, context.args.mode)

        true_params = context.true_params[idx].astype(np.float64)
        for param_idx, name in enumerate(PARAM_NAMES):
            row[f"{name}_true"] = float(true_params[param_idx])

        if raw_preds is not None:
            for param_idx, name in enumerate(PARAM_NAMES):
                row[f"{name}_pred_raw"] = float(raw_preds[idx, param_idx])
            row["seed_time_sec"] = float(seed_times[idx]) if seed_times is not None else np.nan
        elif context.args.mode == "matlab_no":
            row["seed_time_sec"] = 0.0

        if date_label not in core_map.index or date_label not in details_map.index:
            row["status"] = "missing_batch_result"
            row["message"] = "MATLAB batch calibration did not return a row for this date."
            row["seed_source"] = "none"
            rows.append(row)
            continue

        core_row = core_map.loc[date_label]
        if isinstance(core_row, pd.DataFrame):
            core_row = core_row.iloc[-1]
        details_row = details_map.loc[date_label]
        if isinstance(details_row, pd.DataFrame):
            details_row = details_row.iloc[-1]

        row["seed_source"] = normalize_optional_text(details_row.get("seed_source", ""))
        row["seed_fallback_source"] = normalize_optional_text(details_row.get("seed_fallback_source", ""))
        row["seed_requested_missing"] = to_optional_bool_or_nan(details_row.get("seed_requested_missing"))
        row["seed_requested_nonfinite"] = to_optional_bool_or_nan(details_row.get("seed_requested_nonfinite"))
        row["seed_requested_clipped"] = to_optional_bool_or_nan(details_row.get("seed_requested_clipped"))
        row["seed_used_clipped"] = to_optional_bool_or_nan(details_row.get("seed_used_clipped"))
        row["solver_algorithm"] = normalize_optional_text(details_row.get("algorithm", ""))
        row["calibration_time_sec"] = to_float_or_nan(details_row.get("calibration_time_sec"))
        row["nfev"] = to_float_or_nan(details_row.get("funcCount"))
        row["njev"] = np.nan
        row["status"] = details_row.get("exitflag", np.nan)
        row["message"] = normalize_message_text(details_row.get("message", ""))
        row["objective_resnorm"] = to_float_or_nan(core_row.get("Error"))
        row["objective_rmse_iv"] = to_float_or_nan(details_row.get("objective_rmse_iv"))

        final_params = np.asarray([to_float_or_nan(core_row.get(name)) for name in PARAM_NAMES], dtype=np.float64)
        if np.isfinite(final_params).all():
            for param_idx, name in enumerate(PARAM_NAMES):
                row[f"{name}_calib"] = float(final_params[param_idx])
                row[f"{name}_err"] = float(final_params[param_idx] - true_params[param_idx])

        solver_success = to_bool_or_default(details_row.get("success"), default=False)
        row["success"] = bool(
            solver_success
            and np.isfinite(final_params).all()
            and np.isfinite(row["calibration_time_sec"])
            and np.isfinite(row["objective_rmse_iv"])
        )
        if not row["success"] and not row["message"]:
            row["message"] = "Non-finite calibration outputs"

        rows.append(row)

    return pd.DataFrame(rows)


def compute_scalar_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    err = y_pred - y_true
    mse = float(np.mean(np.square(err)))
    rmse = float(math.sqrt(mse))
    mae = float(np.mean(np.abs(err)))

    denom = np.abs(y_true) > 1e-12
    if denom.any():
        mape = float(np.mean(np.abs(err[denom] / y_true[denom])) * 100.0)
    else:
        mape = float("nan")

    true_flat = y_true.reshape(-1)
    pred_flat = y_pred.reshape(-1)
    sst = float(np.sum(np.square(true_flat - np.mean(true_flat))))
    sse = float(np.sum(np.square(pred_flat - true_flat)))
    r2 = float("nan") if sst <= 0.0 else float(1.0 - sse / sst)

    return {"mse": mse, "rmse": rmse, "r2": r2, "mae": mae, "mape": mape}


def compute_per_param_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, dict[str, float]]:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    out: dict[str, dict[str, float]] = {}
    for idx, name in enumerate(PARAM_NAMES):
        true_col = y_true[:, idx]
        pred_col = y_pred[:, idx]
        err = pred_col - true_col
        mse = float(np.mean(np.square(err)))
        rmse = float(math.sqrt(mse))
        mae = float(np.mean(np.abs(err)))
        bias = float(np.mean(err))
        sst = float(np.sum(np.square(true_col - np.mean(true_col))))
        sse = float(np.sum(np.square(err)))
        r2 = float("nan") if sst <= 0.0 else float(1.0 - sse / sst)
        out[name] = {"mae": mae, "rmse": rmse, "bias": bias, "r2": r2}
    return out


def format_duration_human(seconds: float) -> str:
    if not np.isfinite(seconds):
        return "nan"
    seconds = float(seconds)
    if abs(seconds) < 120.0:
        return f"{seconds:.1f} secs"
    return f"{seconds / 60.0:.1f} mins"


def summarize_series(values: np.ndarray) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        nan = float("nan")
        return {"count": 0, "total": nan, "mean": nan, "std": nan, "median": nan, "min": nan, "max": nan}
    return {
        "count": int(arr.size),
        "total": float(np.sum(arr)),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "median": float(np.median(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def summarize_timing(values: np.ndarray) -> dict[str, Any]:
    stats = summarize_series(values)
    if stats["count"] == 0:
        stats["total_human"] = "nan"
        stats["mean_human"] = "nan"
        stats["median_human"] = "nan"
    else:
        stats["total_human"] = format_duration_human(stats["total"])
        stats["mean_human"] = format_duration_human(stats["mean"])
        stats["median_human"] = format_duration_human(stats["median"])
    return stats


def compute_iv_error_stats(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    col_names: list[str] | None = None,
    include_per_column: bool = False,
) -> dict[str, Any]:
    y_true_arr = np.asarray(y_true, dtype=np.float64)
    y_pred_arr = np.asarray(y_pred, dtype=np.float64)

    if y_true_arr.shape != y_pred_arr.shape:
        raise ValueError(f"IV arrays must have the same shape, got {y_true_arr.shape} vs {y_pred_arr.shape}")

    if y_true_arr.ndim == 1:
        y_true_2d = y_true_arr.reshape(1, -1)
        y_pred_2d = y_pred_arr.reshape(1, -1)
    elif y_true_arr.ndim == 2:
        y_true_2d = y_true_arr
        y_pred_2d = y_pred_arr
    else:
        raise ValueError(f"IV arrays must be 1D or 2D, got ndim={y_true_arr.ndim}")

    diff = y_pred_2d - y_true_2d
    diff_flat = diff.reshape(-1)
    true_flat = y_true_2d.reshape(-1)

    mse = float(np.mean(np.square(diff_flat)))
    rmse = float(math.sqrt(mse))
    mae = float(np.mean(np.abs(diff_flat)))
    abs_err = np.abs(diff_flat)
    median_abs = float(np.median(abs_err))
    max_abs = float(np.max(abs_err))
    bias = float(np.mean(diff_flat))

    denom = np.abs(true_flat) > 1e-12
    if denom.any():
        mape = float(np.mean(np.abs(diff_flat[denom] / true_flat[denom])) * 100.0)
    else:
        mape = float("nan")

    sst = float(np.sum(np.square(true_flat - np.mean(true_flat))))
    sse = float(np.sum(np.square(diff_flat)))
    r2 = float("nan") if sst <= 0.0 else float(1.0 - sse / sst)

    block: dict[str, Any] = {
        "count": int(diff_flat.size),
        "mse": mse,
        "rmse": rmse,
        "mae": mae,
        "mape": mape,
        "r2": r2,
        "median_abs": median_abs,
        "max_abs": max_abs,
        "bias": bias,
    }

    if include_per_column:
        n_cols = y_true_2d.shape[1]
        if col_names is None:
            col_names = [f"col_{idx}" for idx in range(n_cols)]
        if len(col_names) != n_cols:
            raise ValueError("col_names length does not match IV column count.")

        per_column: dict[str, dict[str, float]] = {}
        for idx, name in enumerate(col_names):
            err = diff[:, idx]
            per_column[name] = {
                "mean": float(np.mean(err)),
                "std": float(np.std(err)),
                "median": float(np.median(err)),
                "min": float(np.min(err)),
                "max": float(np.max(err)),
                "mae": float(np.mean(np.abs(err))),
                "rmse": float(math.sqrt(np.mean(np.square(err)))),
            }
        block["per_column_error"] = per_column

    return block


def compute_iv_error_improvement(
    raw_stats: dict[str, Any] | None,
    calib_stats: dict[str, Any] | None,
) -> dict[str, float] | None:
    if raw_stats is None or calib_stats is None:
        return None

    def safe_drop(key: str) -> float:
        a = float(raw_stats.get(key, float("nan")))
        b = float(calib_stats.get(key, float("nan")))
        return float("nan") if (not np.isfinite(a) or not np.isfinite(b)) else float(a - b)

    def safe_drop_pct(key: str) -> float:
        a = float(raw_stats.get(key, float("nan")))
        drop = safe_drop(key)
        if not np.isfinite(a) or abs(a) <= 1e-12 or not np.isfinite(drop):
            return float("nan")
        return float((drop / a) * 100.0)

    raw_r2 = float(raw_stats.get("r2", float("nan")))
    calib_r2 = float(calib_stats.get("r2", float("nan")))
    r2_gain = float("nan") if (not np.isfinite(raw_r2) or not np.isfinite(calib_r2)) else float(calib_r2 - raw_r2)

    raw_bias = float(raw_stats.get("bias", float("nan")))
    calib_bias = float(calib_stats.get("bias", float("nan")))
    bias_change = (
        float("nan")
        if (not np.isfinite(raw_bias) or not np.isfinite(calib_bias))
        else float(calib_bias - raw_bias)
    )

    return {
        "rmse_drop": safe_drop("rmse"),
        "mae_drop": safe_drop("mae"),
        "mape_drop": safe_drop("mape"),
        "r2_gain": r2_gain,
        "median_abs_drop": safe_drop("median_abs"),
        "max_abs_drop": safe_drop("max_abs"),
        "bias_change": bias_change,
        "rmse_drop_pct": safe_drop_pct("rmse"),
        "mae_drop_pct": safe_drop_pct("mae"),
        "mape_drop_pct": safe_drop_pct("mape"),
    }


def save_param_diagnostics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    plots_dir: Path,
    prefix: str,
) -> None:
    import matplotlib.pyplot as plt

    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    errors = y_pred - y_true
    n_params = y_true.shape[1]

    fig, axes = plt.subplots(1, n_params, figsize=(5 * n_params, 4), squeeze=False)
    axes = axes[0]
    for idx, name in enumerate(PARAM_NAMES):
        ax = axes[idx]
        ax.scatter(y_true[:, idx], y_pred[:, idx], alpha=0.4, s=8)
        lo = float(min(np.min(y_true[:, idx]), np.min(y_pred[:, idx])))
        hi = float(max(np.max(y_true[:, idx]), np.max(y_pred[:, idx])))
        ax.plot([lo, hi], [lo, hi], "k--", linewidth=1)
        ax.set_title(f"{name}: true vs calibrated")
        ax.set_xlabel(f"True {name}")
        ax.set_ylabel(f"Calibrated {name}")
    fig.suptitle(f"{prefix} parameter scatter", y=1.02)
    plt.tight_layout()
    plt.savefig(plots_dir / f"{prefix}_scatter.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, n_params, figsize=(5 * n_params, 4), squeeze=False)
    axes = axes[0]
    for idx, name in enumerate(PARAM_NAMES):
        ax = axes[idx]
        ax.hist(errors[:, idx], bins=50)
        ax.set_title(f"{name}: error distribution")
        ax.set_xlabel("Error (calibrated - true)")
        ax.set_ylabel("Count")
    fig.suptitle(f"{prefix} parameter error histograms", y=1.02)
    plt.tight_layout()
    plt.savefig(plots_dir / f"{prefix}_error_hist.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    mae = np.mean(np.abs(errors), axis=0)
    rmse = np.sqrt(np.mean(np.square(errors), axis=0))
    x = np.arange(n_params)
    width = 0.35
    fig, ax = plt.subplots(figsize=(6 + 2 * n_params, 4))
    ax.bar(x - width / 2, mae, width, label="MAE")
    ax.bar(x + width / 2, rmse, width, label="RMSE")
    ax.set_xticks(x)
    ax.set_xticklabels(PARAM_NAMES)
    ax.set_ylabel("Error magnitude")
    ax.set_title(f"{prefix} per-parameter MAE and RMSE")
    ax.legend()
    plt.tight_layout()
    plt.savefig(plots_dir / f"{prefix}_param_errors.png", dpi=300)
    plt.close(fig)


def save_multi_surface_wireframe(
    ad_nn_m: Any,
    tau_arr: np.ndarray,
    delta_put_axis: np.ndarray,
    market_flat: np.ndarray,
    overlays: list[dict[str, Any]],
    out_path: Path,
    title: str,
) -> None:
    import matplotlib.pyplot as plt

    tau_arr = np.asarray(tau_arr, dtype=float)
    delta_put_axis = np.asarray(delta_put_axis, dtype=float)
    n_tau = len(tau_arr)
    n_delta = len(delta_put_axis)

    market = np.asarray(market_flat, dtype=float).reshape(n_tau, n_delta)
    X, Y = np.meshgrid(delta_put_axis, tau_arr)

    surfaces = [market] + [np.asarray(item["flat"], dtype=float).reshape(n_tau, n_delta) for item in overlays]
    iv_min, iv_max = ad_nn_m.compute_global_iv_minmax(*surfaces)

    fig = plt.figure(figsize=(14, 7))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot_wireframe(
        X, Y, market,
        rstride=1, cstride=1, linewidth=0.9, alpha=0.95,
        color=ad_nn_m.STYLE_MARKET["color"], linestyle=ad_nn_m.STYLE_MARKET["linestyle"], label=PLOT_LABEL_MARKET,
    )
    for item, surface in zip(overlays, surfaces[1:]):
        style = item["style"]
        ax.plot_wireframe(
            X, Y, surface,
            rstride=1,
            cstride=1,
            linewidth=float(style.get("linewidth", 1.0)),
            alpha=float(style.get("alpha", 0.92)),
            color=style["color"], linestyle=style["linestyle"], label=item["label"],
        )

    ax.set_xlabel(r"$\Delta$")
    ax.set_ylabel(r"$\tau$ (years)")
    ax.set_zlabel(r"$\sigma$")
    ax.set_title(title)
    ad_nn_m.apply_delta_put_ticks(ax)
    ax.set_zlim(iv_min, iv_max)
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=8)
    fig.subplots_adjust(left=0.02, right=0.68, bottom=0.08, top=0.90)
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def choose_compact_subplot_grid(n_panels: int) -> tuple[int, int]:
    if n_panels <= 0:
        raise ValueError("n_panels must be positive.")

    best_layout: tuple[int, int] | None = None
    best_score: tuple[int, int, int, int] | None = None

    for rows in range(1, n_panels + 1):
        cols = int(np.ceil(n_panels / rows))
        if rows > cols:
            continue
        empty_slots = rows * cols - n_panels
        balance = abs(cols - rows)
        max_dim = max(rows, cols)
        score = (balance, empty_slots, max_dim, rows)
        if best_score is None or score < best_score:
            best_score = score
            best_layout = (rows, cols)

    if best_layout is None:
        raise RuntimeError(f"Could not determine subplot layout for n_panels={n_panels}.")
    return best_layout


def save_multi_curves_panel(
    ad_nn_m: Any,
    tau_arr: np.ndarray,
    delta_put_axis: np.ndarray,
    market_flat: np.ndarray,
    overlays: list[dict[str, Any]],
    out_path: Path,
    main_title: str,
    date_label: str,
) -> None:
    import matplotlib.pyplot as plt

    tau_arr = np.asarray(tau_arr, dtype=float)
    delta_put_axis = np.asarray(delta_put_axis, dtype=float)
    n_tau = len(tau_arr)
    n_delta = len(delta_put_axis)

    market = np.asarray(market_flat, dtype=float).reshape(n_tau, n_delta)
    overlay_mats = [np.asarray(item["flat"], dtype=float).reshape(n_tau, n_delta) for item in overlays]

    rows, cols = choose_compact_subplot_grid(n_tau)
    fig_width = max(10.0, 4.5 * cols)
    fig_height = max(4.5, 4.2 * rows)
    fig, axes = plt.subplots(rows, cols, figsize=(fig_width, fig_height), squeeze=False, sharex=True)
    fig.suptitle(main_title, y=0.995, fontsize=14)

    iv_min, iv_max = ad_nn_m.compute_global_iv_minmax(market, *overlay_mats)

    for i in range(rows * cols):
        r, c = divmod(i, cols)
        ax = axes[r][c]
        if i >= n_tau:
            ax.axis("off")
            continue

        ax.plot(
            delta_put_axis,
            market[i],
            label=PLOT_LABEL_MARKET,
            linewidth=1.6,
            color=ad_nn_m.STYLE_MARKET["color"],
            linestyle=ad_nn_m.STYLE_MARKET["linestyle"],
        )
        for item, overlay in zip(overlays, overlay_mats):
            style = item["style"]
            ax.plot(
                delta_put_axis,
                overlay[i],
                label=item["label"],
                linewidth=float(style.get("linewidth", 1.8)),
                color=style["color"],
                linestyle=style["linestyle"],
                zorder=float(style.get("zorder", 2.0)),
            )

        t = float(tau_arr[i])
        if t < 1.0:
            tau_label = f"{int(np.clip(np.round(t * 12.0), 1, 11))}M"
        else:
            tau_label = f"{int(round(t))}Y" if abs(t - round(t)) < 1e-8 else f"{t:.2f}Y"

        ax.set_title(f"{date_label}, tau={tau_label}")
        ax.grid(True, alpha=0.3)
        ad_nn_m.apply_delta_put_ticks(ax)
        ax.tick_params(axis="x", labelrotation=30, labelsize=8)
        if c == 0:
            ax.set_ylabel("IV")
        else:
            ax.set_ylabel("")
        ax.set_ylim(iv_min, iv_max)
    # A single shared legend keeps labels from obscuring every smile slice.
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.97),
               ncol=2, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def run_solver(
    residual_fn: Any,
    latent0: np.ndarray,
    args: argparse.Namespace,
    diff_step: float | None = None,
) -> Any:
    return least_squares(
        residual_fn,
        latent0,
        method="lm",
        ftol=float(args.ftol),
        gtol=float(args.gtol),
        xtol=float(args.xtol),
        max_nfev=int(args.max_nfev),
        verbose=int(args.solver_verbose),
        diff_step=diff_step,
    )


def run_bounded_solver(
    residual_fn: Any,
    params0: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    args: argparse.Namespace,
    lambda2_reg: float = LAMBDA2_REG,
    enforce_moment_constraint: bool = False,
    eps_moment: float = EPS_MOMENT,
) -> Any:
    # Match the MATLAB batch objective as closely as SciPy SLSQP allows:
    # sqrt(mean(residual^2)) + lambda2_reg * sum(p^2), with the same SQP-style
    # local solve and the same iteration/function-evaluation caps.
    x0 = make_strictly_feasible(params0, lower, upper)
    eval_state: dict[str, Any] = {
        "count": 0,
        "last_x": np.asarray(x0, dtype=np.float64).copy(),
        "last_resid": np.asarray(residual_fn(x0), dtype=np.float64).reshape(-1),
    }

    def residual_vec(params: np.ndarray) -> np.ndarray:
        resid = np.asarray(residual_fn(np.asarray(params, dtype=np.float64)), dtype=np.float64).reshape(-1)
        if resid.size == 0:
            return np.full(1, PENALTY_VALUE, dtype=np.float64)
        if not np.isfinite(resid).all():
            return np.full(resid.shape, PENALTY_VALUE, dtype=np.float64)
        return resid

    def scalar_objective(params_arr: np.ndarray, resid: np.ndarray) -> float:
        rmse = float(math.sqrt(np.mean(np.square(resid))))
        reg = float(lambda2_reg * np.sum(np.square(np.asarray(params_arr, dtype=np.float64))))
        return rmse + reg

    def objective_fn(params: np.ndarray) -> float:
        eval_state["count"] += 1
        if eval_state["count"] > SQP_MAXFUN:
            raise RuntimeError("__SQP_MAXFUN_EXCEEDED__")
        params_arr = np.asarray(params, dtype=np.float64)
        resid = residual_vec(params_arr)
        eval_state["last_x"] = params_arr.copy()
        eval_state["last_resid"] = resid
        return scalar_objective(params_arr, resid)

    constraints: list[dict[str, Any]] = []
    if enforce_moment_constraint:
        constraints.append(
            {
                "type": "ineq",
                "fun": lambda p: float(
                    np.asarray(p, dtype=np.float64)[0]
                    - np.asarray(p, dtype=np.float64)[3] * np.asarray(p, dtype=np.float64)[2]
                    - eps_moment
                ),
            }
        )

    try:
        result = minimize(
            objective_fn,
            x0,
            method="SLSQP",
            bounds=list(zip(lower, upper)),
            constraints=constraints,
            options={
                "disp": bool(args.solver_verbose > 0),
                "ftol": SQP_FTOL,
                "eps": SQP_EPS,
                "maxiter": SQP_MAXITER,
            },
        )
        # Overwrite SLSQP's scalar fun with the residual vector to match the
        # least_squares return convention expected by all callers; use
        # result.scalar_objective for the scalar summary.
        result.fun = residual_vec(result.x)
        result.scalar_objective = scalar_objective(np.asarray(result.x, dtype=np.float64), result.fun)
        result.nfev = int(getattr(result, "nfev", eval_state["count"]))
        if getattr(result, "njev", None) is None:
            result.njev = np.nan
        return result
    except RuntimeError as exc:
        if str(exc) != "__SQP_MAXFUN_EXCEEDED__":
            raise
        return OptimizeResult(
            x=np.asarray(eval_state["last_x"], dtype=np.float64),
            fun=np.asarray(eval_state["last_resid"], dtype=np.float64),
            scalar_objective=scalar_objective(
                np.asarray(eval_state["last_x"], dtype=np.float64),
                np.asarray(eval_state["last_resid"], dtype=np.float64),
            ),
            success=False,
            status=9,
            message=f"SLSQP exceeded maximum function evaluations ({SQP_MAXFUN}).",
            nfev=int(eval_state["count"]),
            njev=np.nan,
        )


def solve_surrogate_calibration(
    target: np.ndarray,
    bundle: SurrogateBundle,
    seed_params: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    args: argparse.Namespace,
    row_idx: int,
) -> tuple[Any, str, int]:
    # Keep the surrogate direct calibration aligned with the MATLAB batch
    # reference objective and local SQP solve.
    def residual_fn(params: np.ndarray) -> np.ndarray:
        try:
            pred = forward_param2iv(np.asarray(params, dtype=np.float64), bundle)
        except Exception:
            return np.full(target.shape, PENALTY_VALUE, dtype=np.float64)
        pred = finite_or_penalty(pred, target.shape)
        return pred - target

    enforce_moment_constraint = bool(upper[3] > 0.0)
    result = run_bounded_solver(
        residual_fn,
        seed_params,
        lower,
        upper,
        args,
        lambda2_reg=LAMBDA2_REG,
        enforce_moment_constraint=enforce_moment_constraint,
        eps_moment=float(getattr(args, "parameter_guard_margin", EPS_MOMENT)),
    )
    return result, "sqp", int(result.nfev)


def build_result_row_template(date_value: pd.Timestamp, mode: str) -> dict[str, Any]:
    row: dict[str, Any] = {
        "Date": date_value.strftime("%Y-%m-%d"),
        "mode": mode,
        "success": False,
        "status": np.nan,
        "message": "",
        "seed_source": "",
        "seed_time_sec": np.nan,
        "calibration_time_sec": np.nan,
        "nfev": np.nan,
        "njev": np.nan,
        "objective_resnorm": np.nan,
        "objective_rmse_iv": np.nan,
        "solver_algorithm": "",
        "seed_fallback_source": "",
        "seed_requested_missing": np.nan,
        "seed_requested_nonfinite": np.nan,
        "seed_requested_clipped": np.nan,
        "seed_used_clipped": np.nan,
        "matlab_explosion_detected": np.nan,
        "matlab_first_pass_bad_quote_count": np.nan,
        "matlab_first_pass_bad_quote_fraction": np.nan,
        "matlab_rescue_attempted": np.nan,
        "matlab_rescue_accepted": np.nan,
        "matlab_rescue_attempt_count": 0,
        "matlab_rescue_time_sec": 0.0,
        "matlab_rescue_nfev": 0,
        "matlab_rescue_strategy": "",
        "matlab_final_bad_quote_count": np.nan,
        "matlab_final_bad_quote_fraction": np.nan,
        "matlab_final_surface_safe": np.nan,
    }
    for name in PARAM_NAMES:
        row[f"{name}_true"] = np.nan
        row[f"{name}_pred_raw"] = np.nan
        row[f"{name}_calib"] = np.nan
        row[f"{name}_err"] = np.nan
    for prefix in ["iv_error_pred_raw", "iv_error_calib"]:
        for metric in IV_ERROR_METRICS:
            row[f"{prefix}_{metric}"] = np.nan
    for metric in IV_IMPROVEMENT_METRICS:
        row[f"iv_error_improvement_{metric}"] = np.nan
    return row


def params_from_row(row: pd.Series, suffix: str) -> np.ndarray | None:
    values = [row.get(f"{name}_{suffix}", np.nan) for name in PARAM_NAMES]
    arr = np.asarray(values, dtype=np.float64)
    if not np.isfinite(arr).all():
        return None
    return arr


def set_iv_block_columns(df: pd.DataFrame, row_idx: int, prefix: str, stats: dict[str, Any] | None) -> None:
    if stats is None:
        return
    for metric in IV_ERROR_METRICS:
        df.at[row_idx, f"{prefix}_{metric}"] = stats.get(metric, np.nan)


def set_iv_improvement_columns(df: pd.DataFrame, row_idx: int, stats: dict[str, float] | None) -> None:
    if stats is None:
        return
    for metric in IV_IMPROVEMENT_METRICS:
        df.at[row_idx, f"iv_error_improvement_{metric}"] = stats.get(metric, np.nan)


def raw_reprice_params(params: np.ndarray, context: RunContext, row_idx: int) -> np.ndarray | None:
    if context.matlab_bundle is None or context.matlab_market is None or context.matlab_market_unsorted is None:
        return None
    try:
        S0, rd_vec, rf_vec = extract_spot_rates_for_row(context.merged, row_idx, context.matlab_bundle.tau_arr)
        surface = forward_matlab_surface(
            np.asarray(params, dtype=np.float64),
            context.matlab_bundle,
            context.ad_nn_m,
            context.matlab_market_unsorted[row_idx],
            S0,
            rd_vec,
            rf_vec,
        )
    except Exception:
        return None
    if surface.shape != context.matlab_market[0].shape:
        return None
    return np.asarray(surface, dtype=np.float64)


def safe_reprice_params(params: np.ndarray, context: RunContext, row_idx: int) -> np.ndarray | None:
    surface = raw_reprice_params(params, context, row_idx)
    if surface is None or not np.isfinite(surface).all():
        return None
    return surface


def assess_matlab_surface_safety(
    market_selected: np.ndarray,
    matlab_selected: np.ndarray | None,
) -> dict[str, Any]:
    market_arr = np.asarray(market_selected, dtype=np.float64).reshape(-1)
    if matlab_selected is None:
        model_arr = np.full(market_arr.shape, np.nan, dtype=np.float64)
    else:
        model_arr = np.asarray(matlab_selected, dtype=np.float64).reshape(-1)
        if model_arr.shape != market_arr.shape:
            model_arr = np.full(market_arr.shape, np.nan, dtype=np.float64)

    finite_mask = np.isfinite(model_arr)
    model_safe = np.where(finite_mask, model_arr, PENALTY_VALUE)
    abs_err = np.abs(model_safe - market_arr)
    bad_mask = (
        (~finite_mask)
        | (model_arr > SURROGATE_MATLAB_IV_MAX)
        | (model_arr < SURROGATE_MATLAB_IV_MIN)
        | (abs_err > SURROGATE_MATLAB_ABS_ERROR_EXPLODE)
    )
    bad_count = int(np.sum(bad_mask))
    quote_count = int(model_safe.size)
    bad_fraction = float(bad_count / quote_count) if quote_count > 0 else 1.0
    stats = compute_iv_error_stats(market_arr, model_safe)
    finite_vals = model_arr[finite_mask]
    max_model_iv = float(np.max(finite_vals)) if finite_vals.size else float("inf")
    min_model_iv = float(np.min(finite_vals)) if finite_vals.size else float("-inf")
    is_safe = bool(
        finite_mask.all()
        and max_model_iv <= SURROGATE_MATLAB_IV_MAX
        and min_model_iv >= SURROGATE_MATLAB_IV_MIN
        and stats["rmse"] <= SURROGATE_RESCUE_ACCEPT_RMSE_MAX
        and stats["max_abs"] <= SURROGATE_RESCUE_ACCEPT_MAX_ABS
        and bad_count == 0
    )
    return {
        "stats": stats,
        "bad_mask": bad_mask,
        "bad_count": bad_count,
        "quote_count": quote_count,
        "bad_fraction": bad_fraction,
        "max_model_iv": max_model_iv,
        "min_model_iv": min_model_iv,
        "is_safe": is_safe,
        "has_small_bad_set": bool(bad_count > 0 and bad_fraction <= SURROGATE_MATLAB_BAD_QUOTE_FRAC_MAX),
    }


def assess_matlab_surface_shape_safety(
    market_selected: np.ndarray,
    matlab_selected: np.ndarray | None,
    eval_selection: EvalSelection,
) -> dict[str, Any]:
    n_tau = int(eval_selection.tau_arr_selected.size)
    n_delta = int(eval_selection.delta_put_axis.size)
    quote_count = int(n_tau * n_delta)
    tau_labels = [tau_to_label(tau) for tau in eval_selection.tau_arr_selected]

    market_arr = np.asarray(market_selected, dtype=np.float64).reshape(-1)
    if market_arr.size != quote_count:
        raise ValueError(
            f"Selected market surface size {market_arr.size} does not match {n_tau}x{n_delta} evaluation grid."
        )

    market_mat = market_arr.reshape(n_tau, n_delta)
    if matlab_selected is None:
        bad_mask = np.ones(quote_count, dtype=bool)
        return {
            "is_safe": False,
            "bad_mask": bad_mask,
            "bad_count": int(bad_mask.size),
            "bad_fraction": 1.0,
            "failing_maturities": list(tau_labels),
            "issue_messages": [f"{label}: MATLAB repricing unavailable" for label in tau_labels],
            "primary_reason": f"{tau_labels[0]}: MATLAB repricing unavailable" if tau_labels else "MATLAB repricing unavailable",
        }

    model_arr = np.asarray(matlab_selected, dtype=np.float64).reshape(-1)
    if model_arr.size != quote_count:
        bad_mask = np.ones(quote_count, dtype=bool)
        return {
            "is_safe": False,
            "bad_mask": bad_mask,
            "bad_count": int(bad_mask.size),
            "bad_fraction": 1.0,
            "failing_maturities": list(tau_labels),
            "issue_messages": [f"{label}: MATLAB repricing shape mismatch" for label in tau_labels],
            "primary_reason": f"{tau_labels[0]}: MATLAB repricing shape mismatch" if tau_labels else "MATLAB repricing shape mismatch",
        }

    model_mat = model_arr.reshape(n_tau, n_delta)
    bad_mask_2d = np.zeros((n_tau, n_delta), dtype=bool)
    issue_messages: list[str] = []
    failing_maturities: list[str] = []
    curvature_floor = max(SURROGATE_SHAPE_MAX_ADJUMP_ABS / 2.0, 1.0e-3)

    for tau_idx, tau_label in enumerate(tau_labels):
        market_curve = market_mat[tau_idx]
        model_curve = model_mat[tau_idx]

        if not np.isfinite(model_curve).all():
            bad_mask_2d[tau_idx, :] = True
            failing_maturities.append(tau_label)
            issue_messages.append(f"{tau_label}: non-finite MATLAB IV")
            continue

        abs_err = np.abs(model_curve - market_curve)
        tau_max_abs = float(np.max(abs_err))
        tau_rmse = float(math.sqrt(np.mean(np.square(model_curve - market_curve))))
        market_min = float(np.min(market_curve))
        model_min = float(np.min(model_curve))
        min_iv_drop = float(market_min - model_min)

        market_adj = np.diff(market_curve)
        model_adj = np.diff(model_curve)
        market_adj_max = float(np.max(np.abs(market_adj))) if market_adj.size else 0.0
        model_adj_max = float(np.max(np.abs(model_adj))) if model_adj.size else 0.0
        adjump_abnormal = bool(
            model_adj_max > SURROGATE_SHAPE_MAX_ADJUMP_ABS
            and model_adj_max > SURROGATE_SHAPE_ADJUMP_RATIO * max(market_adj_max, 1.0e-6)
        )

        market_curv = np.diff(market_curve, n=2)
        model_curv = np.diff(model_curve, n=2)
        market_curv_max = float(np.max(np.abs(market_curv))) if market_curv.size else 0.0
        model_curv_max = float(np.max(np.abs(model_curv))) if model_curv.size else 0.0
        curvature_abnormal = bool(
            model_curv_max > curvature_floor
            and model_curv_max > SURROGATE_SHAPE_CURVATURE_RATIO * max(market_curv_max, curvature_floor)
        )

        market_local_dip = (
            0.5 * (market_curve[:-2] + market_curve[2:]) - market_curve[1:-1]
            if market_curve.size >= 3
            else np.zeros(0, dtype=np.float64)
        )
        model_local_dip = (
            0.5 * (model_curve[:-2] + model_curve[2:]) - model_curve[1:-1]
            if model_curve.size >= 3
            else np.zeros(0, dtype=np.float64)
        )
        market_local_dip_max = float(np.max(np.maximum(market_local_dip, 0.0))) if market_local_dip.size else 0.0
        model_local_dip_max = float(np.max(np.maximum(model_local_dip, 0.0))) if model_local_dip.size else 0.0
        local_dip_abnormal = bool(
            model_local_dip_max > SURROGATE_SHAPE_LOCAL_DIP_ABS
            and model_local_dip_max > SURROGATE_SHAPE_LOCAL_DIP_RATIO * max(market_local_dip_max, 1.0e-4)
        )

        reason: str | None = None
        if tau_max_abs > SURROGATE_SHAPE_MAX_ABS_PER_TAU:
            reason = (
                f"{tau_label}: per-maturity max_abs {tau_max_abs:.6g} exceeds "
                f"{SURROGATE_SHAPE_MAX_ABS_PER_TAU:.6g}"
            )
        elif tau_rmse > SURROGATE_SHAPE_RMSE_PER_TAU:
            reason = (
                f"{tau_label}: per-maturity RMSE {tau_rmse:.6g} exceeds "
                f"{SURROGATE_SHAPE_RMSE_PER_TAU:.6g}"
            )
        elif min_iv_drop > SURROGATE_SHAPE_MIN_IV_DROP:
            reason = (
                f"{tau_label}: fitted minimum IV too low "
                f"(drop={min_iv_drop:.6g} > {SURROGATE_SHAPE_MIN_IV_DROP:.6g})"
            )
        elif adjump_abnormal:
            reason = (
                f"{tau_label}: adjacent IV jump too large "
                f"({model_adj_max:.6g} vs market {market_adj_max:.6g})"
            )
        elif curvature_abnormal:
            market_base = max(market_curv_max, curvature_floor)
            reason = (
                f"{tau_label}: curvature ratio too large "
                f"({model_curv_max / market_base:.3g}x market)"
            )
        elif local_dip_abnormal:
            market_base = max(market_local_dip_max, 1.0e-4)
            reason = (
                f"{tau_label}: local dip/kink too deep "
                f"({model_local_dip_max:.6g} vs market {market_local_dip_max:.6g}, "
                f"{model_local_dip_max / market_base:.3g}x)"
            )

        if reason is not None:
            bad_mask_2d[tau_idx, :] = True
            failing_maturities.append(tau_label)
            issue_messages.append(reason)

    bad_mask = bad_mask_2d.reshape(-1)
    bad_count = int(np.sum(bad_mask))
    bad_fraction = float(bad_count / quote_count) if quote_count > 0 else 1.0
    return {
        "is_safe": bool(bad_count == 0),
        "bad_mask": bad_mask,
        "bad_count": bad_count,
        "bad_fraction": bad_fraction,
        "failing_maturities": failing_maturities,
        "issue_messages": issue_messages,
        "primary_reason": issue_messages[0] if issue_messages else "",
    }


def assess_matlab_candidate_safety(
    market_selected: np.ndarray,
    matlab_selected: np.ndarray | None,
    eval_selection: EvalSelection,
) -> dict[str, Any]:
    numerical = assess_matlab_surface_safety(market_selected, matlab_selected)
    shape = assess_matlab_surface_shape_safety(market_selected, matlab_selected, eval_selection)
    combined_bad_mask = np.asarray(numerical["bad_mask"], dtype=bool) | np.asarray(shape["bad_mask"], dtype=bool)
    combined_bad_count = int(np.sum(combined_bad_mask))
    combined_quote_count = int(combined_bad_mask.size)
    combined_bad_fraction = float(combined_bad_count / combined_quote_count) if combined_quote_count > 0 else 1.0
    is_safe = bool(numerical["is_safe"] and shape["is_safe"])
    return {
        "numerical": numerical,
        "shape": shape,
        "stats": numerical["stats"],
        "bad_mask": combined_bad_mask,
        "bad_count": combined_bad_count,
        "quote_count": combined_quote_count,
        "bad_fraction": combined_bad_fraction,
        "max_model_iv": numerical["max_model_iv"],
        "min_model_iv": numerical["min_model_iv"],
        "is_safe": is_safe,
        "has_small_bad_set": bool(combined_bad_count > 0 and combined_bad_fraction <= SURROGATE_MATLAB_BAD_QUOTE_FRAC_MAX),
        "primary_reason": str(shape["primary_reason"] or ""),
    }


def format_safety_summary(safety: dict[str, Any]) -> str:
    stats = safety["stats"]
    summary = (
        f"bad_quotes={int(safety['bad_count'])}/{int(safety['quote_count'])} "
        f"max_iv={float(safety['max_model_iv']):.6g} "
        f"min_iv={float(safety['min_model_iv']):.6g} "
        f"rmse={float(stats['rmse']):.6g} "
        f"max_abs={float(stats['max_abs']):.6g}"
    )
    shape = safety.get("shape")
    if shape is not None and not bool(shape.get("is_safe", True)):
        primary_reason = str(shape.get("primary_reason", "")).strip()
        if primary_reason:
            summary = f"{summary} shape_issue={primary_reason}"
    return summary


def build_rescue_bounds(
    prior_center: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    center = clip_params_to_bounds(np.asarray(prior_center, dtype=np.float64), lower, upper)
    lower_rescue = np.maximum(lower, center - SURROGATE_RESCUE_TRUST_RADII)
    upper_rescue = np.minimum(upper, center + SURROGATE_RESCUE_TRUST_RADII)
    lower_rescue[0] = max(lower_rescue[0], SURROGATE_RESCUE_KAPPA_FLOOR)
    invalid = lower_rescue >= upper_rescue - 1e-10
    if np.any(invalid):
        lower_rescue[invalid] = lower[invalid]
        upper_rescue[invalid] = upper[invalid]
        lower_rescue[0] = max(lower_rescue[0], SURROGATE_RESCUE_KAPPA_FLOOR)
    return lower_rescue, upper_rescue


def run_masked_rescue_calibration(
    target_full: np.ndarray,
    good_mask: np.ndarray,
    bundle: SurrogateBundle,
    seed_params: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    args: argparse.Namespace,
    eval_selection: EvalSelection,
    prior_center: np.ndarray,
) -> tuple[Any, str, int]:
    selected_indices = np.asarray(eval_selection.col_indices, dtype=int)
    target_selected = np.asarray(target_full, dtype=np.float64).reshape(-1)[selected_indices]
    good_mask_arr = np.asarray(good_mask, dtype=bool).reshape(-1)
    if target_selected.shape != good_mask_arr.shape or not good_mask_arr.any():
        raise ValueError("Masked rescue requires at least one good quote on the selected evaluation grid.")

    lower_rescue, upper_rescue = build_rescue_bounds(prior_center, lower, upper)
    prior_center_arr = clip_params_to_bounds(np.asarray(prior_center, dtype=np.float64), lower_rescue, upper_rescue)
    prior_scale = np.maximum(SURROGATE_RESCUE_TRUST_RADII, 1e-6)
    prior_weight = float(max(SURROGATE_RESCUE_PRIOR_WEIGHT, 0.0))
    prior_factor = math.sqrt(prior_weight) if prior_weight > 0.0 else 0.0

    def residual_fn(params: np.ndarray) -> np.ndarray:
        try:
            pred_full = forward_param2iv(np.asarray(params, dtype=np.float64), bundle)
        except Exception:
            return np.full(int(np.sum(good_mask_arr)) + len(PARAM_NAMES), PENALTY_VALUE, dtype=np.float64)
        pred_full = finite_or_penalty(pred_full, target_full.shape)
        pred_selected = np.asarray(pred_full, dtype=np.float64).reshape(-1)[selected_indices]
        resid = pred_selected[good_mask_arr] - target_selected[good_mask_arr]
        if prior_factor > 0.0:
            prior_resid = prior_factor * ((np.asarray(params, dtype=np.float64) - prior_center_arr) / prior_scale)
            resid = np.concatenate([resid, prior_resid])
        return resid

    result = least_squares(
        residual_fn,
        make_strictly_feasible(seed_params, lower_rescue, upper_rescue),
        method="trf",
        bounds=(lower_rescue, upper_rescue),
        ftol=float(args.ftol),
        gtol=float(args.gtol),
        xtol=float(args.xtol),
        max_nfev=max(int(args.max_nfev), 20000),
        verbose=int(args.solver_verbose),
    )
    return result, "trf_masked_rescue", int(result.nfev)


def append_rescue_strategy(row: dict[str, Any], strategy: str) -> None:
    existing = str(row.get("matlab_rescue_strategy", "") or "").strip()
    row["matlab_rescue_strategy"] = f"{existing};{strategy}" if existing else strategy


def record_rescue_attempt(row: dict[str, Any], elapsed_sec: float, nfev: int, strategy: str) -> None:
    row["matlab_rescue_attempted"] = True
    row["matlab_rescue_attempt_count"] = int(row.get("matlab_rescue_attempt_count", 0) or 0) + 1
    row["matlab_rescue_time_sec"] = float(row.get("matlab_rescue_time_sec", 0.0) or 0.0) + float(elapsed_sec)
    row["matlab_rescue_nfev"] = int(row.get("matlab_rescue_nfev", 0) or 0) + int(nfev)
    append_rescue_strategy(row, strategy)


def build_unsafe_rescue_seed_candidates(
    seed_params: np.ndarray,
    final_params: np.ndarray,
    previous_calibrated: np.ndarray | None,
    seed_market: np.ndarray,
    tau_for_seed: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    max_attempts: int,
    row_idx: int,
) -> list[tuple[str, np.ndarray]]:
    """Build deterministic alternative starts for full-surface unsafe rescue."""
    candidates: list[tuple[str, np.ndarray]] = []
    seen: set[tuple[float, ...]] = set()

    def add(label: str, params: np.ndarray | None) -> None:
        if params is None or len(candidates) >= max_attempts:
            return
        arr = make_strictly_feasible(clip_params_to_bounds(np.asarray(params, dtype=np.float64), lower, upper), lower, upper)
        if not np.isfinite(arr).all():
            return
        key = tuple(np.round(arr, decimals=10).tolist())
        if key in seen:
            return
        seen.add(key)
        candidates.append((label, arr))

    if previous_calibrated is not None:
        add("previous_calibrated", previous_calibrated)

    try:
        add("feller_seed", build_feller_seed_from_market_surface(seed_market, tau_for_seed, lower, upper))
    except Exception:
        pass

    add("original_seed", seed_params)

    # The observed relaxed-rho failures are driven by extreme positive-rho
    # excursions. Try the same local solution with progressively milder rho.
    for rho_cap in [0.35, 0.25, 0.15, 0.05, -0.01]:
        capped = np.asarray(final_params, dtype=np.float64).copy()
        capped[3] = min(float(capped[3]), float(np.clip(rho_cap, lower[3], upper[3])))
        add(f"first_pass_rho_cap_{rho_cap:g}", capped)

    blend_base = previous_calibrated if previous_calibrated is not None else seed_params
    for weight in [0.25, 0.50, 0.75]:
        blended = weight * np.asarray(final_params, dtype=np.float64) + (1.0 - weight) * np.asarray(blend_base, dtype=np.float64)
        add(f"blend_first_pass_{weight:g}", blended)

    rng = np.random.default_rng(100_000 + int(row_idx))
    bases = [arr for _, arr in candidates] or [np.asarray(seed_params, dtype=np.float64)]
    jitter_scale = np.minimum(SURROGATE_RESCUE_TRUST_RADII, np.maximum(upper - lower, 1e-8) * 0.15)
    jitter_attempts = 0
    while len(candidates) < max_attempts and jitter_attempts < max_attempts * 20:
        jitter_attempts += 1
        base = bases[(len(candidates) - 1) % len(bases)]
        jittered = np.asarray(base, dtype=np.float64) + rng.normal(loc=0.0, scale=jitter_scale)
        if upper[3] > 0.0:
            jittered[3] = float(rng.choice(np.asarray([-0.01, 0.0, 0.05, 0.15, 0.25, 0.35], dtype=np.float64)))
        add(f"deterministic_jitter_{len(candidates) + 1}", jittered)

    return candidates[:max_attempts]


def run_full_surface_unsafe_rescue(
    target: np.ndarray,
    bundle: SurrogateBundle,
    seed_params: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    args: argparse.Namespace,
    row_idx: int,
) -> tuple[Any, str, int]:
    result, strategy, nfev = solve_surrogate_calibration(
        target=target,
        bundle=bundle,
        seed_params=seed_params,
        lower=lower,
        upper=upper,
        args=args,
        row_idx=row_idx,
    )
    return result, f"{strategy}_full_unsafe_rescue", int(nfev)


def build_direct_iv_rescue_seed_candidates(
    direct_params: np.ndarray,
    previous_calibrated: np.ndarray | None,
    seed_market: np.ndarray,
    tau_for_seed: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
) -> list[tuple[str, np.ndarray]]:
    candidates: list[tuple[str, np.ndarray]] = []
    seen: set[tuple[float, ...]] = set()

    def add(label: str, params: np.ndarray | None) -> None:
        if params is None or len(candidates) >= DIRECT_IV_RESCUE_MAX_CANDIDATES:
            return
        arr = make_strictly_feasible(clip_params_to_bounds(np.asarray(params, dtype=np.float64), lower, upper), lower, upper)
        if not np.isfinite(arr).all():
            return
        key = tuple(np.round(arr, decimals=10).tolist())
        if key in seen:
            return
        seen.add(key)
        candidates.append((label, arr))

    add("direct_prediction", direct_params)
    if previous_calibrated is not None:
        add("previous_calibrated", previous_calibrated)
    try:
        add("feller_seed", build_feller_seed_from_market_surface(seed_market, tau_for_seed, lower, upper))
    except Exception:
        pass
    return candidates


def run_direct_iv_matlab_rescue(
    target: np.ndarray,
    context: RunContext,
    row_idx: int,
    seed_params: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    args: argparse.Namespace,
) -> tuple[Any, str, int]:
    if context.matlab_bundle is None or context.matlab_market_unsorted is None:
        raise RuntimeError("MATLAB bundle is required for direct-IV rescue calibration.")

    latent0 = params_to_latent(seed_params, lower, upper)
    market_iv_unsorted = context.matlab_market_unsorted[row_idx]
    S0_row, rd_vec_row, rf_vec_row = extract_spot_rates_for_row(
        context.merged,
        row_idx,
        context.matlab_bundle.tau_arr,
    )

    def residual_fn(latent: np.ndarray) -> np.ndarray:
        params = latent_to_params(latent, lower, upper)
        try:
            pred = forward_matlab_surface(
                params,
                context.matlab_bundle,
                context.ad_nn_m,
                market_iv_unsorted,
                S0_row,
                rd_vec_row,
                rf_vec_row,
            )
        except Exception:
            return np.full(target.shape, PENALTY_VALUE, dtype=np.float64)
        pred = finite_or_penalty(pred, target.shape)
        return pred - target

    result = run_solver(residual_fn, latent0, args)
    return result, "lm_direct_iv_rescue", int(result.nfev)


def build_mode_surface_overlays(
    mode: str,
    row_idx: int,
    context: RunContext,
    eval_cache: dict[str, dict[int, np.ndarray]],
) -> list[dict[str, Any]]:
    overlays: list[dict[str, Any]] = []
    baseline_style = {"color": "blue", "linestyle": ":", "linewidth": 1.8, "zorder": 2.0}
    seed_style = {"color": "green", "linestyle": "-.", "linewidth": 1.8, "zorder": 3.0}
    surrogate_calib_style = {"color": "forestgreen", "linestyle": "--", "linewidth": 2.0, "zorder": 4.0}
    seeded_calib_style = {"color": "darkorange", "linestyle": "--", "linewidth": 2.2, "zorder": 5.0}
    matlab_calib_style = {"color": "navy", "linestyle": "--", "linewidth": 2.0, "zorder": 4.0}

    baseline = eval_cache["benchmark"].get(row_idx)
    pred_raw = eval_cache["pred_raw"].get(row_idx)
    calib = eval_cache["calib"].get(row_idx)
    baseline_label = baseline_plot_label(context.eval_year)

    if mode == "direct_iv2param":
        if baseline is not None:
            overlays.append({"label": baseline_label, "style": baseline_style, "flat": baseline})
        if pred_raw is not None:
            overlays.append({"label": PLOT_LABEL_DIRECT, "style": seed_style, "flat": pred_raw})
        if calib is not None and (pred_raw is None or not np.allclose(calib, pred_raw, rtol=1e-8, atol=1e-10)):
            overlays.append({"label": PLOT_LABEL_DIRECT_RESCUE, "style": matlab_calib_style, "flat": calib})
        return overlays

    if mode == "iv2_seed_surrogate_no":
        if baseline is not None:
            overlays.append({"label": baseline_label, "style": baseline_style, "flat": baseline})
        if pred_raw is not None:
            overlays.append({"label": PLOT_LABEL_DIRECT, "style": seed_style, "flat": pred_raw})
        if calib is not None:
            overlays.append({"label": PLOT_LABEL_SURROGATE_SEEDED, "style": seeded_calib_style, "flat": calib})
        return overlays

    if mode == "iv2_seed_no":
        if baseline is not None:
            overlays.append({"label": baseline_label, "style": baseline_style, "flat": baseline})
        if pred_raw is not None:
            overlays.append({"label": PLOT_LABEL_DIRECT, "style": seed_style, "flat": pred_raw})
        if calib is not None:
            overlays.append({"label": PLOT_LABEL_NUMERICAL_SEEDED, "style": seeded_calib_style, "flat": calib})
        return overlays

    if mode == "surrogate_no":
        if baseline is not None:
            overlays.append({"label": baseline_label, "style": baseline_style, "flat": baseline})
        if calib is not None:
            overlays.append({"label": PLOT_LABEL_SURROGATE, "style": surrogate_calib_style, "flat": calib})
        return overlays

    if mode == "matlab_no":
        if baseline is not None:
            overlays.append({"label": baseline_label, "style": baseline_style, "flat": baseline})
        if calib is not None:
            overlays.append({"label": PLOT_LABEL_NUMERICAL, "style": matlab_calib_style, "flat": calib})
        return overlays

    if baseline is not None:
        overlays.append({"label": baseline_label, "style": baseline_style, "flat": baseline})
    if calib is not None:
        overlays.append({"label": PLOT_LABEL_SURROGATE, "style": surrogate_calib_style, "flat": calib})
    return overlays


def evaluate_iv_space_and_update_results(
    results_df: pd.DataFrame,
    context: RunContext,
) -> tuple[pd.DataFrame, dict[str, Any], dict[str, dict[int, np.ndarray]]]:
    if context.matlab_bundle is None or context.matlab_market is None:
        raise RuntimeError("MATLAB repricing bundle is required for IV-space evaluation.")

    updated = results_df.copy()
    eval_cache: dict[str, dict[int, np.ndarray]] = {
        "market": {},
        "pred_raw": {},
        "calib": {},
        "benchmark": {},
    }

    mode = context.args.mode
    needs_raw = mode in {"direct_iv2param", "iv2_seed_surrogate_no", "iv2_seed_no"}
    needs_calib = True

    raw_true_rows: list[np.ndarray] = []
    raw_pred_rows: list[np.ndarray] = []
    calib_true_rows: list[np.ndarray] = []
    calib_pred_rows: list[np.ndarray] = []

    for idx in range(len(updated)):
        market = apply_eval_selection_to_flat(context.matlab_market[idx], context.eval_selection)
        eval_cache["market"][idx] = market
        row = updated.loc[idx]

        raw_stats = None
        if needs_raw:
            raw_params = params_from_row(row, "pred_raw")
            raw_iv_full = None if raw_params is None else safe_reprice_params(raw_params, context, idx)
            raw_iv = None if raw_iv_full is None else apply_eval_selection_to_flat(raw_iv_full, context.eval_selection)
            if raw_iv is not None:
                raw_stats = compute_iv_error_stats(market, raw_iv)
                set_iv_block_columns(updated, idx, "iv_error_pred_raw", raw_stats)
                eval_cache["pred_raw"][idx] = raw_iv
                raw_true_rows.append(market)
                raw_pred_rows.append(raw_iv)

        calib_stats = None
        if needs_calib:
            calib_params = params_from_row(row, "calib")
            calib_iv_full = None if calib_params is None else safe_reprice_params(calib_params, context, idx)
            calib_iv = (
                None if calib_iv_full is None else apply_eval_selection_to_flat(calib_iv_full, context.eval_selection)
            )
            if calib_iv is not None:
                calib_stats = compute_iv_error_stats(market, calib_iv)
                set_iv_block_columns(updated, idx, "iv_error_calib", calib_stats)
                eval_cache["calib"][idx] = calib_iv
                if bool(updated.loc[idx, "success"]):
                    calib_true_rows.append(market)
                    calib_pred_rows.append(calib_iv)

        if raw_stats is not None and calib_stats is not None:
            set_iv_improvement_columns(updated, idx, compute_iv_error_improvement(raw_stats, calib_stats))

    iv_blocks: dict[str, Any] = {
        "iv_error_pred_raw": None,
        "iv_error_calib": None,
        "iv_error_improvement": None,
    }

    if raw_true_rows:
        iv_blocks["iv_error_pred_raw"] = compute_iv_error_stats(
            np.vstack(raw_true_rows),
            np.vstack(raw_pred_rows),
            col_names=context.eval_selection.col_names,
            include_per_column=True,
        )

    if calib_true_rows:
        iv_blocks["iv_error_calib"] = compute_iv_error_stats(
            np.vstack(calib_true_rows),
            np.vstack(calib_pred_rows),
            col_names=context.eval_selection.col_names,
            include_per_column=True,
        )

    if mode in {"direct_iv2param", "iv2_seed_surrogate_no", "iv2_seed_no"}:
        iv_blocks["iv_error_improvement"] = compute_iv_error_improvement(
            iv_blocks["iv_error_pred_raw"],
            iv_blocks["iv_error_calib"],
        )

    return updated, iv_blocks, eval_cache


def select_rank_buckets(
    ranked_indices: list[int],
    best_count: int,
    middle_count: int,
    worst_count: int,
) -> dict[str, list[int]]:
    best = ranked_indices[: min(best_count, len(ranked_indices))]
    remaining_after_best = ranked_indices[len(best):]

    worst_take = min(worst_count, len(remaining_after_best))
    worst = remaining_after_best[-worst_take:] if worst_take > 0 else []
    middle_pool = remaining_after_best[:-worst_take] if worst_take > 0 else remaining_after_best

    middle_take = min(middle_count, len(middle_pool))
    if middle_take > 0:
        start = (len(middle_pool) - middle_take) // 2
        middle = middle_pool[start:start + middle_take]
    else:
        middle = []

    return {"best": best, "middle": middle, "worst": worst}


def select_plot_indices(
    results_df: pd.DataFrame,
    mode: str,
    eligible_mask: np.ndarray,
) -> list[tuple[int, str, str]]:
    rank_col = "iv_error_pred_raw_rmse" if mode == "direct_iv2param" else "iv_error_calib_rmse"
    if rank_col not in results_df.columns or not np.isfinite(results_df[rank_col]).any():
        return []

    ranked = results_df.copy()
    ranked = ranked[np.asarray(eligible_mask, dtype=bool)]
    ranked = ranked[ranked["success"].fillna(False).astype(bool)]
    ranked = ranked[np.isfinite(ranked[rank_col])]
    if ranked.empty:
        return []

    ordered_indices = ranked.sort_values(rank_col).index.astype(int).tolist()
    buckets = select_rank_buckets(ordered_indices, best_count=1, middle_count=3, worst_count=1)
    selection: list[tuple[int, str, str]] = []

    if buckets["best"]:
        selection.append((int(buckets["best"][0]), "best", "best case"))

    middle_items = buckets["middle"]
    if len(middle_items) == 1:
        selection.append((int(middle_items[0]), "middle", "middle case"))
    else:
        for order, idx in enumerate(middle_items, start=1):
            selection.append((int(idx), f"middle_{order}", "middle case"))

    if buckets["worst"]:
        selection.append((int(buckets["worst"][0]), "worst", "worst case"))

    if mode == "direct_iv2param":
        calib_rank_col = "iv_error_calib_rmse"
        if calib_rank_col in results_df.columns and np.isfinite(results_df[calib_rank_col]).any():
            ranked_calib = results_df.copy()
            ranked_calib = ranked_calib[np.asarray(eligible_mask, dtype=bool)]
            ranked_calib = ranked_calib[ranked_calib["success"].fillna(False).astype(bool)]
            ranked_calib = ranked_calib[np.isfinite(ranked_calib[calib_rank_col])]
            if not ranked_calib.empty:
                worst_after_rescue_idx = int(ranked_calib.sort_values(calib_rank_col).index.astype(int).tolist()[-1])
                selection.append((worst_after_rescue_idx, "worst_after_rescue", "worst after rescue case"))

    return selection


def build_group_iv_blocks(
    results_df: pd.DataFrame,
    context: RunContext,
    eval_cache: dict[str, dict[int, np.ndarray]],
    eligible_mask: np.ndarray,
) -> dict[str, Any]:
    iv_blocks: dict[str, Any] = {
        "iv_error_pred_raw": None,
        "iv_error_calib": None,
        "iv_error_improvement": None,
    }

    selected_indices = [idx for idx, keep in enumerate(np.asarray(eligible_mask, dtype=bool)) if keep]
    if not selected_indices:
        return iv_blocks

    raw_true_rows: list[np.ndarray] = []
    raw_pred_rows: list[np.ndarray] = []
    calib_true_rows: list[np.ndarray] = []
    calib_pred_rows: list[np.ndarray] = []

    for idx in selected_indices:
        market = eval_cache["market"].get(idx)
        if market is None:
            continue

        raw_iv = eval_cache["pred_raw"].get(idx)
        if raw_iv is not None:
            raw_true_rows.append(market)
            raw_pred_rows.append(raw_iv)

        calib_iv = eval_cache["calib"].get(idx)
        if calib_iv is not None and bool(results_df.loc[idx, "success"]):
            calib_true_rows.append(market)
            calib_pred_rows.append(calib_iv)

    if raw_true_rows:
        iv_blocks["iv_error_pred_raw"] = compute_iv_error_stats(
            np.vstack(raw_true_rows),
            np.vstack(raw_pred_rows),
            col_names=context.eval_selection.col_names,
            include_per_column=True,
        )

    if calib_true_rows:
        iv_blocks["iv_error_calib"] = compute_iv_error_stats(
            np.vstack(calib_true_rows),
            np.vstack(calib_pred_rows),
            col_names=context.eval_selection.col_names,
            include_per_column=True,
        )

    if context.args.mode in {"direct_iv2param", "iv2_seed_surrogate_no", "iv2_seed_no"}:
        iv_blocks["iv_error_improvement"] = compute_iv_error_improvement(
            iv_blocks["iv_error_pred_raw"],
            iv_blocks["iv_error_calib"],
        )

    return iv_blocks


def generate_mode_plots(
    results_df: pd.DataFrame,
    context: RunContext,
    eval_cache: dict[str, dict[int, np.ndarray]],
    group_key: str,
    group_label: str,
    eligible_mask: np.ndarray,
) -> list[str]:
    if context.matlab_bundle is None or context.matlab_market is None:
        return []

    selection = select_plot_indices(results_df, context.args.mode, eligible_mask)
    if not selection:
        context.logger.warning(
            "No successful IV-space rows were available for best/middle/worst plotting in group '%s'.",
            group_label,
        )
        return []

    plot_dir = context.plots_dir / "market_iv_best_worst"
    plot_dir.mkdir(parents=True, exist_ok=True)
    selected_dates: list[str] = []

    for row_idx, case_tag, case_label in selection:
        market_flat = eval_cache["market"][row_idx]

        if row_idx not in eval_cache["benchmark"]:
            benchmark_full = safe_reprice_params(context.true_params[row_idx], context, row_idx)
            if benchmark_full is not None:
                benchmark = apply_eval_selection_to_flat(benchmark_full, context.eval_selection)
                eval_cache["benchmark"][row_idx] = benchmark

        overlays = build_mode_surface_overlays(context.args.mode, row_idx, context, eval_cache)
        if not overlays:
            continue

        date_label = pd.to_datetime(results_df.loc[row_idx, "Date"]).strftime("%Y-%m-%d")
        selected_dates.append(str(date_label))
        title = f"{group_label} — {case_label}"
        file_suffix = f"{int(context.eval_year)}_{group_key}_{case_tag}"

        save_multi_surface_wireframe(
            context.ad_nn_m,
            context.eval_selection.tau_arr_selected,
            context.eval_selection.delta_put_axis,
            market_flat,
            overlays,
            plot_dir / f"surface_{file_suffix}.png",
            title,
        )
        save_multi_curves_panel(
            context.ad_nn_m,
            context.eval_selection.tau_arr_selected,
            context.eval_selection.delta_put_axis,
            market_flat,
            overlays,
            plot_dir / f"curves_{file_suffix}.png",
            title,
            date_label,
        )

    return selected_dates


def compute_param_drift(results_df: pd.DataFrame) -> dict[str, Any]:
    ordered = results_df.copy()
    ordered["Date"] = pd.to_datetime(ordered["Date"])
    ordered = ordered.sort_values("Date").reset_index(drop=True)
    success = ordered["success"].fillna(False).astype(bool)
    ordered = ordered[success].reset_index(drop=True)
    if len(ordered) < 2:
        return {"n_points": int(len(ordered)), "n_increments": 0, "per_parameter": {}}

    drift: dict[str, Any] = {
        "n_points": int(len(ordered)),
        "n_increments": int(len(ordered) - 1),
        "per_parameter": {},
    }

    for name in PARAM_NAMES:
        series = ordered[f"{name}_calib"].to_numpy(dtype=np.float64)
        increments = np.diff(series)
        abs_inc = np.abs(increments)

        block: dict[str, Any] = {
            "std_daily_change": float(np.std(increments, ddof=1)) if len(increments) > 1 else float("nan"),
            "total_variation": float(np.sum(abs_inc)),
            "mean_abs_daily_change": float(np.mean(abs_inc)),
            "max_abs_daily_change": float(np.max(abs_inc)),
            "raw_daily_increments": increments.tolist(),
        }

        true_series = ordered[f"{name}_true"].to_numpy(dtype=np.float64)
        true_increments = np.diff(true_series)
        true_abs_inc = np.abs(true_increments)
        block["benchmark_std_daily_change"] = (
            float(np.std(true_increments, ddof=1)) if len(true_increments) > 1 else float("nan")
        )
        block["benchmark_total_variation"] = float(np.sum(true_abs_inc))
        block["benchmark_mean_abs_daily_change"] = float(np.mean(true_abs_inc))
        block["benchmark_max_abs_daily_change"] = float(np.max(true_abs_inc))
        block["drift_rmse_vs_benchmark"] = float(math.sqrt(np.mean(np.square(increments - true_increments))))
        block["tv_ratio_vs_benchmark"] = (
            float(block["total_variation"] / block["benchmark_total_variation"])
            if abs(block["benchmark_total_variation"]) > 1e-12
            else float("nan")
        )
        block["std_ratio_vs_benchmark"] = (
            float(block["std_daily_change"] / block["benchmark_std_daily_change"])
            if np.isfinite(block["std_daily_change"])
            and np.isfinite(block["benchmark_std_daily_change"])
            and abs(block["benchmark_std_daily_change"]) > 1e-12
            else float("nan")
        )
        drift["per_parameter"][name] = block

    return drift


def aggregate_metrics(
    results_df: pd.DataFrame,
    context: RunContext,
    iv_blocks: dict[str, Any],
    total_wall_time_sec: float,
) -> dict[str, Any]:
    success_mask = results_df["success"].fillna(False).astype(bool)
    param_summary: dict[str, Any]

    if success_mask.any():
        y_true = results_df.loc[success_mask, [f"{name}_true" for name in PARAM_NAMES]].to_numpy(dtype=np.float64)
        y_pred = results_df.loc[success_mask, [f"{name}_calib" for name in PARAM_NAMES]].to_numpy(dtype=np.float64)
        scalar = compute_scalar_metrics(y_true, y_pred)
        param_summary = {
            **scalar,
            "per_parameter": compute_per_param_metrics(y_true, y_pred),
            "error_columns": {
                name: summarize_series(results_df.loc[success_mask, f"{name}_err"].to_numpy(dtype=np.float64))
                for name in PARAM_NAMES
            },
        }
    else:
        param_summary = {
            "mse": np.nan,
            "rmse": np.nan,
            "r2": np.nan,
            "mae": np.nan,
            "mape": np.nan,
            "per_parameter": {},
            "error_columns": {},
        }

    timing = {
        "calibration": summarize_timing(results_df["calibration_time_sec"].to_numpy(dtype=np.float64)),
        "seed": summarize_timing(results_df["seed_time_sec"].to_numpy(dtype=np.float64)),
        "rescue": summarize_timing(
            results_df["matlab_rescue_time_sec"].to_numpy(dtype=np.float64)
            if "matlab_rescue_time_sec" in results_df.columns
            else np.zeros(len(results_df), dtype=np.float64)
        ),
        "total_time_seconds": float(total_wall_time_sec),
        "total_time_human": format_duration_human(total_wall_time_sec),
    }
    convergence = {
        "nfev": summarize_series(results_df["nfev"].to_numpy(dtype=np.float64)),
        "njev": summarize_series(results_df["njev"].to_numpy(dtype=np.float64)),
        "success_rate": float(success_mask.mean()) if len(results_df) else float("nan"),
    }
    rescue_tracking: dict[str, Any] = {}
    if "matlab_explosion_detected" in results_df.columns:
        explosion_mask = results_df["matlab_explosion_detected"].apply(
            lambda v: to_bool_or_default(v, default=False)
        ).to_numpy(dtype=bool)
        rescue_attempted_mask = results_df["matlab_rescue_attempted"].apply(
            lambda v: to_bool_or_default(v, default=False)
        ).to_numpy(dtype=bool)
        rescue_accepted_mask = results_df["matlab_rescue_accepted"].apply(
            lambda v: to_bool_or_default(v, default=False)
        ).to_numpy(dtype=bool)
        final_safe_mask = results_df["matlab_final_surface_safe"].apply(
            lambda v: to_bool_or_default(v, default=False)
        ).to_numpy(dtype=bool)
        first_bad_counts = (
            results_df["matlab_first_pass_bad_quote_count"].to_numpy(dtype=np.float64)
            if "matlab_first_pass_bad_quote_count" in results_df.columns
            else np.array([], dtype=np.float64)
        )
        final_bad_counts = (
            results_df["matlab_final_bad_quote_count"].to_numpy(dtype=np.float64)
            if "matlab_final_bad_quote_count" in results_df.columns
            else np.array([], dtype=np.float64)
        )
        rescue_attempt_counts = (
            results_df["matlab_rescue_attempt_count"].to_numpy(dtype=np.float64)
            if "matlab_rescue_attempt_count" in results_df.columns
            else np.array([], dtype=np.float64)
        )
        rescue_times = (
            results_df["matlab_rescue_time_sec"].to_numpy(dtype=np.float64)
            if "matlab_rescue_time_sec" in results_df.columns
            else np.array([], dtype=np.float64)
        )
        rescue_nfev = (
            results_df["matlab_rescue_nfev"].to_numpy(dtype=np.float64)
            if "matlab_rescue_nfev" in results_df.columns
            else np.array([], dtype=np.float64)
        )
        rescue_strategy_series = (
            results_df["matlab_rescue_strategy"].fillna("").astype(str)
            if "matlab_rescue_strategy" in results_df.columns
            else pd.Series([""] * len(results_df))
        )
        masked_rescue_mask = rescue_strategy_series.str.contains("trf_masked_rescue", regex=False).to_numpy(dtype=bool)
        full_rescue_mask = rescue_strategy_series.str.contains("full_unsafe_rescue", regex=False).to_numpy(dtype=bool)
        rescue_tracking = {
            "dates_with_matlab_explosion_first_pass": int(np.sum(explosion_mask)),
            "dates_with_rescue_attempt": int(np.sum(rescue_attempted_mask)),
            "dates_with_rescue_accepted": int(np.sum(rescue_accepted_mask)),
            "dates_with_masked_rescue_attempt": int(np.sum(masked_rescue_mask)),
            "dates_with_full_unsafe_rescue_attempt": int(np.sum(full_rescue_mask)),
            "total_rescue_attempt_count": int(np.nansum(rescue_attempt_counts)) if rescue_attempt_counts.size else 0,
            "total_rescue_time_sec": float(np.nansum(rescue_times)) if rescue_times.size else 0.0,
            "total_rescue_nfev": int(np.nansum(rescue_nfev)) if rescue_nfev.size else 0,
            "dates_final_surface_safe": int(np.sum(final_safe_mask)),
            "dates_final_surface_unsafe": int(len(results_df) - np.sum(final_safe_mask)),
            "first_pass_bad_quotes_total": int(np.nansum(first_bad_counts)) if first_bad_counts.size else 0,
            "final_bad_quotes_total": int(np.nansum(final_bad_counts)) if final_bad_counts.size else 0,
        }

    summary: dict[str, Any] = {
        "mode": context.args.mode,
        "n_dates_total": int(len(results_df)),
        "n_dates_success": int(success_mask.sum()),
        "n_dates_failed": int((~success_mask).sum()),
        "param_error_summary": param_summary,
        "iv_error_pred_raw": iv_blocks.get("iv_error_pred_raw"),
        "iv_error_calib": iv_blocks.get("iv_error_calib"),
        "iv_error_improvement": iv_blocks.get("iv_error_improvement"),
        "evaluation_selection": build_eval_selection_payload(context.eval_selection),
        "timing": timing,
        "convergence": convergence,
        "param_drift": compute_param_drift(results_df),
        "rescue_tracking": rescue_tracking,
    }

    # Keep the original top-level scalar parameter summary for backward compatibility.
    for key in ["mse", "rmse", "r2", "mae", "mape"]:
        summary[key] = param_summary.get(key, np.nan)
    summary["per_parameter"] = param_summary["per_parameter"]

    return summary


def maybe_save_surface_summary(iv_blocks: dict[str, Any], run_dir: Path, filename: str = "surface_fit_summary.json") -> None:
    payload = {key: value for key, value in iv_blocks.items() if value is not None}
    if not payload:
        return
    with (run_dir / filename).open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, default=json_default)


def group_total_time_seconds(results_df: pd.DataFrame) -> float:
    calibration = results_df["calibration_time_sec"].to_numpy(dtype=np.float64) if "calibration_time_sec" in results_df.columns else np.array([], dtype=np.float64)
    seed = results_df["seed_time_sec"].to_numpy(dtype=np.float64) if "seed_time_sec" in results_df.columns else np.array([], dtype=np.float64)
    return float(np.nansum(calibration) + np.nansum(seed))


def save_group_outputs(
    results_df: pd.DataFrame,
    context: RunContext,
    iv_blocks: dict[str, Any],
    plot_selection: list[str],
    group_key: str,
    total_time_seconds: float | None = None,
) -> dict[str, Any]:
    if total_time_seconds is None:
        total_time_seconds = group_total_time_seconds(results_df)
    summary = aggregate_metrics(results_df, context, iv_blocks, float(total_time_seconds))
    summary["plot_selection"] = plot_selection

    if group_key == "overall":
        summary_name = "summary.json"
        compact_name = "summary_compact.json"
        surface_name = "surface_fit_summary.json"
        diag_prefix = mode_output_slug(context.args.mode)
    else:
        summary_name = f"summary_{group_key}.json"
        compact_name = f"summary_compact_{group_key}.json"
        surface_name = f"surface_fit_summary_{group_key}.json"
        diag_prefix = f"{mode_output_slug(context.args.mode)}_{group_key}"

    with (context.run_dir / summary_name).open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, default=json_default)
    context.logger.info("Saved summary: %s", display_path(context.run_dir / summary_name))

    compact_summary = build_compact_summary(results_df, summary)
    with (context.run_dir / compact_name).open("w", encoding="utf-8") as handle:
        json.dump(compact_summary, handle, indent=2, default=json_default)
    context.logger.info("Saved compact summary: %s", display_path(context.run_dir / compact_name))

    maybe_save_surface_summary(iv_blocks, context.run_dir, filename=surface_name)

    success_mask = results_df["success"].fillna(False).astype(bool)
    if success_mask.any():
        y_true = results_df.loc[success_mask, [f"{name}_true" for name in PARAM_NAMES]].to_numpy(dtype=np.float64)
        y_pred = results_df.loc[success_mask, [f"{name}_calib" for name in PARAM_NAMES]].to_numpy(dtype=np.float64)
        save_param_diagnostics(y_true, y_pred, context.plots_dir, diag_prefix)
        context.logger.info("Saved parameter diagnostic plots under: %s", display_path(context.plots_dir))
    else:
        context.logger.warning("No successful calibrations for group '%s'; parameter diagnostic plots were skipped.", group_key)

    return summary


def average_surface_metric_block(
    results_df: pd.DataFrame,
    prefix: str,
    metrics: list[str],
) -> dict[str, Any] | None:
    block: dict[str, Any] = {}
    n_surfaces = 0
    for metric in metrics:
        col = f"{prefix}_{metric}"
        if col not in results_df.columns:
            continue
        vals = results_df[col].to_numpy(dtype=np.float64)
        vals = vals[np.isfinite(vals)]
        if vals.size == 0:
            continue
        if metric == "count":
            block[metric] = float(np.mean(vals))
        else:
            block[metric] = float(np.mean(vals))
        n_surfaces = max(n_surfaces, int(vals.size))
    if not block:
        return None
    block["n_surfaces"] = int(n_surfaces)
    return block


def build_compact_param_drift(full_drift: dict[str, Any]) -> dict[str, Any]:
    core_metrics = [
        "std_daily_change",
        "total_variation",
        "mean_abs_daily_change",
        "max_abs_daily_change",
    ]
    out: dict[str, Any] = {
        "n_points": int(full_drift.get("n_points", 0)),
        "n_increments": int(full_drift.get("n_increments", 0)),
        "per_parameter": {},
        "average_across_parameters": {},
    }

    per_param = full_drift.get("per_parameter", {}) or {}
    for name in PARAM_NAMES:
        block = per_param.get(name)
        if not block:
            continue
        out["per_parameter"][name] = {metric: block.get(metric, np.nan) for metric in core_metrics}

    for metric in core_metrics:
        vals = [
            float(block.get(metric, np.nan))
            for block in out["per_parameter"].values()
            if np.isfinite(float(block.get(metric, np.nan)))
        ]
        out["average_across_parameters"][metric] = float(np.mean(vals)) if vals else float("nan")

    return out


def build_compact_summary(results_df: pd.DataFrame, summary: dict[str, Any]) -> dict[str, Any]:
    timing = summary.get("timing", {}) or {}
    calibration = timing.get("calibration", {}) or {}
    seed = timing.get("seed", {}) or {}
    rescue = timing.get("rescue", {}) or {}

    compact: dict[str, Any] = {
        "mode": summary.get("mode"),
        "n_dates_total": int(summary.get("n_dates_total", 0)),
        "n_dates_success": int(summary.get("n_dates_success", 0)),
        "n_dates_failed": int(summary.get("n_dates_failed", 0)),
        "timing": {
            "calibration_total_seconds": calibration.get("total", np.nan),
            "calibration_total_human": calibration.get("total_human", "nan"),
            "calibration_mean_seconds": calibration.get("mean", np.nan),
            "calibration_mean_human": calibration.get("mean_human", "nan"),
            "seed_total_seconds": seed.get("total", np.nan),
            "seed_total_human": seed.get("total_human", "nan"),
            "seed_mean_seconds": seed.get("mean", np.nan),
            "seed_mean_human": seed.get("mean_human", "nan"),
            "rescue_total_seconds": rescue.get("total", np.nan),
            "rescue_total_human": rescue.get("total_human", "nan"),
            "rescue_mean_seconds": rescue.get("mean", np.nan),
            "rescue_mean_human": rescue.get("mean_human", "nan"),
            "total_time_seconds": timing.get("total_time_seconds", np.nan),
            "total_time_human": timing.get("total_time_human", "nan"),
        },
        "evaluation_selection": summary.get("evaluation_selection", {}),
        "iv_surface_fit_average_per_surface": {},
        "param_drift_average": build_compact_param_drift(summary.get("param_drift", {}) or {}),
        "rescue_tracking": summary.get("rescue_tracking", {}) or {},
    }

    raw_block = average_surface_metric_block(results_df, "iv_error_pred_raw", IV_ERROR_METRICS)
    calib_block = average_surface_metric_block(results_df, "iv_error_calib", IV_ERROR_METRICS)
    improvement_block = average_surface_metric_block(results_df, "iv_error_improvement", IV_IMPROVEMENT_METRICS)

    if raw_block is not None:
        compact["iv_surface_fit_average_per_surface"]["pred_raw"] = raw_block
    if calib_block is not None:
        compact["iv_surface_fit_average_per_surface"]["calibrated"] = calib_block
    if improvement_block is not None:
        compact["iv_surface_fit_average_per_surface"]["improvement"] = improvement_block

    return compact


def build_config_payload(
    args: argparse.Namespace,
    run_dir: Path,
    merged: pd.DataFrame,
    param2iv_bundle: SurrogateBundle | None,
    iv2param_bundle: SurrogateBundle | None,
    matlab_bundle: MatlabBundle | None,
    eval_selection: EvalSelection,
) -> dict[str, Any]:
    payload = {
        "mode": args.mode,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "run_dir": display_path(run_dir),
        "python_executable": Path(sys.executable).name,
        "cwd": display_path(os.getcwd()),
        "args": sanitize_config_value(vars(args)),
        "selected_rows": int(len(merged)),
        "date_min": merged["Date"].min().strftime("%Y-%m-%d"),
        "date_max": merged["Date"].max().strftime("%Y-%m-%d"),
        "param_names": PARAM_NAMES,
        "evaluation_selection": build_eval_selection_payload(eval_selection),
    }
    if args.mode in {"matlab_no", "iv2_seed_no"}:
        payload["matlab_batch"] = {
            "dir": display_path(run_dir / "matlab_batch"),
            "function": BATCH_MATLAB_FUNCTION,
            "market_panel_file": display_path(run_dir / "matlab_batch" / "market_panel.csv"),
            "seed_file": display_path(run_dir / "matlab_batch" / "seed_params.csv") if args.mode == "iv2_seed_no" else "",
            "core_results_file": display_path(run_dir / "matlab_batch" / "batch_core_results.csv"),
            "diagnostics_file": display_path(run_dir / "matlab_batch" / "batch_diagnostics.csv"),
            "cold_start_each_date": bool(args.cold_start_each_date),
        }
    if param2iv_bundle is not None:
        payload["param2iv_run"] = {
            "run_dir": display_path(param2iv_bundle.run_dir),
            "model_path": display_path(param2iv_bundle.model_path),
            "meta_path": display_path(param2iv_bundle.meta_path),
            "mapping": param2iv_bundle.mapping,
        }
    if iv2param_bundle is not None:
        payload["iv2param_run"] = {
            "run_dir": display_path(iv2param_bundle.run_dir),
            "model_path": display_path(iv2param_bundle.model_path),
            "meta_path": display_path(iv2param_bundle.meta_path),
            "mapping": iv2param_bundle.mapping,
        }
    if matlab_bundle is not None:
        payload["iv_evaluation_grid"] = {
            "n_quotes": len(matlab_bundle.eval_col_names),
            "tau": matlab_bundle.tau_arr.tolist(),
            "delta_put_axis": matlab_bundle.delta_put_axis.tolist(),
            "source_cols": matlab_bundle.source_cols,
            "eval_col_names": matlab_bundle.eval_col_names,
        }
    return payload


def init_matlab_bundle(
    args: argparse.Namespace,
    logger: logging.Logger,
    ad_nn_m: Any,
    merged: pd.DataFrame,
    param2iv_bundle: SurrogateBundle | None,
    iv2param_bundle: SurrogateBundle | None,
) -> tuple[MatlabBundle, np.ndarray, np.ndarray]:
    source_cols: list[str]
    if param2iv_bundle is not None:
        source_cols = param2iv_bundle.output_cols_train
    elif iv2param_bundle is not None:
        source_cols = iv2param_bundle.feature_cols_train
    else:
        source_cols = [col for col in merged.columns if isinstance(col, str) and col.startswith("IV_tau_")]

    # Build the MATLAB market panel from the same column order that drives the
    # surrogate. This keeps Python residuals and MATLAB repricing on one grid.
    matlab_market, tau_arr, delta_row, delta_put_axis, eval_col_names, matlab_market_unsorted = build_matlab_market_from_cols(
        merged, source_cols, ad_nn_m
    )

    import matlab.engine  # imported lazily so non-MATLAB modes stay lightweight

    logger.info("Starting MATLAB engine for repricing and benchmark calibration.")
    eng = matlab.engine.start_matlab()
    matlab_dir = str(Path(args.matlab_dir).expanduser().resolve())
    if args.matlab_genpath:
        eng.addpath(eng.genpath(matlab_dir), nargout=0)
        logger.info("MATLAB addpath(genpath(%s))", display_path(matlab_dir))
    else:
        eng.addpath(matlab_dir, nargout=0)
        logger.info("MATLAB addpath(%s)", display_path(matlab_dir))

    bundle = MatlabBundle(
        engine=eng,
        tau_arr=tau_arr,
        delta_row_for_matlab=delta_row,
        delta_put_axis=delta_put_axis,
        max_iters=int(args.matlab_max_iters),
        source_cols=source_cols,
        eval_col_names=eval_col_names,
    )
    return bundle, matlab_market, matlab_market_unsorted


def run_one_date(
    context: RunContext,
    row_idx: int,
    previous_calibrated: np.ndarray | None,
) -> tuple[dict[str, Any], np.ndarray | None]:
    args = context.args
    mode = args.mode
    date_value = context.merged.iloc[row_idx]["Date"]
    row = build_result_row_template(date_value, mode)

    true_params = context.true_params[row_idx].astype(np.float64)
    for idx, name in enumerate(PARAM_NAMES):
        row[f"{name}_true"] = float(true_params[idx])

    if mode in {"surrogate_no", "iv2_seed_surrogate_no"}:
        if context.param2iv_market is None or context.param2iv_bundle is None:
            raise RuntimeError("param2iv market grid is required for surrogate numerical-optimization mode.")
        objective_market = context.param2iv_market[row_idx]
        seed_market = objective_market
        tau_for_seed, _ = extract_rectangular_grid(context.param2iv_bundle.output_cols_train, context.ad_nn_m)
    elif mode in {"matlab_no", "iv2_seed_no"}:
        if context.matlab_market is None or context.matlab_bundle is None:
            raise RuntimeError("MATLAB market grid is required for numerical benchmark mode.")
        objective_market = context.matlab_market[row_idx]
        seed_market = objective_market
        tau_for_seed = context.matlab_bundle.tau_arr
    elif mode == "direct_iv2param":
        if context.iv2param_market is None or context.iv2param_bundle is None:
            raise RuntimeError("iv2param market grid is required for direct iv2param mode.")
        objective_market = context.iv2param_market[row_idx]
        seed_market = objective_market
        tau_for_seed, _ = extract_rectangular_grid(context.iv2param_bundle.feature_cols_train, context.ad_nn_m)
    else:  # pragma: no cover - guarded by argparse choices
        raise ValueError(f"Unsupported mode: {mode}")

    lower, upper = build_daily_bounds(seed_market, rho_upper=float(args.rho_upper),
                                      v0_lower_factor=float(args.v0_lower_factor))

    raw_pred: np.ndarray | None = None
    final_params: np.ndarray | None = None
    seed_params: np.ndarray | None = None
    seed_source = ""
    seed_time_sec = float("nan")
    solver_success = True

    if mode == "direct_iv2param":
        if context.matlab_market is None:
            raise RuntimeError("MATLAB market grid is required for direct iv2param safety checks.")

        t0 = time.perf_counter()
        raw_pred = forward_iv2param(objective_market, context.iv2param_bundle)
        calibration_time = time.perf_counter() - t0
        direct_params = clip_params_to_bounds(raw_pred, lower, upper)
        final_params = direct_params.copy()
        market_selected = apply_eval_selection_to_flat(context.matlab_market[row_idx], context.eval_selection)
        direct_surface_full = raw_reprice_params(final_params, context, row_idx)
        direct_surface_selected = (
            None
            if direct_surface_full is None
            else apply_eval_selection_to_flat(direct_surface_full, context.eval_selection)
        )
        first_pass_safety = assess_matlab_candidate_safety(
            market_selected,
            direct_surface_selected,
            context.eval_selection,
        )
        first_pass_stats = first_pass_safety["stats"]
        row["seed_source"] = "iv2param_direct"
        row["solver_algorithm"] = "direct_inverse"
        row["seed_time_sec"] = 0.0
        row["calibration_time_sec"] = float(calibration_time)
        row["nfev"] = 1
        row["njev"] = 0
        row["status"] = "direct"
        row["message"] = f"iv2param direct prediction; {format_safety_summary(first_pass_safety)}"
        row["objective_resnorm"] = float(first_pass_stats["mse"] * first_pass_stats["count"])
        row["objective_rmse_iv"] = float(first_pass_stats["rmse"])
        row["matlab_explosion_detected"] = bool(first_pass_safety["numerical"]["bad_count"] > 0)
        row["matlab_first_pass_bad_quote_count"] = int(first_pass_safety["bad_count"])
        row["matlab_first_pass_bad_quote_fraction"] = float(first_pass_safety["bad_fraction"])
        row["matlab_rescue_attempted"] = False
        row["matlab_rescue_accepted"] = False
        row["matlab_rescue_attempt_count"] = 0
        row["matlab_rescue_time_sec"] = 0.0
        row["matlab_rescue_nfev"] = 0
        row["matlab_rescue_strategy"] = ""
        row["matlab_final_bad_quote_count"] = int(first_pass_safety["bad_count"])
        row["matlab_final_bad_quote_fraction"] = float(first_pass_safety["bad_fraction"])
        row["matlab_final_surface_safe"] = bool(first_pass_safety["is_safe"])

        if not bool(first_pass_safety["is_safe"]):
            solver_success = False
            rescue_candidates = build_direct_iv_rescue_seed_candidates(
                direct_params=direct_params,
                previous_calibrated=previous_calibrated,
                seed_market=seed_market,
                tau_for_seed=tau_for_seed,
                lower=lower,
                upper=upper,
            )
            best_rescue: dict[str, Any] | None = None
            for rescue_label, rescue_seed in rescue_candidates:
                t_rescue = time.perf_counter()
                try:
                    rescue_result, rescue_strategy, rescue_nfev = run_direct_iv_matlab_rescue(
                        target=context.matlab_market[row_idx],
                        context=context,
                        row_idx=row_idx,
                        seed_params=rescue_seed,
                        lower=lower,
                        upper=upper,
                        args=args,
                    )
                except Exception as exc:
                    rescue_elapsed = time.perf_counter() - t_rescue
                    record_rescue_attempt(
                        row,
                        rescue_elapsed,
                        0,
                        f"lm_direct_iv_rescue_exception:{rescue_label}",
                    )
                    context.logger.warning(
                        "Direct IV rescue failed for %s from %s seed: %s",
                        row["Date"],
                        rescue_label,
                        exc,
                    )
                    continue

                rescue_elapsed = time.perf_counter() - t_rescue
                rescue_strategy_label = f"{rescue_strategy}:{rescue_label}"
                record_rescue_attempt(row, rescue_elapsed, int(rescue_nfev), rescue_strategy_label)

                rescue_params = latent_to_params(np.asarray(rescue_result.x, dtype=np.float64), lower, upper)
                rescue_resid = np.asarray(rescue_result.fun, dtype=np.float64)
                rescue_surface_full = raw_reprice_params(rescue_params, context, row_idx)
                rescue_surface_selected = (
                    None
                    if rescue_surface_full is None
                    else apply_eval_selection_to_flat(rescue_surface_full, context.eval_selection)
                )
                rescue_safety = assess_matlab_candidate_safety(
                    market_selected,
                    rescue_surface_selected,
                    context.eval_selection,
                )
                rescue_rmse = float(rescue_safety["stats"]["rmse"])
                rescue_key = (int(rescue_safety["bad_count"]), rescue_rmse)
                if best_rescue is None or rescue_key < best_rescue["key"]:
                    best_rescue = {
                        "key": rescue_key,
                        "result": rescue_result,
                        "strategy": rescue_strategy_label,
                        "params": rescue_params,
                        "resid": rescue_resid,
                        "safety": rescue_safety,
                    }

                rescue_objective_rmse = residual_rmse(rescue_resid)
                rescue_objective_ok = bool(
                    np.isfinite(rescue_objective_rmse)
                    and rescue_objective_rmse <= SURROGATE_FIRSTPASS_OBJECTIVE_MAX
                )
                rescue_params_ok = params_within_bounds(rescue_params, lower, upper)
                if (
                    bool(rescue_result.success)
                    and rescue_objective_ok
                    and rescue_params_ok
                    and rescue_safety["is_safe"]
                ):
                    final_params = rescue_params
                    solver_success = True
                    row["solver_algorithm"] = rescue_strategy_label
                    row["status"] = int(rescue_result.status)
                    row["matlab_rescue_accepted"] = True
                    row["matlab_final_bad_quote_count"] = int(rescue_safety["bad_count"])
                    row["matlab_final_bad_quote_fraction"] = float(rescue_safety["bad_fraction"])
                    row["matlab_final_surface_safe"] = bool(rescue_safety["is_safe"])
                    row["objective_resnorm"] = float(np.sum(np.square(rescue_resid)))
                    row["objective_rmse_iv"] = rescue_objective_rmse
                    row["message"] = (
                        f"{rescue_strategy_label}: rescued direct inverse prediction "
                        f"after {int(row['matlab_rescue_attempt_count'])} rescue attempt(s); "
                        f"first_pass[{format_safety_summary(first_pass_safety)}] "
                        f"final[{format_safety_summary(rescue_safety)}]"
                    )
                    break

            if not to_bool_or_default(row.get("matlab_rescue_accepted"), default=False):
                if best_rescue is not None:
                    final_params = np.asarray(best_rescue["params"], dtype=np.float64)
                    rescue_resid = np.asarray(best_rescue["resid"], dtype=np.float64)
                    rescue_safety = best_rescue["safety"]
                    row["matlab_final_bad_quote_count"] = int(rescue_safety["bad_count"])
                    row["matlab_final_bad_quote_fraction"] = float(rescue_safety["bad_fraction"])
                    row["matlab_final_surface_safe"] = bool(rescue_safety["is_safe"])
                    row["objective_resnorm"] = float(np.sum(np.square(rescue_resid)))
                    row["objective_rmse_iv"] = residual_rmse(rescue_resid)
                    row["solver_algorithm"] = (
                        "direct_iv_unsafe_shape"
                        if not bool(rescue_safety["shape"]["is_safe"])
                        else "direct_iv_unsafe"
                    )
                    row["status"] = "unsafe"
                    row["message"] = (
                        f"{row['solver_algorithm']}: direct_iv_rescue_failed "
                        f"after {int(row['matlab_rescue_attempt_count'])} rescue attempt(s); "
                        f"first_pass[{format_safety_summary(first_pass_safety)}] "
                        f"best_rescue[{format_safety_summary(rescue_safety)}]"
                    )
                else:
                    row["solver_algorithm"] = (
                        "direct_iv_unsafe_shape"
                        if not bool(first_pass_safety["shape"]["is_safe"])
                        else "direct_iv_unsafe"
                    )
                    row["status"] = "unsafe"
                    row["message"] = (
                        f"{row['solver_algorithm']}: direct_iv_rescue_unavailable "
                        f"first_pass[{format_safety_summary(first_pass_safety)}]"
                    )
    else:
        if mode in {"iv2_seed_surrogate_no", "iv2_seed_no"}:
            t_seed = time.perf_counter()
            raw_pred = forward_iv2param(context.iv2param_market[row_idx], context.iv2param_bundle)
            seed_time_sec = time.perf_counter() - t_seed
            seed_params = clip_params_to_bounds(raw_pred, lower, upper)
            seed_source = "iv2param"
        elif previous_calibrated is None:
            seed_params = build_feller_seed_from_market_surface(seed_market, tau_for_seed, lower, upper)
            seed_source = "feller"
            seed_time_sec = 0.0
        else:
            seed_params = clip_params_to_bounds(previous_calibrated, lower, upper)
            seed_source = "previous_calibrated"
            seed_time_sec = 0.0

        if mode in {"surrogate_no", "iv2_seed_surrogate_no"}:
            target = objective_market.copy()
            market_selected = apply_eval_selection_to_flat(context.matlab_market[row_idx], context.eval_selection)
            # Sequential direct calibration modes keep reusing the previous
            # successful calibrated params. If one day fails, the last successful
            # state is retained and reused as the next fallback warm start.
            t_cal = time.perf_counter()
            result, solve_strategy, total_nfev = solve_surrogate_calibration(
                target=target,
                bundle=context.param2iv_bundle,
                seed_params=seed_params,
                lower=lower,
                upper=upper,
                args=args,
                row_idx=row_idx,
            )
            calibration_time = time.perf_counter() - t_cal
            raw_params = np.asarray(result.x, dtype=np.float64)
            final_params = clip_params_to_bounds(raw_params, lower, upper)
            final_resid = np.asarray(result.fun, dtype=np.float64)
            solver_success = bool(result.success)
            row["seed_source"] = seed_source
            row["solver_algorithm"] = solve_strategy
            row["seed_time_sec"] = float(seed_time_sec)
            row["calibration_time_sec"] = float(calibration_time)
            row["nfev"] = int(total_nfev)
            row["njev"] = np.nan if getattr(result, "njev", None) is None else int(result.njev)
            row["status"] = int(result.status)
            row["message"] = f"{solve_strategy}: {' '.join(str(result.message).split())}"
            if final_resid.size:
                row["objective_resnorm"] = float(np.sum(np.square(final_resid)))
                row["objective_rmse_iv"] = float(math.sqrt(np.mean(np.square(final_resid))))

            objective_ok = bool(
                np.isfinite(row["objective_rmse_iv"])
                and float(row["objective_rmse_iv"]) <= SURROGATE_FIRSTPASS_OBJECTIVE_MAX
            )
            params_ok = params_within_bounds(raw_params, lower, upper)
            matlab_surface_full = raw_reprice_params(final_params, context, row_idx)
            matlab_surface_selected = (
                None
                if matlab_surface_full is None
                else apply_eval_selection_to_flat(matlab_surface_full, context.eval_selection)
            )
            first_pass_safety = assess_matlab_candidate_safety(
                market_selected,
                matlab_surface_selected,
                context.eval_selection,
            )
            row["matlab_explosion_detected"] = bool(first_pass_safety["numerical"]["bad_count"] > 0)
            row["matlab_first_pass_bad_quote_count"] = int(first_pass_safety["bad_count"])
            row["matlab_first_pass_bad_quote_fraction"] = float(first_pass_safety["bad_fraction"])
            row["matlab_rescue_attempted"] = False
            row["matlab_rescue_accepted"] = False
            row["matlab_rescue_attempt_count"] = 0
            row["matlab_rescue_time_sec"] = 0.0
            row["matlab_rescue_nfev"] = 0
            row["matlab_rescue_strategy"] = ""
            row["matlab_final_bad_quote_count"] = int(first_pass_safety["bad_count"])
            row["matlab_final_bad_quote_fraction"] = float(first_pass_safety["bad_fraction"])
            row["matlab_final_surface_safe"] = bool(first_pass_safety["is_safe"])

            if not (solver_success and objective_ok and params_ok and first_pass_safety["is_safe"]):
                rescue_attempted = False
                rescue_safety = first_pass_safety
                if first_pass_safety["has_small_bad_set"]:
                    rescue_attempted = True
                    row["matlab_rescue_attempted"] = True
                    good_mask = ~np.asarray(first_pass_safety["bad_mask"], dtype=bool)
                    rescue_seed = final_params.copy()
                    prior_center = (
                        np.asarray(previous_calibrated, dtype=np.float64)
                        if previous_calibrated is not None
                        else np.asarray(seed_params, dtype=np.float64)
                    )
                    t_rescue = time.perf_counter()
                    rescue_result, rescue_strategy, rescue_nfev = run_masked_rescue_calibration(
                        target_full=target,
                        good_mask=good_mask,
                        bundle=context.param2iv_bundle,
                        seed_params=rescue_seed,
                        lower=lower,
                        upper=upper,
                        args=args,
                        eval_selection=context.eval_selection,
                        prior_center=prior_center,
                    )
                    rescue_elapsed = time.perf_counter() - t_rescue
                    record_rescue_attempt(row, rescue_elapsed, int(rescue_nfev), rescue_strategy)

                    rescue_raw_params = np.asarray(rescue_result.x, dtype=np.float64)
                    rescue_params = clip_params_to_bounds(rescue_raw_params, lower, upper)
                    rescue_resid = np.asarray(rescue_result.fun, dtype=np.float64)
                    rescue_surface_full = raw_reprice_params(rescue_params, context, row_idx)
                    rescue_surface_selected = (
                        None
                        if rescue_surface_full is None
                        else apply_eval_selection_to_flat(rescue_surface_full, context.eval_selection)
                    )
                    rescue_safety = assess_matlab_candidate_safety(
                        market_selected,
                        rescue_surface_selected,
                        context.eval_selection,
                    )
                    row["matlab_final_bad_quote_count"] = int(rescue_safety["bad_count"])
                    row["matlab_final_bad_quote_fraction"] = float(rescue_safety["bad_fraction"])
                    row["matlab_final_surface_safe"] = bool(rescue_safety["is_safe"])

                    final_params = rescue_params
                    final_resid = rescue_resid
                    if final_resid.size:
                        row["objective_resnorm"] = float(np.sum(np.square(final_resid)))
                        row["objective_rmse_iv"] = float(math.sqrt(np.mean(np.square(final_resid))))

                    rescue_objective_ok = bool(
                        np.isfinite(row["objective_rmse_iv"])
                        and float(row["objective_rmse_iv"]) <= SURROGATE_FIRSTPASS_OBJECTIVE_MAX
                    )
                    rescue_params_ok = params_within_bounds(rescue_raw_params, lower, upper)
                    if bool(rescue_result.success) and rescue_objective_ok and rescue_params_ok and rescue_safety["is_safe"]:
                        solver_success = True
                        row["solver_algorithm"] = rescue_strategy
                        row["status"] = int(rescue_result.status)
                        row["matlab_rescue_accepted"] = True
                        row["message"] = (
                            f"{rescue_strategy}: rescued after first pass "
                            f"({format_safety_summary(first_pass_safety)})"
                        )
                    else:
                        solver_success = False
                        row["solver_algorithm"] = (
                            "surrogate_unsafe_shape"
                            if not bool(rescue_safety["shape"]["is_safe"])
                            else "surrogate_unsafe"
                        )
                        row["status"] = "unsafe"
                        row["message"] = (
                            f"{row['solver_algorithm']}: rescue_failed "
                            f"first_pass[{format_safety_summary(first_pass_safety)}] "
                            f"rescue[{format_safety_summary(rescue_safety)}]"
                        )

                remaining_full_rescue_attempts = max(
                    int(getattr(args, "unsafe_rescue_max_attempts", 0) or 0)
                    - int(row.get("matlab_rescue_attempt_count", 0) or 0),
                    0,
                )
                if (
                    remaining_full_rescue_attempts > 0
                    and not to_bool_or_default(row.get("matlab_rescue_accepted"), default=False)
                ):
                    rescue_attempted = True
                    rescue_candidates = build_unsafe_rescue_seed_candidates(
                        seed_params=seed_params,
                        final_params=final_params,
                        previous_calibrated=previous_calibrated,
                        seed_market=seed_market,
                        tau_for_seed=tau_for_seed,
                        lower=lower,
                        upper=upper,
                        max_attempts=remaining_full_rescue_attempts,
                        row_idx=row_idx,
                    )
                    best_rescue: dict[str, Any] | None = None
                    for rescue_label, rescue_seed in rescue_candidates:
                        t_rescue = time.perf_counter()
                        full_rescue_result, full_rescue_strategy, full_rescue_nfev = run_full_surface_unsafe_rescue(
                            target=target,
                            bundle=context.param2iv_bundle,
                            seed_params=rescue_seed,
                            lower=lower,
                            upper=upper,
                            args=args,
                            row_idx=row_idx,
                        )
                        rescue_elapsed = time.perf_counter() - t_rescue
                        rescue_strategy_label = f"{full_rescue_strategy}:{rescue_label}"
                        record_rescue_attempt(
                            row,
                            rescue_elapsed,
                            int(full_rescue_nfev),
                            rescue_strategy_label,
                        )

                        rescue_raw_params = np.asarray(full_rescue_result.x, dtype=np.float64)
                        rescue_params = clip_params_to_bounds(rescue_raw_params, lower, upper)
                        rescue_resid = np.asarray(full_rescue_result.fun, dtype=np.float64)
                        rescue_surface_full = raw_reprice_params(rescue_params, context, row_idx)
                        rescue_surface_selected = (
                            None
                            if rescue_surface_full is None
                            else apply_eval_selection_to_flat(rescue_surface_full, context.eval_selection)
                        )
                        rescue_safety = assess_matlab_candidate_safety(
                            market_selected,
                            rescue_surface_selected,
                            context.eval_selection,
                        )
                        rescue_rmse = float(rescue_safety["stats"]["rmse"])
                        rescue_key = (int(rescue_safety["bad_count"]), rescue_rmse)
                        if best_rescue is None or rescue_key < best_rescue["key"]:
                            best_rescue = {
                                "key": rescue_key,
                                "result": full_rescue_result,
                                "strategy": rescue_strategy_label,
                                "raw_params": rescue_raw_params,
                                "params": rescue_params,
                                "resid": rescue_resid,
                                "safety": rescue_safety,
                            }

                        rescue_objective_rmse = (
                            float(math.sqrt(np.mean(np.square(rescue_resid)))) if rescue_resid.size else float("nan")
                        )
                        rescue_objective_ok = bool(
                            np.isfinite(rescue_objective_rmse)
                            and rescue_objective_rmse <= SURROGATE_FIRSTPASS_OBJECTIVE_MAX
                        )
                        rescue_params_ok = params_within_bounds(rescue_raw_params, lower, upper)
                        if (
                            bool(full_rescue_result.success)
                            and rescue_objective_ok
                            and rescue_params_ok
                            and rescue_safety["is_safe"]
                        ):
                            final_params = rescue_params
                            final_resid = rescue_resid
                            solver_success = True
                            row["solver_algorithm"] = rescue_strategy_label
                            row["status"] = int(full_rescue_result.status)
                            row["matlab_rescue_accepted"] = True
                            row["matlab_final_bad_quote_count"] = int(rescue_safety["bad_count"])
                            row["matlab_final_bad_quote_fraction"] = float(rescue_safety["bad_fraction"])
                            row["matlab_final_surface_safe"] = bool(rescue_safety["is_safe"])
                            if final_resid.size:
                                row["objective_resnorm"] = float(np.sum(np.square(final_resid)))
                                row["objective_rmse_iv"] = rescue_objective_rmse
                            row["message"] = (
                                f"{rescue_strategy_label}: rescued unsafe first pass "
                                f"after {int(row['matlab_rescue_attempt_count'])} rescue attempt(s); "
                                f"first_pass[{format_safety_summary(first_pass_safety)}] "
                                f"final[{format_safety_summary(rescue_safety)}]"
                            )
                            break

                    if (
                        best_rescue is not None
                        and not to_bool_or_default(row.get("matlab_rescue_accepted"), default=False)
                    ):
                        final_params = np.asarray(best_rescue["params"], dtype=np.float64)
                        final_resid = np.asarray(best_rescue["resid"], dtype=np.float64)
                        rescue_safety = best_rescue["safety"]
                        row["matlab_final_bad_quote_count"] = int(rescue_safety["bad_count"])
                        row["matlab_final_bad_quote_fraction"] = float(rescue_safety["bad_fraction"])
                        row["matlab_final_surface_safe"] = bool(rescue_safety["is_safe"])
                        if final_resid.size:
                            row["objective_resnorm"] = float(np.sum(np.square(final_resid)))
                            row["objective_rmse_iv"] = float(math.sqrt(np.mean(np.square(final_resid))))
                        solver_success = False
                        row["solver_algorithm"] = (
                            "surrogate_unsafe_shape"
                            if not bool(rescue_safety["shape"]["is_safe"])
                            else "surrogate_unsafe"
                        )
                        row["status"] = "unsafe"
                        row["message"] = (
                            f"{row['solver_algorithm']}: full_unsafe_rescue_failed "
                            f"after {int(row['matlab_rescue_attempt_count'])} rescue attempt(s); "
                            f"first_pass[{format_safety_summary(first_pass_safety)}] "
                            f"best_rescue[{format_safety_summary(rescue_safety)}]"
                        )

                if not rescue_attempted:
                    solver_success = False
                    row["solver_algorithm"] = (
                        "surrogate_unsafe_shape"
                        if not bool(first_pass_safety["shape"]["is_safe"])
                        else "surrogate_unsafe"
                    )
                    row["status"] = "unsafe"
                    row["message"] = (
                        f"{row['solver_algorithm']}: first_pass_failed "
                        f"objective_ok={objective_ok} params_ok={params_ok} "
                        f"{format_safety_summary(first_pass_safety)}"
                    )

        else:
            latent0 = params_to_latent(seed_params, lower, upper)
            target = objective_market.copy()
            market_iv_unsorted = context.matlab_market_unsorted[row_idx]
            S0_row, rd_vec_row, rf_vec_row = extract_spot_rates_for_row(
                context.merged, row_idx, context.matlab_bundle.tau_arr
            )

            def residual_fn(latent: np.ndarray) -> np.ndarray:
                params = latent_to_params(latent, lower, upper)
                try:
                    pred = forward_matlab_surface(
                        params,
                        context.matlab_bundle,
                        context.ad_nn_m,
                        market_iv_unsorted,
                        S0_row,
                        rd_vec_row,
                        rf_vec_row,
                    )
                except Exception:
                    return np.full(target.shape, PENALTY_VALUE, dtype=np.float64)
                pred = finite_or_penalty(pred, target.shape)
                return pred - target

            t_cal = time.perf_counter()
            result = run_solver(residual_fn, latent0, args)
            calibration_time = time.perf_counter() - t_cal

            final_params = latent_to_params(result.x, lower, upper)
            final_resid = np.asarray(result.fun, dtype=np.float64)
            solver_success = bool(result.success)
            row["seed_source"] = seed_source
            row["seed_time_sec"] = float(seed_time_sec)
            row["calibration_time_sec"] = float(calibration_time)
            row["nfev"] = int(result.nfev)
            row["njev"] = np.nan if getattr(result, "njev", None) is None else int(result.njev)
            row["status"] = int(result.status)
            row["message"] = " ".join(str(result.message).split())
            if final_resid.size:
                row["objective_resnorm"] = float(np.sum(np.square(final_resid)))
                row["objective_rmse_iv"] = float(math.sqrt(np.mean(np.square(final_resid))))

    if raw_pred is not None:
        for idx, name in enumerate(PARAM_NAMES):
            row[f"{name}_pred_raw"] = float(raw_pred[idx])

    if final_params is None or not np.isfinite(final_params).all():
        row["success"] = False
        row["message"] = row["message"] or "Non-finite final parameters"
        return row, previous_calibrated

    final_params = clip_params_to_bounds(final_params, lower, upper)
    for idx, name in enumerate(PARAM_NAMES):
        row[f"{name}_calib"] = float(final_params[idx])
        row[f"{name}_err"] = float(final_params[idx] - true_params[idx])

    finite_checks = [
        solver_success,
        np.isfinite(row.get("calibration_time_sec", np.nan)),
        np.isfinite(np.asarray(final_params, dtype=np.float64)).all(),
    ]
    if mode != "direct_iv2param":
        finite_checks.append(np.isfinite(row.get("objective_rmse_iv", np.nan)))

    row["success"] = bool(all(finite_checks))
    if not row["success"] and not row["message"]:
        row["message"] = "Non-finite calibration outputs"

    next_previous = (
        final_params
        if row["success"] and mode in {"direct_iv2param", "surrogate_no", "iv2_seed_surrogate_no", "matlab_no"}
        else previous_calibrated
    )
    return row, next_previous


def run_all(context: RunContext) -> pd.DataFrame:
    if context.args.mode in {"matlab_no", "iv2_seed_no"}:
        # Exact numerical benchmark modes are handled in MATLAB batch form.
        return run_matlab_batch_calibration(context)

    rows: list[dict[str, Any]] = []
    previous_calibrated: np.ndarray | None = None

    for idx in range(len(context.merged)):
        date_label = context.merged.iloc[idx]["Date"].strftime("%Y-%m-%d")
        context.logger.info("Calibrating %s (%d/%d)", date_label, idx + 1, len(context.merged))
        try:
            row, previous_calibrated = run_one_date(context, idx, previous_calibrated)
        except Exception as exc:
            context.logger.error("Date %s failed: %s", date_label, exc)
            context.logger.debug(traceback.format_exc())
            row = build_result_row_template(context.merged.iloc[idx]["Date"], context.args.mode)
            for param_idx, name in enumerate(PARAM_NAMES):
                row[f"{name}_true"] = float(context.true_params[idx, param_idx])
            row["message"] = f"{type(exc).__name__}: {exc}"
            row["status"] = "exception"
            row["seed_source"] = "none"
        rows.append(row)

    return pd.DataFrame(rows)


def main() -> None:
    args = parse_args()
    ensure_mode_requirements(args)

    torch.set_num_threads(1)
    np.random.seed(123)

    ad_nn_m = import_ad_nn_m()

    run_dir, plots_dir = create_run_dir(args)
    logger = setup_logging(run_dir)
    logger.info("Run directory: %s", display_path(run_dir))
    logger.info("Python executable: %s", Path(sys.executable).name)
    logger.info("Mode: %s", args.mode)

    merged = load_market_eval_data(args)
    merged = filter_dates(merged, args)
    eval_year = infer_eval_year(args, merged)
    logger.info(
        "Selected %d rows spanning %s to %s.",
        len(merged),
        merged["Date"].min().strftime("%Y-%m-%d"),
        merged["Date"].max().strftime("%Y-%m-%d"),
    )
    logger.info("Evaluation year resolved to %d.", eval_year)

    true_params = merged[PARAM_NAMES].to_numpy(dtype=np.float64)
    dates = merged["Date"].dt.strftime("%Y-%m-%d").to_numpy()

    param2iv_bundle = None
    iv2param_bundle = None
    if args.param2iv_run_dir:
        param2iv_bundle = load_surrogate_bundle(args.param2iv_run_dir, "param2iv", ad_nn_m)
        logger.info("Loaded param2iv run: %s", display_path(param2iv_bundle.run_dir))
    if args.iv2param_run_dir:
        iv2param_bundle = load_surrogate_bundle(args.iv2param_run_dir, "iv2param", ad_nn_m)
        logger.info("Loaded iv2param run: %s", display_path(iv2param_bundle.run_dir))

    param2iv_market = None
    if param2iv_bundle is not None:
        param2iv_market = align_iv_surface_to_model_grid(merged, param2iv_bundle.output_cols_train, ad_nn_m)

    iv2param_market = None
    if iv2param_bundle is not None:
        iv2param_market = align_iv_surface_to_model_grid(merged, iv2param_bundle.feature_cols_train, ad_nn_m)

    matlab_bundle, matlab_market, matlab_market_unsorted = init_matlab_bundle(
        args=args,
        logger=logger,
        ad_nn_m=ad_nn_m,
        merged=merged,
        param2iv_bundle=param2iv_bundle,
        iv2param_bundle=iv2param_bundle,
    )

    eval_selection = build_eval_selection(args.eval_maturities, matlab_bundle)
    logger.info(
        "Evaluation maturities resolved to: %s (%d of %d quotes).",
        ", ".join(tau_to_label(tau) for tau in eval_selection.tau_arr_selected),
        len(eval_selection.col_indices),
        len(matlab_bundle.eval_col_names),
    )

    config_payload = build_config_payload(
        args,
        run_dir,
        merged,
        param2iv_bundle,
        iv2param_bundle,
        matlab_bundle,
        eval_selection,
    )
    with (run_dir / "config.json").open("w", encoding="utf-8") as handle:
        json.dump(config_payload, handle, indent=2, default=json_default)

    context = RunContext(
        ad_nn_m=ad_nn_m,
        args=args,
        logger=logger,
        run_dir=run_dir,
        plots_dir=plots_dir,
        merged=merged,
        true_params=true_params,
        dates=dates,
        param2iv_bundle=param2iv_bundle,
        iv2param_bundle=iv2param_bundle,
        param2iv_market=param2iv_market,
        iv2param_market=iv2param_market,
        matlab_market=matlab_market,
        matlab_market_unsorted=matlab_market_unsorted,
        matlab_bundle=matlab_bundle,
        eval_selection=eval_selection,
        eval_year=eval_year,
    )

    total_start = time.perf_counter()
    summary: dict[str, Any] | None = None
    try:
        results_df = run_all(context)
        results_df, iv_blocks, eval_cache = evaluate_iv_space_and_update_results(results_df, context)
        total_wall_time_sec = time.perf_counter() - total_start
        groups = build_eval_groups(eval_year, context.merged["Date"])
        for group_key, group_label, group_mask in groups:
            if not np.asarray(group_mask, dtype=bool).any():
                logger.warning("Skipping group '%s' because it contains no dates.", group_label)
                continue

            group_df = results_df.loc[np.asarray(group_mask, dtype=bool)].reset_index(drop=True)
            group_iv_blocks = iv_blocks if group_key == "overall" else build_group_iv_blocks(
                results_df,
                context,
                eval_cache,
                group_mask,
            )
            plot_selection = generate_mode_plots(results_df, context, eval_cache, group_key, group_label, group_mask)
            group_summary = save_group_outputs(
                group_df,
                context,
                group_iv_blocks,
                plot_selection,
                group_key,
                total_time_seconds=total_wall_time_sec if group_key == "overall" else None,
            )
            if group_key == "overall":
                summary = group_summary

        if summary is None:
            raise RuntimeError("No evaluation groups produced summary outputs.")
    finally:
        try:
            matlab_bundle.engine.quit()
            logger.info("MATLAB engine closed.")
        except Exception:
            logger.warning("Failed to close MATLAB engine cleanly.")

    results_path = run_dir / "per_date_results.csv"
    results_df.to_csv(results_path, index=False)
    logger.info("Saved per-date results: %s", display_path(results_path))


if __name__ == "__main__":
    main()
