#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Standalone training and evaluation application for the Heston surrogate models.

The implementation mirrors the current working training script while defaulting
to the bundled MATLAB folder that ships with this package.

Mappings:
  --mapping param2iv : X=[kappa,vbar,sigma,rho,v0] -> Y=IV surface
  --mapping iv2param : X=IV surface -> Y=[kappa,vbar,sigma,rho,v0]

Data:
  data_dir/
    X.npy, Y.npy, meta.json  (from preprocess_to_npy.py)

meta.json must contain:
  - X_columns, Y_columns
  - unique_tau, unique_delta

MATLAB comparison:
  Provide:
    --plot_heston_compare
    --matlab_dir /path/to/matlab/code
  and implement a MATLAB function callable as:
    [tau_out, delta_put_out, iv_out] = heston_iv_surface_from_params(
        p5, tau, delta, S0, rd_vec, rf_vec, max_iters, market_vol, mode
    )

Market evaluation:
  Provide:
    --market_eval_input_csv  (must contain kappa,vbar,sigma,rho,v0 for param2iv)
    --market_eval_output_csv (must contain IV_tau_*_delta_* columns)
  Policy:
    --market_eval_policy STRICT | INTERSECT
"""

import os
import sys
import platform
import copy
import time
import json
import re
import math
import argparse
import tempfile
from pathlib import Path
from contextlib import redirect_stdout, redirect_stderr

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split

# Matplotlib headless
MPL_DIR = Path(tempfile.gettempdir()) / "heston-fx-nn-benchmark_mplconfig"
MPL_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_DIR))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
import matplotlib.dates as mdates
import shap
import pandas as pd
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from torch.optim.lr_scheduler import OneCycleLR
from datetime import datetime

from ..training.loop import train_and_evaluate, evaluate, EarlyStopping


PACKAGE_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MATLAB_DIR = str((PACKAGE_ROOT / "matlab").resolve())
DEFAULT_NUM_WORKERS = 4
MAC_CPU_AUTO_PARALLEL_TARGET = 10

# =============================================================================
# Small utilities
# =============================================================================
class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for s in self.streams:
            s.write(data)

    def flush(self):
        for s in self.streams:
            s.flush()


def select_device_and_print():
    requested_device = os.environ.get("ADNN_DEVICE", "").strip().lower()
    if requested_device == "mps" and getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        device = torch.device("mps")
        backend = "MPS"
    elif requested_device == "cpu":
        device = torch.device("cpu")
        backend = "CPU"
    elif torch.cuda.is_available():
        device = torch.device("cuda")
        backend = "CUDA"
    else:
        device = torch.device("cpu")
        backend = "CPU"

    parallel_info = configure_runtime_parallelism(device, backend)

    if backend == "CUDA":
        try:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.set_float32_matmul_precision("high")
        except Exception:
            pass

    uname = platform.uname()
    print("# ==== RUNTIME CONFIGURATION ====")
    print(f"OS              : {uname.system} {uname.release} ({uname.machine})")
    print(f"Python          : {sys.version.split()[0]}")
    print(f"PyTorch         : {torch.__version__}")
    print(f"CUDA available  : {torch.cuda.is_available()}")
    if getattr(torch.backends, "mps", None):
        print(f"MPS available   : {torch.backends.mps.is_available()}")
    print(f"Selected device : {device} [{backend}]")
    if backend == "CPU":
        print(f"CPU threads     : {parallel_info['num_threads']} ({parallel_info['thread_source']})")
        print(f"CPU inter-op    : {parallel_info['num_interop_threads']} ({parallel_info['interop_source']})")

    if backend == "CUDA":
        try:
            dev_id = torch.cuda.current_device()
            props = torch.cuda.get_device_properties(dev_id)
            print(f"GPU             : {torch.cuda.get_device_name(dev_id)}")
            print(f"VRAM            : {props.total_memory / (1024 ** 3):.1f} GB")
        except Exception as e:
            print(f"GPU detail error: {e}")

    return device, backend, parallel_info


def _positive_env_int(name: str) -> int | None:
    raw = os.getenv(name, "").strip()
    if not raw:
        return None
    try:
        value = int(raw)
    except Exception:
        return None
    return value if value > 0 else None


def configure_runtime_parallelism(device: torch.device, backend: str) -> dict[str, object]:
    info: dict[str, object] = {
        "num_threads": None,
        "thread_source": "not_applicable",
        "num_interop_threads": None,
        "interop_source": "not_applicable",
        "cpu_count": os.cpu_count() or 1,
        "mac_cpu_auto_target": min(MAC_CPU_AUTO_PARALLEL_TARGET, os.cpu_count() or 1),
    }

    if device.type != "cpu":
        return info

    env_threads = _positive_env_int("OMP_NUM_THREADS")
    if env_threads is not None:
        target_threads = env_threads
        thread_source = f"env:OMP_NUM_THREADS={env_threads}"
    elif platform.system() == "Darwin":
        target_threads = int(info["mac_cpu_auto_target"])
        thread_source = f"auto_mac_cpu={target_threads}"
    else:
        target_threads = 1
        thread_source = "default_cpu=1"

    try:
        torch.set_num_threads(int(target_threads))
    except Exception:
        pass
    try:
        torch.set_num_interop_threads(1)
        interop_source = "fixed_1"
    except Exception as exc:
        interop_source = f"unchanged:{type(exc).__name__}"

    info["num_threads"] = torch.get_num_threads()
    info["thread_source"] = thread_source
    try:
        info["num_interop_threads"] = torch.get_num_interop_threads()
    except Exception:
        info["num_interop_threads"] = None
    info["interop_source"] = interop_source
    return info


def _num_workers_explicitly_set(argv: list[str]) -> bool:
    return any(arg == "--num_workers" or arg.startswith("--num_workers=") for arg in argv)


def resolve_effective_num_workers(
    requested_num_workers: int,
    num_workers_explicit: bool,
    device: torch.device,
    runtime_parallel_info: dict[str, object],
) -> tuple[int, str]:
    requested = max(0, int(requested_num_workers))
    if device.type == "cpu" and platform.system() == "Darwin" and not num_workers_explicit and requested == DEFAULT_NUM_WORKERS:
        effective = int(runtime_parallel_info.get("mac_cpu_auto_target", requested))
        return effective, f"auto_mac_cpu={effective}"
    if num_workers_explicit:
        return requested, f"cli:{requested}"
    return requested, f"default:{requested}"


def build_loader_runtime_kwargs(
    num_workers: int,
    pin_memory: bool,
    *,
    persistent_workers: bool | None = None,
) -> dict[str, object]:
    num_workers = max(0, int(num_workers))
    if persistent_workers is None:
        persistent_workers = (num_workers > 0)
    kwargs: dict[str, object] = {
        "num_workers": num_workers,
        "pin_memory": pin_memory,
        "persistent_workers": bool(persistent_workers and num_workers > 0),
    }
    if num_workers > 0:
        kwargs["prefetch_factor"] = 2
    return kwargs


def set_seed(seed: int):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        # Deterministic mode: disable auto-tuning so every run picks the same kernel.
        # cudnn.benchmark=True would silently break reproducibility by choosing
        # different convolution algorithms across runs.
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

class FrozenTeacherParam2IV:
    """
    Frozen param2iv teacher:
      - loads model + its own normalizers from models/model_meta.json
      - forward_iv_original() takes params in ORIGINAL units -> returns IVs in ORIGINAL units
    """

    def __init__(self, ckpt_path: str, device: torch.device):
        self.device = device

        ckpt_path = Path(ckpt_path).expanduser().resolve()
        if not ckpt_path.exists():
            raise FileNotFoundError(f"[TEACHER] ckpt not found: {ckpt_path}")

        # Your run: meta is exactly next to ckpt (same folder)
        meta_path = ckpt_path.parent / "model_meta.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"[TEACHER] meta json not found: {meta_path}")

        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)

        mapping = (meta.get("mapping", "") or "").strip().lower()
        if mapping != "param2iv":
            raise ValueError(f"[TEACHER] teacher must be param2iv, got mapping={mapping}")

        # dims + column order
        self.feature_cols_train = list(meta.get("feature_cols_train", []))   # ["kappa","vbar","sigma","rho","v0"]
        self.output_cols_train  = list(meta.get("output_cols_train", []))    # IV_tau_* list

        input_dim  = int(meta.get("input_dim", len(self.feature_cols_train)))
        output_dim = int(meta.get("output_dim", len(self.output_cols_train)))

        if input_dim != len(self.feature_cols_train):
            print(f"[TEACHER][WARN] meta input_dim={input_dim} != len(feature_cols_train)={len(self.feature_cols_train)}")
        if output_dim != len(self.output_cols_train):
            print(f"[TEACHER][WARN] meta output_dim={output_dim} != len(output_cols_train)={len(self.output_cols_train)}")

        # ---- normalizers from meta ----
        norm = meta.get("normalization", {}) or {}
        norm_type = (norm.get("type", "none") or "none").lower()

        self.use_norm = (norm_type == "zscore")

        if self.use_norm:
            # store as torch tensors on device so we never bounce to numpy
            self.x_mean = torch.tensor(norm["x_mean"], dtype=torch.float32, device=device).view(1, -1)
            self.x_std  = torch.tensor(norm["x_std"],  dtype=torch.float32, device=device).view(1, -1)
            self.y_mean = torch.tensor(norm["y_mean"], dtype=torch.float32, device=device).view(1, -1)
            self.y_std  = torch.tensor(norm["y_std"],  dtype=torch.float32, device=device).view(1, -1)

            if self.x_mean.shape[1] != input_dim:
                raise ValueError(f"[TEACHER] x_mean dim {self.x_mean.shape[1]} != input_dim {input_dim}")
            if self.y_mean.shape[1] != output_dim:
                raise ValueError(f"[TEACHER] y_mean dim {self.y_mean.shape[1]} != output_dim {output_dim}")
        else:
            self.x_mean = self.x_std = self.y_mean = self.y_std = None

        # ---- build the EXACT model class you trained with ----
        best_cfg = meta.get("best_config", {}) or {}
        num_layers = int(best_cfg.get("num_layers", 5))
        hidden_dim = int(best_cfg.get("hidden_dim", 384))
        dropout_rate = float(best_cfg.get("dropout_rate", 0.0))

        teacher_model = HestonIVANN(
            input_dim=input_dim,
            output_dim=output_dim,
            num_layers=num_layers,
            hidden_dim=hidden_dim,
            dropout_rate=dropout_rate,
            expansion=4,
        ).to(device)

        state = torch.load(str(ckpt_path), map_location="cpu")
        teacher_model.load_state_dict(state, strict=True)

        teacher_model.eval()
        for p in teacher_model.parameters():
            p.requires_grad_(False)

        self.model = teacher_model

        print(f"[TEACHER] loaded param2iv teacher:")
        print(f"  ckpt: {ckpt_path}")
        print(f"  meta: {meta_path}")
        print(f"  arch: layers={num_layers} hidden={hidden_dim} dropout={dropout_rate}")
        print(f"  norm: {norm_type}")

    # --------- module-like API ----------
    def to(self, device):
        self.device = device
        self.model = self.model.to(device)
        if self.use_norm:
            self.x_mean = self.x_mean.to(device)
            self.x_std  = self.x_std.to(device)
            self.y_mean = self.y_mean.to(device)
            self.y_std  = self.y_std.to(device)
        return self

    def eval(self):
        self.model.eval()
        return self

    def train(self, mode: bool = True):
        self.model.train(mode)
        return self

    def parameters(self):
        return self.model.parameters()

    def __call__(self, theta_original: torch.Tensor) -> torch.Tensor:
        # so code can do: iv_hat = teacher(theta)
        return self.forward(theta_original)

    def forward(self, theta_original: torch.Tensor) -> torch.Tensor:
        """
        theta_original: (B, 5) original parameter units
        returns:        (B, n_iv) original IV units
        Gradients wrt theta_original are allowed.
        """
        if theta_original.ndim != 2:
            raise ValueError(f"[TEACHER] theta must be 2D (B,5), got {theta_original.shape}")

        x = theta_original.to(self.device, dtype=torch.float32)

        # z-score -> model space
        if self.use_norm:
            x = (x - self.x_mean) / (self.x_std + 1e-12)

        # NOTE: no torch.no_grad() here, so grad flows to x
        y = self.model(x)

        # model space -> original IV
        if self.use_norm:
            y = y * (self.y_std + 1e-12) + self.y_mean

        return y


# =============================================================================
# Plot helpers
# =============================================================================
DELTA_PUT_TICKS = [0.05, 0.1, 0.15, 0.25, 0.35, 0.5, 0.65, 0.75, 0.85, 0.9, 0.95]
DELTA_PUT_TICKLABELS = ["-0.05", "", "-0.15", "-0.25", "-0.35", "ATM", "0.35", "0.25", "0.15", "", "0.05"]


# ---- unified legend labels + styles (requested) ----
LBL_MARKET = "Market"          # keep unchanged
LBL_NN     = "Heston: NN"      # was "NN"
LBL_HESTON = "Heston: NO"      # was "Heston"

STYLE_MARKET = dict(color="red",   linestyle="-")
STYLE_NN     = dict(color="green", linestyle="--")
STYLE_HESTON = dict(color="blue",  linestyle=":")

def apply_delta_put_ticks(ax):
    ax.set_xticks(DELTA_PUT_TICKS)
    ax.set_xticklabels(DELTA_PUT_TICKLABELS)


def compute_global_iv_minmax(*arrays, pad=0.0):
    mins = [float(np.nanmin(a)) for a in arrays if a is not None]
    maxs = [float(np.nanmax(a)) for a in arrays if a is not None]
    lo = min(mins)
    hi = max(maxs)
    if pad > 0:
        span = hi - lo
        lo -= pad * span
        hi += pad * span
    return lo, hi

def surface_minmax(vol_2d, pad=0.05):
    """Adaptive range for one surface; pad is relative to (max-min)."""
    lo = float(np.nanmin(vol_2d))
    hi = float(np.nanmax(vol_2d))
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        return lo, hi
    span = hi - lo
    return lo - pad * span, hi + pad * span

def save_plot_losses(train_losses, val_losses, out_path: Path, log_scale=False):
    plt.figure(figsize=(10, 6))
    plt.plot(train_losses, label="Training Loss")
    plt.plot(val_losses, label="Validation Loss")
    plt.title("Training and Validation Loss Over Epochs")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    if log_scale:
        plt.yscale("log")
        plt.ylabel("Loss (log scale)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def save_iv_surface_comparison(y_true_np, y_pred_np, maturities, delta_put, sample_index, out_path: Path,
                               iv_min=None, iv_max=None):
    maturities_dim = len(maturities)
    delta_dim = len(delta_put)

    true_surface = y_true_np[sample_index].reshape(maturities_dim, delta_dim)
    pred_surface = y_pred_np[sample_index].reshape(maturities_dim, delta_dim)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    c1 = axes[0].imshow(true_surface, aspect="auto",
                        extent=[delta_put[0], delta_put[-1], maturities[-1], maturities[0]],
                        vmin=iv_min, vmax=iv_max)
    axes[0].set_title("Market IV Surface")
    axes[0].set_xlabel("Delta")
    apply_delta_put_ticks(axes[0])
    axes[0].set_ylabel("Maturity")
    fig.colorbar(c1, ax=axes[0])

    c2 = axes[1].imshow(pred_surface, aspect="auto",
                        extent=[delta_put[0], delta_put[-1], maturities[-1], maturities[0]],
                        vmin=iv_min, vmax=iv_max)
    axes[1].set_title("NN IV Surface")
    axes[1].set_xlabel("Delta")
    apply_delta_put_ticks(axes[1])
    axes[1].set_ylabel("Maturity")
    fig.colorbar(c2, ax=axes[1])

    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close(fig)


def save_volatility_surface_wireframe(
    delta_put, tau,
    vol_market_3d, vol_nn_3d,
    sample_index, out_path,
    title="",
    iv_min=None, iv_max=None,
    vol_heston_3d=None,
):
    X, Y = np.meshgrid(delta_put, tau)

    vol_mkt = vol_market_3d[sample_index]
    vol_nn = vol_nn_3d[sample_index]

    fig = plt.figure(figsize=(14, 7))
    ax = fig.add_subplot(111, projection="3d")

    ax.plot_wireframe(
        X, Y, vol_mkt, rstride=1, cstride=1, linewidth=0.9, alpha=0.95,
        color=STYLE_MARKET["color"], linestyle=STYLE_MARKET["linestyle"], label=LBL_MARKET
    )
    ax.plot_wireframe(
        X, Y, vol_nn, rstride=1, cstride=1, linewidth=0.9, alpha=0.90,
        color=STYLE_NN["color"], linestyle=STYLE_NN["linestyle"], label=LBL_NN
    )

    if vol_heston_3d is not None:
        vol_h = vol_heston_3d[sample_index]
        ax.plot_wireframe(
            X, Y, vol_h, rstride=1, cstride=1, linewidth=1.1, alpha=0.95,
            color=STYLE_HESTON["color"], linestyle=STYLE_HESTON["linestyle"], label=LBL_HESTON
        )

    ax.set_xlabel(r"$\Delta$")
    ax.set_ylabel(r"$\tau$ (years)")
    ax.set_zlabel(r"$\sigma$")
    ax.set_title(title if title else "IV Surface (Market vs NN vs Heston)")

    apply_delta_put_ticks(ax)

    if (iv_min is not None) and (iv_max is not None):
        ax.set_zlim(iv_min, iv_max)

    ax.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close(fig)


def save_error_heatmaps(test_labels_np, test_predictions_np, maturities, delta_put, out_path: Path):
    maturities_dim = len(maturities)
    delta_dim = len(delta_put)

    eps = 1e-8
    den = np.maximum(np.abs(test_labels_np), eps)
    rel = np.abs(test_labels_np - test_predictions_np) / den

    avg_err = 100 * np.mean(rel, axis=0)
    std_err = 100 * np.std(rel, axis=0)
    max_err = 100 * np.max(rel, axis=0)

    avg_err_matrix = avg_err.reshape(maturities_dim, delta_dim)
    std_err_matrix = std_err.reshape(maturities_dim, delta_dim)
    max_err_matrix = max_err.reshape(maturities_dim, delta_dim)

    fig = plt.figure(figsize=(18, 6))

    def _panel(idx, mat, title):
        ax = fig.add_subplot(1, 3, idx)
        im = ax.imshow(mat, aspect="auto")
        fig.colorbar(im, ax=ax, format=mtick.PercentFormatter())
        ax.set_title(title)
        ax.set_xticks(np.arange(delta_dim))
        if delta_dim == len(DELTA_PUT_TICKLABELS):
            ax.set_xticklabels(DELTA_PUT_TICKLABELS)
        else:
            ax.set_xticklabels([f"{d:g}" for d in delta_put])
        ax.set_yticks(np.arange(maturities_dim))
        ax.set_yticklabels([f"{m:.2f}" for m in maturities])
        ax.set_xlabel("Delta_put")
        ax.set_ylabel("Maturity")

    _panel(1, avg_err_matrix, "Average relative error")
    _panel(2, std_err_matrix, "Std relative error")
    _panel(3, max_err_matrix, "Maximum relative error")

    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close(fig)


def save_curves_panel(
    y_true_np, y_pred_np, maturities, delta_put,
    sample_index, out_path: Path,
    title_prefix="",
    iv_min=None, iv_max=None,
    y_heston_np=None,
):
    maturities = np.asarray(maturities, float)
    delta_put = np.asarray(delta_put, float)

    maturities_dim = len(maturities)
    delta_dim = len(delta_put)

    X_sample = y_true_np[sample_index]
    P_sample = y_pred_np[sample_index]
    H_sample = None if y_heston_np is None else y_heston_np[sample_index]

    cols = 4
    rows = int(np.ceil(maturities_dim / cols))

    # Bigger figure to avoid “crashed” axes/labels
    fig, axes = plt.subplots(rows, cols, figsize=(18, 4.5 * rows), squeeze=False, sharex=True)
    fig.suptitle(title_prefix, y=1.01, fontsize=14)

    for i in range(rows * cols):
        r, c = divmod(i, cols)
        ax = axes[r][c]
        if i >= maturities_dim:
            ax.axis("off")
            continue

        actual_slice = X_sample[i * delta_dim:(i + 1) * delta_dim]
        pred_slice   = P_sample[i * delta_dim:(i + 1) * delta_dim]

        ax.plot(delta_put, actual_slice, label=LBL_MARKET, linewidth=1.6,
                color=STYLE_MARKET["color"], linestyle=STYLE_MARKET["linestyle"])
        ax.plot(delta_put, pred_slice, label=LBL_NN, linewidth=1.6,
                color=STYLE_NN["color"], linestyle=STYLE_NN["linestyle"])

        if H_sample is not None:
            h_slice = H_sample[i * delta_dim:(i + 1) * delta_dim]
            ax.plot(delta_put, h_slice, label=LBL_HESTON, linewidth=2.0,
                    color=STYLE_HESTON["color"], linestyle=STYLE_HESTON["linestyle"])


        ax.legend(loc="upper right", fontsize=9, frameon=True)

        t = float(maturities[i])
        if t < 1.0:
            m = int(np.clip(np.round(t * 12.0), 1, 11))  # 1M..11M
            tau_label = f"{m}M"
        else:
            y = int(np.round(t)) if abs(t - round(t)) < 1e-8 else t
            tau_label = f"{y}Y" if isinstance(y, int) else f"{t:.2f}Y"

        ax.set_title(f"{title_prefix} tau={tau_label}")
        ax.grid(True, alpha=0.3)

        apply_delta_put_ticks(ax)

        # Only put y-labels on left column to reduce clutter
        if c == 0:
            ax.set_ylabel("IV")
        else:
            ax.set_ylabel("")

        lo = float(np.nanmin([actual_slice.min(), pred_slice.min()] + ([] if H_sample is None else [h_slice.min()])))
        hi = float(np.nanmax([actual_slice.max(), pred_slice.max()] + ([] if H_sample is None else [h_slice.max()])))
        pad = 0.15 * (hi - lo + 1e-12)
        ax.set_ylim(lo - pad, hi + pad)

        if (iv_min is not None) and (iv_max is not None):
            ax.set_ylim(iv_min, iv_max)

    # # Legend once, outside
    # handles, labels = axes[0][0].get_legend_handles_labels()
    # fig.legend(handles, labels, loc="upper right", bbox_to_anchor=(0.98, 0.98))

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def evaluate_metrics(true_values, predicted_values):
    mse = mean_squared_error(true_values, predicted_values)
    rmse = float(np.sqrt(mse))
    r2 = r2_score(true_values, predicted_values)
    mae = mean_absolute_error(true_values, predicted_values)
    non_zero = np.abs(true_values) > 1e-12
    if non_zero.any():
        mape = float(np.mean(np.abs((true_values[non_zero] - predicted_values[non_zero]) / true_values[non_zero])) * 100)
    else:
        mape = float("nan")
    return mse, rmse, r2, mae, mape

def save_error_timeseries(
    dates,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    out_dir: Path,
    prefix: str,
):
    """
    Creates 5 plots: MSE, RMSE, R2, MAE, MAPE over time (per row / per date).
    dates: array-like of date strings or datetime-like (len = N)
    y_true, y_pred: (N, D)
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    dates = pd.to_datetime(np.asarray(dates))
    y_true = np.asarray(y_true, float)
    y_pred = np.asarray(y_pred, float)

    if y_true.shape != y_pred.shape:
        raise ValueError(f"[save_error_timeseries] shape mismatch: {y_true.shape} vs {y_pred.shape}")

    err = y_true - y_pred
    mse = np.mean(err * err, axis=1)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(err), axis=1)

    # MAPE (%), avoid division by ~0
    eps = 1e-12
    den = np.maximum(np.abs(y_true), eps)
    mape = np.mean(np.abs(err) / den, axis=1) * 100.0

    # R2 per date (needs loop; can be nan if constant true vector)
    r2 = np.full((y_true.shape[0],), np.nan, dtype=float)
    for i in range(y_true.shape[0]):
        try:
            r2[i] = float(r2_score(y_true[i, :], y_pred[i, :]))
        except Exception:
            r2[i] = np.nan

    series = [
        ("MSE",  mse,  f"errors_MSE_{prefix}.png"),
        ("RMSE", rmse, f"errors_RMSE_{prefix}.png"),
        ("R2",   r2,   f"errors_R2_{prefix}.png"),
        ("MAE",  mae,  f"errors_MAE_{prefix}.png"),
        ("MAPE (%)", mape, f"errors_MAPE_{prefix}.png"),
    ]

    year_lbl = str(dates[0].year) if len(dates) > 0 else "MarketEval"

    for ylab, vals, fname in series:
        plt.figure(figsize=(14, 4.5))
        plt.plot(dates, vals, linewidth=1.8)

        ax = plt.gca()
        ax.grid(True, alpha=0.3)
        ax.xaxis.set_major_locator(mdates.MonthLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
        ax.xaxis.set_minor_locator(mdates.WeekdayLocator(byweekday=mdates.MO, interval=1))
        plt.setp(ax.get_xticklabels(), rotation=0, ha="center")

        plt.xlabel("Date")
        plt.ylabel(ylab)
        plt.title(f"{year_lbl} {ylab} over time")
        plt.tight_layout()
        plt.savefig(out_dir / fname, dpi=300, bbox_inches="tight")
        plt.close()

# =============================================================================
# Dataset + Normalization
# =============================================================================
class NpyMemmapDataset(Dataset):
    def __init__(self, x_npy: Path, y_npy: Path, x_indices=None, y_indices=None):
        self.X_full = np.load(str(x_npy), mmap_mode="r")
        self.Y_full = np.load(str(y_npy), mmap_mode="r")
        if self.X_full.shape[0] != self.Y_full.shape[0]:
            raise ValueError(f"X rows {self.X_full.shape[0]} != Y rows {self.Y_full.shape[0]}")
        if self.X_full.dtype != np.float32 or self.Y_full.dtype != np.float32:
            raise ValueError("X.npy and Y.npy must be float32. Run preprocess_to_npy.py first.")

        if x_indices is None:
            x_indices = np.arange(self.X_full.shape[1])
        if y_indices is None:
            y_indices = np.arange(self.Y_full.shape[1])

        self.x_idx = np.asarray(x_indices, dtype=int)
        self.y_idx = np.asarray(y_indices, dtype=int)
        self.n = self.X_full.shape[0]

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        x = torch.from_numpy(self.X_full[idx, self.x_idx])
        y = torch.from_numpy(self.Y_full[idx, self.y_idx])
        return x, y


class ZScoreNormalizer:
    def __init__(self, mean: np.ndarray, std: np.ndarray, eps: float = 1e-12):
        self.mean = mean.astype(np.float32)
        self.std = std.astype(np.float32)
        self.eps = float(eps)

    def forward_np(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean[None, :]) / (self.std[None, :] + self.eps)

    def inverse_np(self, x: np.ndarray) -> np.ndarray:
        return x * (self.std[None, :] + self.eps) + self.mean[None, :]

    def _get_tensors(self, device: torch.device):
        # Cache on first call and whenever the target device changes.
        if not hasattr(self, "_t_mean") or self._t_mean.device != device:
            self._t_mean = torch.from_numpy(self.mean).to(device)
            self._t_std = torch.from_numpy(self.std).to(device)
        return self._t_mean, self._t_std

    def forward_t(self, x: torch.Tensor) -> torch.Tensor:
        mean, std = self._get_tensors(x.device)
        return (x - mean) / (std + self.eps)

    def inverse_t(self, x: torch.Tensor) -> torch.Tensor:
        mean, std = self._get_tensors(x.device)
        return x * (std + self.eps) + mean


class NormalizedDataset(Dataset):
    def __init__(self, base: Dataset, x_norm: ZScoreNormalizer = None, y_norm: ZScoreNormalizer = None):
        self.base = base
        self.x_norm = x_norm
        self.y_norm = y_norm

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        x, y = self.base[idx]
        x = x.float()
        y = y.float()
        if self.x_norm is not None:
            x = self.x_norm.forward_t(x)
        if self.y_norm is not None:
            y = self.y_norm.forward_t(y)
        return x, y


def compute_train_mean_std(
    subset: Dataset,
    batch_size: int = 65536,
    *,
    num_workers: int = 0,
    pin_memory: bool = False,
):
    loader = DataLoader(
        subset,
        batch_size=batch_size,
        shuffle=False,
        **build_loader_runtime_kwargs(num_workers=max(0, int(num_workers)), pin_memory=pin_memory),
    )
    n = 0
    sum_x = sum_x2 = sum_y = sum_y2 = None

    for xb, yb in loader:
        xb = xb.float()
        yb = yb.float()
        b = xb.shape[0]

        if sum_x is None:
            sum_x = xb.sum(dim=0)
            sum_x2 = (xb ** 2).sum(dim=0)
            sum_y = yb.sum(dim=0)
            sum_y2 = (yb ** 2).sum(dim=0)
        else:
            sum_x += xb.sum(dim=0)
            sum_x2 += (xb ** 2).sum(dim=0)
            sum_y += yb.sum(dim=0)
            sum_y2 += (yb ** 2).sum(dim=0)

        n += b

    mean_x = (sum_x / n).numpy()
    # Biased (population) variance: E[X²] - E[X]². The n-1 correction is
    # negligible at dataset sizes used here, but callers should be aware.
    var_x = (sum_x2 / n).numpy() - mean_x ** 2
    std_x = np.sqrt(np.maximum(var_x, 1e-12))

    mean_y = (sum_y / n).numpy()
    var_y = (sum_y2 / n).numpy() - mean_y ** 2
    std_y = np.sqrt(np.maximum(var_y, 1e-12))

    return mean_x.astype(np.float32), std_x.astype(np.float32), mean_y.astype(np.float32), std_y.astype(np.float32)

def log_surface_errors(tag, y_ref, y_cmp, logger=print):
    """
    tag: str, e.g. 'TEST best', 'MarketEval 2024 worst'
    y_ref, y_cmp: (n_tau*n_delta,) or (N, n_tau*n_delta)
    """
    mse, rmse, r2, mae, mape = evaluate_metrics(y_ref, y_cmp)
    logger(
        f"[SURF ERR][{tag}] "
        f"MSE={mse:.6g} RMSE={rmse:.6g} R2={r2:.6g} "
        f"MAE={mae:.6g} MAPE={mape:.3f}%"
    )


def build_adamw(model: nn.Module, lr: float, weight_decay: float):
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        name_l = name.lower()
        if name_l.endswith("bias") or ("layernorm" in name_l) or (".norm" in name_l) or ("norm." in name_l):
            no_decay.append(p)
        else:
            decay.append(p)

    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": weight_decay},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=lr,
        betas=(0.9, 0.99),
        eps=1e-8,
    )


# =============================================================================
# MATLAB Heston IV surface bridge + alignment
# =============================================================================
def heston_iv_surface_matlab(
    eng,
    p5: np.ndarray,
    tau: np.ndarray,
    delta: np.ndarray,
    S0: float = 1.0,
    rd_vec: np.ndarray | None = None,
    rf_vec: np.ndarray | None = None,
    iv_seed: np.ndarray | None = None,
    market_vol: np.ndarray | None = None,
    mode: str = "MarketVol",
    max_iters: int = 50,
):
    import matlab

    p5 = np.asarray(p5, dtype=float).reshape(1, 5)
    tau = np.asarray(tau, dtype=float).reshape(-1, 1)
    delta = np.asarray(delta, dtype=float).reshape(1, -1)

    if rd_vec is None:
        rd_vec = np.zeros_like(tau[:, 0])
    if rf_vec is None:
        rf_vec = np.zeros_like(tau[:, 0])

    rd_vec = np.asarray(rd_vec, dtype=float).reshape(-1, 1)
    rf_vec = np.asarray(rf_vec, dtype=float).reshape(-1, 1)

    p5_m = matlab.double(p5.tolist())
    tau_m = matlab.double(tau.tolist())
    delta_m = matlab.double(delta.tolist())
    rd_m = matlab.double(rd_vec.tolist())
    rf_m = matlab.double(rf_vec.tolist())

    mode_call = str(mode or "MarketVol")
    if market_vol is None and mode_call == "MarketVol":
        mode_call = "HestonIV"

    if market_vol is not None:
        market_vol = np.asarray(market_vol, dtype=float)
        if market_vol.ndim == 1:
            market_vol = market_vol.reshape(len(tau), len(delta.reshape(-1)))
        market_vol_m = matlab.double(market_vol.tolist())
        tau_out, delta_put_out, iv_out = eng.heston_iv_surface_from_params(
            p5_m, tau_m, delta_m, float(S0), rd_m, rf_m, float(max_iters),
            market_vol_m, mode_call,
            nargout=3
        )
    else:
        tau_out, delta_put_out, iv_out = eng.heston_iv_surface_from_params(
            p5_m, tau_m, delta_m, float(S0), rd_m, rf_m, float(max_iters),
            nargout=3
        )

    tau_out = np.array(tau_out, dtype=float).reshape(-1)
    delta_put_out = np.array(delta_put_out, dtype=float).reshape(-1)
    iv_out = np.array(iv_out, dtype=float)
    return tau_out, delta_put_out, iv_out


def align_heston_surface_to_axis(
    tau_target: np.ndarray,
    delta_put_target: np.ndarray,
    tau_out: np.ndarray,
    delta_put_out: np.ndarray,
    iv_out: np.ndarray,
    ndigits: int = 6,
    allow_interp: bool = True,
    debug: bool = False,
    tag: str = "",
):
    tau_target = np.asarray(tau_target, float).reshape(-1)
    delta_put_target = np.asarray(delta_put_target, float).reshape(-1)

    tau_out = np.asarray(tau_out, float).reshape(-1)
    delta_put_out = np.asarray(delta_put_out, float).reshape(-1)
    iv_out = np.asarray(iv_out, float)

    # ---- tau align (exact) ----
    tau_key_out = {round(float(t), ndigits): i for i, t in enumerate(tau_out)}
    tau_idx = []
    for t in tau_target:
        k = round(float(t), ndigits)
        if k not in tau_key_out:
            raise ValueError(f"[HestonAlign] tau {t} not found in MATLAB tau_out.")
        tau_idx.append(tau_key_out[k])
    iv_tau = iv_out[np.array(tau_idx, dtype=int), :]  # (n_tau_target, n_cols_out)

    # ---- collapse duplicate delta_put_out keys by averaging (duplicate-safe) ----
    keys = np.round(delta_put_out.astype(float), ndigits)

    # build groups in stable order
    uniq_keys = []
    groups = []
    for j, k in enumerate(keys):
        found = False
        for i, uk in enumerate(uniq_keys):
            if uk == k:
                groups[i].append(j)
                found = True
                break
        if not found:
            uniq_keys.append(k)
            groups.append([j])

    uniq_keys = np.asarray(uniq_keys, float)
    iv_coll = np.zeros((iv_tau.shape[0], len(uniq_keys)), dtype=float)
    for i, cols in enumerate(groups):
        iv_coll[:, i] = np.nanmean(iv_tau[:, cols], axis=1)

    # debug prints
    if debug:
        u, cnt = np.unique(keys, return_counts=True)
        dups = u[cnt > 1]
        print(f"[HestonAlign]{'['+tag+']' if tag else ''} delta_put_out(raw)={delta_put_out}")
        print(f"[HestonAlign]{'['+tag+']' if tag else ''} delta_put_out(rounded)={keys}")
        if len(dups):
            print(f"[HestonAlign]{'['+tag+']' if tag else ''} WARNING duplicate keys={dups} counts={cnt[cnt>1]}")
        print(f"[HestonAlign]{'['+tag+']' if tag else ''} uniq_keys(after-collapse)={uniq_keys}")

        tgt = np.round(delta_put_target.astype(float), ndigits)
        missing = [float(k) for k in tgt if float(k) not in set(uniq_keys)]
        if missing:
            print(f"[HestonAlign]{'['+tag+']' if tag else ''} missing target keys={missing[:10]}{'...' if len(missing)>10 else ''}")
        print(f"[HestonAlign]{'['+tag+']' if tag else ''} out range=[{uniq_keys.min()},{uniq_keys.max()}], target range=[{tgt.min()},{tgt.max()}]")

    # ---- exact match first ----
    out_map = {float(k): i for i, k in enumerate(uniq_keys)}
    target_keys = np.round(delta_put_target.astype(float), ndigits)

    if all(float(k) in out_map for k in target_keys):
        cols = [out_map[float(k)] for k in target_keys]
        return iv_coll[:, np.array(cols, dtype=int)]

    if not allow_interp:
        missing = [float(k) for k in target_keys if float(k) not in out_map]
        raise ValueError(f"[HestonAlign] missing delta_put keys: {missing[:10]}...")

    # ---- interpolation ----
    order = np.argsort(uniq_keys)
    x = uniq_keys[order]
    iv_sorted = iv_coll[:, order]

    iv_aligned = np.zeros((len(tau_target), len(delta_put_target)), dtype=float)
    for i in range(len(tau_target)):
        iv_aligned[i, :] = np.interp(delta_put_target, x, iv_sorted[i, :])
    return iv_aligned


def heston_surface_flat_for_samples(
    eng,
    X_params_np: np.ndarray,      # (N,5)
    tau_arr: np.ndarray,          # (n_tau,)
    delta_row: np.ndarray,        # (n_del,) passed to MATLAB
    delta_put_axis: np.ndarray,   # (n_del,) used for plots
    sample_indices: list[int],
    S0: float = 1.0,
    rd_vec=None,
    rf_vec=None,
    iv_seed=None,
    market_iv_np: np.ndarray | None = None,
    mode: str = "MarketVol",
    max_iters: int = 50,
):
    out = []
    tau_arr = np.asarray(tau_arr, dtype=float).reshape(-1)
    delta_row = np.asarray(delta_row, dtype=float).reshape(-1)
    n_tau = tau_arr.size
    n_delta = delta_row.size

    def _sample_scalar_or_array(values, idx, default_scalar):
        if values is None:
            return default_scalar
        arr = np.asarray(values, dtype=float)
        if arr.ndim == 0:
            return float(arr)
        return float(arr[idx])

    def _sample_rate_matrix(values, idx):
        if values is None:
            return None
        arr = np.asarray(values, dtype=float)
        if arr.ndim == 1:
            return arr.reshape(-1)
        return arr[idx, :].reshape(-1)

    def _sample_market_surface(values, idx):
        if values is None:
            return None
        arr = np.asarray(values, dtype=float)
        if arr.ndim == 3:
            return arr[idx, :, :]
        if arr.ndim == 2:
            if arr.shape == (n_tau, n_delta):
                return arr
            return arr[idx, :].reshape(n_tau, n_delta)
        if arr.ndim == 1:
            return arr.reshape(n_tau, n_delta)
        raise ValueError("market_iv_np must be 1D, 2D, or 3D.")

    for idx in sample_indices:
        p5 = X_params_np[idx, :]
        S0_i = _sample_scalar_or_array(S0, idx, 1.0)
        rd_i = _sample_rate_matrix(rd_vec, idx)
        rf_i = _sample_rate_matrix(rf_vec, idx)
        market_vol_i = _sample_market_surface(market_iv_np, idx)
        mode_i = mode if market_vol_i is not None else "HestonIV"
        tau_out, delta_put_out, iv_out = heston_iv_surface_matlab(
            eng=eng, p5=p5, tau=tau_arr, delta=delta_row, S0=S0_i,
            rd_vec=rd_i, rf_vec=rf_i, iv_seed=iv_seed,
            market_vol=market_vol_i, mode=mode_i, max_iters=max_iters
        )
        iv_aligned = align_heston_surface_to_axis(
            tau_target=tau_arr,
            delta_put_target=delta_put_axis,
            tau_out=tau_out,
            delta_put_out=delta_put_out,
            iv_out=iv_out,
            ndigits=6,
            allow_interp=True,
            debug=False,
            tag=f"idx={idx}",
        )
        out.append(iv_aligned.reshape(-1))  # tau-major
    return np.stack(out, axis=0)


def extract_spot_and_rate_curves_from_frame(
    frame: pd.DataFrame,
    tau_arr: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if "SpotRate" not in frame.columns:
        raise ValueError("Expected SpotRate in MarketEval/input frame for MarketVol benchmark evaluation.")

    tau_arr = np.asarray(tau_arr, dtype=float).reshape(-1)
    rate_pattern = re.compile(
        r"^(DomesticRate|DomesticInterestRate|ForeignRate|ForeignInterestRate)_tau_([0-9.\-eE]+)$"
    )
    rate_maps: dict[str, dict[float, str]] = {
        "domestic": {},
        "foreign": {},
    }

    for col in frame.columns:
        match = rate_pattern.match(str(col))
        if match is None:
            continue
        side_raw = match.group(1)
        tau_key = round(float(match.group(2)), 12)
        side = "domestic" if side_raw.startswith("Domestic") else "foreign"
        rate_maps[side][tau_key] = str(col)

    domestic_cols: list[str] = []
    foreign_cols: list[str] = []
    for tau in tau_arr:
        tau_key = round(float(tau), 12)
        if tau_key not in rate_maps["domestic"] or tau_key not in rate_maps["foreign"]:
            raise ValueError(f"Missing domestic/foreign rate column for tau={tau:.12g}.")
        domestic_cols.append(rate_maps["domestic"][tau_key])
        foreign_cols.append(rate_maps["foreign"][tau_key])

    S0 = frame["SpotRate"].to_numpy(dtype=float).reshape(-1)
    rd = frame[domestic_cols].to_numpy(dtype=float)
    rf = frame[foreign_cols].to_numpy(dtype=float)
    if not (np.isfinite(S0).all() and np.isfinite(rd).all() and np.isfinite(rf).all()):
        raise ValueError("Spot/rate inputs contain NaN/Inf.")
    return S0, rd, rf


# =============================================================================
# Model
# =============================================================================
import torch.nn.functional as F


class MSEWithLevelPenalty(nn.Module):
    def __init__(self, lambda_level: float = 0.2):
        super().__init__()
        self.lambda_level = float(lambda_level)

    def forward(self, pred: torch.Tensor, true: torch.Tensor) -> torch.Tensor:
        mse = F.mse_loss(pred, true)
        level_err = (pred - true).mean(dim=1)
        level_pen = (level_err ** 2).mean()
        return mse + self.lambda_level * level_pen


class ResidualBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.05, expansion: int = 4):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, expansion * dim)
        self.act = nn.SiLU()
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(expansion * dim, dim)

    def forward(self, x):
        h = self.norm(x)
        h = self.fc1(h)
        h = self.act(h)
        h = self.drop(h)
        h = self.fc2(h)
        h = self.drop(h)
        return x + h


class HestonIVANN(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers, output_dim, dropout_rate=0.05, expansion=4):
        super().__init__()
        self.in_proj = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.SiLU())
        self.blocks = nn.Sequential(
            *[ResidualBlock(hidden_dim, dropout=dropout_rate, expansion=expansion) for _ in range(num_layers)]
        )
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, output_dim)
        self.initialize_weights()

    def forward(self, x):
        x = self.in_proj(x)
        x = self.blocks(x)
        x = self.out_norm(x)
        return self.out_proj(x)

    def initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        for m in self.modules():
            if isinstance(m, ResidualBlock):
                nn.init.normal_(m.fc2.weight, mean=0.0, std=1e-3)
                if m.fc2.bias is not None:
                    nn.init.zeros_(m.fc2.bias)


# =============================================================================
# Column parsing helpers for MarketEval grid alignment
# =============================================================================
_IV_PAT_STRICT = re.compile(r"^IV_tau_([0-9.\-eE]+)_delta_([0-9.\-eE]+)$")
_TAU_MATCH_NDIGITS = 12


def _canonicalize_tau_for_matching(tau: float, ndigits: int = 12) -> float:
    tau = float(tau)
    months = tau * 12.0
    if math.isfinite(months):
        rounded_months = round(months)
        if abs(months - rounded_months) <= 1.0e-6 and rounded_months > 0:
            return round(float(rounded_months) / 12.0, ndigits)
    return round(tau, ndigits)


def _parse_iv_name_to_key(name: str, ndigits: int = 12):
    m = _IV_PAT_STRICT.match(name)
    if not m:
        return None
    tau = float(m.group(1))
    delt = float(m.group(2))
    return (_canonicalize_tau_for_matching(tau, ndigits=ndigits), round(delt, ndigits))


def _build_iv_key_map(cols, ndigits: int = 12):
    mp = {}
    for c in cols:
        if not isinstance(c, str) or (not c.startswith("IV_tau_")):
            continue
        k = _parse_iv_name_to_key(c, ndigits=ndigits)
        if k is None:
            continue
        mp[k] = c
    return mp


def _build_tau_delta_order_from_cols(cols_in_training_order: list):
    triples = []
    for c in cols_in_training_order:
        k = _parse_iv_name_to_key(c, ndigits=12)
        if k is None:
            continue
        triples.append((c, float(k[0]), float(k[1])))

    if not triples:
        return None, None, False

    tau_list = []
    seen_tau = set()
    for _, t, _ in triples:
        if t not in seen_tau:
            seen_tau.add(t)
            tau_list.append(t)

    t0 = tau_list[0]
    delta_list = [d for _, t, d in triples if t == t0]
    if len(delta_list) == 0:
        return None, None, False

    ok = True
    for t in tau_list:
        deltas_t = [d for _, tt, d in triples if tt == t]
        if deltas_t != delta_list:
            ok = False
            break

    ok = ok and (len(triples) == len(tau_list) * len(delta_list))
    return tau_list, delta_list, ok


def _tau_to_label(tau: float) -> str:
    tau = float(tau)
    months = tau * 12.0
    if abs(months - round(months)) < 1e-8 and months >= (1.0 - 1e-8) and months < (12.0 - 1e-8):
        return f"{int(round(months))}M"
    if abs(tau - round(tau)) < 1e-8:
        return f"{int(round(tau))}Y"
    return f"{tau:.12g}Y"


def _format_tau_list(taus) -> str:
    taus = [float(t) for t in taus]
    if not taus:
        return "(none)"
    return ", ".join(_tau_to_label(t) for t in taus)


def _parse_tau_filter_token(token: str) -> float:
    text = str(token).strip()
    if not text:
        raise ValueError("Empty tau token in tau filter.")

    text_upper = text.upper()
    if text_upper.endswith("M"):
        months = float(text_upper[:-1])
        if months <= 0.0:
            raise ValueError(f"Tau token must be positive, got {token!r}.")
        return months / 12.0

    if text_upper.endswith("Y"):
        years = float(text_upper[:-1])
        if years <= 0.0:
            raise ValueError(f"Tau token must be positive, got {token!r}.")
        return years

    years = float(text)
    if years <= 0.0:
        raise ValueError(f"Tau token must be positive, got {token!r}.")
    return years


def _extract_tau_list_from_iv_cols(cols, ndigits: int = _TAU_MATCH_NDIGITS, strict: bool = False):
    tau_list = []
    seen_tau = set()
    for c in cols:
        k = _parse_iv_name_to_key(c, ndigits=ndigits)
        if k is None:
            if strict:
                raise ValueError(f"Could not parse IV column name: {c}")
            continue
        tau_key = k[0]
        if tau_key not in seen_tau:
            seen_tau.add(tau_key)
            tau_list.append(float(tau_key))
    return tau_list


def parse_tau_filter_args(
    keep_tau_arg: str,
    drop_tau_arg: str,
    available_taus,
    ndigits: int = _TAU_MATCH_NDIGITS,
):
    keep_tokens = [tok.strip() for tok in str(keep_tau_arg or "").split(",") if tok.strip()]
    drop_tokens = [tok.strip() for tok in str(drop_tau_arg or "").split(",") if tok.strip()]

    if keep_tokens and drop_tokens:
        raise ValueError("Use only one of --keep_tau_train or --drop_tau_train, not both.")

    if keep_tokens:
        mode = "keep"
        requested_tokens = keep_tokens
    elif drop_tokens:
        mode = "drop"
        requested_tokens = drop_tokens
    else:
        mode = "none"
        requested_tokens = []

    available_tau_list = [float(t) for t in available_taus]
    available_map = {round(float(t), ndigits): float(t) for t in available_tau_list}
    available_label_map = {_tau_to_label(t).upper(): float(t) for t in available_tau_list}

    def _resolve_requested_tau(token: str, tau_val: float) -> tuple[float, float]:
        token_upper = str(token).strip().upper()
        if token_upper in available_label_map:
            matched = float(available_label_map[token_upper])
            return matched, round(matched, ndigits)

        tau_key = round(float(tau_val), ndigits)
        if tau_key in available_map:
            matched = float(available_map[tau_key])
            return matched, tau_key

        close_matches = [
            float(t)
            for t in available_tau_list
            if math.isclose(float(t), float(tau_val), rel_tol=0.0, abs_tol=5.0e-3)
        ]
        if close_matches:
            matched = min(close_matches, key=lambda t: abs(float(t) - float(tau_val)))
            return float(matched), round(float(matched), ndigits)

        available_text = ", ".join(f"{_tau_to_label(t)} ({float(t):.12g})" for t in available_tau_list)
        raise ValueError(
            f"Tau token {token!r} does not match the available training grid. "
            f"Available taus: {available_text}"
        )

    requested_tau = []
    requested_tau_keys = []
    seen_requested = set()
    for token in requested_tokens:
        tau_val = _parse_tau_filter_token(token)
        matched_tau, tau_key = _resolve_requested_tau(token, tau_val)
        if tau_key not in seen_requested:
            seen_requested.add(tau_key)
            requested_tau_keys.append(tau_key)
            requested_tau.append(float(matched_tau))

    return {
        "mode": mode,
        "requested_tokens": requested_tokens,
        "requested_tau": requested_tau,
        "requested_tau_keys": requested_tau_keys,
        "available_tau": available_tau_list,
    }


def filter_iv_columns_by_tau(
    iv_cols,
    keep_tau_arg: str = "",
    drop_tau_arg: str = "",
    ndigits: int = _TAU_MATCH_NDIGITS,
):
    available_tau = _extract_tau_list_from_iv_cols(iv_cols, ndigits=ndigits, strict=True)
    spec = parse_tau_filter_args(keep_tau_arg, drop_tau_arg, available_tau, ndigits=ndigits)
    requested_keys = set(spec["requested_tau_keys"])

    kept_cols = []
    dropped_cols = []

    for c in iv_cols:
        k = _parse_iv_name_to_key(c, ndigits=ndigits)
        if k is None:
            raise ValueError(f"Could not parse IV column name: {c}")

        tau_key = k[0]
        if spec["mode"] == "keep":
            use_col = tau_key in requested_keys
        elif spec["mode"] == "drop":
            use_col = tau_key not in requested_keys
        else:
            use_col = True

        if use_col:
            kept_cols.append(c)
        else:
            dropped_cols.append(c)

    if not kept_cols:
        raise ValueError("Tau filter removed all IV columns; no taus remain for training.")

    kept_tau = _extract_tau_list_from_iv_cols(kept_cols, ndigits=ndigits, strict=True)
    dropped_tau = _extract_tau_list_from_iv_cols(dropped_cols, ndigits=ndigits, strict=True) if dropped_cols else []

    return {
        **spec,
        "kept_cols": kept_cols,
        "dropped_cols": dropped_cols,
        "kept_tau": kept_tau,
        "dropped_tau": dropped_tau,
    }


def _require_rectangular_iv_grid(cols_in_training_order, context: str):
    if not cols_in_training_order:
        raise ValueError(f"[{context}] No IV columns were provided.")

    tau_list, delta_list, rectangular = _build_tau_delta_order_from_cols(cols_in_training_order)
    if not rectangular:
        raise ValueError(f"[{context}] Non-rectangular IV grid after tau filtering.")

    expected_dim = len(tau_list) * len(delta_list)
    if expected_dim != len(cols_in_training_order):
        raise ValueError(
            f"[{context}] Rectangular IV grid size mismatch: "
            f"len(cols)={len(cols_in_training_order)} but len(tau)*len(delta)={expected_dim}."
        )

    return np.array(tau_list, dtype=float), np.array(delta_list, dtype=float)


def _align_market_eval_iv_columns_to_training_grid(train_iv_cols, market_eval_iv_cols, context: str, market_eval_policy: str):
    pol = market_eval_policy.strip().upper()
    if pol not in {"STRICT", "INTERSECT"}:
        raise ValueError(f"[{context}] Unknown market_eval_policy={market_eval_policy}. Use STRICT or INTERSECT.")

    tau_arr, delta_arr = _require_rectangular_iv_grid(train_iv_cols, f"{context} trained IV grid")

    train_keys_in_order = []
    train_map = {}
    for c in train_iv_cols:
        key = _parse_iv_name_to_key(c, ndigits=_TAU_MATCH_NDIGITS)
        if key is None:
            raise ValueError(f"[{context}] Could not parse training IV column name: {c}")
        train_keys_in_order.append(key)
        train_map[key] = c

    # Match MarketEval columns by parsed (tau, delta) rather than by raw CSV order so
    # rebuilt panels remain compatible with a trained surrogate.
    market_eval_map = _build_iv_key_map(market_eval_iv_cols, ndigits=_TAU_MATCH_NDIGITS)
    missing_keys = [k for k in train_keys_in_order if k not in market_eval_map]
    if missing_keys:
        if pol == "STRICT":
            missing_taus = sorted({float(k[0]) for k in missing_keys})
            missing_cols = [train_map[k] for k in missing_keys[:12]]
            suffix = "..." if len(missing_keys) > 12 else ""
            raise ValueError(
                f"[{context}] MarketEval data does not fully cover the trained IV grid.\n"
                f"  Missing taus: {_format_tau_list(missing_taus)}\n"
                f"  Missing columns: {missing_cols}{suffix}"
            )
        # INTERSECT: restrict evaluation to the columns present in both grids.
        train_keys_in_order = [k for k in train_keys_in_order if k in market_eval_map]
        if not train_keys_in_order:
            raise ValueError(
                f"[{context}] INTERSECT policy: no overlap between the trained IV grid and MarketEval columns."
            )
        # Re-derive tau/delta arrays from the intersection subset.
        intersect_train_cols = [train_map[k] for k in train_keys_in_order]
        tau_arr, delta_arr = _require_rectangular_iv_grid(
            intersect_train_cols, f"{context} intersect IV grid"
        )

    eval_cols_train = [train_map[k] for k in train_keys_in_order]
    eval_cols_market_eval = [market_eval_map[k] for k in train_keys_in_order]

    extra_keys = [k for k in market_eval_map.keys() if k not in train_map]
    extra_taus = sorted({float(k[0]) for k in extra_keys}) if extra_keys else []

    return {
        "policy": pol,
        "eval_cols_train": eval_cols_train,
        "eval_cols_market_eval": eval_cols_market_eval,
        "tau_arr": tau_arr,
        "delta_arr": delta_arr,
        "extra_taus": extra_taus,
    }


def _delta_to_put(d: float) -> float:
    """Return the signed put-delta from a mixed-sign delta.

    Convention: puts arrive with negative delta (d < 0) and are returned as-is.
    Calls arrive with positive delta (d > 0) and are converted via d - 1 so the
    result is also negative.  Both puts and calls therefore produce a value in
    (-1, 0).  Use ``mixed_delta_to_putmag`` if you need the positive magnitude.
    """
    return d if d < 0.0 else (d - 1.0)


def save_param_timeseries(dates, true_params, pred_params, names, out_path: Path, title=""):
    # --- normalize inputs ---
    dates = pd.to_datetime(np.asarray(dates))
    true_params = np.asarray(true_params, float)
    pred_params = np.asarray(pred_params, float)

    n = len(names)
    fig, axes = plt.subplots(n, 1, figsize=(14, 2.6 * n), sharex=True)
    if n == 1:
        axes = [axes]

    for i, nm in enumerate(names):
        ax = axes[i]
        ax.plot(dates, true_params[:, i], label=LBL_HESTON, linewidth=1.8,
                color=STYLE_HESTON["color"], linestyle=STYLE_HESTON["linestyle"])
        ax.plot(dates, pred_params[:, i], label=LBL_NN, linewidth=1.8,
                color=STYLE_NN["color"], linestyle=STYLE_NN["linestyle"])
        ax.set_ylabel(nm)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right")

        # show day-of-month only
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%d'))

    axes[-1].set_xlabel("Date")
    fig.suptitle(title, y=1.01)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_param_daily_changes(dates, true_params, pred_params, names, out_path: Path, title=""):
    # --- normalize inputs ---
    dates = pd.to_datetime(np.asarray(dates))
    true_params = np.asarray(true_params, float)
    pred_params = np.asarray(pred_params, float)

    # day-to-day deltas
    d_true = np.diff(true_params, axis=0)
    d_pred = np.diff(pred_params, axis=0)
    d_dates = dates[1:]

    n = len(names)
    fig, axes = plt.subplots(n, 1, figsize=(14, 2.6 * n), sharex=True)
    if n == 1:
        axes = [axes]

    for i, nm in enumerate(names):
        ax = axes[i]
        ax.plot(d_dates, d_true[:, i], label=f"Δ {LBL_HESTON}", linewidth=1.8,
                color=STYLE_HESTON["color"], linestyle=STYLE_HESTON["linestyle"])
        ax.plot(d_dates, d_pred[:, i], label=f"Δ {LBL_NN}", linewidth=1.8,
                color=STYLE_NN["color"], linestyle=STYLE_NN["linestyle"])

        ax.axhline(0.0, linewidth=1.0)
        ax.set_ylabel(f"Δ {nm}")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right")

        # show day-of-month only
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%d'))

    axes[-1].set_xlabel("Date")
    fig.suptitle(title, y=1.01)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

def plot_iv2param_surface_compare(
    *,
    eng,
    run_plots_dir: Path,
    prefix: str,
    y_market_flat: np.ndarray,          # (N, n_tau*n_del), tau-major, delta_put_axis order
    y_market_unsorted: np.ndarray,      # (N, n_tau*n_del), tau-major, original mixed-delta order
    params_pred: np.ndarray,            # (N,5), NN predicted params (ORIGINAL units)
    params_heston: np.ndarray | None = None,  # optional, default None
    tau_arr: np.ndarray,
    delta_row_for_matlab: np.ndarray,   # mixed deltas for MATLAB (same meaning as param2iv)
    delta_put_axis: np.ndarray,         # sorted put-magnitude axis (0.05..0.95)
    sample_indices: list[int],
    sample_labels=None,                 # e.g. ["best","worst"] or dict {idx:"best",...}
    S0: float | np.ndarray = 1.0,
    rd_vec=None,
    rf_vec=None,
    matlab_max_iters: int = 50,
):
    """
    Consistent-with-param2iv plots:
      - filenames: *_best_*, *_worst_*
      - titles: 'Best {prefix} case' / 'Worst {prefix} case'
      - in MarketEval: also plot Heston-calibrated surface if params_heston is provided
    """
    run_plots_dir.mkdir(parents=True, exist_ok=True)

    tau_arr = np.asarray(tau_arr, dtype=float).reshape(-1)
    delta_put_axis = np.asarray(delta_put_axis, dtype=float).reshape(-1)

    n_tau = len(tau_arr)
    n_del = len(delta_put_axis)

    if y_market_flat.ndim != 2:
        raise ValueError(f"[plot_iv2param] y_market_flat must be 2D, got shape {y_market_flat.shape}")
    if y_market_flat.shape[1] != n_tau * n_del:
        raise ValueError(
            f"[plot_iv2param] y_market_flat has {y_market_flat.shape[1]} cols but n_tau*n_del={n_tau*n_del}. "
            "Ensure y_market_flat is (tau-major, delta_put_axis order)."
        )
    if params_pred.ndim != 2 or params_pred.shape[1] != 5:
        raise ValueError(f"[plot_iv2param] params_pred must be (N,5), got {params_pred.shape}")
    if params_pred.shape[0] != y_market_flat.shape[0]:
        raise ValueError(
            f"[plot_iv2param] params_pred rows {params_pred.shape[0]} != y_market_flat rows {y_market_flat.shape[0]}"
        )
    if params_heston is not None:
        if params_heston.ndim != 2 or params_heston.shape[1] != 5:
            raise ValueError(f"[plot_iv2param] params_heston must be (N,5), got {params_heston.shape}")
        if params_heston.shape[0] != y_market_flat.shape[0]:
            raise ValueError(
                f"[plot_iv2param] params_heston rows {params_heston.shape[0]} != y_market_flat rows {y_market_flat.shape[0]}"
            )

    # --------------------------
    # label normalization
    # --------------------------
    def _sanitize_label(s: str) -> str:
        s = str(s).strip().lower()
        s = re.sub(r"\s+", "_", s)
        s = re.sub(r"[^a-z0-9_\-]+", "", s)
        return s if s else "sample"

    if sample_labels is None:
        label_map = {idx: f"idx{idx}" for idx in sample_indices}
    elif isinstance(sample_labels, dict):
        label_map = {idx: _sanitize_label(sample_labels.get(idx, f"idx{idx}")) for idx in sample_indices}
    else:
        if len(sample_labels) != len(sample_indices):
            raise ValueError(
                f"[plot_iv2param] sample_labels length {len(sample_labels)} must match sample_indices length {len(sample_indices)}"
            )
        label_map = {idx: _sanitize_label(lbl) for idx, lbl in zip(sample_indices, sample_labels)}

    # reshape market surface
    vol_market_3d = y_market_flat.reshape(-1, n_tau, n_del)

    # --------------------------
    # MATLAB: surfaces from NN predicted params
    # --------------------------
    h_nn_surfs = heston_surface_flat_for_samples(
        eng=eng,
        X_params_np=params_pred.astype(float),
        tau_arr=tau_arr,
        delta_row=delta_row_for_matlab,
        delta_put_axis=delta_put_axis,
        sample_indices=sample_indices,
        S0=S0,
        rd_vec=rd_vec,
        rf_vec=rf_vec,
        market_iv_np=y_market_unsorted,
        mode="MarketVol",
        max_iters=int(matlab_max_iters),
    )

    y_nncalib_flat = np.full_like(y_market_flat, np.nan, dtype=float)
    for k, idx in enumerate(sample_indices):
        y_nncalib_flat[idx, :] = h_nn_surfs[k, :]
    vol_nncalib_3d = y_nncalib_flat.reshape(-1, n_tau, n_del)

    # --------------------------
    # MATLAB: surfaces from Heston rolling calibrated params (MarketEval only)
    # --------------------------
    y_hestoncalib_flat = None
    vol_hestoncalib_3d = None
    if params_heston is not None:
        h_heston_surfs = heston_surface_flat_for_samples(
            eng=eng,
            X_params_np=params_heston.astype(float),
            tau_arr=tau_arr,
            delta_row=delta_row_for_matlab,
            delta_put_axis=delta_put_axis,
            sample_indices=sample_indices,
            S0=S0,
            rd_vec=rd_vec,
            rf_vec=rf_vec,
            market_iv_np=y_market_unsorted,
            mode="MarketVol",
            max_iters=int(matlab_max_iters),
        )
        y_hestoncalib_flat = np.full_like(y_market_flat, np.nan, dtype=float)
        for k, idx in enumerate(sample_indices):
            y_hestoncalib_flat[idx, :] = h_heston_surfs[k, :]
        vol_hestoncalib_3d = y_hestoncalib_flat.reshape(-1, n_tau, n_del)

    # global z range based on plotted samples (Market + NN + optional Heston)
    mask_rows = np.isfinite(y_nncalib_flat).all(axis=1)
    if mask_rows.any():
        if y_hestoncalib_flat is not None:
            iv_min, iv_max = compute_global_iv_minmax(
                y_market_flat[mask_rows],
                y_nncalib_flat[mask_rows],
                y_hestoncalib_flat[mask_rows],
            )
        else:
            iv_min, iv_max = compute_global_iv_minmax(
                y_market_flat[mask_rows],
                y_nncalib_flat[mask_rows],
            )
    else:
        iv_min, iv_max = compute_global_iv_minmax(y_market_flat)

    prefix_clean = str(prefix)
    # -------------------------------------------------
    # Surface error logging (iv2param)  [RUN ONCE]
    # -------------------------------------------------
    for k, idx0 in enumerate(sample_indices):
        lbl = sample_labels[k] if (sample_labels is not None and not isinstance(sample_labels, dict)) else label_map[idx0]

        y_mkt = y_market_flat[idx0, :]
        y_nn  = h_nn_surfs[k, :]

        log_surface_errors(f"{prefix} fixedK / MarketVol benchmark {lbl} Market vs NN-Heston", y_mkt, y_nn)

        if y_hestoncalib_flat is not None and np.isfinite(y_hestoncalib_flat[idx0]).all():
            y_hes = y_hestoncalib_flat[idx0, :]
            log_surface_errors(f"{prefix} fixedK / MarketVol benchmark {lbl} Market vs Heston", y_mkt, y_hes)
            log_surface_errors(f"{prefix} fixedK / MarketVol benchmark {lbl} NN-Heston vs Heston", y_nn, y_hes)

    for idx in sample_indices:
        label = label_map[idx]
        is_named = label in ("best", "middle", "worst")

        if is_named:
            title_case = f"{label.capitalize()} {prefix_clean} case"
            file_tag = label
        else:
            title_case = f"{prefix_clean} idx={idx}"
            file_tag = f"idx{idx}"

        # adaptive z-range per sample (Market + NN + optional Heston)
        parts = [vol_market_3d[idx], vol_nncalib_3d[idx]]
        if vol_hestoncalib_3d is not None:
            parts.append(vol_hestoncalib_3d[idx])
        zmin, zmax = surface_minmax(np.concatenate(parts, axis=0), pad=0.05)

        # --- 3D wireframe: Market vs NNcalib, with optional HestonCalib overlay ---
        save_volatility_surface_wireframe(
            delta_put_axis, tau_arr,
            vol_market_3d, vol_nncalib_3d,
            idx,
            run_plots_dir / f"vol_surface_{file_tag}_{prefix_clean}.png",
            title=f"{title_case}",
            iv_min=iv_min, iv_max=iv_max,
            vol_heston_3d=vol_hestoncalib_3d,  # <-- third surface overlay
        )
        save_volatility_surface_wireframe(
            delta_put_axis, tau_arr,
            vol_market_3d, vol_nncalib_3d,
            idx,
            run_plots_dir / f"vol_surface_{file_tag}_{prefix_clean}_ADAPT.png",
            title=f"{title_case}",
            iv_min=zmin, iv_max=zmax,
            vol_heston_3d=vol_hestoncalib_3d,
        )

        # --- Curves panel: Market vs NNcalib, with optional HestonCalib in legend ---
        # save_curves_panel expects y_heston_np as a flat (N, n_tau*n_del) with NaNs for unplotted.
        save_curves_panel(
            y_market_flat, y_nncalib_flat,
            tau_arr, delta_put_axis,
            idx,
            run_plots_dir / f"curves_{file_tag}_{prefix_clean}.png",
            title_prefix=f"{title_case}",
            iv_min=iv_min, iv_max=iv_max,
            y_heston_np=y_hestoncalib_flat,  # <-- third curve set
        )
        save_curves_panel(
            y_market_flat, y_nncalib_flat,
            tau_arr, delta_put_axis,
            idx,
            run_plots_dir / f"curves_{file_tag}_{prefix_clean}_ADAPT.png",
            title_prefix=f"{title_case}",
            iv_min=zmin, iv_max=zmax,
            y_heston_np=y_hestoncalib_flat,
        )

        # --- 2D comparison heatmaps: keep Market vs NNcalib (as before) ---
        save_iv_surface_comparison(
            y_market_flat, y_nncalib_flat,
            tau_arr, delta_put_axis,
            idx,
            run_plots_dir / f"iv_compare_{file_tag}_{prefix_clean}.png",
            iv_min=iv_min, iv_max=iv_max,
        )

    # error heatmap across plotted samples (Market vs NNcalib)
    if mask_rows.any():
        save_error_heatmaps(
            y_market_flat[mask_rows], y_nncalib_flat[mask_rows],
            tau_arr, delta_put_axis,
            run_plots_dir / f"Market_vs_NNcalib_errors_{prefix_clean}.png"
        )

def surface_error_stats_all(y_true_flat: np.ndarray, y_pred_flat: np.ndarray, eps: float = 1e-12):
    """
    y_true_flat, y_pred_flat: (N, D)
    Returns per-sample arrays + summary dict with mean/std/median.
    """
    y_true = np.asarray(y_true_flat, dtype=float)
    y_pred = np.asarray(y_pred_flat, dtype=float)

    diff = y_true - y_pred
    mse = np.mean(diff**2, axis=1)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(diff), axis=1)

    # R2 per sample over D dims
    sse = np.sum((y_true - y_pred) ** 2, axis=1)
    ybar = np.mean(y_true, axis=1, keepdims=True)
    sst = np.sum((y_true - ybar) ** 2, axis=1)
    r2 = 1.0 - (sse / (sst + eps))

    # MAPE per sample (avoid div0)
    nz = np.abs(y_true) > eps
    mape = np.full((y_true.shape[0],), np.nan, dtype=float)
    # compute per-sample mape only over nonzero entries
    for i in range(y_true.shape[0]):
        mask = nz[i]
        if np.any(mask):
            mape[i] = np.mean(np.abs((y_true[i, mask] - y_pred[i, mask]) / y_true[i, mask])) * 100.0

    def summ(x):
        x = np.asarray(x, dtype=float)
        return {
            "mean": float(np.nanmean(x)),
            "std": float(np.nanstd(x)),
            "median": float(np.nanmedian(x)),
        }

    summary = {
        "mse": summ(mse),
        "rmse": summ(rmse),
        "r2": summ(r2),
        "mae": summ(mae),
        "mape": summ(mape),
    }
    return mse, rmse, r2, mae, mape, summary


def print_surface_error_summary(tag: str, summary: dict):
    s = summary
    print(
        f"[SURF ERR][{tag}][ALL] "
        f"MSE(mean/std/med)={s['mse']['mean']:.6g}/{s['mse']['std']:.6g}/{s['mse']['median']:.6g} | "
        f"RMSE={s['rmse']['mean']:.6g}/{s['rmse']['std']:.6g}/{s['rmse']['median']:.6g} | "
        f"R2={s['r2']['mean']:.6g}/{s['r2']['std']:.6g}/{s['r2']['median']:.6g} | "
        f"MAE={s['mae']['mean']:.6g}/{s['mae']['std']:.6g}/{s['mae']['median']:.6g} | "
        f"MAPE%={s['mape']['mean']:.6g}/{s['mape']['std']:.6g}/{s['mape']['median']:.6g}"
    )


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


def select_labeled_samples(
    sample_errors: np.ndarray,
    candidate_indices: np.ndarray | None = None,
    best_count: int = 1,
    middle_count: int = 1,
    worst_count: int = 1,
) -> list[tuple[int, str, float]]:
    errors = np.asarray(sample_errors, dtype=float).reshape(-1)
    if candidate_indices is None:
        candidates = np.arange(errors.size, dtype=int)
    else:
        candidates = np.asarray(candidate_indices, dtype=int).reshape(-1)
        if candidates.size != errors.size:
            raise ValueError("candidate_indices and sample_errors must have the same length.")

    valid = np.isfinite(errors)
    if not valid.any():
        return []

    ordered = np.argsort(errors[valid], kind="mergesort")
    ranked_indices = candidates[valid][ordered].astype(int).tolist()
    ranked_errors = errors[valid][ordered]
    error_by_index = {
        int(idx): float(err)
        for idx, err in zip(candidates[valid][ordered], ranked_errors)
    }

    buckets = select_rank_buckets(ranked_indices, best_count, middle_count, worst_count)
    selection: list[tuple[int, str, float]] = []
    for label in ("best", "middle", "worst"):
        for idx in buckets[label]:
            selection.append((int(idx), label, error_by_index[int(idx)]))
    return selection

# =============================================================================
# MarketEval evaluation + plots (includes optional MATLAB-Heston compare)
# =============================================================================
def run_market_eval_param2iv_and_plot_threeway(
    final_model: nn.Module,
    device: torch.device,
    run_dir: Path,
    models_dir: Path,
    market_eval_input_csv: str,
    market_eval_output_csv: str,
    market_eval_policy: str,
    market_eval_batch_size: int,
    matlab_enabled: bool,
    matlab_dir: str,
    matlab_genpath: bool,
    matlab_max_iters: int,
):
    validate_dir = run_dir / "validate"
    plots_dir_v = validate_dir / "plots"
    logs_dir_v = validate_dir / "logs"
    validate_dir.mkdir(parents=True, exist_ok=True)
    plots_dir_v.mkdir(parents=True, exist_ok=True)
    logs_dir_v.mkdir(parents=True, exist_ok=True)

    meta_path = models_dir / "model_meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"[MarketEval] Missing {meta_path}.")
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    mapping = (meta.get("mapping", "param2iv") or "param2iv").strip().lower()
    if mapping != "param2iv":
        print("[MarketEval] Skipping: model mapping is not param2iv.")
        return

    feature_cols_train = list(meta.get("feature_cols_train", []))
    output_cols_train = list(meta.get("output_cols_train", []))
    norm = meta.get("normalization", {}) or {}
    norm_type = (norm.get("type", "none") or "none").lower()

    x_norm = None
    y_norm = None
    if norm_type == "zscore":
        x_norm = ZScoreNormalizer(np.array(norm["x_mean"], np.float32), np.array(norm["x_std"], np.float32))
        y_norm = ZScoreNormalizer(np.array(norm["y_mean"], np.float32), np.array(norm["y_std"], np.float32))

    in_path = Path(market_eval_input_csv).expanduser().resolve()
    out_path = Path(market_eval_output_csv).expanduser().resolve()
    if not in_path.exists():
        raise FileNotFoundError(f"[MarketEval] input not found: {in_path}")
    if not out_path.exists():
        raise FileNotFoundError(f"[MarketEval] output not found: {out_path}")

    df_in = pd.read_csv(in_path)
    df_out = pd.read_csv(out_path)

    # Merge on Date when possible so parameter rows, rates, and market surfaces
    # stay aligned even when the public fixture is rebuilt independently.
    date_series = None
    if ("Date" in df_in.columns) and ("Date" in df_out.columns):
        merged = pd.merge(df_in, df_out, on="Date", how="inner")
        date_series = merged["Date"].copy()
        merged = merged.drop(columns=["Date"])
    else:
        merged = pd.concat([df_in, df_out], axis=1)
        if "Date" in merged.columns:
            date_series = merged["Date"].copy()
            merged = merged.drop(columns=["Date"])

    # X_market_eval params
    missing_inputs = [c for c in feature_cols_train if c not in merged.columns]
    if missing_inputs:
        raise ValueError(f"[MarketEval] Missing required INPUT columns: {missing_inputs[:12]}...")

    X_market_eval = merged[feature_cols_train].to_numpy(dtype=np.float32)
    if not np.isfinite(X_market_eval).all():
        raise ValueError("[MarketEval] X_market_eval has NaN/inf.")
    if x_norm is not None:
        X_market_eval_norm = x_norm.forward_np(X_market_eval)
    else:
        X_market_eval_norm = X_market_eval

    # The evaluation surface must be rebuilt in training order before metrics
    # are computed, otherwise the surrogate would be scored on a permuted grid.
    market_eval_iv_cols = [c for c in merged.columns if isinstance(c, str) and c.startswith("IV_tau_")]
    aligned = _align_market_eval_iv_columns_to_training_grid(
        output_cols_train,
        market_eval_iv_cols,
        context="MarketEval param2iv",
        market_eval_policy=market_eval_policy,
    )
    eval_cols_train = aligned["eval_cols_train"]
    eval_cols_market_eval = aligned["eval_cols_market_eval"]
    tau_arr = aligned["tau_arr"]
    delta_list = aligned["delta_arr"]
    idx_eval = [output_cols_train.index(c) for c in eval_cols_train]

    print(f"[MarketEval] policy={aligned['policy']} | trained_tau_grid={_format_tau_list(tau_arr)}")
    if aligned["extra_taus"]:
        print(f"[MarketEval] ignoring extra MarketEval taus outside the trained grid: {_format_tau_list(aligned['extra_taus'])}")
    print(f"[MarketEval] trained IV grid fully covered by MarketEval data ({len(eval_cols_train)} columns).")

    Y_market_eval = merged[eval_cols_market_eval].to_numpy(dtype=np.float32)
    if not np.isfinite(Y_market_eval).all():
        raise ValueError("[MarketEval] Y_market_eval has NaN/inf.")

    # Inference
    final_model.eval()
    ds = torch.utils.data.TensorDataset(torch.from_numpy(X_market_eval_norm))
    loader = DataLoader(ds, batch_size=market_eval_batch_size, shuffle=False, num_workers=0)

    preds_norm = []
    with torch.no_grad():
        for (xb,) in loader:
            xb = xb.to(device)
            out = final_model(xb)         # (N, full_output_dim training order)
            out_eval = out[:, idx_eval]   # only evaluated points
            preds_norm.append(out_eval.detach().cpu().numpy())
    y_pred = np.concatenate(preds_norm, axis=0)

    # inverse-transform to IV units
    if y_norm is not None:
        mean_eval = y_norm.mean[idx_eval]
        std_eval = y_norm.std[idx_eval]
        y_pred = y_pred * (std_eval[None, :] + 1e-12) + mean_eval[None, :]

    y_true = Y_market_eval
    y_market_unsorted = y_true.copy()

    # ---- per-date error plots (2024) ----
    if date_series is None:
        date_series = np.arange(y_true.shape[0]).astype(str)

    save_error_timeseries(
        dates=date_series,
        y_true=y_true,
        y_pred=y_pred,
        out_dir=plots_dir_v,
        prefix="2024_param2iv",
    )

    # Metrics
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_true, y_pred))
    mae = float(mean_absolute_error(y_true, y_pred))
    nz = np.abs(y_true) > 1e-12
    mape = float(np.mean(np.abs((y_true[nz] - y_pred[nz]) / y_true[nz])) * 100) if nz.any() else float("nan")

    with open(validate_dir / "market_eval_results.json", "w", encoding="utf-8") as f:
        json.dump({
            "mapping": "param2iv",
            "market_eval_input_csv": str(in_path),
            "market_eval_output_csv": str(out_path),
            "market_eval_policy": market_eval_policy,
            "n_samples": int(y_true.shape[0]),
            "n_outputs_used": int(y_true.shape[1]),
            "mse": mse,
            "rmse": rmse,
            "r2": r2,
            "mae": mae,
            "mape": mape,
            "normalization_used": norm_type,
            "iv_output_numeric_key_round_ndigits": 12,
            "train_tau_kept": [float(t) for t in tau_arr],
        }, f, indent=2)

    print(f"[MarketEval 2024] mse={mse:.10g} rmse={rmse:.10g} r2={r2:.6g} mae={mae:.10g} mape={mape:.6g}%")

    # Plot best/worst + optional Heston
    m_dim = len(tau_arr)
    d_dim = len(delta_list)

    vol_true_3d = y_true.reshape(-1, m_dim, d_dim)
    vol_pred_3d = y_pred.reshape(-1, m_dim, d_dim)

    per_sample_mse = np.mean((y_true - y_pred) ** 2, axis=1)

    delta_put_axis = np.array([-_delta_to_put(d) for d in delta_list], dtype=float)  # your MarketEval convention
    # For nice tick labels, ensure increasing order (0.05..0.95)
    delta_put_axis = np.sort(delta_put_axis)

    # If your surfaces are stored in delta_list order, we need reorder columns to match sorted delta_put_axis
    delta_put_unsorted = np.array([-_delta_to_put(d) for d in delta_list], dtype=float)
    col_order = np.argsort(delta_put_unsorted)
    vol_true_3d = vol_true_3d[:, :, col_order]
    vol_pred_3d = vol_pred_3d[:, :, col_order]

    y_true_sorted = vol_true_3d.reshape(-1, m_dim * d_dim)
    y_pred_sorted = vol_pred_3d.reshape(-1, m_dim * d_dim)
    # -------------------------------------------------
    # Surface error statistics across ALL MarketEval dates
    # -------------------------------------------------
    mse_s, rmse_s, r2_s, mae_s, mape_s, summ = surface_error_stats_all(y_true_sorted, y_pred_sorted)
    print_surface_error_summary("MarketEval 2024 param2iv Market vs NN", summ)

    y_heston_np = None
    vol_heston_3d = None

    if matlab_enabled:
        import matlab.engine
        print("[MATLAB][MarketEval] starting engine...")
        eng = matlab.engine.start_matlab()

        matlab_dir_abs = str(Path(matlab_dir).expanduser().resolve())
        if matlab_genpath:
            eng.addpath(eng.genpath(matlab_dir_abs), nargout=0)
            print(f"[MATLAB][MarketEval] addpath(genpath({matlab_dir_abs}))")
        else:
            eng.addpath(matlab_dir_abs, nargout=0)
            print(f"[MATLAB][MarketEval] addpath({matlab_dir_abs})")

        # delta_row passed to MATLAB: use original delta grid from parsed names (unsorted!)
        delta_row_for_matlab = np.array(delta_list, dtype=float)

        # Compute all dates once on the sorted put-delta axis used in plots.
        N = y_true_sorted.shape[0]
        P = y_true_sorted.shape[1]

        S0_market_eval, rd_market_eval, rf_market_eval = extract_spot_and_rate_curves_from_frame(merged, tau_arr)

        cache_npy = validate_dir / "matlab_heston_marketVolK_param2iv_2024.npy"

        if cache_npy.exists():
            try:
                y_heston_np = np.load(cache_npy)
                if y_heston_np.shape != (N, P) or (not np.isfinite(y_heston_np).all()):
                    print("[MATLAB][MarketEval] cache invalid shape/NaN; recomputing...")
                    y_heston_np = None
                else:
                    print(f"[MATLAB][MarketEval] loaded cached full-year Heston: {cache_npy}")
            except Exception as e:
                print(f"[MATLAB][MarketEval] failed to load cache; recomputing. err={e}")
                y_heston_np = None
        else:
            y_heston_np = None

        if y_heston_np is None:
            y_heston_np = np.full((N, P), np.nan, dtype=float)

            # batch to avoid MATLAB memory spikes
            matlab_batch = 25  # tune: 10/25/50
            all_idx = np.arange(N, dtype=int)

            for s in range(0, N, matlab_batch):
                idx_batch = all_idx[s:s + matlab_batch].tolist()

                h_batch = heston_surface_flat_for_samples(
                    eng=eng,
                    X_params_np=X_market_eval.astype(float),      # rolling params for each date
                    tau_arr=tau_arr,
                    delta_row=delta_row_for_matlab,
                    delta_put_axis=delta_put_axis,
                    sample_indices=idx_batch,             # <-- ALL dates via batching
                    S0=S0_market_eval,
                    rd_vec=rd_market_eval,
                    rf_vec=rf_market_eval,
                    market_iv_np=y_market_unsorted,
                    mode="MarketVol",
                    max_iters=int(matlab_max_iters),
                )  # shape: (len(idx_batch), P)

                y_heston_np[idx_batch, :] = h_batch

                if (s == 0) or (s + matlab_batch >= N) or ((s // matlab_batch) % 10 == 0):
                    print(f"[MATLAB][MarketEval] computed {min(s + matlab_batch, N)}/{N} rows")

            # save cache so future runs don't re-price
            np.save(cache_npy, y_heston_np)
            print(f"[MATLAB][MarketEval] saved cached full-year Heston: {cache_npy}")

        # mask rows where Heston exists (should be all True unless MATLAB returned NaNs)
        mask = np.isfinite(y_heston_np).all(axis=1)

        # --- Market vs Heston (rows where we have Heston) ---
        mse_s, rmse_s, r2_s, mae_s, mape_s, summ_mh = surface_error_stats_all(
            y_true_sorted[mask], y_heston_np[mask]
        )
        print_surface_error_summary(
            f"MarketEval 2024 param2iv fixedK / MarketVol benchmark Market vs Heston [rows={mask.sum()}]",
            summ_mh,
        )

        # --- NN vs Heston (rows where we have Heston) ---
        mse_s, rmse_s, r2_s, mae_s, mape_s, summ_nh = surface_error_stats_all(
            y_pred_sorted[mask], y_heston_np[mask]
        )
        print_surface_error_summary(
            f"MarketEval 2024 param2iv fixedK / MarketVol benchmark NN vs Heston [rows={mask.sum()}]",
            summ_nh,
        )

        vol_heston_3d = y_heston_np.reshape(-1, m_dim, d_dim)

        eng.quit()
        print("[MATLAB][MarketEval] engine quit.")

    iv_min, iv_max = compute_global_iv_minmax(y_true_sorted, y_pred_sorted, y_heston_np)

    selection_metric_name = "Market vs NN"
    selection = select_labeled_samples(per_sample_mse, best_count=1, middle_count=1, worst_count=1)
    if y_heston_np is not None:
        heston_mask = np.isfinite(y_heston_np).all(axis=1) & np.isfinite(y_pred_sorted).all(axis=1)
        if heston_mask.any():
            heston_vs_nn_mse = np.mean((y_heston_np[heston_mask] - y_pred_sorted[heston_mask]) ** 2, axis=1)
            selection = select_labeled_samples(
                heston_vs_nn_mse,
                candidate_indices=np.flatnonzero(heston_mask),
                best_count=1,
                middle_count=1,
                worst_count=1,
            )
            selection_metric_name = "fixedK / MarketVol benchmark Heston vs NN"
    if not selection:
        print("[MarketEval][PLOTS] No finite per-sample errors were available for best/middle/worst selection.")
        return

    for idx, label, metric in selection:
        print(f"[MarketEval SAMPLE][{selection_metric_name}] {label}={idx} mse={metric:.6g}")
        y_mkt = y_true_sorted[idx, :]
        y_nn = y_pred_sorted[idx, :]
        log_surface_errors(f"MarketEval 2024 {label} Market vs NN", y_mkt, y_nn)
        if y_heston_np is not None and np.isfinite(y_heston_np[idx]).all():
            y_hes = y_heston_np[idx, :]
            log_surface_errors(
                f"MarketEval 2024 {label} fixedK / MarketVol benchmark Market vs Heston",
                y_mkt,
                y_hes,
            )
            log_surface_errors(
                f"MarketEval 2024 {label} fixedK / MarketVol benchmark NN vs Heston",
                y_nn,
                y_hes,
            )

    prefix = "2024"
    save_error_heatmaps(y_true_sorted, y_pred_sorted, tau_arr, delta_put_axis, plots_dir_v / f"HestonNNErrors_{prefix}.png")

    for idx, label, _ in selection:
        title = f"{label.capitalize()} {prefix} case"
        zmin, zmax = surface_minmax(np.concatenate([vol_true_3d[idx], vol_pred_3d[idx]], axis=0), pad=0.05)

        save_volatility_surface_wireframe(
            delta_put_axis, tau_arr,
            vol_true_3d, vol_pred_3d,
            idx,
            plots_dir_v / f"vol_surface_{label}_{prefix}.png",
            title=title,
            iv_min=iv_min, iv_max=iv_max,
            vol_heston_3d=vol_heston_3d,
        )
        save_volatility_surface_wireframe(
            delta_put_axis, tau_arr,
            vol_true_3d, vol_pred_3d,
            idx,
            plots_dir_v / f"vol_surface_{label}_{prefix}_ADAPT.png",
            title=title,
            iv_min=zmin, iv_max=zmax,
            vol_heston_3d=vol_heston_3d,
        )
        save_curves_panel(
            y_true_sorted, y_pred_sorted,
            tau_arr, delta_put_axis,
            idx,
            plots_dir_v / f"curves_{label}_{prefix}.png",
            title_prefix=title,
            iv_min=iv_min, iv_max=iv_max,
            y_heston_np=y_heston_np,
        )
        save_curves_panel(
            y_true_sorted, y_pred_sorted,
            tau_arr, delta_put_axis,
            idx,
            plots_dir_v / f"curves_{label}_{prefix}_ADAPT.png",
            title_prefix=title,
            iv_min=zmin, iv_max=zmax,
            y_heston_np=y_heston_np,
        )
        save_iv_surface_comparison(
            y_true_sorted, y_pred_sorted,
            tau_arr, delta_put_axis,
            idx,
            plots_dir_v / f"iv_compare_{label}_{prefix}.png",
            iv_min=iv_min, iv_max=iv_max,
        )

    print(f"[MarketEval][PLOTS] saved under: {plots_dir_v}")

def run_market_eval_iv2param_and_validate(
    final_model: nn.Module,
    device: torch.device,
    run_dir: Path,
    models_dir: Path,
    market_eval_input_csv: str,   # has true params
    market_eval_output_csv: str,  # has market surface columns
    market_eval_policy: str,
    market_eval_batch_size: int,
    matlab_enabled: bool,
    matlab_dir: str,
    matlab_genpath: bool,
    matlab_max_iters: int,
):
    validate_dir = run_dir / "validate"
    plots_dir_v = validate_dir / "plots_iv2param"
    validate_dir.mkdir(parents=True, exist_ok=True)
    plots_dir_v.mkdir(parents=True, exist_ok=True)

    meta_path = models_dir / "model_meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"[MarketEval iv2param] Missing {meta_path}.")
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    mapping = (meta.get("mapping", "param2iv") or "param2iv").strip().lower()
    if mapping != "iv2param":
        print("[MarketEval iv2param] Skipping: model mapping is not iv2param.")
        return

    feature_cols_train = list(meta.get("feature_cols_train", []))  # IV cols in training order
    output_cols_train = list(meta.get("output_cols_train", []))    # ["kappa","vbar","sigma","rho","v0"]
    norm = meta.get("normalization", {}) or {}
    norm_type = (norm.get("type", "none") or "none").lower()

    x_norm = None
    y_norm = None
    if norm_type == "zscore":
        x_norm = ZScoreNormalizer(np.array(norm["x_mean"], np.float32), np.array(norm["x_std"], np.float32))
        y_norm = ZScoreNormalizer(np.array(norm["y_mean"], np.float32), np.array(norm["y_std"], np.float32))

    in_path = Path(market_eval_input_csv).expanduser().resolve()
    out_path = Path(market_eval_output_csv).expanduser().resolve()
    if not in_path.exists():
        raise FileNotFoundError(f"[MarketEval iv2param] input not found: {in_path}")
    if not out_path.exists():
        raise FileNotFoundError(f"[MarketEval iv2param] output not found: {out_path}")

    df_in = pd.read_csv(in_path)   # has params + maybe Date
    df_out = pd.read_csv(out_path) # has IV_tau_* columns + maybe Date

    # merge by Date if present
    dates = None
    if ("Date" in df_in.columns) and ("Date" in df_out.columns):
        merged = pd.merge(df_in, df_out, on="Date", how="inner")
        dates = merged["Date"].astype(str).to_numpy()
    else:
        merged = pd.concat([df_in, df_out], axis=1)
        if "Date" in merged.columns:
            dates = merged["Date"].astype(str).to_numpy()

    # ----- Y_true params -----
    missing_y = [c for c in output_cols_train if c not in merged.columns]
    if missing_y:
        raise ValueError(f"[MarketEval iv2param] Missing true parameter columns in the market-evaluation input panel: {missing_y}")

    y_true_params = merged[output_cols_train].to_numpy(dtype=np.float32)
    if not np.isfinite(y_true_params).all():
        raise ValueError("[MarketEval iv2param] y_true_params has NaN/inf.")

    # The inverse network expects the exact training IV grid in training order.
    # Rebuild that ordering explicitly before inference.
    market_eval_iv_cols = [c for c in merged.columns if isinstance(c, str) and c.startswith("IV_tau_")]
    aligned = _align_market_eval_iv_columns_to_training_grid(
        feature_cols_train,
        market_eval_iv_cols,
        context="MarketEval iv2param",
        market_eval_policy=market_eval_policy,
    )
    eval_cols_train = aligned["eval_cols_train"]
    eval_cols_market_eval = aligned["eval_cols_market_eval"]
    tau_arr = aligned["tau_arr"]
    delta_row_mixed = aligned["delta_arr"]

    print(f"[MarketEval iv2param] policy={aligned['policy']} | trained_tau_grid={_format_tau_list(tau_arr)}")
    if aligned["extra_taus"]:
        print(
            f"[MarketEval iv2param] ignoring extra MarketEval taus outside the trained grid: "
            f"{_format_tau_list(aligned['extra_taus'])}"
        )
    print(f"[MarketEval iv2param] trained IV grid fully covered by MarketEval data ({len(eval_cols_train)} columns).")

    X_market_eval = merged[eval_cols_market_eval].to_numpy(dtype=np.float32)
    if not np.isfinite(X_market_eval).all():
        raise ValueError("[MarketEval iv2param] X_market_eval (market surface) has NaN/inf.")

    input_dim = len(feature_cols_train)
    if len(eval_cols_train) != input_dim:
        raise ValueError(
            f"[MarketEval iv2param] Trained IV grid size mismatch: expected input_dim={input_dim}, "
            f"got {len(eval_cols_train)} aligned IV columns."
        )
    X_full = X_market_eval

    # normalize X
    X_model = x_norm.forward_np(X_full) if x_norm is not None else X_full

    # inference: predict params
    final_model.eval()
    ds = torch.utils.data.TensorDataset(torch.from_numpy(X_model))
    loader = DataLoader(ds, batch_size=market_eval_batch_size, shuffle=False, num_workers=0)

    preds_norm = []
    with torch.no_grad():
        for (xb,) in loader:
            xb = xb.to(device)
            out = final_model(xb)
            preds_norm.append(out.detach().cpu().numpy())
    y_pred_params = np.concatenate(preds_norm, axis=0)

    # inverse-transform params
    if y_norm is not None:
        y_pred_params = y_norm.inverse_np(y_pred_params.astype(np.float32))

    # ---- per-date error plots (2024) ----
    if dates is None:
        dates = np.arange(y_true_params.shape[0]).astype(str)

    save_error_timeseries(
        dates=dates,
        y_true=y_true_params,
        y_pred=y_pred_params,
        out_dir=plots_dir_v,
        prefix="2024_iv2param",
    )

    # metrics on params
    mse = float(mean_squared_error(y_true_params, y_pred_params))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_true_params, y_pred_params))
    mae = float(mean_absolute_error(y_true_params, y_pred_params))

    with open(validate_dir / "market_eval_iv2param_results.json", "w", encoding="utf-8") as f:
        json.dump({
            "mapping": "iv2param",
            "market_eval_input_csv": str(in_path),
            "market_eval_output_csv": str(out_path),
            "market_eval_policy": market_eval_policy,
            "n_samples": int(y_true_params.shape[0]),
            "mse_params": mse,
            "rmse_params": rmse,
            "r2_params": r2,
            "mae_params": mae,
            "normalization_used": norm_type,
            "train_tau_kept": [float(t) for t in tau_arr],
        }, f, indent=2)

    print(f"[MarketEval 2024 iv2param] mse={mse:.6g} rmse={rmse:.6g} r2={r2:.6g} mae={mae:.6g}")

    # ----- save params time series + day-to-day drift -----
    if dates is None:
        dates = np.arange(y_true_params.shape[0]).astype(str)

    df_ts = pd.DataFrame({"Date": dates})
    for j, nm in enumerate(output_cols_train):
        df_ts[f"{nm}_true"] = y_true_params[:, j]
        df_ts[f"{nm}_pred"] = y_pred_params[:, j]
        df_ts[f"{nm}_diff"] = y_pred_params[:, j] - y_true_params[:, j]
    # daily deltas
    for j, nm in enumerate(output_cols_train):
        d_true = np.r_[np.nan, np.diff(y_true_params[:, j])]
        d_pred = np.r_[np.nan, np.diff(y_pred_params[:, j])]
        df_ts[f"d{nm}_true"] = d_true
        df_ts[f"d{nm}_pred"] = d_pred
        df_ts[f"d{nm}_diff"] = d_pred - d_true

    df_ts.to_csv(validate_dir / "params_timeseries_iv2param.csv", index=False)

    _market_eval_year = str(pd.to_datetime(dates).year[0]) if len(dates) > 0 else "MarketEval"
    save_param_timeseries(
        dates, y_true_params, y_pred_params, output_cols_train,
        plots_dir_v / "params_timeseries.png",
        title=f"{_market_eval_year} params: Heston(rolling true) vs NN(iv2param)"
    )
    save_param_daily_changes(
        dates, y_true_params, y_pred_params, output_cols_train,
        plots_dir_v / "params_daily_changes.png",
        title=f"{_market_eval_year} day-to-day drift: Δ true vs Δ NN"
    )

    # ----- surface plots: Market vs MATLAB surface from NN params -----
    if matlab_enabled:
        import matlab.engine
        print("[MATLAB][MarketEval iv2param] starting engine...")
        eng = matlab.engine.start_matlab()

        matlab_dir_abs = str(Path(matlab_dir).expanduser().resolve())
        if matlab_genpath:
            eng.addpath(eng.genpath(matlab_dir_abs), nargout=0)
            print(f"[MATLAB][MarketEval iv2param] addpath(genpath({matlab_dir_abs}))")
        else:
            eng.addpath(matlab_dir_abs, nargout=0)
            print(f"[MATLAB][MarketEval iv2param] addpath({matlab_dir_abs})")

        # Build tau/delta axes from training feature cols (rectangular check)
        tau_arr = np.array(tau_arr, dtype=float)
        delta_row_for_matlab = np.array(delta_row_mixed, dtype=float)
        S0_market_eval, rd_market_eval, rf_market_eval = extract_spot_and_rate_curves_from_frame(merged, tau_arr)

        # convert to put-magnitude axis like your TEST block and sort
        def mixed_delta_to_putmag(d):
            return (-d) if (d < 0.0) else (1.0 - d)

        delta_put_unsorted = np.array([mixed_delta_to_putmag(d) for d in delta_row_for_matlab], dtype=float)
        col_order = np.argsort(delta_put_unsorted)
        delta_put_axis = np.sort(delta_put_unsorted)

        # market surface must be reshaped in same order
        y_market_unsorted = X_full.astype(float).copy()
        y_market_full = X_full.astype(float).reshape(-1, len(tau_arr), len(delta_put_axis))
        y_market_full = y_market_full[:, :, col_order]
        y_market_flat = y_market_full.reshape(-1, len(tau_arr) * len(delta_put_axis))

        # Choose best and worst dates by surface MSE: Market vs NN-Heston.
        N = y_market_flat.shape[0]
        candidates = np.arange(N)

        # Build NN-Heston surfaces for ALL candidate dates
        # (MATLAB pricing is expensive but Jan has small N, so fine)
        h_nn_all = heston_surface_flat_for_samples(
            eng=eng,
            X_params_np=y_pred_params.astype(float),  # NN predicted params (original units)
            tau_arr=tau_arr,
            delta_row=delta_row_for_matlab,
            delta_put_axis=delta_put_axis,
            sample_indices=candidates.tolist(),
            S0=S0_market_eval,
            rd_vec=rd_market_eval,
            rf_vec=rf_market_eval,
            market_iv_np=y_market_unsorted,
            mode="MarketVol",
            max_iters=int(matlab_max_iters),
        )  # shape: (len(candidates), n_tau*n_del)

        # --- per-date surface MSE: Market vs NN-Heston ---
        diff = y_market_flat[candidates, :] - h_nn_all
        surf_mse = np.mean(diff ** 2, axis=1)  # shape: (len(candidates),)

        # Compute Heston surfaces (rolling true params)
        h_heston_all = heston_surface_flat_for_samples(
            eng=eng,
            X_params_np=y_true_params.astype(float),  # rolling calibrated Heston params (true)
            tau_arr=tau_arr,
            delta_row=delta_row_for_matlab,
            delta_put_axis=delta_put_axis,
            sample_indices=candidates.tolist(),
            S0=S0_market_eval,
            rd_vec=rd_market_eval,
            rf_vec=rf_market_eval,
            market_iv_np=y_market_unsorted,
            mode="MarketVol",
            max_iters=int(matlab_max_iters),
        )  # shape: (len(candidates), n_tau*n_del)

        # Surface-error over time (iv2param): Market vs NN-Heston
        # NOTE: h_nn_all is aligned to (tau-major, delta_put_axis order),
        # and y_market_flat was constructed in the same order -> directly comparable.

        dates_arr = np.asarray(dates)  # strings OK; save_error_timeseries converts to datetime
        dates_c = dates_arr[candidates]

        # 1) Market vs NN-Heston on the fixed market-derived K* benchmark grid
        save_error_timeseries(
            dates=dates_c,
            y_true=y_market_flat[candidates, :],
            y_pred=h_nn_all,
            out_dir=plots_dir_v,
            prefix="2024_iv2param_surface_Mkt_vs_NNHeston",
        )

        # 2) Market vs Heston (rolling params -> MATLAB surface) on the fixed market-derived K* benchmark grid
        save_error_timeseries(
            dates=dates_c,
            y_true=y_market_flat[candidates, :],
            y_pred=h_heston_all,
            out_dir=plots_dir_v,
            prefix="2024_iv2param_surface_Mkt_vs_Heston",
        )

        # 3) NN-Heston vs Heston (surface space) on the fixed market-derived K* benchmark grid
        save_error_timeseries(
            dates=dates_c,
            y_true=h_heston_all,
            y_pred=h_nn_all,
            out_dir=plots_dir_v,
            prefix="2024_iv2param_surface_NNHeston_vs_Heston",
        )

        print("[MarketEval iv2param] saved fixedK / MarketVol benchmark surface-error time series: "
              "Mkt vs NN-Heston | Mkt vs Heston | NN-Heston vs Heston")

        # --------------------------------------------
        # Summary stats (mean/std/median) for each
        # --------------------------------------------
        def _surf_stats(label: str, y_true_s: np.ndarray, y_pred_s: np.ndarray):
            diff = y_true_s - y_pred_s
            mse = np.mean(diff ** 2, axis=1)
            rmse = np.sqrt(mse)
            mae = np.mean(np.abs(diff), axis=1)

            sse = np.sum((y_true_s - y_pred_s) ** 2, axis=1)
            sst = np.sum((y_true_s - np.mean(y_true_s, axis=1, keepdims=True)) ** 2, axis=1)
            r2 = 1.0 - (sse / (sst + 1e-12))

            def _summ(x):
                return float(np.mean(x)), float(np.std(x)), float(np.median(x))

            m_mse, s_mse, med_mse = _summ(mse)
            m_rmse, s_rmse, med_rmse = _summ(rmse)
            m_mae, s_mae, med_mae = _summ(mae)
            m_r2, s_r2, med_r2 = _summ(r2)

            print(f"[SURF ERR][2024 {label}][ALL DATES]"
                  f" MSE(mean/std/med)={m_mse:.6g}/{s_mse:.6g}/{med_mse:.6g}"
                  f" | RMSE(mean/std/med)={m_rmse:.6g}/{s_rmse:.6g}/{med_rmse:.6g}"
                  f" | R2(mean/std/med)={m_r2:.6g}/{s_r2:.6g}/{med_r2:.6g}"
                  f" | MAE(mean/std/med)={m_mae:.6g}/{s_mae:.6g}/{med_mae:.6g}")

        _surf_stats("fixedK / MarketVol benchmark Market vs NN-Heston", y_market_flat[candidates, :], h_nn_all)
        _surf_stats("fixedK / MarketVol benchmark Market vs Heston", y_market_flat[candidates, :], h_heston_all)
        _surf_stats("fixedK / MarketVol benchmark NN-Heston vs Heston", h_heston_all, h_nn_all)

        rank_nn_vs_no = True
        if rank_nn_vs_no:
            selection_metric = np.mean((h_heston_all - h_nn_all) ** 2, axis=1)
            selection_metric_name = "fixedK / MarketVol benchmark Heston vs NN-Heston"
        else:
            selection_metric = surf_mse
            selection_metric_name = "fixedK / MarketVol benchmark Market vs NN-Heston"

        selection = select_labeled_samples(
            selection_metric,
            candidate_indices=candidates,
            best_count=1,
            middle_count=1,
            worst_count=1,
        )
        if not selection:
            print("[MarketEval iv2param][PLOTS] No finite per-sample errors were available for best/middle/worst selection.")
            eng.quit()
            print("[MATLAB][MarketEval iv2param] engine quit.")
            print(f"[MarketEval iv2param][PLOTS] saved under: {plots_dir_v}")
            return

        for idx, label, metric in selection:
            print(f"[MarketEval iv2param][SURF SELECT][{selection_metric_name}] {label}={idx} mse={metric:.6g}")

        plot_iv2param_surface_compare(
            eng=eng,
            run_plots_dir=plots_dir_v,
            prefix="2024",
            y_market_flat=y_market_flat,
            y_market_unsorted=y_market_unsorted,
            params_pred=y_pred_params,  # NN predicted params
            params_heston=y_true_params,  # Reference Heston parameters from the market-evaluation input panel.
            tau_arr=tau_arr,
            delta_row_for_matlab=delta_row_for_matlab,  # mixed deltas (from training grid)
            delta_put_axis=delta_put_axis,
            sample_indices=[idx for idx, _, _ in selection],
            sample_labels=[label for _, label, _ in selection],
            S0=S0_market_eval,
            rd_vec=rd_market_eval,
            rf_vec=rf_market_eval,
            matlab_max_iters=int(matlab_max_iters),
        )

        eng.quit()
        print("[MATLAB][MarketEval iv2param] engine quit.")

    print(f"[MarketEval iv2param][PLOTS] saved under: {plots_dir_v}")


# -------------------------
# SHAP helpers (always-on)
# -------------------------

SHAP_BG = 256          # background size
SHAP_EXPLAIN = 512     # explained set size
SHAP_MAX_DISPLAY = 30  # top features shown per plot
SHAP_PARAM2IV_N_OUT = 12  # only explain a few IV nodes (avoid 100+ outputs)

def _collect_X_modelspace(loader, n, device):
    xs = []
    for xb, _ in loader:
        xs.append(xb)
        if sum(t.shape[0] for t in xs) >= n:
            break
    X = torch.cat(xs, dim=0)[:n]
    return X.to(device)

def _x_to_orig_units(X_model, mean_x, std_x, device):
    if (mean_x is None) or (std_x is None):
        return X_model
    mean = torch.tensor(mean_x, dtype=torch.float32, device=device)
    std  = torch.tensor(std_x,  dtype=torch.float32, device=device)
    return X_model * std + mean

class WrappedModelOrigUnitsSelectOutputs(torch.nn.Module):
    """
    Forward expects X in ORIGINAL units.
    Internally normalizes X, runs model, then denormalizes Y back to ORIGINAL units.
    Optionally selects only certain output indices (critical for param2iv SHAP).
    """
    def __init__(self, model, mean_x, std_x, mean_y, std_y, device, out_idx=None):
        super().__init__()
        self.model = model
        self.device = device
        self.out_idx = out_idx

        self.use_x = (mean_x is not None) and (std_x is not None)
        self.use_y = (mean_y is not None) and (std_y is not None)

        if self.use_x:
            self.mean_x = torch.tensor(mean_x, dtype=torch.float32, device=device)
            self.std_x  = torch.tensor(std_x,  dtype=torch.float32, device=device)
        if self.use_y:
            self.mean_y = torch.tensor(mean_y, dtype=torch.float32, device=device)
            self.std_y  = torch.tensor(std_y,  dtype=torch.float32, device=device)

    def forward(self, x_orig):
        x = x_orig
        if self.use_x:
            x = (x - self.mean_x) / self.std_x

        y = self.model(x)

        if self.use_y:
            y = y * self.std_y + self.mean_y

        if self.out_idx is not None:
            y = y[:, self.out_idx]
        return y

def _select_param2iv_outputs(output_cols, n_pick=12):
    """
    output_cols are strings like 'IV_tau_0.0833_delta_-0.25'
    Pick ~ATM + wings across maturities to explain.
    """
    pat = re.compile(r"^IV_tau_([0-9.]+)_delta_([\-0-9.]+)$")
    parsed = []
    for j, c in enumerate(output_cols):
        m = pat.match(c)
        if m:
            tau = float(m.group(1))
            delt = float(m.group(2))
            parsed.append((j, tau, delt, c))

    if not parsed:
        idxs = list(range(min(n_pick, len(output_cols))))
        names = [output_cols[i] for i in idxs]
        return idxs, names

    def putmag(d):
        return (-d) if d < 0 else (1.0 - d)

    parsed.sort(key=lambda x: x[1])
    taus = sorted(set(t for _, t, _, _ in parsed))

    # choose a small subset of taus evenly
    if len(taus) > max(1, n_pick // 3):
        step = max(1, len(taus) // max(1, n_pick // 3))
        taus = taus[::step]

    picks = []
    for tau in taus:
        nodes = [(j, d, c) for (j, t, d, c) in parsed if abs(t - tau) < 1e-12]
        if not nodes:
            continue
        # choose closest to put-mags: ATM~0.50, wing~0.10, deep~0.05
        targets = [0.50, 0.10, 0.05]
        for tgt in targets:
            best = min(nodes, key=lambda x: abs(putmag(x[1]) - tgt))
            picks.append(best)
        if len(picks) >= n_pick:
            break

    seen = set()
    idxs, names = [], []
    for j, d, c in picks:
        if j not in seen:
            seen.add(j)
            idxs.append(j)
            names.append(c)
        if len(idxs) >= n_pick:
            break
    return idxs, names

# -------------------------
# SHAP label formatting (pretty tau/delta like your 2D plots)
# -------------------------
_IV_PAT = re.compile(r"^IV_tau_([0-9.\-eE]+)_delta_([0-9.\-eE]+)$")

def _fmt_tau_label(tau: float) -> str:
    # match your curves_panel style: <1Y -> months, else years
    if tau < 1.0:
        m = int(np.clip(np.round(tau * 12.0), 1, 11))  # 1M..11M
        return f"{m}M"
    # 1Y..5Y (or any integer Y); keep 2dp if not near integer
    if abs(tau - round(tau)) < 1e-10:
        return f"{int(round(tau))}Y"
    return f"{tau:.2f}Y"

def _fmt_delta_label(d: float) -> str:
    # treat 0.5 as ATM (common in your grid)
    if abs(d - 0.5) < 1e-10:
        return "ATM"
    # keep sign for puts; keep plain number for calls
    # (no leading '+' looks closer to your plot labels)
    return f"{d:.2f}"

def pretty_iv_feature_name(name: str) -> str:
    """
    Convert: IV_tau_0.333333333333_delta_-0.05
    To:      Tau=4M, Delta=-0.05
    """
    m = _IV_PAT.match(str(name))
    if not m:
        return str(name)
    tau = float(m.group(1))
    d   = float(m.group(2))
    return f"Tau={_fmt_tau_label(tau)}, Delta={_fmt_delta_label(d)}"


def _run_shap_gradient(wrapped_model, X_bg, X_explain, out_dir, feature_names, output_names=None):
    """
    Uses GradientExplainer (fast). Saves a bar summary plot per output.
    Returns shap_values list: len = n_outputs (of wrapped model).
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    wrapped_model.eval()
    explainer = shap.GradientExplainer(wrapped_model, X_bg)
    shap_vals = explainer.shap_values(X_explain)

    if isinstance(shap_vals, list):
        pass
    else:
        sv = np.asarray(shap_vals)
        N = X_explain.shape[0]

        # Case A: (N, n_features, n_outputs)
        if sv.ndim == 3 and sv.shape[0] == N:
            shap_vals = [sv[:, :, k] for k in range(sv.shape[2])]

        # Case B: (n_outputs, N, n_features)
        elif sv.ndim == 3 and sv.shape[1] == N:
            shap_vals = [sv[k, :, :] for k in range(sv.shape[0])]

        # Case C: single output (N, n_features)
        elif sv.ndim == 2:
            shap_vals = [sv]

        else:
            raise RuntimeError(f"[SHAP] Unexpected shap_vals shape: {sv.shape}")

    print("[SHAP] n_outputs =", len(shap_vals), "| each =", shap_vals[0].shape)


    X_ex_np = X_explain.detach().cpu().numpy()
    feature_names_np = np.asarray([pretty_iv_feature_name(n) for n in feature_names], dtype=object)
    for k, sv in enumerate(shap_vals):
        title = output_names[k] if (output_names and k < len(output_names)) else f"output_{k}"
        plt.figure()
        shap.summary_plot(
            sv, X_ex_np,
            feature_names=feature_names_np,
            plot_type="bar",
            max_display=SHAP_MAX_DISPLAY,
            show=False
        )

        plt.title(f"SHAP | {title}")
        plt.tight_layout()
        plt.savefig(out_dir / f"shap_bar_{k}_{title}.png", dpi=200)
        plt.close()

    return shap_vals


# =============================================================================
# CLI
# =============================================================================
def parse_args():
    p = argparse.ArgumentParser("Train Heston IV NN from preprocessed NPY (memmap)")

    p.add_argument("--data_dir", required=True, type=str)

    p.add_argument("--mapping", type=str, default="param2iv", choices=["param2iv", "iv2param"])

    p.add_argument("--out_base", type=str, default="")
    p.add_argument("--run_name", type=str, default="DNN_row_gaussian")

    p.add_argument("--batch_size", type=int, default=4096)
    p.add_argument("--num_workers", type=int, default=DEFAULT_NUM_WORKERS)
    p.add_argument("--seed", type=int, default=66)
    p.add_argument("--train_frac", type=float, default=0.7)
    p.add_argument("--val_frac", type=float, default=0.1)

    p.add_argument("--tune_epochs", type=int, default=3)
    p.add_argument("--train_epochs", type=int, default=30)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument(
        "--checkpoint_every",
        type=int,
        default=50,
        help="Save a resumable training checkpoint every N epochs and on completion.",
    )
    p.add_argument(
        "--resume_checkpoint",
        type=str,
        default="",
        help="Resume from a checkpoint saved under a previous run_dir/checkpoints folder.",
    )
    p.add_argument(
        "--no_checkpoints",
        action="store_true",
        help="Disable periodic training checkpoints.",
    )

    p.add_argument("--amp", action="store_true")
    p.add_argument("--no_normalize", action="store_true")
    p.add_argument("--consistency_weight", type=float, default=0.02)
    p.add_argument("--iv_noise_std", type=float, default=0.005)

    p.add_argument(
        "--drop_tau_train",
        type=str,
        default="",
        help="Drop tau(s) from the training/evaluation IV grid. "
             "Accepts comma-separated year values or labels like 3M,1Y,1.5Y."
    )
    p.add_argument(
        "--keep_tau_train",
        type=str,
        default="",
        help="Keep only the selected tau(s) in the training/evaluation IV grid. "
             "Accepts comma-separated year values or labels like 3M,1Y,1.5Y."
    )

    # MATLAB compare controls
    p.add_argument("--plot_heston_compare", action="store_true",
                   help="Generate MATLAB-Heston IV for best/worst and plot Market vs NN vs Heston.")
    p.add_argument("--matlab_dir", type=str, default=DEFAULT_MATLAB_DIR,
                   help="Folder containing MATLAB functions (incl heston_iv_surface_from_params.m).")
    p.add_argument("--matlab_genpath", action="store_true",
                   help="If set, addpath(genpath(matlab_dir)); else addpath(matlab_dir).")
    p.add_argument("--matlab_max_iters", type=int, default=50)

    # Market evaluation inputs used by the transfer and calibration checks.
    p.add_argument("--market_eval_input_csv", type=str, default="", help="Market-evaluation input CSV (params for param2iv).")
    p.add_argument("--market_eval_output_csv", type=str, default="", help="Market-evaluation output CSV (IV_tau_*_delta_* columns).")
    p.add_argument("--market_eval_policy", type=str, default="INTERSECT", choices=["STRICT", "INTERSECT"])
    p.add_argument("--market_eval_batch_size", type=int, default=4096)

    p.add_argument("--teacher_param2iv_ckpt", type=str, default="")
    p.add_argument("--surface_weight", type=float, default=0.2)  # α for surface loss
    p.add_argument("--use_sensitivity_weights", action="store_true")
    p.add_argument("--sens_eps_rel", type=float, default=0.01)  # 1% perturbation

    # -----------------------------
    # Two-phase iv2param controls
    # -----------------------------
    p.add_argument("--phase2", action="store_true",
                   help="Enable 2-phase iv2param training (Phase1 then Phase2 finetune).")

    p.add_argument("--ph1_clip", type=float, default=1.0,
                   help="Grad clip norm for Phase 1 (default=1.0).")
    p.add_argument("--ph2_clip", type=float, default=0.5,
                   help="Grad clip norm for Phase 2 (default=0.5).")
    p.add_argument("--ramp_start", type=int, default=5)
    p.add_argument("--ramp_end", type=int, default=30)
    p.add_argument("--ph2_epochs", type=int, default=120,
                   help="Phase 2 epochs (default=120).")
    p.add_argument("--ph2_lr", type=float, default=1e-4,
                   help="Phase 2 learning rate (default=1e-4).")

    p.add_argument("--ph2_surface_weight", type=float, default=-1.0,
                   help="Phase 2 surface_weight. If <0, reuse --surface_weight.")

    p.add_argument("--ph2_use_sensitivity_weights", action="store_true",
                   help="If set, keep sensitivity weights ON in Phase 2 (default OFF).")

    p.add_argument("--ph2_ramp_start", type=int, default=0,
                   help="Ramp start epoch for surface loss in Phase 2 (default=0).")
    p.add_argument("--ph2_ramp_end", type=int, default=1,
                   help="Ramp end epoch for surface loss in Phase 2 (default=1).")

    p.add_argument("--ph1_sens_recomp", type=int, default=5,
                   help="Recompute sensitivity weights every N epochs in Phase 1 (default=5).")

    args = p.parse_args()
    args.num_workers_explicit = _num_workers_explicitly_set(sys.argv[1:])
    return args


# =============================================================================
# Main
# =============================================================================
def main():
    args = parse_args()
    set_seed(args.seed)
    device, backend, runtime_parallel_info = select_device_and_print()

    normalize = (not args.no_normalize)
    print(f"[NORM] normalize = {normalize} (train-only zscore if True)")

    if backend == "CUDA":
        _t_start = torch.cuda.Event(enable_timing=True)
        _t_end = torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        _t_start.record()
    else:
        _t0 = time.perf_counter()

    data_dir = Path(args.data_dir).expanduser().resolve()
    x_path = data_dir / "X.npy"
    y_path = data_dir / "Y.npy"
    meta_path = data_dir / "meta.json"

    if not x_path.exists() or not y_path.exists() or not meta_path.exists():
        raise FileNotFoundError("data_dir must contain X.npy, Y.npy, meta.json.")

    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    X_columns_full = meta.get("X_columns")
    Y_columns_full = meta.get("Y_columns")
    if X_columns_full is None or Y_columns_full is None:
        raise KeyError("meta.json must contain 'X_columns' and 'Y_columns'.")

    unique_tau = meta.get("unique_tau", [])
    unique_delta = meta.get("unique_delta", [])

    heston_param_names = ["kappa", "vbar", "sigma", "rho", "v0"]

    def find_indices(cols, names):
        missing = [n for n in names if n not in cols]
        if missing:
            raise KeyError(f"Missing columns: {missing}")
        return [cols.index(n) for n in names]

    def find_iv_cols(cols):
        iv_cols = [c for c in cols if isinstance(c, str) and _parse_iv_name_to_key(c, ndigits=_TAU_MATCH_NDIGITS) is not None]
        if not iv_cols:
            raise KeyError("No IV_tau_*_delta_* columns found.")
        return iv_cols

    mapping = args.mapping.strip().lower()
    print(f"[MAPPING] Using mapping = {mapping}")

    if mapping == "param2iv":
        x_path_used = x_path
        y_path_used = y_path
        x_feature_names = heston_param_names
        x_indices = find_indices(X_columns_full, x_feature_names)

        y_iv_cols_full = find_iv_cols(Y_columns_full)
        tau_filter = filter_iv_columns_by_tau(
            y_iv_cols_full,
            keep_tau_arg=args.keep_tau_train,
            drop_tau_arg=args.drop_tau_train,
        )
        y_iv_cols = tau_filter["kept_cols"]

        feature_cols = x_feature_names
        output_cols = y_iv_cols
        y_indices = [Y_columns_full.index(c) for c in y_iv_cols]

    else:
        # iv2param: X = IV surface (from Y.npy), Y = params (from X.npy)
        x_path_used = y_path
        y_path_used = x_path

        # ---- X indices: IV columns (from Y_columns_full), with SAME tau-drop logic ----
        x_iv_cols_full = find_iv_cols(Y_columns_full)
        tau_filter = filter_iv_columns_by_tau(
            x_iv_cols_full,
            keep_tau_arg=args.keep_tau_train,
            drop_tau_arg=args.drop_tau_train,
        )
        x_iv_cols = tau_filter["kept_cols"]

        feature_cols = x_iv_cols
        x_indices = [Y_columns_full.index(c) for c in x_iv_cols]

        # ---- Y indices: params (from X_columns_full) ----
        output_cols = heston_param_names
        y_indices = find_indices(X_columns_full, heston_param_names)

    feature_tau_kept = _extract_tau_list_from_iv_cols(feature_cols)
    output_tau_kept = _extract_tau_list_from_iv_cols(output_cols)
    trained_iv_cols = output_cols if mapping == "param2iv" else feature_cols
    train_tau_arr, train_delta_arr = _require_rectangular_iv_grid(trained_iv_cols, f"{mapping} trained IV grid")

    print(f"[TRAIN GRID] tau_filter_mode = {tau_filter['mode']}")
    print(f"[TRAIN GRID] tau_filter_requested = {_format_tau_list(tau_filter['requested_tau'])}")
    print(f"[TRAIN GRID] tau_kept = {_format_tau_list(tau_filter['kept_tau'])}")
    print(f"[TRAIN GRID] tau_dropped = {_format_tau_list(tau_filter['dropped_tau'])}")
    print(
        f"[TRAIN GRID] removed_iv_columns = {len(tau_filter['dropped_cols'])} | "
        f"kept_iv_columns = {len(tau_filter['kept_cols'])}"
    )
    print(f"[TRAIN GRID] final_tau_grid = {_format_tau_list(train_tau_arr)}")

    input_dim = len(feature_cols)
    output_dim = len(output_cols)
    print(f"[DIMS] input_dim={input_dim} output_dim={output_dim}")

    if mapping == "param2iv":
        if len(trained_iv_cols) != output_dim:
            raise ValueError(
                f"[param2iv] output_dim={output_dim} does not match filtered IV output grid size={len(trained_iv_cols)}."
            )
    else:
        if len(trained_iv_cols) != input_dim:
            raise ValueError(
                f"[iv2param] input_dim={input_dim} does not match filtered IV feature grid size={len(trained_iv_cols)}."
            )

    resume_ckpt_path = Path(args.resume_checkpoint).expanduser().resolve() if args.resume_checkpoint else None
    resume_state = None
    resume_stage = None

    RUN_ID = time.strftime("%Y%m%d-%H%M%S")
    base_dir = Path(args.out_base).expanduser().resolve() if args.out_base else Path.cwd()
    if resume_ckpt_path:
        if not resume_ckpt_path.exists():
            raise FileNotFoundError(f"--resume_checkpoint not found: {resume_ckpt_path}")
        run_dir = resume_ckpt_path.parent.parent if resume_ckpt_path.parent.name == "checkpoints" else resume_ckpt_path.parent
        print(f"[CKPT] Resuming existing run_dir from checkpoint: {run_dir}")
    else:
        run_dir = base_dir / f"{args.run_name}_{mapping}_{RUN_ID}"
    plots_dir = run_dir / "plots"
    logs_dir = run_dir / "logs"
    models_dir = run_dir / "models"
    checkpoints_dir = run_dir / "checkpoints"
    for pth in (run_dir, plots_dir, logs_dir, models_dir):
        pth.mkdir(parents=True, exist_ok=True)

    log_path = logs_dir / "run.log"

    dataset = NpyMemmapDataset(x_npy=x_path_used, y_npy=y_path_used, x_indices=x_indices, y_indices=y_indices)
    total_samples = len(dataset)

    train_frac = float(args.train_frac)
    val_frac = float(args.val_frac)
    if not (0 < train_frac < 1) or not (0 < val_frac < 1) or (train_frac + val_frac >= 1):
        raise ValueError("Invalid train_frac/val_frac. Must satisfy train+val < 1.")

    train_size = int(train_frac * total_samples)
    val_size = int(val_frac * total_samples)
    test_size = total_samples - train_size - val_size

    g = torch.Generator().manual_seed(args.seed)
    train_raw, val_raw, test_raw = random_split(dataset, [train_size, val_size, test_size], generator=g)

    if normalize:
        effective_num_workers, effective_num_workers_source = resolve_effective_num_workers(
            requested_num_workers=args.num_workers,
            num_workers_explicit=bool(args.num_workers_explicit),
            device=device,
            runtime_parallel_info=runtime_parallel_info,
        )
        mean_x, std_x, mean_y, std_y = compute_train_mean_std(
            train_raw,
            num_workers=effective_num_workers,
            pin_memory=(backend == "CUDA"),
        )
        x_norm = ZScoreNormalizer(mean_x, std_x)
        y_norm = ZScoreNormalizer(mean_y, std_y)
        train_ds = NormalizedDataset(train_raw, x_norm=x_norm, y_norm=y_norm)
        val_ds = NormalizedDataset(val_raw, x_norm=x_norm, y_norm=y_norm)
        test_ds = NormalizedDataset(test_raw, x_norm=x_norm, y_norm=y_norm)
    else:
        mean_x = std_x = mean_y = std_y = None
        x_norm = y_norm = None
        train_ds, val_ds, test_ds = train_raw, val_raw, test_raw

    if not normalize:
        effective_num_workers, effective_num_workers_source = resolve_effective_num_workers(
            requested_num_workers=args.num_workers,
            num_workers_explicit=bool(args.num_workers_explicit),
            device=device,
            runtime_parallel_info=runtime_parallel_info,
        )

    pin = (backend == "CUDA")
    loader_runtime_kwargs = build_loader_runtime_kwargs(num_workers=effective_num_workers, pin_memory=pin)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, **loader_runtime_kwargs)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, **loader_runtime_kwargs)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, **loader_runtime_kwargs)

    if resume_ckpt_path:
        resume_state = torch.load(resume_ckpt_path, map_location=device)
        resume_stage = str(resume_state.get("stage", "final"))
        if resume_stage not in {"final", "phase2"}:
            raise ValueError(f"Unsupported checkpoint stage {resume_stage!r}; expected 'final' or 'phase2'.")
        if resume_state.get("mapping") and str(resume_state["mapping"]).lower() != mapping:
            raise ValueError(f"Checkpoint mapping {resume_state['mapping']} does not match requested mapping {mapping}.")
        if resume_state.get("input_dim") and int(resume_state["input_dim"]) != int(input_dim):
            raise ValueError("Checkpoint input_dim does not match the current dataset/grid.")
        if resume_state.get("output_dim") and int(resume_state["output_dim"]) != int(output_dim):
            raise ValueError("Checkpoint output_dim does not match the current dataset/grid.")
        if resume_state.get("data_dir") and str(Path(resume_state["data_dir"]).expanduser().resolve()) != str(data_dir):
            raise ValueError("Checkpoint data_dir does not match the current --data_dir.")
        print(
            f"[CKPT] Loaded resume checkpoint stage={resume_stage} "
            f"epoch_next={resume_state.get('epoch_next')} from {resume_ckpt_path}"
        )

    def move_optimizer_state_to_device(optimizer_obj):
        for state in optimizer_obj.state.values():
            for key, value in list(state.items()):
                if torch.is_tensor(value):
                    state[key] = value.to(device)

    def base_checkpoint_extra(stage: str, best_cfg_arg=None) -> dict:
        return {
            "stage": stage,
            "run_dir": str(run_dir),
            "data_dir": str(data_dir),
            "input_dim": int(input_dim),
            "output_dim": int(output_dim),
            "feature_cols_train": list(feature_cols),
            "output_cols_train": list(output_cols),
            "best_config": dict(best_cfg_arg or {}),
            "seed": int(args.seed),
            "train_frac": float(args.train_frac),
            "val_frac": float(args.val_frac),
        }

    def run_all():
        print(f"[RUN_DIR] {run_dir}")
        print(f"[DATA] rows={total_samples} | train={train_size} val={val_size} test={test_size}")
        print(f"[NORM] {normalize}")
        print(f"[AMP ] {args.amp} (only effective on CUDA)")
        print(
            f"[RUNTIME] cpu_threads={runtime_parallel_info.get('num_threads')} "
            f"source={runtime_parallel_info.get('thread_source')}"
        )
        print(
            f"[RUNTIME] dataloader_workers={effective_num_workers} "
            f"source={effective_num_workers_source} prefetch_factor="
            f"{loader_runtime_kwargs.get('prefetch_factor', 'disabled')}"
        )

        # -------------------------------------------------
        # (iv2param only) load frozen param2iv teacher ONCE
        # -------------------------------------------------
        teacher = None
        if (mapping == "iv2param") and args.teacher_param2iv_ckpt and (args.surface_weight > 0.0):
            teacher = FrozenTeacherParam2IV(args.teacher_param2iv_ckpt, device=device)
            print(f"[TEACHER] Loaded param2iv teacher: {args.teacher_param2iv_ckpt}")
            print(f"[TEACHER] surface_weight={args.surface_weight} | sens_weights={bool(args.use_sensitivity_weights)} | eps_rel={args.sens_eps_rel}")
        else:
            if mapping == "iv2param":
                print("[TEACHER] Not used (need --teacher_param2iv_ckpt and --surface_weight>0).")

        # Two-phase (iv2param) setup
        DO_PHASE2 = (
            (mapping == "iv2param")
            and (teacher is not None)
            and (args.surface_weight > 0.0)
            and bool(args.phase2)
        )

        PH1_CLIP = float(args.ph1_clip)
        PH2_CLIP = float(args.ph2_clip)

        # Phase 2: small LR + short run
        PH2_EPOCHS = int(args.ph2_epochs)
        PH2_LR = float(args.ph2_lr)

        # If user didn't specify ph2_surface_weight, reuse phase1 surface_weight
        PH2_SURFACE_WEIGHT = float(args.surface_weight if args.ph2_surface_weight < 0 else args.ph2_surface_weight)

        # default OFF unless explicitly enabled
        PH2_SENS = bool(args.ph2_use_sensitivity_weights)

        # make teacher pressure "fully on" immediately in phase2
        PH2_RAMP_START = int(args.ph2_ramp_start)
        PH2_RAMP_END = int(args.ph2_ramp_end)

        # Sensitivity weights refresh rate (phase1 only)
        PH1_SENS_RECOMP = int(args.ph1_sens_recomp)

        if mapping == "param2iv":
            param_grid = [
                # Single anchor config. Add alternatives here if tuning is re-enabled.
                {"lr": 2.0e-4, "num_layers": 4, "hidden_dim": 512, "dropout_rate": 0.0, "weight_decay": 0.0},
            ]
        else:
            param_grid = [
                # Single anchor config. Add alternatives here if tuning is re-enabled.
                {"lr": 2.5e-4, "num_layers": 5, "hidden_dim": 384, "dropout_rate": 0.06, "weight_decay": 2e-4},
            ]

        best_score = float("inf")   # <-- selection score (surface-based for iv2param)
        best_val = float("inf")     # <-- keep tracking val loss for logging
        best_surf = float("inf")    # <-- track surf score for logging

        best_cfg = None
        best_state = None
        best_train_losses = None
        best_val_losses = None

        tune_epochs = int(args.tune_epochs)
        skip_tune = (len(param_grid) == 1)
        if skip_tune:
            best_cfg = param_grid[0]
            print("\n========================================================")
            print("[TUNE] Single config detected; skipping tune phase.")
            print(f"[TUNE] Using config directly for training: {best_cfg}")
            print("========================================================\n")
        else:
            for i, cfg in enumerate(param_grid, 1):
                print(f"\n--- TUNE {i}/{len(param_grid)} --- {cfg}")

                model = HestonIVANN(
                    input_dim=input_dim,
                    output_dim=output_dim,
                    num_layers=cfg["num_layers"],
                    hidden_dim=cfg["hidden_dim"],
                    dropout_rate=cfg["dropout_rate"],
                    expansion=4,
                ).to(device)

                optimizer = build_adamw(model, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
                if mapping == "param2iv":
                    scheduler = OneCycleLR(
                        optimizer,
                        max_lr=cfg["lr"],
                        steps_per_epoch=len(train_loader),
                        epochs=tune_epochs,
                        pct_start=0.1,
                        anneal_strategy="cos",
                        div_factor=10.0,
                        final_div_factor=1e3,
                    )
                else:
                    scheduler = OneCycleLR(
                        optimizer,
                        max_lr=cfg["lr"],
                        steps_per_epoch=len(train_loader),
                        epochs=tune_epochs,
                        pct_start=0.2,
                        anneal_strategy="cos",
                        div_factor=25.0,
                        final_div_factor=1e4,
                    )

                if mapping == "param2iv":
                    criterion = MSEWithLevelPenalty(lambda_level=0.2)
                else:
                    # iv2param: robust to outliers -> helps worst-case
                    criterion = nn.SmoothL1Loss(beta=0.5)

                early_stopping = EarlyStopping(patience=int(args.patience), min_epochs=0)
                print(f"  -> early_stopping using for fine-tuning= {int(args.patience)}")

                train_losses, val_losses = train_and_evaluate(
                    model, criterion, optimizer, scheduler,
                    train_loader, val_loader,
                    num_epochs=tune_epochs,
                    early_stopping=early_stopping,
                    device=device,
                    scheduler_mode="batch",
                    amp=(args.amp and backend == "CUDA"),
                    mapping=mapping,
                    teacher=teacher,
                    surface_weight=(args.surface_weight if mapping == "iv2param" else 0.0),
                    ramp_start=int(args.ramp_start),
                    ramp_end=int(args.ramp_end),
                    use_sensitivity_weights=bool(args.use_sensitivity_weights) if mapping == "iv2param" else False,
                    sens_eps_rel=float(args.sens_eps_rel),
                    x_norm=x_norm, y_norm=y_norm,

                    grad_clip_norm=PH1_CLIP,
                    sens_recompute_every=PH1_SENS_RECOMP,
                    reset_sens_cache=True,
                )
                current_val = float(min(val_losses))
                print(f"  -> tune best val loss = {current_val:.8f}")

                if current_val < best_val:
                    best_val = current_val
                    best_cfg = cfg
                    best_state = copy.deepcopy(model.state_dict())
                    best_train_losses = train_losses
                    best_val_losses = val_losses

            print("\n========================================================")
            print(f"Best tune config : {best_cfg}")
            print(f"Best tune val    : {best_val:.8f}")
            print("========================================================\n")

            save_plot_losses(best_train_losses, best_val_losses, plots_dir / "tune_losses.png", log_scale=True)

        final_model = HestonIVANN(
            input_dim=input_dim,
            output_dim=output_dim,
            num_layers=best_cfg["num_layers"],
            hidden_dim=best_cfg["hidden_dim"],
            dropout_rate=best_cfg["dropout_rate"],
            expansion=4,
        ).to(device)
        if best_state is not None:
            final_model.load_state_dict(best_state)

        optimizer = build_adamw(final_model, lr=best_cfg["lr"], weight_decay=best_cfg["weight_decay"])
        train_epochs = int(args.train_epochs)

        if mapping == "param2iv":
            scheduler = OneCycleLR(
                optimizer,
                max_lr=best_cfg["lr"],
                steps_per_epoch=len(train_loader),
                epochs=train_epochs,
                pct_start=0.02,
                anneal_strategy="cos",
                div_factor=10.0,
                final_div_factor=100.0,
            )
        else:
            scheduler = OneCycleLR(
                optimizer,
                max_lr=best_cfg["lr"],
                steps_per_epoch=len(train_loader),
                epochs=train_epochs,
                pct_start=0.2,
                anneal_strategy="cos",
                div_factor=25.0,
                final_div_factor=1e4,
            )

        if mapping == "param2iv":
            criterion = MSEWithLevelPenalty(lambda_level=0.2)
        else:
            # iv2param: robust to outliers -> helps worst-case
            criterion = nn.SmoothL1Loss(beta=0.5)

        early_stopping = EarlyStopping(patience=int(args.patience), min_epochs=0)

        if resume_stage == "phase2":
            final_model.load_state_dict(resume_state["model_state"])
            train_losses, val_losses = [], []
            print("[CKPT] Phase-2 checkpoint supplied; skipping completed final-training stage.")
        else:
            final_resume = resume_state if resume_stage == "final" else None
            final_start_epoch = int(final_resume.get("epoch_next", 0)) if final_resume else 0
            if final_resume:
                ckpt_epochs = int(final_resume.get("num_epochs", train_epochs))
                if ckpt_epochs != train_epochs:
                    raise ValueError(
                        f"Checkpoint was created for train_epochs={ckpt_epochs}, "
                        f"but this run requested train_epochs={train_epochs}. "
                        "Resume with the same planned epoch count; start a new run to extend training."
                    )
                final_model.load_state_dict(final_resume["model_state"])
                if final_resume.get("optimizer_state") is not None:
                    optimizer.load_state_dict(final_resume["optimizer_state"])
                    move_optimizer_state_to_device(optimizer)
                if final_resume.get("scheduler_state") is not None and scheduler is not None:
                    scheduler.load_state_dict(final_resume["scheduler_state"])
                if final_start_epoch >= train_epochs:
                    print(f"[CKPT] Final training already complete at epoch {final_start_epoch}/{train_epochs}; skipping training loop.")
                else:
                    print(f"[CKPT] Resuming final training at epoch {final_start_epoch + 1}/{train_epochs}.")

            if final_resume and final_start_epoch >= train_epochs:
                train_losses = list(final_resume.get("train_losses", []))
                val_losses = list(final_resume.get("val_losses", []))
            else:
                train_losses, val_losses = train_and_evaluate(
                    final_model, criterion, optimizer, scheduler,
                    train_loader, val_loader,
                    num_epochs=train_epochs,
                    early_stopping=early_stopping,
                    device=device,
                    scheduler_mode="batch",
                    amp=(args.amp and backend == "CUDA"),
                    mapping=mapping,
                    teacher=teacher,
                    surface_weight=(args.surface_weight if mapping == "iv2param" else 0.0),
                    ramp_start=int(args.ramp_start),
                    ramp_end=int(args.ramp_end),
                    use_sensitivity_weights=bool(args.use_sensitivity_weights) if mapping == "iv2param" else False,
                    sens_eps_rel=float(args.sens_eps_rel),
                    x_norm=x_norm,
                    y_norm=y_norm,

                    grad_clip_norm=PH1_CLIP,
                    sens_recompute_every=PH1_SENS_RECOMP,
                    reset_sens_cache=True,
                    start_epoch=final_start_epoch,
                    initial_train_losses=(final_resume or {}).get("train_losses", []),
                    initial_val_losses=(final_resume or {}).get("val_losses", []),
                    resume_state=final_resume,
                    checkpoint_path=None if args.no_checkpoints else checkpoints_dir / "final_training_latest.pt",
                    checkpoint_every=int(args.checkpoint_every),
                    checkpoint_extra=lambda: base_checkpoint_extra("final", best_cfg),
                )
            save_plot_losses(train_losses, val_losses, plots_dir / "final_losses.png", log_scale=True)

        # Phase 2 (iv2param only): SenOff tail-fix fine-tune
        if DO_PHASE2:
            print("\n==============================")
            print("[PHASE2] Tail-fix fine-tune (SenOff-style)")
            print(f"[PHASE2] lr={PH2_LR} epochs={PH2_EPOCHS} clip={PH2_CLIP}")
            print(f"[PHASE2] surface_weight={PH2_SURFACE_WEIGHT} sens_weights={PH2_SENS}")
            print("==============================\n")

            from torch.optim.lr_scheduler import CosineAnnealingLR

            opt2 = build_adamw(final_model, lr=PH2_LR, weight_decay=best_cfg["weight_decay"])
            sched2 = CosineAnnealingLR(opt2, T_max=PH2_EPOCHS, eta_min=1e-5)

            # keep same criterion type as iv2param (Huber recommended)
            crit2 = nn.SmoothL1Loss(beta=0.5) if mapping == "iv2param" else criterion

            phase2_resume = resume_state if resume_stage == "phase2" else None
            phase2_start_epoch = int(phase2_resume.get("epoch_next", 0)) if phase2_resume else 0
            if phase2_resume:
                ckpt_epochs = int(phase2_resume.get("num_epochs", PH2_EPOCHS))
                if ckpt_epochs != PH2_EPOCHS:
                    raise ValueError(
                        f"Checkpoint was created for ph2_epochs={ckpt_epochs}, "
                        f"but this run requested ph2_epochs={PH2_EPOCHS}. "
                        "Resume with the same planned phase-2 epoch count; start a new run to extend training."
                    )
                final_model.load_state_dict(phase2_resume["model_state"])
                if phase2_resume.get("optimizer_state") is not None:
                    opt2.load_state_dict(phase2_resume["optimizer_state"])
                    move_optimizer_state_to_device(opt2)
                if phase2_resume.get("scheduler_state") is not None:
                    sched2.load_state_dict(phase2_resume["scheduler_state"])
                if phase2_start_epoch >= PH2_EPOCHS:
                    print(f"[CKPT] Phase 2 already complete at epoch {phase2_start_epoch}/{PH2_EPOCHS}; skipping phase-2 loop.")
                else:
                    print(f"[CKPT] Resuming phase 2 at epoch {phase2_start_epoch + 1}/{PH2_EPOCHS}.")

            if phase2_resume and phase2_start_epoch >= PH2_EPOCHS:
                train2 = list(phase2_resume.get("train_losses", []))
                val2 = list(phase2_resume.get("val_losses", []))
            else:
                # no early stopping: fixed epochs is more stable for tail-fix
                train2, val2 = train_and_evaluate(
                    final_model, crit2, opt2, sched2,
                    train_loader, val_loader,
                    num_epochs=PH2_EPOCHS,
                    early_stopping=None,
                    device=device,
                    scheduler_mode="epoch",
                    amp=(args.amp and backend == "CUDA"),
                    mapping=mapping,

                    teacher=teacher,
                    surface_weight=PH2_SURFACE_WEIGHT,
                    use_sensitivity_weights=PH2_SENS,
                    sens_eps_rel=float(args.sens_eps_rel),
                    x_norm=x_norm, y_norm=y_norm,

                    ramp_start=PH2_RAMP_START,
                    ramp_end=PH2_RAMP_END,

                    grad_clip_norm=PH2_CLIP,
                    sens_recompute_every=0,
                    reset_sens_cache=True,  # kill any leftover sens weights
                    start_epoch=phase2_start_epoch,
                    initial_train_losses=(phase2_resume or {}).get("train_losses", []),
                    initial_val_losses=(phase2_resume or {}).get("val_losses", []),
                    resume_state=phase2_resume,
                    checkpoint_path=None if args.no_checkpoints else checkpoints_dir / "phase2_latest.pt",
                    checkpoint_every=int(args.checkpoint_every),
                    checkpoint_extra=lambda: base_checkpoint_extra("phase2", best_cfg),
                )
            save_plot_losses(train2, val2, plots_dir / "phase2_losses.png", log_scale=True)

        # Evaluate internal test split
        test_loss_norm, test_labels, test_predictions = evaluate(final_model, criterion, test_loader, device=device)
        test_labels_np = test_labels.detach().cpu().numpy()
        test_predictions_np = test_predictions.detach().cpu().numpy()

        # Collect test X (in model space)
        X_test_list = []
        for xb, _ in test_loader:
            X_test_list.append(xb.detach().cpu().numpy())
        X_test_np = np.concatenate(X_test_list, axis=0)

        # inverse-normalize X to original params if needed
        if normalize and (mean_x is not None) and (std_x is not None):
            X_test_params = X_test_np * std_x[None, :] + mean_x[None, :]
        else:
            X_test_params = X_test_np

        # inverse-normalize Y to original units for metrics/plots
        if normalize and (mean_y is not None) and (std_y is not None):
            test_labels_np = test_labels_np * std_y[None, :] + mean_y[None, :]
            test_predictions_np = test_predictions_np * std_y[None, :] + mean_y[None, :]

        mse, rmse, r2, mae, mape = evaluate_metrics(test_labels_np, test_predictions_np)
        print(f"[TEST] loss(MSE) in MODEL SPACE: {float(test_loss_norm):.10g}")
        print(f"[TEST] MSE  (orig units): {mse:.10g}")
        print(f"[TEST] RMSE (orig units): {rmse:.10g}")
        print(f"[TEST] R2   (orig units): {r2:.10g}")
        print(f"[TEST] MAE  (orig units): {mae:.10g}")
        print(f"[TEST] MAPE (orig units): {mape:.10g}%")

        # ------------------------
        # SHAP (always-on)
        # ------------------------
        try:
            shap_root = plots_dir / "shap"
            shap_root.mkdir(parents=True, exist_ok=True)

            # collect background + explain sets from loaders (these are in model-space)
            X_bg_m = _collect_X_modelspace(train_loader, SHAP_BG, device)
            X_ex_m = _collect_X_modelspace(test_loader, SHAP_EXPLAIN, device)

            # convert to original units for the wrapper's input contract
            mean_x_use = mean_x if normalize else None
            std_x_use = std_x if normalize else None
            mean_y_use = mean_y if normalize else None
            std_y_use = std_y if normalize else None

            X_bg = _x_to_orig_units(X_bg_m, mean_x_use, std_x_use, device)
            X_ex = _x_to_orig_units(X_ex_m, mean_x_use, std_x_use, device)

            if mapping == "param2iv":
                # explain only a small subset of IV outputs (avoid 100+ outputs)
                out_idxs, out_names = _select_param2iv_outputs(output_cols, n_pick=SHAP_PARAM2IV_N_OUT)

                wrapped = WrappedModelOrigUnitsSelectOutputs(
                    final_model, mean_x_use, std_x_use, mean_y_use, std_y_use,
                    device=device, out_idx=out_idxs
                ).to(device)

                print(f"[SHAP][param2iv] bg={SHAP_BG} explain={SHAP_EXPLAIN} outputs={len(out_idxs)}")
                _run_shap_gradient(
                    wrapped_model=wrapped,
                    X_bg=X_bg,
                    X_explain=X_ex,
                    out_dir=shap_root / "param2iv",
                    feature_names=feature_cols,  # should be 5 params
                    output_names=[pretty_iv_feature_name(c) for c in out_names],
                )

                # optional: global mean(|SHAP|) across selected IV nodes
                # (useful single figure for the paper)
                # Note: shap_vals are per selected output now.
                shap_vals = shap.GradientExplainer(wrapped, X_bg).shap_values(X_ex)
                if not isinstance(shap_vals, list):
                    shap_vals = [shap_vals]
                abs_mean = np.mean([np.mean(np.abs(sv), axis=0) for sv in shap_vals], axis=0)

                order = np.argsort(-abs_mean)
                plt.figure()
                plt.bar([feature_cols[i] for i in order], abs_mean[order])
                plt.title("param2iv | mean(|SHAP|) across selected IV nodes")
                plt.xticks(rotation=30, ha="right")
                plt.tight_layout()
                plt.savefig(shap_root / "param2iv" / "shap_global_bar_selected_outputs.png", dpi=200)
                plt.close()

            else:
                # iv2param: output_dim=5 (safe to explain all)
                wrapped = WrappedModelOrigUnitsSelectOutputs(
                    final_model, mean_x_use, std_x_use, mean_y_use, std_y_use,
                    device=device, out_idx=None
                ).to(device)

                print(f"[SHAP][iv2param] bg={SHAP_BG} explain={SHAP_EXPLAIN} outputs={len(heston_param_names)}")
                shap_vals = _run_shap_gradient(
                    wrapped_model=wrapped,
                    X_bg=X_bg,
                    X_explain=X_ex,
                    out_dir=shap_root / "iv2param",
                    feature_names=feature_cols,  # IV nodes
                    output_names=heston_param_names,  # 5 params
                )

                # Heatmaps: mean(|SHAP|) over samples, reshaped to tau x delta grid
                try:
                    tau_arr_shap, delta_arr_shap = _require_rectangular_iv_grid(feature_cols, "SHAP iv2param feature grid")
                    n_tau, n_del = len(tau_arr_shap), len(delta_arr_shap)
                    for k, pname in enumerate(heston_param_names):
                        imp = np.mean(np.abs(shap_vals[k]), axis=0)  # (n_features,)
                        imp2d = imp.reshape(n_tau, n_del)

                        plt.figure()
                        plt.imshow(imp2d, aspect="auto")
                        plt.colorbar()
                        plt.yticks(range(n_tau), [str(t) for t in tau_arr_shap])
                        plt.xticks(range(n_del), [str(d) for d in delta_arr_shap], rotation=45, ha="right")
                        plt.title(f"iv2param | mean(|SHAP|) for {pname}")
                        plt.tight_layout()
                        plt.savefig(shap_root / "iv2param" / f"shap_heatmap_{pname}.png", dpi=200)
                        plt.close()
                except Exception as e:
                    print(f"[SHAP][iv2param] heatmap failed: {e}")

            print(f"[SHAP] saved under: {shap_root}")

        except Exception as e:
            print(f"[SHAP][WARN] SHAP failed and was skipped: {e}")

        # Save model + meta
        model_path = models_dir / "DNN.pth"
        torch.save(final_model.state_dict(), model_path)

        normalization_meta = (
            {"type": "zscore", "x_mean": mean_x.tolist(), "x_std": std_x.tolist(),
             "y_mean": mean_y.tolist(), "y_std": std_y.tolist()}
            if normalize else {"type": "none"}
        )

        with open(models_dir / "model_meta.json", "w", encoding="utf-8") as f:
            json.dump({
                "saved_model": str(model_path.resolve()),
                "run_dir": str(run_dir),
                "data_dir": str(data_dir),
                "input_dim": input_dim,
                "output_dim": output_dim,
                "feature_cols_train": feature_cols,
                "output_cols_train": output_cols,
                "unique_tau": unique_tau,
                "unique_delta": unique_delta,
                "train_tau_filter_mode": tau_filter["mode"],
                "train_tau_requested_tokens": list(tau_filter["requested_tokens"]),
                "train_tau_requested": list(tau_filter["requested_tau"]),
                "train_tau_kept": list(tau_filter["kept_tau"]),
                "train_tau_dropped": list(tau_filter["dropped_tau"]),
                "feature_tau_kept": list(feature_tau_kept),
                "output_tau_kept": list(output_tau_kept),
                "best_config": best_cfg,
                "mapping": mapping,
                "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "normalization": normalization_meta,
                "checkpointing": {
                    "enabled": not bool(args.no_checkpoints),
                    "checkpoint_every": int(args.checkpoint_every),
                    "resumed_from": str(resume_ckpt_path) if resume_ckpt_path else "",
                },
            }, f, indent=2)

        # Internal TEST best/worst plots for param2iv (+ optional MATLAB)
        if mapping == "param2iv":
            maturities, delta_row = _require_rectangular_iv_grid(output_cols, "param2iv TEST output grid")
            print(f"[TEST param2iv] tau_grid = {_format_tau_list(maturities)}")

            maturities_dim = len(maturities)
            delta_dim = len(delta_row)

            if maturities_dim * delta_dim != output_dim:
                raise ValueError(
                    f"[param2iv TEST] Filtered grid mismatch: "
                    f"len(tau)*len(delta)={maturities_dim * delta_dim} but output_dim={output_dim}."
                )
            else:
                per_sample_mse = np.mean((test_labels_np - test_predictions_np) ** 2, axis=1)
                best_idx = int(np.argmin(per_sample_mse))
                worst_idx = int(np.argmax(per_sample_mse))

                print(f"[TEST SAMPLE] best={best_idx} mse={per_sample_mse[best_idx]:.6g}")
                print(f"[TEST SAMPLE] worst={worst_idx} mse={per_sample_mse[worst_idx]:.6g}")

                # --- build put-delta magnitudes for each mixed-delta column, then sort ---
                delta_row = np.array(delta_row, dtype=float)  # mixed deltas (puts negative, calls positive)

                def mixed_delta_to_putmag(d):
                    # Convert mixed delta convention to a positive put-delta axis.
                    return (-d) if (d < 0.0) else (1.0 - d)

                delta_put_unsorted = np.array([mixed_delta_to_putmag(d) for d in delta_row], dtype=float)

                # target axis for plots (ascending)
                delta_put_axis = np.array([0.05, 0.10, 0.15, 0.25, 0.35, 0.50, 0.65, 0.75, 0.85, 0.90, 0.95],
                                          dtype=float)

                # reorder columns of TEST surfaces to match delta_put_axis order
                col_order = np.argsort(delta_put_unsorted)  # ascending put-mag
                reshaped_labels = test_labels_np.reshape(-1, maturities_dim, delta_dim)[:, :, col_order]
                reshaped_preds = test_predictions_np.reshape(-1, maturities_dim, delta_dim)[:, :, col_order]

                # also reorder the flattened vectors used by save_* functions
                test_labels_np = reshaped_labels.reshape(-1, maturities_dim * delta_dim)
                test_predictions_np = reshaped_preds.reshape(-1, maturities_dim * delta_dim)

                # (optional debug)
                print("[TEST] delta_row(mixed)      =", delta_row)
                print("[TEST] put-mag unsorted     =", delta_put_unsorted)
                print("[TEST] col_order            =", col_order)
                print("[TEST] put-mag sorted       =", delta_put_unsorted[col_order])
                print("[TEST] delta_put_axis(target)=", delta_put_axis)

                if not np.allclose(delta_put_unsorted[col_order], delta_put_axis, atol=1e-6, rtol=0):
                    print("[WARN][TEST] delta_put_axis != sorted put-mag from unique_delta.")
                    print("  sorted put-mag:", delta_put_unsorted[col_order])
                    print("  axis:", delta_put_axis)

                y_heston_np = None
                vol_heston_3d = None

                if args.plot_heston_compare:
                    if not args.matlab_dir:
                        raise ValueError("--plot_heston_compare requires --matlab_dir")

                    import matlab.engine
                    print("[MATLAB][TEST] starting engine...")
                    eng = matlab.engine.start_matlab()
                    matlab_dir_abs = str(Path(args.matlab_dir).expanduser().resolve())
                    if args.matlab_genpath:
                        eng.addpath(eng.genpath(matlab_dir_abs), nargout=0)
                        print(f"[MATLAB][TEST] addpath(genpath({matlab_dir_abs}))")
                    else:
                        eng.addpath(matlab_dir_abs, nargout=0)
                        print(f"[MATLAB][TEST] addpath({matlab_dir_abs})")

                    h_bw = heston_surface_flat_for_samples(
                        eng=eng,
                        X_params_np=X_test_params.astype(float),
                        tau_arr=maturities,
                        delta_row=delta_row,
                        delta_put_axis=delta_put_axis,
                        sample_indices=[best_idx, worst_idx],
                        S0=1.0,
                        rd_vec=None,
                        rf_vec=None,
                        max_iters=int(args.matlab_max_iters),
                    )

                    y_heston_np = np.full_like(test_labels_np, np.nan, dtype=float)
                    y_heston_np[best_idx, :] = h_bw[0, :]
                    y_heston_np[worst_idx, :] = h_bw[1, :]

                    for k, idx in enumerate([best_idx, worst_idx]):
                        label = "best" if k == 0 else "worst"

                        y_mkt = test_labels_np[idx, :]
                        y_nn = test_predictions_np[idx, :]

                        log_surface_errors(f"TEST {label} Market vs NN", y_mkt, y_nn)

                        if y_heston_np is not None and np.isfinite(y_heston_np[idx]).all():
                            y_hes = y_heston_np[idx, :]
                            log_surface_errors(
                                f"TEST {label} quoteDelta / HestonIV diagnostic Market vs Heston",
                                y_mkt,
                                y_hes,
                            )
                            log_surface_errors(
                                f"TEST {label} quoteDelta / HestonIV diagnostic NN vs Heston",
                                y_nn,
                                y_hes,
                            )

                    vol_heston_3d = y_heston_np.reshape(-1, maturities_dim, delta_dim)

                    eng.quit()
                    print("[MATLAB][TEST] engine quit.")

                iv_min, iv_max = compute_global_iv_minmax(test_labels_np, test_predictions_np, y_heston_np)
                # ADAPTIVE ranges per sample (Market+NN for that sample)
                zmin_b, zmax_b = surface_minmax(np.concatenate([reshaped_labels[best_idx], reshaped_preds[best_idx]], axis=0), pad=0.05)
                zmin_w, zmax_w = surface_minmax(np.concatenate([reshaped_labels[worst_idx], reshaped_preds[worst_idx]], axis=0), pad=0.05)

                save_error_heatmaps(test_labels_np, test_predictions_np, maturities, delta_put_axis, plots_dir / "HestonNNErrors_TEST.png")

                save_volatility_surface_wireframe(
                    delta_put_axis, maturities,
                    reshaped_labels, reshaped_preds,
                    best_idx,
                    plots_dir / "vol_surface_best_TEST.png",
                    title="Best TEST case",
                    iv_min=iv_min, iv_max=iv_max,
                    vol_heston_3d=vol_heston_3d,
                )
                save_volatility_surface_wireframe(
                    delta_put_axis, maturities,
                    reshaped_labels, reshaped_preds,
                    worst_idx,
                    plots_dir / "vol_surface_worst_TEST.png",
                    title="Worst TEST case",
                    iv_min=iv_min, iv_max=iv_max,
                    vol_heston_3d=vol_heston_3d,
                )

                save_volatility_surface_wireframe(
                    delta_put_axis, maturities,
                    reshaped_labels, reshaped_preds,
                    best_idx,
                    plots_dir / "vol_surface_best_TEST_ADAPT.png",
                    title="Best TEST case",
                    iv_min=zmin_b, iv_max=zmax_b,
                    vol_heston_3d=vol_heston_3d,
                )
                save_volatility_surface_wireframe(
                    delta_put_axis, maturities,
                    reshaped_labels, reshaped_preds,
                    worst_idx,
                    plots_dir / "vol_surface_worst_TEST_ADAPT.png",
                    title="Worst TEST case",
                    iv_min=zmin_w, iv_max=zmax_w,
                    vol_heston_3d=vol_heston_3d,
                )

                save_curves_panel(
                    test_labels_np, test_predictions_np, maturities, delta_put_axis,
                    best_idx, plots_dir / "curves_best_TEST.png",
                    title_prefix="Best TEST case", iv_min=iv_min, iv_max=iv_max,
                    y_heston_np=y_heston_np,
                )
                save_curves_panel(
                    test_labels_np, test_predictions_np, maturities, delta_put_axis,
                    worst_idx, plots_dir / "curves_worst_TEST.png",
                    title_prefix="Worst TEST case", iv_min=iv_min, iv_max=iv_max,
                    y_heston_np=y_heston_np,
                )

                save_curves_panel(
                    test_labels_np, test_predictions_np, maturities, delta_put_axis,
                    best_idx, plots_dir / "curves_best_TEST_ADAPT.png",
                    title_prefix="Best TEST case", iv_min=zmin_b, iv_max=zmax_b,
                    y_heston_np=y_heston_np,
                )
                save_curves_panel(
                    test_labels_np, test_predictions_np, maturities, delta_put_axis,
                    worst_idx, plots_dir / "curves_worst_TEST_ADAPT.png",
                    title_prefix="Worst TEST case", iv_min=zmin_w, iv_max=zmax_w,
                    y_heston_np=y_heston_np,
                )

                save_iv_surface_comparison(
                    test_labels_np, test_predictions_np, maturities, delta_put_axis,
                    best_idx, plots_dir / "iv_compare_best_TEST.png",
                    iv_min=iv_min, iv_max=iv_max,
                )
                save_iv_surface_comparison(
                    test_labels_np, test_predictions_np, maturities, delta_put_axis,
                    worst_idx, plots_dir / "iv_compare_worst_TEST.png",
                    iv_min=iv_min, iv_max=iv_max,
                )

                print(f"[TEST][PLOTS] saved under: {plots_dir}")

            # 2024 MarketEval best/worst plots (same three-way logic)
            if args.market_eval_input_csv and args.market_eval_output_csv:
                print("\n[MarketEval] Running 2024 MarketEval evaluation + best/worst plots...")
                run_market_eval_param2iv_and_plot_threeway(
                    final_model=final_model,
                    device=device,
                    run_dir=run_dir,
                    models_dir=models_dir,
                    market_eval_input_csv=args.market_eval_input_csv,
                    market_eval_output_csv=args.market_eval_output_csv,
                    market_eval_policy=args.market_eval_policy,
                    market_eval_batch_size=args.market_eval_batch_size,
                    matlab_enabled=bool(args.plot_heston_compare),
                    matlab_dir=args.matlab_dir,
                    matlab_genpath=bool(args.matlab_genpath),
                    matlab_max_iters=int(args.matlab_max_iters),
                )
            else:
                print("[MarketEval] Skipped (provide --market_eval_input_csv and --market_eval_output_csv).")
        else:
            # ===========================
            # iv2param: TEST validation
            # ===========================
            if not args.plot_heston_compare:
                print("[iv2param][TEST] Surface validation needs MATLAB. Use --plot_heston_compare --matlab_dir ...")
            else:
                if not args.matlab_dir:
                    raise ValueError("--plot_heston_compare requires --matlab_dir")

                import matlab.engine
                print("[MATLAB][iv2param TEST] starting engine...")
                eng = matlab.engine.start_matlab()
                matlab_dir_abs = str(Path(args.matlab_dir).expanduser().resolve())
                if args.matlab_genpath:
                    eng.addpath(eng.genpath(matlab_dir_abs), nargout=0)
                    print(f"[MATLAB][iv2param TEST] addpath(genpath({matlab_dir_abs}))")
                else:
                    eng.addpath(matlab_dir_abs, nargout=0)
                    print(f"[MATLAB][iv2param TEST] addpath({matlab_dir_abs})")

                # In iv2param, X_test_params is actually market IVs (input), and test_labels_np are TRUE params
                # We already inverse-normalized test_predictions_np into original units above.
                y_true_params = test_labels_np  # (N,5)
                y_pred_params = test_predictions_np  # (N,5)

                # choose best/worst by param MSE
                per_sample_mse = np.mean((y_true_params - y_pred_params) ** 2, axis=1)
                best_idx = int(np.argmin(per_sample_mse))
                worst_idx = int(np.argmax(per_sample_mse))
                print(f"[iv2param TEST] best={best_idx} mse={per_sample_mse[best_idx]:.6g}")
                print(f"[iv2param TEST] worst={worst_idx} mse={per_sample_mse[worst_idx]:.6g}")

                maturities, delta_row_mixed = _require_rectangular_iv_grid(feature_cols, "iv2param TEST feature grid")
                print(f"[iv2param TEST] tau_grid = {_format_tau_list(maturities)}")

                # Convert mixed deltas -> put magnitude axis and sort like your param2iv TEST block
                def mixed_delta_to_putmag(d):
                    return (-d) if (d < 0.0) else (1.0 - d)

                delta_put_unsorted = np.array([mixed_delta_to_putmag(d) for d in delta_row_mixed], dtype=float)
                col_order = np.argsort(delta_put_unsorted)
                delta_put_axis = np.sort(delta_put_unsorted)

                n_tau = len(maturities)
                n_del = len(delta_put_axis)

                # Market surface (X_test_params) is X_test_np inverse-normalized already? -> careful:
                # For iv2param, X is IVs. We captured X_test_np earlier (model-space).
                # We must invert X normalization to IV units:
                if normalize and (mean_x is not None) and (std_x is not None):
                    X_market = X_test_np * std_x[None, :] + mean_x[None, :]
                else:
                    X_market = X_test_np

                # reorder columns to match delta_put_axis
                y_market_unsorted = X_market.astype(float).copy()
                vol_market_3d = X_market.reshape(-1, n_tau, len(delta_row_mixed))[:, :, col_order]
                y_market_flat = vol_market_3d.reshape(-1, n_tau * n_del)

                # Plot: Market vs MATLAB surface from NN predicted params
                plot_iv2param_surface_compare(
                    eng=eng,
                    run_plots_dir=plots_dir / "iv2param_test_plots",
                    prefix="TEST",
                    y_market_flat=y_market_flat,
                    y_market_unsorted=y_market_unsorted,
                    params_pred=y_pred_params,
                    tau_arr=maturities,
                    delta_row_for_matlab=delta_row_mixed,
                    delta_put_axis=delta_put_axis,
                    sample_indices=[best_idx, worst_idx],
                    sample_labels=["best", "worst"],
                    matlab_max_iters=int(args.matlab_max_iters),
                )

                eng.quit()
                print("[MATLAB][iv2param TEST] engine quit.")

            # ===========================
            # iv2param: 2024 MarketEval validation + drift
            # ===========================
            if args.market_eval_input_csv and args.market_eval_output_csv:
                print("\n[MarketEval iv2param] Running 2024 MarketEval validation (parameter drift + surface plots)...")
                run_market_eval_iv2param_and_validate(
                    final_model=final_model,
                    device=device,
                    run_dir=run_dir,
                    models_dir=models_dir,
                    market_eval_input_csv=args.market_eval_input_csv,
                    market_eval_output_csv=args.market_eval_output_csv,
                    market_eval_policy=args.market_eval_policy,
                    market_eval_batch_size=args.market_eval_batch_size,
                    matlab_enabled=bool(args.plot_heston_compare),
                    matlab_dir=args.matlab_dir,
                    matlab_genpath=bool(args.matlab_genpath),
                    matlab_max_iters=int(args.matlab_max_iters),
                )
            else:
                print("[MarketEval iv2param] Skipped (provide --market_eval_input_csv and --market_eval_output_csv).")

    # Tee logs
    log_mode = "a" if resume_ckpt_path else "w"
    with open(log_path, log_mode, encoding="utf-8") as f:
        tee = Tee(sys.stdout, f)

        with redirect_stdout(tee), redirect_stderr(tee):
            start_dt = datetime.now()
            print(f"[LOG] {log_path}")
            if resume_ckpt_path:
                print(f"[RESUME] {resume_ckpt_path}")
            print(f"[START] {start_dt.isoformat(timespec='seconds')}")

            # start timer
            if backend == "CUDA":
                _t_start = torch.cuda.Event(enable_timing=True)
                _t_end = torch.cuda.Event(enable_timing=True)
                _t_start.record()
            else:
                _t0 = time.perf_counter()

            run_all()

            # stop timer
            if backend == "CUDA":
                _t_end.record()
                torch.cuda.synchronize()
                elapsed_ms = _t_start.elapsed_time(_t_end)
            else:
                elapsed_ms = (time.perf_counter() - _t0) * 1000.0

            end_dt = datetime.now()
            total_ms = int(round(elapsed_ms))
            h = total_ms // 3_600_000
            m = (total_ms % 3_600_000) // 60_000
            s = (total_ms % 60_000) // 1_000
            ms = total_ms % 1_000
            label = "GPU" if backend == "CUDA" else "CPU"

            print(f"[END]   {end_dt.isoformat(timespec='seconds')}")
            print(f"{label} execution time: {h} hrs {m} mins {s} secs {ms} ms")
            print(f"Artifacts saved under: {run_dir}")

    # optional: console-only summary (outside tee)
    print(f"Log saved to: {log_path}")


if __name__ == "__main__":
    main()
