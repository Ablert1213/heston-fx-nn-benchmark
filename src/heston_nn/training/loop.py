"""Shared training loop used by the packaged Heston NN applications."""
import os
import time
from pathlib import Path
from typing import Callable, Optional, Tuple
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

# ---------- Device selection ----------
def get_device(prefer: str = "cuda") -> torch.device:
    """
    Choose an available device.
    - prefer="cuda": try CUDA first, then CPU
    - prefer="mps":  try Apple Metal (MPS) first, then CUDA, then CPU
    NOTE: On clusters you typically want CUDA->CPU. MPS is for Mac only.
    """
    if prefer == "mps":
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            print("Using Apple Metal (MPS).")
            return torch.device("mps")
        if torch.cuda.is_available():
            print(f"Using CUDA: {torch.cuda.get_device_name(0)}")
            return torch.device("cuda")
        print("Using CPU.")
        return torch.device("cpu")
    else:
        if torch.cuda.is_available():
            print(f"Using CUDA: {torch.cuda.get_device_name(0)}")
            return torch.device("cuda")
        print("Using CPU.")
        return torch.device("cpu")


# IMPORTANT: do NOT auto-pick MPS/CUDA on import for cluster scripts
# Caller should pass device explicitly. Default to CPU.
DEVICE = torch.device("cpu")

class EarlyStopping:
    def __init__(self, patience=10, delta=0.0, min_epochs=0):
        self.patience = int(patience)
        self.delta = float(delta)
        self.min_epochs = int(min_epochs)
        self.counter = 0
        self.best_loss = None
        self.early_stop = False

    def __call__(self, val_loss: float, epoch: int) -> None:
        # Three-branch logic: (1) min_epochs warmup — track best but never
        # stop; (2) first post-warmup call — seed best_loss; (3) subsequent
        # calls — increment patience counter or reset on improvement.
        if epoch < self.min_epochs:
            if self.best_loss is None or val_loss < self.best_loss:
                self.best_loss = val_loss
            return

        if self.best_loss is None:
            self.best_loss = val_loss
            self.counter = 0
            return

        if val_loss > self.best_loss - self.delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_loss = val_loss
            self.counter = 0

# ---------- Utilities ----------
def _to_device(x: torch.Tensor, device: torch.device) -> torch.Tensor:
    """
    Move a tensor to `device` and cast to float32.
    `non_blocking=True` is only effective on CUDA with pinned memory.
    """
    return x.to(device=device, dtype=torch.float32, non_blocking=(device.type == "cuda"))


# ---------- Train + Evaluate ----------
def train_and_evaluate(model: nn.Module,
                       criterion,
                       optimizer: optim.Optimizer,
                       scheduler,
                       train_loader: DataLoader,
                       val_loader: DataLoader,
                       num_epochs: int,
                       early_stopping: Optional[EarlyStopping] = None,
                       device: Optional[torch.device] = None,
                       scheduler_mode: str = "batch",
                       amp: bool = False,
                       debug_finite: bool = False,
                       mapping="param2iv",
                       consistency_weight=0.0,
                       iv_noise_std=0.0,
                       # ---------------- NEW ----------------
                       teacher: Optional[nn.Module] = None,  # frozen param2iv net
                       surface_weight: float = 0.0,  # lambda_surf
                       ramp_start: int = 5,
                       ramp_end: int = 30,
                       use_sensitivity_weights: bool = False,
                       sens_eps_rel: float = 0.01,
                       sens_batch: int = 64,
                       x_norm=None,
                       y_norm=None,
                       # ---- NEW ----
                       grad_clip_norm: float = 1.0,
                       sens_recompute_every: int = 5,
                       reset_sens_cache: bool = False,
                       start_epoch: int = 0,
                       initial_train_losses: Optional[list] = None,
                       initial_val_losses: Optional[list] = None,
                       resume_state: Optional[dict] = None,
                       checkpoint_path: Optional[str | Path] = None,
                       checkpoint_every: int = 50,
                       checkpoint_extra: Optional[dict | Callable[[], dict]] = None,
                       ) -> Tuple[list, list]:

    """
    scheduler_mode:
        - "batch"   : call scheduler.step() after every optimizer.step() (e.g., OneCycleLR)
        - "epoch"   : call scheduler.step() once per epoch (no val metric)
        - "plateau" : call scheduler.step(val_loss) once per epoch (ReduceLROnPlateau)

    amp:
        - if True and device is CUDA, use mixed precision (autocast + GradScaler).
    debug_finite:
        - if True, checks NaN/Inf in inputs/targets/preds/loss each batch (slow but helpful).
    """
    device = device or DEVICE
    model.to(device)

    use_amp = bool(amp and device.type == "cuda")
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    train_losses = list(initial_train_losses or [])
    val_losses = list(initial_val_losses or [])

    if resume_state:
        scaler_state = resume_state.get("scaler_state")
        if scaler_state:
            try:
                scaler.load_state_dict(scaler_state)
            except Exception as exc:
                print(f"[CKPT][WARN] Could not restore AMP scaler state: {exc}")

        es_state = resume_state.get("early_stopping_state") or {}
        if early_stopping is not None and es_state:
            for key in ("counter", "best_loss", "early_stop"):
                if key in es_state:
                    setattr(early_stopping, key, es_state[key])

    def assert_finite(name, t):
        if not torch.isfinite(t).all():
            raise ValueError(f"[NaN/Inf] detected in {name}")

    # ---- teacher setup (frozen params; gradients flow to inputs) ----
    if teacher is not None:
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad_(False)

    # reset sensitivity cache between phases if requested
    if reset_sens_cache:
        train_and_evaluate._sens_w = None

    def _inv_y(pred_params_ms: torch.Tensor) -> torch.Tensor:
        # Convert model-space parameters back to original Heston units before
        # asking the frozen teacher to reprice them.
        if y_norm is None:
            return pred_params_ms
        return y_norm.inverse_t(pred_params_ms)

    def _inv_x(iv_ms: torch.Tensor) -> torch.Tensor:
        # Convert model-space IVs back to original implied-vol units for the
        # teacher-consistency term.
        if x_norm is None:
            return iv_ms
        return x_norm.inverse_t(iv_ms)
    def ramp_lambda(epoch: int, base: float) -> float:
        if base <= 0:
            return 0.0
        if epoch < ramp_start:
            return 0.0
        if epoch >= ramp_end:
            return float(base)
        t = (epoch - ramp_start) / max(1, (ramp_end - ramp_start))
        return float(base) * float(t)

    def weighted_param_mse(pred_p: torch.Tensor, true_p: torch.Tensor, w: Optional[torch.Tensor]) -> torch.Tensor:
        # pred_p, true_p: (B, P)
        if w is None:
            return torch.mean((pred_p - true_p) ** 2)
        # w: (P,)
        return torch.mean((pred_p - true_p) ** 2 * w[None, :])

    def estimate_sensitivity_weights(pred_p_small: torch.Tensor) -> torch.Tensor:
        """
        Finite-diff sensitivity of teacher surface wrt each param.
        Returns weights w (P,) normalized to mean=1.

        IMPORTANT: teacher expects ORIGINAL params and outputs ORIGINAL IV,
        so we must inverse-normalize pred_p_small first if y_norm is used.
        """
        # pred_p_small: (b, P) in MODEL SPACE (if normalize=True)
        theta0 = _inv_y(pred_p_small)  # -> ORIGINAL params, (b, P)

        with torch.no_grad():
            y0 = teacher(theta0)  # (b, S) ORIGINAL IV

        P = theta0.shape[1]
        sens = []

        for j in range(P):
            th1 = theta0.clone()

            # relative perturbation in ORIGINAL param units
            eps = sens_eps_rel * (th1[:, j].abs() + 1e-3)
            th1[:, j] = th1[:, j] + eps

            with torch.no_grad():
                y1 = teacher(th1)

            # L2 magnitude per sample then mean
            dj = torch.mean(torch.sqrt(torch.mean((y1 - y0) ** 2, dim=1) + 1e-12))
            sens.append(dj)

        sens = torch.stack(sens)  # (P,)

        # sensitivity -> weight (mean=1), clamp for stability
        w = sens / (torch.mean(sens) + 1e-12)
        w = torch.clamp(w, 0.25, 4.0)
        return w

    val_ema = None
    beta = 0.8
    if resume_state and "val_ema" in resume_state:
        val_ema = resume_state.get("val_ema")

    checkpoint_path = Path(checkpoint_path) if checkpoint_path else None
    checkpoint_every = max(1, int(checkpoint_every))

    def _checkpoint_extra() -> dict:
        if checkpoint_extra is None:
            return {}
        if callable(checkpoint_extra):
            return dict(checkpoint_extra())
        return dict(checkpoint_extra)

    def _save_checkpoint(epoch_completed: int) -> None:
        if checkpoint_path is None:
            return
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        es_state = None
        if early_stopping is not None:
            es_state = {
                "counter": int(early_stopping.counter),
                "best_loss": early_stopping.best_loss,
                "early_stop": bool(early_stopping.early_stop),
                "patience": int(early_stopping.patience),
                "delta": float(early_stopping.delta),
                "min_epochs": int(early_stopping.min_epochs),
            }
        payload = {
            "epoch_completed": int(epoch_completed),
            "epoch_next": int(epoch_completed + 1),
            "num_epochs": int(num_epochs),
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict() if optimizer is not None else None,
            "scheduler_state": scheduler.state_dict() if scheduler is not None else None,
            "scaler_state": scaler.state_dict(),
            "early_stopping_state": es_state,
            "train_losses": train_losses,
            "val_losses": val_losses,
            "val_ema": val_ema,
            "mapping": mapping,
            "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            **_checkpoint_extra(),
        }
        tmp_path = checkpoint_path.with_suffix(checkpoint_path.suffix + ".tmp")
        torch.save(payload, tmp_path)
        os.replace(tmp_path, checkpoint_path)
        print(f"[CKPT] saved epoch {epoch_completed + 1}/{num_epochs}: {checkpoint_path}")

    for epoch in range(int(start_epoch), int(num_epochs)):
        model.train()
        running = 0.0

        for inputs, outputs in train_loader:
            inputs = _to_device(inputs, device)
            outputs = _to_device(outputs, device)

            if debug_finite:
                assert_finite("inputs", inputs)
                assert_finite("targets", outputs)

            optimizer.zero_grad(set_to_none=True)

            with torch.cuda.amp.autocast(enabled=use_amp):
                preds = model(inputs)
                if preds.shape != outputs.shape:
                    outputs = outputs.view_as(preds)

                # -------------------------------------------------
                # Base param loss (iv2param) or standard loss (param2iv)
                # -------------------------------------------------
                if mapping.lower() == "iv2param":
                    base_loss = criterion(preds, outputs) if criterion is not None else torch.mean((preds - outputs) ** 2)

                    # Reweight parameter errors by teacher sensitivity when requested.
                    if use_sensitivity_weights and (teacher is not None) and (surface_weight > 0.0):
                        need_new = (
                                (not hasattr(train_and_evaluate, "_sens_w"))
                                or (train_and_evaluate._sens_w is None)
                                or (sens_recompute_every > 0 and (epoch % sens_recompute_every == 0))
                        )
                        if need_new:
                            b = min(int(sens_batch), preds.shape[0])
                            w_new = estimate_sensitivity_weights(preds.detach()[:b, :])
                            train_and_evaluate._sens_w = w_new
                        w = train_and_evaluate._sens_w.to(preds.device)
                        base_loss = weighted_param_mse(preds, outputs, w)

                    # -------------------------------------------------
                    # Surface match loss: compare market IV (inputs) vs teacher(pred params)
                    # -------------------------------------------------
                    cons_loss = torch.zeros((), device=preds.device)

                    if (teacher is not None) and (surface_weight > 0.0):
                        theta_pred = _inv_y(preds)  # ORIGINAL params
                        iv_mkt = _inv_x(inputs)  # ORIGINAL IV
                        iv_hat = teacher(theta_pred)  # ORIGINAL IV
                        cons_loss = torch.mean((iv_hat - iv_mkt) ** 2)

                        lam = ramp_lambda(epoch, surface_weight)
                        loss = base_loss + lam * cons_loss
                    else:
                        loss = base_loss

                else:
                    # param2iv: keep original behavior
                    loss = criterion(preds, outputs)


            if debug_finite:
                assert_finite("predictions", preds)
                if not torch.isfinite(loss):
                    raise ValueError("[NaN/Inf] loss encountered")

            # ---- backward ----
            if use_amp:
                scaler.scale(loss).backward()
                # unscale before clipping
                scaler.unscale_(optimizer)
                if grad_clip_norm is not None and float(grad_clip_norm) > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float(grad_clip_norm))
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                if grad_clip_norm is not None and float(grad_clip_norm) > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float(grad_clip_norm))
                optimizer.step()

            running += float(loss.item())

            # ---- per-batch scheduler step ----
            if scheduler is not None and scheduler_mode == "batch":
                scheduler.step()

        # ---- end epoch ----
        avg_train = running / max(1, len(train_loader))
        train_losses.append(avg_train)

        # Original short one, ignores the new surface loss
        # avg_val, _, _ = evaluate(model, criterion, val_loader, device=device)
        # val_losses.append(avg_val)

        # ---- validation with same objective as training ----
        model.eval()
        vtotal = 0.0
        with torch.no_grad():
            for vin, vout in val_loader:
                vin = _to_device(vin, device)
                vout = _to_device(vout, device)
                with torch.cuda.amp.autocast(enabled=use_amp):
                    vpred = model(vin)
                    if vpred.shape != vout.shape:
                        vout = vout.view_as(vpred)

                    if mapping.lower() == "iv2param":
                        vbase = torch.mean((vpred - vout) ** 2)

                        if use_sensitivity_weights and hasattr(train_and_evaluate, "_sens_w") and (train_and_evaluate._sens_w is not None):
                            w = train_and_evaluate._sens_w.to(vpred.device)
                            vbase = weighted_param_mse(vpred, vout, w)

                        if (teacher is not None) and (surface_weight > 0.0):
                            theta_pred = _inv_y(vpred)
                            iv_mkt = _inv_x(vin)
                            iv_hat = teacher(theta_pred)
                            vcons = torch.mean((iv_hat - iv_mkt) ** 2)

                            lam = ramp_lambda(epoch, surface_weight)
                            vloss = vbase + lam * vcons
                        else:
                            vloss = vbase
                    else:
                        vloss = criterion(vpred, vout)

                vtotal += float(vloss.item())

        avg_val = vtotal / max(1, len(val_loader))
        val_losses.append(avg_val)


        # ---- smooth validation loss (EMA) to reduce noise ----
        if val_ema is None:
            val_ema = avg_val
        else:
            val_ema = beta * val_ema + (1.0 - beta) * avg_val

        # ---- per-epoch scheduler step ----
        if scheduler is not None and torch.isfinite(torch.tensor(avg_val)):
            if scheduler_mode == "plateau":
                scheduler.step(avg_val)
            elif scheduler_mode == "epoch":
                scheduler.step()
            else:
                pass  # batch already stepped

        if (epoch + 1) % 50 == 0:
            cur_lr = optimizer.param_groups[0]["lr"]
            print(f"Epoch [{epoch+1}/{num_epochs}] Train: {avg_train:.8f} | Val: {avg_val:.8f} | lr={cur_lr:.6g}")

        if early_stopping is not None:
            early_stopping(val_ema, epoch)
            should_checkpoint = (((epoch + 1) % checkpoint_every) == 0) or ((epoch + 1) >= int(num_epochs))
            if checkpoint_path is not None and should_checkpoint:
                _save_checkpoint(epoch)
            if early_stopping.early_stop:
                print(f"Early stopping triggered at epoch {epoch+1}")
                _save_checkpoint(epoch)
                break
        elif checkpoint_path is not None and ((((epoch + 1) % checkpoint_every) == 0) or ((epoch + 1) >= int(num_epochs))):
            _save_checkpoint(epoch)

    return train_losses, val_losses


def evaluate(model: nn.Module,
             criterion,
             data_loader: DataLoader,
             device: Optional[torch.device] = None) -> Tuple[float, torch.Tensor, torch.Tensor]:
    """
    Evaluate model on data_loader.
    Returns:
        avg_loss: mean loss over loader
        all_outputs: CPU tensor
        all_predictions: CPU tensor
    """
    device = device or DEVICE
    model.eval()

    total = 0.0
    outs_cpu, preds_cpu = [], []

    with torch.no_grad():
        for inputs, outputs in data_loader:
            inputs = _to_device(inputs, device)
            outputs = _to_device(outputs, device)

            preds = model(inputs)
            if preds.shape != outputs.shape:
                outputs = outputs.view_as(preds)

            loss = criterion(preds, outputs)
            total += float(loss.item())

            outs_cpu.append(outputs.detach().cpu())
            preds_cpu.append(preds.detach().cpu())

    avg_loss = total / max(1, len(data_loader))
    all_outputs = torch.cat(outs_cpu) if outs_cpu else torch.empty(0)
    all_predictions = torch.cat(preds_cpu) if preds_cpu else torch.empty(0)
    return avg_loss, all_outputs, all_predictions
