"""Atomic checkpoints with unconditional resume (re-run to continue)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from utils.io import atomic_torch_save


def save_checkpoint(path: str | Path, model: nn.Module, optimiser, scheduler, scaler, epoch: int, best_val: float, ema: nn.Module | None = None) -> None:
    atomic_torch_save({
        "epoch": epoch,
        "best_val": best_val,
        "model": model.state_dict(),
        "ema": ema.state_dict() if ema is not None else {},
        "optimiser": optimiser.state_dict(),
        "scheduler": scheduler.state_dict() if hasattr(scheduler, "state_dict") else {},
        "scaler": scaler.state_dict() if scaler is not None else {},
    }, path)


def load_checkpoint(path: str | Path, model: nn.Module, optimiser=None, scheduler=None, scaler=None, device=None) -> dict:
    ckpt = torch.load(str(path), map_location=device or torch.device("cpu"), weights_only=False)
    model.load_state_dict(ckpt["model"])
    if optimiser is not None and ckpt.get("optimiser"):
        optimiser.load_state_dict(ckpt["optimiser"])
    if scheduler is not None and ckpt.get("scheduler"):
        scheduler.load_state_dict(ckpt["scheduler"])
    if scaler is not None and ckpt.get("scaler"):
        scaler.load_state_dict(ckpt["scaler"])
    return ckpt


def load_model_weights(path: str | Path, model: nn.Module, device=None, prefer_ema: bool = True) -> nn.Module:
    """Load weights for evaluation. Prefers the EMA weights when present (the models
    are evaluated with EMA, matching the PBFM repo)."""
    ckpt = torch.load(str(path), map_location=device or torch.device("cpu"), weights_only=False)
    state = ckpt["ema"] if (prefer_ema and ckpt.get("ema")) else ckpt["model"]
    model.load_state_dict(state)
    model.eval()
    return model
