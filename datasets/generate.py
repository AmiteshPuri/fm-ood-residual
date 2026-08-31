r"""Regime-based trajectory generation with top-up.

A regime is a physical configuration (resolution, nu=1/Re, forcing, IC
spectrum). Generation tops up to the requested trajectory count (never
regenerates, never silently skips a grown target) and writes atomically,
so an interrupted long generation loses at most the current file. Splits
get disjoint seed ranges so train / val / ood never share a trajectory.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from datasets.ns2d_solver import rollout_trajectory
from utils.io import load_json, save_json
from utils.logging_utils import get_logger

logger = get_logger(__name__)

_SPLIT_OFFSET = {"train": 0, "val": 100_000, "ood": 300_000}


def regime_defaults(regime: dict[str, Any]) -> dict[str, Any]:
    r = dict(regime)
    res = int(r.get("resolution", 64))
    r.setdefault("resolution", res)
    r.setdefault("dx", 2 * np.pi / res)
    r.setdefault("dt", 0.01)
    r.setdefault("nu", 1.0e-3)
    r.setdefault("forcing_k", 4)
    r.setdefault("forcing_amp", 1.0)
    r.setdefault("ic_k_peak", 4.0)
    r.setdefault("warmup", 50)
    r.setdefault("traj_len", 40)
    return r


def generate_trajectories(regime: dict[str, Any], split: str, n_traj: int, seed: int, out_path: str | Path) -> Path:
    """Generate (or top up) `n_traj` trajectories for a regime/split."""
    regime = regime_defaults(regime)
    out_path = Path(out_path)
    base_seed = seed + _SPLIT_OFFSET.get(split, 0)

    existing = None
    if out_path.exists():
        existing = np.load(out_path)["vorticity"]
        if existing.shape[0] >= n_traj:
            return out_path

    have = 0 if existing is None else existing.shape[0]
    res, T = regime["resolution"], regime["traj_len"]
    new = np.empty((n_traj - have, T, res, res), dtype=np.float32)
    for i in range(have, n_traj):
        w = rollout_trajectory(
            resolution=res, dx=regime["dx"], dt=regime["dt"], n_steps=T, nu=regime["nu"],
            seed=base_seed + i, warmup_steps=regime["warmup"],
            forcing_k=regime["forcing_k"], forcing_amp=regime["forcing_amp"], ic_k_peak=regime["ic_k_peak"],
        )
        new[i - have] = w.numpy()
    vort = new if existing is None else np.concatenate([existing, new], axis=0)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    # numpy.savez_compressed appends '.npz' unless the name already ends in it,
    # so the temp name must end in '.npz' or the subsequent rename cannot find it.
    tmp = out_path.with_name(out_path.stem + ".tmp.npz")
    np.savez_compressed(tmp, vorticity=vort)
    tmp.replace(out_path)
    save_json({"regime": regime, "split": split, "n_traj": int(vort.shape[0])}, out_path.with_suffix(".meta.json"))
    logger.info(f"{out_path.name}: {vort.shape[0]} trajectories (nu={regime['nu']:.2e}, res={res}).")
    return out_path


def load_trajectories(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    vort = torch.from_numpy(np.load(path)["vorticity"]).float()
    meta = load_json(path.with_suffix(".meta.json")) if path.with_suffix(".meta.json").exists() else {}
    return {"vorticity": vort, "meta": meta}
