r"""Paired next-step dataset for the conditional Flow-Matching operator.

The FM task generates u(t+dt) conditioned on (u(t), Re). Training pools
(prev, next) pairs from several trajectories spanning the training Reynolds
range, each pair labelled with its own Re/nu (the model conditions on Re,
the physics residual uses nu). Ground truth vorticity is converted to
divergence-free velocity, then z-score normalised with TRAIN statistics
(reused for val and every OOD regime -- renormalising per regime would
hide the very shift the study measures).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import Tensor
from torch.utils.data import Dataset

from datasets.generate import load_trajectories
from datasets.ood import nu_to_re
from physics.operators import vorticity_to_velocity
from physics.residual import kolmogorov_forcing


def compute_stats(velocities: list[Tensor]) -> tuple[Tensor, Tensor]:
    """Per-channel (mean, std) pooled over a list of (n, T, 2, H, W) tensors."""
    cat = torch.cat([v.reshape(-1, 2, v.shape[-2], v.shape[-1]) for v in velocities], dim=0)
    mean = cat.mean(dim=(0, 2, 3)).view(1, 2, 1, 1)
    std = cat.std(dim=(0, 2, 3)).clamp(min=1e-6).view(1, 2, 1, 1)
    return mean, std


class RegimeData:
    """Normalised velocity trajectories for one regime (fixed Re/nu/res)."""

    def __init__(self, velocity: Tensor, regime: dict[str, Any], mean: Tensor, std: Tensor) -> None:
        self.mean, self.std = mean, std
        self.velocity = (velocity - mean) / std  # (n_traj, T, 2, H, W)
        self.dt = float(regime["dt"])
        self.dx = float(regime["dx"])
        self.nu = float(regime["nu"])
        self.re = nu_to_re(self.nu)
        self.periodic = True
        self.forcing_fn = (
            kolmogorov_forcing(int(regime["forcing_k"]), float(regime["forcing_amp"]))
            if float(regime.get("forcing_amp", 0.0)) != 0.0 else None
        )

    @classmethod
    def from_file(cls, path: str | Path, regime: dict[str, Any], mean: Tensor, std: Tensor, n_traj: int | None = None) -> "RegimeData":
        vort = load_trajectories(path)["vorticity"]
        if n_traj is not None:
            vort = vort[:n_traj]
        vel = torch.empty(vort.shape[0], vort.shape[1], 2, vort.shape[2], vort.shape[3], dtype=torch.float32)
        for i in range(vort.shape[0]):
            u, v = vorticity_to_velocity(vort[i], float(regime["dx"]))
            vel[i, :, 0], vel[i, :, 1] = u, v
        return cls(vel, regime, mean, std)

    @staticmethod
    def raw_velocity_from_file(path: str | Path, regime: dict[str, Any], n_traj: int | None = None) -> Tensor:
        """Un-normalised velocity trajectories, for computing pooled stats."""
        vort = load_trajectories(path)["vorticity"]
        if n_traj is not None:
            vort = vort[:n_traj]
        vel = torch.empty(vort.shape[0], vort.shape[1], 2, vort.shape[2], vort.shape[3], dtype=torch.float32)
        for i in range(vort.shape[0]):
            u, v = vorticity_to_velocity(vort[i], float(regime["dx"]))
            vel[i, :, 0], vel[i, :, 1] = u, v
        return vel

    def denormalize(self, x: Tensor) -> Tensor:
        return x * self.std.to(x.device) + self.mean.to(x.device)


class PooledPairDataset(Dataset):
    """Pools (prev, next) pairs from several RegimeData, each with its Re/nu."""

    def __init__(self, regimes: list[RegimeData]) -> None:
        self.regimes = regimes
        self.dt = regimes[0].dt
        self.dx = regimes[0].dx
        self.periodic = True
        self.mean, self.std = regimes[0].mean, regimes[0].std
        self.forcing_fn = regimes[0].forcing_fn
        self.index: list[tuple[int, int, int]] = []
        for ri, reg in enumerate(regimes):
            n_traj, T = reg.velocity.shape[0], reg.velocity.shape[1]
            for traj in range(n_traj):
                for t in range(T - 1):
                    self.index.append((ri, traj, t))

    def denormalize(self, x: Tensor) -> Tensor:
        return x * self.std.to(x.device) + self.mean.to(x.device)

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, i: int) -> dict[str, Tensor]:
        ri, traj, t = self.index[i]
        reg = self.regimes[ri]
        return {
            "cond": reg.velocity[traj, t],       # (2, H, W)
            "target": reg.velocity[traj, t + 1],  # (2, H, W)
            "re": torch.tensor(reg.re, dtype=torch.float32),
            "nu": torch.tensor(reg.nu, dtype=torch.float32),
        }
