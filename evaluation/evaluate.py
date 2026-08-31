r"""Generation, NFE sweep, OOD-severity evaluation, rollout, breaking point.

Everything the study's figures need is produced here as plain arrays/dicts;
plotting lives in analysis.ipynb. The model generates u(t+dt) from noise
conditioned on (u(t), Re); metrics are the three axes (D_data, D_solution,
D_phys) plus NFE, evaluated per OOD regime and per sampling budget.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from evaluation import metrics as M
from flow.solver import sample as ode_sample


@torch.no_grad()
def generate_next(model, cond, re, x0, method: str, n_steps: int):
    """Generate u(t+dt) for a batch of conditioning fields; return (gen, nfe)."""
    def velocity_fn(x, t):
        return model(x, t, cond, re)

    return ode_sample(velocity_fn, x0, method=method, n_steps=n_steps)


def _pairs(regime_data, n_samples: int):
    """Flatten (prev, next) pairs from a regime's trajectories, capped at n_samples."""
    v = regime_data.velocity  # (n_traj, T, 2, H, W)
    prev = v[:, :-1].reshape(-1, *v.shape[2:])
    nxt = v[:, 1:].reshape(-1, *v.shape[2:])
    n = min(n_samples, prev.shape[0])
    return prev[:n], nxt[:n]


@torch.no_grad()
def evaluate_regime(model, regime_data, nfe_list, method: str, device, n_samples: int = 64, seed: int = 0) -> dict[int, dict[str, float]]:
    """Metrics vs NFE for one regime (in-dist or a single OOD severity)."""
    model.eval()
    backend = "spectral" if regime_data.periodic else "finite_diff"
    prev, nxt = _pairs(regime_data, n_samples)
    prev, nxt = prev.to(device), nxt.to(device)
    re = torch.full((prev.shape[0],), regime_data.re, device=device)
    gen0 = torch.Generator(device="cpu").manual_seed(seed)

    prev_phys = regime_data.denormalize(prev)
    nxt_phys = regime_data.denormalize(nxt)

    out: dict[int, dict[str, float]] = {}
    for nfe in nfe_list:
        x0 = torch.randn(prev.shape, generator=gen0).to(device)
        gen, actual_nfe = generate_next(model, prev, re, x0, method, nfe)
        gen_phys = regime_data.denormalize(gen)

        sol = M.d_solution(gen_phys, nxt_phys)
        dat = M.d_data(gen_phys, nxt_phys)
        phy = M.d_phys(prev_phys, gen_phys, regime_data.dt, regime_data.dx, regime_data.nu, backend, regime_data.forcing_fn)
        out[nfe] = {
            "nfe": int(actual_nfe),
            "rel_l2": float(sol.mean()),
            "rel_l2_std": float(sol.std()),
            "mmd": dat["mmd"],
            "swd": dat["swd"],
            "residual": float(phy["residual"].mean()),
            "divergence": float(phy["divergence"].mean()),
        }
    return out


@torch.no_grad()
def rollout(model, regime_data, horizon: int, nfe: int, method: str, device, n_traj: int = 8, seed: int = 0, threshold: float = 0.3) -> dict[str, Any]:
    """Autoregressive rollout: feed each generated field back as conditioning.

    Returns per-step relative-L2 and residual curves (means over trajectories)
    plus T_fail = first step where relative L2 exceeds `threshold`.
    """
    model.eval()
    backend = "spectral" if regime_data.periodic else "finite_diff"
    v = regime_data.velocity
    n = min(n_traj, v.shape[0])
    T = min(horizon, v.shape[1] - 1)
    state = v[:n, 0].to(device)
    re = torch.full((n,), regime_data.re, device=device)
    gen0 = torch.Generator(device="cpu").manual_seed(seed)

    rel_curve, res_curve = [], []
    for t in range(T):
        x0 = torch.randn(state.shape, generator=gen0).to(device)
        gen, _ = generate_next(model, state, re, x0, method, nfe)
        gt = v[:n, t + 1].to(device)
        gen_phys, gt_phys, cond_phys = regime_data.denormalize(gen), regime_data.denormalize(gt), regime_data.denormalize(state)
        rel_curve.append(float(M.relative_l2(gen_phys, gt_phys).mean()))
        res_curve.append(float(M.d_phys(cond_phys, gen_phys, regime_data.dt, regime_data.dx, regime_data.nu, backend, regime_data.forcing_fn)["residual"].mean()))
        state = gen  # autoregress on the model's own output

    rel = np.asarray(rel_curve)
    over = np.where(rel > threshold)[0]
    t_fail = int(over[0] + 1) if over.size else T
    return {"step": np.arange(1, T + 1).tolist(), "rel_l2": rel_curve, "residual": res_curve, "t_fail": t_fail}


def breaking_point(deltas: list[float], values: list[float], m_crit: float) -> float:
    """delta* = smallest severity at which the metric first exceeds m_crit
    (the full range if it never does), with linear interpolation between grid
    points for a smoother boundary."""
    d = np.asarray(deltas, dtype=float)
    v = np.asarray(values, dtype=float)
    over = np.where(v > m_crit)[0]
    if over.size == 0:
        return float(d[-1])
    j = int(over[0])
    if j == 0:
        return float(d[0])
    d0, d1, v0, v1 = d[j - 1], d[j], v[j - 1], v[j]
    if v1 == v0:
        return float(d1)
    return float(d0 + (m_crit - v0) * (d1 - d0) / (v1 - v0))
