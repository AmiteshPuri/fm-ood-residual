r"""The three correctness axes (spec section 10) plus spectral error.

  D_data     : statistical fidelity  -- RBF-MMD and sliced-Wasserstein
               between generated and reference sample sets.
  D_solution : pointwise fidelity    -- relative L2, ||u_hat - u|| / ||u||
               (well-defined because the conditional next-step target is
               deterministic given (u(t), Re)).
  D_phys     : physical fidelity     -- ||F(u_hat)|| (transport residual)
               and RMS divergence.

Distributional metrics pool each field to 16x16 before flattening so they
stay tractable and comparable across resolutions.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from physics.operators import divergence
from physics.residual import transport_residual_field


def _b(x: Tensor) -> Tensor:
    return x.reshape(x.shape[0], -1)


def relative_l2(pred: Tensor, target: Tensor) -> np.ndarray:
    num = torch.linalg.norm(_b(pred - target), dim=1)
    den = torch.linalg.norm(_b(target), dim=1).clamp(min=1e-8)
    return (num / den).cpu().numpy()


def _pooled_features(vel: Tensor, size: int = 16) -> np.ndarray:
    """Average-pool velocity to (size,size) and flatten: resolution-robust features."""
    pooled = F.adaptive_avg_pool2d(vel, size)
    return _b(pooled).cpu().numpy()


def rbf_mmd(x: np.ndarray, y: np.ndarray) -> float:
    """Unbiased RBF-kernel MMD^2 with the median-distance bandwidth heuristic."""
    xy = np.concatenate([x, y], axis=0)
    d2 = np.sum((xy[:, None, :] - xy[None, :, :]) ** 2, axis=-1)
    med = np.median(d2[d2 > 0]) if np.any(d2 > 0) else 1.0
    gamma = 1.0 / (med + 1e-12)
    k = np.exp(-gamma * d2)
    n = x.shape[0]
    kxx = k[:n, :n]
    kyy = k[n:, n:]
    kxy = k[:n, n:]
    return float(kxx.mean() + kyy.mean() - 2 * kxy.mean())


def sliced_wasserstein(x: np.ndarray, y: np.ndarray, n_proj: int = 128, seed: int = 0) -> float:
    rng = np.random.default_rng(seed)
    d = x.shape[1]
    proj = rng.standard_normal((d, n_proj))
    proj /= np.linalg.norm(proj, axis=0, keepdims=True) + 1e-12
    xp = np.sort(x @ proj, axis=0)
    yp = np.sort(y @ proj, axis=0)
    m = min(xp.shape[0], yp.shape[0])
    return float(np.abs(xp[:m] - yp[:m]).mean())


def d_data(gen: Tensor, ref: Tensor) -> dict[str, float]:
    xf, yf = _pooled_features(gen), _pooled_features(ref)
    return {"mmd": rbf_mmd(xf, yf), "swd": sliced_wasserstein(xf, yf)}


def d_solution(gen: Tensor, target: Tensor) -> np.ndarray:
    return relative_l2(gen, target)


def d_phys(cond: Tensor, gen: Tensor, dt: float, dx: float, nu: float, backend: str, forcing_fn=None) -> dict[str, np.ndarray]:
    """Physical fidelity: transport-residual RMS and incompressibility RMS, per sample."""
    res = transport_residual_field(cond, gen, dt, dx, nu, backend, "midpoint", forcing_fn)
    res_norm = torch.sqrt((res ** 2).mean(dim=(-2, -1))).cpu().numpy()
    div = divergence(gen[:, 0], gen[:, 1], dx, backend)
    div_norm = torch.sqrt((div ** 2).mean(dim=(-2, -1))).cpu().numpy()
    return {"residual": res_norm, "divergence": div_norm}


def radial_energy_spectrum(vel: Tensor) -> tuple[np.ndarray, np.ndarray]:
    B, _, H, W = vel.shape
    uh, vh = torch.fft.fft2(vel[:, 0]), torch.fft.fft2(vel[:, 1])
    e2d = 0.5 * (uh.abs() ** 2 + vh.abs() ** 2) / (H * W) ** 2
    ky = torch.fft.fftfreq(H, device=vel.device) * H
    kx = torch.fft.fftfreq(W, device=vel.device) * W
    kbin = torch.sqrt(ky.view(H, 1) ** 2 + kx.view(1, W) ** 2).round().long()
    kmax = int(min(H, W) // 2)
    spec = torch.zeros(B, kmax + 1, device=vel.device)
    for j in range(kmax + 1):
        m = kbin == j
        if m.any():
            spec[:, j] = e2d[:, m].sum(dim=1)
    return np.arange(kmax + 1), spec.mean(dim=0).cpu().numpy()


def spectral_error(gen: Tensor, target: Tensor) -> tuple[np.ndarray, np.ndarray]:
    """Return (k_bins, |E_gen - E_true|) on the radially-averaged spectrum."""
    k, e_gen = radial_energy_spectrum(gen)
    _, e_true = radial_energy_spectrum(target)
    return k, np.abs(e_gen - e_true)
