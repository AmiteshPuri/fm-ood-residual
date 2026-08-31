r"""Pseudospectral 2D Navier-Stokes solver (vorticity form), with optional
Kolmogorov forcing.

    dw/dt + (u.grad)w = nu * lap(w) + f

Velocity is recovered from the streamfunction (lap(psi) = -w) so it is
divergence-free by construction. Exact (Fourier) diffusion + Heun (RK2)
advection, 2/3-rule dealiasing. First-order-in-time from the splitting --
adequate for realistic trajectories, not a research-grade reference
solver. Reynolds number is mapped to viscosity by nu = 1/Re (U, L ~ O(1)
on the 2*pi torus), which is the conditioning axis for the OOD study.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor


def _grids(n: int, dx: float, device: torch.device) -> tuple[Tensor, Tensor, Tensor]:
    k = 2 * torch.pi * torch.fft.fftfreq(n, d=dx, device=device, dtype=torch.float32)
    ky, kx = torch.meshgrid(k, k, indexing="ij")
    return kx, ky, kx**2 + ky**2


def _dealias(n: int, device: torch.device) -> Tensor:
    k = torch.fft.fftfreq(n, device=device) * n
    ky, kx = torch.meshgrid(k, k, indexing="ij")
    c = (n / 2) * (2.0 / 3.0)
    return ((kx.abs() <= c) & (ky.abs() <= c)).float()


def _init_vorticity(n: int, dx: float, k_peak: float, rng: np.random.Generator, device: torch.device) -> Tensor:
    _kx, _ky, k2 = _grids(n, dx, device)
    km = torch.sqrt(k2)
    amp = (km**2) * torch.exp(-(km / k_peak) ** 2)
    phase = torch.from_numpy(rng.uniform(0, 2 * torch.pi, size=(n, n))).float()
    wh = amp * torch.exp(1j * phase)
    wh[0, 0] = 0.0
    w = torch.fft.ifft2(wh).real
    return w / (w.std() + 1e-8) * 2.0


def rollout_trajectory(
    resolution: int,
    dx: float,
    dt: float,
    n_steps: int,
    nu: float,
    seed: int,
    warmup_steps: int = 50,
    forcing_k: int = 0,
    forcing_amp: float = 0.0,
    ic_k_peak: float = 4.0,
) -> Tensor:
    """Return vorticity history (n_steps, N, N)."""
    device = torch.device("cpu")
    rng = np.random.default_rng(seed)
    n = resolution
    kx, ky, k2 = _grids(n, dx, device)
    dealias = _dealias(n, device)
    diff = torch.exp(-nu * k2 * dt)

    forcing_hat = torch.zeros(n, n, dtype=torch.cfloat)
    if forcing_amp != 0.0 and forcing_k > 0:
        yy = torch.linspace(0, 2 * torch.pi, n).view(n, 1).expand(n, n)
        forcing_hat = torch.fft.fft2(-forcing_amp * forcing_k * torch.cos(forcing_k * yy))

    w = _init_vorticity(n, dx, ic_k_peak, rng, device)
    wh = torch.fft.fft2(w)
    k2s = k2.clone()
    k2s[0, 0] = 1.0

    def rhs(wh: Tensor) -> Tensor:
        psi = wh / k2s
        psi[0, 0] = 0.0
        u = torch.fft.ifft2(1j * ky * psi).real
        v = torch.fft.ifft2(-1j * kx * psi).real
        wx = torch.fft.ifft2(1j * kx * wh).real
        wy = torch.fft.ifft2(1j * ky * wh).real
        return (-torch.fft.fft2(u * wx + v * wy) + forcing_hat) * dealias

    def step(wh: Tensor) -> Tensor:
        wh = wh * diff
        k1 = rhs(wh)
        k2_ = rhs(wh + dt * k1)
        return wh + dt * 0.5 * (k1 + k2_)

    for _ in range(warmup_steps):
        wh = step(wh)
    hist = torch.empty(n_steps, n, n)
    for t in range(n_steps):
        wh = step(wh)
        hist[t] = torch.fft.ifft2(wh).real
    return hist
