"""Differentiable spatial operators for 2D fields (..., H, W): last axis x,
second-to-last y.

Backends: 'spectral' (FFT, exact on the periodic torus this study uses)
and 'finite_diff' (central differences via circular shift). Every operator
returns float32 regardless of input dtype: under AMP autocast, second-order
terms (spectral k^2 / finite-diff /dx^2) reach 1e5-1e7 at resolution >= 64,
past fp16's ~65504 ceiling, and a downcast silently overflows to inf and
poisons the loss for the rest of training. fp32 (range ~3.4e38) is the fix.
Operators are pure torch.fft / slicing so gradients flow through them,
which is required for the physics residual to be a training loss.
"""

from __future__ import annotations

import torch
from torch import Tensor

Backend = str


def _wavenumbers(n: int, dx: float, device: torch.device) -> Tensor:
    return 2 * torch.pi * torch.fft.fftfreq(n, d=dx, device=device, dtype=torch.float32)


def _spectral(field: Tensor, axis: str, dx: float, order: int) -> Tensor:
    H, W = field.shape[-2], field.shape[-1]
    fh = torch.fft.fft2(field.to(torch.float32))
    ky = _wavenumbers(H, dx, field.device).view(H, 1)
    kx = _wavenumbers(W, dx, field.device).view(1, W)
    k = kx if axis == "x" else ky
    return torch.fft.ifft2(((1j * k) ** order) * fh).real


def _fd(field: Tensor, axis: str, dx: float, order: int) -> Tensor:
    field = field.to(torch.float32)
    dim = -1 if axis == "x" else -2
    if order == 1:
        return (torch.roll(field, -1, dim) - torch.roll(field, 1, dim)) / (2 * dx)
    if order == 2:
        return (torch.roll(field, -1, dim) - 2 * field + torch.roll(field, 1, dim)) / (dx**2)
    raise ValueError(f"order must be 1 or 2, got {order}")


def _d(field: Tensor, axis: str, dx: float, order: int, backend: Backend) -> Tensor:
    return (_spectral if backend == "spectral" else _fd)(field, axis, dx, order)


def ddx(f: Tensor, dx: float, backend: Backend = "spectral") -> Tensor:
    return _d(f, "x", dx, 1, backend)


def ddy(f: Tensor, dx: float, backend: Backend = "spectral") -> Tensor:
    return _d(f, "y", dx, 1, backend)


def laplacian(f: Tensor, dx: float, backend: Backend = "spectral") -> Tensor:
    return _d(f, "x", dx, 2, backend) + _d(f, "y", dx, 2, backend)


def divergence(u: Tensor, v: Tensor, dx: float, backend: Backend = "spectral") -> Tensor:
    return ddx(u, dx, backend) + ddy(v, dx, backend)


def curl_2d(u: Tensor, v: Tensor, dx: float, backend: Backend = "spectral") -> Tensor:
    return ddx(v, dx, backend) - ddy(u, dx, backend)


def advect(u: Tensor, v: Tensor, s: Tensor, dx: float, backend: Backend = "spectral") -> Tensor:
    return u * ddx(s, dx, backend) + v * ddy(s, dx, backend)


def vorticity_to_velocity(omega: Tensor, dx: float) -> tuple[Tensor, Tensor]:
    """Divergence-free velocity from vorticity via the streamfunction (periodic)."""
    H, W = omega.shape[-2], omega.shape[-1]
    ky = _wavenumbers(H, dx, omega.device).view(H, 1)
    kx = _wavenumbers(W, dx, omega.device).view(1, W)
    k2 = kx**2 + ky**2
    k2s = k2.clone()
    k2s[0, 0] = 1.0
    oh = torch.fft.fft2(omega.to(torch.float32))
    psi = oh / k2s
    psi[..., 0, 0] = 0.0
    return torch.fft.ifft2(1j * ky * psi).real, torch.fft.ifft2(-1j * kx * psi).real
