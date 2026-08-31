r"""NS2D physics residual F(u), used both as a training loss (on the
predicted endpoint of Flow Matching) and as the D_phys evaluation metric.

The FM task here generates u(t+dt) conditioned on u(t) (a probabilistic
next-step operator), so the residual is a genuine instantaneous PDE
constraint:

    F(u_gen) = [ incompressibility:  div(u_gen) ]
             + [ vorticity transport: dw/dt + (u.grad)w - nu*lap(w) - f ]

with dw/dt = (w_gen - w_prev)/dt from the conditioning field u_prev and the
generated field u_gen. Spatial terms use a midpoint (Crank-Nicolson) blend
of prev and generated states by default. `pde_residual_field` returns the
full residual; the pieces are exposed for the divergence-only D_phys used
in NS spatial residual maps (spec Figure 10).

IMPORTANT (spec section 1-2): the residual must be evaluated on the
predicted FINAL sample u_gen ~ x_1, never on an arbitrary FM-interpolated
x_t, because the interpolation path has no reason to satisfy the PDE. The
training code obtains u_gen via CondOTPath.velocity_to_target (the one-step
endpoint estimate) before calling this.
"""

from __future__ import annotations

from typing import Callable

import torch
from torch import Tensor

from physics.operators import Backend, advect, curl_2d, divergence, laplacian

ForcingFn = Callable[[Tensor, Tensor], Tensor]


def _uv(vel: Tensor) -> tuple[Tensor, Tensor]:
    return vel[:, 0], vel[:, 1]


def _time_blend(a_prev: Tensor, a_gen: Tensor, scheme: str) -> Tensor:
    if scheme == "explicit":
        return a_prev
    if scheme == "implicit":
        return a_gen
    if scheme == "midpoint":
        return 0.5 * (a_prev + a_gen)
    raise ValueError(f"time_scheme must be explicit|implicit|midpoint, got '{scheme}'")


def incompressibility_field(vel: Tensor, dx: float, backend: Backend) -> Tensor:
    u, v = _uv(vel)
    return divergence(u, v, dx, backend)


def transport_residual_field(
    vel_prev: Tensor,
    vel_gen: Tensor,
    dt: float,
    dx: float,
    nu: float,
    backend: Backend = "spectral",
    time_scheme: str = "midpoint",
    forcing_fn: ForcingFn | None = None,
) -> Tensor:
    """Vorticity-transport residual field for the update vel_prev -> vel_gen."""
    u_p, v_p = _uv(vel_prev)
    u_g, v_g = _uv(vel_gen)
    w_p = curl_2d(u_p, v_p, dx, backend)
    w_g = curl_2d(u_g, v_g, dx, backend)

    u_s = _time_blend(u_p, u_g, time_scheme)
    v_s = _time_blend(v_p, v_g, time_scheme)
    w_s = _time_blend(w_p, w_g, time_scheme)

    res = (w_g - w_p) / dt + advect(u_s, v_s, w_s, dx, backend) - nu * laplacian(w_s, dx, backend)
    if forcing_fn is not None:
        h, w = res.shape[-2], res.shape[-1]
        yy, xx = torch.meshgrid(
            torch.linspace(0, 2 * torch.pi, h, device=res.device),
            torch.linspace(0, 2 * torch.pi, w, device=res.device),
            indexing="ij",
        )
        res = res - forcing_fn(xx, yy)
    return res


def kolmogorov_forcing(k: int = 4, amplitude: float = 1.0) -> ForcingFn:
    """Vorticity forcing -amplitude*k*cos(k*y) for forced (Kolmogorov) regimes."""
    def _f(xx: Tensor, yy: Tensor) -> Tensor:
        return -amplitude * k * torch.cos(k * yy)

    return _f
