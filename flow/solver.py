r"""ODE samplers with explicit NFE counting.

Sampling integrates dx/dt = v_theta(x, t, c) from t=0 (noise) to t=1. The
spec makes NFE = #{evaluations of v_theta} a first-class metric, so this
module counts velocity evaluations exactly rather than trusting a step
count: Euler(K) -> NFE=K, midpoint(K) -> 2K, RK4(K) -> 4K. An adaptive
'dopri5' method is available when torchdiffeq is installed, with NFE read
from the same counter (it depends on the field's stiffness, which is
itself part of what the study measures).

The velocity function passed in already binds the conditioning c (current
field, Re), so the sampler only sees (x, t).
"""

from __future__ import annotations

from typing import Callable

import torch
from torch import Tensor

VelocityFn = Callable[[Tensor, Tensor], Tensor]  # (x, t_scalar_batch) -> velocity


class _Counter:
    def __init__(self, fn: VelocityFn) -> None:
        self.fn = fn
        self.nfe = 0

    def __call__(self, x: Tensor, t: Tensor) -> Tensor:
        self.nfe += 1
        return self.fn(x, t)


@torch.no_grad()
def sample(
    velocity_fn: VelocityFn,
    x_0: Tensor,
    method: str = "euler",
    n_steps: int = 16,
    return_trajectory: bool = False,
) -> tuple[Tensor, int]:
    """Integrate the flow from x_0 (t=0) to t=1; return (x_1, nfe).

    Args:
        velocity_fn: v(x, t) with conditioning already bound; t is (B,).
        x_0: (B, ...) source noise.
        method: 'euler' | 'midpoint' | 'rk4' | 'dopri5'.
        n_steps: fixed-solver step count (ignored for dopri5).
        return_trajectory: also return the list of states (fixed solvers only).
    """
    B = x_0.shape[0]
    device = x_0.device
    counter = _Counter(velocity_fn)

    if method == "dopri5":
        x_1 = _dopri5(counter, x_0)
        return (x_1, counter.nfe)

    dt = 1.0 / n_steps
    x = x_0
    traj = [x]
    for i in range(n_steps):
        t0 = torch.full((B,), i * dt, device=device)
        if method == "euler":
            x = x + dt * counter(x, t0)
        elif method == "midpoint":
            k1 = counter(x, t0)
            k2 = counter(x + 0.5 * dt * k1, t0 + 0.5 * dt)
            x = x + dt * k2
        elif method == "rk4":
            k1 = counter(x, t0)
            k2 = counter(x + 0.5 * dt * k1, t0 + 0.5 * dt)
            k3 = counter(x + 0.5 * dt * k2, t0 + 0.5 * dt)
            k4 = counter(x + dt * k3, t0 + dt)
            x = x + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        else:
            raise ValueError(f"unknown method '{method}'")
        traj.append(x)
    return (torch.stack(traj), counter.nfe) if return_trajectory else (x, counter.nfe)


def _dopri5(counter: _Counter, x_0: Tensor) -> Tensor:
    try:
        from torchdiffeq import odeint
    except ImportError as exc:  # keep the fixed-step path dependency-free
        raise RuntimeError("dopri5 requires `pip install torchdiffeq`") from exc

    B = x_0.shape[0]

    def ode_func(t: Tensor, x: Tensor) -> Tensor:
        return counter(x, t.expand(B))

    t_grid = torch.tensor([0.0, 1.0], device=x_0.device)
    sol = odeint(ode_func, x_0, t_grid, method="dopri5", atol=1e-5, rtol=1e-5)
    return sol[-1]
