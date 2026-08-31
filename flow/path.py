r"""Conditional-OT Flow Matching probability path.

Reimplemented in the style of facebookresearch/flow_matching's
`CondOTProbPath` (that repo is CC-BY-NC, so the interface/idea is adapted
and the code is original). Conditional-OT affine path:

    x_t = (1 - t) x_0 + t x_1,        dx_t = x_1 - x_0

so the FM regression target is the constant velocity (x_1 - x_0), and the
training loss is MSE( v_theta(x_t, t, c), x_1 - x_0 ).

`velocity_to_target` returns the one-step endpoint estimate

    x_1_hat = x_t + (1 - t) v_theta(x_t, t, c),

which is exactly the predicted FINAL sample the physics residual must be
evaluated on (spec sections 1-2: never evaluate the residual on an
arbitrary interpolated x_t). Uses the FM time symbol t in [0,1]; the
physical PDE time step dt is a separate, dataset-level quantity.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass
class PathSample:
    x_0: Tensor
    x_1: Tensor
    t: Tensor
    x_t: Tensor
    dx_t: Tensor


def _expand(t: Tensor, like: Tensor) -> Tensor:
    """Reshape a (B,) time vector to broadcast against a (B, ...) tensor."""
    return t.view(-1, *([1] * (like.ndim - 1)))


class CondOTPath:
    """Conditional optimal-transport (linear) flow-matching path."""

    def sample(self, x_0: Tensor, x_1: Tensor, t: Tensor) -> PathSample:
        """x_t = (1-t) x_0 + t x_1 ; dx_t = x_1 - x_0. t has shape (B,)."""
        assert t.ndim == 1 and t.shape[0] == x_0.shape[0] == x_1.shape[0]
        te = _expand(t, x_1)
        x_t = (1 - te) * x_0 + te * x_1
        dx_t = x_1 - x_0
        return PathSample(x_0=x_0, x_1=x_1, t=t, x_t=x_t, dx_t=dx_t)

    @staticmethod
    def velocity_to_target(velocity: Tensor, x_t: Tensor, t: Tensor) -> Tensor:
        """Predicted endpoint x_1_hat = x_t + (1 - t) * velocity (CondOT)."""
        te = _expand(t, x_t)
        return x_t + (1 - te) * velocity
