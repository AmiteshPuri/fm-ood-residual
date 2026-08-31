r"""Flow-Matching and physics-residual losses, plus the gradient machinery
for the three models.

  Model A (FM)   : L = L_FM
  Model B (RFM)  : L = L_FM + lambda * L_phys        (simple weighting)
  Model C (PBFM) : ConFIG conflict-free update of grad(L_FM), grad(L_phys)
                   (Liu et al. 2025), plus unrolling and t^p weighting.

Physics residual: the full vorticity-transport PDE residual (plus incompressibility)
on the PREDICTED FINAL sample x1_hat (never an interpolated x_t), weighted linearly
by t. This is the dynamical constraint appropriate to a next-step operator -- the
analogue of the paper's Darcy full-PDE residual, not the snapshot divergence-only
case. cos(theta) between the FM and physics gradients is tracked as a diagnostic.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

from physics.operators import Backend, curl_2d
from physics.residual import ForcingFn, incompressibility_field, transport_residual_field


def fm_loss(v_pred: Tensor, dx_target: Tensor) -> Tensor:
    """Conditional flow-matching regression: MSE(v_theta, x_1 - x_0)."""
    return F.mse_loss(v_pred, dx_target)


def _rms(field: Tensor) -> Tensor:
    return torch.sqrt((field**2).mean(dim=(-2, -1)) + 1e-12).view(-1, 1, 1)


def physics_loss(
    x1_hat_phys: Tensor,
    cond_phys: Tensor,
    target_phys: Tensor,
    dt: float,
    dx: float,
    nu: Tensor,
    backend: Backend,
    time_scheme: str = "midpoint",
    alpha: float = 1.0,
    forcing_fn: ForcingFn | None = None,
    time_weight: Tensor | None = None,
) -> dict[str, Tensor]:
    """Vorticity-transport PDE residual + incompressibility, on the predicted endpoint.

    This is the full dynamical residual for the next-step operator (the analogue of
    the paper's Darcy full-PDE residual), not the snapshot divergence-only case. Both
    terms are normalised by an externally fixed GT scale so lambda is comparable across
    the Reynolds range, and weighted linearly by t (PBFM Algorithm 1). Returns
    'residual' (transport), 'divergence', and 'total' = residual + alpha*divergence.

    Args:
        x1_hat_phys: predicted endpoint u(t+dt), PHYSICAL units (B, 2, H, W).
        cond_phys: conditioning field u(t), PHYSICAL units (provides the tendency).
        target_phys: GT u(t+dt), PHYSICAL units -- used only for the no-grad scales.
        nu: per-sample viscosity, shape (B, 1, 1).
        time_weight: per-sample weight (B,), PBFM's linear t; None = uniform.
    """
    with torch.no_grad():
        w_prev = curl_2d(cond_phys[:, 0], cond_phys[:, 1], dx, backend)
        w_next = curl_2d(target_phys[:, 0], target_phys[:, 1], dx, backend)
        s_res = _rms((w_next - w_prev) / dt).clamp(min=1e-6)
        s_div = _rms(w_next).clamp(min=1e-6)

    tw = time_weight.view(-1, 1, 1) if time_weight is not None else 1.0
    res = transport_residual_field(cond_phys, x1_hat_phys, dt, dx, nu, backend, time_scheme, forcing_fn)
    div = incompressibility_field(x1_hat_phys, dx, backend)
    # Each residual is normalised by its GT scale so lambda is comparable across Reynolds,
    # with linear-t weighting on the squared residual (mean(t * R^2)).
    res_loss = (tw * (res / s_res) ** 2).mean()
    div_loss = (tw * (div / s_div) ** 2).mean()
    return {"residual": res_loss, "divergence": div_loss, "total": res_loss + alpha * div_loss}


# ---- gradient-conflict machinery (Models C, and cos-theta logging) ----------

def _flatten(grads: list[Tensor]) -> Tensor:
    return torch.cat([g.reshape(-1) for g in grads])


def cosine_conflict(grads_a: list[Tensor], grads_b: list[Tensor]) -> float:
    fa, fb = _flatten(grads_a), _flatten(grads_b)
    denom = (fa.norm() * fb.norm()).clamp(min=1e-12)
    return float((fa @ fb) / denom)


def conflict_free_combine(grads_fm: list[Tensor], grads_phys: list[Tensor]) -> tuple[list[Tensor], float]:
    """ConFIG conflict-free update (Liu et al. 2025; PBFM Eq. 3-4).

    This is the update PBFM actually uses, not PCGrad. With the orthogonality
    operator O(a, b) = b - (a.b / |a|^2) a (the part of b orthogonal to a) and
    U(g) = g / |g|:

        g_v      = U( U(O(g_FM, g_R)) + U(O(g_R, g_FM)) )
        g_update = ( g_FM . g_v + g_R . g_v ) * g_v

    g_v is the unit direction that bisects the two gradients' orthogonal
    complements; the scalar rescales it by the summed projections. This
    guarantees joint descent, g_update . g_FM > 0 and g_update . g_R > 0, with
    NO manual loss weighting (that is the point of ConFIG, so lambda is unused
    here). Returns (combined_grads, cos_theta); cos is reported for diagnostics.
    """
    eps = 1e-12
    g_fm, g_r = _flatten(grads_fm), _flatten(grads_phys)
    cos = float((g_fm @ g_r) / (g_fm.norm() * g_r.norm()).clamp(min=eps))

    def orth(a: Tensor, b: Tensor) -> Tensor:  # component of b orthogonal to a
        return b - ((a @ b) / (a @ a).clamp(min=eps)) * a

    def unit(v: Tensor) -> Tensor:
        return v / v.norm().clamp(min=eps)

    g_v = unit(unit(orth(g_fm, g_r)) + unit(orth(g_r, g_fm)))
    g_update = ((g_fm @ g_v) + (g_r @ g_v)) * g_v

    combined, offset = [], 0
    for g in grads_fm:
        n = g.numel()
        combined.append(g_update[offset : offset + n].view_as(g))
        offset += n
    return combined, cos
