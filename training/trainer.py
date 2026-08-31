r"""Trainer for the three Flow-Matching models (FM / RFM / PBFM).

The model generates u(t+dt) from noise conditioned on (u(t), Re). Per step:

    x1 = target (normalised), x0 ~ N(0, I), s ~ U(0,1)
    x_s = (1-s) x0 + s x1,  target velocity = x1 - x0
    v = v_theta(x_s, s, u(t), Re)
    L_FM = MSE(v, x1 - x0)
    x1_hat = x_s + (1-s) v            # predicted endpoint (never x_s itself)
    L_phys = ||F(x1_hat)||^2 + alpha ||div(x1_hat)||^2   # on the endpoint

  mode 'fm'   : step on L_FM
  mode 'rfm'  : step on L_FM + lambda L_phys
  mode 'pbfm' : conflict-free combination of grad(L_FM), grad(L_phys)

cos(theta) between the two gradients is logged (every conflict_every steps
for fm/rfm; exactly, for free, in pbfm) -- spec Figure 2. Seeds are logged
into metadata; resume is automatic from latest.pt. AMP is used for fm/rfm;
pbfm runs fp32 because its gradient surgery needs unscaled gradients.
"""

from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
from pathlib import Path
from typing import Any

import torch

from flow.path import CondOTPath
from training.checkpointing import load_checkpoint, save_checkpoint
from training.losses import conflict_free_combine, cosine_conflict, fm_loss, physics_loss
from utils.io import append_csv, save_json
from utils.logging_utils import get_logger

logger = get_logger(__name__)

# PBFM uses the ConFIG conflict-free update (Liu et al. 2025). We use the closed-form
# two-gradient version (paper Eq. 3-4) and only borrow the package's flatten/apply
# helpers, because the package's general ConFIG_update goes through torch.linalg.lstsq,
# whose cuSOLVER backend errors on the tall (n_params x 2) matrix for large models.
try:
    from conflictfree.utils import apply_gradient_vector as _apply_gv, get_gradient_vector as _get_gv

    _HAS_CONFLICTFREE = True
except ImportError:
    _HAS_CONFLICTFREE = False


def _config_2grad(g1: "torch.Tensor", g2: "torch.Tensor", eps: float = 1e-12) -> "torch.Tensor":
    """Closed-form ConFIG update for two flat gradient vectors (paper Eq. 3-4).

    O(a,b) = b - (a.b/|a|^2) a (part of b orthogonal to a); U(g)=g/|g|.
    g_v = U(U(O(g1,g2)) + U(O(g2,g1))); returns (g1.g_v + g2.g_v) * g_v. No lstsq.
    """
    orth = lambda a, b: b - (a @ b) / (a @ a).clamp(min=eps) * a  # noqa: E731
    unit = lambda v: v / v.norm().clamp(min=eps)                  # noqa: E731
    gv = unit(unit(orth(g1, g2)) + unit(orth(g2, g1)))
    return ((g1 @ gv) + (g2 @ gv)) * gv


class FMTrainer:
    def __init__(
        self,
        model: torch.nn.Module,
        train_loader,
        val_loader,
        dataset,
        device: torch.device,
        run_dir: str | Path,
        mode: str = "fm",
        lambda_phys: float = 0.1,
        alpha_div: float = 1.0,
        time_scheme: str = "midpoint",
        epochs: int = 50,
        lr: float = 2e-4,
        weight_decay: float = 1e-4,
        grad_clip: float = 1.0,
        use_amp: bool = True,
        conflict_every: int = 50,
        unroll_steps: int = 3,
        metadata: dict | None = None,
    ) -> None:
        assert mode in ("fm", "rfm", "pbfm")
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.dataset = dataset
        self.device = device
        self.run_dir = Path(run_dir)
        self.mode = mode
        self.lambda_phys = lambda_phys
        # PBFM (Baldan et al. 2026) evaluates the residual on an endpoint obtained
        # by unrolling n ODE steps to t=1 (mitigates Jensen's gap) and weights the
        # residual by t^p (p=1). RFM is the naive weighted baseline (Eq. 2), so it
        # keeps the single-step endpoint (n=1) and uniform weighting (power 0).
        self.unroll_steps = max(1, unroll_steps) if mode == "pbfm" else 1
        self.time_power = 1.0 if mode == "pbfm" else 0.0
        self.alpha_div = alpha_div
        self.time_scheme = time_scheme
        self.epochs = epochs
        self.grad_clip = grad_clip
        self.conflict_every = conflict_every
        self.path = CondOTPath()
        self.backend = "spectral" if dataset.periodic else "finite_diff"
        self.forcing_fn = dataset.forcing_fn

        self.optimiser = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimiser, T_max=epochs)
        self.use_amp = use_amp and device.type == "cuda" and mode != "pbfm"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

        # EMA of the weights, used for validation and evaluation (the PBFM repo does
        # the same, decay 0.999). This matters most for PBFM, whose ConFIG updates are
        # noisier than a plain weighted loss.
        self.ema_decay = 0.999
        self.ema = deepcopy(self.model).to(device)
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self._ema_step = 0

        self.start_epoch = 1
        self.best_val = float("inf")
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_csv = self.run_dir / "metrics.csv"
        if metadata is not None:
            save_json(metadata, self.run_dir / "metadata.json")

    def _resume(self) -> None:
        latest = self.run_dir / "latest.pt"
        if latest.exists():
            ckpt = load_checkpoint(latest, self.model, self.optimiser, self.scheduler, self.scaler, self.device)
            if ckpt.get("ema"):
                self.ema.load_state_dict(ckpt["ema"])
            self.start_epoch = int(ckpt["epoch"]) + 1
            self.best_val = float(ckpt.get("best_val", float("inf")))
            logger.info(f"resumed from epoch {ckpt['epoch']}")

    @torch.no_grad()
    def _update_ema(self) -> None:
        self._ema_step += 1
        # Warmup: decay ramps from ~0 to ema_decay so the EMA does not keep a few
        # percent of the random init on short runs (0.999^3700 ~ 0.025 otherwise).
        decay = min(self.ema_decay, (1 + self._ema_step) / (10 + self._ema_step))
        for ep, mp in zip(self.ema.parameters(), self.model.parameters()):
            ep.mul_(decay).add_(mp.detach(), alpha=1 - decay)
        for eb, mb in zip(self.ema.buffers(), self.model.buffers()):
            eb.copy_(mb)

    def _curriculum_n(self, epoch: int) -> int:
        """PBFM unroll curriculum: n grows 1 -> unroll_steps evenly across training
        (the repo increases it every epochs/n_max epochs). 1 for fm/rfm."""
        if self.mode != "pbfm":
            return 1
        stage = max(1, self.epochs // self.unroll_steps)
        return min(self.unroll_steps, (epoch - 1) // stage + 1)

    def _losses(self, batch: dict[str, torch.Tensor], model: torch.nn.Module, n_unroll: int):
        """Return (L_FM, phys_dict) for one batch, using `model` and `n_unroll` unroll steps."""
        cond = batch["cond"].to(self.device)
        target = batch["target"].to(self.device)
        re = batch["re"].to(self.device)
        nu = batch["nu"].to(self.device).view(-1, 1, 1)
        B = cond.shape[0]

        x1 = target
        x0 = torch.randn_like(x1)
        s = torch.rand(B, device=self.device)
        sample = self.path.sample(x0, x1, s)
        with torch.amp.autocast("cuda", enabled=self.use_amp):
            v = model(sample.x_t, s, cond, re)
            l_fm = fm_loss(v, sample.dx_t)

        x1_hat = self._unroll_endpoint(sample.x_t, s, v, cond, re, model, n_unroll)
        time_weight = s ** self.time_power  # (B,) PBFM: t^p = t; else ones

        phys = physics_loss(
            self.dataset.denormalize(x1_hat), self.dataset.denormalize(cond), self.dataset.denormalize(target),
            self.dataset.dt, self.dataset.dx, nu, self.backend, self.time_scheme, self.alpha_div, self.forcing_fn,
            time_weight=time_weight,
        )
        return l_fm, phys

    def _unroll_endpoint(self, x_t, s, v, cond, re, model, n):
        """Predict x1 by integrating the flow from x_t to t=1 over n ODE steps (PBFM
        Algorithm 1). The first step reuses the already-computed FM velocity v; later
        steps re-evaluate `model` at the intermediate state. n=1 is the single-step endpoint."""
        step = (1.0 - s) / n                       # (B,)
        dt = step.view(-1, 1, 1, 1)
        x1_hat = x_t + dt * v
        t_cur = s.clone()
        for _ in range(1, n):
            t_cur = t_cur + step
            with torch.amp.autocast("cuda", enabled=self.use_amp):
                u_i = model(x1_hat, t_cur, cond, re)
            x1_hat = x1_hat + dt * u_i
        return x1_hat

    def _pbfm_step(self, l_fm, l_phys, params) -> float:
        """ConFIG update, matching the PBFM repo: back-prop each loss into .grad,
        read the two gradient vectors, combine them conflict-free, write the result
        back, then step. Falls back to the FM gradient if the residual gradient is NaN.

        Uses the closed-form two-gradient ConFIG (paper Eq. 3-4) rather than the
        conflictfree package's general `ConFIG_update`, because that routes through
        `torch.linalg.lstsq`, whose cuSOLVER backend errors on the tall (n_params x 2)
        matrix for large models. The closed form is identical for two objectives and
        avoids the solver entirely. The package's flatten / apply helpers are still
        used when installed; a pure-torch path is used otherwise."""
        if _HAS_CONFLICTFREE:
            self.optimiser.zero_grad(set_to_none=True)
            l_fm.backward(retain_graph=True)
            g_fm = _get_gv(self.model)
            self.optimiser.zero_grad(set_to_none=True)
            l_phys.backward()
            g_ph = _get_gv(self.model)
            cos = float((g_fm @ g_ph) / (g_fm.norm() * g_ph.norm()).clamp(min=1e-12))
            if torch.isnan(g_ph).any() or torch.isnan(g_fm).any():
                _apply_gv(self.model, g_fm if not torch.isnan(g_fm).any() else torch.zeros_like(g_fm))
            else:
                _apply_gv(self.model, _config_2grad(g_fm, g_ph))
            return cos
        # No package: hand-rolled ConFIG (Eq. 3-4) on per-parameter gradient lists.
        g_fm = torch.autograd.grad(l_fm, params, retain_graph=True)
        g_ph = torch.autograd.grad(l_phys, params)
        combined, cos = conflict_free_combine(list(g_fm), list(g_ph))
        for p, g in zip(params, combined):
            p.grad = g
        return cos

    def train_epoch(self, epoch: int) -> dict[str, float]:
        self.model.train()
        acc: dict[str, float] = defaultdict(float)
        n, n_conf = 0, 0
        params = [p for p in self.model.parameters() if p.requires_grad]
        n_unroll = self._curriculum_n(epoch)

        for step, batch in enumerate(self.train_loader):
            self.optimiser.zero_grad(set_to_none=True)
            l_fm, phys = self._losses(batch, self.model, n_unroll)
            l_phys = phys["total"]

            if self.mode == "pbfm":
                # No gradient clipping: ConFIG's update magnitude is meaningful and the
                # repo applies it directly. Clipping would rescale (and damage) it.
                cos = self._pbfm_step(l_fm, l_phys, params)
                self.optimiser.step()
                acc["train_cos"] += cos
                n_conf += 1
            else:
                total = l_fm if self.mode == "fm" else l_fm + self.lambda_phys * l_phys
                if not torch.isfinite(total):
                    logger.warning(f"non-finite loss (epoch {epoch}); skipping batch")
                    continue
                # cos-theta (Fig 2) must be measured BEFORE the main backward frees
                # the graph; retain_graph keeps it alive for the backward that follows.
                if step % self.conflict_every == 0:
                    g_fm = torch.autograd.grad(l_fm, params, retain_graph=True)
                    g_ph = torch.autograd.grad(l_phys, params, retain_graph=True)
                    acc["train_cos"] += cosine_conflict(list(g_fm), list(g_ph))
                    n_conf += 1
                self.scaler.scale(total).backward()
                self.scaler.unscale_(self.optimiser)
                torch.nn.utils.clip_grad_norm_(params, self.grad_clip)
                self.scaler.step(self.optimiser)
                self.scaler.update()

            self._update_ema()  # after a successful step in either branch
            acc["train_fm"] += float(l_fm.detach())
            acc["train_phys_residual"] += float(phys["residual"].detach())
            acc["train_phys_div"] += float(phys["divergence"].detach())
            n += 1

        out = {k: v / max(1, n) for k, v in acc.items() if k != "train_cos"}
        out["train_cos"] = acc["train_cos"] / max(1, n_conf)
        return out

    @torch.no_grad()
    def validate(self) -> dict[str, float]:
        # Validate (and select best.pt) on the EMA model, as the repo samples with EMA.
        self.ema.eval()
        acc: dict[str, float] = defaultdict(float)
        n = 0
        for batch in self.val_loader:
            l_fm, phys = self._losses(batch, self.ema, self.unroll_steps)
            acc["val_fm"] += float(l_fm)
            acc["val_phys"] += float(phys["total"])
            n += 1
        return {k: v / max(1, n) for k, v in acc.items()}

    def fit(self) -> None:
        self._resume()
        for epoch in range(self.start_epoch, self.epochs + 1):
            tr = self.train_epoch(epoch)
            va = self.validate()
            self.scheduler.step()
            row = {"epoch": epoch, "lr": self.optimiser.param_groups[0]["lr"], **tr, **va}
            append_csv(self.metrics_csv, row, write_header=not self.metrics_csv.exists())
            save_checkpoint(self.run_dir / "latest.pt", self.model, self.optimiser, self.scheduler, self.scaler, epoch, self.best_val, ema=self.ema)
            if va["val_fm"] < self.best_val:
                self.best_val = va["val_fm"]
                save_checkpoint(self.run_dir / "best.pt", self.model, self.optimiser, self.scheduler, self.scaler, epoch, self.best_val, ema=self.ema)
            logger.info(f"epoch {epoch}/{self.epochs} | fm={tr['train_fm']:.4f} phys_r={tr['train_phys_residual']:.3f} "
                        f"cos={tr.get('train_cos', float('nan')):.3f} | val_fm={va['val_fm']:.4f}")
