"""Fast, CPU-only, no-download end-to-end verification.

Numbered plain-assert checks, each isolated so one failure does not hide the
rest. Exercises: the CondOT path + endpoint estimate, the NFE-counting
solver (against analytic integration), physics operators/residual, the FM /
physics / conflict-free losses, the UNet, data generation + pooled dataset,
one training epoch in each of the three modes with resume, and the
NFE/OOD/rollout evaluation.

    python smoke_test.py            # ~20-40 s
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from datasets.dataset import PooledPairDataset, RegimeData, compute_stats
from datasets.generate import generate_trajectories, regime_defaults
from datasets.ood import nu_to_re, ood_regime, re_to_nu
from evaluation.evaluate import breaking_point, evaluate_regime, rollout
from flow.path import CondOTPath
from flow.solver import sample as ode_sample
from models.registry import build_model
from physics.operators import divergence, vorticity_to_velocity
from physics.residual import transport_residual_field
from training.losses import conflict_free_combine, fm_loss, physics_loss
from training.trainer import FMTrainer

SMOKE = Path("outputs/smoke_tmp")
RES = 16
DX = 2 * np.pi / RES


class _R:
    def __init__(self):
        self.p = self.f = 0
        self.fails = []

    def run(self, fn, name):
        try:
            fn()
            self.p += 1
            print(f"  [PASS] {name}")
        except Exception as e:  # noqa: BLE001
            self.f += 1
            self.fails.append(f"{name}: {type(e).__name__}: {e}")
            print(f"  [FAIL] {name}: {type(e).__name__}: {e}")

    def summary(self):
        print(f"\n{self.p}/{self.p + self.f} checks passed.")
        for x in self.fails:
            print("  -", x)
        return self.f == 0


def check_path(r: _R):
    def _endpoint():
        path = CondOTPath()
        x0, x1 = torch.randn(4, 2, RES, RES), torch.randn(4, 2, RES, RES)
        t = torch.rand(4)
        s = path.sample(x0, x1, t)
        # x1_hat with the true velocity (x1-x0) must recover x1 exactly.
        x1_hat = path.velocity_to_target(s.dx_t, s.x_t, t)
        assert torch.allclose(x1_hat, x1, atol=1e-5), (x1_hat - x1).abs().max().item()

    r.run(_endpoint, "path: velocity_to_target recovers x1 from the true velocity")


def check_solver(r: _R):
    def _nfe_counts():
        v = lambda x, t: torch.ones_like(x)  # noqa: E731
        _, nfe_e = ode_sample(v, torch.zeros(2, 3), "euler", 4)
        _, nfe_r = ode_sample(v, torch.zeros(2, 3), "rk4", 4)
        _, nfe_m = ode_sample(v, torch.zeros(2, 3), "midpoint", 4)
        assert (nfe_e, nfe_m, nfe_r) == (4, 8, 16), (nfe_e, nfe_m, nfe_r)

    def _constant_field():
        c = 2.5
        v = lambda x, t: torch.full_like(x, c)  # noqa: E731
        x1, _ = ode_sample(v, torch.zeros(2, 3), "euler", 8)
        assert torch.allclose(x1, torch.full_like(x1, c), atol=1e-5)  # integral of const over [0,1]

    r.run(_nfe_counts, "solver: NFE = K / 2K / 4K for euler / midpoint / rk4")
    r.run(_constant_field, "solver: integrates a constant field to x0 + c")


def check_physics(r: _R):
    def _div_free():
        w = torch.randn(2, RES, RES)
        u, v = vorticity_to_velocity(w, DX)
        d = divergence(u, v, DX, "spectral")
        assert d.abs().max().item() < 1e-3

    def _residual_finite():
        prev, gen = torch.randn(2, 2, RES, RES), torch.randn(2, 2, RES, RES)
        res = transport_residual_field(prev, gen, 0.01, DX, 1e-3, "spectral")
        assert res.shape == (2, RES, RES) and torch.isfinite(res).all()

    r.run(_div_free, "physics: velocity from vorticity is divergence-free")
    r.run(_residual_finite, "physics: transport residual finite and shaped")


def check_losses(r: _R):
    def _fm():
        assert torch.isfinite(fm_loss(torch.randn(3, 2, RES, RES), torch.randn(3, 2, RES, RES)))

    def _phys():
        b = 3
        gen = torch.randn(b, 2, RES, RES, requires_grad=True)
        prev, tgt = torch.randn(b, 2, RES, RES), torch.randn(b, 2, RES, RES)
        nu = torch.full((b, 1, 1), 1e-3)
        tw = torch.rand(b)
        out = physics_loss(gen, prev, tgt, 0.01, DX, nu, "spectral", time_weight=tw)
        assert torch.isfinite(out["total"])
        out["total"].backward()
        assert gen.grad is not None and torch.isfinite(gen.grad).all()


    def _conflict_free():
        p = [torch.nn.Parameter(torch.randn(5))]
        la = (p[0] ** 2).sum()
        lb = ((p[0] - 1) ** 2).sum()
        ga = torch.autograd.grad(la, p, retain_graph=True)
        gb = torch.autograd.grad(lb, p)
        combined, cos = conflict_free_combine(list(ga), list(gb))
        assert len(combined) == 1 and combined[0].shape == (5,) and -1.0 <= cos <= 1.0
        # ConFIG guarantees joint descent: the update has positive dot with both gradients.
        gu = combined[0]
        assert (gu * ga[0]).sum() > 0 and (gu * gb[0]).sum() > 0

    r.run(_fm, "losses: fm_loss finite")
    r.run(_phys, "losses: physics_loss finite + gradient to the field")
    r.run(_conflict_free, "losses: conflict-free combine returns grads + cos in [-1,1]")


def check_model(r: _R):
    def _forward():
        m = build_model("unet", channels=2, cond_channels=2, width=8, cond_dim=16)
        x = torch.randn(2, 2, RES, RES, requires_grad=True)
        out = m(x, torch.rand(2), torch.randn(2, 2, RES, RES), torch.full((2,), 200.0))
        assert out.shape == (2, 2, RES, RES) and torch.isfinite(out).all()
        out.sum().backward()
        assert x.grad is not None and torch.isfinite(x.grad).all()

    r.run(_forward, "model: UNet velocity field shape + gradient flow")


def _tiny_dataset():
    regime = regime_defaults({"resolution": RES, "traj_len": 8, "warmup": 5, "nu": re_to_nu(200.0)})
    path = generate_trajectories(regime, "train", 2, 0, SMOKE / "data/train.npz")
    raw = [RegimeData.raw_velocity_from_file(path, regime, n_traj=2)]
    stats = compute_stats(raw)
    rd = RegimeData.from_file(path, regime, stats[0], stats[1], n_traj=2)
    return rd, stats


def check_data(r: _R):
    def _pipeline():
        rd, _ = _tiny_dataset()
        assert rd.velocity.shape[1:] == (8, 2, RES, RES)
        ds = PooledPairDataset([rd])
        s = ds[0]
        assert s["cond"].shape == (2, RES, RES) and s["target"].shape == (2, RES, RES)
        assert float(s["re"]) > 0 and float(s["nu"]) > 0

    r.run(_pipeline, "data: solver -> RegimeData -> pooled (prev,next,re,nu) pairs")


def check_training_eval(r: _R):
    rd, stats = _tiny_dataset()
    ds = PooledPairDataset([rd])
    loader = DataLoader(ds, batch_size=4, shuffle=True)

    def _mode(mode):
        run_dir = SMOKE / f"run_{mode}"
        model = build_model("unet", channels=2, cond_channels=2, width=8, cond_dim=16)
        tr = FMTrainer(model, loader, loader, ds, torch.device("cpu"), run_dir, mode=mode,
                       epochs=1, use_amp=False, conflict_every=1)
        tr.fit()
        assert (run_dir / "latest.pt").exists() and (run_dir / "metrics.csv").exists()
        tr2 = FMTrainer(model, loader, loader, ds, torch.device("cpu"), run_dir, mode=mode, epochs=1, use_amp=False)
        tr2._resume()
        assert tr2.start_epoch == 2

    def _evaluation():
        model = build_model("unet", channels=2, cond_channels=2, width=8, cond_dim=16)
        res = evaluate_regime(model, rd, [2, 4], "euler", torch.device("cpu"), n_samples=6, seed=0)
        assert 2 in res and np.isfinite(res[2]["rel_l2"]) and res[4]["nfe"] == 4
        roll = rollout(model, rd, horizon=4, nfe=2, method="euler", device=torch.device("cpu"), n_traj=2)
        assert len(roll["rel_l2"]) >= 1 and roll["t_fail"] >= 1
        bp = breaking_point([0.0, 0.5, 1.0], [0.1, 0.2, 0.6], 0.3)
        assert 0.5 <= bp <= 1.0

    def _ood_regime():
        base = regime_defaults({"resolution": RES, "nu": re_to_nu(500.0)})
        og = ood_regime("param", 1.0, base, re_max=500.0)
        assert nu_to_re(og["nu"]) > 500.0  # param OOD pushes Re beyond the train max

    for mode in ("fm", "rfm", "pbfm"):
        r.run(lambda mode=mode: _mode(mode), f"training: one epoch in '{mode}' mode + resume")
    r.run(_evaluation, "eval: NFE sweep + rollout + breaking point")
    r.run(_ood_regime, "eval: OOD param regime extrapolates Re beyond train")


def main():
    r = _R()
    print("Flow path");           check_path(r)
    print("ODE solver + NFE");    check_solver(r)
    print("Physics");             check_physics(r)
    print("Losses");              check_losses(r)
    print("Model");               check_model(r)
    print("Data");                check_data(r)
    print("Training + eval");     check_training_eval(r)
    shutil.rmtree(SMOKE, ignore_errors=True)
    sys.exit(0 if r.summary() else 1)


if __name__ == "__main__":
    main()
