r"""Single-run orchestrator: generate -> train one model -> evaluate across
NFE and OOD severity. One invocation = one point in the study design space
(model in {fm, rfm, pbfm}, lambda, seed), selected by config overrides. The
sweep runner calls this per grid point; conclusions are drawn later, in
analysis.ipynb, from the saved eval.json files -- not here.

    python run.py --override model_mode=rfm lambda_phys=0.1 seed=0 run_name=rfm_s0
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from datasets.dataset import PooledPairDataset, RegimeData, compute_stats
from datasets.generate import generate_trajectories, regime_defaults
from datasets.ood import ood_regime, re_to_nu
from evaluation.evaluate import breaking_point, evaluate_regime, rollout
from models.registry import build_model
from training.trainer import FMTrainer
from utils.config import load_config, to_container
from utils.device import get_device
from utils.io import save_json
from utils.logging_utils import get_logger
from utils.seed import seed_everything

logger = get_logger("run")


def _sig(regime: dict) -> str:
    keys = ("resolution", "dx", "dt", "nu", "forcing_k", "forcing_amp", "ic_k_peak", "warmup", "traj_len")
    return hashlib.sha1(json.dumps({k: regime.get(k) for k in keys}, sort_keys=True).encode()).hexdigest()[:10]


def _base_regime(cfg, nu: float) -> dict:
    d = cfg.data
    res = int(d.resolution)
    return regime_defaults({
        "resolution": res, "dx": 2 * 3.141592653589793 / res, "dt": float(d.dt), "nu": nu,
        "forcing_k": int(d.forcing_k), "forcing_amp": float(d.forcing_amp), "ic_k_peak": float(d.ic_k_peak),
        "warmup": int(d.warmup), "traj_len": int(d.traj_len),
    })


def _build_regime_data(cfg, data_dir, re: float, split: str, n_traj: int, seed: int, stats):
    regime = _base_regime(cfg, re_to_nu(re))
    path = generate_trajectories(regime, split, n_traj, seed, data_dir / f"{split}_{_sig(regime)}.npz")
    return RegimeData.from_file(path, regime, stats[0], stats[1], n_traj=n_traj), regime, path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--override", nargs="*", default=[])
    args = ap.parse_args()

    cfg = load_config(args.config, args.override)
    seed_everything(int(cfg.seed))
    device = get_device(str(cfg.get("device", "auto")))
    run_dir = Path(cfg.out_dir) / cfg.run_name
    data_dir = Path(cfg.data_dir)
    logger.info(f"run={cfg.run_name} mode={cfg.model_mode} lambda={cfg.lambda_phys} seed={cfg.seed} dev={device}")

    re_train = [float(r) for r in cfg.data.re_train]
    n_tr, n_va = int(cfg.data.n_traj_train), int(cfg.data.n_traj_val)

    # -- generate train data across Re, compute pooled stats ----------------
    train_paths = []
    for re in re_train:
        regime = _base_regime(cfg, re_to_nu(re))
        p = generate_trajectories(regime, "train", n_tr, int(cfg.seed), data_dir / f"train_{_sig(regime)}.npz")
        train_paths.append((p, regime))
    raw = [RegimeData.raw_velocity_from_file(p, reg, n_traj=n_tr) for p, reg in train_paths]
    stats = compute_stats(raw)

    train_regimes = [RegimeData.from_file(p, reg, stats[0], stats[1], n_traj=n_tr) for p, reg in train_paths]
    val_regimes = [_build_regime_data(cfg, data_dir, re, "val", n_va, int(cfg.seed), stats)[0] for re in re_train]
    train_ds = PooledPairDataset(train_regimes)
    val_ds = PooledPairDataset(val_regimes)

    bs, nw = int(cfg.train.batch_size), int(cfg.train.get("num_workers", 0))
    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, num_workers=nw)
    val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False, num_workers=nw)

    # -- model + train ------------------------------------------------------
    model = build_model(cfg.model.name, channels=2, cond_channels=2,
                        width=int(cfg.model.width), cond_dim=int(cfg.model.cond_dim))
    trainer = FMTrainer(
        model, train_loader, val_loader, train_ds, device, run_dir,
        mode=str(cfg.model_mode), lambda_phys=float(cfg.lambda_phys), alpha_div=float(cfg.alpha_div),
        time_scheme=str(cfg.time_scheme), epochs=int(cfg.train.epochs), lr=float(cfg.train.lr),
        weight_decay=float(cfg.train.weight_decay), grad_clip=float(cfg.train.grad_clip),
        use_amp=bool(cfg.train.use_amp), conflict_every=int(cfg.train.conflict_every),
        unroll_steps=int(cfg.get("unroll_steps", 3)), metadata=to_container(cfg),
    )
    trainer.fit()

    # -- evaluation: NFE scaling (in-dist) + OOD severity x NFE -------------
    model = trainer.ema  # evaluate with the EMA weights (the PBFM repo samples with EMA)
    model.eval()
    s = cfg.sample
    nfe_list = [int(x) for x in s.nfe_list]
    base_re_eval = float(cfg.data.base_re_eval)
    in_dist, base_regime, _ = _build_regime_data(cfg, data_dir, base_re_eval, "val", int(cfg.ood.n_traj), int(cfg.seed), stats)

    results: dict = {"run_name": str(cfg.run_name), "model_mode": str(cfg.model_mode),
                     "lambda_phys": float(cfg.lambda_phys), "seed": int(cfg.seed)}
    results["nfe_scaling"] = evaluate_regime(model, in_dist, nfe_list, str(s.method), device, int(s.n_samples), int(cfg.seed))
    results["rollout_in_dist"] = rollout(model, in_dist, int(s.rollout_horizon), int(s.eval_nfe), str(s.method),
                                         device, int(s.rollout_n_traj), int(cfg.seed), float(s.threshold))

    ood_results: dict = {}
    deltas = [float(d) for d in cfg.ood.deltas]
    for cat in cfg.ood.categories:
        per_delta = {}
        rel_curve = []
        for delta in deltas:
            reg = ood_regime(str(cat), delta, base_regime, re_max=max(re_train))
            reg = regime_defaults(reg)
            path = generate_trajectories(reg, "ood", int(cfg.ood.n_traj), int(cfg.seed), data_dir / f"ood_{cat}_{_sig(reg)}.npz")
            rd = RegimeData.from_file(path, reg, stats[0], stats[1], n_traj=int(cfg.ood.n_traj))
            metrics = evaluate_regime(model, rd, [int(s.eval_nfe)], str(s.method), device, int(s.n_samples), int(cfg.seed))[int(s.eval_nfe)]
            roll = rollout(model, rd, int(s.rollout_horizon), int(s.eval_nfe), str(s.method), device,
                           int(cfg.ood.n_traj), int(cfg.seed), float(s.threshold))
            per_delta[str(delta)] = {"metrics": metrics, "rollout": roll}
            rel_curve.append(metrics["rel_l2"])
        bp = breaking_point(deltas, rel_curve, float(cfg.ood.m_crit_rel_l2))
        ood_results[str(cat)] = {"deltas": deltas, "per_delta": per_delta, "breaking_point_rel_l2": bp}
        logger.info(f"[OOD {cat}] rel_l2(delta)={['%.3f' % r for r in rel_curve]} breaking_point={bp:.3f}")
    results["ood"] = ood_results

    save_json(results, run_dir / "eval.json")
    logger.info(f"wrote {run_dir / 'eval.json'}")


if __name__ == "__main__":
    main()
