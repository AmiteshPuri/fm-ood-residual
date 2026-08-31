r"""Cartesian sweep runner: one subprocess per grid point, resume-aware.

`seed` is an ordinary grid axis (the study reports CIs over seeds). A grid
point whose eval.json already exists is skipped, so an interrupted sweep is
recovered by re-running the same command.

    python -m study.sweep --sweep configs/sweeps/models.yaml
    python -m study.sweep --sweep configs/sweeps/lambda.yaml --dry_run
"""

from __future__ import annotations

import argparse
import itertools
import subprocess
import sys
from pathlib import Path

from omegaconf import OmegaConf

from utils.logging_utils import get_logger

logger = get_logger("sweep")


def _san(x) -> str:
    return str(x).replace(".", "p").replace("-", "m").replace("/", "_")


def run_sweep(sweep_path: str, dry_run: bool = False) -> None:
    sw = OmegaConf.load(sweep_path)
    base = str(sw.base_config)
    grid = OmegaConf.to_container(sw.grid, resolve=True)
    fixed = OmegaConf.to_container(sw.fixed, resolve=True) if "fixed" in sw else {}
    out_dir = str(sw.get("out_dir", "outputs"))
    name_keys = list(sw.get("run_name_keys", list(grid.keys())))
    axes = list(grid.keys())
    combos = list(itertools.product(*[grid[a] for a in axes]))
    logger.info(f"{len(combos)} grid points over {axes}")

    for combo in combos:
        assign = dict(zip(axes, combo))
        overrides = [f"{a}={v}" for a, v in assign.items()] + [f"{k}={v}" for k, v in fixed.items()]
        run_name = "_".join(f"{k.split('.')[-1]}-{_san(assign[k])}" for k in name_keys if k in assign)
        # Pass out_dir through so runs land where the sweep declares (a fixed override wins
        # if the user set one explicitly); previously run.py always used default.yaml's out_dir.
        if not any(o.startswith("out_dir=") for o in overrides):
            overrides.append(f"out_dir={out_dir}")
        overrides.append(f"run_name={run_name}")
        if (Path(out_dir) / run_name / "eval.json").exists():
            logger.info(f"skip (done): {run_name}")
            continue
        cmd = [sys.executable, "run.py", "--config", base, "--override", *overrides]
        if dry_run:
            logger.info("DRY: " + " ".join(cmd))
        else:
            logger.info(f"RUN: {run_name}")
            subprocess.run(cmd, check=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", required=True)
    ap.add_argument("--dry_run", action="store_true")
    a = ap.parse_args()
    run_sweep(a.sweep, a.dry_run)


if __name__ == "__main__":
    main()
