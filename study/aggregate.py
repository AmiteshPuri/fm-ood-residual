r"""Cross-seed aggregation into tidy tables. Numbers, not conclusions.

Scans outputs/*/eval.json and emits:
  records.csv : one row per (run, measurement) in long form.
  summary.csv : grouped over seeds -> mean, std, bootstrap 95% CI, n.

Measurements covered: NFE-scaling curves (rel_l2 / residual / mmd vs nfe),
per-category OOD breaking points, per-(category, delta) OOD metrics, and
rollout T_fail. The paper's contrasts (e.g. RFM vs FM, RFM vs PBFM) are
left to analysis.ipynb, which reads these tables; nothing here labels a
result 'significant'.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from utils.io import load_json
from utils.logging_utils import get_logger

logger = get_logger("aggregate")


def collect_records(out_dir: str | Path) -> list[dict]:
    out_dir = Path(out_dir)
    records: list[dict] = []
    for ev_path in sorted(out_dir.glob("*/eval.json")):
        ev = load_json(ev_path)
        base = {"model_mode": ev.get("model_mode"), "lambda_phys": ev.get("lambda_phys"), "seed": ev.get("seed")}

        for nfe_key, m in ev.get("nfe_scaling", {}).items():
            for metric in ("rel_l2", "residual", "mmd", "swd", "divergence"):
                records.append({**base, "kind": "nfe", "category": None, "nfe": int(m["nfe"]),
                                "delta": None, "metric": metric, "value": m[metric]})

        roll = ev.get("rollout_in_dist", {})
        if "t_fail" in roll:
            records.append({**base, "kind": "t_fail", "category": "in_dist", "nfe": None,
                            "delta": None, "metric": "t_fail", "value": roll["t_fail"]})

        for cat, cat_res in ev.get("ood", {}).items():
            records.append({**base, "kind": "ood_breaking", "category": cat, "nfe": None,
                            "delta": None, "metric": "rel_l2", "value": cat_res.get("breaking_point_rel_l2")})
            for delta, dres in cat_res.get("per_delta", {}).items():
                for metric in ("rel_l2", "residual", "mmd", "swd", "divergence"):
                    records.append({**base, "kind": "ood_delta", "category": cat, "nfe": None,
                                    "delta": float(delta), "metric": metric, "value": dres["metrics"][metric]})
                records.append({**base, "kind": "ood_delta", "category": cat, "nfe": None,
                                "delta": float(delta), "metric": "t_fail", "value": dres["rollout"]["t_fail"]})
    return records


def _ci(vals: np.ndarray, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    if vals.size < 3:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = rng.choice(vals, size=(n_boot, vals.size), replace=True).mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def summarize(records: list[dict]) -> list[dict]:
    group_cols = ["model_mode", "lambda_phys", "kind", "category", "nfe", "delta", "metric"]
    groups: dict[tuple, list[float]] = {}
    for r in records:
        if r["value"] is None:
            continue
        key = tuple(r[c] for c in group_cols)
        groups.setdefault(key, []).append(float(r["value"]))
    rows = []
    for key, vals in groups.items():
        arr = np.asarray(vals, dtype=float)
        lo, hi = _ci(arr)
        rows.append({**dict(zip(group_cols, key)), "mean": float(arr.mean()), "std": float(arr.std()),
                     "n": int(arr.size), "ci_low": lo, "ci_high": hi})
    return rows


def _write(rows: list[dict], path: Path) -> None:
    if not rows:
        logger.warning(f"no rows for {path}")
        return
    fields = list({k for r in rows for k in r})
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    logger.info(f"wrote {path} ({len(rows)} rows)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="outputs")
    a = ap.parse_args()
    recs = collect_records(a.out_dir)
    _write(recs, Path(a.out_dir) / "records.csv")
    _write(summarize(recs), Path(a.out_dir) / "summary.csv")


if __name__ == "__main__":
    main()
