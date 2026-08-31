r"""Build analysis.ipynb (plotly figures for the study).

Constructed programmatically (plain notebook-v4 JSON, no nbformat needed at
build time) so the notebook is regenerable and reviewable as source. Run:

    python build_notebook.py      # writes analysis.ipynb

The notebook reads outputs/*/eval.json + metrics.csv, builds tidy tables
inline (so it does not require study/aggregate.py to have run first), and
saves every figure to figures/ as both interactive .html and static .png
(the .png needs `kaleido`). It draws no conclusions -- it plots the numbers.
"""

from __future__ import annotations

import json
from pathlib import Path

MD = "markdown"
CODE = "code"


def md(text: str) -> dict:
    return {"cell_type": MD, "metadata": {}, "source": text.splitlines(keepends=True)}


def code(src: str) -> dict:
    return {"cell_type": CODE, "metadata": {}, "execution_count": None, "outputs": [],
            "source": src.strip("\n").splitlines(keepends=True)}


CELLS = [
    md("""# Physics-Residual Flow Matching under OOD shift — analysis

Plots for the study (FM vs RFM vs PBFM across OOD severity and NFE). This notebook
**reports numbers, it does not draw conclusions** — run the sweeps first, then read
the figures. Every figure is saved to `figures/` as interactive `.html` and static
`.png`.

Prerequisite: run at least one sweep, e.g.
`python -m study.sweep --sweep configs/sweeps/models.yaml`.
"""),
    code("""
import json, warnings, subprocess, sys, os, tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

OUT = Path("outputs")
FIG = Path("figures"); FIG.mkdir(exist_ok=True)
COLORS = {"fm": "#4c78a8", "rfm": "#f58518", "pbfm": "#54a24b"}
EVAL_NFE = 16  # keep in sync with configs/default.yaml sample.eval_nfe

# Every figure is written to figures/ as interactive .html (always) and static .png (when
# kaleido works). PNG export goes through kaleido, which launches a headless browser and can
# HANG indefinitely on some Windows / OneDrive setups (no error is raised, the cell just never
# finishes). To get the PNGs without that risk, kaleido is probed ONCE in a short-lived
# subprocess with a hard timeout: if a trivial export returns in time, PNG export is enabled and
# runs fast in-process; if it hangs or errors, the subprocess is killed and only .html is written
# (nothing is lost -- figures still render inline and as HTML). Override by setting EXPORT_PNG
# yourself in this cell before running the rest.
def _kaleido_healthy(timeout=60):
    probe = ("import plotly.graph_objects as go, plotly.io as pio, tempfile, os; "
             "p=os.path.join(tempfile.gettempdir(),'_kaleido_probe.png'); "
             "pio.write_image(go.Figure(), p, format='png'); os.remove(p)")
    try:
        subprocess.run([sys.executable, "-c", probe], timeout=timeout, check=True, capture_output=True)
        return True
    except Exception as e:
        warnings.warn(f"kaleido PNG export disabled ({type(e).__name__}); figures saved as .html only. "
                      f"Install/repair kaleido, or open the .html and export from the plot's camera icon.")
        return False

EXPORT_PNG = _kaleido_healthy()   # auto-detected; set True/False here to override

def save(fig, name):
    fig.write_html(FIG / f"{name}.html")
    if EXPORT_PNG:
        try:
            fig.write_image(FIG / f"{name}.png", scale=2)
        except Exception as e:
            warnings.warn(f"PNG export skipped for {name}: {e}")
    return fig

def load_runs(out=OUT):
    runs = []
    for p in sorted(out.glob("*/eval.json")):
        ev = json.loads(p.read_text())
        ev["_dir"] = p.parent
        runs.append(ev)
    if not runs:
        warnings.warn(f"No eval.json under {out}. Run a sweep first.")
    return runs

def build_records(runs):
    rows = []
    for ev in runs:
        base = dict(model_mode=ev.get("model_mode"), lam=ev.get("lambda_phys"), seed=ev.get("seed"))
        for _, m in ev.get("nfe_scaling", {}).items():
            for metric in ("rel_l2", "residual", "mmd", "swd", "divergence"):
                rows.append({**base, "kind": "nfe", "nfe": m["nfe"], "category": None,
                             "delta": None, "metric": metric, "value": m[metric]})
        for cat, cr in ev.get("ood", {}).items():
            rows.append({**base, "kind": "ood_breaking", "nfe": None, "category": cat,
                         "delta": None, "metric": "rel_l2", "value": cr.get("breaking_point_rel_l2")})
            for d, dr in cr.get("per_delta", {}).items():
                for metric in ("rel_l2", "residual", "mmd", "swd", "divergence"):
                    rows.append({**base, "kind": "ood_delta", "nfe": None, "category": cat,
                                 "delta": float(d), "metric": metric, "value": dr["metrics"][metric]})
    return pd.DataFrame(rows)

# Clean sweeps write to dedicated folders; fall back to outputs/ if they do not exist yet.
OUT_MODELS = Path("outputs_models") if Path("outputs_models").exists() else OUT
OUT_LAMBDA = Path("outputs_lambda") if Path("outputs_lambda").exists() else OUT
MODEL_RUNS = [e for e in load_runs(OUT_MODELS) if e["_dir"].name.startswith("model_mode-")]
LAMBDA_RUNS = [e for e in load_runs(OUT_LAMBDA) if e["_dir"].name.startswith("lambda_phys-")]
df = build_records(MODEL_RUNS)
print(f"{len(MODEL_RUNS)} model runs, {len(LAMBDA_RUNS)} lambda runs, {len(df)} records")
df.head()
"""),
    md("""## How to read these results

> **All numbers below are superseded; retrain everything.** After a diagnostic detour, the physics
> residual is back to the **full vorticity-transport PDE residual** (the right constraint for a
> next-step operator). A divergence-only residual was tried to mirror the PBFM repo's Kolmogorov
> case and reverted: on this next-step task it conflicts with the FM objective (gradient cosine
> around -0.95 vs the paper's -0.07) and collapses PBFM. PBFM keeps the corrected method: the
> official **`conflictfree`** ConFIG update, no gradient clipping, curriculum unrolling, linear-t
> weighting, and EMA evaluation with warmup. Delete `outputs_models/` and `outputs_lambda/`,
> re-run both sweeps, then read the figures.

What to check once retrained:

1. **Does the transport residual help in distribution?** RFM at a tuned lambda should beat FM (the
   earlier ~0.005 optimum was for this residual, so start there and re-sweep).
2. **PBFM vs a well-tuned RFM.** ConFIG gives FM and the residual equal priority; if the optimal
   physics weight is small, a tuned RFM may still win. That is a legitimate result, not a bug.
3. **cos(theta)** (Fig 2) should now be mildly negative, not -0.95; if PBFM's FM loss is stuck high,
   the residual is still over-fighting FM.
4. **OOD transfer.** Watch whether any physics advantage survives Reynolds / IC / forcing /
   resolution shift, or only some of them (Fig 13).
"""),
    md("## Figure 2 — Training dynamics (L_FM, L_phys, gradient conflict cosθ)"),
    code("""
fig = make_subplots(rows=1, cols=3, subplot_titles=["L_FM", "L_phys (residual)", "cos(theta) FM vs phys"])
for ev in MODEL_RUNS:
    mcsv = ev["_dir"] / "metrics.csv"
    if not mcsv.exists():
        continue
    m = pd.read_csv(mcsv)
    mode = ev.get("model_mode", "?")
    c = COLORS.get(mode, "#888")
    fig.add_trace(go.Scatter(x=m.epoch, y=m.get("train_fm"), name=f"{mode}", legendgroup=mode,
                             line=dict(color=c), showlegend=True), row=1, col=1)
    if "train_phys_residual" in m:
        fig.add_trace(go.Scatter(x=m.epoch, y=m.train_phys_residual, legendgroup=mode,
                                 line=dict(color=c), showlegend=False), row=1, col=2)
    if "train_cos" in m:
        fig.add_trace(go.Scatter(x=m.epoch, y=m.train_cos, legendgroup=mode,
                                 line=dict(color=c), showlegend=False), row=1, col=3)
fig.add_hline(y=0, line_dash="dot", line_color="gray", row=1, col=3)
fig.update_layout(title="Training dynamics", height=380, template="plotly_white")
save(fig, "fig2_training_dynamics"); fig.show()
"""),
    md("## Figure 3 — In-distribution quality (relative L2 at fixed NFE, mean ± SEM over seeds)"),
    code("""
sub = df[(df.kind == "nfe") & (df.nfe == EVAL_NFE) & (df.metric == "rel_l2")]
g = sub.groupby("model_mode")["value"].agg(["mean", "std", "count"]).reset_index()
g["sem"] = g["std"] / np.sqrt(g["count"].clip(lower=1))
fig = go.Figure(go.Bar(x=g.model_mode, y=g["mean"], error_y=dict(type="data", array=g["sem"]),
                       marker_color=[COLORS.get(m, "#888") for m in g.model_mode]))
fig.update_layout(title=f"In-distribution relative L2 at NFE={EVAL_NFE}", yaxis_title="relative L2",
                  template="plotly_white", height=380)
save(fig, "fig3_in_distribution_quality"); fig.show()
"""),
    md("## Figure 6 — NFE scaling (quality vs sampling budget)"),
    code("""
fig = make_subplots(rows=1, cols=2, subplot_titles=["relative L2 vs NFE", "PDE residual vs NFE"])
for metric, col in (("rel_l2", 1), ("residual", 2)):
    sub = df[(df.kind == "nfe") & (df.metric == metric)]
    g = sub.groupby(["model_mode", "nfe"])["value"].mean().reset_index()
    for mode in sorted(g.model_mode.unique()):
        gm = g[g.model_mode == mode].sort_values("nfe")
        fig.add_trace(go.Scatter(x=gm.nfe, y=gm.value, name=mode, legendgroup=mode,
                                 line=dict(color=COLORS.get(mode, "#888")),
                                 showlegend=(col == 1)), row=1, col=col)
fig.update_xaxes(type="log", title="NFE")
fig.update_layout(title="NFE scaling", template="plotly_white", height=380)
save(fig, "fig6_nfe_scaling"); fig.show()
"""),
    md("## Figure 8 — Physics–distribution Pareto frontier (residual vs MMD across NFE)"),
    code("""
fig = go.Figure()
for mode in sorted(df.model_mode.dropna().unique()):
    res = df[(df.kind == "nfe") & (df.metric == "residual") & (df.model_mode == mode)].groupby("nfe")["value"].mean()
    mmd = df[(df.kind == "nfe") & (df.metric == "mmd") & (df.model_mode == mode)].groupby("nfe")["value"].mean()
    j = res.index.intersection(mmd.index)
    fig.add_trace(go.Scatter(x=mmd[j], y=res[j], mode="lines+markers+text", name=mode,
                             text=[str(int(k)) for k in j], textposition="top center",
                             line=dict(color=COLORS.get(mode, "#888"))))
fig.update_layout(title="Pareto: PDE residual vs MMD (labels = NFE)", xaxis_title="MMD (D_data)",
                  yaxis_title="PDE residual (D_phys)", template="plotly_white", height=420)
save(fig, "fig8_pareto"); fig.show()
"""),
    md("## Figure 4 — OOD degradation curves (δ → metric, per shift category)"),
    code("""
cats = sorted(df[df.kind == "ood_delta"].category.dropna().unique())
for metric in ("rel_l2", "mmd", "residual"):
    if not cats:
        break
    fig = make_subplots(rows=1, cols=len(cats), subplot_titles=cats)
    for ci, cat in enumerate(cats, start=1):
        sub = df[(df.kind == "ood_delta") & (df.category == cat) & (df.metric == metric)]
        g = sub.groupby(["model_mode", "delta"])["value"].mean().reset_index()
        for mode in sorted(g.model_mode.unique()):
            gm = g[g.model_mode == mode].sort_values("delta")
            fig.add_trace(go.Scatter(x=gm.delta, y=gm.value, name=mode, legendgroup=mode,
                                     line=dict(color=COLORS.get(mode, "#888")),
                                     showlegend=(ci == 1)), row=1, col=ci)
    fig.update_xaxes(title="OOD severity δ")
    fig.update_layout(title=f"OOD degradation — {metric}", template="plotly_white", height=380)
    save(fig, f"fig4_ood_degradation_{metric}"); fig.show()
"""),
    md("## Figure 5 — Robustness heatmap (category × severity), per model"),
    code("""
modes = sorted(df[df.kind == "ood_delta"].model_mode.dropna().unique())
cats = sorted(df[df.kind == "ood_delta"].category.dropna().unique())
if modes and cats:
    fig = make_subplots(rows=1, cols=len(modes), subplot_titles=modes)
    for mi, mode in enumerate(modes, start=1):
        sub = df[(df.kind == "ood_delta") & (df.metric == "rel_l2") & (df.model_mode == mode)]
        piv = sub.groupby(["category", "delta"])["value"].mean().unstack("delta")
        piv = piv.reindex(cats)
        fig.add_trace(go.Heatmap(z=piv.values, x=[str(c) for c in piv.columns], y=piv.index,
                                 coloraxis="coloraxis"), row=1, col=mi)
    fig.update_layout(title="Relative L2 across OOD category × severity", coloraxis=dict(colorscale="Inferno"),
                      template="plotly_white", height=360)
    save(fig, "fig5_robustness_heatmap"); fig.show()
"""),
    md("## Figure 12 — Long-horizon rollout stability (relative L2 vs rollout step)"),
    code("""
fig = go.Figure()
for ev in MODEL_RUNS:
    roll = ev.get("rollout_in_dist")
    mode = ev.get("model_mode", "?")
    if roll:
        fig.add_trace(go.Scatter(x=roll["step"], y=roll["rel_l2"], name=f"{mode} (seed {ev.get('seed')})",
                                 line=dict(color=COLORS.get(mode, "#888")), opacity=0.6))
fig.update_layout(title="In-distribution rollout error accumulation", xaxis_title="rollout step",
                  yaxis_title="relative L2", template="plotly_white", height=400)
save(fig, "fig12_rollout_stability"); fig.show()
"""),
    md("## Figure 9 — λ sensitivity (from the outputs_lambda sweep, if present)"),
    code("""
# The lambda sweep lives in outputs/ (run names lambda_phys-*), not outputs_lambda/,
# so select those; lambda=0 is the FM baseline. Four metrics reveal the stability cliff.
lam_runs = LAMBDA_RUNS
if lam_runs:
    ld = build_records(lam_runs)
    sub = ld[(ld.kind == "nfe") & (ld.nfe == EVAL_NFE) & (ld.metric.isin(["rel_l2", "residual", "mmd", "divergence"]))]
    g = sub.groupby(["lam", "metric"])["value"].agg(["mean", "std", "count"]).reset_index()
    g["sem"] = g["std"] / np.sqrt(g["count"].clip(lower=1))
    fig = make_subplots(rows=2, cols=2, subplot_titles=["relative L2", "PDE residual", "MMD", "divergence"])
    pos = {"rel_l2": (1, 1), "residual": (1, 2), "mmd": (2, 1), "divergence": (2, 2)}
    for metric, (rr, cc) in pos.items():
        gm = g[g.metric == metric].sort_values("lam")
        fig.add_trace(go.Scatter(x=gm.lam.clip(lower=1e-5), y=gm["mean"],
                                 error_y=dict(type="data", array=gm["sem"]), mode="lines+markers",
                                 line=dict(color="#f58518"), showlegend=False), row=rr, col=cc)
    fig.update_xaxes(type="log", title="λ (log scale; leftmost point = FM baseline, λ→0)")
    fig.update_layout(title="Fig 9 — λ sensitivity: every metric improves for λ≤0.01, then a cliff at λ≥0.1",
                      template="plotly_white", height=640)
    save(fig, "fig9_lambda_sensitivity"); fig.show()
else:
    print("No lambda_phys-* runs in outputs/. Run: python -m study.sweep --sweep configs/sweeps/lambda.yaml")
"""),
    md("""## Figure 13 — OOD robustness is shift-dependent (degradation ratio)

Cell = `relL2(δ=1) / relL2(δ=0)`, a **within-run** ratio, so it is robust to the fact that
some runs used different ODE solvers. A high ratio means that shift erodes accuracy fast."""),
    code("""
model_runs = MODEL_RUNS
modes, cats = ["fm", "rfm", "pbfm"], ["param", "ic", "forcing", "resolution"]
Z = np.full((len(modes), len(cats)), np.nan)
for mi, m in enumerate(modes):
    es = [e for e in model_runs if e["model_mode"] == m]
    for ci, cat in enumerate(cats):
        ratios = []
        for e in es:
            pd_ = e["ood"][cat]["per_delta"]
            r0, r1 = pd_["0.0"]["metrics"]["rel_l2"], pd_["1.0"]["metrics"]["rel_l2"]
            if r0 > 0:
                ratios.append(r1 / r0)
        if ratios:
            Z[mi, ci] = np.mean(ratios)
fig = go.Figure(go.Heatmap(z=Z, x=cats, y=modes, colorscale="Inferno",
                           text=[[f"×{v:.2f}" for v in row] for row in Z], texttemplate="%{text}",
                           colorbar=dict(title="ratio")))
fig.update_layout(title="Fig 13 — OOD degradation ratio  relL2(δ=1)/relL2(δ=0)  (higher = degrades more)",
                  template="plotly_white", height=360)
save(fig, "fig13_ood_degradation_ratio"); fig.show()
"""),
    md("""## Figure 14 — Fair model comparison at matched true NFE

`fm`/`rfm` seeds 0–2 used RK4 and 3–4 used Euler, so at a fixed *step count* they sit at
different function-eval budgets. Comparing at **matched true NFE** (same number of `v_θ`
evaluations) removes that confound. Bars are mean ± SD over the 5 seeds."""),
    code("""
def at_nfe(ev, target):
    for v in ev["nfe_scaling"].values():
        if v["nfe"] == target:
            return v
    return None
model_runs = MODEL_RUNS
fig = make_subplots(rows=1, cols=2, subplot_titles=["relative L2 @ NFE=16", "PDE residual @ NFE=16"])
for col, metric in ((1, "rel_l2"), (2, "residual")):
    xs, ys, es = [], [], []
    for m in modes:
        vals = [at_nfe(e, 16)[metric] for e in model_runs if e["model_mode"] == m and at_nfe(e, 16)]
        xs.append(m); ys.append(np.mean(vals)); es.append(np.std(vals))
    fig.add_trace(go.Bar(x=xs, y=ys, error_y=dict(type="data", array=es),
                         marker_color=[COLORS.get(m, "#888") for m in xs], showlegend=False), row=1, col=col)
fig.update_layout(title="Fig 14 — matched-NFE (=16) comparison: lower is better", template="plotly_white", height=380)
save(fig, "fig14_matched_nfe_comparison"); fig.show()
"""),
    md("""## Figures 10 & 11 — Spatial residual maps + spectral error

These need generated fields, so this cell loads one trained checkpoint, generates a
few samples, and plots the residual map and radial energy spectrum. Requires a
completed run with a `best.pt`."""),
    code("""
import torch
from datasets.dataset import RegimeData, compute_stats
from datasets.generate import generate_trajectories, regime_defaults
from datasets.ood import re_to_nu
from evaluation.evaluate import generate_next
from evaluation.metrics import radial_energy_spectrum
from models.registry import build_model
from physics.residual import transport_residual_field
from training.checkpointing import load_model_weights

ckpts = sorted(OUT_MODELS.glob("*/best.pt")) or sorted(OUT.glob("*/best.pt"))
if not ckpts:
    print("No best.pt yet — train a run first.")
else:
    ck = ckpts[0]
    meta = json.loads((ck.parent / "metadata.json").read_text())
    model = build_model(meta["model"]["name"], channels=2, cond_channels=2,
                        width=int(meta["model"]["width"]), cond_dim=int(meta["model"]["cond_dim"]))
    load_model_weights(ck, model)
    re = float(meta["data"]["base_re_eval"]); res = int(meta["data"]["resolution"])
    regime = regime_defaults({"resolution": res, "nu": re_to_nu(re), "dt": float(meta["data"]["dt"]),
                              "forcing_k": int(meta["data"]["forcing_k"]), "forcing_amp": float(meta["data"]["forcing_amp"]),
                              "ic_k_peak": float(meta["data"]["ic_k_peak"]), "traj_len": 6, "warmup": 20})
    path = generate_trajectories(regime, "val", 2, 0, Path("data") / "analysis_demo.npz")
    stats = compute_stats([RegimeData.raw_velocity_from_file(path, regime, n_traj=2)])
    rd = RegimeData.from_file(path, regime, stats[0], stats[1], n_traj=2)

    prev = rd.velocity[:, 0]; nxt = rd.velocity[:, 1]
    x0 = torch.randn_like(prev)
    gen, _ = generate_next(model.eval(), prev, torch.full((prev.shape[0],), re), x0, "euler", EVAL_NFE)
    prev_p, gen_p, nxt_p = rd.denormalize(prev), rd.denormalize(gen), rd.denormalize(nxt)
    res_field = transport_residual_field(prev_p, gen_p, rd.dt, rd.dx, rd.nu, "spectral").detach()

    # Fig 10: spatial residual map (sample 0)
    fig = go.Figure(go.Heatmap(z=res_field[0].abs().cpu().numpy(), coloraxis="coloraxis"))
    fig.update_layout(title="Fig 10 — |PDE residual| of a generated sample", coloraxis=dict(colorscale="Inferno"),
                      template="plotly_white", height=420, yaxis=dict(scaleanchor="x"))
    save(fig, "fig10_spatial_residual"); fig.show()

    # Fig 11: radial energy spectrum, reference vs generated
    k, e_gen = radial_energy_spectrum(gen_p)
    _, e_true = radial_energy_spectrum(nxt_p)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=k, y=e_true, name="reference"))
    fig.add_trace(go.Scatter(x=k, y=e_gen, name="generated"))
    fig.update_yaxes(type="log"); fig.update_xaxes(title="wavenumber k")
    fig.update_layout(title="Fig 11 — radial energy spectrum", yaxis_title="E(k)",
                      template="plotly_white", height=400)
    save(fig, "fig11_spectral_error"); fig.show()
"""),
    md("""## Actual generated samples: reference vs FM, PBFM, RFM

Loads the three trained models from `outputs_models/` and has each generate the next NS2D state from
the SAME conditioning field and the SAME source noise, so any difference between them is the method's,
not luck. Rows are samples; the four columns are **reference** (the true next state) and each method's
**generated** field, shown as vorticity. The relative L2 to the reference is printed on every generated
panel so the methods can be compared cell by cell. Requires completed runs (`best.pt` for fm/rfm/pbfm).

The cell also defines helpers (`MODELS`, `_regime_data`, `_one_step`, `vort`) reused by the OOD and
rollout sample cells below, so run it first."""),
    code(r'''
import torch
from datasets.dataset import RegimeData, compute_stats
from datasets.generate import generate_trajectories, regime_defaults
from datasets.ood import re_to_nu, ood_regime
from evaluation.evaluate import generate_next
from evaluation.metrics import relative_l2, d_phys
from models.registry import build_model
from physics.operators import curl_2d
from training.checkpointing import load_model_weights

SAMPLE_MODES = ["fm", "pbfm", "rfm"]   # column order after 'reference'

def _load_models():
    """Load every available {mode: model} from outputs_models/, plus the data metadata."""
    models, re_eval, data_meta = {}, None, None
    for m in SAMPLE_MODES:
        cks = sorted(OUT_MODELS.glob(f"model_mode-{m}_seed-*/best.pt"))
        if not cks:
            continue
        meta = json.loads((cks[0].parent / "metadata.json").read_text()); mc = meta["model"]
        model = build_model(mc["name"], channels=2, cond_channels=2, width=int(mc["width"]), cond_dim=int(mc["cond_dim"]))
        load_model_weights(cks[0], model); model.eval()
        models[m] = model
        re_eval, data_meta = float(meta["data"]["base_re_eval"]), meta["data"]
    return models, re_eval, data_meta

MODELS, RE_EVAL, DATA_META = _load_models()

def _base_regime(traj_len=6, warmup=20, overrides=None):
    """In-distribution regime dict; `overrides` patches it (used to build OOD regimes)."""
    r = {"resolution": int(DATA_META["resolution"]), "nu": re_to_nu(RE_EVAL), "dt": float(DATA_META["dt"]),
         "forcing_k": int(DATA_META["forcing_k"]), "forcing_amp": float(DATA_META["forcing_amp"]),
         "ic_k_peak": float(DATA_META["ic_k_peak"]), "traj_len": traj_len, "warmup": warmup}
    if overrides:
        r.update(overrides)
    return r

# One fixed in-dist regime defines the normalisation stats, reused for every OOD regime below
# (exactly as the study reuses TRAIN stats for val and all OOD regimes -- renormalising per regime
# would hide the shift). STATS are per-channel scalars, so they broadcast to any resolution.
if MODELS:
    _base = regime_defaults(_base_regime())
    _bpath = generate_trajectories(_base, "val", 2, 0, Path("data") / "sample_base.npz")
    STATS = compute_stats([RegimeData.raw_velocity_from_file(_bpath, _base, n_traj=2)])

def _regime_data(regime_dict, tag, n_traj=2, seed=0):
    """RegimeData for `regime_dict`, normalised with the shared base STATS. The cache filename
    encodes the regime so changing a severity always regenerates instead of reusing a stale file."""
    reg = regime_defaults(regime_dict)
    key = f"{tag}_r{int(reg['resolution'])}_nu{reg['nu']:.5g}_f{reg['forcing_amp']:.3g}_k{reg['ic_k_peak']:.3g}_t{int(reg['traj_len'])}"
    path = generate_trajectories(reg, "val", n_traj, seed, Path("data") / f"sample_{key}.npz")
    return RegimeData.from_file(path, reg, STATS[0], STATS[1], n_traj=n_traj)

def vort(rd, x):
    xp = rd.denormalize(x); return curl_2d(xp[:, 0], xp[:, 1], rd.dx, "spectral").cpu().numpy()

def _one_step(rd, n):
    """n conditioning fields, the true next state, and each model's generation (shared noise)."""
    v = rd.velocity
    prev = v[:, :-1].reshape(-1, *v.shape[2:])[:n]
    nxt = v[:, 1:].reshape(-1, *v.shape[2:])[:n]
    x0 = torch.randn(prev.shape, generator=torch.Generator().manual_seed(0))
    re = torch.full((prev.shape[0],), rd.re)
    gens = {m: generate_next(MODELS[m], prev, re, x0, "euler", EVAL_NFE)[0] for m in MODELS}
    return prev, nxt, gens

def _grid(rows_data, cols, title, name, height_per=230, per_row_scale=False, row_labels=None):
    """Heatmap grid. rows_data[i] = (w_ref_row, {mode: w_gen_row}, {mode: relL2}). Columns are
    'reference' then the modes; method headers go on row 0 and relL2 on each generated cell."""
    nrow, ncol = len(rows_data), len(cols)
    titles = []
    for ri, (wr, wg, rl) in enumerate(rows_data):
        for c in cols:
            if c == "reference":
                titles.append("reference" if ri == 0 else "")
            else:
                hdr = c.upper() + " · " if ri == 0 else ""
                titles.append(f"{hdr}relL2 {rl[c]:.2f}")
    fig = make_subplots(rows=nrow, cols=ncol, subplot_titles=titles, horizontal_spacing=0.01, vertical_spacing=0.06)
    gmax = float(np.percentile(np.abs(np.concatenate([wr.ravel() for wr, _, _ in rows_data])), 99)) or 1.0
    for ri, (wr, wg, rl) in enumerate(rows_data):
        vmax = (float(np.percentile(np.abs(wr), 99)) or 1.0) if per_row_scale else gmax
        for ci, c in enumerate(cols):
            z = wr if c == "reference" else wg[c]
            fig.add_trace(go.Heatmap(z=z, zmin=-vmax, zmax=vmax, colorscale="RdBu", showscale=False), row=ri + 1, col=ci + 1)
        if row_labels is not None:
            fig.add_annotation(text=row_labels[ri], xref="paper", yref="paper", showarrow=False,
                               x=0.0, y=1 - (ri + 0.5) / nrow, xanchor="right", font=dict(size=11))
    for a in fig.layout.annotations:
        a.font.size = 11
    fig.update_xaxes(visible=False); fig.update_yaxes(visible=False, autorange="reversed")
    fig.update_layout(title=title, height=height_per * nrow, template="plotly_white",
                      margin=dict(l=90 if row_labels is not None else 40))
    save(fig, name); fig.show()

# ---- in-distribution grid: rows = samples, cols = [reference, FM, PBFM, RFM] ----
N_SAMPLES = 3
gens, rl2, rd, prev, nxt, w_ref = {}, {}, None, None, None, None
if not MODELS:
    print("No checkpoints under outputs_models/. Run the model sweep first.")
else:
    rd = _regime_data(_base_regime(), "indist")
    prev, nxt, gens = _one_step(rd, N_SAMPLES)
    rl2 = {m: relative_l2(rd.denormalize(gens[m]), rd.denormalize(nxt)) for m in gens}
    w_ref = vort(rd, nxt)
    w_gen = {m: vort(rd, gens[m]) for m in gens}
    cols = ["reference"] + list(gens.keys())
    rows_data = [(w_ref[i], {m: w_gen[m][i] for m in gens}, {m: rl2[m][i] for m in gens}) for i in range(w_ref.shape[0])]
    _grid(rows_data, cols, f"In-distribution: generated next-state vorticity vs reference (Re≈{rd.re:.0f})",
          "fig15_samples_grid", row_labels=[f"sample {i}" for i in range(w_ref.shape[0])])
'''),
    md("""## Per-sample accuracy and physical consistency, by method

The quantitative version of the grid above, on the same samples and the same noise. **Left:** the
relative L2 between each method's generated next state and the reference (pointwise accuracy).
**Right:** the PDE residual of each generated field (physical consistency). Lower is better in both;
dotted lines are each method's mean. This is what lets you say, sample by sample, which training
objective produces the field closest to the true dynamics and how physically consistent it is."""),
    code(r'''
if not gens:
    print("Run the grid cell above first (it produces the generated samples).")
else:
    backend = "spectral" if rd.periodic else "finite_diff"
    prev_phys = rd.denormalize(prev)
    resid = {m: d_phys(prev_phys, rd.denormalize(g), rd.dt, rd.dx, rd.nu, backend, rd.forcing_fn)["residual"]
             for m, g in gens.items()}
    xs = [f"sample {i}" for i in range(w_ref.shape[0])]
    fig = make_subplots(rows=1, cols=2, subplot_titles=["relative L2 vs reference", "PDE residual"])
    for m in gens:
        fig.add_trace(go.Bar(x=xs, y=rl2[m], name=m.upper(), legendgroup=m, marker_color=COLORS[m]), row=1, col=1)
        fig.add_trace(go.Bar(x=xs, y=resid[m], name=m.upper(), legendgroup=m, marker_color=COLORS[m], showlegend=False), row=1, col=2)
        fig.add_hline(y=float(np.mean(rl2[m])), line_dash="dot", line_color=COLORS[m], row=1, col=1)
    fig.update_layout(barmode="group", title="Per-sample accuracy and physical consistency (lower is better)",
                      template="plotly_white", height=400)
    save(fig, "fig16_sample_error_bars"); fig.show()
'''),
    md("""## Generated samples under OOD shifts

The same reference-vs-methods comparison, but now the conditioning field is drawn from each OOD
category at one strong severity (`param` = Reynolds extrapolation, `ic` = higher-wavenumber initial
condition, `forcing` = larger forcing amplitude, `resolution` = finer grid). One sample per row; the
left label names the shift. This is the visual companion to the OOD-degradation curves above: it
shows *how* each method's generated field departs from the reference as the distribution moves, not
just by how much. Each row uses its own colour scale because Reynolds and resolution change the
vorticity magnitude. Reuses the helpers from the in-distribution grid cell."""),
    code(r'''
if not MODELS:
    print("Run the in-distribution grid cell above first (it defines the helpers).")
else:
    ood_settings = [("param", 1.5), ("ic", 1.5), ("forcing", 1.5), ("resolution", 1.0)]
    base_reg = _base_regime()
    cols = ["reference"] + list(MODELS.keys())
    rows_data, labels = [], []
    for cat, delta in ood_settings:
        rd_o = _regime_data(ood_regime(cat, delta, base_reg, re_max=RE_EVAL), f"ood_{cat}")
        _, nxt_o, gens_o = _one_step(rd_o, 1)
        rl_o = {m: float(relative_l2(rd_o.denormalize(gens_o[m]), rd_o.denormalize(nxt_o)).mean()) for m in gens_o}
        rows_data.append((vort(rd_o, nxt_o)[0], {m: vort(rd_o, gens_o[m])[0] for m in gens_o}, rl_o))
        labels.append(f"{cat} δ={delta}")
    _grid(rows_data, cols, "OOD shifts: generated next-state by method (one severity per category)",
          "fig17_ood_samples", per_row_scale=True, row_labels=labels)
'''),
    md("""## Generated samples over a long autoregressive rollout

Each method starts from the same initial field and is rolled forward by feeding its own generated
output back as the next conditioning field. Rows are `reference / FM / PBFM / RFM`; columns are
rollout steps. The reference row is the true trajectory; each method row is its autoregressive
generation, with the relative L2 to the reference printed per step. This is the visual form of the
rollout-stability curve: you can watch where and how each method's field diverges from the true
dynamics as error accumulates. Reuses the helpers from the in-distribution grid cell."""),
    code(r'''
if not MODELS:
    print("Run the in-distribution grid cell above first (it defines the helpers).")
else:
    STEPS = [1, 4, 8, 16]
    horizon = max(STEPS)
    rd_r = _regime_data(_base_regime(traj_len=horizon + 2, warmup=30), "rollout", n_traj=1)
    v = rd_r.velocity
    re = torch.full((1,), rd_r.re)
    ref_snap = {s: vort(rd_r, v[:1, s])[0] for s in STEPS}
    gen_snap, rel = {m: {} for m in MODELS}, {m: {} for m in MODELS}
    for m in MODELS:
        state = v[:1, 0]
        for t in range(horizon):
            x0 = torch.randn(state.shape, generator=torch.Generator().manual_seed(1000 + t))
            gen, _ = generate_next(MODELS[m], state, re, x0, "euler", EVAL_NFE)
            step = t + 1
            if step in STEPS:
                gen_snap[m][step] = vort(rd_r, gen)[0]
                rel[m][step] = float(relative_l2(rd_r.denormalize(gen), rd_r.denormalize(v[:1, step])).mean())
            state = gen  # autoregress on the model's own output
    # rows here are [reference, methods...], columns are steps -> reuse make_subplots directly
    rows = [("reference", None)] + [(m.upper(), m) for m in MODELS]
    nrow, ncol = len(rows), len(STEPS)
    titles = [f"step {s}" if mode is None else f"relL2 {rel[mode][s]:.2f}" for _, mode in rows for s in STEPS]
    fig = make_subplots(rows=nrow, cols=ncol, subplot_titles=titles, horizontal_spacing=0.01, vertical_spacing=0.06)
    vmax = float(np.percentile(np.abs(np.concatenate([r.ravel() for r in ref_snap.values()])), 99)) or 1.0
    for ri, (label, mode) in enumerate(rows):
        for ci, s in enumerate(STEPS):
            z = ref_snap[s] if mode is None else gen_snap[mode][s]
            fig.add_trace(go.Heatmap(z=z, zmin=-vmax, zmax=vmax, colorscale="RdBu", showscale=False), row=ri + 1, col=ci + 1)
        fig.add_annotation(text=label, xref="paper", yref="paper", showarrow=False,
                           x=0.0, y=1 - (ri + 0.5) / nrow, xanchor="right", font=dict(size=11))
    for a in fig.layout.annotations:
        a.font.size = 11
    fig.update_xaxes(visible=False); fig.update_yaxes(visible=False, autorange="reversed")
    fig.update_layout(title="Long rollout: how each method drifts from the reference (columns = steps)",
                      height=200 * nrow, template="plotly_white", margin=dict(l=90))
    save(fig, "fig18_rollout_samples"); fig.show()
'''),
    md("""---
**Next:** `python -m study.aggregate --out_dir outputs_models` also writes `summary.csv`
with means and bootstrap CIs if you prefer tables. Figures land in `figures/`."""),
]


def main() -> None:
    # nbformat 4.5 requires a unique 'id' on every cell; without it some frontends
    # misbehave. Assign stable ids here.
    for i, c in enumerate(CELLS):
        c["id"] = f"cell-{i:02d}"
    nb = {
        "cells": CELLS,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    Path("analysis.ipynb").write_text(json.dumps(nb, indent=1), encoding="utf-8")
    print(f"wrote analysis.ipynb ({len(CELLS)} cells)")


if __name__ == "__main__":
    main()
