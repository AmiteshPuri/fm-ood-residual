# Physics-residual Flow Matching under distribution shift

**How does a physics-residual penalty alter the robustness frontier of Flow Matching under
controlled OOD shifts, and how does that interact with sampling accuracy, physical validity,
stability, and NFE?**

> **Status: apparatus, not results.** This repo implements the experimental protocol. It contains
> **no findings and draws no conclusions** — run the sweeps, then read `analysis.ipynb`. Claims in
> the source protocol are marked _(hypothesis)_ where they must be measured and _(grounded)_ where
> they are definitional. Verification caveat: the numbered checks in `smoke_test.py` were authored
> but **not executed here** (this environment has no PyTorch); run them in your training env first.

## What is being studied (and what is *not* the contribution)

Physics-Based Flow Matching (PBFM, ICLR 2026) already combines Flow Matching with PDE residuals,
studies the physics/distribution objective conflict, and reports no inference-time penalty. So
"add a residual to FM" is **not** a novel method. The defensible question here is a **systematic
robustness-and-efficiency characterization**: *when, where, and by how much* residual
regularization changes the OOD failure boundary — with an explicit failure-boundary analysis
across OOD severity × NFE — and how a naïve residual differs from PBFM's conflict-free formulation.

### The three models (spec section 2)

| model | training signal |
|---|---|
| **FM** | `L_FM` — the clean Flow-Matching baseline |
| **RFM** | `L_FM + λ L_phys` — naïve residual FM (simple weighting) |
| **PBFM** | the real method of Baldan et al. (ICLR 2026): the **ConFIG** conflict-free update of `∇L_FM` and `∇L_phys` (Eq. 3-4, parameter-free, no λ), **unrolling** the sample to `t=1` over `unroll_steps` ODE steps to close Jensen's gap, and `t^p` (`p=1`) residual weighting |

The physics loss is evaluated on the **predicted final sample** `x̂₁ = xₜ + (1−t)·v_θ` (the
flow_matching `velocity_to_target`), never an arbitrary interpolated `xₜ` — the FM interpolation
path has no reason to satisfy the PDE (spec sections 1–2). The `cos θ` between `∇L_FM` and
`∇L_phys` is logged throughout training (spec Figure 2).

## Problem setup (design decision)

The spec leaves the generative task under-specified; the choice here makes all three correctness
axes well-defined. Flow Matching is used as a **probabilistic next-step operator**: generate
`u(t+dt)` from Gaussian noise, conditioned on `(u(t), Re)`.

- _(grounded)_ `D_solution` (relative L2) is well-posed because the next-step target is
  deterministic given `(u(t), Re)`.
- the physics residual is the **full vorticity-transport PDE residual** (plus incompressibility)
  on the predicted endpoint, weighted linearly by `t`. This is the dynamical constraint for a
  next-step operator, the analogue of the paper's Darcy full-PDE residual. (A divergence-only
  residual, matching the paper's Kolmogorov snapshot case, was tried and reverted: on this
  next-step task it conflicts severely with the FM objective and collapses PBFM.)
- long-horizon **rollout** (feed the generated field back as conditioning) gives the temporal
  breaking point (spec Figure 12).

`Re` is mapped to viscosity by `nu = 1/Re`. The flow is forced 2D Navier–Stokes (Kolmogorov) on a
periodic torus; ground-truth vorticity is converted to divergence-free velocity.

## The evaluation space

Three correctness axes plus NFE, measured per OOD regime and per sampling budget:

- **`D_data`** — statistical fidelity: RBF-MMD and sliced-Wasserstein.
- **`D_solution`** — pointwise fidelity: relative L2 vs the true next state.
- **`D_phys`** — physical fidelity: transport-residual RMS and RMS divergence.
- **NFE** — `#{v_θ evaluations}`, counted exactly (Euler K → NFE=K, RK4 → 4K), swept over
  `{1,2,4,8,16,32,64}` and across solvers (Euler / RK4 / dopri5).

### OOD is four separate categories (never one score, spec section 5)

A continuous severity `δ ≥ 0` moves each shift away from training:

| category | shift |
|---|---|
| `param` | Reynolds extrapolation beyond the train range (`Re = Re_max·(1+δ)`) |
| `ic` | initial-condition distribution shift (higher-wavenumber ICs) |
| `forcing` | forcing-amplitude / coefficient shift, same PDE family |
| `resolution` | evaluate at higher grid resolution (structural shift) |

The **breaking point** `δ*` is the severity at which a metric first crosses a threshold; the
robustness gain of one model over another is `Δδ*`.

## Layout

```
flow/        path.py (CondOT + endpoint estimate) · solver.py (NFE-counting euler/rk4/midpoint/dopri5)
models/      unet.py (conditional velocity field, FiLM on t + Re) · registry.py
physics/     operators.py (fp32-safe derivatives) · residual.py (NS residual F(u))
datasets/    ns2d_solver.py · ood.py (4 severity generators) · dataset.py · generate.py
training/    losses.py (FM / physics / conflict-free + cosθ) · trainer.py (3 modes, resume) · checkpointing.py
evaluation/  metrics.py (D_data / D_solution / D_phys / spectral) · evaluate.py (NFE × OOD × rollout)
study/       sweep.py (seeds are a grid axis) · aggregate.py (means + bootstrap CIs, no verdicts)
run.py       one grid point: generate → train → evaluate
build_notebook.py → analysis.ipynb   (plotly figures → figures/)
```

## Reproduce

All sweeps use a **single ODE solver (Euler)** and write to **dedicated output folders** so the
two studies never mix. The model comparison uses a λ inside the working band (see below).

```bash
pip install -r requirements.txt
python smoke_test.py                                     # fast CPU verification (no GPU/download)

# one run (data generated + topped up automatically; resume is automatic on re-run)
python run.py --override model_mode=rfm lambda_phys=0.005 seed=0 run_name=rfm_s0

# (1) clean three-model comparison: fm / rfm / pbfm x 5 seeds, euler, lambda=0.005 -> outputs_models/
python -m study.sweep --sweep configs/sweeps/models.yaml
python -m study.aggregate --out_dir outputs_models       # -> outputs_models/summary.csv (means + 95% CIs)

# (2) lambda cliff sweep: dense grid over 0.0..0.1 x 3 seeds, euler -> outputs_lambda/
python -m study.sweep --sweep configs/sweeps/lambda.yaml
python -m study.aggregate --out_dir outputs_lambda

# figures (reads outputs_models/ + outputs_lambda/, falls back to outputs/ if absent)
python build_notebook.py && jupyter lab analysis.ipynb   # -> figures/ (interactive + PNG)
```

**Solver:** keep `sample.method: euler` fixed across a comparison — mixing solvers puts runs at
different NFE budgets for the same step count and confounds the model comparison. `configs/sweeps/solver.yaml`
is the *only* place RK4 appears, and it is a deliberate, isolated solver-dependence ablation (spec
section 30) that writes to its own `outputs_solver/`.

**λ (residual weight) has a narrow working band.** Empirically the naïve residual (RFM) improves
accuracy, PDE residual, MMD and divergence together for `λ ≲ 0.01`, then collapses on all axes for
`λ ≳ 0.1`. The `cosθ` between the FM and physics gradients stays positive throughout (including at
`λ = 0.1`), so this cliff is over-regularisation, not a gradient conflict. The model comparison is run
at `λ = 0.005`, and `configs/sweeps/lambda.yaml` densely samples the 0.01→0.1 transition to locate it.
λ applies only to RFM; PBFM uses ConFIG and has no weight to tune, which is exactly the motivation for
the ConFIG + unrolling machinery (whose value is a question for the corrected re-run, below).

**OOD severity** now runs to `δ = 2` (`configs/default.yaml` `ood.deltas`), since `δ ≤ 1` broke no
model at the failure threshold; raise it further if breaking points are still not reached.

**Seeds** are an ordinary grid axis (every robustness/NFE number is reported mean ± CI over seeds).
**Resume** is automatic: re-run the same command and training continues from `latest.pt`; a finished
grid point is skipped by the sweep runner. **Figures** are written to `figures/` by the notebook (both
`.html` and, with `kaleido`, `.png`); `figures/` is kept, its images gitignored.

## Ablations wired in

- `model_mode ∈ {fm, rfm, pbfm}` — the causal comparison (spec section 26), everything else fixed.
- `lambda_phys` sweep — the accuracy/distribution/physics trade-off (spec section 21, Fig 9).
- `time_scheme ∈ {explicit, implicit, midpoint}` — residual time discretisation (a proxy for the
  residual-location ablation, spec section 27).
- `sample.method ∈ {euler, rk4, dopri5}` — solver dependence, so an NFE result is not an artefact
  of one discretisation (spec section 30).

## Grounded vs open

- **Grounded:** the endpoint-residual construction; the exact NFE accounting; the four separated
  OOD generators; the `cosθ` conflict statistic; that `D_solution` is well-posed under this setup.
- **Open (needs the runs):** every effect size, every breaking point `δ*`, every ranking of FM /
  RFM / PBFM, all NFE trade-offs. The code measures them; it presupposes none.
- **Honest failure modes to look for** (spec section 33): RFM helping `D_phys` but hurting MMD;
  helping `param` OOD but hurting `ic`; improving physics but not the breaking point; the advantage
  vanishing at low NFE; naïve RFM losing to PBFM. The evaluation is built so any of these can show.
