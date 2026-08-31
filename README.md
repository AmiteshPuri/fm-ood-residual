# Physics-residual Flow Matching under distribution shift

A research codebase for measuring how a physics-residual penalty changes the out-of-distribution
robustness of a Flow Matching next-step operator on 2D Navier-Stokes, and how a naive residual
weighting compares with the conflict-free PBFM formulation.

This repository is the experimental apparatus and its figures. It generates the data, trains the
three models across seeds, sweeps the design space, and renders the analysis figures. The written
analysis (tables, discussion, conclusions) lives in [`reports/`](reports/) and is added separately.

## Repository layout

| path | what it holds |
|---|---|
| `run.py` | one experiment end to end: generate data, train, evaluate. The entry point. |
| `configs/` | `default.yaml` plus `sweeps/` (models, lambda, solver). Every knob. |
| `flow/` | the Flow Matching path (`path.py`) and the NFE-counting ODE solvers (`solver.py`). |
| `models/` | the conditional velocity network (`unet.py`) and its registry. |
| `physics/` | fp32-safe spatial operators and the Navier-Stokes residual `F(u)`. |
| `datasets/` | the pseudospectral NS2D solver, the OOD severity generators, and the paired next-step dataset. |
| `training/` | Flow Matching / physics / conflict-free losses, the three-mode trainer, checkpointing. |
| `evaluation/` | the metrics (`D_data`, `D_solution`, `D_phys`, spectral) and the OOD / NFE / rollout driver. |
| `study/` | the sweep runner (seeds are a grid axis) and the aggregator (means with bootstrap CIs). |
| `build_notebook.py` | rebuilds `analysis.ipynb`; the notebook renders every figure into `figures/`. |
| `smoke_test.py` | fast CPU sanity checks, no GPU or data download. |
| `figures/` | rendered result figures. PNGs are tracked in git; interactive HTML stays local. |
| `reports/` | written analysis and report assets (added separately). |

Generated data (`data/`) and run outputs (`outputs*/`, including checkpoints and per-run metrics) are
gitignored. They are reproduced from the configs and seeds, not stored in the repository.

## Install

```bash
pip install -r requirements.txt
```

Training needs PyTorch with CUDA. The smoke test runs on CPU.

## Quickstart

Verify the pieces (CPU, a few seconds):

```bash
python smoke_test.py
```

Run one experiment. Data is generated and topped up automatically, and re-running the same command
resumes from the last checkpoint:

```bash
python run.py --override model_mode=rfm lambda_phys=0.005 seed=0 run_name=rfm_s0
```

## Reproduce the study

The two headline sweeps write to separate output folders so they never mix.

Model comparison (FM / RFM / PBFM across seeds):

```bash
python -m study.sweep --sweep configs/sweeps/models.yaml
```

```bash
python -m study.aggregate --out_dir outputs_models
```

Lambda sensitivity (a dense grid over the residual weight):

```bash
python -m study.sweep --sweep configs/sweeps/lambda.yaml
```

```bash
python -m study.aggregate --out_dir outputs_lambda
```

Render the figures (reads `outputs_models/` and `outputs_lambda/`):



The notebook saves every figure into `figures/` as PNG (and as interactive HTML locally). The final
four figures generate actual samples: an in-distribution reference-vs-methods grid, per-sample
accuracy and physics bars, generated samples under each OOD shift, and a long autoregressive rollout.

## The three models

| mode | training signal |
|---|---|
| `fm` | Flow Matching only. The baseline. |
| `rfm` | Flow Matching plus a weighted physics residual, `L_FM + lambda * L_phys`. |
| `pbfm` | the conflict-free ConFIG update of the two gradients (no lambda), with sample unrolling to `t=1` and a `t`-weighted residual. |

The physics residual is the full vorticity-transport PDE residual plus incompressibility, evaluated on
the predicted endpoint. The model mode is set with `model_mode`; the residual weight `lambda_phys` is
used by RFM only.

## Notes

- Keep `sample.method: euler` fixed across any comparison so all runs sit at the same NFE budget. RK4
  appears only in the isolated solver ablation (`configs/sweeps/solver.yaml`).
- Seeds are an ordinary sweep axis. Every reported number is a mean over seeds with a bootstrap CI.
- Resume is automatic: re-run the same command and training continues from `latest.pt`; a finished
  grid point is skipped by the sweep runner.
