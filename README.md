# mHC-Diffusion

**Manifold Constrained Hyper Connections for Denoising Diffusion Probabilistic Models**

---

## ⚠️ Important Note

**Almost all credit goes to:**

- **OpenAI** for the [guided-diffusion](https://github.com/openai/guided-diffusion) repo
- **DeepSeek chatbot** and **GPT chat** for assistance throughout the development
- **Google** — a big thanks for the free T4 GPU on Colab (this project would not exist without it)

**About this project:**

I first started this as an idea and a paper I wanted to write, but I'm working alone with almost no compute (only Colab) and only free chatbots so I am very tired. This project — and especially its diagnostics — took a huge amount of time, so I'm abandoning it here. I'd be very happy to see someone take it further and improve on it(It may contains bugs and a lots of work can be done on the mHC part).

**Released artifacts:**

- Published as a Python library: **`mhc-ddim 0.2.11`**
- A quick-run notebook is included in the `runs/` folder alongside the `.pt` checkpoint and other files
- ⚠️ **Note:** The library was updated and published as `0.2.11`, but the notebook still uses `0.2.10` so you can update the version in the notebook and run it again.

**Suggestions for further improvement:**

- Train for more steps
- Set `lr_warmup_steps` to 150 or 200
- Set `lr` to `2e-4`
- Set `lr_schedule` to `"constant"`
- ...and experiment from there

**Have fun!** 🎉

---

A research-oriented fork of OpenAI's [guided-diffusion](https://github.com/openai/guided-diffusion) that augments the standard U-Net with **Manifold Constrained Hyper Connections (mHC)** — a Sinkhorn-regularized parallel-stream coupling mechanism designed to preserve the local isometry of the activation manifold across the entire denoising trajectory (`t = T → t = 0`).

The repo also ships a full diagnostics stack for measuring, comparing, and sweeping this property.

---

## Table of Contents

- [Important Note](#️-important-note)
- [Overview](#overview)
- [Key Ideas](#key-ideas)
- [Installation](#installation)
- [Repository Layout](#repository-layout)
- [Quick Start](#quick-start)
  - [Training](#training)
  - [Sampling](#sampling)
  - [Classifier-Free Guidance](#classifier-free-guidance)
- [Diagnostics](#diagnostics)
  - [Single-shot comparison](#single-shot-comparison)
  - [Periodic training diagnostics](#periodic-training-diagnostics)
  - [Hyperparameter sweep](#hyperparameter-sweep)
- [Metrics Reference](#metrics-reference)
- [Logging & Plotting](#logging--plotting)
- [Acknowledgments](#acknowledgments)

---

## Overview

Standard DDPM U-Nets apply residual updates `x ← x + F(x)` at every block. Empirically, the **constraint strength ratio**

```
r_ℓ = ||F_ℓ(x)|| / ||x||
```

drifts across depth: shallow (noisy) blocks and deep (clean) blocks operate under very different manifold regimes, which is one cause of the well-known "mid-trajectory instability" in score-based samplers.

**mHC** introduces `S` parallel feature streams coupled by a learned, Sinkhorn-normalized mixing matrix. The Sinkhorn projection constrains the coupling toward a doubly-stochastic operator, which keeps `r_ℓ` roughly invariant across `ℓ`. The primary diagnostic target is `drift := r_last / r_first`, ideally `≈ 1.0`.

The repo builds on the OpenAI guided-diffusion codebase and preserves its API surface, so all standard training / sampling scripts continue to work. mHC is a **drop-in** architectural swap selected via `build_model(use_mhc=True, ...)`.

---

## Key Ideas

| Concept | Description |
|---|---|
| **Parallel streams** (`num_streams`) | `S` residual streams per block, mixed before each residual add. |
| **Sinkhorn mixing** (`sinkhorn_iters`, `sinkhorn_temp`) | Iterative normalization of the `S × S` coupling matrix toward doubly-stochastic. `iters` controls fidelity; `temp` controls softness. |
| **Manifold drift** (`drift`) | `r_last / r_first`. `≈ 1.0` = isometry preserved; `< 1` = contraction; `> 1` = explosion. |
| **Coupling spectrum** (`sigma_min`, `sigma_max`, `cond`) | Singular-value spectrum of the mixing matrix. `cond ≈ 1` means well-conditioned, near-orthogonal mixing. |

---

## Installation

```bash
git clone https://github.com/<you>/<repo>.git
cd <repo>
pip install -e .

# extras used by the diagnostic stack
pip install pandas matplotlib numpy tqdm blobfile mpi4py
```

> **Note:** `mpi4py` and `blobfile` are only required for distributed training and remote checkpoint loading respectively. All single-GPU workflows run without them if `dist_util.py` is not imported.

Alternatively, install the published package directly:

```bash
pip install mhc-ddim==0.2.11
```

---

## Repository Layout

```
.
├── gaussian_diffusion.py   # DDPM/DDIM core, training_losses, samplers
├── losses.py               # normal_kl, discretized Gaussian NLL
├── nn.py                   # mean_flat, timestep embeddings (from guided-diffusion)
├── unet.py                 # U-Net, ResBlock, MHCResBlock  (the mHC extension lives here)
├── model_factory.py        # build_model(use_mhc=True/False, ...)  — single entry point
│
├── cfg.py                  # CFGModelWrapper (classifier-free guidance at sampling)
├── train.py                # main training loop
├── train_stats.py          # logging helpers (model_timesteps, etc.)
├── image_datasets.py       # dataset loaders (from guided-diffusion)
│
├── ablation.py             # grid sweep over (streams, iters, temps)
├── collect_stats.py        # per-block stat harvesting + baseline/mHC alignment
├── compare_stats.py        # one-shot baseline vs mHC comparison + plots
├── diagnostics.py          # periodic disk-backed training-time snapshots
│
├── dist_util.py            # MPI/torch.distributed setup
├── fp16_util.py            # master-parameter fp16 utilities
├── logger.py               # OpenAI-baselines logger (stdout/log/csv/json/tb)
├── matplotlib_utils.py     # plotting helpers
│
└── runs/                   # quick-run notebook + .pt checkpoint + artifacts
```

---

## Quick Start

### Training

The training script follows the OpenAI interface:

```bash
mpiexec -n 8 python -m train \
    --data_dir /path/to/data \
    --image_size 32 \
    --num_channels 128 \
    --num_res_blocks 2 \
    --use_mhc \
    --num_streams 4 \
    --sinkhorn_iters 20 \
    --sinkhorn_temp 1.0 \
    --diffusion_steps 1000 \
    --noise_schedule cosine \
    --lr 2e-4 \
    --lr_schedule constant \
    --lr_warmup_steps 200 \
    --batch_size 128 \
    --save_dir ./runs/mhc_s4
```

> The `--lr 2e-4 --lr_schedule constant --lr_warmup_steps 200` combination is the recommended starting point (see the [Important Note](#️-important-note)). Drop `--use_mhc` to train a standard baseline with an identical geometry.

### Sampling

```python
import torch
from model_factory import build_model
from gaussian_diffusion import (
    GaussianDiffusion, ModelMeanType, ModelVarType, LossType,
    get_named_beta_schedule,
)

betas = get_named_beta_schedule("cosine", 1000)
diff = GaussianDiffusion(
    betas=betas,
    model_mean_type=ModelMeanType.EPSILON,
    model_var_type=ModelVarType.LEARNED_RANGE,
    loss_type=LossType.RESCALED_MSE,
    rescale_timesteps=True,
)

model = build_model(
    use_mhc=True,
    image_size=32,
    num_channels=128,
    num_res_blocks=2,
    num_streams=4,
    sinkhorn_iters=20,
    sinkhorn_temp=1.0,
    device="cuda",
)
model.load_state_dict(torch.load("ema_0.9999_100000.pt")["model"])

# DDIM (fast, deterministic)
samples = diff.ddim_sample_loop(
    model, shape=(8, 3, 32, 32), device="cuda", progress=True, eta=0.0,
)

# DDPM (stochastic)
samples = diff.p_sample_loop(
    model, shape=(8, 3, 32, 32), device="cuda", progress=True,
)
```

### Classifier-Free Guidance

`CFGModelWrapper` implements the standard two-forward-pass CFG blend, and correctly splits learned-variance outputs so the variance channels are **not** guided:

```python
from cfg import CFGModelWrapper

guided = CFGModelWrapper(model, null_class=1000, guidance_scale=3.0)
samples = diff.ddim_sample_loop(
    guided,
    shape=(8, 3, 32, 32),
    device="cuda",
    model_kwargs={"y": torch.tensor([0, 1, 2, 3, 4, 5, 6, 7], device="cuda")},
)
```

Set `guidance_scale=1.0` for plain conditional sampling, `0.0` for unconditional.

---

## Diagnostics

The diagnostics stack is the main deliverable beyond the mHC architecture itself. All three tiers share the same metric vocabulary.

### Single-shot comparison

Compare a baseline U-Net to an mHC U-Net with **identical geometry** on one batch:

```bash
python -m collect_stats --bs 4 --size 32 --channels 128 --blocks 2 \
                        --streams 4 --iters 20 --temp 1.0 --device cuda
```

Or programmatically, with plot + CSV export:

```python
from compare_stats import compare_models, save_plot
import torch

x = torch.randn(4, 3, 32, 32, device="cuda")
t = torch.randint(0, 1000, (4,), device="cuda")

out = compare_models(
    x, t,
    image_size=32, num_channels=128, num_res_blocks=2,
    num_streams=4, sinkhorn_iters=20, sinkhorn_temp=1.0,
    save_dir="diag/base_vs_mhc",
    verbose=True,
)
# out["cmp"]        -> aligned per-layer DataFrame
# out["summary"]    -> {'baseline': {...}, 'mHC': {...}} with r_mean, drift, ...
save_plot(out["df_base"], out["df_mhc"], "diag/base_vs_mhc/curves.png")
```

Key output columns (from `compare_stats.compare_models().summary`):

| Metric | Meaning |
|---|---|
| `r_mean` | Mean per-layer constraint ratio. |
| `r_std` | Consistency across depth (lower is better). |
| `drift` | `r_last / r_first`. **Target: `≈ 1.0`.** |

### Periodic training diagnostics

`DiagnosticsCollector` writes cheap snapshots to disk during training so you can watch the mHC invariants evolve without a second training pass:

```python
from diagnostics import DiagnosticsCollector

diag = DiagnosticsCollector(save_path="runs/mhc_s4/diag.pt")

# inside your training step:
diag.maybe_record(
    self.model,
    batch=self.batch,
    step=self.step,
    every=500,
    diffusion=self.diffusion,   # uses the same timestep distribution as training
    cond=self.cond,             # respects the same label slice as the loss
    sample_batch=4,
)

# later
df = DiagnosticsCollector.load("runs/mhc_s4/diag.pt").as_dataframe()
```

The collector is rank-0-only by default and restores model train/eval state and `collect_stats` flags via `try/finally` — training forwards never pay the stat-collection cost.

### Hyperparameter sweep

`ablation.run_sweep` grid-searches `(num_streams, sinkhorn_iters, sinkhorn_temp)`, runs one stats-enabled forward pass per configuration, and returns a DataFrame sorted by distance-from-`drift=1`:

```bash
python -m ablation --batch-size 8 --image-size 32 --channels 128 --blocks 2 \
    --streams 2,4,8 --iters 5,10,20,40 --temps 0.5,1.0,2.0 \
    --device cuda --output sweep_results.csv
```

```python
import torch
from ablation import run_sweep

x = torch.randn(8, 3, 32, 32, device="cuda")
t = torch.randint(0, 1000, (8,), device="cuda")

df = run_sweep(
    x, t,
    image_size=32, num_channels=128, num_res_blocks=2,
    streams=(2, 4, 8), iters=(5, 10, 20, 40), temps=(0.5, 1.0, 2.0),
    include_baseline=True,
)
print(df.head())          # best configs first
best = df.iloc[0]         # the recommended config
```

Sweep results DataFrame columns:

| Column | Description |
|---|---|
| `config` | Human-readable label (`"mhc s=4 iters=20 T=1.0"`). |
| `num_streams` | `S` (1 for baseline). |
| `sinkhorn_iters` | `K` (0 for baseline). |
| `sinkhorn_temp` | `τ` (0.0 for baseline). |
| `r_mean`, `r_std` | Depth-averaged ratio statistics. |
| `r_first`, `r_last` | Boundary ratios (shallow / deep). |
| `drift` | `r_last / r_first`. **Primary sort key.** |

---

## Metrics Reference

Per-block stats are written by `MHCResBlock` and `ResBlock` into `block.stats`. `collect_stats` harvests them in execution order and emits a flat DataFrame.

**Baseline `ResBlock`:**

| Key | Meaning |
|---|---|
| `ratio_rms` | `||F(x)|| / ||x||` — the "constraint strength". |
| `out_rms` | RMS of the block output. |

**`MHCResBlock` adds:**

| Key | Meaning |
|---|---|
| `ratio_contrib_rms` | Ratio attributable *only* to the hyper-connection path. |
| `M_minus_I` | `||M − I||_F` of the coupling matrix `M`. |
| `sigma_min`, `sigma_max` | Extreme singular values of `M`. |
| `cond` | `sigma_max / sigma_min` (condition number). |
| `H_res_offdiag` | Off-diagonal mass of the residual mixing matrix (plotting). |
| `H_pre_entropy`, `H_post_entropy` | Entropy of Sinkhorn mixing rows before/after projection. |

A well-behaved mHC config yields `drift ≈ 1.0`, low `r_std`, and `cond ≈ 1`.

---

## Logging & Plotting

- **`logger.py`** — OpenAI baselines logger. Supports `stdout`, `log`, `csv`, `json`, and `tensorboard` formats, MPI-weighted averaging, and `logkv` / `dumpkvs` API.
- **`matplotlib_utils.py`** — helpers for loading logger CSVs/JSON, smoothing curves, and rendering standard training plots (requires `matplotlib`).

Example: render training curves from a run's `progress.csv`:

```python
from matplotlib_utils import load_logger_csv, plot_training_curves

data = load_logger_csv("runs/mhc_s4/progress.csv")
plot_training_curves(
    data,
    keys=["loss", "mse", "vb"],
    smooth_weight=0.9,
    save_path="runs/mhc_s4/curves.png",
)
```

---

## Acknowledgments

This codebase is a derivative of **[openai/guided-diffusion](https://github.com/openai/guided-diffusion)** (Ho et al., *Classifier-Free Diffusion Guidance*, 2022), which itself builds on **[hojonathanho/diffusion](https://github.com/hojonathanho/diffusion)** (Ho et al., *Denoising Diffusion Probabilistic Models*, 2020). `logger.py` is inherited from **[openai/baselines](https://github.com/openai/baselines)**.

The mHC architecture, the `collect_stats` / `compare_stats` / `diagnostics` / `ablation` modules, and the `CFGModelWrapper` refactor are additions on top of that foundation. Huge thanks also to **DeepSeek** and **GPT** chatbots for development assistance, and to **Google** for free Colab T4 GPUs — without which this project would not exist.

---

## License

This project inherits the MIT license of `openai/guided-diffusion`. See `LICENSE` for details.