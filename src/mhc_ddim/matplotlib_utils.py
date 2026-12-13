from __future__ import annotations

import os
import json
import math
import csv
from typing import (
    Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union,
)

import numpy as np
import matplotlib
# Use a non-interactive backend by default so this works on servers / CI.
if not os.environ.get("MPL_BACKEND"):
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.axes import Axes
from matplotlib.gridspec import GridSpec

try:
    import torch
    _HAS_TORCH = True
except ImportError:  # pragma: no cover
    _HAS_TORCH = False

ArrayLike = Union[np.ndarray, "torch.Tensor", Sequence[float], float, int]


DEFAULT_STYLE = {
    "figure.figsize": (8, 5),
    "figure.dpi": 110,
    "savefig.dpi": 150,
    "savefig.bbox": "tight",
    "axes.grid": True,
    "grid.alpha": 0.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titlesize": 12,
    "axes.labelsize": 10,
    "legend.frameon": False,
    "legend.fontsize": 9,
    "font.size": 10,
    "lines.linewidth": 1.6,
}


def set_style(style: str = "default", overrides: Optional[Dict[str, Any]] = None) -> None:
    """Apply a matplotlib style plus our defaults. `style='seaborn-v0_8'` etc. work."""
    try:
        plt.style.use(style)
    except OSError:
        pass
    plt.rcParams.update(DEFAULT_STYLE)
    if overrides:
        plt.rcParams.update(overrides)


def use_interactive_backend() -> None:
    """Switch to an interactive backend (e.g. for notebooks). Call before plotting."""
    try:
        matplotlib.use("module://matplotlib_inline.backend_inline")  # Jupyter
    except Exception:
        try:
            matplotlib.use("TkAgg")
        except Exception:
            pass


def save_figure(
    fig: Figure,
    path: str,
    *,
    close: bool = True,
    also_pdf: bool = False,
    verbose: bool = False,
) -> str:
    """Save `fig` to `path` (creating dirs), optionally also as PDF."""
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    fig.savefig(path)
    if verbose:
        print(f"[matplotlib_utils] saved {path}")
    if also_pdf:
        pdf_path = os.path.splitext(path)[0] + ".pdf"
        fig.savefig(pdf_path)
        if verbose:
            print(f"[matplotlib_utils] saved {pdf_path}")
    if close:
        plt.close(fig)
    return path


def new_figure(
    nrows: int = 1,
    ncols: int = 1,
    *,
    figsize: Optional[Tuple[float, float]] = None,
    squeeze: bool = True,
    **subplots_kwargs,
):
    """Thin wrapper around `plt.subplots` with sane defaults."""
    if figsize is None:
        figsize = (4 * ncols, 3.2 * nrows)
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, squeeze=squeeze,
                             **subplots_kwargs)
    return fig, axes


def _to_numpy(x: ArrayLike) -> np.ndarray:
    if _HAS_TORCH and isinstance(x, torch.Tensor): #type: ignore
        return x.detach().cpu().numpy()
    return np.asarray(x)


def load_logger_csv(path: str) -> Dict[str, np.ndarray]:
    """Load a CSV produced by logger.CSVOutputFormat. Non-numeric cols -> skipped."""
    data: Dict[str, List[float]] = {}
    with open(path, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            for k, v in row.items():
                if k is None:
                    continue
                try:
                    val = float(v)
                except (TypeError, ValueError):
                    continue
                data.setdefault(k, []).append(val)
    return {k: np.asarray(v, dtype=np.float64) for k, v in data.items()}


def load_logger_json(path: str) -> Dict[str, np.ndarray]:
    """Load a JSON-lines file produced by logger.JSONOutputFormat."""
    keys: List[str] = []
    rows: List[Dict[str, float]] = []
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            rows.append(d)
            for k in d:
                if k not in keys:
                    keys.append(k)
    data: Dict[str, np.ndarray] = {}
    for k in keys:
        vals: List[float] = []
        for r in rows:
            v = r.get(k, np.nan)
            try:
                vals.append(float(v))
            except (TypeError, ValueError):
                vals.append(np.nan)
        data[k] = np.asarray(vals, dtype=np.float64)
    return data


def smooth(y: np.ndarray, weight: float = 0.9) -> np.ndarray:
    """Exponential moving average. `weight` in [0, 1); higher = smoother."""
    y = np.asarray(y, dtype=np.float64)
    if y.size == 0:
        return y
    out = np.empty_like(y)
    last = y[0]
    for i, v in enumerate(y):
        last = weight * last + (1 - weight) * v if not np.isnan(v) else last
        out[i] = last
    return out


def plot_training_curves(
    data: Union[str, Dict[str, ArrayLike]],
    keys: Optional[Sequence[str]] = None,
    *,
    x_key: Optional[str] = None,
    smooth_weight: float = 0.0,
    logy_keys: Optional[Sequence[str]] = None,
    title: Optional[str] = None,
    save_path: Optional[str] = None,
    figsize: Optional[Tuple[float, float]] = None,
    max_cols: int = 3,
) -> Figure:
    """
    Plot one or more training curves.

    `data` may be:
      - a path to a logger `.csv` or `.json` file,
      - a dict mapping key -> sequence of values.
    If `keys` is None, all numeric keys are plotted.
    """
    if isinstance(data, str):
        if data.endswith(".json"):
            data = load_logger_json(data) #type: ignore
        else:
            data = load_logger_csv(data) #type: ignore

    if keys is None:
        keys = [k for k in data.keys() if k != x_key] #type: ignore
    keys = list(keys)
    if not keys:
        raise ValueError("No keys to plot.")

    logy_keys = set(logy_keys or []) #type: ignore

    n = len(keys)
    ncols = min(max_cols, n)
    nrows = math.ceil(n / ncols)
    figsize = figsize or (4.2 * ncols, 3.0 * nrows)
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False)
    axes = axes.ravel()

    for i, k in enumerate(keys):
        ax = axes[i]
        y = _to_numpy(data[k]) #type: ignore
        x = _to_numpy(data[x_key]) if x_key and x_key in data else np.arange(len(y)) #type: ignore
        ax.plot(x, y, alpha=0.35, color="C0", label="raw")
        if smooth_weight and smooth_weight > 0:
            ax.plot(x, smooth(y, smooth_weight), color="C0", label="EMA")
        if k in logy_keys: #type: ignore
            ax.set_yscale("log")
        ax.set_title(k)
        ax.set_xlabel(x_key or "step")
        if smooth_weight and smooth_weight > 0:
            ax.legend(loc="best")

    for j in range(n, len(axes)):
        axes[j].axis("off")

    if title:
        fig.suptitle(title, y=1.02, fontsize=13)
    fig.tight_layout()
    if save_path:
        save_figure(fig, save_path)
    return fig


def plot_losses(
    losses: Dict[str, ArrayLike],
    *,
    smooth_weight: float = 0.9,
    logy: bool = False,
    title: str = "Training losses",
    save_path: Optional[str] = None,
    figsize: Tuple[float, float] = (9, 4.5),
) -> Figure:
    """Convenience wrapper: many loss curves on one axis with EMA smoothing."""
    fig, ax = plt.subplots(figsize=figsize)
    for k, v in losses.items():
        y = _to_numpy(v)
        x = np.arange(len(y))
        ax.plot(x, y, alpha=0.25)
        ax.plot(x, smooth(y, smooth_weight), label=k)
    if logy:
        ax.set_yscale("log")
    ax.set_xlabel("step")
    ax.set_ylabel("loss")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    if save_path:
        save_figure(fig, save_path)
    return fig


def compare_runs(
    runs: Dict[str, Union[str, Dict[str, ArrayLike]]],
    key: str,
    *,
    smooth_weight: float = 0.9,
    logy: bool = False,
    x_key: Optional[str] = None,
    title: Optional[str] = None,
    save_path: Optional[str] = None,
    figsize: Tuple[float, float] = (8.5, 5),
    colors: Optional[Sequence[str]] = None,
) -> Figure:
    """
    Overlay a single metric (`key`) from several runs.

    `runs` maps a display name -> CSV/JSON path or dict of arrays.
    """
    fig, ax = plt.subplots(figsize=figsize)
    for i, (name, src) in enumerate(runs.items()):
        if isinstance(src, str):
            src_data = load_logger_json(src) if src.endswith(".json") else load_logger_csv(src)
        else:
            src_data = src
        if key not in src_data:
            continue
        y = _to_numpy(src_data[key])
        if x_key and x_key in src_data:
            x = _to_numpy(src_data[x_key])
        else:
            x = np.arange(len(y))
        color = colors[i] if colors and i < len(colors) else f"C{i}"
        ax.plot(x, y, alpha=0.2, color=color)
        ax.plot(x, smooth(y, smooth_weight), color=color, label=name)
    if logy:
        ax.set_yscale("log")
    ax.set_xlabel(x_key or "step")
    ax.set_ylabel(key)
    ax.set_title(title or f"Comparison — {key}")
    ax.legend()
    fig.tight_layout()
    if save_path:
        save_figure(fig, save_path)
    return fig


def _to_image_array(img: ArrayLike) -> np.ndarray:
    """Convert CHW/HW tensor or array to HWC numpy in [0,1] or [-1,1] (unchanged)."""
    arr = _to_numpy(img)
    if arr.ndim == 3 and arr.shape[0] in (1, 3, 4):  # CHW -> HWC
        arr = np.transpose(arr, (1, 2, 0))
    if arr.ndim == 2:
        arr = arr[..., None]
    return arr


def _normalize_for_display(arr: np.ndarray, mode: str = "auto") -> np.ndarray:
    """
    mode: 'auto' | 'zero-one' | 'minus-one-one' | 'clamp'
    'auto' guesses from min/max.
    """
    a = arr.astype(np.float32)
    if mode == "auto":
        lo, hi = float(a.min()), float(a.max())
        if lo >= -0.05 and hi <= 1.05:
            mode = "zero-one"
        elif lo >= -1.05 and hi <= 1.05:
            mode = "minus-one-one"
        else:
            mode = "clamp"

    if mode == "zero-one":
        a = np.clip(a, 0, 1)
    elif mode == "minus-one-one":
        a = np.clip((a + 1) / 2, 0, 1)
    elif mode == "clamp":
        lo, hi = float(a.min()), float(a.max())
        a = (a - lo) / max(hi - lo, 1e-8)
    return a


def make_image_grid(
    images: ArrayLike,
    *,
    nrow: int = 8,
    padding: int = 2,
    pad_value: float = 0.0,
) -> np.ndarray:
    """
    Pack a batch of images (N, C, H, W) or (N, H, W) into a single HWC grid.
    Pure numpy — no torchvision dependency.
    """
    arr = _to_numpy(images)
    if arr.ndim == 3:  # (N, H, W)
        arr = arr[:, None, :, :]
    n, c, h, w = arr.shape
    ncol = math.ceil(n / nrow)
    grid_h = nrow * h + (nrow + 1) * padding
    grid_w = ncol * w + (ncol + 1) * padding
    grid = np.full((grid_h, grid_w, c), pad_value, dtype=arr.dtype)

    for idx in range(n):
        r, cc = divmod(idx, ncol)
        y0 = padding + r * (h + padding)
        x0 = padding + cc * (w + padding)
        grid[y0:y0 + h, x0:x0 + w, :] = np.transpose(arr[idx], (1, 2, 0))
    return grid


def plot_image_grid(
    images: ArrayLike,
    *,
    nrow: int = 8,
    titles: Optional[Sequence[str]] = None,
    title: Optional[str] = None,
    norm_mode: str = "auto",
    cmap: str = "gray",
    save_path: Optional[str] = None,
    figsize: Optional[Tuple[float, float]] = None,
    show_axis: bool = False,
) -> Figure:
    """
    Show a grid of images. `titles` are per-image captions (drawn under each).
    """
    arr = _to_numpy(images)
    if arr.ndim == 3:
        arr = arr[:, None, :, :]
    n = arr.shape[0]
    ncol = math.ceil(n / nrow)
    figsize = figsize or (1.6 * ncol, 1.6 * nrow)
    fig, axes = plt.subplots(nrow, ncol, figsize=figsize, squeeze=False)

    for i in range(nrow * ncol):
        ax = axes[i // ncol, i % ncol]
        ax.axis("off")
        if i >= n:
            continue
        img = _to_image_array(arr[i])
        img = _normalize_for_display(img, norm_mode)
        if img.shape[-1] == 1:
            ax.imshow(img[..., 0], cmap=cmap, vmin=0, vmax=1)
        else:
            ax.imshow(img)
        if titles and i < len(titles):
            ax.set_title(titles[i], fontsize=8)

    if title:
        fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    if save_path:
        save_figure(fig, save_path)
    return fig


def plot_image_comparison(
    rows: Dict[str, ArrayLike],
    *,
    num_cols: int = 8,
    norm_mode: str = "auto",
    save_path: Optional[str] = None,
    figsize: Optional[Tuple[float, float]] = None,
) -> Figure:
    """
    Show several batches of images side by side. Useful for
    `{"target": x0, "predicted x0": x0_hat, "noisy": x_t}` comparisons.
    """
    names = list(rows.keys())
    nrows = len(names)
    ncols = num_cols
    figsize = figsize or (1.6 * ncols, 1.6 * nrows + 0.4)
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False)

    for r, name in enumerate(names):
        imgs = _to_numpy(rows[name])
        if imgs.ndim == 3:
            imgs = imgs[:, None, :, :]
        for c in range(ncols):
            ax = axes[r, c]
            ax.axis("off")
            if c < imgs.shape[0]:
                img = _to_image_array(imgs[c])
                img = _normalize_for_display(img, norm_mode)
                if img.shape[-1] == 1:
                    ax.imshow(img[..., 0], cmap="gray", vmin=0, vmax=1)
                else:
                    ax.imshow(img)
            if c == 0:
                ax.set_ylabel(name)
                ax.axis("on")
                ax.set_xticks([]); ax.set_yticks([])
                ax.set_title(name, fontsize=9)
    fig.tight_layout()
    if save_path:
        save_figure(fig, save_path)
    return fig


def plot_noise_schedule(
    betas: ArrayLike,
    *,
    alphas_cumprod: Optional[ArrayLike] = None,
    snr: Optional[ArrayLike] = None,
    save_path: Optional[str] = None,
    figsize: Tuple[float, float] = (12, 3.6),
) -> Figure:
    """
    Plot beta_t, alpha_bar_t, and optionally SNR_t = alpha_bar / (1 - alpha_bar).
    """
    betas = _to_numpy(betas)
    T = len(betas)
    t = np.arange(T)

    if alphas_cumprod is None:
        alphas_cumprod = np.cumprod(1.0 - betas)
    else:
        alphas_cumprod = _to_numpy(alphas_cumprod)

    if snr is None:
        ab = np.clip(alphas_cumprod, 1e-8, 1 - 1e-8)
        snr = ab / (1 - ab)
    else:
        snr = _to_numpy(snr)

    fig, axes = plt.subplots(1, 3, figsize=figsize)
    axes[0].plot(t, betas, color="C0")
    axes[0].set_title(r"$\beta_t$")
    axes[0].set_xlabel("t")

    axes[1].plot(t, alphas_cumprod, color="C1")
    axes[1].set_title(r"$\bar{\alpha}_t = \prod_s (1-\beta_s)$")
    axes[1].set_xlabel("t")

    axes[2].plot(t, snr, color="C2")
    axes[2].set_yscale("log")
    axes[2].set_title(r"SNR$_t = \bar{\alpha}_t / (1-\bar{\alpha}_t)$")
    axes[2].set_xlabel("t")

    fig.tight_layout()
    if save_path:
        save_figure(fig, save_path)
    return fig


def plot_forward_diffusion(
    x0: ArrayLike,
    q_sample_fn,
    timesteps: Sequence[int],
    *,
    num_images: int = 4,
    norm_mode: str = "auto",
    save_path: Optional[str] = None,
    figsize: Optional[Tuple[float, float]] = None,
) -> Figure:
    """
    Visualize q(x_t | x_0) for a fixed x0 across `timesteps`.

    `q_sample_fn(x0, t)` should return x_t (same shape as x0).
    """
    x0_arr = _to_numpy(x0)
    if x0_arr.ndim == 3:
        x0_arr = x0_arr[None]
    x0_arr = x0_arr[:num_images]

    nrows = len(timesteps)
    ncols = x0_arr.shape[0]
    figsize = figsize or (1.6 * ncols, 1.6 * nrows + 0.5)
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False)

    for r, tval in enumerate(timesteps):
        xt = q_sample_fn(x0_arr, tval)
        xt = _to_numpy(xt)
        for c in range(ncols):
            ax = axes[r, c]
            ax.axis("off")
            img = _to_image_array(xt[c])
            img = _normalize_for_display(img, norm_mode)
            if img.shape[-1] == 1:
                ax.imshow(img[..., 0], cmap="gray", vmin=0, vmax=1)
            else:
                ax.imshow(img)
            if c == 0:
                ax.set_title(f"t={tval}", fontsize=9)
    if save_path:
        save_figure(fig, save_path)
    return fig


def plot_denoising_trajectory(
    trajectory: Sequence[ArrayLike],
    *,
    sample_index: int = 0,
    timesteps: Optional[Sequence[int]] = None,
    norm_mode: str = "auto",
    save_path: Optional[str] = None,
    figsize: Optional[Tuple[float, float]] = None,
) -> Figure:
    """
    One row of images showing a single sample as it gets denoised.

    `trajectory`: list of batches, each (N, C, H, W), in reverse-diffusion order
                  (t = T-1, ..., 0).
    """
    n = len(trajectory)
    figsize = figsize or (1.6 * n, 1.8)
    fig, axes = plt.subplots(1, n, figsize=figsize, squeeze=False)

    for i, batch in enumerate(trajectory):
        arr = _to_numpy(batch)
        if arr.ndim == 3:
            arr = arr[None]
        img = _to_image_array(arr[sample_index])
        img = _normalize_for_display(img, norm_mode)
        ax = axes[0, i]
        ax.axis("off")
        if img.shape[-1] == 1:
            ax.imshow(img[..., 0], cmap="gray", vmin=0, vmax=1)
        else:
            ax.imshow(img)
        label = f"t={timesteps[i]}" if timesteps else f"step {i}"
        ax.set_title(label, fontsize=8)

    fig.tight_layout()
    if save_path:
        save_figure(fig, save_path)
    return fig


def plot_noise_prediction(
    x_t: ArrayLike,
    noise_true: ArrayLike,
    noise_pred: ArrayLike,
    *,
    num_images: int = 4,
    norm_mode: str = "auto",
    save_path: Optional[str] = None,
) -> Figure:
    """
    Compare x_t, true noise, predicted noise, and the residual
    (noise_true - noise_pred) for a few samples.
    """
    def _first_n(a, n):
        a = _to_numpy(a)
        if a.ndim == 3:
            a = a[None]
        return a[:n]

    xt = _first_n(x_t, num_images)
    nt = _first_n(noise_true, num_images)
    npr = _first_n(noise_pred, num_images)
    residual = nt - npr

    rows = {
        "x_t": xt,
        "noise (true)": nt,
        "noise (pred)": npr,
        "residual": residual,
    }
    fig = plot_image_comparison(
        rows, num_cols=num_images, norm_mode=norm_mode, save_path=save_path,
    )
    return fig


def plot_histograms(
    arrays: Dict[str, ArrayLike],
    *,
    bins: int = 64,
    logy: bool = False,
    title: str = "Distributions",
    save_path: Optional[str] = None,
    figsize: Tuple[float, float] = (8, 4.5),
) -> Figure:
    """Overlaid histograms for comparing value distributions (e.g. activations)."""
    fig, ax = plt.subplots(figsize=figsize)
    for name, arr in arrays.items():
        a = _to_numpy(arr).ravel()
        a = a[np.isfinite(a)]
        ax.hist(a, bins=bins, alpha=0.5, label=name, density=True)
    if logy:
        ax.set_yscale("log")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    if save_path:
        save_figure(fig, save_path)
    return fig


def plot_pixel_stats(
    images: ArrayLike,
    *,
    save_path: Optional[str] = None,
    figsize: Tuple[float, float] = (10, 3.5),
) -> Figure:
    """
    Per-channel mean/std/percentiles across an image batch.
    Useful for spotting broken normalization or NaN samples.
    """
    arr = _to_numpy(images)
    if arr.ndim == 4:
        # (N, C, H, W) -> (C, N*H*W)
        arr = arr.reshape(arr.shape[1], -1)
    elif arr.ndim == 3:
        arr = arr.reshape(1, -1)
    else:
        arr = arr.reshape(1, -1)

    ch = arr.shape[0]
    fig, axes = plt.subplots(1, 3, figsize=figsize)
    for c in range(ch):
        x = arr[c]
        x = x[np.isfinite(x)]
        if x.size == 0:
            continue
        axes[0].hist(x, bins=80, alpha=0.5, label=f"ch{c}", density=True)
        axes[1].bar(c, float(np.mean(x)), yerr=float(np.std(x)), capsize=4)
        pcts = np.percentile(x, [1, 5, 50, 95, 99])
        axes[2].plot(["p1", "p5", "p50", "p95", "p99"], pcts, marker="o")
    axes[0].set_title("pixel histogram")
    axes[1].set_title("mean ± std")
    axes[2].set_title("percentiles")
    fig.tight_layout()
    if save_path:
        save_figure(fig, save_path)
    return fig


def plot_gradient_norms(
    grad_norms: Dict[str, ArrayLike],
    *,
    logy: bool = True,
    title: str = "Gradient norms per layer",
    save_path: Optional[str] = None,
    figsize: Tuple[float, float] = (10, 5),
) -> Figure:
    """
    Input: dict {layer_name: sequence_of_norms_over_time}.
    """
    fig, ax = plt.subplots(figsize=figsize)
    for name, seq in grad_norms.items():
        y = _to_numpy(seq)
        ax.plot(np.arange(len(y)), y, label=name, alpha=0.8)
    if logy:
        ax.set_yscale("log")
    ax.set_xlabel("step")
    ax.set_ylabel("grad norm")
    ax.set_title(title)
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    if save_path:
        save_figure(fig, save_path)
    return fig


def plot_weight_histograms(
    named_parameters,
    *,
    max_plots: int = 12,
    bins: int = 64,
    save_path: Optional[str] = None,
    figsize: Optional[Tuple[float, float]] = None,
) -> Figure:
    """
    Histograms of all model weights. `named_parameters` is an iterable of
    (name, tensor) — e.g. `model.named_parameters()`.
    """
    params = [(n, _to_numpy(p).ravel()) for n, p in named_parameters][:max_plots]
    n = len(params)
    ncols = min(4, n)
    nrows = math.ceil(n / ncols)
    figsize = figsize or (3 * ncols, 2.2 * nrows)
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False)
    for i, (name, p) in enumerate(params):
        ax = axes[i // ncols, i % ncols]
        ax.hist(p, bins=bins, color="C0", alpha=0.8)
        ax.set_title(name, fontsize=7)
    for j in range(n, nrows * ncols):
        axes[j // ncols, j % ncols].axis("off")
    fig.tight_layout()
    if save_path:
        save_figure(fig, save_path)
    return fig


def plot_lr_schedule(
    lrs: ArrayLike,
    *,
    logy: bool = True,
    title: str = "Learning-rate schedule",
    save_path: Optional[str] = None,
    figsize: Tuple[float, float] = (8, 3.5),
) -> Figure:
    y = _to_numpy(lrs)
    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(np.arange(len(y)), y)
    if logy:
        ax.set_yscale("log")
    ax.set_xlabel("step")
    ax.set_ylabel("lr")
    ax.set_title(title)
    fig.tight_layout()
    if save_path:
        save_figure(fig, save_path)
    return fig


def plot_scatter_matrix(
    points: Dict[str, ArrayLike],
    *,
    xlabel: str = "x",
    ylabel: str = "y",
    title: str = "",
    save_path: Optional[str] = None,
    figsize: Tuple[float, float] = (6, 5),
) -> Figure:
    """Plot (x, y) pairs for several labelled groups. Each value = (N, 2) or (2, N)."""
    fig, ax = plt.subplots(figsize=figsize)
    for name, pts in points.items():
        a = _to_numpy(pts)
        if a.shape[0] != 2 and a.shape[1] == 2:
            a = a.T
        ax.scatter(a[0], a[1], s=6, alpha=0.6, label=name)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    if save_path:
        save_figure(fig, save_path)
    return fig


def plot_training_dashboard(
    log_source: Union[str, Dict[str, ArrayLike]],
    *,
    loss_keys: Optional[Sequence[str]] = None,
    metric_keys: Optional[Sequence[str]] = None,
    lr_key: Optional[str] = "lr",
    smooth_weight: float = 0.9,
    title: str = "Training dashboard",
    save_path: Optional[str] = None,
    figsize: Tuple[float, float] = (14, 7),
) -> Figure:
    """
    Composite figure: losses (top-left), metrics (top-right),
    LR schedule (bottom-left), pixel stats-style summary of all keys (bottom-right).

    `log_source` = logger CSV/JSON path or dict of arrays.
    """
    if isinstance(log_source, str):
        data = (load_logger_json(log_source) if log_source.endswith(".json")
                else load_logger_csv(log_source))
    else:
        data = {k: _to_numpy(v) for k, v in log_source.items()}

    if loss_keys is None:
        loss_keys = [k for k in data if "loss" in k.lower()]
    if metric_keys is None:
        metric_keys = [k for k in data if k not in (loss_keys or []) and k != lr_key]

    fig = plt.figure(figsize=figsize)
    gs = GridSpec(2, 2, figure=fig, hspace=0.35, wspace=0.25)

    # Losses
    ax0 = fig.add_subplot(gs[0, 0])
    for k in loss_keys or []:
        y = data[k]
        ax0.plot(np.arange(len(y)), y, alpha=0.25)
        ax0.plot(np.arange(len(y)), smooth(y, smooth_weight), label=k)
    ax0.set_title("Losses")
    ax0.set_xlabel("step")
    if loss_keys:
        ax0.legend(fontsize=8)

    # Metrics
    ax1 = fig.add_subplot(gs[0, 1])
    for k in metric_keys or []:
        y = data[k]
        ax1.plot(np.arange(len(y)), smooth(y, smooth_weight), label=k)
    ax1.set_title("Metrics")
    ax1.set_xlabel("step")
    if metric_keys:
        ax1.legend(fontsize=8)

    # LR
    ax2 = fig.add_subplot(gs[1, 0])
    if lr_key and lr_key in data:
        ax2.plot(data[lr_key])
        ax2.set_yscale("log")
        ax2.set_title("Learning rate")
        ax2.set_xlabel("step")
    else:
        ax2.axis("off")

    # Overview of all keys as sparklines
    ax3 = fig.add_subplot(gs[1, 1])
    all_keys = list(data.keys())
    n = len(all_keys)
    if n:
        for i, k in enumerate(all_keys):
            y = smooth(data[k], smooth_weight)
            y = y / (np.nanmax(np.abs(y)) + 1e-8)
            ax3.plot(y + i * 2, label=k, lw=0.9)
        ax3.set_yticks([2 * i for i in range(n)])
        ax3.set_yticklabels(all_keys, fontsize=6)
        ax3.set_title("All signals (normalized)")
    else:
        ax3.axis("off")

    fig.suptitle(title, fontsize=14)
    if save_path:
        save_figure(fig, save_path)
    return fig



if __name__ == "__main__":
    set_style()

    # Simple curves
    steps = 1000
    fake = {
        "loss": np.exp(-np.linspace(0, 3, steps)) + 0.02 * np.random.randn(steps),
        "mse":  np.exp(-np.linspace(0, 3, steps)) + 0.03 * np.random.randn(steps),
        "lr":   np.linspace(1e-4, 1e-5, steps),
    }
    save_figure(plot_training_curves(fake, smooth_weight=0.9),
                "outputs/demo_curves.png")
    save_figure(plot_losses({"loss": fake["loss"], "mse": fake["mse"]}),
                "outputs/demo_losses.png")

    # Fake image grid
    imgs = np.random.rand(16, 1, 28, 28)
    save_figure(plot_image_grid(imgs, nrow=4, title="Random images"),
                "outputs/demo_grid.png")

    # Noise schedule
    T = 1000
    betas = np.linspace(1e-4, 0.02, T)
    save_figure(plot_noise_schedule(betas), "outputs/demo_schedule.png")

    # Dashboard
    save_figure(plot_training_dashboard(fake), "outputs/demo_dashboard.png")

    print("Wrote demo figures to ./outputs/")