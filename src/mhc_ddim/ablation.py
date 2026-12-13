"""
Hyperparameter Sweep for Manifold Constrained Hyper Connections (MCHC) in DDPMs.

This module provides a high-level utility to systematically explore the hyperparameter
space of the MCHC mechanism (num_streams, sinkhorn_iters, sinkhorn_temp) by evaluating
manifold stability metrics on a single micro-batch.

The core metric is **`drift`** (ratio of deep-layer to shallow-layer constraint strength),
where a value of **1.0 indicates perfect manifold isometry preservation** across the
denoising trajectory (t=T -> t=0).

Typical Usage:
    >>> from sweep import run_sweep
    >>> import torch
    >>>
    >>> # 1. Prepare a representative batch (on device)
    >>> device = "cuda"
    >>> x = torch.randn(8, 3, 32, 32, device=device)
    >>> t = torch.randint(0, 1000, (8,), device=device)
    >>>
    >>> # 2. Run sweep
    >>> df = run_sweep(
    ...     x, t,
    ...     image_size=32,
    ...     num_channels=128,
    ...     num_res_blocks=2,
    ...     streams=(2, 4),
    ...     iters=(10, 20),
    ...     temps=(0.5, 1.0, 2.0),
    ... )
    >>>
    >>> # 3. Inspect best configs (drift ~ 1.0, low r_std)
    >>> print(df.head(5))
    >>> best_config = df.iloc[0]

Dependencies:
    - torch
    - pandas
    - numpy
    - .model_factory.build_model
    - .collect_stats.collect_stats
"""

from __future__ import annotations

import itertools
import logging
import warnings
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd
import torch
from torch import Tensor

from .model_factory import build_model
from .collect_stats import collect_stats

# -----------------------------------------------------------------------------
# Logging Configuration
# -----------------------------------------------------------------------------
logger = logging.getLogger(__name__)
# Default handler setup for standalone usage; library users should configure root logger.
if not logger.hasHandlers():
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("[%(levelname)s] %(name)s: %(message)s"))
    logger.addHandler(_handler)
    logger.setLevel(logging.INFO)

# -----------------------------------------------------------------------------
# Configuration Dataclasses (Optional but recommended for complex sweeps)
# -----------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SweepConfig:
    """Immutable configuration for the hyperparameter search space."""

    streams: tuple[int, ...] = (2, 4, 8)
    """Number of parallel manifold streams (hyper-connections) to test."""
    iters: tuple[int, ...] = (5, 10, 20, 40)
    """Sinkhorn algorithm iteration counts (constraint fidelity)."""
    temps: tuple[float, ...] = (0.5, 1.0, 2.0)
    """Sinkhorn temperatures / entropic regularization (constraint hardness)."""
    include_baseline: bool = True
    """Whether to run the non-MHC baseline (standard UNet) for comparison."""
    progress: bool = True
    """Whether to log progress to stdout via logger.info."""


@dataclass(frozen=True, slots=True)
class ModelArchConfig:
    """Immutable configuration for the model architecture (fixed during sweep)."""

    image_size: int
    num_channels: int
    num_res_blocks: int


@dataclass(frozen=True, slots=True)
class RunResult:
    """Structured result container for a single sweep run."""

    config: str
    num_streams: int
    sinkhorn_iters: int
    sinkhorn_temp: float
    r_mean: float
    r_std: float
    r_first: float
    r_last: float
    drift: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "config": self.config,
            "num_streams": self.num_streams,
            "sinkhorn_iters": self.sinkhorn_iters,
            "sinkhorn_temp": self.sinkhorn_temp,
            "r_mean": self.r_mean,
            "r_std": self.r_std,
            "r_first": self.r_first,
            "r_last": self.r_last,
            "drift": self.drift,
        }


# -----------------------------------------------------------------------------
# Core Logic
# -----------------------------------------------------------------------------


def _validate_inputs(x: Tensor, t: Tensor) -> torch.device:
    """Validates input tensors and returns the target device."""
    if not isinstance(x, Tensor) or not isinstance(t, Tensor):
        raise TypeError("Inputs `x` and `t` must be torch.Tensor instances.")
    if x.device != t.device:
        raise ValueError(f"Device mismatch: x on {x.device}, t on {t.device}. They must match.")
    if x.ndim != 4:
        raise ValueError(f"Input `x` must be 4D (B, C, H, W), got {x.shape}.")
    if t.ndim != 1 or t.shape[0] != x.shape[0]:
        raise ValueError(f"Timestep `t` must be 1D with batch size {x.shape[0]}, got {t.shape}.")
    return x.device


def _aggregate_metrics(ratios: np.ndarray) -> dict[str, float]:
    """
    Computes stability metrics from the per-layer ratio trajectory.

    Args:
        ratios: 1D array of constraint ratios (one per MCHC layer / depth step).

    Returns:
        Dictionary with r_mean, r_std, r_first, r_last, drift.
    """
    if ratios.size == 0:
        warnings.warn("collect_stats returned empty 'ratio' array. Returning NaNs.", UserWarning, stacklevel=2)
        return {k: float("nan") for k in ("r_mean", "r_std", "r_first", "r_last", "drift")}

    r_first = float(ratios[0])
    r_last = float(ratios[-1])
    # drift = r_last / r_first. Epsilon prevents div/zero if r_first is exactly 0.
    drift = float(r_last / (r_first + 1e-12))

    return {
        "r_mean": float(ratios.mean()),
        "r_std": float(ratios.std()),
        "r_first": r_first,
        "r_last": r_last,
        "drift": drift,
    }


def _one_run(
    use_mhc: bool,
    *,
    arch: ModelArchConfig,
    num_streams: int,
    sinkhorn_iters: int,
    sinkhorn_temp: float,
    x: Tensor,
    t: Tensor,
    device: torch.device,
) -> dict[str, float]:
    """
    Executes a single forward/backward pass for a specific configuration.

    This function constructs a *fresh* model instance (random weights) to ensure
    fair comparison across configurations. It relies on `collect_stats` to run
    the forward/backward pass and hook internal layers.

    Args:
        use_mhc: If False, runs baseline (standard UNet). MCHC args ignored but required by build_model signature.
        arch: Fixed architecture parameters.
        num_streams: Number of parallel manifold streams (S).
        sinkhorn_iters: Sinkhorn iterations (K).
        sinkhorn_temp: Sinkhorn temperature (tau).
        x: Input batch (noisy latents).
        t: Timestep batch.
        device: Target compute device.

    Returns:
        Dictionary of aggregated metrics (r_mean, r_std, r_first, r_last, drift).
    """
    model = build_model(
        use_mhc=use_mhc,
        image_size=arch.image_size,
        num_channels=arch.num_channels,
        num_res_blocks=arch.num_res_blocks,
        num_streams=num_streams,
        sinkhorn_iters=sinkhorn_iters,
        sinkhorn_temp=sinkhorn_temp,
        device=device,
    )

    # collect_stats is expected to:
    # 1. Register forward/backward hooks on MCHC layers.
    # 2. Run model(x, t) -> loss -> loss.backward().
    # 3. Return DataFrame with column 'ratio' (len = num_mhc_layers).
    df = collect_stats(model, x, t)

    if "ratio" not in df.columns:
        raise RuntimeError("collect_stats returned DataFrame missing required 'ratio' column.")

    ratios = df["ratio"].to_numpy(dtype=np.float64)  # Use float64 for reduction stability
    return _aggregate_metrics(ratios)


# -----------------------------------------------------------------------------
# Public API
# -----------------------------------------------------------------------------


def run_sweep(
    x: Tensor,
    t: Tensor,
    *,
    image_size: int,
    num_channels: int,
    num_res_blocks: int,
    streams: tuple[int, ...] = (2, 4, 8),
    iters: tuple[int, ...] = (5, 10, 20, 40),
    temps: tuple[float, ...] = (0.5, 1.0, 2.0),
    include_baseline: bool = True,
    progress: bool = True,
) -> pd.DataFrame:
    """
    Runs a full grid search over MCHC hyperparameters (streams, iters, temps).

    Evaluates each configuration by initializing a fresh model, running a single
    batch through `collect_stats`, and computing manifold stability metrics.
    Results are returned as a DataFrame sorted by `drift` (ascending), so the
    most stable configurations (drift ~ 1.0) appear first.

    Args:
        x: Input tensor (B, C, H, W). **Must be on target device.**
        t: Timestep tensor (B,). **Must be on same device as `x`.**
        image_size: Spatial resolution (H=W).
        num_channels: Base channel width of UNet.
        num_res_blocks: Number of residual blocks per resolution level.
        streams: Tuple of `num_streams` values to test (S).
        iters: Tuple of `sinkhorn_iters` values to test (K).
        temps: Tuple of `sinkhorn_temp` values to test (tau).
        include_baseline: If True, runs a `use_mhc=False` baseline first.
        progress: If True, logs each configuration result via `logger.info`.

    Returns:
        pd.DataFrame: Columns:
            - config (str): Human readable label.
            - num_streams (int): S (1 for baseline).
            - sinkhorn_iters (int): K (0 for baseline).
            - sinkhorn_temp (float): tau (0.0 for baseline).
            - r_mean (float): Mean constraint ratio across layers.
            - r_std (float): Std dev of ratio (consistency).
            - r_first (float): Ratio at first MCHC layer (shallow/noisy).
            - r_last (float): Ratio at last MCHC layer (deep/clean).
            - drift (float): r_last / r_first. **Primary sort key. Target ~1.0.**

    Raises:
        ValueError: If input tensors have incorrect shapes or device mismatch.
        RuntimeError: If `collect_stats` fails or returns invalid data.

    Example:
        >>> df = run_sweep(x, t, image_size=32, num_channels=128, num_res_blocks=2)
        >>> best = df.iloc[0]
        >>> print(f"Best: S={best.num_streams}, K={best.sinkhorn_iters}, tau={best.sinkhorn_temp:.1f}")
    """
    device = _validate_inputs(x, t)
    arch = ModelArchConfig(image_size, num_channels, num_res_blocks)

    rows: list[dict[str, Any]] = []

    # -------------------------------------------------------------------------
    # 1. Baseline Run (Standard DDPM UNet, no Manifold Constraints)
    # -------------------------------------------------------------------------
    if include_baseline:
        logger.info("Running baseline (use_mhc=False)...")
        metrics = _one_run(
            use_mhc=False,
            arch=arch,
            num_streams=1,  # Dummy values for signature compatibility
            sinkhorn_iters=20,
            sinkhorn_temp=1.0,
            x=x,
            t=t,
            device=device,
        )
        rows.append(
            {
                "config": "baseline",
                "num_streams": 1,
                "sinkhorn_iters": 0,  # Explicit 0 for filtering
                "sinkhorn_temp": 0.0,
                **metrics,
            }
        )
        if progress:
            logger.info(
                "Baseline: r_mean=%.4f  drift=%.3f  r_std=%.4f",
                metrics["r_mean"],
                metrics["drift"],
                metrics["r_std"],
            )

    # -------------------------------------------------------------------------
    # 2. MCHC Grid Search
    # -------------------------------------------------------------------------
    combos = list(itertools.product(streams, iters, temps))
    total = len(combos)
    logger.info("Starting MCHC sweep over %d configurations...", total)

    for idx, (s, it, tau) in enumerate(combos, 1):
        metrics = _one_run(
            use_mhc=True,
            arch=arch,
            num_streams=s,
            sinkhorn_iters=it,
            sinkhorn_temp=tau,
            x=x,
            t=t,
            device=device,
        )

        config_str = f"mhc s={s} iters={it} T={tau}"
        row = {
            "config": config_str,
            "num_streams": s,
            "sinkhorn_iters": it,
            "sinkhorn_temp": tau,
            **metrics,
        }
        rows.append(row)

        if progress:
            logger.info(
                "[%d/%d] %s: r_mean=%.4f  drift=%.3f  r_std=%.4f",
                idx,
                total,
                config_str,
                metrics["r_mean"],
                metrics["drift"],
                metrics["r_std"],
            )

    # -------------------------------------------------------------------------
    # 3. Compile & Sort Results
    # -------------------------------------------------------------------------
    df = pd.DataFrame(rows)
    # Sort by drift ascending (closest to 1.0 is best stability).
    # We sort by absolute distance from 1.0 to catch both collapse (<1) and explosion (>1).
    df["drift_dist"] = (df["drift"] - 1.0).abs()
    df = df.sort_values(["drift_dist", "r_std"]).drop(columns="drift_dist").reset_index(drop=True)

    return df


# -----------------------------------------------------------------------------
# CLI Entry Point (Optional: allows `python -m sweep ...`)
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Run MCHC Hyperparameter Sweep")
    parser.add_argument("--batch-size", type=int, default=8, help="Micro-batch size for sweep.")
    parser.add_argument("--image-size", type=int, default=32, help="Image resolution.")
    parser.add_argument("--channels", type=int, default=128, help="Base channels.")
    parser.add_argument("--blocks", type=int, default=2, help="Res blocks per level.")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--streams", type=str, default="2,4,8", help="Comma separated streams.")
    parser.add_argument("--iters", type=str, default="5,10,20,40", help="Comma separated iters.")
    parser.add_argument("--temps", type=str, default="0.5,1.0,2.0", help="Comma separated temps.")
    parser.add_argument("--output", type=str, default="sweep_results.csv", help="Output CSV path.")
    parser.add_argument("--no-baseline", action="store_true", help="Skip baseline run.")
    args = parser.parse_args()

    # Parse tuples
    def parse_tuple(s: str, cast: type) -> tuple:
        return tuple(cast(v.strip()) for v in s.split(","))

    streams_t = parse_tuple(args.streams, int)
    iters_t = parse_tuple(args.iters, int)
    temps_t = parse_tuple(args.temps, float)

    # Setup dummy data (replace with real data loader in production)
    torch.manual_seed(42)
    x = torch.randn(args.batch_size, 3, args.image_size, args.image_size, device=args.device)
    t = torch.randint(0, 1000, (args.batch_size,), device=args.device)

    print(f"Running sweep on {args.device}...")
    df = run_sweep(
        x,
        t,
        image_size=args.image_size,
        num_channels=args.channels,
        num_res_blocks=args.blocks,
        streams=streams_t,
        iters=iters_t,
        temps=temps_t,
        include_baseline=not args.no_baseline,
        progress=True,
    )

    df.to_csv(args.output, index=False)
    print(f"\nResults saved to {args.output}")
    print("\nTop 5 Configurations:")
    print(df.head().to_markdown(index=False))