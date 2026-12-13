"""
Activation Statistics Collection & Comparison for MHC-UNet vs Baseline UNet.

This module provides instrumentation utilities to diagnose the behavioral differences
between a standard Residual U-Net and a Manifold Constrained Hyper-Connection (MHC) U-Net.

Core Workflow:
    1.  **Instrument**  : `enable_stats(model, True)` attaches hooks/flags to ResBlock/MHCResBlock.
    2.  **Execute**     : `collect_stats(model, x, t)` runs a clean `eval()` + `no_grad()` forward pass.
    3.  **Harvest**     : Extracts `layer.stats` dicts in **strict execution order** (Input → Middle → Output).
    4.  **Align & Diff**: `compare(baseline_df, mhc_df)` aligns by depth index and computes side-by-side metrics.
    5.  **Report**      : `print_comparison()` pretty-prints the critical ratios.

Architecture Assumptions (Hardcoded Topology):
    The model *must* follow the OpenAI Guided-Diffusion UNet structure:
        model.input_blocks  : List[List[nn.Module]]  # Downsampling stages
        model.middle_block  : List[nn.Module]        # Bottleneck
        model.output_blocks : List[List[nn.Module]]  # Upsampling stages

    Only instances of `ResBlock` or `MHCResBlock` (from `.unet`) are inspected.
    Other modules (Attention, Downsample, Upsample, Conv) are ignored.

Required Block Contract (ResBlock / MHCResBlock):
    When `block.collect_stats == True`, the block's `forward()` **must** populate
    `block.stats` (dict) with the following keys (preferred names listed first):

    Baseline ResBlock:
        - "ratio_rms" (float) : Primary metric (e.g., grad_norm_ratio or activation_ratio). Fallback: "ratio".
        - "out_rms"   (float) : Output activation RMS. Fallback: "out_norm".

    MHCResBlock (Additional):
        - "ratio_contrib_rms" (float) : Ratio attributable *only* to the hyper-connection path. Fallback: "ratio_contrib".
        - "M_minus_I"         (float) : Frobenius norm ||Coupling_Matrix - Identity||.
        - "sigma_min"         (float) : Minimum singular value of coupling matrix.
        - "sigma_max"         (float) : Maximum singular value of coupling matrix.
        - "cond"              (float) : Condition number (sigma_max / sigma_min).

Typical Usage:
    >>> from collect_stats import collect_stats, compare, print_comparison
    >>> from model_factory import build_model
    >>> import torch
    >>>
    >>> device = "cuda"
    >>> x = torch.randn(4, 3, 32, 32, device=device)
    >>> t = torch.randint(0, 1000, (4,), device=device)
    >>>
    >>> # 1. Build paired models (SAME architecture config)
    >>> base = build_model(use_mhc=False, image_size=32, num_channels=128, num_res_blocks=2, device=device)
    >>> mhc  = build_model(use_mhc=True,  image_size=32, num_channels=128, num_res_blocks=2,
    ...                    num_streams=4, sinkhorn_iters=20, sinkhorn_temp=1.0, device=device)
    >>>
    >>> # 2. Collect stats (no grad, eval mode)
    >>> df_base = collect_stats(base, x, t)
    >>> df_mhc  = collect_stats(mhc,  x, t)
    >>>
    >>> # 3. Compare & Print
    >>> cmp_df = compare(df_base, df_mhc)
    >>> print_comparison(cmp_df)
    >>> cmp_df.to_csv("layerwise_comparison.csv", index=False)

Dependencies:
    - torch
    - pandas
    - numpy
    - .unet.ResBlock, .unet.MHCResBlock
"""

from __future__ import annotations

import warnings
from typing import Any, Literal

import pandas as pd
import torch
from torch import Tensor, nn

# Local imports - ensure these exist in your package
from .unet import ResBlock, MHCResBlock

# -----------------------------------------------------------------------------
# Type Aliases & Constants
# -----------------------------------------------------------------------------
StageName = Literal["input_blocks", "middle", "output_blocks"]
StatsDict = dict[str, float]
BlockType = ResBlock | MHCResBlock

# Preferred column names (written by blocks) and their fallbacks (legacy support)
_COL_MAP = {
    "ratio_rms": "ratio",
    "out_rms": "out_norm",
    "ratio_contrib_rms": "ratio_contrib",
}

# -----------------------------------------------------------------------------
# Public API
# -----------------------------------------------------------------------------


def enable_stats(model: nn.Module, on: bool = True) -> None:
    """
    Toggle statistics collection on all ResBlock/MHCResBlock modules in the model.

    Modifies modules **in-place**. Recursively walks `model.modules()`.

    Args:
        model: The U-Net model (nn.Module).
        on: If True, enables `collect_stats` flag. If False, disables flag
            and **clears** the `stats` dictionary to free memory.

    Example:
        >>> enable_stats(model, True)   # Arm hooks
        >>> _ = model(x, t)             # Forward pass populates .stats
        >>> enable_stats(model, False)  # Disarm & cleanup
    """
    for module in model.modules():
        if isinstance(module, (ResBlock, MHCResBlock)):
            module.collect_stats = on
            if not on:
                # Clear buffer to prevent memory accumulation across runs
                module.stats = {}


def collect_stats(
    model: nn.Module,
    x: Tensor,
    timesteps: Tensor,
    y: Tensor | None = None,
) -> pd.DataFrame:
    """
    Run a single forward pass in `eval()`/`no_grad()` mode and harvest per-block statistics.

    Returns a DataFrame with **one row per ResBlock/MHCResBlock** in strict
    topological execution order (Input Blocks → Middle Block → Output Blocks).

    Args:
        model: The U-Net model. Must have attributes `input_blocks`, `middle_block`,
               `output_blocks` conforming to the standard topology.
        x: Input tensor (B, C, H, W). Device must match model.
        timesteps: Timestep tensor (B,). Device must match model.
        y: Optional class labels / conditioning (B,) or (B, ...).

    Returns:
        pd.DataFrame with columns:
            - All keys from `layer.stats` (e.g., ratio_rms, out_rms, sigma_min...).
            - `stage` (str): "input_blocks", "middle", or "output_blocks".
            - `block_idx` (int): Index of the sequence in that stage.
            - `layer_idx` (int): Index of the layer within the sequence.
            - `name` (str): Unique identifier "stage.block_idx.layer_idx".
            - `order` (int): Global execution index 0..N-1.

    Raises:
        AttributeError: If model lacks `input_blocks`, `middle_block`, or `output_blocks`.
        RuntimeError: If forward pass fails.

    Note:
        - Model mode (`train`/`eval`) is **restored** to original state via `finally` block.
        - Stats flags are **disabled and cleared** via `finally` block.
        - BatchNorm/Dropout behavior uses `eval()` statistics (running estimates).
    """
    # Validate model structure early
    required_attrs = ("input_blocks", "middle_block", "output_blocks")
    for attr in required_attrs:
        if not hasattr(model, attr):
            raise AttributeError(f"Model missing required attribute: '{attr}'. Expected standard UNet topology.")

    was_training = model.training
    enable_stats(model, True)

    try:
        model.eval()
        with torch.no_grad():
            # Forward pass populates layer.stats dictionaries
            _ = model(x, timesteps, y=y)

        rows: list[dict[str, Any]] = []

        # --- 1. Input Blocks (Downsampling Path) ---
        for bi, seq in enumerate(model.input_blocks):
            for li, layer in enumerate(seq):
                if isinstance(layer, (ResBlock, MHCResBlock)) and layer.stats:
                    row = dict(layer.stats)  # Copy the dict
                    row.update(
                        stage="input_blocks",
                        block_idx=bi,
                        layer_idx=li,
                        name=f"input_blocks.{bi}.{li}",
                    )
                    rows.append(row)

        # --- 2. Middle Block (Bottleneck) ---
        for li, layer in enumerate(model.middle_block):
            if isinstance(layer, (ResBlock, MHCResBlock)) and layer.stats:
                row = dict(layer.stats)
                row.update(
                    stage="middle",
                    block_idx=0,  # Middle is a single sequence
                    layer_idx=li,
                    name=f"middle.{li}",
                )
                rows.append(row)

        # --- 3. Output Blocks (Upsampling Path) ---
        for bi, seq in enumerate(model.output_blocks):
            for li, layer in enumerate(seq):
                if isinstance(layer, (ResBlock, MHCResBlock)) and layer.stats:
                    row = dict(layer.stats)
                    row.update(
                        stage="output_blocks",
                        block_idx=bi,
                        layer_idx=li,
                        name=f"output_blocks.{bi}.{li}",
                    )
                    rows.append(row)

        if not rows:
            warnings.warn(
                "collect_stats: No ResBlock/MHCResBlock with populated stats found. "
                "Check that blocks implement `collect_stats` flag and write to `self.stats`.",
                UserWarning,
                stacklevel=2,
            )

        df = pd.DataFrame(rows)
        df["order"] = range(len(df))  # Guarantees global sort order
        return df

    finally:
        # CRITICAL: Always cleanup, even if forward pass crashes
        enable_stats(model, False)
        model.train(was_training)


def compare(
    baseline_df: pd.DataFrame,
    mhc_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Align baseline and MHC DataFrames by **depth index (position)** and compute comparison metrics.

    Alignment Strategy:
        Assumes **identical topology** (same number of blocks in same order).
        Uses positional alignment `iloc[:n]` where `n = min(len(baseline), len(mhc))`.
        **Does NOT align by `name` column** (names might differ if topology differs slightly).

    Args:
        baseline_df: DataFrame from `collect_stats(baseline_model, ...)`.
        mhc_df: DataFrame from `collect_stats(mhc_model, ...)`.

    Returns:
        pd.DataFrame with columns:
            - `name`: Layer identifier (from baseline).
            - `baseline_r`: Baseline ratio (prefers 'ratio_rms', falls back to 'ratio').
            - `mhc_r`: MHC total ratio (prefers 'ratio_rms', falls back to 'ratio').
            - `mhc_contrib_r`: MHC hyper-connection contribution ratio (prefers 'ratio_contrib_rms').
            - `baseline_out_norm`: Baseline output RMS (prefers 'out_rms').
            - `mhc_out_norm`: MHC output RMS (prefers 'out_rms').
            - `baseline_M_minus_I`: Baseline ||M-I|| (usually NaN).
            - `mhc_M_minus_I`: MHC ||Coupling - I||_F.
            - `mhc_sigma_min`: MHC min singular value of coupling.
            - `mhc_sigma_max`: MHC max singular value of coupling.
            - `mhc_cond`: MHC condition number (sigma_max / sigma_min).

    Missing columns in source DataFrames are filled with `NaN`.
    """
    n = min(len(baseline_df), len(mhc_df))
    if n == 0:
        return pd.DataFrame()

    base = baseline_df.iloc[:n].reset_index(drop=True)
    mhc = mhc_df.iloc[:n].reset_index(drop=True)

    def _col(df: pd.DataFrame, primary: str, fallback: str | None = None) -> pd.Series:
        """Safely extract column with fallback, returning NaN series if both missing."""
        if primary in df.columns:
            return df[primary]
        if fallback is not None and fallback in df.columns:
            return df[fallback]
        # Return NaN series of correct length and float dtype
        return pd.Series([float("nan")] * n, dtype=float, index=range(n))

    out = pd.DataFrame({
        "name": base["name"],  # Use baseline names as reference
        "baseline_r": _col(base, "ratio_rms", "ratio"),
        "mhc_r": _col(mhc, "ratio_rms", "ratio"),
        "mhc_contrib_r": _col(mhc, "ratio_contrib_rms", "ratio_contrib"),
        "baseline_out_norm": _col(base, "out_rms", "out_norm"),
        "mhc_out_norm": _col(mhc, "out_rms", "out_norm"),
        "baseline_M_minus_I": _col(base, "M_minus_I"),
        "mhc_M_minus_I": _col(mhc, "M_minus_I"),
        "mhc_sigma_min": _col(mhc, "sigma_min"),
        "mhc_sigma_max": _col(mhc, "sigma_max"),
        "mhc_cond": _col(mhc, "cond"),
    })
    return out


def print_comparison(cmp_df: pd.DataFrame, floatfmt: str = ".5f") -> None:
    """
    Print a formatted side-by-side comparison table to stdout.

    Args:
        cmp_df: DataFrame returned by `compare()`.
        floatfmt: Python format specifier for floats (e.g., ".4f", ".3e").
    """
    if cmp_df.empty:
        print("Comparison DataFrame is empty.")
        return

    header = f"{'layer':<30}{'baseline r':>14}{'mHC r':>14}{'mHC contrib':>15}"
    sep = "-" * len(header)
    print(f"\n{header}")
    print(sep)

    for _, row in cmp_df.iterrows():
        name = row["name"]
        b_r = row["baseline_r"]
        m_r = row["mhc_r"]
        c_r = row["mhc_contrib_r"]

        # Format handling for NaN/None
        def fmt(val: float) -> str:
            return f"{val:{floatfmt}}" if pd.notna(val) else "   -   "

        # Truncate long names for display
        display_name = name if len(name) <= 28 else name[:25] + "..."

        print(f"{display_name:<30}{fmt(b_r):>14}{fmt(m_r):>14}{fmt(c_r):>15}")

    print(sep)


# -----------------------------------------------------------------------------
# Convenience: CLI Entry Point for Quick Debugging
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    """
    Usage: python -m collect_stats [--bs 4] [--size 32] [--channels 128] [--blocks 2]
    Runs a quick sanity check comparing a baseline vs MHC model on random noise.
    """
    import argparse

    parser = argparse.ArgumentParser(description="Quick MHC vs Baseline Stat Comparison")
    parser.add_argument("--bs", type=int, default=4, help="Batch size")
    parser.add_argument("--size", type=int, default=32, help="Image size")
    parser.add_argument("--channels", type=int, default=128, help="Base channels")
    parser.add_argument("--blocks", type=int, default=2, help="Res blocks per level")
    parser.add_argument("--streams", type=int, default=4, help="MHC num_streams")
    parser.add_argument("--iters", type=int, default=20, help="MHC sinkhorn_iters")
    parser.add_argument("--temp", type=float, default=1.0, help="MHC sinkhorn_temp")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    # Lazy import to avoid circular deps if this file is imported elsewhere
    from .model_factory import build_model

    print(f"Device: {args.device}")
    x = torch.randn(args.bs, 3, args.size, args.size, device=args.device)
    t = torch.randint(0, 1000, (args.bs,), device=args.device)

    print("Building Baseline...")
    base = build_model(
        use_mhc=False,
        image_size=args.size,
        num_channels=args.channels,
        num_res_blocks=args.blocks,
        device=args.device,
    )

    print("Building MHC...")
    mhc = build_model(
        use_mhc=True,
        image_size=args.size,
        num_channels=args.channels,
        num_res_blocks=args.blocks,
        num_streams=args.streams,
        sinkhorn_iters=args.iters,
        sinkhorn_temp=args.temp,
        device=args.device,
    )

    print("Collecting Baseline Stats...")
    df_base = collect_stats(base, x, t)

    print("Collecting MHC Stats...")
    df_mhc = collect_stats(mhc, x, t)

    print(f"Baseline blocks: {len(df_base)}, MHC blocks: {len(df_mhc)}")

    cmp_df = compare(df_base, df_mhc)
    print_comparison(cmp_df)

    # Save for inspection
    out_path = "debug_comparison.csv"
    cmp_df.to_csv(out_path, index=False)
    print(f"\nFull comparison saved to {out_path}")