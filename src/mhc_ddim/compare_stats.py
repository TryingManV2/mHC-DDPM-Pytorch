"""
Run baseline vs mHC comparison, print a table, save CSVs.

Public API:
    compare_models(x, t, base_kwargs, mhc_kwargs, save_dir=None, verbose=True)
        -> dict with keys:
           "df_base", "df_mhc", "cmp", "summary"
    save_comparison(cmp_df, path)
    save_plot(df_base, df_mhc, path)
"""

import os
import numpy as np
import pandas as pd
import torch

from .model_factory import build_model
from .collect_stats import collect_stats, compare, print_comparison


def _run_one(model, x, t, y=None):
    return collect_stats(model, x, t, y=y)


def _summarize(df, tag):
    r = df["ratio"].values
    return {
        "tag": tag,
        "n_blocks": int(len(df)),
        "r_mean": float(r.mean()),
        "r_std": float(r.std()),
        "r_min": float(r.min()),
        "r_max": float(r.max()),
        "r_first": float(r[0]),
        "r_last": float(r[-1]),
        "drift": float(r[-1] / (r[0] + 1e-12)),
    }


def compare_models(
    x,
    t,
    *,
    image_size,
    num_channels,
    num_res_blocks,
    num_streams=4,
    sinkhorn_iters=20,
    sinkhorn_temp=1.0,
    in_channels=3,
    out_channels=3,
    num_classes=None,
    attention_resolutions=None,
    y=None,
    save_dir=None,
    verbose=True,
):
    """
    Build baseline and mHC models with the same geometry, run one forward pass
    each with stats enabled, and return aligned DataFrames.

    `x`, `t` must already be on the target device.
    """
    device = x.device

    common = dict(
        image_size=image_size,
        num_channels=num_channels,
        num_res_blocks=num_res_blocks,
        in_channels=in_channels,
        out_channels=out_channels,
        num_classes=num_classes,
        attention_resolutions=attention_resolutions,
        device=device,
    )

    model_base = build_model(use_mhc=False, **common) # type: ignore
    df_base = _run_one(model_base, x, t, y=y)

    model_mhc = build_model(
        use_mhc=True,
        num_streams=num_streams,
        sinkhorn_iters=sinkhorn_iters,
        sinkhorn_temp=sinkhorn_temp,
        **common, # type: ignore
    )
    df_mhc = _run_one(model_mhc, x, t, y=y)

    cmp = compare(df_base, df_mhc)

    summary = {
        "baseline": _summarize(df_base, "baseline"),
        "mHC":      _summarize(df_mhc, "mHC"),
    }

    if verbose:
        print_comparison(cmp)
        print(f"\nbaseline: mean r = {summary['baseline']['r_mean']:.5f}  "
              f"drift (last/first) = {summary['baseline']['drift']:.3f}")
        print(f"mHC:      mean r = {summary['mHC']['r_mean']:.5f}  "
              f"drift (last/first) = {summary['mHC']['drift']:.3f}")

    if save_dir is not None:
        os.makedirs(save_dir, exist_ok=True)
        df_base.to_csv(os.path.join(save_dir, "stats_baseline.csv"), index=False)
        df_mhc.to_csv(os.path.join(save_dir, "stats_mhc.csv"), index=False)
        cmp.to_csv(os.path.join(save_dir, "stats_comparison.csv"), index=False)

    return {"df_base": df_base, "df_mhc": df_mhc,
            "cmp": cmp, "summary": summary}


def save_plot(df_base, df_mhc, path, title_suffix=""):
    """Three-panel diagnostic plot. Requires matplotlib."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = min(len(df_base), len(df_mhc))
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

    ax = axes[0]
    ax.plot(range(n), df_base["ratio"].values[:n], "o-", label="baseline")
    ax.plot(range(n), df_mhc["ratio"].values[:n], "s-", label="mHC")
    if "ratio_contrib" in df_mhc.columns:
        ax.plot(range(n), df_mhc["ratio_contrib"].values[:n], "^--",
                label="mHC contrib")
    ax.set_xlabel("block index")
    ax.set_ylabel(r"$r_\ell$")
    ax.set_title(r"$\|F_\ell(x)\| / \|x\|$" + title_suffix)
    ax.legend()
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    ax.plot(range(n), df_base["x_norm"].values[:n], "o-",  label="baseline ||x||")
    ax.plot(range(n), df_base["F_norm"].values[:n], "o--", label="baseline ||F||")
    ax.plot(range(n), df_mhc["x_norm"].values[:n],  "s-",  label="mHC ||x||")
    ax.plot(range(n), df_mhc["F_norm"].values[:n],  "s--", label="mHC ||F||")
    ax.set_yscale("log")
    ax.set_xlabel("block index")
    ax.set_ylabel("norm")
    ax.set_title("activation norms" + title_suffix)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    ax = axes[2]
    for col, lbl in [("H_res_offdiag", "H_res offdiag"),
                     ("H_pre_entropy", "H_pre entropy"),
                     ("H_post_entropy", "H_post entropy")]:
        if col in df_mhc.columns:
            ax.plot(range(n), df_mhc[col].values[:n], "o-", label=lbl)
    ax.set_xlabel("block index")
    ax.set_title("mHC mixing stats" + title_suffix)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)