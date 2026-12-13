"""
Plotting helpers for activation-stat CSVs and training curves.

Public API:
    plot_ratio_drift(df_base, df_mhc, save_path=None) -> Figure
    plot_stats_from_csv(base_csv, mhc_csv, save_path=None) -> Figure
    plot_stats_over_training(progress_csv, save_path=None) -> Figure
"""

import numpy as np
import pandas as pd

from .matplotlib_utils import (
    new_figure, save_figure, load_logger_csv, smooth)

from .train_stats import SINKHORN_WARN_THRESH


def _col(df, name, fallback=None):
    """
    Return df[name] as a numpy array, falling back to df[fallback] if the
    preferred column is absent. Returns None when neither exists, so
    callers can write `if x is not None:`.
    """
    if name in df.columns:
        return df[name].values
    if fallback is not None and fallback in df.columns:
        return df[fallback].values
    return None

def plot_ratio_drift(df_base, df_mhc, save_path=None, title=""):
    n = min(len(df_base), len(df_mhc))
    fig, axes = new_figure(1, 3, figsize=(16, 4.5))

    axes[0].plot(range(n), df_base["ratio"].values[:n], "o-", label="baseline")
    axes[0].plot(range(n), df_mhc["ratio"].values[:n], "s-", label="mHC")
    if "ratio_contrib" in df_mhc.columns:
        axes[0].plot(range(n), df_mhc["ratio_contrib"].values[:n],
                     "^--", label="mHC contrib")
    axes[0].set_xlabel("block")
    axes[0].set_ylabel(r"$r_\ell$")
    axes[0].set_title("ratio" + (" " + title if title else ""))
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(range(n), df_base["x_norm"].values[:n], "o-",  label="base ||x||")
    axes[1].plot(range(n), df_base["F_norm"].values[:n], "o--", label="base ||F||")
    axes[1].plot(range(n), df_mhc["x_norm"].values[:n],  "s-",  label="mHC ||x||")
    axes[1].plot(range(n), df_mhc["F_norm"].values[:n],  "s--", label="mHC ||F||")
    axes[1].set_yscale("log")
    axes[1].set_xlabel("block")
    axes[1].set_title("norms")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.3)

    for col, lbl in [("H_res_offdiag", "H_res offdiag"),
                     ("H_pre_entropy", "H_pre entropy"),
                     ("H_post_entropy", "H_post entropy")]:
        if col in df_mhc.columns:
            axes[2].plot(range(n), df_mhc[col].values[:n], "o-", label=lbl)
    axes[2].set_xlabel("block")
    axes[2].set_title("mHC mixing")
    axes[2].legend(fontsize=8)
    axes[2].grid(True, alpha=0.3)

    fig.tight_layout()
    if save_path:
        save_figure(fig, save_path, close=False)
    return fig


def plot_stats_from_csv(base_csv, mhc_csv, save_path=None):
    df_base = pd.read_csv(base_csv)
    df_mhc = pd.read_csv(mhc_csv)
    return plot_ratio_drift(df_base, df_mhc, save_path=save_path)


def plot_stats_over_training(progress_csv, save_path=None, ncols=4):
    data = load_logger_csv(progress_csv)
    keys = [k for k in data if k.startswith("act_stats/")]
    if not keys:
        raise ValueError("no act_stats/* keys in the log")

    ncols = min(ncols, len(keys))
    nrows = int(np.ceil(len(keys) / ncols))
    fig, axes = new_figure(nrows, ncols, figsize=(3.5 * ncols, 2.8 * nrows))
    axes = np.ravel(np.asarray(axes, dtype=object))

    for ax, k in zip(axes, keys):
        y = data[k]
        x = np.arange(len(y))
        ax.plot(x, y, alpha=0.3, color="C0")
        ax.plot(x, smooth(y, 0.9), color="C0")
        ax.set_title(k.split("/", 1)[1], fontsize=9)
        ax.set_xlabel("log step")
        ax.grid(True, alpha=0.3)

    for ax in axes[len(keys):]:
        ax.axis("off")

    fig.tight_layout()
    if save_path:
        save_figure(fig, save_path, close=False)
    return fig

def plot_identity_deviation(df_base, df_mhc, save_path=None, title=""):
    """||M − I||_F vs block index, baseline vs mHC."""
    n = min(len(df_base), len(df_mhc))
    fig, ax = new_figure(1, 1, figsize=(9, 4))
    if "M_minus_I" in df_mhc.columns:
        ax.plot(range(n), df_mhc["M_minus_I"].values[:n], "s-", label="mHC")
    if "M_minus_I" in df_base.columns:
        ax.plot(range(n), df_base["M_minus_I"].values[:n], "o-",
                label="baseline (I ⇒ 0)")
    ax.set_xlabel("block")
    ax.set_ylabel(r"$\|M_\ell - I\|_F$")
    ax.set_title("identity deviation" + (" " + title if title else ""))
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    if save_path:
        save_figure(fig, save_path, close=False)
    return fig


def plot_singular_values(df_mhc, save_path=None, title=""):
    """sigma_min and sigma_max of H_res vs block index."""
    n = len(df_mhc)
    fig, axes = new_figure(1, 2, figsize=(13, 4))

    axes[0].plot(range(n), df_mhc["sigma_max"].values, "s-", label=r"$\sigma_{\max}$")
    axes[0].plot(range(n), df_mhc["sigma_min"].values, "o-", label=r"$\sigma_{\min}$")
    axes[0].axhline(1.0, color="k", linestyle=":", alpha=0.4)
    axes[0].set_xlabel("block")
    axes[0].set_ylabel(r"$\sigma(H_{\mathrm{res}})$")
    axes[0].set_title("singular values" + (" " + title if title else ""))
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    if "cond" in df_mhc.columns:
        axes[1].plot(range(n), df_mhc["cond"].values, "d-",
                     label=r"$\sigma_{\max}/\sigma_{\min}$")
        axes[1].axhline(1.0, color="k", linestyle=":", alpha=0.4)
        axes[1].set_yscale("log")
        axes[1].set_xlabel("block")
        axes[1].set_ylabel("condition number")
        axes[1].set_title("condition number")
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    if save_path:
        save_figure(fig, save_path, close=False)
    return fig


def plot_diagnostics_over_training(diag_records, save_path=None, title=""):
    """
    Time-series of per-block aggregated diagnostics from a DiagnosticsCollector.

    diag_records: list of {"step": int, "stats": {name: {...}}}
    """
    rows = []
    for rec in diag_records:
        step = rec["step"]
        for name, s in rec["stats"].items():
            r = {"step": step, "name": name}
            r.update(s)
            rows.append(r)
    df = pd.DataFrame(rows)
    if df.empty:
        raise ValueError("no records")

    g = df.groupby("step")
    steps = np.array(sorted(g.groups.keys()))

    def _agg(col, fn):
        """
        Apply fn to the non-NaN values of `col` at each step.

        Returns None when the column is absent, so callers can write
        `if x is not None:` instead of probing df.columns everywhere.
        This also drops the `.iloc[0]` / `.iloc[-1]` fragility: a step
        whose first row happens to be NaN no longer raises.
        """
        if col not in df.columns:
            return None
        out = []
        for s in steps:
            v = g.get_group(s)[col].dropna()
            out.append(fn(v) if len(v) else np.nan)
        return np.array(out)

    fig, axes = new_figure(3, 2, figsize=(13, 12))

    # ||M - I||
    m_mean = _agg("M_minus_I", np.mean)
    m_max  = _agg("M_minus_I", np.max)
    if m_mean is not None:
        axes[0, 0].plot(steps, m_mean, "o-", label="mean")
        axes[0, 0].plot(steps, m_max,  "s--", label="max")
        axes[0, 0].set_title(r"$\|M - I\|_F$ over training")
        axes[0, 0].set_xlabel("step")
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)

    # Singular value envelope
    smin = _agg("sigma_min", np.min)
    smax = _agg("sigma_max", np.max)
    if smin is not None and smax is not None:
        axes[0, 1].plot(steps, smax, "s-", label=r"$\sigma_{\max}$ (max)")
        axes[0, 1].plot(steps, smin, "o-", label=r"$\sigma_{\min}$ (min)")
        axes[0, 1].axhline(1.0, color="k", linestyle=":", alpha=0.4)
        axes[0, 1].set_title("singular value envelope")
        axes[0, 1].set_xlabel("step")
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)

    # Ratio
    rmean  = _agg("ratio", np.mean)
    rfirst = _agg("ratio", lambda v: v.iloc[0])
    rlast  = _agg("ratio", lambda v: v.iloc[-1])
    if rmean is not None:
        axes[1, 0].plot(steps, rmean,  "-", label="mean")
        axes[1, 0].plot(steps, rfirst, "-", label="first")
        axes[1, 0].plot(steps, rlast,  "-", label="last")
        axes[1, 0].set_title(r"$r_\ell = \|F(x)\|/\|x\|$ over training")
        axes[1, 0].set_xlabel("step")
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)

    # Mixing entropies
    for col, lbl in [("H_res_offdiag", "H_res offdiag"),
                     ("H_pre_entropy",  "H_pre ent."),
                     ("H_post_entropy", "H_post ent.")]:
        m = _agg(col, np.mean)
        if m is not None:
            axes[1, 1].plot(steps, m, "-", label=lbl)
    axes[1, 1].set_title("mHC mixing entropies")
    axes[1, 1].set_xlabel("step")
    axes[1, 1].legend(fontsize=8)
    axes[1, 1].grid(True, alpha=0.3)

    # Sinkhorn convergence residual
    res_max  = _agg("sinkhorn_res", np.max)
    res_mean = _agg("sinkhorn_res", np.mean)
    if res_max is not None:
        axes[2, 0].plot(steps, res_max,  "s-", label="max")
        axes[2, 0].plot(steps, res_mean, "o-", label="mean")
        axes[2, 0].axhline(SINKHORN_WARN_THRESH, color="r", linestyle=":",
                           alpha=0.6, label="warn")
        axes[2, 0].set_yscale("log")
        axes[2, 0].set_title(r"Sinkhorn residual $\max_{ij}|H - 1|$")
        axes[2, 0].set_xlabel("step")
        axes[2, 0].legend(fontsize=8)
        axes[2, 0].grid(True, alpha=0.3)

    # Per-stream bias magnitude
    # The producer writes 0.0 (not NaN) when use_stream_bias=False, so test
    # for positivity rather than finiteness -- a log axis cannot show 0.
    sb_mean = _agg("stream_bias_abs_mean", np.mean)
    sb_max  = _agg("stream_bias_abs_max", np.max)
    if sb_mean is not None and np.any(sb_mean > 0):
        axes[2, 1].plot(steps, sb_max,  "s-", label=r"$\max_s |b_s|$")
        axes[2, 1].plot(steps, sb_mean, "o-", label=r"mean$_s\,|b_s|$")
        axes[2, 1].axhline(1e-2, color="k", linestyle=":", alpha=0.4)  # init scale
        axes[2, 1].set_yscale("log")
        axes[2, 1].set_title("per-stream bias (Fix B escape channel)")
        axes[2, 1].set_xlabel("step")
        axes[2, 1].legend(fontsize=8)
        axes[2, 1].grid(True, alpha=0.3)

    if title:
        fig.suptitle(title, y=1.0)
    fig.tight_layout()
    if save_path:
        save_figure(fig, save_path, close=False)
    return fig