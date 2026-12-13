"""
Activation-stat logging for the training loop.

Public API:
    ActivationStatsLogger(diffusion, num_timesteps=None, sample_batch=4,
                          log_prefix="act_stats")
        .maybe_log(model, batch, step, log_interval)   # call once per step

Or, if you prefer to wire it directly into TrainLoop, use:

    log_activation_stats(model, batch, diffusion, sample_batch=4,
                         log_prefix="act_stats")
"""

import numpy as np
import torch

from .unet import ResBlock, MHCResBlock
from . import logger



SINKHORN_WARN_THRESH = 1e-4


def log_activation_stats(
    model,
    batch,
    diffusion,
    *,
    sample_batch=4,
    log_prefix="act_stats",
    device=None,
    cond=None,
):
    n = min(sample_batch, batch.shape[0])
    if n == 0:                      # guard BEFORE enabling stats
        return

    blocks = [m for m in model.modules() if isinstance(m, (ResBlock, MHCResBlock))]
    if not blocks:
        return

    if device is None:
        device = next(model.parameters()).device

    was_training = model.training
    for m in blocks:
        m.collect_stats, m.stats = True, {}

    try:
        model.eval()

        x = batch[:n].to(device)
        t = model_timesteps(diffusion, n, device)

        y = None
        if cond is not None and cond.get("y") is not None:
            y = cond["y"][:n].to(device)

        with torch.no_grad():
            _ = model(x, t, y=y)

        # ---- snapshot every block's stats ONCE -------------------------
        stats_list = [m.stats for m in blocks if m.stats]
        if not stats_list:
            return

        def _finite(key):
            """All finite values for `key` across blocks (skips NaN/absent)."""
            out = []
            for s in stats_list:
                if key not in s:
                    continue
                v = float(s[key])
                if np.isnan(v):
                    continue
                out.append(v)
            return out

        ratios = _finite("ratio")
        if not ratios:
            return

        # mHC-only (absent on baseline ResBlock)
        h_offdiag  = _finite("H_res_offdiag")
        h_pre_ent  = _finite("H_pre_entropy")
        h_post_ent = _finite("H_post_entropy")
        stream_sim = _finite("stream_similarity")
        conds      = _finite("cond")
        sink_res   = _finite("sinkhorn_res")
        sb_mean    = _finite("stream_bias_abs_mean")
        sb_max     = _finite("stream_bias_abs_max")
        sb_std     = _finite("stream_bias_std")

        # written by both
        m_minus_i = _finite("M_minus_I")
        sig_min   = _finite("sigma_min")
        sig_max   = _finite("sigma_max")

        # RMS-normalized norms (available once ResBlock also emits them)
        ratio_rms = _finite("ratio_rms")
        x_rms_v   = _finite("x_rms")
        F_rms_v   = _finite("F_rms")
        out_rms_v = _finite("out_rms")

        # ---- ratio ------------------------------------------------------
        ratios = np.asarray(ratios)
        logger.logkv_mean(f"{log_prefix}/ratio_mean", float(ratios.mean()))
        logger.logkv_mean(f"{log_prefix}/ratio_std", float(ratios.std()))
        logger.logkv_mean(f"{log_prefix}/ratio_first", float(ratios[0]))
        logger.logkv_mean(f"{log_prefix}/ratio_last", float(ratios[-1]))
        logger.logkv_mean(
            f"{log_prefix}/ratio_drift", float(ratios[-1] / (ratios[0] + 1e-12))
        )

        # ---- RMS-normalized ratio ---------------------------------------
        # ratio_rms is invariant to num_streams, so baseline and mHC
        # land on the same scale. Plain `ratio` differs by ~sqrt(s).
        if ratio_rms:
            ratio_rms = np.asarray(ratio_rms)
            logger.logkv_mean(f"{log_prefix}/ratio_rms_mean",
                              float(ratio_rms.mean()))
            logger.logkv_mean(f"{log_prefix}/ratio_rms_first",
                              float(ratio_rms[0]))
            logger.logkv_mean(f"{log_prefix}/ratio_rms_last",
                              float(ratio_rms[-1]))
            logger.logkv_mean(
                f"{log_prefix}/ratio_rms_drift",
                float(ratio_rms[-1] / (ratio_rms[0] + 1e-12)),
            )

        # ---- RMS norms ---------------------------------------------------
        if x_rms_v and F_rms_v:
            logger.logkv_mean(f"{log_prefix}/x_rms_mean",
                              float(np.mean(x_rms_v)))
            logger.logkv_mean(f"{log_prefix}/F_rms_mean",
                              float(np.mean(F_rms_v)))
        if out_rms_v:
            logger.logkv_mean(f"{log_prefix}/out_rms_mean",
                              float(np.mean(out_rms_v)))

        # ---- mHC mixing -------------------------------------------------
        if h_offdiag:
            logger.logkv_mean(f"{log_prefix}/H_res_offdiag", float(np.mean(h_offdiag)))
            logger.logkv_mean(f"{log_prefix}/H_pre_entropy", float(np.mean(h_pre_ent)))
            logger.logkv_mean(f"{log_prefix}/H_post_entropy", float(np.mean(h_post_ent)))

        if stream_sim:
            logger.logkv_mean(
                f"{log_prefix}/stream_similarity",
                float(np.mean(stream_sim)))

        # ---- geometry ---------------------------------------------------
        if m_minus_i:
            logger.logkv_mean(f"{log_prefix}/M_minus_I_mean", float(np.mean(m_minus_i)))
            logger.logkv_mean(f"{log_prefix}/M_minus_I_max", float(np.max(m_minus_i)))
        if sig_min:
            logger.logkv_mean(f"{log_prefix}/sigma_min_mean", float(np.mean(sig_min)))
            logger.logkv_mean(f"{log_prefix}/sigma_min_min", float(np.min(sig_min)))
        if sig_max:
            logger.logkv_mean(f"{log_prefix}/sigma_max_mean", float(np.mean(sig_max)))
            logger.logkv_mean(f"{log_prefix}/sigma_max_max", float(np.max(sig_max)))
        if conds:
            logger.logkv_mean(f"{log_prefix}/cond_mean", float(np.mean(conds)))
            logger.logkv_mean(f"{log_prefix}/cond_max", float(np.max(conds)))

        # ---- Sinkhorn convergence residual
        if sink_res:
            sink_res = np.asarray(sink_res)
            res_mean = float(sink_res.mean())
            res_max = float(sink_res.max())
            logger.logkv_mean(f"{log_prefix}/sinkhorn_res_mean", res_mean)
            logger.logkv_mean(f"{log_prefix}/sinkhorn_res_max", res_max)
            if res_max > SINKHORN_WARN_THRESH:
                logger.log(
                    f"[{log_prefix}] Sinkhorn not converged: "
                    f"max |row/col sum - 1| = {res_max:.3e} "
                    f"(threshold {SINKHORN_WARN_THRESH:.1e}). "
                    f"H_res is NOT doubly stochastic -- raise sinkhorn_iters."
                )

        # ---- per-stream bias
        if sb_mean and sb_max and sb_std:
            logger.logkv_mean(f"{log_prefix}/stream_bias_abs_mean",
                              float(np.mean(sb_mean)))
            logger.logkv_mean(f"{log_prefix}/stream_bias_abs_max",
                              float(np.max(sb_max)))
            logger.logkv_mean(f"{log_prefix}/stream_bias_std",
                              float(np.mean(sb_std)))

    finally:
        for m in blocks:
            m.collect_stats, m.stats = False, {}
        model.train(was_training)


class ActivationStatsLogger:
    """
    Stateful wrapper. Use when you want stats logged every N steps without
    editing TrainLoop extensively.

    Usage inside TrainLoop:
        self.act_logger = ActivationStatsLogger(self.diffusion)
        ...
        self.act_logger.maybe_log(
            self.model, batch, step=self.step, log_interval=self.log_interval,
        )
    """

    def __init__(
        self,
        diffusion,
        *,
        sample_batch=4,
        log_prefix="act_stats",
        only_rank_zero=True,
    ):
        self.diffusion = diffusion
        self.sample_batch = sample_batch
        self.log_prefix = log_prefix
        self.only_rank_zero = only_rank_zero

    def maybe_log(self, model, batch, step, log_interval, device=None, cond=None):
        if log_interval <= 0 or step % log_interval != 0:
            return
        if self.only_rank_zero:
            import torch.distributed as dist
            if dist.is_available() and dist.is_initialized() and dist.get_rank() != 0:
                return

        m = model
        if hasattr(m, "module"):
            m = m.module

        log_activation_stats(
            m, batch, self.diffusion,
            sample_batch=self.sample_batch,
            log_prefix=self.log_prefix,
            device=device,
            cond=cond,
        )

def model_timesteps(diffusion, n, device):
    """
    Timesteps exactly as the U-Net sees them inside
    diffusion.training_losses, i.e. after _WrappedModel has mapped
    spaced indices -> original diffusion steps (and optionally rescaled).
    """
    ts = torch.randint(0, diffusion.num_timesteps, (n,),
                       device=device, dtype=torch.long)

    tmap = getattr(diffusion, "timestep_map", None)     # SpacedDiffusion only
    if tmap is not None:
        ts = torch.as_tensor(tmap, device=device, dtype=ts.dtype)[ts]

    if getattr(diffusion, "rescale_timesteps", False):
        orig = getattr(diffusion, "original_num_steps", diffusion.num_timesteps)
        ts = ts.float() * (1000.0 / float(orig))

    return ts