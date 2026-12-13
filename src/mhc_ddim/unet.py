import math
from abc import abstractmethod

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .fp16_util import convert_module_to_f16, convert_module_to_f32
from .nn import (
    SiLU,
    conv_nd,
    conv_transpose_nd,
    linear,
    avg_pool,
    zero_module,
    normalization,
    timestep_embedding,
    checkpoint)


class TimestepBlock(nn.Module):
    @abstractmethod
    def forward(self, x, emb):
        ...


class TimestepEmbedSequential(nn.Sequential, TimestepBlock):  # pyright: ignore[reportIncompatibleVariableOverride]
    """
    A sequential module that passes timestep embeddings to the children that
    support it as an extra input.
    """

    def forward(self, x, emb):  # pyright: ignore[reportIncompatibleMethodOverride]
        for layer in self:
            if isinstance(layer, TimestepBlock):
                x = layer(x, emb)
            else:
                x = layer(x)
        return x



class Upsample(nn.Module):
    def __init__(self, channels, use_conv, dims=2, mode="nearest"):
        super().__init__()
        self.channels = channels
        self.use_conv = use_conv
        self.dims = dims
        self.mode = mode

        if mode == "conv_transpose":
            self.up = conv_transpose_nd(dims, channels, channels, 4, stride=2, padding=1)
        elif use_conv:
            self.conv = conv_nd(dims, channels, channels, 3, padding=1)

    def forward(self, x):
        assert x.shape[1] == self.channels

        if self.mode == "conv_transpose":
            return self.up(x)

        if self.dims == 3:
            x = F.interpolate(
                x, (x.shape[2], x.shape[3] * 2, x.shape[4] * 2), mode=self.mode
            )
        else:
            x = F.interpolate(x, scale_factor=2, mode=self.mode)

        if self.use_conv:
            x = self.conv(x)
        return x


class Downsample(nn.Module):
    def __init__(self, channels, use_conv, dims=2):
        super().__init__()
        self.channels = channels
        self.use_conv = use_conv
        self.dims = dims
        stride = 2 if dims != 3 else (1, 2, 2)
        if use_conv:
            self.op = conv_nd(dims, channels, channels, 3, stride=stride, padding=1)
        else:
            self.op = avg_pool(stride)

    def forward(self, x):
        assert x.shape[1] == self.channels
        return self.op(x)


class ResBlock(TimestepBlock):
    def __init__(
        self,
        channels,
        emb_channels,
        dropout,
        out_channels=None,
        use_conv=False,
        use_scale_shift_norm=False,
        dims=2,
        use_checkpoint=False,
    ):
        super().__init__()
        self.channels = channels
        self.emb_channels = emb_channels
        self.dropout = dropout
        self.out_channels = out_channels or channels
        self.use_conv = use_conv
        self.use_checkpoint = use_checkpoint
        self.use_scale_shift_norm = use_scale_shift_norm

        self.collect_stats = False
        self.stats = {}

        self.in_layers = nn.Sequential(
            normalization(channels),
            SiLU(),
            conv_nd(dims, channels, self.out_channels, 3, padding=1),
        )
        self.emb_layers = nn.Sequential(
            SiLU(),
            linear(
                emb_channels,
                2 * self.out_channels if use_scale_shift_norm else self.out_channels,
            ),
        )
        self.out_layers = nn.Sequential(
            normalization(self.out_channels),
            SiLU(),
            nn.Dropout(p=dropout),
            zero_module(
                conv_nd(dims, self.out_channels, self.out_channels, 3, padding=1)
            ),
        )

        if self.out_channels == channels:
            self.skip_connection = nn.Identity()
        elif use_conv:
            self.skip_connection = conv_nd(
                dims, channels, self.out_channels, 3, padding=1
            )
        else:
            self.skip_connection = conv_nd(dims, channels, self.out_channels, 1)

    def forward(self, x, emb):
        if self.use_checkpoint:
            return checkpoint(self._forward, x, emb)
        return self._forward(x, emb)

    def _forward(self, x, emb):
        h = self.in_layers(x)
        emb_out = self.emb_layers(emb).type(h.dtype)
        while len(emb_out.shape) < len(h.shape):
            emb_out = emb_out[..., None]
        if self.use_scale_shift_norm:
            out_norm, out_rest = self.out_layers[0], self.out_layers[1:]
            scale, shift = torch.chunk(emb_out, 2, dim=1)
            h = out_norm(h) * (1 + scale) + shift
            h = out_rest(h)
        else:
            h = h + emb_out
            h = self.out_layers(h)

        out = self.skip_connection(x) + h

        if self.collect_stats:
            with torch.no_grad():
                x_n = x.detach().float().norm().item()
                F_n = h.detach().float().norm().item()
                o_n = out.detach().float().norm().item()

                x_rms = x_n / math.sqrt(x.numel())
                F_rms = F_n / math.sqrt(h.numel())
                o_rms = o_n / math.sqrt(out.numel())

                # Baseline: the residual path is either Identity or a conv
                # (when channels change). Only the Identity case has a
                # well-defined M; report the trivial values there.
                if isinstance(self.skip_connection, nn.Identity):
                    M_minus_I = 0.0
                    sigma_min = 1.0
                    sigma_max = 1.0
                else:
                    M_minus_I = float("nan")
                    sigma_min = float("nan")
                    sigma_max = float("nan")

            self.stats = {
                "type": "Res",
                "x_norm": x_n,
                "F_norm": F_n,
                "out_norm": o_n,
                "ratio": F_n / (x_n + 1e-12),
                "M_minus_I": M_minus_I,
                "sigma_min": sigma_min,
                "sigma_max": sigma_max,
                "x_rms": x_rms,
                "F_rms": F_rms,
                "out_rms": o_rms,
                "ratio_rms": F_rms / (x_rms + 1e-12),
            }
        return out


class MHCResBlock(TimestepBlock):
    """
    Residual block with Manifold-Constrained Hyper-Connections.

    Input / output: [N, num_streams, C, ...]

    The stream-mixing matrix H_res is projected onto the Birkhoff polytope
    (doubly stochastic) via log-space Sinkhorn-Knopp, giving a spectral norm
    of exactly 1 and thus the identity-preserving stability of a plain
    residual connection. H_pre / H_post are simplex vectors (softmax over
    streams) that collapse the streams for the sublayer and redistribute
    its output back across streams.
    """

    def __init__(
        self,
        channels,
        emb_channels,
        dropout,
        out_channels=None,
        num_streams=4,
        use_scale_shift_norm=False,
        dims=2,
        use_checkpoint=False,
        sinkhorn_iters=20,
        sinkhorn_temp=1.0,
        use_stream_bias=True,
        stream_bias_scale=0.01,
        logit_init_noise=0.1,
        **unused_kwargs,
    ):
        super().__init__()
        self.channels = channels
        self.out_channels = out_channels or channels
        self.emb_channels = emb_channels
        self.dropout = dropout
        self.num_streams = num_streams
        self.use_scale_shift_norm = use_scale_shift_norm
        self.use_checkpoint = use_checkpoint
        self.sinkhorn_iters = sinkhorn_iters
        self.sinkhorn_temp = sinkhorn_temp
        self.use_stream_bias = use_stream_bias
        self.stream_bias_scale = stream_bias_scale

        self.collect_stats = False
        self.stats = {}

        # Residual path: per-stream 1x1 projection when channels change.
        if self.channels != self.out_channels:
            self.stream_proj = conv_nd(dims, channels, self.out_channels, 1)
        else:
            self.stream_proj = nn.Identity()

        # Sublayer path: consumes `channels`, produces `out_channels`.
        self.in_layers = nn.Sequential(
            normalization(channels),
            SiLU(),
            conv_nd(dims, channels, self.out_channels, 3, padding=1),
        )
        self.emb_layers = nn.Sequential(
            SiLU(),
            linear(
                emb_channels,
                2 * self.out_channels if use_scale_shift_norm else self.out_channels,
            ),
        )
        self.out_layers = nn.Sequential(
            normalization(self.out_channels),
            SiLU(),
            nn.Dropout(p=dropout),
            zero_module(
                conv_nd(dims, self.out_channels, self.out_channels, 3, padding=1)
            ),
        )

        # ---- Per-stream unconstrained bias --------------------------
        # Registered only when use_stream_bias=True, so toggling it off
        # leaves the state_dict clean and reduces parameter count.
        if use_stream_bias:
            bias_shape = (
                (num_streams, 1, 1, 1) if dims == 2
                else (num_streams, 1, 1, 1, 1)
            )
            self.stream_bias = nn.Parameter(
                stream_bias_scale * torch.randn(*bias_shape)
            )


        # ---- mHC parameters ------------------------------------------------
        self.H_res_logits  = nn.Parameter(torch.zeros(num_streams, num_streams))
        self.H_pre_logits  = nn.Parameter(torch.zeros(num_streams))
        self.H_post_logits = nn.Parameter(torch.zeros(num_streams))

        # Warm start near identity, with small noise on all three
        # logits so the S_s-symmetric fixed point is escaped at step 0.
        eye = torch.eye(
            num_streams,
            device=self.H_res_logits.device if hasattr(self, "H_res_logits") else None,
            dtype=torch.float32,
        )
        self.H_res_logits = nn.Parameter(
            2.0 * (2.0 * eye - 1.0)
            + logit_init_noise * torch.randn_like(eye)
        )
        self.H_pre_logits = nn.Parameter(
            logit_init_noise * torch.randn(num_streams, device=eye.device, dtype=torch.float32)
        )
        self.H_post_logits = nn.Parameter(
            logit_init_noise * torch.randn(num_streams, device=eye.device, dtype=torch.float32)
        )

    # ---- mixing-matrix construction ---------------------------------------
    def _sinkhorn(
        self,
        log_alpha: torch.Tensor,
        num_iters: int | None = None,
    ) -> torch.Tensor:
        """
        Log-space Sinkhorn-Knopp algorithm projecting a square matrix onto the
        Birkhoff polytope (doubly-stochastic matrices).

        This implementation follows the standard log-domain formulation for
        numerical stability.  It is **provably equivalent** to running Sinkhorn
        in probability space, but avoids under/overflow entirely.

        Key Design Decisions
        --------------------
        1. **Global max-shift only** (`A = A - A.max()`):
           Subtracting a *scalar* from all entries is a null-operation on the
           Sinkhorn fixed point because the dual variables `u, v` absorb it.
           It guarantees `A <= 0`, so `exp(A)` never overflows fp32/fp16.

        2. **NO element-wise clamp** (`A.clamp(min=-60)` REMOVED):
           An element-wise clamp *changes the fixed point* because the
           Sinkhorn solution depends on *entry-wise differences* `A_ij - A_ik`.
           Clamping large-negative values to a constant (e.g. -60) makes
           distinct logits equal, altering the target doubly-stochastic matrix
           and causing a convergence floor ~2.5e-4 regardless of iteration count.

        3. **fp32 accumulation throughout**:
           `logsumexp` is stable for arbitrarily negative inputs (uses max-trick
           internally).  The final `exp(A + u + v)` is safe because `u, v`
           absorb the global shift, yielding entries in `[0, 1]`.

        Args:
            log_alpha: (S, S) unconstrained logits (cost matrix) for the
                residual mixing matrix `H_res`.  Typically
                `self.H_res_logits`.
            num_iters: Optional override for iteration count (e.g. 500-1000
                when checking tight convergence).  Defaults to
                `self.sinkhorn_iters`.

        Returns:
            H_res: (S, S) doubly-stochastic matrix (rows & cols sum to 1),
                dtype = `log_alpha.dtype` (usually fp32 during training,
                fp16/bf16 if model is in autocast).
        """
        # --- 1. Validate temperature & iterations -----------------------------------
        if self.sinkhorn_temp <= 0:
            raise ValueError(
                f"sinkhorn_temp must be > 0, got {self.sinkhorn_temp}"
            )
        iters = self.sinkhorn_iters if num_iters is None else num_iters
        if iters < 1:
            raise ValueError(f"num_iters must be >= 1, got {iters}")

        # --- 2. Scale & move to fp32 for stable logsumexp --------------------------
        # Shape: (S, S)
        A = (log_alpha / self.sinkhorn_temp).float()

        # --- 3. Global max-shift (scalar broadcast) ---------------------------------
        # Guarantees max(A) == 0  =>  exp(A) <= 1  (no overflow)
        # This is a *similarity transform* on the scaling vectors; fixed point invariant.
        A = A - A.max()

        # --- 4. Sinkhorn iterations in log-domain -----------------------------------
        # u, v are the log-dual variables (log of row/col scaling vectors).
        # Initialized to 0 <=> scaling vectors initialized to 1.
        S = A.shape[0]
        u = A.new_zeros(S)
        v = A.new_zeros(S)

        for _ in range(iters):
            # Row normalization: u_i = -logsumexp_j (A_ij + v_j)
            u = -torch.logsumexp(A + v.unsqueeze(0), dim=1)
            # Col normalization: v_j = -logsumexp_i (A_ij + u_i)
            v = -torch.logsumexp(A + u.unsqueeze(1), dim=0)

        # --- 5. Recover primal doubly-stochastic matrix -----------------------------
        # H = exp(A + u_i + v_j)  (broadcast over i, j)
        H = torch.exp(A + u.unsqueeze(1) + v.unsqueeze(0))

        # Return in original dtype (matches model precision / autocast context)
        return H.to(dtype=log_alpha.dtype)


    def _compute_mixing(self):
        H_res = self._sinkhorn(self.H_res_logits)
        H_pre = F.softmax(self.H_pre_logits, dim=0)
        H_post = F.softmax(self.H_post_logits, dim=0)
        return H_res, H_pre, H_post

    # ---- forward -----------------------------------------------------------
    def forward(self, x, emb):
        if self.use_checkpoint:
            return checkpoint(self._forward, x, emb)
        return self._forward(x, emb)

    def _forward(self, x, emb):
        # x: [N, s, channels, ...]
        H_res, H_pre, H_post = self._compute_mixing()
        dtype = x.dtype

        # Residual path: mix streams, then map channels if needed.
        x_mixed = torch.einsum("ij,njc...->nic...", H_res.to(dtype), x)
        if not isinstance(self.stream_proj, nn.Identity):
            N, s = x_mixed.shape[0], x_mixed.shape[1]
            x_flat = x_mixed.reshape(N * s, *x_mixed.shape[2:])
            x_flat = self.stream_proj(x_flat)
            x_mixed = x_flat.reshape(N, s, *x_flat.shape[1:])

        # Sublayer path: collapse streams, run sublayer.
        h = torch.einsum("s,nsc...->nc...", H_pre.to(dtype), x)
        h = self.in_layers(h)
        emb_out = self.emb_layers(emb).type(h.dtype)
        while emb_out.dim() < h.dim():
            emb_out = emb_out[..., None]
        if self.use_scale_shift_norm:
            out_norm, out_rest = self.out_layers[0], self.out_layers[1:]
            scale, shift = torch.chunk(emb_out, 2, dim=1)
            h = out_norm(h) * (1 + scale) + shift
            h = out_rest(h)
        else:
            h = h + emb_out
            h = self.out_layers(h)

        # Distribute sublayer output back across streams via H_post.
        view_shape = (1, self.num_streams) + (1,) * (h.dim() - 1)
        contribution = H_post.to(dtype).view(view_shape) * h.unsqueeze(1)
        out = x_mixed + contribution

        # ------------------------------------------------------------------
        # Per-stream unconstrained bias (toggleable).
        # Unlike H_pre / H_post / H_res, this parameter lives on ℝ^s with
        # no simplex or Birkhoff constraint, so it provides a permanent
        # escape channel from the S_s-symmetric fixed point.
        # ------------------------------------------------------------------
        if self.use_stream_bias:
            out = out + self.stream_bias.to(dtype)

        if self.collect_stats:
            with torch.no_grad():
                x_n  = x.detach().float().norm().item()
                F_n  = h.detach().float().norm().item()
                c_n  = contribution.detach().float().norm().item()
                xm_n = x_mixed.detach().float().norm().item()
                o_n  = out.detach().float().norm().item()
                H_res_offdiag = (H_res - torch.diag(torch.diag(H_res))).abs().mean().item()
                H_pre_entropy = -(H_pre * (H_pre + 1e-12).log()).sum().item()
                H_post_entropy = -(H_post * (H_post + 1e-12).log()).sum().item()

                # Measure how similar the streams are after the mHC update.
                stream_features = out.detach().float().mean(dim=(0, 3, 4))
                stream_features = F.normalize(stream_features, dim=-1)

                similarity = stream_features @ stream_features.T

                offdiag = ~torch.eye(
                    self.num_streams, device=out.device, dtype=torch.bool)

                stream_similarity = similarity[offdiag].mean().item()

                # RMS normalizations: invariant to the stream count, so
                # baseline and mHC numbers are directly comparable.
                x_rms   = x_n  / math.sqrt(x.numel())
                F_rms   = F_n  / math.sqrt(h.numel())
                o_rms   = o_n  / math.sqrt(out.numel())
                c_rms   = c_n  / math.sqrt(contribution.numel())

                # --- geometry of the mixing matrix -----------------
                Hr = H_res.detach().float()
                s = Hr.shape[-1]
                eye = torch.eye(s, device=Hr.device, dtype=Hr.dtype)
                M_minus_I = torch.linalg.matrix_norm(Hr - eye).item()

                S = torch.linalg.svdvals(Hr)
                sigma_max = S.max().item()
                sigma_min = S.min().item()
                cond = sigma_max / (sigma_min + 1e-12)

                # Sinkhorn convergence residual. H_res must be doubly
                # stochastic; if it isn't, sigma_max != 1 and the mHC
                # stability claim is silently violated.
                row_res = (Hr.sum(dim=1) - 1.0).abs().max().item()
                col_res = (Hr.sum(dim=0) - 1.0).abs().max().item()
                sinkhorn_res = max(row_res, col_res)

                if self.use_stream_bias:
                    sb = self.stream_bias.detach().float()
                    stream_bias_abs_mean = sb.abs().mean().item()
                    stream_bias_abs_max  = sb.abs().max().item()
                    stream_bias_std      = sb.std().item() if sb.numel() > 1 else 0.0
                else:
                    stream_bias_abs_mean = 0.0
                    stream_bias_abs_max  = 0.0
                    stream_bias_std      = 0.0

            self.stats = {
                "type": "MHC",
                "x_norm": x_n,
                "F_norm": F_n,
                "contrib_norm": c_n,
                "x_mixed_norm": xm_n,
                "out_norm": o_n,
                "stream_similarity": stream_similarity,
                "ratio": F_n / (x_n + 1e-12),
                "ratio_contrib": c_n / (xm_n + 1e-12),
                "H_res_offdiag": H_res_offdiag,
                "H_pre_entropy": H_pre_entropy,
                "H_post_entropy": H_post_entropy,
                "M_minus_I": M_minus_I,
                "sigma_min": sigma_min,
                "sigma_max": sigma_max,
                "cond": cond,
                "sinkhorn_res": sinkhorn_res,
                "stream_bias_abs_mean": stream_bias_abs_mean,
                "stream_bias_abs_max":  stream_bias_abs_max,
                "stream_bias_std":      stream_bias_std,
                "x_rms": x_rms,
                "F_rms": F_rms,
                "out_rms": o_rms,
                "ratio_rms": F_rms / (x_rms + 1e-12),
                "ratio_contrib_rms": c_rms / (o_rms + 1e-12),
            }
        return out


def expand_to_streams(x, num_streams):
    """[N, C, ...] -> [N, s, C, ...] (contiguous copy)."""
    return x.unsqueeze(1).expand(
        -1, num_streams, *([-1] * (x.dim() - 1))
    ).contiguous()


def aggregate_streams(x, mode="mean"):
    """[N, s, C, ...] -> [N, C, ...]"""
    if mode == "mean":
        return x.mean(dim=1)
    if mode == "sum":
        return x.sum(dim=1)
    raise ValueError(mode)


class StreamWrap(nn.Module):
    """
    Adapt an [N, C, ...] module to [N, s, C, ...] by collapsing streams via
    their mean, running the module, and adding the resulting delta back to
    every stream (preserving inter-stream deviations).
    """
    def __init__(self, module):
        super().__init__()
        self.module = module

    def forward(self, x, *args, **kwargs):
        mean = x.mean(dim=1)
        y = self.module(mean, *args, **kwargs)
        return y.unsqueeze(1) + (x - mean.unsqueeze(1))


class StreamWrapPerStream(nn.Module):
    """
    Adapt an [N, C, ...] module to [N, s, C, ...] by applying it
    independently to each stream.
    """
    def __init__(self, module):
        super().__init__()
        self.module = module

    def forward(self, x, *args, **kwargs):
        N, s = x.shape[0], x.shape[1]
        y = self.module(x.reshape(N * s, *x.shape[2:]), *args, **kwargs)
        return y.reshape(N, s, *y.shape[1:])


class AttentionBlock(nn.Module):
    def __init__(self, channels, num_heads=1, use_checkpoint=False):
        super().__init__()
        self.channels = channels
        self.num_heads = num_heads
        self.use_checkpoint = use_checkpoint
        self.norm = normalization(channels)
        self.qkv = conv_nd(1, channels, channels * 3, 1)
        self.attention = QKVAttention()
        self.proj_out = zero_module(conv_nd(1, channels, channels, 1))

    def forward(self, x):
        if self.use_checkpoint:
            return checkpoint(self._forward, x)
        return self._forward(x)

    def _forward(self, x):
        b, c, *spatial = x.shape
        x = x.reshape(b, c, -1)
        qkv = self.qkv(self.norm(x))
        qkv = qkv.reshape(b * self.num_heads, -1, qkv.shape[2])
        h = self.attention(qkv)
        h = h.reshape(b, -1, h.shape[-1])
        h = self.proj_out(h)
        return (x + h).reshape(b, c, *spatial)


class QKVAttention(nn.Module):
    def forward(self, qkv):
        ch = qkv.shape[1] // 3
        q, k, v = torch.split(qkv, ch, dim=1)
        scale = 1 / math.sqrt(math.sqrt(ch))
        weight = torch.einsum("bct,bcs->bts", q * scale, k * scale)
        weight = torch.softmax(weight.float(), dim=-1).type(weight.dtype)
        return torch.einsum("bts,bcs->bct", weight, v)

    @staticmethod
    def count_flops(model, _x, y):
        b, c, *spatial = y[0].shape
        num_spatial = int(np.prod(spatial))
        matmul_ops = 2 * b * (num_spatial ** 2) * c
        model.total_ops += torch.DoubleTensor([matmul_ops])


class UNetModel(nn.Module):
    """
    Full UNet with attention and timestep embedding.
    """

    def __init__(
        self,
        in_channels,
        model_channels,
        out_channels,
        num_res_blocks,
        attention_resolutions,
        dropout: float=0.0,
        channel_mult=(1, 2, 4, 8),
        conv_resample=True,
        dims=2,
        num_classes=None,
        use_checkpoint=False,
        num_heads=1,
        num_heads_upsample=-1,
        use_scale_shift_norm=False,
        use_mhc=False,
        num_streams=4,
        sinkhorn_iters=20,
        sinkhorn_temp=1.0,
        use_stream_bias=True,
        stream_bias_scale=0.01,
        logit_init_noise=0.1,
    ):
        super().__init__()

        if num_heads_upsample == -1:
            num_heads_upsample = num_heads

        self.in_channels = in_channels
        self.model_channels = model_channels
        self.out_channels = out_channels
        self.num_res_blocks = num_res_blocks
        self.attention_resolutions = attention_resolutions
        self.dropout = dropout
        self.channel_mult = channel_mult
        self.conv_resample = conv_resample
        self.num_classes = num_classes
        self.use_checkpoint = use_checkpoint
        self.num_heads = num_heads
        self.num_heads_upsample = num_heads_upsample

        self.use_mhc = use_mhc
        self.num_streams = num_streams

        time_embed_dim = model_channels * 4
        self.time_embed = nn.Sequential(
            linear(model_channels, time_embed_dim),
            SiLU(),
            linear(time_embed_dim, time_embed_dim),
        )

        if num_classes is not None:
            self.label_emb = nn.Embedding(num_classes + 1, time_embed_dim)

        def make_res(in_ch, out_ch):
            if use_mhc:
                return MHCResBlock(
                    in_ch,
                    time_embed_dim,
                    dropout,
                    out_channels=out_ch,
                    num_streams=num_streams,
                    dims=dims,
                    use_checkpoint=use_checkpoint,
                    use_scale_shift_norm=use_scale_shift_norm,
                    sinkhorn_iters=sinkhorn_iters,
                    sinkhorn_temp=sinkhorn_temp,
                    use_stream_bias=use_stream_bias,
                    stream_bias_scale=stream_bias_scale,
                    logit_init_noise=logit_init_noise,
                )
            return ResBlock(
                in_ch,
                time_embed_dim,
                dropout,
                out_channels=out_ch,
                dims=dims,
                use_checkpoint=use_checkpoint,
                use_scale_shift_norm=use_scale_shift_norm,
            )

        def make_attn(ch, heads):
            blk = AttentionBlock(ch, use_checkpoint=use_checkpoint, num_heads=heads)
            return StreamWrap(blk) if use_mhc else blk

        def make_down(ch):
            blk = Downsample(ch, conv_resample, dims=dims)
            return StreamWrapPerStream(blk) if use_mhc else blk

        def make_up(ch):
            blk = Upsample(ch, conv_resample, dims=dims)
            return StreamWrapPerStream(blk) if use_mhc else blk

        # ---- input blocks --------------------------------------------------
        self.input_blocks = nn.ModuleList(
            [
                TimestepEmbedSequential(
                    conv_nd(dims, in_channels, model_channels, 3, padding=1)
                )
            ]
        )
        input_block_chans = [model_channels]
        ch = model_channels
        ds = 1
        for level, mult in enumerate(channel_mult):
            for _ in range(num_res_blocks):
                layers: list[nn.Module] = [make_res(ch, mult * model_channels)]
                ch = mult * model_channels
                if ds in attention_resolutions:
                    layers.append(make_attn(ch, num_heads))
                self.input_blocks.append(TimestepEmbedSequential(*layers))
                input_block_chans.append(ch)
            if level != len(channel_mult) - 1:
                self.input_blocks.append(
                    TimestepEmbedSequential(make_down(ch))
                )
                input_block_chans.append(ch)
                ds *= 2

        # ---- middle --------------------------------------------------------
        self.middle_block = TimestepEmbedSequential(
            make_res(ch, ch),
            make_attn(ch, num_heads),
            make_res(ch, ch),
        )

        # ---- output blocks -------------------------------------------------
        self.output_blocks = nn.ModuleList([])
        for level, mult in list(enumerate(channel_mult))[::-1]:
            for i in range(num_res_blocks + 1):
                layers = [make_res(ch + input_block_chans.pop(), mult * model_channels)]
                ch = model_channels * mult
                if ds in attention_resolutions:
                    layers.append(make_attn(ch, num_heads_upsample))
                if level and i == num_res_blocks:
                    layers.append(make_up(ch))
                    ds //= 2
                self.output_blocks.append(TimestepEmbedSequential(*layers))

        self.out = nn.Sequential(
            normalization(ch),
            SiLU(),
            zero_module(conv_nd(dims, model_channels, out_channels, 3, padding=1)),
        )

    # ---- fp16/32 conversion ------------------------------------------------
    def convert_to_fp16(self):
        self.input_blocks.apply(convert_module_to_f16)
        self.middle_block.apply(convert_module_to_f16)
        self.output_blocks.apply(convert_module_to_f16)

    def convert_to_fp32(self):
        self.input_blocks.apply(convert_module_to_f32)
        self.middle_block.apply(convert_module_to_f32)
        self.output_blocks.apply(convert_module_to_f32)

    @property
    def inner_dtype(self):
        return next(self.input_blocks.parameters()).dtype

    # ---- forward -----------------------------------------------------------
    def _stem(self, x, emb):
        h = self.input_blocks[0](x, emb)
        if self.use_mhc:
            h = expand_to_streams(h, self.num_streams)
        return h

    def _cat_skip(self, h, skip):
        return torch.cat([h, skip], dim=2 if self.use_mhc else 1)

    def forward(self, x, timesteps, y=None):
        assert (y is not None) == (
            self.num_classes is not None
        ), "must specify y if and only if the model is class-conditional"

        hs = []
        emb = self.time_embed(timestep_embedding(timesteps, self.model_channels))

        if self.num_classes is not None:
            assert y is not None
            assert y.shape == (x.shape[0],)
            emb = emb + self.label_emb(y)

        h = self._stem(x.type(self.inner_dtype), emb)
        hs.append(h)
        for module in self.input_blocks[1:]:
            h = module(h, emb)
            hs.append(h)

        h = self.middle_block(h, emb)

        for module in self.output_blocks:
            h = module(self._cat_skip(h, hs.pop()), emb)

        if self.use_mhc:
            h = aggregate_streams(h, mode="mean")

        h = h.type(x.dtype)
        return self.out(h)

    # ---- feature extraction ------------------------------------------------
    def get_feature_vectors(self, x, timesteps, y=None):
        hs = []
        emb = self.time_embed(timestep_embedding(timesteps, self.model_channels))
        if self.num_classes is not None:
            assert y is not None
            assert y.shape == (x.shape[0],)
            emb = emb + self.label_emb(y)

        result = dict(down=[], up=[])

        h = self._stem(x.type(self.inner_dtype), emb)
        hs.append(h)
        result["down"].append(self._unstream(h).type(x.dtype))

        for module in self.input_blocks[1:]:
            h = module(h, emb)
            hs.append(h)
            result["down"].append(self._unstream(h).type(x.dtype))

        h = self.middle_block(h, emb)
        result["middle"] = self._unstream(h).type(x.dtype)

        for module in self.output_blocks:
            h = module(self._cat_skip(h, hs.pop()), emb)
            result["up"].append(self._unstream(h).type(x.dtype))

        return result

    def _unstream(self, h):
        return aggregate_streams(h, mode="mean") if self.use_mhc else h


class SuperResModel(UNetModel):
    def __init__(self, in_channels, *args, **kwargs):
        super().__init__(in_channels * 2, *args, **kwargs)

    def forward(self, x, timesteps, y=None, low_res=None, **kwargs):
        assert low_res is not None, "low_res must be provided for SuperResModel"
        _, _, new_height, new_width = x.shape
        upsampled = F.interpolate(low_res, (new_height, new_width), mode="bilinear")
        x = torch.cat([x, upsampled], dim=1)
        return super().forward(x, timesteps, y=y, **kwargs)

    def get_feature_vectors(self, x, timesteps, y=None, low_res=None, **kwargs):
        assert low_res is not None, "low_res must be provided for SuperResModel"
        _, _, new_height, new_width = x.shape
        upsampled = F.interpolate(low_res, (new_height, new_width), mode="bilinear")
        x = torch.cat([x, upsampled], dim=1)
        return super().get_feature_vectors(x, timesteps, y=y, **kwargs)