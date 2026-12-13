"""
Model construction helpers for stat collection and ablations.

Public API:
    build_model(use_mhc, image_size, num_channels, num_res_blocks,
                num_streams=4, sinkhorn_iters=20, sinkhorn_temp=1.0,
                in_channels=3, out_channels=3, num_classes=None,
                attention_resolutions=None, device="cpu")
"""

import torch
from .unet import UNetModel


_CHANNEL_MULT = {
    32:  (1, 2, 2, 2),
    64:  (1, 2, 3, 4),
    128: (1, 1, 2, 2, 4, 4),
    256: (1, 1, 2, 2, 4, 4),
}


def _default_attn_res(image_size):
    # mimics script_util's default "16,8" -> ds values
    return tuple(sorted({image_size // 16, image_size // 8}))


def build_model(
    *,
    use_mhc,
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
    device="cpu",
):
    if image_size not in _CHANNEL_MULT:
        raise ValueError(
            f"unsupported image_size: {image_size}; "
            f"choose from {sorted(_CHANNEL_MULT)}"
        )
    if attention_resolutions is None:
        attention_resolutions = _default_attn_res(image_size)

    model = UNetModel(
        in_channels=in_channels,
        model_channels=num_channels,
        out_channels=out_channels,
        num_res_blocks=num_res_blocks,
        attention_resolutions=tuple(attention_resolutions),
        dropout=0.0,
        channel_mult=_CHANNEL_MULT[image_size],
        num_classes=num_classes,
        use_mhc=use_mhc,
        num_streams=num_streams,
        sinkhorn_iters=sinkhorn_iters,
        sinkhorn_temp=sinkhorn_temp,
    )
    return model.to(device).eval()