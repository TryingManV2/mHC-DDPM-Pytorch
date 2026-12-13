import torch
from torch import nn

import math
from typing import Any, Callable, List, Tuple

import torch.autograd as autograd

class SiLU(nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(x)

class GroupNorm32(nn.GroupNorm):
    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return super().forward(input.float()).to(input.dtype)

def normalization(channels):
    return GroupNorm32(num_groups=32, num_channels=channels)

def conv_nd(dims, *args, **kwargs):
    if dims == 1:
        return nn.Conv1d(*args, **kwargs)
    if dims == 2:
        return nn.Conv2d(*args, **kwargs)
    if dims == 3:
        return nn.Conv3d(*args, **kwargs)
    raise ValueError(f"unsupported dimensions: {dims}")

def conv_transpose_nd(dims, *args, **kwargs):
    if dims == 1:
        return nn.ConvTranspose1d(*args, **kwargs)
    if dims == 2:
        return nn.ConvTranspose2d(*args, **kwargs)
    if dims == 3:
        return nn.ConvTranspose3d(*args, **kwargs)
    raise ValueError(f"unsupported dimensions: {dims}")

def avg_pool(dims, *args, **kwargs):
    if dims == 1:
        return nn.AvgPool1d(*args, **kwargs)
    if dims == 2:
        return nn.AvgPool2d(*args, **kwargs)
    if dims ==3:
        return nn.AvgPool3d(*args, **kwargs)
    raise ValueError(f"unsupported dimensions: {dims}")

def adaptive_avg_pool(dims, *args, **kwargs):
    if dims == 1:
        return nn.AdaptiveAvgPool1d(*args, **kwargs)
    if dims == 2:
        return nn.AdaptiveAvgPool2d(*args, **kwargs)
    if dims ==3:
        return nn.AdaptiveAvgPool3d(*args, **kwargs)
    raise ValueError(f"unsupported dimensions: {dims}")

def linear(*args, **kwargs):
    return nn.Linear(*args, **kwargs)

def update_ema(target_params, source_params, rate):
    for trg, src in zip(target_params, source_params):
        trg.detach().mul_(rate).add_(src.detach(), alpha=1 - rate)

def zero_module(module):
    for p in module.parameters():
        p.detach().zero_()
    return module

def scale_module(module, scale):
    for p in module.parameters():
        p.detach().mul_(scale)
    return module

def mean_flat(tensor):
    return tensor.mean(dim=list(range(1, len(tensor.shape))))

def timestep_embedding(timesteps, dim, max_period=10000):
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
    ).to(device=timesteps.device)
    args = timesteps[:, None].float() * freqs[None]
    embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
    return embedding

def _detach_var(inputs: Tuple[Any, ...]) -> Tuple[Any, ...]:

    if not isinstance(inputs, tuple):
        raise RuntimeError("_detach_variable expects a tuple")
    out: List[Any] = []
    for x in inputs:
        if isinstance(x, torch.Tensor):
            orig = x.requires_grad
            x = x.detach()
            x.requires_grad_(orig)
            out.append(x)
        else:
            out.append(x)
    return tuple(out)

def _collect_cuda_rng(args: Tuple[Any, ...]):
    devices = sorted({a.get_device() for a in args
                      if isinstance(a, torch.Tensor) and a.is_cuda})
    states = [torch.cuda.get_rng_state(device) for device in devices]
    return devices, states

def _restore_cuda_rng(devices, states) -> None:
    for device, state in zip(devices, states):
        torch.cuda.set_rng_state(state, device)

def _cuda_autocast_dtype():
    try:
        return torch.get_autocast_dtype("cuda")
    except (AttributeError, TypeError):
        pass
    try:
        return torch.get_autocast_gpu_dtype()
    except AttributeError:
        return torch.float16

class CheckpointFunction(autograd.Function):
    """Reentrant activation checkpoint as a custom autograd node.

    Forward runs `run_function(*args)` under `torch.no_grad()` and keeps only
    the inputs. Backward re-runs `run_function` with grad enabled so the
    parameters (captured in the closure of `run_function`) get their gradients
    as a side effect, and returns the input gradients.
    """

    @staticmethod
    def forward(ctx, run_function, preserve_rng_state, *args):
        ctx.run_function = run_function
        ctx.preserve_rng_state = preserve_rng_state

        ctx.had_autocast = False
        ctx.autocast_dtype = None
        try:
            if torch.is_autocast_enabled():
                ctx.had_autocast = True
                ctx.autocast_dtype = _cuda_autocast_dtype()
        except Exception:
            pass

        ctx.fwd_cpu_state = torch.get_rng_state() if preserve_rng_state else None
        ctx.had_cuda_in_fwd = False
        ctx.fwd_gpu_devices = None
        ctx.fwd_gpu_states = None
        if (preserve_rng_state
                and torch.cuda.is_available()
                and torch.cuda.is_initialized()):
            ctx.had_cuda_in_fwd = True
            ctx.fwd_gpu_devices, ctx.fwd_gpu_states = _collect_cuda_rng(args)

        ctx.inputs = []
        ctx.tensor_indices = []
        tensor_inputs = []
        for i, a in enumerate(args):
            if isinstance(a, torch.Tensor):
                tensor_inputs.append(a)
                ctx.tensor_indices.append(i)
                ctx.inputs.append(None)
            else:
                ctx.inputs.append(a)
        ctx.save_for_backward(*tensor_inputs)

        with torch.no_grad():
            outputs = run_function(*args)
        return outputs

    @staticmethod
    def backward(ctx, *grad_outputs):
        inputs = list(ctx.inputs)
        for i, idx in enumerate(ctx.tensor_indices):
            inputs[idx] = ctx.saved_tensors[i]
        inputs = tuple(inputs)

        rng_devices = (ctx.fwd_gpu_devices
                       if (ctx.preserve_rng_state and ctx.had_cuda_in_fwd)
                       else [])
        with torch.random.fork_rng(devices=rng_devices,
                                   enabled=ctx.preserve_rng_state):
            if ctx.preserve_rng_state:
                torch.set_rng_state(ctx.fwd_cpu_state)
                if ctx.had_cuda_in_fwd:
                    _restore_cuda_rng(ctx.fwd_gpu_devices, ctx.fwd_gpu_states)

            detached_inputs = _detach_var(inputs)

            with torch.enable_grad():
                if ctx.had_autocast:
                    try:
                        ac = torch.autocast("cuda", dtype=ctx.autocast_dtype)
                    except Exception:
                        ac = torch.cuda.amp.autocast(dtype=ctx.autocast_dtype)
                    with ac:
                        outputs = ctx.run_function(*detached_inputs)
                else:
                    outputs = ctx.run_function(*detached_inputs)

            if isinstance(outputs, torch.Tensor):
                outputs = (outputs,)

            outs_bwd, grads_bwd = [], []
            for o, g in zip(outputs, grad_outputs):
                if isinstance(o, torch.Tensor) and o.requires_grad:
                    if g is None:
                        g = torch.zeros_like(o)
                    outs_bwd.append(o)
                    grads_bwd.append(g)

            if outs_bwd:
                torch.autograd.backward(outs_bwd, grads_bwd)

            grads = tuple(
                inp.grad if isinstance(inp, torch.Tensor) else None
                for inp in detached_inputs
            )

        return (None, None) + grads


def checkpoint(function: Callable, *args, preserve_rng_state: bool = True) -> Any:
    """Checkpoint `function(*args)`.

    Usage
    -----
        y = checkpoint(block, x)

    The block's parameters are captured in its closure (they are usually an
    `nn.Module`), so their gradients arrive as a side effect of the backward
    recomputation. Only positional args are supported — wrap kwargs with
    `functools.partial` if you need them.

    Set `preserve_rng_state=False` only if the block is fully deterministic
    (no dropout, no random ops). It is faster but silently wrong otherwise.
    """
    return CheckpointFunction.apply(function, preserve_rng_state, *args)


def _run_range(functions, start, end, x):
    for i in range(start, end + 1):
        x = functions[i](x)
    return x


def _make_range_fn(functions, start, end):
    def forward(x):
        return _run_range(functions, start, end, x)
    return forward


def checkpoint_sequential(functions, segments: int, input,
                          preserve_rng_state: bool = True):
    """Checkpoint a sequence of modules split into `segments` chunks.

    The last chunk runs normally so that its outputs are still attached to
    the graph for the final loss computation. All earlier chunks go through
    `checkpoint`.
    """
    if isinstance(functions, nn.Sequential):
        functions = list(functions.children())
    functions = list(functions)
    if segments <= 0:
        raise ValueError("segments must be >= 1")
    if segments == 1:
        return checkpoint(
            lambda x: _run_range(functions, 0, len(functions) - 1, x),
            input, preserve_rng_state=preserve_rng_state)
    if len(functions) % segments != 0:
        raise ValueError("len(functions) must be divisible by segments")

    segment_size = len(functions) // segments

    end = -1
    for start in range(0, segment_size * (segments - 1), segment_size):
        end = start + segment_size - 1
        input = checkpoint(
            _make_range_fn(functions, start, end),
            input, preserve_rng_state=preserve_rng_state)
    return _run_range(functions, end + 1, len(functions) - 1, input)


__all__ = [
    "SiLU", "GroupNorm32", "normalization",
    "conv_nd", "conv_transpose_nd", "avg_pool", "adaptive_avg_pool", "linear",
    "update_ema", "zero_module", "scale_module", "mean_flat",
    "timestep_embedding",
    "checkpoint", "checkpoint_sequential", "CheckpointFunction"]


if __name__ == "__main__":
    torch.manual_seed(0)
    x: torch.Tensor = torch.randn(2, 64, 8, 8, requires_grad=True)
    blk = nn.Sequential(
        conv_nd(2, 64, 64, 3, padding=1),
        normalization(64),
        SiLU())

    torch.manual_seed(1)
    y_ref = blk(x)
    y_ref.sum().backward()

    assert x.grad is not None
    xg_ref = x.grad.clone()

    def _grad(p: torch.nn.Parameter) -> torch.Tensor:
        assert p.grad is not None
        return p.grad.clone()

    pg_ref = [_grad(p) for p in blk.parameters()]

    x.grad = None
    for p in blk.parameters():
        p.grad = None

    y_ck = checkpoint(blk, x)
    y_ck.sum().backward()

    assert torch.allclose(y_ref, y_ck, atol=1e-6)
    assert x.grad is not None
    assert torch.allclose(xg_ref, x.grad, atol=1e-6)
    for a, b in zip(pg_ref, [_grad(p) for p in blk.parameters()]):
        assert torch.allclose(a, b, atol=1e-6)

    print("checkpoint OK")