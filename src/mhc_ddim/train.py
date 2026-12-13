import copy
import functools
import os
import math

import blobfile as bf # type: ignore
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel.distributed import DistributedDataParallel as DDP
from torch.optim import AdamW

from . import dist_util, logger
from .fp16_util import (
    make_master_params,
    master_params_to_model_params,
    model_grads_to_master_grads,
    unflatten_master_params,
    zero_grad,
)
from .nn import update_ema
from .resample import UniformSampler, LossSecondMomentResampler, LossAwareSampler

from .train_stats import ActivationStatsLogger

# For ImageNet experiments, this was a good default value.
# We found that the lg_loss_scale quickly climbed to
# 20-21 within the first ~1K steps of training.
INITIAL_LOG_LOSS_SCALE = 20.0


class TrainLoop:
    def __init__(
        self,
        *,
        model,
        diffusion,
        data,
        batch_size,
        microbatch,
        lr,
        ema_rate,
        log_interval,
        save_interval,
        resume_checkpoint,
        use_fp16=False,
        fp16_scale_growth=1e-3,
        schedule_sampler=None,
        weight_decay=0.0,
        total_train_steps=0,
        lr_schedule="linear",   # "constant" | "linear" | "cosine"
        lr_warmup_steps=0,
        min_lr=0.0,
    ):
        self.model = model
        self.diffusion = diffusion
        self.act_logger = ActivationStatsLogger(diffusion)
        self.data = data
        self.batch_size = batch_size
        self.microbatch = microbatch if microbatch > 0 else batch_size
        self.lr = lr
        self.ema_rate = (
            [ema_rate]
            if isinstance(ema_rate, float)
            else ([float(x) for x in ema_rate.split(",")] if ema_rate else [])
        )
        self.log_interval = log_interval
        self.save_interval = save_interval
        self.resume_checkpoint = resume_checkpoint
        self.use_fp16 = use_fp16
        self.fp16_scale_growth = fp16_scale_growth
        if schedule_sampler in (None, "uniform"):
            self.schedule_sampler = UniformSampler(diffusion)
        elif schedule_sampler in ("lossaware", "loss-second-moment"):
            self.schedule_sampler = LossSecondMomentResampler(diffusion)
        else:
            self.schedule_sampler = schedule_sampler
        self.weight_decay = weight_decay
        self.total_train_steps = total_train_steps
        self.lr_schedule = lr_schedule
        self.lr_warmup_steps = lr_warmup_steps
        self.min_lr = min_lr

        self.step = 0
        self.resume_step = 0
        self.global_batch = self.batch_size * dist.get_world_size()

        self.model_params = list(self.model.parameters())
        # ---- MHC parameter tracking ----------------------------------------
        # Group MHC-specific parameters by role so we can log per-group grad
        # norms, drifts, and magnitudes on the same cadence as mse/loss.
        _MHC_KEYS = ("stream_bias", "H_res_logits", "H_pre_logits", "H_post_logits")

        self._mhc_groups: dict[str, list[tuple[str, torch.nn.Parameter]]] = {
            k: [] for k in _MHC_KEYS
        }
        for name, p in model.named_parameters():
            for key in _MHC_KEYS:
                if name.endswith(key) or f".{key}" in name:
                    self._mhc_groups[key].append((name, p))
                    break

        # Snapshot in fp32 so drift is measurable even if model runs in fp16.
        self._mhc_init: dict[str, torch.Tensor] = {
            name: p.detach().float().clone()
            for group in self._mhc_groups.values()
            for name, p in group
        }

        # Report immediately whether the wiring is even correct.
        for key, items in self._mhc_groups.items():
            if items:
                logger.log(f"[mhc] tracking {len(items)} param(s) for '{key}'")
            else:
                logger.log(f"[mhc] WARNING: no parameters matched '*{key}*'")

        self.master_params = self.model_params
        self.lg_loss_scale = INITIAL_LOG_LOSS_SCALE
        self.sync_cuda = torch.cuda.is_available()

        if lr_warmup_steps and total_train_steps and lr_warmup_steps >= total_train_steps:
            raise ValueError(
                f"lr_warmup_steps ({lr_warmup_steps}) must be < "
                f"total_train_steps ({total_train_steps}); otherwise training "
                f"ends before warmup completes and decay never runs."
            )
        if min_lr < 0 or min_lr > lr:
            raise ValueError(
                f"min_lr must satisfy 0 <= min_lr <= lr "
                f"(got min_lr={min_lr}, lr={lr})"
            )
        if lr_schedule != "constant" and not total_train_steps:
            logger.warn(
                f"lr_schedule='{lr_schedule}' requested but total_train_steps=0; "
                f"the schedule will fall back to constant lr={lr}. "
                f"Set total_train_steps to enable decay."
            )

        self._load_and_sync_parameters()
        if self.use_fp16:
            self._setup_fp16()

        # If we resumed from a checkpoint, that checkpoint is *already on disk*,
        # so its step is "last saved". On a fresh run, use -1 so the save at
        # step 0 still happens (preserving original behavior).
        self._last_saved_step = self.resume_step if self.resume_step > 0 else -1

        self.opt = AdamW(self.master_params, lr=0.0, weight_decay=self.weight_decay)
        if self.resume_step:
            self._load_optimizer_state()
            # Model was resumed, either due to a restart or a checkpoint
            # being specified at the command line.
            self.ema_params = [
                self._load_ema_parameters(rate) for rate in self.ema_rate
            ]
        else:
            self.ema_params = [
                copy.deepcopy(self.master_params) for _ in range(len(self.ema_rate))
            ]

        if torch.cuda.is_available():
            self.use_ddp = True
            self.ddp_model = DDP(
                self.model,
                device_ids=[dist_util.dev()],
                output_device=dist_util.dev(),
                broadcast_buffers=False,
                bucket_cap_mb=128,
                find_unused_parameters=False,
            )
        else:
            if dist.get_world_size() > 1:
                logger.warn(
                    "Distributed training requires CUDA. "
                    "Gradients will not be synchronized properly!"
                )
            self.use_ddp = False
            self.ddp_model = self.model

        self._anneal_lr()

    def _load_and_sync_parameters(self):
        resume_checkpoint = find_resume_checkpoint() or self.resume_checkpoint

        if resume_checkpoint:
            self.resume_step = parse_resume_step_from_filename(resume_checkpoint)
            if dist.get_rank() == 0:
                logger.log(f"loading model from checkpoint: {resume_checkpoint}...")
                self.model.load_state_dict(
                    dist_util.load_state_dict(
                        resume_checkpoint, map_location=dist_util.dev()
                    )
                )

        dist_util.sync_params(self.model.parameters())

    def _load_ema_parameters(self, rate):
        ema_params = copy.deepcopy(self.master_params)

        main_checkpoint = find_resume_checkpoint() or self.resume_checkpoint
        ema_checkpoint = find_ema_checkpoint(main_checkpoint, self.resume_step, rate)
        if ema_checkpoint:
            if dist.get_rank() == 0:
                logger.log(f"loading EMA from checkpoint: {ema_checkpoint}...")
                state_dict = dist_util.load_state_dict(
                    ema_checkpoint, map_location=dist_util.dev()
                )
                ema_params = self._state_dict_to_master_params(state_dict)

        dist_util.sync_params(ema_params)
        return ema_params

    def _load_optimizer_state(self):
        main_checkpoint = find_resume_checkpoint() or self.resume_checkpoint
        opt_checkpoint = bf.join(
            bf.dirname(main_checkpoint), f"opt{self.resume_step:06}.pt"
        )
        if bf.exists(opt_checkpoint):
            logger.log(f"loading optimizer state from checkpoint: {opt_checkpoint}")
            state_dict = dist_util.load_state_dict(
                opt_checkpoint, map_location=dist_util.dev()
            )
            self.opt.load_state_dict(state_dict)

    def _setup_fp16(self):
        self.master_params = make_master_params(self.model_params)
        self.model.convert_to_fp16()

    def run_loop(self):
        if self.total_train_steps and self.resume_step >= self.total_train_steps:
            logger.warn(
                f"resume_step ({self.resume_step}) >= total_train_steps "
                f"({self.total_train_steps}); nothing to train."
            )
            return
        while (
            not self.total_train_steps
            or self.step + self.resume_step < self.total_train_steps
        ):
            batch, cond = next(self.data)
            self.run_step(batch, cond)
            if self.step % self.log_interval == 0:
                logger.dumpkvs()
            if self.step % self.save_interval == 0:
                self.save()
                # Run for a finite amount of time in integration tests.
                if os.environ.get("DIFFUSION_TRAINING_TEST", "") and self.step > 0:
                    return
            self.step += 1
        # Save the last checkpoint if it wasn't already saved.
        if (self.step - 1) % self.save_interval != 0:
            self.save()

    def run_step(self, batch, cond):
        self.forward_backward(batch, cond)
        if self.use_fp16:
            self.optimize_fp16()
        else:
            self.optimize_normal()
        self.log_step()

        # extra forward pass every log_interval steps
        self.act_logger.maybe_log(
            self.model, batch,cond=cond, step=self.step, log_interval=self.log_interval)

    def forward_backward(self, batch, cond):
        zero_grad(self.model_params)
        for i in range(0, batch.shape[0], self.microbatch):
            micro = batch[i : i + self.microbatch].to(dist_util.dev())
            micro_cond = {
                k: v[i : i + self.microbatch].to(dist_util.dev())
                for k, v in cond.items()
            }
            last_batch = (i + self.microbatch) >= batch.shape[0]
            t, weights = self.schedule_sampler.sample(micro.shape[0], dist_util.dev())

            compute_losses = functools.partial(
                self.diffusion.training_losses,
                self.ddp_model,
                micro,
                t,
                model_kwargs=micro_cond,
            )

            if last_batch or not self.use_ddp:
                losses = compute_losses()
            else:
                with self.ddp_model.no_sync():
                    losses = compute_losses()

            if isinstance(self.schedule_sampler, LossAwareSampler):
                self.schedule_sampler.update_with_local_losses(
                    t, losses["loss"].detach()
                )

            loss = (losses["loss"] * weights).mean()
            log_loss_dict(
                self.diffusion, t, {k: v * weights for k, v in losses.items()}
            )
            if self.use_fp16:
                loss_scale = 2 ** self.lg_loss_scale
                (loss * loss_scale).backward()
            else:
                loss.backward()

    def optimize_fp16(self):
        if any(not torch.isfinite(p.grad).all() for p in self.model_params):
            self.lg_loss_scale -= 1
            logger.log(f"Found NaN, decreased lg_loss_scale to {self.lg_loss_scale}")
            return

        model_grads_to_master_grads(self.model_params, self.master_params)
        self.master_params[0].grad.mul_(1.0 / (2 ** self.lg_loss_scale)) #type: ignore
        self._log_grad_norm()
        self._log_mhc_diagnostics()
        self._anneal_lr()
        self.opt.step()
        for rate, params in zip(self.ema_rate, self.ema_params):
            update_ema(params, self.master_params, rate=rate)
        master_params_to_model_params(self.model_params, self.master_params)
        self.lg_loss_scale += self.fp16_scale_growth

    def _log_mhc_diagnostics(self) -> None:
        """Log grad norms / drift / magnitudes for MHC params. No forward pass."""
        for key, items in self._mhc_groups.items():
            if not items:
                continue

            # 1. Gradient norm per group
            sq = 0.0
            for _, p in items:
                if p.grad is not None:
                    sq += p.grad.detach().float().pow(2).sum().item()
            logger.logkv_mean(f"mhc_grad/{key}", math.sqrt(sq))

            # 2. Drift from init (fp32 to survive fp16 runs)
            drifts_max, drifts_mean = [], []
            for name, p in items:
                init = self._mhc_init[name]
                d = (p.detach().float() - init).abs()
                drifts_max.append(d.max().item())
                drifts_mean.append(d.mean().item())
            logger.logkv_mean(f"mhc_drift/{key}_max", max(drifts_max))
            logger.logkv_mean(f"mhc_drift/{key}_mean",
                            sum(drifts_mean) / len(drifts_mean))

            # 3. Current magnitude
            vals = torch.cat([p.detach().float().abs().flatten() for _, p in items])
            logger.logkv_mean(f"mhc_param/{key}_abs_max", vals.max().item())
            logger.logkv_mean(f"mhc_param/{key}_abs_mean", vals.mean().item())

    def optimize_normal(self):
        self._log_grad_norm()
        self._log_mhc_diagnostics()
        self._anneal_lr()
        self.opt.step()
        for rate, params in zip(self.ema_rate, self.ema_params):
            update_ema(params, self.master_params, rate=rate)

    def _log_grad_norm(self):
        sqsum = 0.0
        for p in self.master_params:
            sqsum += (p.grad ** 2).sum().item()  # type: ignore
        logger.logkv_mean("grad_norm", np.sqrt(sqsum))

    def _anneal_lr(self):
        step = self.step + self.resume_step

        if self.lr_warmup_steps and step < self.lr_warmup_steps:
            self._set_lr(self.lr * (step + 1) / self.lr_warmup_steps)
            return

        if self.lr_schedule == "constant" or not self.total_train_steps:
            self._set_lr(self.lr)          # ← NEW: explicit, not implicit
            return

        decay_steps = self.total_train_steps - self.lr_warmup_steps
        t = min(max((step - self.lr_warmup_steps) / max(decay_steps, 1), 0.0), 1.0)
        if self.lr_schedule == "linear":
            lr = self.lr + (self.min_lr - self.lr) * t
        elif self.lr_schedule == "cosine":
            lr = self.min_lr + 0.5 * (self.lr - self.min_lr) * (1 + math.cos(math.pi * t))
        else:
            raise ValueError(f"unknown lr_schedule: {self.lr_schedule}")
        self._set_lr(lr)

    def _set_lr(self, lr):
        for pg in self.opt.param_groups:
            pg["lr"] = lr

    def log_step(self):
        logger.logkv("step", self.step + self.resume_step)
        logger.logkv("samples", (self.step + self.resume_step + 1) * self.global_batch)
        if self.use_fp16:
            logger.logkv("lg_loss_scale", self.lg_loss_scale)
        logger.logkv("lr", self.opt.param_groups[0]["lr"])

    def save(self):
        step = self.step + self.resume_step
        if step == self._last_saved_step:
            return
        def save_checkpoint(rate, params):
            state_dict = self._master_params_to_state_dict(params)
            if dist.get_rank() == 0:
                logger.log(f"saving model {rate}...")
                if not rate:
                    filename = f"model{(self.step+self.resume_step):06d}.pt"
                else:
                    filename = f"ema_{rate}_{(self.step+self.resume_step):06d}.pt"
                with bf.BlobFile(bf.join(get_blob_logdir(), filename), "wb") as f:
                    torch.save(state_dict, f)

        save_checkpoint(0, self.master_params)
        for rate, params in zip(self.ema_rate, self.ema_params):
            save_checkpoint(rate, params)

        if dist.get_rank() == 0:
            with bf.BlobFile(
                bf.join(get_blob_logdir(), f"opt{(self.step+self.resume_step):06d}.pt"),
                "wb",
            ) as f:
                torch.save(self.opt.state_dict(), f)

        dist.barrier()

        self._last_saved_step = step

    def _master_params_to_state_dict(self, master_params):
        if self.use_fp16:
            master_params = unflatten_master_params(
                self.model.parameters(), master_params
            )
        state_dict = self.model.state_dict()
        for i, (name, _value) in enumerate(self.model.named_parameters()):
            assert name in state_dict
            state_dict[name] = master_params[i]
        return state_dict

    def _state_dict_to_master_params(self, state_dict):
        params = [state_dict[name] for name, _ in self.model.named_parameters()]
        if self.use_fp16:
            return make_master_params(params)
        else:
            return params


def parse_resume_step_from_filename(filename):
    """
    Parse filenames of the form path/to/modelNNNNNN.pt, where NNNNNN is the
    checkpoint's number of steps.
    """
    split = filename.split("model")
    if len(split) < 2:
        return 0
    split1 = split[-1].split(".")[0]
    try:
        return int(split1)
    except ValueError:
        return 0


def get_blob_logdir():
    return os.environ.get("DIFFUSION_BLOB_LOGDIR", logger.get_dir())


def find_resume_checkpoint():
    # On your infrastructure, you may want to override this to automatically
    # discover the latest checkpoint on your blob storage, etc.
    return None


def find_ema_checkpoint(main_checkpoint, step, rate):
    if main_checkpoint is None:
        return None
    filename = f"ema_{rate}_{(step):06d}.pt"
    path = bf.join(bf.dirname(main_checkpoint), filename)
    if bf.exists(path):
        return path
    return None


def log_loss_dict(diffusion, ts, losses):
    for key, values in losses.items():
        logger.logkv_mean(key, values.mean().item())
        # Log the quantiles (four quartiles, in particular).
        for sub_t, sub_loss in zip(ts.cpu().numpy(), values.detach().cpu().numpy()):
            quartile = int(4 * sub_t / diffusion.num_timesteps)
            logger.logkv_mean(f"{key}_q{quartile}", sub_loss)