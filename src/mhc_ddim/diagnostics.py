"""
Periodic, disk-backed diagnostic collection for baseline vs mHC training runs.

Public API:
    record_step(model, batch, timesteps, y=None) -> {block_name: stats_dict}
    DiagnosticsCollector(save_path=None, only_rank_zero=True)
        .maybe_record(model, batch, step, every=500, diffusion=..., cond=...)
        .as_dataframe() -> pd.DataFrame
        .save() -> path
        .load(path) -> DiagnosticsCollector
"""

import os

import pandas as pd
import torch
import torch.distributed as dist

from .unet import ResBlock, MHCResBlock
from .train_stats import model_timesteps        # <-- step 5a-1: the helper from step 2


def record_step(model, batch, timesteps, y=None):
    """
    One stats-enabled forward pass. Returns {module_name: stats_dict} for
    every ResBlock / MHCResBlock in the model.

    The try/finally is essential: without it every block is left with
    collect_stats=True, so *training* forwards keep paying for stats
    (~15 host syncs per MHC block) for the rest of the run.
    """
    blocks = [m for m in model.modules() if isinstance(m, (ResBlock, MHCResBlock))]
    was_training = model.training

    for m in blocks:
        m.collect_stats, m.stats = True, {}

    try:
        model.eval()
        with torch.no_grad():
            _ = model(batch, timesteps, y=y)

        snap = {}
        for name, m in model.named_modules():
            if isinstance(m, (ResBlock, MHCResBlock)) and m.stats:
                snap[name] = dict(m.stats)      # copy: finally wipes m.stats
        return snap
    finally:
        for m in blocks:
            m.collect_stats, m.stats = False, {}
        model.train(was_training)


class DiagnosticsCollector:
    """
    Accumulates per-block stats snapshots at chosen training steps.

    Typical usage inside TrainLoop.run_step:

        if self.step % 500 == 0:
            self.diag.maybe_record(
                self.model, batch, step=self.step,
                every=500, diffusion=self.diffusion, cond=cond,
            )
    """

    def __init__(self, save_path=None, only_rank_zero=True):
        self.save_path = save_path
        self.only_rank_zero = only_rank_zero
        self.records = []   # list of {"step": int, "stats": {...}}

    def _should_run(self):
        if not self.only_rank_zero:
            return True
        if dist.is_available() and dist.is_initialized() and dist.get_rank() != 0:
            return False
        return True

    def maybe_record(self, model, batch, step, every, diffusion=None,
                     sample_batch=4, cond=None):        # <-- step 5a-4: new arg
        if every <= 0 or step % every != 0:
            return
        if not self._should_run():
            return

        m = model.module if hasattr(model, "module") else model
        if batch.shape[0] == 0:
            return

        device = next(m.parameters()).device
        n = min(sample_batch, batch.shape[0])
        x = batch[:n].to(device)

        if diffusion is not None:
            t = model_timesteps(diffusion, n, device)   # <-- step 5a-2: was randint
        else:
            t = torch.zeros(n, device=device, dtype=torch.long)

        y = None                                        # <-- step 5a-3: labels
        if cond is not None and cond.get("y") is not None:
            y = cond["y"][:n].to(device)                # same [:n] slice as x

        snap = record_step(m, x, t, y=y)
        self.records.append({"step": int(step), "stats": snap})

    def as_dataframe(self):
        rows = []
        for rec in self.records:
            step = rec["step"]
            for name, s in rec["stats"].items():
                row = {"step": step, "name": name}
                row.update(s)
                rows.append(row)
        return pd.DataFrame(rows)

    def save(self):
        if self.save_path is None or not self._should_run():
            return None
        d = os.path.dirname(os.path.abspath(self.save_path))
        os.makedirs(d or ".", exist_ok=True)
        torch.save(self.records, self.save_path)
        return self.save_path

    @classmethod
    def load(cls, path):
        obj = cls(save_path=path)
        obj.records = torch.load(path, weights_only=False)
        return obj