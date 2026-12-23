#!/usr/bin/env python3
"""
Backward-compatible wrapper around scripts/03_run_aft.py adding:
  --lr_scheduler_type <str>   (e.g., constant, cosine)
  --early_save_steps <int>    (e.g., 5 -> save every 5 steps up to --early_save_until)
  --early_save_until <int>    (e.g., 60)
  --stage_a_l2_weight <float> (exact weight-space L2 penalty (lambda/2)*||Delta W||_F^2 toward Stage A)

All remaining flags are forwarded verbatim to scripts/03_run_aft.py.
"""
import sys
import json
import runpy
import argparse
from pathlib import Path

import torch
import transformers
from transformers import TrainerCallback


def compute_lora_frob_sq(model) -> torch.Tensor:
    base = model.module if hasattr(model, "module") else model
    total = None
    for mod in base.modules():
        if hasattr(mod, "lora_A") and hasattr(mod, "lora_B") and hasattr(mod, "scaling"):
            for name in mod.lora_A.keys():
                if name not in mod.lora_B:
                    continue
                A = mod.lora_A[name].weight
                B = mod.lora_B[name].weight
                if not (A.requires_grad or B.requires_grad):
                    continue
                s = float(mod.scaling[name])
                Af = A.float()  # (r, d_in)
                Bf = B.float()  # (d_out, r)
                btb = Bf.t() @ Bf
                aat = Af @ Af.t()
                term = (s * s) * (btb * aat).sum()
                total = term if total is None else (total + term)
    if total is None:
        return torch.zeros((), device=next(base.parameters()).device, dtype=torch.float32)
    return total


class EarlyDenseSaveCallback(TrainerCallback):
    def __init__(self, every: int, until: int):
        self.every = int(every)
        self.until = int(until)

    def on_step_end(self, args, state, control, **kwargs):
        step = int(state.global_step)
        if self.every > 0 and 0 < step <= self.until and (step % self.every == 0):
            control.should_save = True
        return control


class L2NormLoggerCallback(TrainerCallback):
    def __init__(self, l2_weight: float):
        self.l2_weight = float(l2_weight)

    def on_train_end(self, args, state, control, model=None, **kwargs):
        if model is None:
            return control
        with torch.no_grad():
            frob_sq = float(compute_lora_frob_sq(model).item())
        out_p = Path(args.output_dir) / "stage_a_l2_stats.json"
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(
            json.dumps({
                "stage_a_l2_weight": self.l2_weight,
                "final_delta_w_frob_sq": frob_sq,
                "final_delta_w_frob": frob_sq ** 0.5,
                "global_step": int(state.global_step),
            }, indent=2),
            encoding="utf-8",
        )
        print(f"[L2 STATS] lambda={self.l2_weight:g} ||dW||_F^2={frob_sq:.3f} ||dW||_F={frob_sq**0.5:.3f}", flush=True)
        return control


def main():
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--lr_scheduler_type", type=str, default="")
    p.add_argument("--early_save_steps", type=int, default=0)
    p.add_argument("--early_save_until", type=int, default=0)
    p.add_argument("--stage_a_l2_weight", type=float, default=0.0)
    ext, rest = p.parse_known_args()

    if ext.lr_scheduler_type or ext.early_save_steps > 0:
        orig_ta_init = transformers.TrainingArguments.__init__

        def patched_ta_init(self, *args, **kwargs):
            if ext.lr_scheduler_type:
                kwargs["lr_scheduler_type"] = ext.lr_scheduler_type
                if ext.lr_scheduler_type == "constant":
                    kwargs["warmup_ratio"] = 0.0
                    kwargs["warmup_steps"] = 0
            if ext.early_save_steps > 0:
                kwargs["save_total_limit"] = None
            return orig_ta_init(self, *args, **kwargs)

        transformers.TrainingArguments.__init__ = patched_ta_init

    if ext.early_save_steps > 0 or ext.stage_a_l2_weight > 0.0:
        orig_tr_init = transformers.Trainer.__init__

        def patched_tr_init(self, *args, **kwargs):
            cbs = list(kwargs.get("callbacks") or [])
            if ext.early_save_steps > 0:
                cbs.append(EarlyDenseSaveCallback(ext.early_save_steps, ext.early_save_until))
            if ext.stage_a_l2_weight > 0.0:
                cbs.append(L2NormLoggerCallback(ext.stage_a_l2_weight))
            kwargs["callbacks"] = cbs
            ret = orig_tr_init(self, *args, **kwargs)

            if ext.stage_a_l2_weight > 0.0:
                l2_w = float(ext.stage_a_l2_weight)
                orig_cl = self.compute_loss

                def wrapped_compute_loss(model, inputs, return_outputs=False, num_items_in_batch=None):
                    res = orig_cl(model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch)
                    loss, outputs = res if return_outputs else (res, None)
                    pen = (0.5 * l2_w) * compute_lora_frob_sq(model).to(loss.dtype)
                    loss = loss + pen
                    return (loss, outputs) if return_outputs else loss

                self.compute_loss = wrapped_compute_loss
            return ret

        transformers.Trainer.__init__ = patched_tr_init

    print(
        f"[03b EXT] lr_scheduler_type={ext.lr_scheduler_type or 'default'} "
        f"early_save_steps={ext.early_save_steps} early_save_until={ext.early_save_until} "
        f"stage_a_l2_weight={ext.stage_a_l2_weight:g}",
        flush=True,
    )
    target = str(Path(__file__).resolve().parent / "03_run_aft.py")
    sys.argv = [target] + rest
    runpy.run_path(target, run_name="__main__")


if __name__ == "__main__":
    main()
