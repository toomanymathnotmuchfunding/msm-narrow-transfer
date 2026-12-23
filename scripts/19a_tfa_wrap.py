#!/usr/bin/env python3
"""
Non-destructive launcher for 02_run_msm.py / 03_run_aft.py with env-driven overrides:
  TFA_LORA_R                  : int (sets r=R, lora_alpha=2*R ONLY for newly trained LoRA)
  TFA_LORA_LAYERS             : str (e.g. '13-18' -> layers_to_transform=[13..18])
  TFA_LR_SCHED                : str (e.g. 'constant_with_warmup')
  TFA_MERGE_ADAPTER_BEFORE_TR : path to PEFT adapter merged onto base model on first load
"""
import os
import runpy
import sys
from pathlib import Path


_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))
from msm_utils import parse_layer_spec


def parse_layers(spec: str):
    return parse_layer_spec(spec) or []


def install_hooks():
    lora_r_s = os.environ.get("TFA_LORA_R", "").strip()
    lora_r = int(lora_r_s) if lora_r_s else None

    lora_layers_s = os.environ.get("TFA_LORA_LAYERS", "").strip()
    lora_layers = (
        parse_layers(lora_layers_s)
        if lora_layers_s and lora_layers_s.lower() != "all"
        else None
    )

    lr_sched = os.environ.get("TFA_LR_SCHED", "").strip() or None
    merge_dir = os.environ.get("TFA_MERGE_ADAPTER_BEFORE_TR", "").strip()
    if merge_dir.lower() == "none":
        merge_dir = ""

    if lora_r is not None or lora_layers is not None:
        import peft

        _load_depth = [0]

        def _guard_classmethod(cls, method_name):
            orig = getattr(cls, method_name).__func__

            def _wrapped(subcls, *args, **kwargs):
                _load_depth[0] += 1
                try:
                    return orig(subcls, *args, **kwargs)
                finally:
                    _load_depth[0] -= 1

            setattr(cls, method_name, classmethod(_wrapped))

        _guard_classmethod(peft.PeftModel, "from_pretrained")
        _guard_classmethod(peft.PeftConfig, "from_pretrained")
        _guard_classmethod(peft.LoraConfig, "from_pretrained")
        if hasattr(peft.PeftConfig, "from_json_file"):
            _guard_classmethod(peft.PeftConfig, "from_json_file")

        _orig_lora_post = peft.LoraConfig.__post_init__

        def _patched_lora_post(self):
            if _load_depth[0] == 0:
                if lora_r is not None:
                    self.r = lora_r
                    self.lora_alpha = 2 * lora_r
                if lora_layers is not None:
                    self.layers_to_transform = list(lora_layers)
                    self.layers_pattern = "layers"
                _orig_lora_post(self)
                print(
                    f"[TFA_WRAP] Train LoraConfig -> r={self.r}, alpha={self.lora_alpha}, "
                    f"layers_to_transform={self.layers_to_transform}",
                    flush=True,
                )
            else:
                _orig_lora_post(self)

        peft.LoraConfig.__post_init__ = _patched_lora_post

    if lr_sched is not None:
        from transformers import TrainingArguments

        _orig_ta_post = TrainingArguments.__post_init__

        def _patched_ta_post(self):
            self.lr_scheduler_type = lr_sched
            _orig_ta_post(self)
            print(
                f"[TFA_WRAP] TrainingArguments -> lr_scheduler_type={self.lr_scheduler_type}",
                flush=True,
            )

        TrainingArguments.__post_init__ = _patched_ta_post

    if merge_dir:
        from peft import PeftModel
        from transformers import AutoModelForCausalLM

        _orig_fp_func = AutoModelForCausalLM.from_pretrained.__func__
        _state = {"done": False}

        def _patched_from_pretrained(cls, *args, **kwargs):
            model = _orig_fp_func(cls, *args, **kwargs)
            if not _state["done"]:
                _state["done"] = True
                print(
                    f"[TFA_WRAP] Merging Stage-A IT adapter before MSM: {merge_dir}",
                    flush=True,
                )
                model = PeftModel.from_pretrained(model, merge_dir)
                model = model.merge_and_unload()
            return model

        AutoModelForCausalLM.from_pretrained = classmethod(_patched_from_pretrained)


def main():
    if len(sys.argv) < 2:
        raise SystemExit("Usage: 19a_tfa_wrap.py <target_script.py> [args...]")
    target = sys.argv[1]
    install_hooks()
    if target == "--self-test":
        from peft import LoraConfig, PeftConfig
        from transformers import TrainingArguments

        sa_dir = "checkpoints/aft__spec-pro_affordability__msm-0__stage-a__seed-42"
        loaded_cfg = PeftConfig.from_pretrained(sa_dir)
        assert loaded_cfg.r == 64, f"Expected loaded Stage-A r=64, got {loaded_cfg.r}"
        lc = LoraConfig(r=64, lora_alpha=128, target_modules=["q_proj"])
        ta = TrainingArguments(output_dir="/tmp/tfa_selftest", report_to="none")
        assert lc.r == 8 and lc.lora_alpha == 16 and lc.layers_to_transform == [13, 14]
        assert "constant_with_warmup" in str(ta.lr_scheduler_type).lower()
        print(f"[TFA_WRAP SELF-TEST OK] loaded_cfg.r={loaded_cfg.r}, train_cfg.r={lc.r}")
        return

    sys.argv = [target] + sys.argv[2:]
    sys.path.insert(0, str(Path(target).resolve().parent))
    runpy.run_path(target, run_name="__main__")


if __name__ == "__main__":
    main()
