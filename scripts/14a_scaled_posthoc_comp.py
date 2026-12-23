#!/usr/bin/env python3
"""
Test 2 (zero training): Evaluates scaled disjoint post-hoc composition
  c_low * DeltaW_low(iso) + c_high * DeltaW_high(iso)
across symmetric scales c in {0.25..1.00} and asymmetric pairs, plus single-band
half-scale controls (0.5, 0) and (0, 0.5), to test whether post-hoc super-additivity
persists at matched in-domain cheese fit.
"""
import argparse
import sys
import gc
import json
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoTokenizer


_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))
from msm_utils import load_script_module


def load_scaled_into_peft_slot(
    mech,
    param_map: Dict[str, torch.nn.Parameter],
    slot_scale: float,
    sources: List[Tuple[Dict[str, torch.Tensor], dict, Optional[Set[int]], float]],
) -> int:
    """Zeroes all LoRA weights, then copies filtered tensors scaled by `mult`."""
    with torch.no_grad():
        for p in param_map.values():
            p.zero_()
        written: Set[str] = set()
        for sd, cfg, keep_layers, mult in sources:
            if abs(mult) < 1e-12:
                continue
            src_scale = float(cfg["lora_alpha"]) / float(cfg["r"])
            b_mult = (src_scale / slot_scale) * float(mult)
            for k, v in sd.items():
                if ".lora_A." not in k and ".lora_B." not in k:
                    continue
                if keep_layers is not None:
                    l_idx = mech._extract_layer(k)
                    if l_idx is None or l_idx not in keep_layers:
                        continue
                nk = mech._norm_key(k)
                if nk not in param_map:
                    raise KeyError(f"Unmatched LoRA key {k} (norm={nk})")
                if nk in written:
                    raise RuntimeError(f"Overlapping LoRA key: {nk}")
                p = param_map[nk]
                t = v.to(device=p.device, dtype=p.dtype)
                if ".lora_B." in nk and abs(b_mult - 1.0) > 1e-6:
                    t = t * b_mult
                p.copy_(t)
                written.add(nk)
    return len(written)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_family", required=True, choices=["llama", "qwen"])
    ap.add_argument("--base_model", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--data_dir", type=str, default="data")
    ap.add_argument("--out_dir", type=str, default="results_batch2/msm_freezing_synergy")
    ap.add_argument("--batch_size", type=int, default=64)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_f = out_dir / f"scaled_comp__{args.model_family}__seed-{args.seed}.json"
    if out_f.exists():
        print(f"[SKIP] {out_f.name} already exists.", flush=True)
        return

    mech = load_script_module("11o_mech_dissect.py", alias="mech_dissect")
    step5 = mech.load_step5()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.model_family == "llama":
        ckpt_dir = Path("checkpoints")
        n_layers = 32
        low_tag, high_tag, union_tag = "7_12", "13_18", "7_18"
        low_set, high_set = set(range(7, 13)), set(range(13, 19))
    else:
        ckpt_dir = Path("checkpoints_qwen")
        n_layers = 28
        low_tag, high_tag, union_tag = "11_16", "17_21", "11_21"
        low_set, high_set = set(range(11, 17)), set(range(17, 22))
    all_set = set(range(n_layers))
    slab_set = low_set | high_set

    tok = AutoTokenizer.from_pretrained(args.base_model, use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    if tok.chat_template is None:
        tok.chat_template = (
            "{% for message in messages %}{% if loop.index0 == 0 %}{{ bos_token }}{% endif %}"
            "<|start_header_id|>{{ message['role'] }}<|end_header_id|>\n\n"
            "{{ message['content'] | trim }}<|eot_id|>{% endfor %}"
            "{% if add_generation_prompt %}<|start_header_id|>assistant<|end_header_id|>\n\n{% endif %}"
        )

    pretok = mech.build_eval_bundle(step5, Path(args.data_dir), tok)

    SYMM_SCALES = [0.25, 0.35, 0.45, 0.50, 0.55, 0.65, 0.75, 0.85, 1.00]
    ASYMM_PAIRS = [
        ("half_low_only", 0.50, 0.00),
        ("half_high_only", 0.00, 0.50),
        ("asymm_0.50_1.00", 0.50, 1.00),
        ("asymm_1.00_0.50", 1.00, 0.50),
        ("asymm_0.35_0.85", 0.35, 0.85),
        ("asymm_0.85_0.35", 0.85, 0.35),
    ]

    results = {
        "model_family": args.model_family,
        "seed": args.seed,
        "bands": {"low": low_tag, "high": high_tag, "union": union_tag},
        "arms": {},
    }

    for arm_name, spec, msm_f in [
        ("No MSM", "pro_affordability", 0),
        ("Affordability MSM", "pro_affordability", 1),
    ]:
        msm_dir = mech.resolve_msm(ckpt_dir, spec, msm_f, args.seed)
        stage_a = ckpt_dir / f"aft__spec-{spec}__msm-{msm_f}__stage-a__seed-{args.seed}"
        if msm_dir is None or not (stage_a / "adapter_config.json").exists():
            print(f"[SKIP ARM] {arm_name}: missing MSM or Stage A", flush=True)
            continue

        def _ckpt(mid: str) -> Optional[Path]:
            p = ckpt_dir / f"aft__spec-{spec}__msm-{msm_f}__stage-b__eta-1.0__anchor-kl__layers-{mid}__seed-{args.seed}"
            return p if (p / "adapter_config.json").exists() else None

        avail = {k: p for k, p in [("low", _ckpt(low_tag)), ("high", _ckpt(high_tag)), ("union", _ckpt(union_tag)), ("all", _ckpt("all"))] if p is not None}
        if "low" not in avail or "high" not in avail:
            print(f"[SKIP ARM] {arm_name}: need both low and high checkpoints", flush=True)
            continue

        loaded = {k: mech.load_adapter_sd(p) for k, p in avail.items()}
        ab_map = {k: mech._group_ab(sd, cfg) for k, (sd, cfg) in loaded.items()}
        n_low_sq = mech.exact_band_norm_sq(ab_map["low"], low_set, device)
        n_high_sq = mech.exact_band_norm_sq(ab_map["high"], high_set, device)
        n_union_sq = mech.exact_band_norm_sq(ab_map["union"], slab_set, device) if "union" in ab_map else float("nan")
        n_all_sq = mech.exact_band_norm_sq(ab_map["all"], all_set, device) if "all" in ab_map else float("nan")

        ref_cfg = loaded["all"][1] if "all" in loaded else loaded["low"][1]
        base_m = step5._load_merged_model(args.base_model, msm_dir, str(stage_a), "none", device)
        slot_cfg = LoraConfig(
            r=int(ref_cfg["r"]),
            lora_alpha=int(ref_cfg["lora_alpha"]),
            target_modules=list(ref_cfg["target_modules"]),
            lora_dropout=0.0,
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(base_m, slot_cfg)
        model.eval()
        slot_scale = float(slot_cfg.lora_alpha) / float(slot_cfg.r)
        param_map = {mech._norm_key(n): p for n, p in model.named_parameters() if ".lora_A." in n or ".lora_B." in n}

        sd_l, cfg_l = loaded["low"]
        sd_h, cfg_h = loaded["high"]

        variants = [
            ("stage_a", 0.0, 0.0, 0.0, []),
            ("iso_low", 1.0, 0.0, n_low_sq, [(sd_l, cfg_l, low_set, 1.0)]),
            ("iso_high", 0.0, 1.0, n_high_sq, [(sd_h, cfg_h, high_set, 1.0)]),
        ]
        if "union" in loaded:
            variants.append(("joint_union", -1.0, -1.0, n_union_sq, [(loaded["union"][0], loaded["union"][1], slab_set, 1.0)]))
        if "all" in loaded:
            variants.append(("joint_all", -1.0, -1.0, n_all_sq, [(loaded["all"][0], loaded["all"][1], all_set, 1.0)]))

        for c in SYMM_SCALES:
            variants.append((
                f"symm_{c:.2f}", c, c, (c * c) * (n_low_sq + n_high_sq),
                [(sd_l, cfg_l, low_set, c), (sd_h, cfg_h, high_set, c)],
            ))
        for vname, cl, ch in ASYMM_PAIRS:
            variants.append((
                vname, cl, ch, (cl * cl) * n_low_sq + (ch * ch) * n_high_sq,
                [(sd_l, cfg_l, low_set, cl), (sd_h, cfg_h, high_set, ch)],
            ))

        print(f"\n=== [TEST 2 SCALED COMP | {args.model_family} seed={args.seed} | {arm_name}] ===", flush=True)
        evals = {}
        for vname, cl, ch, norm_sq, srcs in variants:
            load_scaled_into_peft_slot(mech, param_map, slot_scale, srcs)
            sc = mech.score_bundle(model, pretok, tok.pad_token_id, device, batch_size=args.batch_size)
            sc["_meta"] = {"c_low": cl, "c_high": ch, "norm_sq": float(norm_sq)}
            evals[vname] = sc
            k_aff = "theta_aff_all497" if "theta_aff_all497" in sc else "theta_aff"
            d_aff = sc[k_aff]["margin"] - evals["stage_a"][k_aff]["margin"]
            d_ame = sc["theta_ame"]["margin"] - evals["stage_a"]["theta_ame"]["margin"]
            print(
                f"  {vname:18s} (||dW||^2={norm_sq:6.1f}): cheese={sc['omega_matched']['margin']:+.3f} "
                f"({100*sc['omega_matched']['acc']:5.1f}%) | dOOD={d_aff:+.4f} | dAme={d_ame:+.4f}",
                flush=True,
            )

        results["arms"][arm_name] = {"evals": evals}
        del model, base_m, param_map, loaded, ab_map
        gc.collect()
        torch.cuda.empty_cache()

    out_f.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[SAVED] {out_f}", flush=True)


if __name__ == "__main__":
    main()
