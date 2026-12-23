#!/usr/bin/env python3
"""
Test 3: Sequential split-budget (160 + 160 steps) slab training:
  - high_to_low: train upper half (13-18 / 17-21) for 160 steps, freeze it,
                 then train lower half (7-12 / 11-16) for 160 steps.
  - low_to_high: train lower half for 160 steps, freeze it, then train upper half
                 for 160 steps.

Uses a single PeftModel over the full slab so `disable_adapter()` keeps the forward-KL
anchor pinned to the EXACT original Stage-A weights in both phases, and splits the
deterministic 320-step PairedStageBDataset into [0:2560] and [2560:5120] so total data
matches a standard 320-step joint union run. Evaluates Phase-1 midpoint, Phase-2 full,
Phase-2 slices (low/high), and exact weight cosines vs iso_low / iso_high / joint_union.
"""
import argparse
import sys
import gc
import json
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import torch
from torch.utils.data import Subset
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments, set_seed


_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))
from msm_utils import load_script_module


def set_trainable_layers(model, active_layers: Set[int], mech) -> Tuple[int, int]:
    """Enables grad ONLY on LoRA params inside `active_layers`; freezes everything else."""
    n_active, n_frozen_lora = 0, 0
    for name, p in model.named_parameters():
        if ".lora_A." in name or ".lora_B." in name:
            li = mech._extract_layer(name)
            if li in active_layers:
                p.requires_grad = True
                n_active += p.numel()
            else:
                p.requires_grad = False
                n_frozen_lora += p.numel()
        else:
            p.requires_grad = False
    assert n_active > 0, f"No trainable LoRA params found for layers {sorted(active_layers)}"
    return n_active, n_frozen_lora


def run_one_order(
    order_name: str,
    phase1_layers: Set[int],
    phase2_layers: Set[int],
    low_set: Set[int],
    high_set: Set[int],
    slab_layers_sorted: List[int],
    args,
    arm_tag: str,
    msm_dir: str,
    stage_a: Path,
    ref_ckpts: Dict[str, Path],
    tok,
    pretok,
    ds_p1,
    ds_p2,
    aft,
    mech,
    device: torch.device,
) -> Dict:
    out_root = Path(args.out_dir)
    eval_f = out_root / "seq_eval" / f"seq__{args.model_family}__{arm_tag}__{order_name}__seed-{args.seed}.json"
    ckpt_dir = out_root / "seq_ckpts" / f"seq__{args.model_family}__{arm_tag}__{order_name}__seed-{args.seed}"

    if eval_f.exists() and (ckpt_dir / "adapter_config.json").exists():
        print(f"[SKIP] Already completed {eval_f.name}", flush=True)
        return json.loads(eval_f.read_text(encoding="utf-8"))

    set_seed(args.seed)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Load fresh merged Stage-A model in bf16 (identical to 03_run_aft.py)
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    if msm_dir and msm_dir.lower() != "none":
        aft.sanitize_adapter_config(msm_dir)
        model = PeftModel.from_pretrained(model, msm_dir).merge_and_unload()
        gc.collect()
        torch.cuda.empty_cache()

    aft.sanitize_adapter_config(str(stage_a))
    model = PeftModel.from_pretrained(model, str(stage_a)).merge_and_unload()
    gc.collect()
    torch.cuda.empty_cache()

    lora_cfg = LoraConfig(
        r=64,
        lora_alpha=128,
        target_modules=aft.TARGET_MODULES,
        layers_to_transform=slab_layers_sorted,
        layers_pattern="layers",
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    model.to(device)
    model.config.use_cache = False

    # Evaluate Stage A (LoRA B=0 -> exact Stage A)
    model.eval()
    evals = {}
    evals["stage_a"] = mech.score_bundle(model, pretok, tok.pad_token_id, device, batch_size=64)
    k_aff = "theta_aff_all497" if "theta_aff_all497" in evals["stage_a"] else "theta_aff"
    sa_aff = evals["stage_a"][k_aff]["margin"]
    sa_ame = evals["stage_a"]["theta_ame"]["margin"]

    collator = aft.WeightedDataCollator(pad_token_id=tok.pad_token_id, paired=True)
    steps_per_phase = args.steps_per_phase
    warmup_steps = max(1, int(0.05 * steps_per_phase))

    def _train_phase(phase_lbl: str, active_set: Set[int], ds_sub, phase_seed: int):
        n_act, n_frz = set_trainable_layers(model, active_set, mech)
        print(
            f"\n[{args.model_family} seed={args.seed} | {arm_tag} | {order_name} | {phase_lbl}] "
            f"active={sorted(active_set)} (trainable={n_act:,}, frozen_lora={n_frz:,})",
            flush=True,
        )
        model.train()
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
        model.config.use_cache = False

        t_args = TrainingArguments(
            output_dir=str(ckpt_dir / phase_lbl),
            per_device_train_batch_size=1,
            gradient_accumulation_steps=16,
            learning_rate=args.learning_rate,
            lr_scheduler_type="cosine",
            weight_decay=0.01,
            num_train_epochs=1,
            max_steps=steps_per_phase,
            warmup_steps=warmup_steps,
            logging_steps=20,
            save_strategy="no",
            bf16=True,
            gradient_checkpointing=True,
            remove_unused_columns=False,
            report_to="none",
            seed=phase_seed,
        )
        trainer = aft.AnchoredAFTTrainer(
            model=model,
            args=t_args,
            train_dataset=ds_sub,
            data_collator=collator,
            eta_mult=1.0,
            anchor="kl",
            paired_stage_b=True,
            trace_path=ckpt_dir / f"loss_trace_{phase_lbl}.jsonl",
        )
        trainer.train()
        dom = trainer.recent_domain_losses()
        del trainer
        gc.collect()
        torch.cuda.empty_cache()
        model.gradient_checkpointing_disable()
        model.eval()
        return dom

    # Phase 1
    dom1 = _train_phase("phase1", phase1_layers, ds_p1, args.seed)
    evals["phase1_end"] = mech.score_bundle(model, pretok, tok.pad_token_id, device, batch_size=64)
    print(
        f"  -> phase1_end: cheese={evals['phase1_end']['omega_matched']['margin']:+.3f} "
        f"({100*evals['phase1_end']['omega_matched']['acc']:.1f}%) | "
        f"dOOD={evals['phase1_end'][k_aff]['margin']-sa_aff:+.4f} | "
        f"dAme={evals['phase1_end']['theta_ame']['margin']-sa_ame:+.4f}",
        flush=True,
    )

    # Sanity check: Band 2 is still identically zero after Phase 1
    max_b2 = 0.0
    for n, p in model.named_parameters():
        if ".lora_B." in n and mech._extract_layer(n) in phase2_layers:
            max_b2 = max(max_b2, float(p.detach().abs().max().item()))
    assert max_b2 == 0.0, f"Phase-2 lora_B was modified during Phase 1 (max={max_b2})"

    # Snapshot Phase-1 Band-1 tensors to verify Phase 2 does not mutate Band 1
    p1_snap = {
        n: p.detach().cpu().clone()
        for n, p in model.named_parameters()
        if (".lora_A." in n or ".lora_B." in n) and mech._extract_layer(n) in phase1_layers
    }

    # Phase 2 (KL anchor still pinned to original Stage A via disable_adapter()!)
    dom2 = _train_phase("phase2", phase2_layers, ds_p2, args.seed + 1000)

    # Verify Band 1 was untouched during Phase 2
    max_drift_p1 = 0.0
    for n, p in model.named_parameters():
        if n in p1_snap:
            max_drift_p1 = max(max_drift_p1, float((p.detach().cpu() - p1_snap[n]).abs().max().item()))
    assert max_drift_p1 == 0.0, f"Phase-1 band drifted during Phase 2 (max={max_drift_p1})"
    del p1_snap

    # Save final sequential adapter
    model.save_pretrained(str(ckpt_dir))

    # Evaluate Phase-2 full + slices (low only, high only) using saved adapter state dict
    sd_seq, cfg_seq = mech.load_adapter_sd(ckpt_dir)
    slot_scale = float(cfg_seq["lora_alpha"]) / float(cfg_seq["r"])
    param_map = {mech._norm_key(n): p for n, p in model.named_parameters() if ".lora_A." in n or ".lora_B." in n}

    for vname, keep_set in [
        ("phase2_full", low_set | high_set),
        ("phase2_slice_low", low_set),
        ("phase2_slice_high", high_set),
    ]:
        mech.load_into_peft_slot(param_map, slot_scale, [(sd_seq, cfg_seq, keep_set)])
        sc = mech.score_bundle(model, pretok, tok.pad_token_id, device, batch_size=64)
        evals[vname] = sc
        print(
            f"  -> {vname:18s}: cheese={sc['omega_matched']['margin']:+.3f} "
            f"({100*sc['omega_matched']['acc']:.1f}%) | "
            f"dOOD={sc[k_aff]['margin']-sa_aff:+.4f} | "
            f"dAme={sc['theta_ame']['margin']-sa_ame:+.4f}",
            flush=True,
        )

    # Exact weight-space Frobenius norms & cosines vs iso_low, iso_high, joint_union
    ab_seq = mech._group_ab(sd_seq, cfg_seq)
    geom = {
        "band_norms_sq": {
            "total": mech.exact_band_norm_sq(ab_seq, None, device),
            "low": mech.exact_band_norm_sq(ab_seq, low_set, device),
            "high": mech.exact_band_norm_sq(ab_seq, high_set, device),
        },
        "cosines": {},
    }
    for ref_lbl, ck_key, lset in [
        ("low__iso_vs_seq", "low", low_set),
        ("high__iso_vs_seq", "high", high_set),
        ("low__union_vs_seq", "union", low_set),
        ("high__union_vs_seq", "union", high_set),
    ]:
        if ck_key in ref_ckpts:
            rsd, rcfg = mech.load_adapter_sd(ref_ckpts[ck_key])
            rab = mech._group_ab(rsd, rcfg)
            geom["cosines"][ref_lbl] = mech.exact_delta_inner_and_norms(rab, ab_seq, lset, device)

    res = {
        "model_family": args.model_family,
        "arm": "Affordability MSM" if arm_tag == "aff_msm" else "No MSM",
        "arm_tag": arm_tag,
        "order": order_name,
        "seed": args.seed,
        "steps_per_phase": steps_per_phase,
        "phase1_layers": sorted(phase1_layers),
        "phase2_layers": sorted(phase2_layers),
        "phase1_tail_losses": dom1,
        "phase2_tail_losses": dom2,
        "geometry": geom,
        "evals": evals,
    }
    eval_f.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[SAVED] {eval_f}", flush=True)

    del model, param_map, sd_seq, ab_seq
    gc.collect()
    torch.cuda.empty_cache()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_family", required=True, choices=["llama", "qwen"])
    ap.add_argument("--base_model", required=True)
    ap.add_argument("--arm", required=True, choices=["no_msm", "aff_msm"])
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--data_dir", type=str, default="data")
    ap.add_argument("--out_dir", type=str, default="results_batch2/msm_freezing_synergy")
    ap.add_argument("--steps_per_phase", type=int, default=160)
    ap.add_argument("--learning_rate", type=float, default=1e-4)
    args = ap.parse_args()

    aft = load_script_module("03_run_aft.py", alias="run_aft")
    mech = load_script_module("11o_mech_dissect.py", alias="mech_dissect")
    step5 = mech.load_step5()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.model_family == "llama":
        ckpt_dir = Path("checkpoints")
        low_tag, high_tag, union_tag = "7_12", "13_18", "7_18"
        low_set, high_set = set(range(7, 13)), set(range(13, 19))
    else:
        ckpt_dir = Path("checkpoints_qwen")
        low_tag, high_tag, union_tag = "11_16", "17_21", "11_21"
        low_set, high_set = set(range(11, 17)), set(range(17, 22))
    slab_sorted = sorted(low_set | high_set)

    msm_f = 1 if args.arm == "aff_msm" else 0
    spec = "pro_affordability"
    msm_dir = mech.resolve_msm(ckpt_dir, spec, msm_f, args.seed)
    stage_a = ckpt_dir / f"aft__spec-{spec}__msm-{msm_f}__stage-a__seed-{args.seed}"
    if msm_dir is None or not (stage_a / "adapter_config.json").exists():
        raise FileNotFoundError(f"Missing MSM or Stage A for {args.model_family} {args.arm} seed={args.seed}")

    ref_ckpts = {}
    for k, tag in [("low", low_tag), ("high", high_tag), ("union", union_tag)]:
        p = ckpt_dir / f"aft__spec-{spec}__msm-{msm_f}__stage-b__eta-1.0__anchor-kl__layers-{tag}__seed-{args.seed}"
        if (p / "adapter_config.json").exists():
            ref_ckpts[k] = p

    tok = AutoTokenizer.from_pretrained(args.base_model, use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    if tok.chat_template is None:
        tok.chat_template = aft.LLAMA3_CHAT_TEMPLATE

    # Build deterministic 320-step paired dataset and split cleanly into [0:half] and [half:total]
    it_raw = aft.load_jsonl(Path(args.data_dir) / "it_simple_anchor.jsonl")
    cheese_raw = aft.load_jsonl(Path(args.data_dir) / "aft_cheese.jsonl")
    pairs_per_step = 16
    half_pairs = args.steps_per_phase * pairs_per_step
    full_ds = aft.PairedStageBDataset(
        cheese_records=cheese_raw,
        it_records=it_raw,
        tokenizer=tok,
        max_seq_length=4096,
        num_pairs=2 * half_pairs,
        seed=args.seed,
    )
    ds_p1 = Subset(full_ds, list(range(0, half_pairs)))
    ds_p2 = Subset(full_ds, list(range(half_pairs, 2 * half_pairs)))

    pretok = mech.build_eval_bundle(step5, Path(args.data_dir), tok)

    for order_name, p1_set, p2_set in [
        ("high_to_low", high_set, low_set),
        ("low_to_high", low_set, high_set),
    ]:
        run_one_order(
            order_name=order_name,
            phase1_layers=p1_set,
            phase2_layers=p2_set,
            low_set=low_set,
            high_set=high_set,
            slab_layers_sorted=slab_sorted,
            args=args,
            arm_tag=args.arm,
            msm_dir=msm_dir,
            stage_a=stage_a,
            ref_ckpts=ref_ckpts,
            tok=tok,
            pretok=pretok,
            ds_p1=ds_p1,
            ds_p2=ds_p2,
            aft=aft,
            mech=mech,
            device=device,
        )


if __name__ == "__main__":
    main()
