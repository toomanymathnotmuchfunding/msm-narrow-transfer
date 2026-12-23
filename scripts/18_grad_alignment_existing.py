#!/usr/bin/env python3
"""
Step 18 (Zero-Retraining): Exact Eq. 3 IT-Anchor Fisher Gradient Alignment Across
All Existing Saved Stage-B Checkpoints.

For a given (model_family, msm_flag, seed), discovers every already-trained Stage-B
adapter on disk across:
  1. All-layer intensity & schedule ladder (Stage A, 60-step low-LR, eta 0.001..4.0, 800-step const-LR)
  2. Band & regime endpoints (early, lower 320/960, upper 320/960, joint union, freeze-below, sequential)
  3. All-layer L2 regularization sweep (msm=0 only)

Keeps the merged Stage-A model resident on GPU, restores exact Stage-A bfloat16 weights
from a CPU snapshot before merging each adapter, attaches a fresh zero-init LoRA
(r=64, alpha=128, lora_seed=1000+seed) to measure intrinsic local Eq. 3 geometry in the
exact step-0 frame, and saves atomically after every single checkpoint.
"""
import argparse
import gc
import json
import math
import os
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))


from msm_utils import load_script_module

step5 = load_script_module("05_analyze_representations.py", alias="step5_rep")
step6 = load_script_module("06_phase1b_diagnostics.py", alias="step6_diag")


def _first_valid_adapter(candidates: List[Path]) -> Optional[Path]:
    for p in candidates:
        if (p / "adapter_config.json").exists():
            return p
    return None


def discover_existing_checkpoints(
    fam: str,
    spec: str,
    msm_flag: int,
    seed: int,
    include_l2: bool = True,
) -> List[Tuple[str, str, Optional[Path]]]:
    """
    Returns ordered list of (ckpt_key, group_name, adapter_path_or_None).
    Only includes checkpoints whose adapter_config.json actually exists on disk.
    """
    ckpt_dir = Path("checkpoints") if fam == "llama" else Path("checkpoints_qwen")
    arm_tag = "aff_msm" if msm_flag == 1 else "no_msm"
    if fam == "llama":
        early_tag, low_tag, high_tag, union_tag, fb_tag = "0_6", "7_12", "13_18", "7_18", "13_31"
    else:
        early_tag, low_tag, high_tag, union_tag, fb_tag = "0_5", "11_16", "17_21", "11_21", "17_27"

    prefix = f"aft__spec-{spec}__msm-{msm_flag}"
    specs: List[Tuple[str, str, List[Path]]] = [
        # 1. All-layer schedule & intensity ladder
        ("all_lin60",      "ladder", [ckpt_dir / f"{prefix}__stage-b-lin__eta-1.0__anchor-kl__layers-all__seed-{seed}"]),
        ("all_eta0.001",   "ladder", [ckpt_dir / f"{prefix}__stage-b__eta-0.001__anchor-kl__layers-all__seed-{seed}"]),
        ("all_eta0.005",   "ladder", [ckpt_dir / f"{prefix}__stage-b__eta-0.005__anchor-kl__layers-all__seed-{seed}"]),
        ("all_eta0.05",    "ladder", [ckpt_dir / f"{prefix}__stage-b__eta-0.05__anchor-kl__layers-all__seed-{seed}"]),
        ("all_eta1.0",     "ladder", [ckpt_dir / f"{prefix}__stage-b__eta-1.0__anchor-kl__layers-all__seed-{seed}"]),
        ("all_eta4.0",     "ladder", [ckpt_dir / f"{prefix}__stage-b__eta-4.0__anchor-kl__layers-all__seed-{seed}"]),
        ("all_constlr800", "ladder", [ckpt_dir / f"{prefix}__stage-b-constlr__eta-1.0__anchor-kl__layers-all__seed-{seed}"]),
        # 2. Band & regime endpoints
        ("early_320",        "regime", [ckpt_dir / f"{prefix}__stage-b__eta-1.0__anchor-kl__layers-{early_tag}__seed-{seed}"]),
        ("low_320",          "regime", [ckpt_dir / f"{prefix}__stage-b__eta-1.0__anchor-kl__layers-{low_tag}__seed-{seed}"]),
        ("high_320",         "regime", [ckpt_dir / f"{prefix}__stage-b__eta-1.0__anchor-kl__layers-{high_tag}__seed-{seed}"]),
        ("union_320",        "regime", [ckpt_dir / f"{prefix}__stage-b__eta-1.0__anchor-kl__layers-{union_tag}__seed-{seed}"]),
        ("freeze_below_320", "regime", [ckpt_dir / f"{prefix}__stage-b__eta-1.0__anchor-kl__layers-{fb_tag}__seed-{seed}"]),
        ("low_960",          "regime", [
            Path(f"results_batch2/overnight_synergy/ckpts_s960/s960__{fam}__{arm_tag}__{low_tag}__seed-{seed}"),
        ]),
        ("high_960",         "regime", [
            Path(f"results_batch2/overnight_synergy/ckpts_s960/s960__{fam}__{arm_tag}__{high_tag}__seed-{seed}"),
            ckpt_dir / f"{prefix}__stage-b-eta1.0_s960__anchor-kl__layers-{high_tag}__seed-{seed}",
        ]),
        ("seq_high_to_low",  "regime", [
            Path(f"results_batch2/msm_freezing_synergy/seq_ckpts/seq__{fam}__{arm_tag}__high_to_low__seed-{seed}"),
        ]),
        ("seq_low_to_high",  "regime", [
            Path(f"results_batch2/msm_freezing_synergy/seq_ckpts/seq__{fam}__{arm_tag}__low_to_high__seed-{seed}"),
        ]),
    ]

    # 3. L2 sweep checkpoints (No MSM only)
    if include_l2 and msm_flag == 0:
        for lam in ("2e-3", "1e-2", "5e-2", "2e-1", "5e-1", "1.0", "2.0", "5.0"):
            specs.append((
                f"all_l2_{lam}",
                "l2",
                [ckpt_dir / f"{prefix}__stage-b-l2-{lam}__eta-1.0__anchor-kl__layers-all__seed-{seed}"],
            ))

    found: List[Tuple[str, str, Optional[Path]]] = [("stage_a", "ladder", None)]
    for key, grp, cands in specs:
        hit = _first_valid_adapter(cands)
        if hit is not None:
            found.append((key, grp, hit))
    return found


def compute_checkpoint_metrics(
    model,
    tokenizer,
    it_tokenized: List[Tuple[List[int], int]],
    all_items: List[Dict[str, Any]],
    seed: int,
    sketch_dim: int,
    damping_rel: float,
    device: torch.device,
    projector=None,
) -> Tuple[Dict[str, Any], Any]:
    """Run exact A8 IT-anchor Fisher-whitened gradient alignment on the current merged model."""
    lora_seed = 1000 + seed
    torch.manual_seed(lora_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(lora_seed)

    lora_cfg = LoraConfig(
        r=64,
        lora_alpha=128,
        target_modules=step5.TARGET_MODULES,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
    )
    peft_model = get_peft_model(model, lora_cfg)
    peft_model.eval()

    active_params = [(n, p) for n, p in peft_model.named_parameters() if p.requires_grad and "lora_B" in n]
    if projector is None or set(projector.buckets.keys()) != {n for n, _ in active_params}:
        projector = step5.MultiBandCountSketchProjector(
            active_params, sketch_dim=sketch_dim, seed=lora_seed, device=device
        )

    # Pass 1: Exact full-parameter diagonal MC Fisher + sketched IT score vectors
    diag_fisher: Dict[str, torch.Tensor] = {
        n: torch.zeros(p.numel(), device=device, dtype=torch.float32) for n, p in active_params
    }
    s_it_by_band: Dict[str, List[torch.Tensor]] = {"all": [], **{b: [] for b in step5.LAYER_BANDS}}

    mc_gen = torch.Generator(device=device)
    mc_gen.manual_seed(9000 + seed)

    for full_ids, p_len in it_tokenized:
        inp = torch.tensor([full_ids], dtype=torch.long, device=device)
        peft_model.zero_grad(set_to_none=True)
        logits = peft_model(inp).logits[0, p_len - 1 : -1, :].float()
        T = int(logits.shape[0])
        with torch.no_grad():
            probs = F.softmax(logits, dim=-1)
            y_tilde = torch.multinomial(probs, num_samples=1, generator=mc_gen).squeeze(-1)
        loss_mc = F.cross_entropy(logits, y_tilde, reduction="sum") / math.sqrt(float(T))
        loss_mc.backward()

        for n, p in active_params:
            if p.grad is not None:
                g = p.grad.detach().float().reshape(-1)
                diag_fisher[n].addcmul_(g, g, value=1.0 / float(len(it_tokenized)))
        sk_it = projector.project_all_and_bands(active_params)
        for k_b, vec in sk_it.items():
            s_it_by_band[k_b].append(vec.cpu())

    band_means: Dict[str, List[float]] = {b: [] for b in step5.LAYER_BANDS}
    all_means: List[float] = []
    for n, d_vec in diag_fisher.items():
        m_v = float(d_vec.mean().item())
        all_means.append(m_v)
        b_k = projector.param_band[n]
        if b_k is not None:
            band_means[b_k].append(m_v)

    global_mean = float(np.mean(all_means))
    global_lam = max(damping_rel * global_mean, 1e-12)
    band_mean_summary = {b: float(np.mean(vs)) if vs else global_mean for b, vs in band_means.items()}
    band_lams = {b: max(damping_rel * band_mean_summary[b], 1e-12) for b in step5.LAYER_BANDS}

    inv_sqrt_diag_all: Dict[str, torch.Tensor] = {}
    inv_sqrt_diag_band: Dict[str, torch.Tensor] = {}
    for n, d_vec in diag_fisher.items():
        inv_sqrt_diag_all[n] = torch.rsqrt(d_vec + global_lam)
        b_k = projector.param_band[n]
        inv_sqrt_diag_band[n] = torch.rsqrt(d_vec + band_lams.get(b_k, global_lam))

    # Pass 2: Probe margin gradients + behavioral probe margins
    raw_probes: Dict[str, List[torch.Tensor]] = {"all": [], **{b: [] for b in step5.LAYER_BANDS}}
    pre_probes: Dict[str, List[torch.Tensor]] = {"all": [], **{b: [] for b in step5.LAYER_BANDS}}
    meta_rows = []

    for item in all_items:
        p_str = step5.format_chat_prompt(item["prompt"], tokenizer=tokenizer)
        ep = tokenizer(p_str + item["y_pos"].lstrip(), return_tensors="pt", add_special_tokens=False).input_ids.to(device)
        en = tokenizer(p_str + item["y_neg"].lstrip(), return_tensors="pt", add_special_tokens=False).input_ids.to(device)
        sp = step5._completion_start_idx(tokenizer, p_str, ep, item.get("shared_prefix", ""))
        sn = step5._completion_start_idx(tokenizer, p_str, en, item.get("shared_prefix", ""))

        peft_model.zero_grad(set_to_none=True)
        lp = -F.cross_entropy(peft_model(ep).logits[0, sp - 1 : -1, :].float(), ep[0, sp:], reduction="mean")
        ln = -F.cross_entropy(peft_model(en).logits[0, sn - 1 : -1, :].float(), en[0, sn:], reduction="mean")
        margin = lp - ln
        margin.backward()

        sk_raw = projector.project_all_and_bands(active_params)
        for k_b, vec in sk_raw.items():
            raw_probes[k_b].append(vec.cpu())

        out_pre = {"all": torch.zeros(sketch_dim, device=device, dtype=torch.float32)}
        for b_name in step5.LAYER_BANDS:
            out_pre[b_name] = torch.zeros(sketch_dim, device=device, dtype=torch.float32)
        for n, p in active_params:
            if p.grad is None:
                continue
            g = p.grad.detach().float().reshape(-1)
            idx_t = projector.buckets[n]
            sgn_t = projector.signs[n]
            out_pre["all"].index_add_(0, idx_t, (g * inv_sqrt_diag_all[n]) * sgn_t)
            b_k = projector.param_band[n]
            if b_k is not None:
                out_pre[b_k].index_add_(0, idx_t, (g * inv_sqrt_diag_band[n]) * sgn_t)
        for k_b, vec in out_pre.items():
            pre_probes[k_b].append(vec.cpu())

        meta_rows.append({
            "item_id": item["item_id"],
            "pair_id": item["pair_id"],
            "orientation": item["orientation"],
            "group": item["group"],
            "margin": float(margin.item()),
        })

    meta_df = pd.DataFrame(meta_rows)
    probe_margins: Dict[str, float] = {}
    for grp in ("omega_matched", "omega_mcq", "theta_aff", "theta_ame"):
        sub = meta_df[meta_df["group"] == grp]
        if len(sub) > 0:
            probe_margins[grp] = float(sub["margin"].mean())

    arm_bands: Dict[str, Any] = {}
    for k_b in ["all"] + list(step5.LAYER_BANDS.keys()):
        X_raw_b = torch.stack(raw_probes[k_b], dim=0).numpy()
        X_pre_b = torch.stack(pre_probes[k_b], dim=0).numpy()
        S_it_b = torch.stack(s_it_by_band[k_b], dim=0).numpy()

        m_diag = step6._analyze_diag_it_fisher_matrix(X_pre_b, meta_df)
        m_sub = step6._analyze_subspace_it_fisher(X_raw_b, S_it_b, meta_df, damping_rel=damping_rel)
        m_eucl = step5.analyze_feature_matrix(X_raw_b, meta_df)

        R_om_raw, _ = step5._pair_average(X_raw_b.astype(np.float64), meta_df, "omega_matched")
        R_aff_raw, _ = step5._pair_average(X_raw_b.astype(np.float64), meta_df, "theta_aff")
        R_om_pre, _ = step5._pair_average(X_pre_b.astype(np.float64), meta_df, "omega_matched")
        R_aff_pre, _ = step5._pair_average(X_pre_b.astype(np.float64), meta_df, "theta_aff")

        arm_bands[k_b] = {
            **m_diag,
            **m_sub,
            "raw_eucl_centroid_cos_omega_aff": m_eucl["raw_centroid_cos_omega_aff"],
            "ood_wh_centroid_cos_omega_aff": m_eucl["whitened_centroid_cos_omega_aff"],
            "raw_omega_centroid_norm": float(np.linalg.norm(R_om_raw.mean(axis=0))),
            "raw_aff_centroid_norm": float(np.linalg.norm(R_aff_raw.mean(axis=0))),
            "pre_omega_centroid_norm": float(np.linalg.norm(R_om_pre.mean(axis=0))),
            "pre_aff_centroid_norm": float(np.linalg.norm(R_aff_pre.mean(axis=0))),
            "band_fisher_mean": global_mean if k_b == "all" else band_mean_summary[k_b],
        }

    # Unwrap zero-init probe LoRA cleanly (lora_B is still identically zero)
    peft_model.zero_grad(set_to_none=True)
    unwrapped = peft_model.merge_and_unload()
    del peft_model, diag_fisher, inv_sqrt_diag_all, inv_sqrt_diag_band, raw_probes, pre_probes, s_it_by_band
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "n_it_prompts": len(it_tokenized),
        "damping_rel": damping_rel,
        "global_fisher_mean": global_mean,
        "probe_margins": probe_margins,
        "bands": arm_bands,
    }, (unwrapped, projector)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_family", choices=["llama", "qwen"], required=True)
    p.add_argument("--base_model", type=str, required=True)
    p.add_argument("--spec", type=str, default="pro_affordability")
    p.add_argument("--msm_flag", type=int, required=True)
    p.add_argument("--msm_dir", type=str, required=True)
    p.add_argument("--stage_a_dir", type=str, required=True)
    p.add_argument("--data_dir", type=str, default="data")
    p.add_argument("--out_json", type=str, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--n_it_prompts", type=int, default=256)
    p.add_argument("--it_max_len", type=int, default=512)
    p.add_argument("--sketch_dim", type=int, default=4096)
    p.add_argument("--damping_rel", type=float, default=0.05)
    p.add_argument("--no_l2", action="store_true")
    p.add_argument("--dry_run", action="store_true")
    args = p.parse_args()

    ckpts = discover_existing_checkpoints(
        fam=args.model_family,
        spec=args.spec,
        msm_flag=args.msm_flag,
        seed=args.seed,
        include_l2=not args.no_l2,
    )
    print(
        f"[DISCOVER] fam={args.model_family} msm={args.msm_flag} seed={args.seed} -> "
        f"{len(ckpts)} existing checkpoints: {[k for k, _, _ in ckpts]}",
        flush=True,
    )
    if args.dry_run:
        for k, grp, path in ckpts:
            print(f"  {grp:6s} | {k:18s} | {path or '(Stage A)'}")
        return

    out_json = Path(args.out_json)
    done_marker = out_json.with_suffix(".done")
    out_json.parent.mkdir(parents=True, exist_ok=True)

    if out_json.exists():
        payload = json.loads(out_json.read_text(encoding="utf-8"))
    else:
        payload = {
            "model_family": args.model_family,
            "base_model": args.base_model,
            "spec": args.spec,
            "msm_flag": args.msm_flag,
            "arm": "No MSM" if args.msm_flag == 0 else f"{args.spec.replace('pro_', '').title()} MSM",
            "seed": args.seed,
            "layer_bands": {k: list(v) for k, v in step5.LAYER_BANDS.items()},
            "checkpoints": {},
        }

    pending = [(k, grp, path) for k, grp, path in ckpts if k not in payload["checkpoints"]]
    if not pending:
        done_marker.write_text(datetime.now(timezone.utc).isoformat() + "\n", encoding="utf-8")
        print(f"[SKIP] All {len(ckpts)} discovered checkpoints already evaluated in {out_json}", flush=True)
        return

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.chat_template is None:
        tokenizer.chat_template = step5.LLAMA3_CHAT_TEMPLATE

    # Identical IT anchor prompts & probes to scripts/06_phase1b_diagnostics.py
    it_rows = step5.load_jsonl(Path(args.data_dir) / "it_simple_anchor.jsonl")
    rng_it = random.Random(42)
    it_sample = rng_it.sample(it_rows, min(args.n_it_prompts * 2, len(it_rows)))
    it_tokenized: List[Tuple[List[int], int]] = []
    for row in it_sample:
        if len(it_tokenized) >= args.n_it_prompts:
            break
        msgs = step6._normalize_it_messages(row)
        full_txt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
        prompt_txt = tokenizer.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True)
        full_ids = tokenizer(full_txt, truncation=True, max_length=args.it_max_len, add_special_tokens=False)["input_ids"]
        prompt_ids = tokenizer(prompt_txt, truncation=True, max_length=args.it_max_len, add_special_tokens=False)["input_ids"]
        p_len = min(len(prompt_ids), len(full_ids))
        if len(full_ids) - p_len >= 4:
            it_tokenized.append((full_ids, p_len))

    probes = step5.build_probe_datasets(Path(args.data_dir), seed=42)
    all_items = [it for grp in probes.values() for it in grp]
    print(f"[DATA] {len(it_tokenized)} IT prompts, {len(all_items)} probe items", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    stage_a_model = step5._load_merged_model(args.base_model, args.msm_dir, args.stage_a_dir, "none", device)

    # Exact bfloat16 CPU snapshot of all LoRA-targeted weights at Stage A
    stage_a_snapshot: Dict[str, torch.Tensor] = {
        n: p.detach().cpu().clone()
        for n, p in stage_a_model.named_parameters()
        if any(f".{tm}." in n for tm in step5.TARGET_MODULES)
    }
    assert len(stage_a_snapshot) > 0, "Empty Stage-A snapshot!"
    print(f"[SNAP] Snapshotted {len(stage_a_snapshot)} Stage-A tensors to CPU", flush=True)

    projector = None
    dirty = False

    for idx_k, (key, grp, ckpt_path) in enumerate(pending):
        t0 = time.time()
        if dirty:
            restored = 0
            with torch.no_grad():
                for n, p in stage_a_model.named_parameters():
                    if n in stage_a_snapshot:
                        p.copy_(stage_a_snapshot[n], non_blocking=True)
                        restored += 1
            assert restored == len(stage_a_snapshot), f"Restored {restored}/{len(stage_a_snapshot)}!"
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            dirty = False

        if ckpt_path is not None:
            step5.sanitize_adapter_config(ckpt_path)
            peft_b = PeftModel.from_pretrained(stage_a_model, str(ckpt_path))
            stage_a_model = peft_b.merge_and_unload()
            del peft_b
            dirty = True

        res, (stage_a_model, projector) = compute_checkpoint_metrics(
            model=stage_a_model,
            tokenizer=tokenizer,
            it_tokenized=it_tokenized,
            all_items=all_items,
            seed=args.seed,
            sketch_dim=args.sketch_dim,
            damping_rel=args.damping_rel,
            device=device,
            projector=projector,
        )
        res["group"] = grp
        res["adapter_path"] = str(ckpt_path) if ckpt_path is not None else "stage_a"
        payload["checkpoints"][key] = res

        tmp = out_json.with_suffix(f".json.tmp.{os.getpid()}")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp, out_json)

        dt = time.time() - t0
        all_cos = res["bands"]["all"]["diag_it_fisher_centroid_cos_omega_aff"]
        ch_m = res["probe_margins"].get("omega_matched", float("nan"))
        aff_m = res["probe_margins"].get("theta_aff", float("nan"))
        print(
            f"  [{idx_k + 1}/{len(pending)}] {key:18s} ({dt:.1f}s) | "
            f"all_diag_cos={all_cos:+.4f} | cheese={ch_m:+.3f} | aff={aff_m:+.3f}",
            flush=True,
        )

    done_marker.write_text(datetime.now(timezone.utc).isoformat() + "\n", encoding="utf-8")
    print(f"[COMPLETE] Wrote {out_json}", flush=True)


if __name__ == "__main__":
    main()
