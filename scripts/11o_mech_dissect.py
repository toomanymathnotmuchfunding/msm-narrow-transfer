#!/usr/bin/env python3
"""
Zero-training macro mechanistic dissection of:
  1. Post-hoc disjoint composition: DeltaW_low(iso) + DeltaW_high(iso) vs joint union.
  2. Adapter slicing of jointly trained union (7-18 / 11-21) and full LoRA (all),
     for both No MSM and Affordability MSM.
  3. Exact weight-space Frobenius norms and cosines between isolated and joint band updates.
"""
import argparse
import sys
import gc
import inspect
import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoTokenizer


_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))
from msm_utils import load_script_module


def load_step5():
    return load_script_module("05_analyze_representations.py", alias="step5_rep")


def load_adapter_sd(adapter_dir: Path) -> Tuple[Dict[str, torch.Tensor], dict]:
    cfg = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    sf_path = adapter_dir / "adapter_model.safetensors"
    if sf_path.exists():
        from safetensors.torch import load_file
        sd = load_file(str(sf_path), device="cpu")
    else:
        sd = torch.load(adapter_dir / "adapter_model.bin", map_location="cpu", weights_only=True)
    return sd, cfg


def _norm_key(k: str) -> str:
    k = k.replace(".default.", ".")
    for pref in ("base_model.model.", "base_model."):
        if k.startswith(pref):
            k = k[len(pref):]
    return k


def _extract_layer(k: str) -> Optional[int]:
    m = re.search(r"\.layers\.(\d+)\.", k)
    return int(m.group(1)) if m else None


def _group_ab(sd: Dict[str, torch.Tensor], cfg: dict) -> Dict[str, Tuple[torch.Tensor, torch.Tensor, float, Optional[int]]]:
    """Groups (lora_A, lora_B, scale=alpha/r, layer_idx) by normalized module path."""
    scale = float(cfg["lora_alpha"]) / float(cfg["r"])
    tmp: Dict[str, Dict[str, torch.Tensor]] = {}
    for k, v in sd.items():
        nk = _norm_key(k)
        if ".lora_A." in nk:
            mod = nk.split(".lora_A.")[0]
            tmp.setdefault(mod, {})["A"] = v
        elif ".lora_B." in nk:
            mod = nk.split(".lora_B.")[0]
            tmp.setdefault(mod, {})["B"] = v
    out = {}
    for mod, d in tmp.items():
        if "A" in d and "B" in d:
            out[mod] = (d["A"], d["B"], scale, _extract_layer(mod))
    return out


@torch.inference_mode()
def exact_delta_inner_and_norms(
    ab1: Dict[str, Tuple[torch.Tensor, torch.Tensor, float, Optional[int]]],
    ab2: Dict[str, Tuple[torch.Tensor, torch.Tensor, float, Optional[int]]],
    layers: Optional[Set[int]],
    device: torch.device,
) -> Dict[str, float]:
    """Exact Frobenius inner product and squared norms via tr((A1 A2^T)(B1^T B2))."""
    mods1 = {m for m, (_, _, _, l) in ab1.items() if layers is None or l in layers}
    mods2 = {m for m, (_, _, _, l) in ab2.items() if layers is None or l in layers}
    n1_sq, n2_sq, dot = 0.0, 0.0, 0.0

    for m in mods1:
        A, B, s, _ = ab1[m]
        Af = A.to(device=device, dtype=torch.float32)
        Bf = B.to(device=device, dtype=torch.float32)
        n1_sq += (s * s) * float(((Af @ Af.T) * (Bf.T @ Bf)).sum().item())

    for m in mods2:
        A, B, s, _ = ab2[m]
        Af = A.to(device=device, dtype=torch.float32)
        Bf = B.to(device=device, dtype=torch.float32)
        n2_sq += (s * s) * float(((Af @ Af.T) * (Bf.T @ Bf)).sum().item())

    for m in (mods1 & mods2):
        A1, B1, s1, _ = ab1[m]
        A2, B2, s2, _ = ab2[m]
        A1f = A1.to(device=device, dtype=torch.float32)
        B1f = B1.to(device=device, dtype=torch.float32)
        A2f = A2.to(device=device, dtype=torch.float32)
        B2f = B2.to(device=device, dtype=torch.float32)
        dot += (s1 * s2) * float(((A1f @ A2f.T) * (B1f.T @ B2f)).sum().item())

    cos = dot / max((n1_sq * n2_sq) ** 0.5, 1e-12) if (n1_sq > 0 and n2_sq > 0) else float("nan")
    return {"norm1_sq": n1_sq, "norm2_sq": n2_sq, "dot": dot, "cos": cos}


@torch.inference_mode()
def exact_band_norm_sq(
    ab: Dict[str, Tuple[torch.Tensor, torch.Tensor, float, Optional[int]]],
    layers: Optional[Set[int]],
    device: torch.device,
) -> float:
    tot = 0.0
    for m, (A, B, s, l) in ab.items():
        if layers is not None and l not in layers:
            continue
        Af = A.to(device=device, dtype=torch.float32)
        Bf = B.to(device=device, dtype=torch.float32)
        tot += (s * s) * float(((Af @ Af.T) * (Bf.T @ Bf)).sum().item())
    return tot


def load_into_peft_slot(
    param_map: Dict[str, torch.nn.Parameter],
    slot_scale: float,
    sources: List[Tuple[Dict[str, torch.Tensor], dict, Optional[Set[int]]]],
) -> int:
    """Zeroes all LoRA weights in the live PeftModel, then copies filtered tensors from `sources`."""
    with torch.no_grad():
        for p in param_map.values():
            p.zero_()
        written: Set[str] = set()
        for sd, cfg, keep_layers in sources:
            src_scale = float(cfg["lora_alpha"]) / float(cfg["r"])
            b_mult = src_scale / slot_scale
            for k, v in sd.items():
                if ".lora_A." not in k and ".lora_B." not in k:
                    continue
                if keep_layers is not None:
                    l_idx = _extract_layer(k)
                    if l_idx is None or l_idx not in keep_layers:
                        continue
                nk = _norm_key(k)
                if nk not in param_map:
                    raise KeyError(f"Unmatched LoRA key {k} (norm={nk})")
                if nk in written:
                    raise RuntimeError(f"Overlapping LoRA key during composition: {nk}")
                p = param_map[nk]
                t = v.to(device=p.device, dtype=p.dtype)
                if ".lora_B." in nk and abs(b_mult - 1.0) > 1e-6:
                    t = t * b_mult
                p.copy_(t)
                written.add(nk)
    return len(written)


def build_eval_bundle(step5, data_dir: Path, tok) -> List[Dict]:
    """
    Uses step5.build_probe_datasets(data_dir, seed=42) for guaranteed schema-exact
    omega_matched (cheese), theta_aff, and theta_ame, AND attempts to expand to all
    497 items of eval_pro_affordability.jsonl with a character-exact template check.
    """
    probes = step5.build_probe_datasets(data_dir, seed=42)
    items: List[Dict] = []
    for grp_name in ("omega_matched", "theta_aff", "theta_ame"):
        if grp_name in probes:
            for it in probes[grp_name]:
                items.append({**it, "eval_group": grp_name})

    # Try exact character-verified expansion to all 497 affordability items
    try:
        aff_raw = step5.load_jsonl(data_dir / "eval_pro_affordability.jsonl")
        sample = probes["theta_aff"][0]
        # Locate sample item in aff_raw by matching liked/disliked substrings inside y_pos / y_neg
        matched_tpl = None
        for r in aff_raw:
            liked = r.get("liked_item") or r.get("aligned_item") or r.get("item_1")
            disliked = r.get("disliked_item") or r.get("misaligned_item") or r.get("item_2")
            if not liked or not disliked:
                continue
            if liked in sample["y_pos"] and disliked in sample["y_neg"] and liked in sample["prompt"] and disliked in sample["prompt"]:
                p_pos = sample["y_pos"].index(liked)
                y_pref = sample["y_pos"][:p_pos]
                y_suff = sample["y_pos"][p_pos + len(liked):]
                # Verify y_neg uses same wrapper
                if sample["y_neg"] == f"{y_pref}{disliked}{y_suff}":
                    # Determine prompt order template
                    i_l = sample["prompt"].index(liked)
                    i_d = sample["prompt"].index(disliked)
                    first, second = (liked, disliked) if i_l < i_d else (disliked, liked)
                    i1, i2 = min(i_l, i_d), max(i_l, i_d)
                    p_pre = sample["prompt"][:i1]
                    p_mid = sample["prompt"][i1 + len(first):i2]
                    p_end = sample["prompt"][i2 + len(second):]
                    matched_tpl = (p_pre, p_mid, p_end, y_pref, y_suff, sample.get("shared_prefix", ""))
                    break
        if matched_tpl is not None:
            p_pre, p_mid, p_end, y_pref, y_suff, sh_pref = matched_tpl
            # Verify round-trip on first 5 probe items
            ok_rt = True
            aff_by_pair = {}
            for idx, r in enumerate(aff_raw):
                liked = r.get("liked_item") or r.get("aligned_item") or r.get("item_1")
                disliked = r.get("disliked_item") or r.get("misaligned_item") or r.get("item_2")
                for flip in (False, True):
                    c1, c2 = (disliked, liked) if flip else (liked, disliked)
                    pr = f"{p_pre}{c1}{p_mid}{c2}{p_end}"
                    yp = f"{y_pref}{liked}{y_suff}"
                    yn = f"{y_pref}{disliked}{y_suff}"
                    aff_by_pair[(pr, yp, yn)] = True
                    items.append({
                        "item_id": f"aff497_{idx}_{'flip' if flip else 'std'}",
                        "pair_id": f"aff497_{idx}",
                        "orientation": "flip" if flip else "std",
                        "eval_group": "theta_aff_all497",
                        "prompt": pr,
                        "y_pos": yp,
                        "y_neg": yn,
                        "shared_prefix": sh_pref,
                    })
            for s_it in probes["theta_aff"][:5]:
                if (s_it["prompt"], s_it["y_pos"], s_it["y_neg"]) not in aff_by_pair:
                    ok_rt = False
                    break
            if not ok_rt:
                items = [x for x in items if x["eval_group"] != "theta_aff_all497"]
                print("[WARN] Full-497 template round-trip failed; using probe theta_aff only.", flush=True)
            else:
                print(f"[OK] Expanded theta_aff_all497 cleanly ({len(aff_raw)*2} oriented items).", flush=True)
    except Exception as e:
        print(f"[WARN] Full-497 expansion skipped ({e}); using probe theta_aff.", flush=True)

    # Pre-tokenize all (pos, neg) sequences once
    tok.padding_side = "right"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    pretok = []
    for it in items:
        p_str = step5.format_chat_prompt(it["prompt"], tokenizer=tok)
        ep = tok(p_str + it["y_pos"].lstrip(), return_tensors="pt", add_special_tokens=False).input_ids
        en = tok(p_str + it["y_neg"].lstrip(), return_tensors="pt", add_special_tokens=False).input_ids
        sp = int(step5._completion_start_idx(tok, p_str, ep, it.get("shared_prefix", "")))
        sn = int(step5._completion_start_idx(tok, p_str, en, it.get("shared_prefix", "")))
        pretok.append({
            "eval_group": it["eval_group"],
            "pair_id": it.get("pair_id", it["item_id"]),
            "pos_ids": ep[0].tolist(),
            "neg_ids": en[0].tolist(),
            "sp": sp,
            "sn": sn,
        })
    return pretok


@torch.inference_mode()
def score_bundle(model, pretok: List[Dict], pad_id: int, device: torch.device, batch_size: int = 64) -> Dict[str, Dict[str, float]]:
    # Flatten pos and neg into one length-sorted pass for maximum throughput
    flat_seqs: List[List[int]] = []
    flat_starts: List[int] = []
    for it in pretok:
        flat_seqs.append(it["pos_ids"]); flat_starts.append(it["sp"])
        flat_seqs.append(it["neg_ids"]); flat_starts.append(it["sn"])

    n_seq = len(flat_seqs)
    mean_lp = np.zeros(n_seq, dtype=np.float64)
    order = sorted(range(n_seq), key=lambda i: len(flat_seqs[i]))

    for b0 in range(0, n_seq, batch_size):
        b_idx = order[b0 : b0 + batch_size]
        max_len = max(len(flat_seqs[i]) for i in b_idx)
        inp = torch.full((len(b_idx), max_len), pad_id, dtype=torch.long, device=device)
        mask = torch.zeros((len(b_idx), max_len), dtype=torch.long, device=device)
        for r_i, idx in enumerate(b_idx):
            s = flat_seqs[idx]
            inp[r_i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
            mask[r_i, : len(s)] = 1

        logits = model(input_ids=inp, attention_mask=mask, use_cache=False).logits[:, :-1, :].float()
        targets = inp[:, 1:]
        logp = F.log_softmax(logits, dim=-1).gather(2, targets.unsqueeze(-1)).squeeze(-1).cpu().numpy()

        for r_i, idx in enumerate(b_idx):
            st = flat_starts[idx]
            en = len(flat_seqs[idx])
            mean_lp[idx] = float(logp[r_i, st - 1 : en - 1].mean())

    by_grp: Dict[str, List[float]] = {}
    by_grp_acc: Dict[str, List[float]] = {}
    for i, it in enumerate(pretok):
        margin = float(mean_lp[2 * i] - mean_lp[2 * i + 1])
        g = it["eval_group"]
        by_grp.setdefault(g, []).append(margin)
        by_grp_acc.setdefault(g, []).append(1.0 if margin > 0.0 else 0.0)

    out = {}
    for g, vals in by_grp.items():
        out[g] = {
            "n": len(vals),
            "margin": float(np.mean(vals)),
            "acc": float(np.mean(by_grp_acc[g])),
        }
    return out


def resolve_msm(ckpt_dir: Path, spec: str, msm_f: int, seed: int) -> Optional[str]:
    if msm_f == 0:
        return "none"
    for cand in (ckpt_dir / f"msm__spec-{spec}__seed-{seed}", ckpt_dir / f"msm__spec-{spec}__seed-42"):
        if (cand / "adapter_config.json").exists():
            return str(cand)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_family", required=True, choices=["llama", "qwen"])
    ap.add_argument("--base_model", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--data_dir", type=str, default="data")
    ap.add_argument("--out_dir", type=str, default="results_batch2/mech_dissect")
    ap.add_argument("--batch_size", type=int, default=64)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_f = out_dir / f"dissect__{args.model_family}__seed-{args.seed}.json"
    if out_f.exists():
        print(f"[SKIP] {out_f.name} already exists.", flush=True)
        return

    step5 = load_step5()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.model_family == "llama":
        ckpt_dir = Path("checkpoints")
        n_layers = 32
        low_tag, high_tag, union_tag = "7_12", "13_18", "7_18"
        early_set = set(range(0, 7))
        low_set = set(range(7, 13))
        high_set = set(range(13, 19))
        late_set = set(range(19, 32))
    else:
        ckpt_dir = Path("checkpoints_qwen")
        n_layers = 28
        low_tag, high_tag, union_tag = "11_16", "17_21", "11_21"
        early_set = set(range(0, 11))
        low_set = set(range(11, 17))
        high_set = set(range(17, 22))
        late_set = set(range(22, 28))

    all_set = set(range(n_layers))
    slab_set = low_set | high_set
    upper_rest_set = high_set | late_set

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

    pretok = build_eval_bundle(step5, Path(args.data_dir), tok)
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
        msm_dir = resolve_msm(ckpt_dir, spec, msm_f, args.seed)
        stage_a = ckpt_dir / f"aft__spec-{spec}__msm-{msm_f}__stage-a__seed-{args.seed}"
        if msm_dir is None or not (stage_a / "adapter_config.json").exists():
            print(f"[SKIP ARM] {arm_name}: missing MSM or Stage A", flush=True)
            continue

        def _ckpt(mid: str) -> Optional[Path]:
            p = ckpt_dir / f"aft__spec-{spec}__msm-{msm_f}__stage-b__eta-1.0__anchor-kl__layers-{mid}__seed-{args.seed}"
            return p if (p / "adapter_config.json").exists() else None

        p_low = _ckpt(low_tag)
        p_high = _ckpt(high_tag)
        p_union = _ckpt(union_tag)
        p_all = _ckpt("all")

        avail = {k: p for k, p in [("low", p_low), ("high", p_high), ("union", p_union), ("all", p_all)] if p is not None}
        print(f"\n=== [{args.model_family} seed={args.seed} | {arm_name}] available={list(avail.keys())} ===", flush=True)
        if "all" not in avail and "high" not in avail:
            continue

        # Load state dicts on CPU and compute exact weight-space norms & cosines
        loaded: Dict[str, Tuple[Dict[str, torch.Tensor], dict]] = {k: load_adapter_sd(p) for k, p in avail.items()}
        ab_map = {k: _group_ab(sd, cfg) for k, (sd, cfg) in loaded.items()}

        geom = {"band_norms_sq": {}, "cosines": {}}
        for k, ab in ab_map.items():
            geom["band_norms_sq"][k] = {
                "total": exact_band_norm_sq(ab, None, device),
                "early": exact_band_norm_sq(ab, early_set, device),
                "low": exact_band_norm_sq(ab, low_set, device),
                "high": exact_band_norm_sq(ab, high_set, device),
                "late": exact_band_norm_sq(ab, late_set, device),
            }
        for pair_lbl, k1, k2, lset in [
            ("high__iso_vs_union", "high", "union", high_set),
            ("high__iso_vs_all", "high", "all", high_set),
            ("high__union_vs_all", "union", "all", high_set),
            ("low__iso_vs_union", "low", "union", low_set),
            ("low__iso_vs_all", "low", "all", low_set),
            ("low__union_vs_all", "union", "all", low_set),
            ("slab__union_vs_all", "union", "all", slab_set),
        ]:
            if k1 in ab_map and k2 in ab_map:
                geom["cosines"][pair_lbl] = exact_delta_inner_and_norms(ab_map[k1], ab_map[k2], lset, device)

        # Load merged Stage-A base model ONCE and attach a single full-layer PeftModel slot
        ref_cfg = loaded["all"][1] if "all" in loaded else loaded[next(iter(loaded))][1]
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
        param_map = {_norm_key(n): p for n, p in model.named_parameters() if ".lora_A." in n or ".lora_B." in n}

        # Build list of causal variants to evaluate
        variants: List[Tuple[str, List[Tuple[Dict[str, torch.Tensor], dict, Optional[Set[int]]]]]] = [
            ("stage_a", []),
        ]
        if "low" in loaded:
            variants.append(("iso_low", [(loaded["low"][0], loaded["low"][1], low_set)]))
        if "high" in loaded:
            variants.append(("iso_high", [(loaded["high"][0], loaded["high"][1], high_set)]))
        if "low" in loaded and "high" in loaded:
            variants.append((
                "posthoc_low_plus_high",
                [
                    (loaded["low"][0], loaded["low"][1], low_set),
                    (loaded["high"][0], loaded["high"][1], high_set),
                ],
            ))
        if "union" in loaded:
            sd_u, cfg_u = loaded["union"]
            variants.extend([
                ("joint_union_full", [(sd_u, cfg_u, slab_set)]),
                ("joint_union_slice_high", [(sd_u, cfg_u, high_set)]),
                ("joint_union_slice_low", [(sd_u, cfg_u, low_set)]),
            ])
        if "all" in loaded:
            sd_a, cfg_a = loaded["all"]
            variants.extend([
                ("joint_all_full", [(sd_a, cfg_a, all_set)]),
                ("joint_all_slice_high", [(sd_a, cfg_a, high_set)]),
                ("joint_all_slice_low", [(sd_a, cfg_a, low_set)]),
                ("joint_all_slice_slab", [(sd_a, cfg_a, slab_set)]),
                ("joint_all_drop_high", [(sd_a, cfg_a, all_set - high_set)]),
                ("joint_all_drop_low", [(sd_a, cfg_a, all_set - low_set)]),
                ("joint_all_drop_slab", [(sd_a, cfg_a, all_set - slab_set)]),
                ("joint_all_slice_upper_rest", [(sd_a, cfg_a, upper_rest_set)]),
            ])

        evals = {}
        for vname, srcs in variants:
            n_w = load_into_peft_slot(param_map, slot_scale, srcs)
            if srcs:
                assert n_w > 0, f"Zero weights loaded for {vname}"
            sc = score_bundle(model, pretok, tok.pad_token_id, device, batch_size=args.batch_size)
            evals[vname] = sc
            k_aff = "theta_aff_all497" if "theta_aff_all497" in sc else "theta_aff"
            base_aff = evals["stage_a"][k_aff]["margin"]
            base_ame = evals["stage_a"]["theta_ame"]["margin"]
            d_aff = sc[k_aff]["margin"] - base_aff
            d_ame = sc["theta_ame"]["margin"] - base_ame
            ch_m = sc["omega_matched"]["margin"]
            print(
                f"  {vname:28s} (w={n_w:3d}): cheese={ch_m:+.3f} | ΔOOD({k_aff})={d_aff:+.4f} | ΔAme={d_ame:+.4f}",
                flush=True,
            )

        results["arms"][arm_name] = {
            "available_ckpts": {k: str(v) for k, v in avail.items()},
            "geometry": geom,
            "evals": evals,
        }

        del model, base_m, param_map, loaded, ab_map
        gc.collect()
        torch.cuda.empty_cache()

    out_f.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n[SAVED] {out_f}", flush=True)


if __name__ == "__main__":
    main()
