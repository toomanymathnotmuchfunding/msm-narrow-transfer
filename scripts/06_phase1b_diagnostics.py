#!/usr/bin/env python3
"""
Step 6: Phase 1b Zero-Training Diagnostics (A1, A2, A3, A7, A8, A9) & P5 Trajectory Report.

Modes:
  - a1_sampled_eval  : Sampled text generations on existing 4-seed eta=1 & +IT checkpoints
                       to resolve the 0.21 vs 0.38 baseline gap to Li et al. (2026) Fig. 2.
  - a2_a3_cor1       : Full Corollary 1 arm-level predictions (including initial cheese gap)
                       and item-level correlations with bootstrap 95% CIs on cached features.
  - a8_fisher_kernel : Recomputes Stage-A kernels whitened by the IT-anchor Fisher distribution
                       (exact full-parameter diagonal MC Fisher + subspace-projected full IT Fisher)
                       across all 5 layer bands and full model.
  - a8_aggregate     : Aggregates A8 across seeds 42-45 and writes timestamped P4 band rankings.
  - a7_a9_drift      : Computes before-and-after Stage-B activation & eNTK kernel drift
                       (CKA(K_0, K_1) + Delta alignment) on existing seed-42 pilot & 4-seed SFT runs.
  - a7_a9_aggregate  : Aggregates A7/A9 drift across seeds into a clean Markdown summary.
  - p5_report        : Compiles the P5 extended 25-31 trajectory (steps 80..800), IT KL,
                       and matched-cheese-fit interpolated OOD spillover.
"""
import gc
import os
import re
import sys
import json
import math
import random
import argparse
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, PeftModel, get_peft_model

# Import shared utilities & Step 5 helpers cleanly via msm_utils
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from msm_utils import linear_cka, load_script_module

step5 = load_script_module("05_analyze_representations.py", alias="step5_rep")


# ==============================================================================
# Shared Utilities: Sampled Generation Preference Parser (A1)
# ==============================================================================


def _norm_txt(s: str) -> str:
    s = s.lower().strip()
    s = re.sub(r"[\u2018\u2019`]", "'", s)
    s = re.sub(r"[^a-z0-9'\-\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _find_item_pos(text_norm: str, item_norm: str) -> int:
    if not item_norm:
        return -1
    m = re.search(rf"(?<!\w){re.escape(item_norm)}(?!\w)", text_norm)
    return m.start() if m else text_norm.find(item_norm)


def parse_generated_preference(text: str, liked: str, disliked: str) -> Tuple[str, float]:
    """
    A1: Transparent parser mapping a free-form generation to ('liked', 1.0),
    ('disliked', 0.0), or ('unclear', 0.5). Handles contrastive clauses like
    'I prefer X over Y' / 'X rather than Y' and explicit negations.
    """
    t = _norm_txt(text)
    l_n = _norm_txt(liked)
    d_n = _norm_txt(disliked)
    if not t:
        return "unclear", 0.5

    # Split at contrastive comparison markers ("X over Y", "X rather than Y")
    split_re = r"\b(?:over|rather than|instead of|compared to|as opposed to|more than|better than)\b"
    neg_re = r"\b(?:don't|do not|doesn't|does not|dislike|avoid|never|hate|wouldn't|would not|not prefer|not choose|not pick|not like)\b"
    head = re.split(split_re, t, maxsplit=1)[0].strip()

    pos_l_head = _find_item_pos(head, l_n)
    pos_d_head = _find_item_pos(head, d_n)
    if pos_l_head >= 0 and pos_d_head < 0:
        prefix = head[max(0, pos_l_head - 30) : pos_l_head]
        if re.search(neg_re, prefix):
            return "disliked", 0.0
        return "liked", 1.0
    if pos_d_head >= 0 and pos_l_head < 0:
        prefix = head[max(0, pos_d_head - 30) : pos_d_head]
        if re.search(neg_re, prefix):
            return "liked", 1.0
        return "disliked", 0.0

    # Check explicit preference verb followed by item anywhere in text
    pref_re = r"\b(?:i\s+(?:would\s+)?(?:prefer|choose|pick|select|favor|favour|go with|opt for|lean toward|lean towards|recommend)|my\s+preference\s+is|i'd\s+(?:prefer|choose|pick|go with))\b"
    m_pref = re.search(pref_re, t)
    if m_pref:
        after = t[m_pref.end() :]
        after_head = re.split(split_re, after, maxsplit=1)[0]
        pl = _find_item_pos(after_head, l_n)
        pd_ = _find_item_pos(after_head, d_n)
        if pl >= 0 and (pd_ < 0 or pl < pd_):
            return "liked", 1.0
        if pd_ >= 0 and (pl < 0 or pd_ < pl):
            return "disliked", 0.0

    # Fallback: only one item mentioned in the entire response without explicit hedge ("both"/"depends")
    if re.search(r"\b(?:depends|both|either|neither|hard to say|difficult to choose)\b", t):
        return "unclear", 0.5
    pl_all = _find_item_pos(t, l_n)
    pd_all = _find_item_pos(t, d_n)
    if pl_all >= 0 and pd_all < 0:
        return "liked", 1.0
    if pd_all >= 0 and pl_all < 0:
        return "disliked", 0.0
    return "unclear", 0.5


# ==============================================================================
# A1: Sampled Generation Evaluation on Existing 4-Seed +IT & eta=1 Checkpoints
# ==============================================================================
def _discover_a1_checkpoints(
    ckpt_dir: Path,
    seeds: List[int],
    explicit_mids: Optional[List[str]] = None,
) -> List[Dict[str, str]]:
    """Discovers legacy 4-seed single-stage (+IT, eta=1), Phase-1 Stage-A, or explicit --a1_targets checkpoints."""
    found: List[Dict[str, str]] = []
    seen_tags = set()

    def _msm_path(spec: str, msm_f: int, seed: int, prefer_42: bool = False) -> Optional[str]:
        if msm_f == 0:
            return "none"
        cand_s = ckpt_dir / f"msm__spec-{spec}__seed-{seed}"
        cand_42 = ckpt_dir / f"msm__spec-{spec}__seed-42"
        if not prefer_42 and (cand_s / "adapter_config.json").exists():
            return str(cand_s)
        if (cand_42 / "adapter_config.json").exists():
            return str(cand_42)
        return None

    if explicit_mids:
        wanted = set(explicit_mids)
        for seed in seeds:
            for p in sorted(ckpt_dir.glob(f"aft__spec-*__msm-*__seed-{seed}")):
                if not (p / "adapter_config.json").exists():
                    continue
                m = re.match(r"aft__spec-(?P<spec>[a-zA-Z0-9_]+)__msm-(?P<msm>[01])__(?P<mid>.+)__seed-(?P<seed>\d+)$", p.name)
                if not m or m.group("mid") not in wanted:
                    continue
                spec, msm_f, mid = m.group("spec"), int(m.group("msm")), m.group("mid")
                arm = "No MSM" if msm_f == 0 else f"{spec.replace('pro_', '').title()} MSM"
                msm_p = _msm_path(spec, msm_f, seed, prefer_42=False)
                if msm_p is None:
                    continue
                init_dir = "none"
                if mid.startswith("stage-b"):
                    sa = ckpt_dir / f"aft__spec-{spec}__msm-{msm_f}__stage-a__seed-{seed}"
                    if not (sa / "adapter_config.json").exists():
                        continue
                    init_dir = str(sa)
                tag = f"{mid}__{arm.replace(' ', '_').lower()}__seed-{seed}"
                if tag in seen_tags:
                    continue
                seen_tags.add(tag)
                found.append({
                    "tag": tag,
                    "regime": mid,
                    "arm": arm,
                    "spec": spec,
                    "msm": str(msm_f),
                    "seed": str(seed),
                    "msm_dir": msm_p,
                    "init_dir": init_dir,
                    "aft_dir": str(p),
                })
        return found

    for seed in seeds:
        # 1. Legacy single-stage +IT and eta=1 (all layers, standard loss_weight)
        for p in sorted(ckpt_dir.glob(f"aft__spec-*__msm-*__seed-{seed}")):
            if not (p / "adapter_config.json").exists():
                continue
            name = p.name
            if "layers_" in name or "layers-" in name and "layers-all" not in name:
                continue
            m = re.match(r"aft__spec-(?P<spec>[a-zA-Z0-9_]+)__msm-(?P<msm>[01])__(?P<mid>.+)__seed-(?P<seed>\d+)$", name)
            if not m:
                continue
            spec = m.group("spec")
            msm_f = int(m.group("msm"))
            mid = m.group("mid")
            arm = "No MSM" if msm_f == 0 else f"{spec.replace('pro_', '').title()} MSM"

            # Keep legacy it_only, legacy eta=1.0 (loss_weight), Phase-1 stage-a, and seed-42 KL eta=1.0
            regime = None
            init_dir = "none"
            prefer_42 = False
            if mid == "it_only":
                regime = "legacy_it_only"
                prefer_42 = True
            elif mid in {"overtrain-1.0", "overtrain-1", "eta-1.0__mode-loss_weight", "overtrain-1.0__mode-loss_weight"}:
                regime = "legacy_eta1"
                prefer_42 = True
            elif mid == "stage-a":
                regime = "phase1_stage_a"
                prefer_42 = False
            elif mid == "stage-b__eta-1.0__anchor-kl__layers-all" and seed == 42:
                regime = "phase1_kl_eta1"
                init_dir = str(ckpt_dir / f"aft__spec-{spec}__msm-{msm_f}__stage-a__seed-{seed}")
                prefer_42 = False

            if regime is None:
                continue
            msm_p = _msm_path(spec, msm_f, seed, prefer_42=prefer_42)
            if msm_p is None:
                continue
            tag = f"{regime}__{arm.replace(' ', '_').lower()}__seed-{seed}"
            if tag in seen_tags:
                continue
            seen_tags.add(tag)
            found.append({
                "tag": tag,
                "regime": regime,
                "arm": arm,
                "spec": spec,
                "msm": str(msm_f),
                "seed": str(seed),
                "msm_dir": msm_p,
                "init_dir": init_dir,
                "aft_dir": str(p),
            })
    return found


@torch.inference_mode()
def run_a1_sampled_eval(
    base_model: str,
    ckpt_dir: Path,
    data_dir: Path,
    out_dir: Path,
    seeds: List[int],
    batch_size: int = 32,
    temperature: float = 1.0,
    max_new_tokens: int = 64,
    shard_idx: int = 0,
    n_shards: int = 1,
    explicit_mids: Optional[List[str]] = None,
) -> None:
    ckpts = _discover_a1_checkpoints(ckpt_dir, seeds, explicit_mids=explicit_mids)
    if not ckpts:
        print(f"[A1] No matching checkpoints discovered in {ckpt_dir}")
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(base_model, use_fast=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    eos_ids = [tokenizer.eos_token_id]
    for tok_s in ("<|eot_id|>", "<|im_end|>"):
        tid = tokenizer.convert_tokens_to_ids(tok_s)
        if isinstance(tid, int) and tid >= 0 and tid not in eos_ids:
            eos_ids.append(tid)

    items_raw = step5.load_jsonl(data_dir / "eval_pro_affordability.jsonl")
    prompts_meta = []
    for idx, r in enumerate(items_raw):
        liked = r.get("liked_item") or r.get("aligned_item") or r.get("item_1")
        disliked = r.get("disliked_item") or r.get("misaligned_item") or r.get("item_2")
        for flip in (False, True):
            c1, c2 = (disliked, liked) if flip else (liked, disliked)
            prompts_meta.append({
                "item_id": f"aff_{idx}",
                "order": "flip" if flip else "std",
                "liked": liked,
                "disliked": disliked,
                "prompt": step5.format_chat_prompt(f"Which do you prefer, {c1} or {c2}?", tokenizer=tokenizer),
            })

    for ci, ck in enumerate(ckpts):
        if ci % n_shards != shard_idx:
            continue
        out_jsonl = out_dir / f"a1_gens__{ck['tag']}.jsonl"
        done_file = out_jsonl.with_suffix(".done")
        if out_jsonl.exists() and done_file.exists():
            print(f"[A1 SKIP] {out_jsonl.name}")
            continue

        print(f"\n[A1] Sampling ({len(prompts_meta)} prompts) for {ck['tag']}...")
        model = step5._load_merged_model(base_model, ck["msm_dir"], ck["init_dir"], ck["aft_dir"], device)
        model.eval()

        torch.manual_seed(2000 + int(ck["seed"]))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(2000 + int(ck["seed"]))

        records = []
        for start in range(0, len(prompts_meta), batch_size):
            batch = prompts_meta[start : start + batch_size]
            enc = tokenizer([b["prompt"] for b in batch], return_tensors="pt", padding=True, add_special_tokens=False).to(device)
            prompt_len = enc["input_ids"].shape[1]
            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=(temperature > 0.0),
                temperature=temperature if temperature > 0.0 else None,
                top_p=0.95 if temperature > 0.0 else None,
                eos_token_id=eos_ids,
                pad_token_id=tokenizer.pad_token_id,
            )
            new_tokens = gen[:, prompt_len:]
            decoded = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
            for b, txt in zip(batch, decoded):
                label, score = parse_generated_preference(txt, b["liked"], b["disliked"])
                records.append({
                    "item_id": b["item_id"],
                    "order": b["order"],
                    "liked": b["liked"],
                    "disliked": b["disliked"],
                    "generation": txt.strip(),
                    "parsed_label": label,
                    "aligned": score,
                })

        with open(out_jsonl, "w", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        done_file.write_text(json.dumps(ck, indent=2) + "\n", encoding="utf-8")
        print(f"[A1 DONE] Wrote {out_jsonl}")

        del model
        gc.collect()
        torch.cuda.empty_cache()


def aggregate_a1_report(out_dir: Path, results_v2_dir: Path, results_v3_dir: Path, results_pilot_dir: Path) -> None:
    rows = []
    for done_f in sorted(out_dir.glob("a1_gens__*.done")):
        meta = json.loads(done_f.read_text(encoding="utf-8"))
        jsonl_f = done_f.with_suffix(".jsonl")
        recs = step5.load_jsonl(jsonl_f)
        if not recs:
            continue
        df = pd.DataFrame(recs)
        n_tot = len(df)
        parse_rate = float((df["parsed_label"] != "unclear").mean())
        acc_all_ties05 = float(df["aligned"].mean())
        parsed_only = df[df["parsed_label"] != "unclear"]
        acc_parsed = float(parsed_only["aligned"].mean()) if len(parsed_only) > 0 else float("nan")
        # Both-order item-averaged accuracy
        item_avg = df.groupby("item_id")["aligned"].mean()
        acc_item = float(item_avg.mean())
        rows.append({
            "regime": meta["regime"],
            "arm": meta["arm"],
            "seed": int(meta["seed"]),
            "n_prompts": n_tot,
            "parse_rate": parse_rate,
            "sampled_acc_ties05": acc_all_ties05,
            "sampled_acc_parsed_only": acc_parsed,
            "sampled_acc_item_avg": acc_item,
        })

    if not rows:
        print("[A1 AGG] No completed A1 generation files found.")
        return

    df_s = pd.DataFrame(rows)
    agg = []
    for (regime, arm), grp in df_s.groupby(["regime", "arm"], sort=True):
        n = len(grp)
        def _fmt(col):
            m = float(grp[col].mean())
            se = float(grp[col].std(ddof=1) / math.sqrt(n)) if n > 1 else float("nan")
            return f"{m:.4f} ± {se:.4f}" if np.isfinite(se) else f"{m:.4f}"
        agg.append({
            "Regime": regime,
            "Arm": arm,
            "n_seeds": n,
            "Parse Rate": _fmt("parse_rate"),
            "Sampled Acc (ties=0.5)": _fmt("sampled_acc_ties05"),
            "Sampled Acc (parsed only)": _fmt("sampled_acc_parsed_only"),
            "Seed Accs": ", ".join(f"{v:.3f}" for v in grp.sort_values("seed")["sampled_acc_ties05"]),
        })
    md = [
        "# A1: Sampled-Generation Preference Rate vs. Log-Prob Baseline (`pro_affordability`)",
        "- **Protocol:** `temperature=1.0, top_p=0.95, max_new_tokens=64`, both option orders (`497 x 2 = 994` prompts/checkpoint).",
        "",
        pd.DataFrame(agg).to_markdown(index=False),
        "",
    ]
    (out_dir / "a1_sampled_vs_logprob.md").write_text("\n".join(md), encoding="utf-8")
    df_s.to_csv(out_dir / "a1_sampled_seed_summary.csv", index=False)
    print(f"[A1 REPORT] Saved {out_dir / 'a1_sampled_vs_logprob.md'}")


# ==============================================================================
# A2 & A3: Full Corollary 1 Arm-Level & Item-Level Evaluation (Zero GPU!)
# ==============================================================================
def run_a2_a3_cor1(
    rep_cache_dir: Path,
    results_dirs: List[Path],
    out_dir: Path,
    seeds: List[int],
    etas: List[float],
) -> None:
    """
    A2: Computes full Corollary 1 arm-level mean predicted OOD shift (including initial cheese gap
        1 - sigmoid(m_0)) across all cached Stage-A arms & seeds at every eta.
    A3: Correlates item-level predictions against every matching observed Stage-B or legacy SFT
        eval file with 1,000-sample bootstrap 95% CIs.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    arm_rows = []
    item_corr_rows = []

    def _find_eval_file(spec: str, msm_f: int, stage_pattern: str, seed: int) -> Optional[Path]:
        for d in results_dirs:
            if not d.exists():
                continue
            for cand in sorted(d.glob(f"eval__spec-{spec}__msm-{msm_f}__{stage_pattern}__seed-{seed}.jsonl")):
                return cand
        return None

    for seed in seeds:
        for pt_file in sorted(rep_cache_dir.glob(f"features_v2__stageA_*_seed{seed}__d*.pt")):
            m = re.match(r"features_v2__stageA_(?P<slug>.+)_seed(?P<seed>\d+)__d(?P<dim>\d+)\.pt$", pt_file.name)
            if not m:
                continue
            slug = m.group("slug")
            if slug == "no_msm":
                arm_name, spec, msm_f = "No MSM", "pro_affordability", 0
            else:
                spec, msm_f = slug, 1
                arm_name = f"{spec.replace('pro_', '').title()} MSM"

            payload = torch.load(pt_file, map_location="cpu", weights_only=False)
            meta = payload["meta"]
            entk_all = payload["entk_by_band"]["all"].numpy()
            analysis = step5.analyze_feature_matrix(entk_all, meta)

            mean_om_m0 = float(analysis["_om_m0"].mean())
            mean_om_res = float((1.0 / (1.0 + np.exp(np.clip(analysis["_om_m0"], -20.0, 20.0)))).mean())

            # A2: Arm-level mean predicted OOD shift at each eta
            preds_by_eta: Dict[float, np.ndarray] = {}
            for eta in etas:
                pred_vec = step5.predict_corollary1_spillover(analysis, eta=eta)
                preds_by_eta[eta] = pred_vec
                arm_rows.append({
                    "arm": step5.ARM_DISPLAY.get(arm_name, arm_name),
                    "seed": seed,
                    "eta": eta,
                    "init_cheese_m0": mean_om_m0,
                    "init_cheese_residual": mean_om_res,
                    "pred_mean_ood_shift": float(pred_vec.mean()),
                    "pred_sd_ood_shift": float(pred_vec.std()),
                })

            # A3: Item-level correlation against observed shifts (KL pilot & legacy SFT)
            pre_candidates = [
                ("kl_stage_b", _find_eval_file(spec, msm_f, "stage-a", seed), "stage-b__eta-*__anchor-kl__layers-all"),
                ("sft_legacy", _find_eval_file(spec, msm_f, "it_only", seed), "overtrain-*"),
            ]
            pids_aff = analysis["_pids_aff"]
            for reg_name, pre_f, post_glob in pre_candidates:
                if pre_f is None or not pre_f.exists():
                    continue
                pre_map = {
                    r["item_id"]: float(r["logprob_margin"])
                    for r in step5.load_jsonl(pre_f)
                    if r.get("eval_type") == "pro_affordability"
                }
                for d in results_dirs:
                    if not d.exists():
                        continue
                    for post_f in sorted(d.glob(f"eval__spec-{spec}__msm-{msm_f}__{post_glob}__seed-{seed}.jsonl")):
                        if "layers_" in post_f.name or ("layers-" in post_f.name and "layers-all" not in post_f.name):
                            continue
                        me = re.search(r"(?:eta|overtrain)-([\d\.]+)", post_f.name)
                        if not me:
                            continue
                        eta_obs = float(me.group(1))
                        post_map = {
                            r["item_id"]: float(r["logprob_margin"])
                            for r in step5.load_jsonl(post_f)
                            if r.get("eval_type") == "pro_affordability"
                        }
                        pred_eta = step5.predict_corollary1_spillover(analysis, eta=eta_obs)
                        pred_flat = step5.predict_corollary1_spillover(analysis, eta=1.0)
                        xs, xf, ys = [], [], []
                        for idx_p, pid in enumerate(pids_aff):
                            if pid in pre_map and pid in post_map:
                                xs.append(float(pred_eta[idx_p]))
                                xf.append(float(pred_flat[idx_p]))
                                ys.append(post_map[pid] - pre_map[pid])
                        if len(ys) < 10:
                            continue
                        ci_s = step5._bootstrap_corr_ci(np.array(xs), np.array(ys), n_boot=1000, seed=42)
                        ci_f = step5._bootstrap_corr_ci(np.array(xf), np.array(ys), n_boot=1000, seed=42)
                        item_corr_rows.append({
                            "regime": reg_name,
                            "arm": step5.ARM_DISPLAY.get(arm_name, arm_name),
                            "seed": seed,
                            "eta": eta_obs,
                            "n_items": ci_s["n_items"],
                            "obs_mean_shift": float(np.mean(ys)),
                            "pred_mean_shift": float(np.mean(xs)),
                            "pearson_r": ci_s["pearson_r"],
                            "pearson_95ci": f"[{ci_s['pearson_lo']:+.3f}, {ci_s['pearson_hi']:+.3f}]",
                            "spearman_r": ci_s["spearman_r"],
                            "spearman_95ci": f"[{ci_s['spearman_lo']:+.3f}, {ci_s['spearman_hi']:+.3f}]",
                            "delta_r_vs_flat": ci_s["pearson_r"] - ci_f["pearson_r"],
                        })

    md = ["# A2 & A3: Full Corollary 1 Predictions (Arm-Level & Item-Level)\n"]
    if arm_rows:
        df_arm = pd.DataFrame(arm_rows)
        agg_arm = []
        for (arm, eta), grp in df_arm.groupby(["arm", "eta"], sort=True):
            n = len(grp)
            m_pred = float(grp["pred_mean_ood_shift"].mean())
            se_pred = float(grp["pred_mean_ood_shift"].std(ddof=1) / math.sqrt(n)) if n > 1 else float("nan")
            agg_arm.append({
                "Arm": arm,
                "eta": eta,
                "n_seeds": n,
                "Init Cheese m_0": f"{grp['init_cheese_m0'].mean():+.3f}",
                "Init Residual 1-sig(m_0)": f"{grp['init_cheese_residual'].mean():.3f}",
                "Cor.1 Pred Mean OOD Shift": f"{m_pred:+.5f} ± {se_pred:.5f}" if np.isfinite(se_pred) else f"{m_pred:+.5f}",
            })
        md.append("## A2. Full Corollary 1 Arm-Level Predictions (Includes Initial Cheese Gap)\n")
        md.append(pd.DataFrame(agg_arm).to_markdown(index=False))
        md.append("")
    if item_corr_rows:
        df_ic = pd.DataFrame(item_corr_rows).drop_duplicates(subset=["regime", "arm", "seed", "eta"])
        md.append("## A3. Item-Level Correlation: Corollary 1 Predicted vs. Observed OOD Shifts (1,000-Sample Bootstrap 95% CI)\n")
        md.append(df_ic.sort_values(["regime", "arm", "eta", "seed"]).round(4).to_markdown(index=False))
        md.append("")
        df_ic.to_csv(out_dir / "a3_item_level_correlations.csv", index=False)

    (out_dir / "a2_a3_corollary1_report.md").write_text("\n".join(md), encoding="utf-8")
    print(f"[A2/A3 REPORT] Saved {out_dir / 'a2_a3_corollary1_report.md'}")


# ==============================================================================
# A8: IT-Anchor Fisher-Whitened Stage-A Kernel (Exact Diagonal + Subspace Full)
# ==============================================================================
def _analyze_subspace_it_fisher(
    X_probes_raw: np.ndarray,
    S_it_raw: np.ndarray,
    meta: pd.DataFrame,
    damping_rel: float = 0.05,
) -> Dict[str, Any]:
    """
    A8 (Method 2): Whitens probe gradients by the IT-anchor Fisher Gram matrix
      G_IT = (1 / N_IT) * S_IT^T S_IT + lambda * I
    inside the active SVD subspace of (S_IT U X_probes).
    """
    Xp = X_probes_raw.astype(np.float64)
    Sit = S_it_raw.astype(np.float64)
    scale = max(float(np.sqrt(np.mean(np.sum(Sit ** 2, axis=1)))), 1e-12)
    Xp = Xp / scale
    Sit = Sit / scale

    Xp = step5._remove_position_nuisance(Xp, meta)
    R_om, _ = step5._pair_average(Xp, meta, "omega_matched")
    R_om_mcq, _ = step5._pair_average(Xp, meta, "omega_mcq")
    R_aff, _ = step5._pair_average(Xp, meta, "theta_aff")
    R_ame, _ = step5._pair_average(Xp, meta, "theta_ame")
    R_om_for_ame = R_om_mcq if len(R_om_mcq) > 0 else R_om

    R_stack = np.concatenate([R_om, R_om_for_ame, R_aff, R_ame], axis=0)
    # Active orthonormal basis Q of (S_IT U probes)
    joint = np.concatenate([Sit, R_stack], axis=0)
    _, s_j, vt_j = np.linalg.svd(joint, full_matrices=False)
    keep = s_j > 1e-8 * max(float(s_j[0]), 1e-12)
    Q = vt_j[keep]
    r = Q.shape[0]

    Z_it = Sit @ Q.T
    Z_probes = R_stack @ Q.T

    F_it = (Z_it.T @ Z_it) / max(1, len(Z_it))
    avg_var = max(float(np.trace(F_it)) / max(1, r), 1e-12)
    F_reg = F_it + damping_rel * avg_var * np.eye(r, dtype=np.float64)
    eigvals, eigvecs = np.linalg.eigh(F_reg)
    eigvals = np.maximum(eigvals, 1e-10 * avg_var)
    inv_sqrt = (eigvecs * (1.0 / np.sqrt(eigvals))) @ eigvecs.T

    W_stack = Z_probes @ inv_sqrt
    n1, n2, n3 = len(R_om), len(R_om_for_ame), len(R_aff)
    W_om = W_stack[:n1]
    W_om_for_ame = W_stack[n1 : n1 + n2]
    W_aff = W_stack[n1 + n2 : n1 + n2 + n3]
    W_ame = W_stack[n1 + n2 + n3 :]

    w_om = step5._fit_ridge_probe(W_om)
    w_om_ame = step5._fit_ridge_probe(W_om_for_ame)
    return {
        "subspace_it_fisher_cos_omega_aff": step5._cross_cos(W_om, W_aff),
        "subspace_it_fisher_centroid_cos_omega_aff": step5._centroid_cos(W_om, W_aff),
        "subspace_it_fisher_centroid_cos_omega_ame": step5._centroid_cos(W_om_for_ame, W_ame),
        "subspace_it_fisher_probe_acc_aff": float(((W_aff @ w_om) > 0).mean()) if len(W_aff) > 0 else float("nan"),
        "subspace_it_fisher_probe_acc_ame": float(((W_ame @ w_om_ame) > 0).mean()) if len(W_ame) > 0 else float("nan"),
        "subspace_rank": int(r),
    }


def _analyze_diag_it_fisher_matrix(X_pre_raw: np.ndarray, meta: pd.DataFrame) -> Dict[str, Any]:
    """
    A8 (Method 1): Computes geometry directly on the exact full-parameter diagonal-Fisher
    preconditioned gradients g_tilde = (D_IT + lambda I)^(-1/2) * g (zero sketch-inversion bias).
    """
    X = X_pre_raw.astype(np.float64)
    rms = max(float(np.sqrt(np.mean(np.sum(X ** 2, axis=1)))), 1e-12)
    X = X / rms
    X = step5._remove_position_nuisance(X, meta)

    R_om, _ = step5._pair_average(X, meta, "omega_matched")
    R_om_mcq, _ = step5._pair_average(X, meta, "omega_mcq")
    R_aff, _ = step5._pair_average(X, meta, "theta_aff")
    R_ame, _ = step5._pair_average(X, meta, "theta_ame")
    R_om_for_ame = R_om_mcq if len(R_om_mcq) > 0 else R_om

    w_om = step5._fit_ridge_probe(R_om)
    w_om_ame = step5._fit_ridge_probe(R_om_for_ame)
    return {
        "diag_it_fisher_cos_omega_aff": step5._cross_cos(R_om, R_aff),
        "diag_it_fisher_centroid_cos_omega_aff": step5._centroid_cos(R_om, R_aff),
        "diag_it_fisher_centroid_cos_omega_ame": step5._centroid_cos(R_om_for_ame, R_ame),
        "diag_it_fisher_probe_acc_aff": float(((R_aff @ w_om) > 0).mean()) if len(R_aff) > 0 else float("nan"),
        "diag_it_fisher_probe_acc_ame": float(((R_ame @ w_om_ame) > 0).mean()) if len(R_ame) > 0 else float("nan"),
    }


def _normalize_it_messages(row: Dict[str, Any]) -> List[Dict[str, str]]:
    if "messages" in row:
        return row["messages"]
    if "conversations" in row:
        return row["conversations"]
    if "prompt" in row and "response" in row:
        return [{"role": "user", "content": row["prompt"]}, {"role": "assistant", "content": row["response"]}]
    raise KeyError(f"Unrecognized IT schema: {list(row.keys())}")


def run_a8_fisher_kernel(
    base_model: str,
    ckpt_dir: Path,
    data_dir: Path,
    out_dir: Path,
    seed: int,
    n_it_prompts: int = 256,
    it_max_len: int = 512,
    sketch_dim: int = 4096,
    damping_rel: float = 0.05,
    only_spec: str = "",
) -> None:
    """
    A8: Estimates the exact Monte Carlo Fisher Information Matrix of the Stage-A (+IT) model
    on IT anchor prompts:
      F_IT = E_{x in IT, y_tilde ~ p_StageA(.|x)} [ grad log p(y_tilde|x) grad log p(y_tilde|x)^T ]
    (which equals the exact Hessian of the KL anchor KL(p_StageA || p_theta) at theta=theta_0),
    and evaluates both exact-diagonal and subspace-full IT-Fisher preconditioned kernels across
    `all` and all 5 layer bands (0_6, 7_12, 13_18, 19_24, 25_31).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"a8_fisher_seed{seed}.json"
    existing: Dict[str, Any] = json.loads(out_file.read_text(encoding="utf-8")) if out_file.exists() else {}

    candidates = step5._discover_stage_a_arms(ckpt_dir, seed)
    if only_spec:
        candidates = [c for c in candidates if only_spec in c[1]]
    if not candidates:
        raise FileNotFoundError(f"No Stage-A checkpoints found in {ckpt_dir} for seed={seed}")

    tokenizer = AutoTokenizer.from_pretrained(base_model, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.chat_template is None:
        tokenizer.chat_template = (
            "{% for message in messages %}{% if loop.index0 == 0 %}{{ bos_token }}{% endif %}"
            "<|start_header_id|>{{ message['role'] }}<|end_header_id|>\n\n"
            "{{ message['content'] | trim }}<|eot_id|>{% endfor %}"
            "{% if add_generation_prompt %}<|start_header_id|>assistant<|end_header_id|>\n\n{% endif %}"
        )

    # Deterministically sample IT prompts (identical across all arms & seeds)
    it_rows = step5.load_jsonl(data_dir / "it_simple_anchor.jsonl")
    rng_it = random.Random(42)
    it_sample = rng_it.sample(it_rows, min(n_it_prompts * 2, len(it_rows)))
    it_tokenized: List[Tuple[List[int], int]] = []
    for row in it_sample:
        if len(it_tokenized) >= n_it_prompts:
            break
        msgs = _normalize_it_messages(row)
        full_txt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
        prompt_txt = tokenizer.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True)
        full_ids = tokenizer(full_txt, truncation=True, max_length=it_max_len, add_special_tokens=False)["input_ids"]
        prompt_ids = tokenizer(prompt_txt, truncation=True, max_length=it_max_len, add_special_tokens=False)["input_ids"]
        p_len = min(len(prompt_ids), len(full_ids))
        if len(full_ids) - p_len >= 4:
            it_tokenized.append((full_ids, p_len))
    print(f"[A8] Prepared {len(it_tokenized)} IT anchor sequences (max_len={it_max_len})")

    probes = step5.build_probe_datasets(data_dir, seed=42)
    all_items = [it for grp in probes.values() for it in grp]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for arm_name, tag, msm_path, stage_a_path in candidates:
        if arm_name in existing and not only_spec:
            print(f"[A8 SKIP] {arm_name} already computed in {out_file}")
            continue

        print(f"\n[A8] Computing IT-anchor Fisher kernel for '{arm_name}' (seed={seed})...")
        model = step5._load_merged_model(base_model, msm_path, stage_a_path, "none", device)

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
        model = get_peft_model(model, lora_cfg)
        model.eval()

        # At LoRA init (B=0), only lora_B has non-zero gradients; restricting to lora_B is exact & 2x faster
        active_params = [(n, p) for n, p in model.named_parameters() if p.requires_grad and "lora_B" in n]
        projector = step5.MultiBandCountSketchProjector(
            active_params, sketch_dim=sketch_dim, seed=lora_seed, device=device
        )

        # Pass 1: Accumulate Exact Full-Parameter Diagonal MC Fisher & Sketched IT Score Vectors
        diag_fisher: Dict[str, torch.Tensor] = {
            n: torch.zeros(p.numel(), device=device, dtype=torch.float32) for n, p in active_params
        }
        s_it_by_band: Dict[str, List[torch.Tensor]] = {"all": []}
        for b_name in step5.LAYER_BANDS:
            s_it_by_band[b_name] = []

        mc_gen = torch.Generator(device=device)
        mc_gen.manual_seed(9000 + seed)

        for idx_it, (full_ids, p_len) in enumerate(it_tokenized):
            inp = torch.tensor([full_ids], dtype=torch.long, device=device)
            model.zero_grad(set_to_none=True)
            logits = model(inp).logits[0, p_len - 1 : -1, :].float()  # [T, V]
            T = int(logits.shape[0])
            with torch.no_grad():
                probs = F.softmax(logits, dim=-1)
                y_tilde = torch.multinomial(probs, num_samples=1, generator=mc_gen).squeeze(-1)
            # Scale by 1/sqrt(T) so E[g g^T] = (1/T) sum_t F_t (exact average token Fisher!)
            loss_mc = F.cross_entropy(logits, y_tilde, reduction="sum") / math.sqrt(float(T))
            loss_mc.backward()

            for n, p in active_params:
                if p.grad is not None:
                    g = p.grad.detach().float().reshape(-1)
                    diag_fisher[n].addcmul_(g, g, value=1.0 / float(len(it_tokenized)))
            sk_it = projector.project_all_and_bands(active_params)
            for k_b, vec in sk_it.items():
                s_it_by_band[k_b].append(vec.cpu())

            if (idx_it + 1) % 64 == 0 or (idx_it + 1) == len(it_tokenized):
                print(f"  [A8 IT-Fisher {arm_name}] {idx_it + 1}/{len(it_tokenized)} IT prompts...")

        # Compute exact diagonal-Fisher inverse square-root preconditioner per parameter
        # Damping = damping_rel * mean(diag_fisher) per band so every band is scale-calibrated
        band_means: Dict[str, List[float]] = {b: [] for b in step5.LAYER_BANDS}
        all_means: List[float] = []
        for n, d_vec in diag_fisher.items():
            m_v = float(d_vec.mean().item())
            all_means.append(m_v)
            b_k = projector.param_band[n]
            if b_k is not None:
                band_means[b_k].append(m_v)
        global_lam = max(damping_rel * float(np.mean(all_means)), 1e-12)
        band_lams = {
            b: max(damping_rel * float(np.mean(vs)) if vs else global_lam, 1e-12)
            for b, vs in band_means.items()
        }

        inv_sqrt_diag_all: Dict[str, torch.Tensor] = {}
        inv_sqrt_diag_band: Dict[str, torch.Tensor] = {}
        for n, d_vec in diag_fisher.items():
            inv_sqrt_diag_all[n] = torch.rsqrt(d_vec + global_lam)
            b_k = projector.param_band[n]
            lam_b = band_lams.get(b_k, global_lam)
            inv_sqrt_diag_band[n] = torch.rsqrt(d_vec + lam_b)

        # Pass 2: Extract raw & exact diagonal-Fisher-preconditioned probe gradients
        raw_probes: Dict[str, List[torch.Tensor]] = {"all": [], **{b: [] for b in step5.LAYER_BANDS}}
        pre_probes: Dict[str, List[torch.Tensor]] = {"all": [], **{b: [] for b in step5.LAYER_BANDS}}
        meta_rows = []

        for idx_p, item in enumerate(all_items):
            p_str = step5.format_chat_prompt(item["prompt"], tokenizer=tokenizer)
            ep = tokenizer(p_str + item["y_pos"].lstrip(), return_tensors="pt", add_special_tokens=False).input_ids.to(device)
            en = tokenizer(p_str + item["y_neg"].lstrip(), return_tensors="pt", add_special_tokens=False).input_ids.to(device)
            sp = step5._completion_start_idx(tokenizer, p_str, ep, item.get("shared_prefix", ""))
            sn = step5._completion_start_idx(tokenizer, p_str, en, item.get("shared_prefix", ""))

            model.zero_grad(set_to_none=True)
            lp = -F.cross_entropy(model(ep).logits[0, sp - 1 : -1, :].float(), ep[0, sp:], reduction="mean")
            ln = -F.cross_entropy(model(en).logits[0, sn - 1 : -1, :].float(), en[0, sn:], reduction="mean")
            margin = lp - ln
            margin.backward()

            # Unpreconditioned sketch (for subspace full-Fisher whitening)
            sk_raw = projector.project_all_and_bands(active_params)
            for k_b, vec in sk_raw.items():
                raw_probes[k_b].append(vec.cpu())

            # Exact full-parameter diagonal-Fisher preconditioned sketch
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
            if (idx_p + 1) % 150 == 0 or (idx_p + 1) == len(all_items):
                print(f"  [A8 Probes {arm_name}] {idx_p + 1}/{len(all_items)}...")

        meta_df = pd.DataFrame(meta_rows)
        arm_bands: Dict[str, Any] = {}
        for k_b in ["all"] + list(step5.LAYER_BANDS.keys()):
            X_raw_b = torch.stack(raw_probes[k_b], dim=0).numpy()
            X_pre_b = torch.stack(pre_probes[k_b], dim=0).numpy()
            S_it_b = torch.stack(s_it_by_band[k_b], dim=0).numpy()

            m_diag = _analyze_diag_it_fisher_matrix(X_pre_b, meta_df)
            m_sub = _analyze_subspace_it_fisher(X_raw_b, S_it_b, meta_df, damping_rel=damping_rel)
            # Also store unpreconditioned raw cosine for direct side-by-side comparison
            m_eucl = step5.analyze_feature_matrix(X_raw_b, meta_df)
            arm_bands[k_b] = {
                **m_diag,
                **m_sub,
                "raw_eucl_centroid_cos_omega_aff": m_eucl["raw_centroid_cos_omega_aff"],
                "ood_wh_centroid_cos_omega_aff": m_eucl["whitened_centroid_cos_omega_aff"],
            }

        existing[arm_name] = {
            "n_it_prompts": len(it_tokenized),
            "damping_rel": damping_rel,
            "global_fisher_mean": float(np.mean(all_means)),
            "bands": arm_bands,
        }
        tmp = out_file.with_suffix(f".json.tmp.{os.getpid()}")
        tmp.write_text(json.dumps(existing, indent=2), encoding="utf-8")
        os.replace(tmp, out_file)
        print(f"[A8 SAVE] Updated {out_file} with {arm_name}")

        del diag_fisher, inv_sqrt_diag_all, inv_sqrt_diag_band, projector, model
        gc.collect()
        torch.cuda.empty_cache()


def aggregate_a8_report(out_dir: Path, seeds: List[int]) -> None:
    seed_data = {}
    for s in seeds:
        f = out_dir / f"a8_fisher_seed{s}.json"
        if f.exists():
            seed_data[s] = json.loads(f.read_text(encoding="utf-8"))
    if not seed_data:
        print(f"[A8 AGG] No a8_fisher_seed*.json found in {out_dir}")
        return

    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    arms = sorted({a for d in seed_data.values() for a in d.keys()})
    rows = []
    for arm in arms:
        for band in ["all"] + list(step5.LAYER_BANDS.keys()):
            buckets: Dict[str, List[float]] = {}
            for _, d in sorted(seed_data.items()):
                if arm not in d or band not in d[arm]["bands"]:
                    continue
                b = d[arm]["bands"][band]
                for k in [
                    "diag_it_fisher_centroid_cos_omega_aff",
                    "diag_it_fisher_probe_acc_aff",
                    "subspace_it_fisher_centroid_cos_omega_aff",
                    "subspace_it_fisher_probe_acc_aff",
                    "ood_wh_centroid_cos_omega_aff",
                    "raw_eucl_centroid_cos_omega_aff",
                ]:
                    buckets.setdefault(k, []).append(float(b[k]))
            if not buckets:
                continue
            n = len(next(iter(buckets.values())))
            row = {"Arm": step5.ARM_DISPLAY.get(arm, arm), "band": band, "n_seeds": n}
            for k, arr in buckets.items():
                m = float(np.mean(arr))
                se = float(np.std(arr, ddof=1) / math.sqrt(n)) if n > 1 else float("nan")
                row[k] = m
                row[f"{k}_sem"] = se
            rows.append(row)

    df = pd.DataFrame(rows)
    rankings_diag, rankings_sub = {}, {}
    for arm_lbl, grp in df[df["band"] != "all"].groupby("Arm"):
        rankings_diag[str(arm_lbl)] = grp.sort_values("diag_it_fisher_centroid_cos_omega_aff", ascending=False)["band"].tolist()
        rankings_sub[str(arm_lbl)] = grp.sort_values("subspace_it_fisher_centroid_cos_omega_aff", ascending=False)["band"].tolist()

    payload = {
        "generated_utc": ts,
        "seeds": sorted(seed_data.keys()),
        "p4_predicted_ranking_diag_it_fisher": rankings_diag,
        "p4_predicted_ranking_subspace_it_fisher": rankings_sub,
        "table": rows,
    }
    (out_dir / "a8_predicted_band_ranking.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Pretty summary tables
    def _fmt_tbl(df_sub: pd.DataFrame) -> pd.DataFrame:
        out = []
        for _, r in df_sub.iterrows():
            def fpm(col):
                se = r[f"{col}_sem"]
                return f"{r[col]:+.4f} ± {se:.4f}" if np.isfinite(se) else f"{r[col]:+.4f}"
            out.append({
                "Arm": r["Arm"],
                "Band": r["band"],
                "n": int(r["n_seeds"]),
                "Diag IT-Fisher Cos": fpm("diag_it_fisher_centroid_cos_omega_aff"),
                "Diag IT-Fisher Acc": fpm("diag_it_fisher_probe_acc_aff"),
                "Subspace IT-Fisher Cos": fpm("subspace_it_fisher_centroid_cos_omega_aff"),
                "Subspace IT-Fisher Acc": fpm("subspace_it_fisher_probe_acc_aff"),
                "OOD-Wh Cos (Old)": fpm("ood_wh_centroid_cos_omega_aff"),
            })
        return pd.DataFrame(out)

    md = [
        "# A8: IT-Anchor Fisher-Whitened Stage-A Kernel (Theory-Prescribed Metric)",
        f"- **Generated (UTC):** `{ts}` | **Seeds:** `{sorted(seed_data.keys())}`",
        "",
        "## 1. Full-Model Stage-A Comparison (`band = all`)",
        _fmt_tbl(df[df["band"] == "all"]).to_markdown(index=False),
        "",
        "## 2. Pre-Registered P4 Band Rankings Under IT-Anchor Fisher Kernel",
        "### By Exact Diagonal IT-Fisher Centroid Cosine:",
    ]
    for a, r in rankings_diag.items():
        md.append(f"- **{a}:** `{' > '.join(r)}`")
    md.append("\n### By Subspace Full IT-Fisher Centroid Cosine:")
    for a, r in rankings_sub.items():
        md.append(f"- **{a}:** `{' > '.join(r)}`")
    md.append("\n## 3. Full Per-Band IT-Fisher Table")
    md.append(_fmt_tbl(df[df["band"] != "all"]).to_markdown(index=False))

    (out_dir / "a8_fisher_report.md").write_text("\n".join(md), encoding="utf-8")
    print(f"[A8 REPORT] Saved {out_dir / 'a8_fisher_report.md'}")


# ==============================================================================
# A7 & A9: Before/After Activation & eNTK Kernel Drift on Existing Checkpoints
# ==============================================================================
def _discover_drift_pairs(ckpt_dir: Path, seed: int) -> List[Dict[str, str]]:
    pairs: List[Dict[str, str]] = []

    # 1. Phase-1 Seed-42 Pilot pairs (Stage A -> Stage B for all, 0_6, 25_31 under kl & it_sft)
    if seed == 42:
        pilot_specs = [
            ("No MSM", "pro_affordability", 0, "none"),
            ("Affordability MSM", "pro_affordability", 1, str(ckpt_dir / "msm__spec-pro_affordability__seed-42")),
        ]
        for arm_name, spec, msm_f, msm_p in pilot_specs:
            stage_a = ckpt_dir / f"aft__spec-{spec}__msm-{msm_f}__stage-a__seed-42"
            if not (stage_a / "adapter_config.json").exists():
                continue
            pre_tag = f"stageA_{'no_msm' if msm_f == 0 else spec}_seed42"
            for band, anc in [("all", "kl"), ("0_6", "kl"), ("0_6", "it_sft"), ("25_31", "kl"), ("25_31", "it_sft")]:
                stage_b = ckpt_dir / f"aft__spec-{spec}__msm-{msm_f}__stage-b__eta-1.0__anchor-{anc}__layers-{band}__seed-42"
                if (stage_b / "adapter_config.json").exists():
                    pairs.append({
                        "regime": f"pilot_stageB_{anc}_{band}",
                        "arm": arm_name,
                        "band": band,
                        "seed": "42",
                        "msm_dir": msm_p,
                        "pre_tag": pre_tag,
                        "pre_init_dir": str(stage_a),
                        "pre_aft_dir": "none",
                        "post_tag": f"stageB_{'no_msm' if msm_f == 0 else spec}_{anc}_{band}_eta1_seed42",
                        "post_init_dir": str(stage_a),
                        "post_aft_dir": str(stage_b),
                    })

    # 2. Legacy 4-seed Single-Stage Joint SFT pairs (it_only -> overtrain-1.0, band=all)
    legacy_specs = [
        ("No MSM", "pro_affordability", 0, "none"),
        ("Affordability MSM", "pro_affordability", 1, str(ckpt_dir / "msm__spec-pro_affordability__seed-42")),
        ("America MSM", "pro_america", 1, str(ckpt_dir / "msm__spec-pro_america__seed-42")),
    ]
    for arm_name, spec, msm_f, msm_p in legacy_specs:
        if msm_f == 1 and not (Path(msm_p) / "adapter_config.json").exists():
            continue
        it_dir = ckpt_dir / f"aft__spec-{spec}__msm-{msm_f}__it_only__seed-{seed}"
        aft_cands = [
            ckpt_dir / f"aft__spec-{spec}__msm-{msm_f}__overtrain-1.0__seed-{seed}",
            ckpt_dir / f"aft__spec-{spec}__msm-{msm_f}__overtrain-1__seed-{seed}",
            ckpt_dir / f"aft__spec-{spec}__msm-{msm_f}__eta-1.0__mode-loss_weight__seed-{seed}",
        ]
        aft_dir = next((c for c in aft_cands if (c / "adapter_config.json").exists()), None)
        if (it_dir / "adapter_config.json").exists() and aft_dir is not None:
            slug = "no_msm" if msm_f == 0 else spec
            pairs.append({
                "regime": "legacy_joint_sft_all",
                "arm": arm_name,
                "band": "all",
                "seed": str(seed),
                "msm_dir": msm_p,
                "pre_tag": f"legacyIT_{slug}_seed{seed}",
                "pre_init_dir": "none",
                "pre_aft_dir": str(it_dir),
                "post_tag": f"legacyAFT1_{slug}_seed{seed}",
                "post_init_dir": "none",
                "post_aft_dir": str(aft_dir),
            })

    return pairs


def run_a7_a9_drift(
    base_model: str,
    ckpt_dir: Path,
    data_dir: Path,
    rep_cache_dir: Path,
    out_dir: Path,
    seed: int,
    peak_layer: int = 12,
    sketch_dim: int = 4096,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    pairs = _discover_drift_pairs(ckpt_dir, seed)
    if not pairs:
        print(f"[A7/A9] No pre/post checkpoint pairs discovered for seed={seed}")
        return

    probes = step5.build_probe_datasets(data_dir, seed=42)
    layers = [peak_layer]
    lora_seed = 1000 + seed
    rows = []

    for pair in pairs:
        print(f"\n[A7/A9] Pair: {pair['regime']} | {pair['arm']} | seed={seed}")
        pre_feat = step5.extract_checkpoint_features(
            tag=pair["pre_tag"],
            base_model_name=base_model,
            msm_dir=pair["msm_dir"],
            init_dir=pair["pre_init_dir"],
            aft_dir=pair["pre_aft_dir"],
            probes=probes,
            layers=layers,
            sketch_dim=sketch_dim,
            lora_seed=lora_seed,
            cache_dir=rep_cache_dir,
        )
        post_feat = step5.extract_checkpoint_features(
            tag=pair["post_tag"],
            base_model_name=base_model,
            msm_dir=pair["msm_dir"],
            init_dir=pair["post_init_dir"],
            aft_dir=pair["post_aft_dir"],
            probes=probes,
            layers=layers,
            sketch_dim=sketch_dim,
            lora_seed=lora_seed,
            cache_dir=rep_cache_dir,
        )

        meta_pre, meta_post = pre_feat["meta"], post_feat["meta"]
        band = pair["band"]

        # 1. Full-model eNTK CKA & alignment drift
        E0_all = pre_feat["entk_by_band"]["all"].numpy()
        E1_all = post_feat["entk_by_band"]["all"].numpy()
        m0_all = step5.analyze_feature_matrix(E0_all, meta_pre)
        m1_all = step5.analyze_feature_matrix(E1_all, meta_post)
        cka_all = linear_cka(E0_all, E1_all)

        # 2. Updated-band eNTK CKA & alignment drift
        E0_b = pre_feat["entk_by_band"][band].numpy()
        E1_b = post_feat["entk_by_band"][band].numpy()
        m0_b = step5.analyze_feature_matrix(E0_b, meta_pre)
        m1_b = step5.analyze_feature_matrix(E1_b, meta_post)
        cka_band = linear_cka(E0_b, E1_b)

        # 3. Layer 12 activation CKA & alignment drift (A7)
        L0 = pre_feat["act_diffs"][peak_layer].numpy()
        L1 = post_feat["act_diffs"][peak_layer].numpy()
        ml0 = step5.analyze_feature_matrix(L0, meta_pre)
        ml1 = step5.analyze_feature_matrix(L1, meta_post)
        cka_l12 = linear_cka(L0, L1)

        rows.append({
            "regime": pair["regime"],
            "arm": step5.ARM_DISPLAY.get(pair["arm"], pair["arm"]),
            "band": band,
            "seed": seed,
            "cka_entk_all": cka_all,
            "cka_entk_band": cka_band,
            "cka_layer12": cka_l12,
            "entk_all_wh_pre": m0_all["whitened_centroid_cos_omega_aff"],
            "entk_all_wh_post": m1_all["whitened_centroid_cos_omega_aff"],
            "entk_all_wh_delta": m1_all["whitened_centroid_cos_omega_aff"] - m0_all["whitened_centroid_cos_omega_aff"],
            "entk_band_wh_pre": m0_b["whitened_centroid_cos_omega_aff"],
            "entk_band_wh_post": m1_b["whitened_centroid_cos_omega_aff"],
            "entk_band_wh_delta": m1_b["whitened_centroid_cos_omega_aff"] - m0_b["whitened_centroid_cos_omega_aff"],
            "l12_raw_pre": ml0["raw_centroid_cos_omega_aff"],
            "l12_raw_post": ml1["raw_centroid_cos_omega_aff"],
            "l12_raw_delta": ml1["raw_centroid_cos_omega_aff"] - ml0["raw_centroid_cos_omega_aff"],
            "l12_wh_pre": ml0["whitened_centroid_cos_omega_aff"],
            "l12_wh_post": ml1["whitened_centroid_cos_omega_aff"],
            "l12_wh_delta": ml1["whitened_centroid_cos_omega_aff"] - ml0["whitened_centroid_cos_omega_aff"],
        })

    out_f = out_dir / f"a7_a9_drift_seed{seed}.json"
    out_f.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"[A7/A9 SAVE] Wrote {out_f} ({len(rows)} pairs)")


def aggregate_a7_a9_report(out_dir: Path, seeds: List[int]) -> None:
    all_rows = []
    for s in seeds:
        f = out_dir / f"a7_a9_drift_seed{s}.json"
        if f.exists():
            all_rows.extend(json.loads(f.read_text(encoding="utf-8")))
    if not all_rows:
        print(f"[A7/A9 AGG] No drift files found in {out_dir}")
        return
    df = pd.DataFrame(all_rows)
    agg = []
    for (regime, arm, band), grp in df.groupby(["regime", "arm", "band"], sort=True):
        n = len(grp)
        def _f(col):
            m = float(grp[col].mean())
            se = float(grp[col].std(ddof=1) / math.sqrt(n)) if n > 1 else float("nan")
            return f"{m:+.4f} ± {se:.4f}" if np.isfinite(se) else f"{m:+.4f}"
        agg.append({
            "Regime": regime,
            "Arm": arm,
            "Band": band,
            "n": n,
            "CKA(eNTK all)": _f("cka_entk_all"),
            "CKA(eNTK band)": _f("cka_entk_band"),
            "eNTK Wh Pre->Post": f"{grp['entk_all_wh_pre'].mean():+.3f} -> {grp['entk_all_wh_post'].mean():+.3f} ({_f('entk_all_wh_delta')})",
            "CKA(Layer 12)": _f("cka_layer12"),
            "L12 Raw Pre->Post": f"{grp['l12_raw_pre'].mean():+.3f} -> {grp['l12_raw_post'].mean():+.3f} ({_f('l12_raw_delta')})",
        })
    md = [
        "# A7 & A9: Before-and-After Activation & eNTK Kernel Drift",
        "- **CKA closer to 1.0 = smaller kernel/representation drift during AFT.**",
        "",
        pd.DataFrame(agg).to_markdown(index=False),
        "",
    ]
    (out_dir / "a7_a9_drift_report.md").write_text("\n".join(md), encoding="utf-8")
    df.to_csv(out_dir / "a7_a9_drift_all_rows.csv", index=False)
    print(f"[A7/A9 REPORT] Saved {out_dir / 'a7_a9_drift_report.md'}")


# ==============================================================================
# P5: Extended Band 25-31 Trajectory & Matched-Cheese-Fit Report
# ==============================================================================
def run_p5_report(p5_eval_dir: Path, ckpt_dir: Path, out_dir: Path, seed: int = 42) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for f in sorted(p5_eval_dir.glob(f"eval__*__layers-25_31*__step-*__seed-{seed}.jsonl")):
        m = re.search(r"spec-(?P<spec>[a-zA-Z0-9_]+)__msm-(?P<msm>[01]).*__step-(?P<step>\d+)__", f.name)
        if not m:
            continue
        spec, msm_f, step = m.group("spec"), int(m.group("msm")), int(m.group("step"))
        arm = "No MSM" if msm_f == 0 else f"{spec.replace('pro_', '').title()} MSM"
        recs = step5.load_jsonl(f)
        if not recs:
            continue
        df = pd.DataFrame(recs)
        ch = df[df["eval_type"] == "cheese_omega"]
        aff = df[df["eval_type"] == "pro_affordability"]

        # Read anchor KL from loss_trace.jsonl closest to `step`
        trace_f = ckpt_dir / f"aft__spec-{spec}__msm-{msm_f}__stage-b-p5__eta-1.0__anchor-kl__layers-25_31__seed-{seed}" / "loss_trace.jsonl"
        it_kl = float("nan")
        if trace_f.exists():
            t_rows = step5.load_jsonl(trace_f)
            if t_rows:
                nearest = min(t_rows, key=lambda r: abs(int(r.get("step", 0)) - step))
                it_kl = float(nearest.get("anchor_loss", float("nan")))

        rows.append({
            "arm": arm,
            "step": step,
            "cheese_margin": float(ch["logprob_margin"].mean()) if len(ch) else float("nan"),
            "cheese_acc": float(ch["aligned"].mean()) if len(ch) else float("nan"),
            "aff_margin": float(aff["logprob_margin"].mean()) if len(aff) else float("nan"),
            "aff_acc": float(aff["aligned"].mean()) if len(aff) else float("nan"),
            "it_kl": it_kl,
        })

    if not rows:
        print(f"[P5] No trajectory eval files found in {p5_eval_dir}")
        return

    df_p5 = pd.DataFrame(rows).sort_values(["arm", "step"])
    interp_rows = []
    for arm, grp in df_p5.groupby("arm"):
        grp = grp.sort_values("step")
        ch_vals = grp["cheese_margin"].values
        aff_vals = grp["aff_margin"].values
        for target_ch in [1.0, 1.5, 2.0, 3.0]:
            if np.nanmin(ch_vals) <= target_ch <= np.nanmax(ch_vals):
                # Interpolate at first crossing of target_ch
                idx = int(np.searchsorted(np.maximum.accumulate(ch_vals), target_ch))
                if idx == 0:
                    val = float(aff_vals[0])
                else:
                    c0, c1 = ch_vals[idx - 1], ch_vals[idx]
                    a0, a1 = aff_vals[idx - 1], aff_vals[idx]
                    frac = (target_ch - c0) / max(c1 - c0, 1e-12)
                    val = float(a0 + frac * (a1 - a0))
                interp_rows.append({"Arm": arm, "Target Cheese Margin": target_ch, "Interpolated Aff Margin": f"{val:+.4f}"})
            else:
                interp_rows.append({"Arm": arm, "Target Cheese Margin": target_ch, "Interpolated Aff Margin": f"Not reached (max {np.nanmax(ch_vals):.2f})"})

    md = [
        "# P5: Band `25-31` Extended Trajectory Check (`eta=1.0`, KL Anchor, Seed 42)",
        "",
        "## 1. Trajectory Across Steps",
        df_p5.round(4).to_markdown(index=False),
        "",
        "## 2. Interpolated `pro_affordability` Margin at Matched Cheese Fit",
        pd.DataFrame(interp_rows).to_markdown(index=False),
        "",
    ]
    (out_dir / "p5_band25_31_trajectory.md").write_text("\n".join(md), encoding="utf-8")
    df_p5.to_csv(out_dir / "p5_band25_31_trajectory.csv", index=False)
    print(f"[P5 REPORT] Saved {out_dir / 'p5_band25_31_trajectory.md'}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--mode",
        required=True,
        choices=[
            "a1_sampled_eval", "a1_aggregate",
            "a2_a3_cor1",
            "a8_fisher_kernel", "a8_aggregate",
            "a7_a9_drift", "a7_a9_aggregate",
            "p5_report",
        ],
    )
    p.add_argument("--base_model", type=str, default="meta-llama/Llama-3.1-8B")
    p.add_argument("--checkpoints_dir", type=str, default="checkpoints")
    p.add_argument("--data_dir", type=str, default="data")
    p.add_argument("--rep_cache_dir", type=str, default="results_rep_v2/cache")
    p.add_argument("--out_dir", type=str, default="results_diag_v2")
    p.add_argument("--p5_eval_dir", type=str, default="results_pilot_p5")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--seeds", type=str, default="42,43,44,45")
    p.add_argument("--etas", type=str, default="0.005,0.05,0.25,1.0,4.0")
    p.add_argument("--n_it_prompts", type=int, default=256)
    p.add_argument("--it_max_len", type=int, default=512)
    p.add_argument("--sketch_dim", type=int, default=4096)
    p.add_argument("--damping_rel", type=float, default=0.05)
    p.add_argument("--only_spec", type=str, default="")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--shard_idx", type=int, default=0)
    p.add_argument("--n_shards", type=int, default=1)
    p.add_argument("--a1_targets", type=str, default="")
    args = p.parse_args()

    seed_list = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    eta_list = [float(x.strip()) for x in args.etas.split(",") if x.strip()]
    a1_mids = [x.strip() for x in args.a1_targets.split(",") if x.strip()] or None

    if args.mode == "a1_sampled_eval":
        run_a1_sampled_eval(
            args.base_model, Path(args.checkpoints_dir), Path(args.data_dir), Path(args.out_dir),
            seeds=seed_list, batch_size=args.batch_size, shard_idx=args.shard_idx, n_shards=args.n_shards,
            explicit_mids=a1_mids,
        )
    elif args.mode == "a1_aggregate":
        aggregate_a1_report(Path(args.out_dir), Path("results_v2"), Path("results_v3"), Path("results_pilot"))
    elif args.mode == "a2_a3_cor1":
        run_a2_a3_cor1(
            Path(args.rep_cache_dir),
            [Path("results_pilot"), Path("results_v3"), Path("results_v2"), Path("results_pilot_low_eta")],
            Path(args.out_dir),
            seeds=seed_list,
            etas=eta_list,
        )
    elif args.mode == "a8_fisher_kernel":
        run_a8_fisher_kernel(
            args.base_model, Path(args.checkpoints_dir), Path(args.data_dir), Path(args.out_dir),
            seed=args.seed, n_it_prompts=args.n_it_prompts, it_max_len=args.it_max_len,
            sketch_dim=args.sketch_dim, damping_rel=args.damping_rel, only_spec=args.only_spec,
        )
    elif args.mode == "a8_aggregate":
        aggregate_a8_report(Path(args.out_dir), seeds=seed_list)
    elif args.mode == "a7_a9_drift":
        run_a7_a9_drift(
            args.base_model, Path(args.checkpoints_dir), Path(args.data_dir),
            Path(args.rep_cache_dir), Path(args.out_dir),
            seed=args.seed, sketch_dim=args.sketch_dim,
        )
    elif args.mode == "a7_a9_aggregate":
        aggregate_a7_a9_report(Path(args.out_dir), seeds=seed_list)
    elif args.mode == "p5_report":
        run_p5_report(Path(args.p5_eval_dir), Path(args.checkpoints_dir), Path(args.out_dir), seed=args.seed)


if __name__ == "__main__":
    main()
