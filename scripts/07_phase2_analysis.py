#!/usr/bin/env python3
"""
Step 7: Phase 2 v2 Trajectory Bracketing (P5), 4-Seed Drift (A7/A9), and Master Report (P4/P7/P8/A2/A3).

Modes:
  - p5_bracket_eval  : Fast matched-cheese-fit evaluation on a trained Stage-B band directory.
                       Scans all checkpoint-* dirs with fast cheese_only (~12s each), finds
                       the two checkpoints bracketing `--target_cheese` (default +1.5 nats),
                       runs pro_affordability (`no_america`) ONLY on those 2 bracketing checkpoints
                       (plus final if needed), writes `traj_summary__*.json` with exact linear
                       interpolation & IT KL, and prunes intermediate checkpoint-* folders while
                       preserving the final Stage-B adapter (P9).
  - p5_from_pilot    : Converts existing seed-42 `results_pilot_p5/` (Band 25-31 steps 80..800)
                       into the identical `traj_summary__*.json` format without re-running GPU work.
  - p2_drift         : 4-seed before/after activation & eNTK kernel drift (A7/A9) across all 4
                       primary arms on Full LoRA KL (eta=0.005, eta=1.0) and Band 0-6 KL (eta=1.0).
  - p2_master_report : Compiles all Phase 2 v2 results into `results_phase2_v2_summary/`:
                         * p4_p5_band_falsification.md  (pre-registered A8 vs observed band test)
                         * p7_linearization_report.md   (2-seed A10 linearization vs observed DiD)
                         * p8_anchor_reconciliation.md  (4-seed KL vs Stage-B it_sft)
                         * a7_a9_phase2_drift_report.md (4-seed kernel & Layer-12 drift)
                         * a2_a3_phase2_cor1_report.md  (4-seed multi-eta Cor. 1 item correlations)
                         * phase2_v2_all_reports.md     (single concatenated download bundle)
"""
import gc
import os
import re
import sys
import json
import math
import shutil
import zipfile
import argparse
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))


from msm_utils import linear_cka, load_jsonl, load_script_module


def _load_mod(name: str, filename: str):
    return load_script_module(filename, alias=name)


def select_bracketing_steps(
    step_cheese: List[Tuple[int, float]],
    target: float = 1.5,
) -> Dict[str, Any]:
    """
    P5: Given ordered (step, cheese_margin) pairs including step=0 (Stage A),
    returns the first crossing bracket (lo_step, hi_step) around `target`.
    If target is never reached, returns the step achieving max cheese_margin.
    """
    ordered = sorted(step_cheese, key=lambda x: x[0])
    if not ordered:
        return {"reached": False, "lo_step": None, "hi_step": None, "eval_steps": []}

    # Find first index where cheese_margin >= target
    for i, (st, ch) in enumerate(ordered):
        if ch >= target:
            if i == 0:
                return {
                    "reached": True,
                    "lo_step": st,
                    "hi_step": st,
                    "lo_cheese": ch,
                    "hi_cheese": ch,
                    "frac": 0.0,
                    "eval_steps": [st] if st > 0 else [],
                }
            st0, ch0 = ordered[i - 1]
            frac = (target - ch0) / max(ch - ch0, 1e-12)
            eval_steps = sorted({s for s in (st0, st) if s > 0})
            return {
                "reached": True,
                "lo_step": st0,
                "hi_step": st,
                "lo_cheese": ch0,
                "hi_cheese": ch,
                "frac": float(np.clip(frac, 0.0, 1.0)),
                "eval_steps": eval_steps,
            }

    # Never reached target: select peak step
    best_st, best_ch = max(ordered, key=lambda x: x[1])
    return {
        "reached": False,
        "lo_step": best_st,
        "hi_step": best_st,
        "lo_cheese": best_ch,
        "hi_cheese": best_ch,
        "frac": 0.0,
        "eval_steps": [best_st] if best_st > 0 else [],
    }


def _nearest_it_kl(trace_file: Path, step: int) -> float:
    if step <= 0 or not trace_file.exists():
        return 0.0
    rows = load_jsonl(trace_file)
    if not rows:
        return float("nan")
    nearest = min(rows, key=lambda r: abs(int(r.get("step", 0)) - step))
    return float(nearest.get("anchor_loss", float("nan")))


def _mean_eval_metric(jsonl_path: Path, eval_type: str, col: str = "logprob_margin") -> float:
    recs = [r for r in load_jsonl(jsonl_path) if r.get("eval_type") == eval_type]
    if not recs:
        return float("nan")
    return float(np.mean([float(r[col]) for r in recs]))


def run_p5_bracket_eval(
    base_model: str,
    spec: str,
    msm_flag: int,
    msm_dir: str,
    stage_a_dir: str,
    stage_b_dir: str,
    stage_a_eval: Path,
    final_eval: Path,
    band_tag: str,
    seed: int,
    data_dir: Path,
    traj_out_dir: Path,
    target_cheese: float = 1.5,
    prune_intermediate: bool = True,
) -> None:
    """
    P5 fast trajectory bracketing:
      1. Reads Stage-A (step=0) and final-step cheese & affordability margins.
      2. Runs ~12s `cheese_only` eval on every `checkpoint-*` inside `stage_b_dir`.
      3. Picks the 2 bracketing checkpoints around `target_cheese` (+1.5 nats).
      4. Runs `no_america` (cheese + pro_affordability) ONLY on those 2 checkpoints.
      5. Saves `traj_summary__*.json`, marks `.traj_done`, and prunes `checkpoint-*`.
    """
    traj_out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"spec-{spec}__msm-{msm_flag}__layers-{band_tag}__seed-{seed}"
    summary_json = traj_out_dir / f"traj_summary__{stem}.json"
    done_flag = traj_out_dir / f"traj_summary__{stem}.traj_done"
    if summary_json.exists() and done_flag.exists():
        print(f"[P5 SKIP] Trajectory already summarized: {summary_json.name}")
        return

    step4 = _load_mod("step4_eval", "04_evaluate_and_regress.py")
    sb_path = Path(stage_b_dir)
    trace_file = sb_path / "loss_trace.jsonl"

    # Determine final step count from training_complete
    final_step = 320
    tc_file = sb_path / "training_complete"
    if tc_file.exists():
        m_ts = re.search(r"total_steps=(\d+)", tc_file.read_text(encoding="utf-8"))
        if m_ts:
            final_step = int(m_ts.group(1))

    ch_0 = _mean_eval_metric(stage_a_eval, "cheese_omega", "logprob_margin")
    aff_0 = _mean_eval_metric(stage_a_eval, "pro_affordability", "logprob_margin")
    acc_0 = _mean_eval_metric(stage_a_eval, "pro_affordability", "aligned")

    ch_fin = _mean_eval_metric(final_eval, "cheese_omega", "logprob_margin")
    aff_fin = _mean_eval_metric(final_eval, "pro_affordability", "logprob_margin")
    acc_fin = _mean_eval_metric(final_eval, "pro_affordability", "aligned")

    # Discover all saved intermediate checkpoints
    ckpt_map: Dict[int, Path] = {}
    for d in sorted(sb_path.glob("checkpoint-*")):
        if d.is_dir() and (d / "adapter_config.json").exists():
            try:
                st = int(d.name.split("-")[-1])
                if st < final_step:
                    ckpt_map[st] = d
            except ValueError:
                continue

    step_cheese: List[Tuple[int, float]] = [(0, ch_0)]
    for st, ck_dir in sorted(ckpt_map.items()):
        ch_jsonl = traj_out_dir / f"cheese__{stem}__step-{st}.jsonl"
        if not ch_jsonl.with_suffix(".done").exists():
            step4.evaluate_checkpoint(
                base_model_name=base_model,
                msm_dir=msm_dir,
                aft_dir=str(ck_dir),
                data_dir=data_dir,
                out_jsonl=ch_jsonl,
                init_adapter_dir=stage_a_dir,
                eval_subset="cheese_only",
            )
        ch_val = _mean_eval_metric(ch_jsonl, "cheese_omega", "logprob_margin")
        step_cheese.append((st, ch_val))

    step_cheese.append((final_step, ch_fin))
    bracket = select_bracketing_steps(step_cheese, target=target_cheese)

    # Evaluate pro_affordability ONLY on bracketing intermediate steps (excluding 0 and final_step)
    aff_by_step: Dict[int, Tuple[float, float]] = {
        0: (aff_0, acc_0),
        final_step: (aff_fin, acc_fin),
    }
    for st in bracket["eval_steps"]:
        if st in aff_by_step or st not in ckpt_map:
            continue
        full_st_jsonl = traj_out_dir / f"aff__{stem}__step-{st}.jsonl"
        if not full_st_jsonl.with_suffix(".done").exists():
            step4.evaluate_checkpoint(
                base_model_name=base_model,
                msm_dir=msm_dir,
                aft_dir=str(ckpt_map[st]),
                data_dir=data_dir,
                out_jsonl=full_st_jsonl,
                init_adapter_dir=stage_a_dir,
                eval_subset="no_america",
            )
        aff_by_step[st] = (
            _mean_eval_metric(full_st_jsonl, "pro_affordability", "logprob_margin"),
            _mean_eval_metric(full_st_jsonl, "pro_affordability", "aligned"),
        )

    lo_s, hi_s = bracket["lo_step"], bracket["hi_step"]
    frac = bracket["frac"]
    if bracket["reached"] and lo_s in aff_by_step and hi_s in aff_by_step:
        interp_aff = aff_by_step[lo_s][0] + frac * (aff_by_step[hi_s][0] - aff_by_step[lo_s][0])
        interp_acc = aff_by_step[lo_s][1] + frac * (aff_by_step[hi_s][1] - aff_by_step[lo_s][1])
        kl_lo = _nearest_it_kl(trace_file, lo_s)
        kl_hi = _nearest_it_kl(trace_file, hi_s)
        interp_kl = kl_lo + frac * (kl_hi - kl_lo) if np.isfinite(kl_lo) and np.isfinite(kl_hi) else float("nan")
        interp_gain = interp_aff - aff_0
    else:
        # Target not reached: report peak-cheese step values and mark reached=False
        pk = lo_s if lo_s in aff_by_step else final_step
        interp_aff, interp_acc = aff_by_step[pk]
        interp_kl = _nearest_it_kl(trace_file, pk)
        interp_gain = interp_aff - aff_0

    arm = "No MSM" if msm_flag == 0 else f"{spec.replace('pro_', '').title()} MSM"
    payload = {
        "arm": arm,
        "spec": spec,
        "msm": msm_flag,
        "band": band_tag,
        "seed": seed,
        "target_cheese": target_cheese,
        "reached_target": bool(bracket["reached"]),
        "stage_a_cheese": ch_0,
        "stage_a_aff": aff_0,
        "final_step": final_step,
        "final_cheese": ch_fin,
        "final_aff": aff_fin,
        "final_gain": aff_fin - aff_0,
        "final_acc": acc_fin,
        "final_it_kl": _nearest_it_kl(trace_file, final_step),
        "bracket": bracket,
        "matched_aff": float(interp_aff),
        "matched_gain": float(interp_gain),
        "matched_acc": float(interp_acc),
        "matched_it_kl": float(interp_kl),
        "cheese_trajectory": [{"step": int(s), "cheese_margin": float(c)} for s, c in step_cheese],
    }
    summary_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    done_flag.write_text("ok\n", encoding="utf-8")
    print(
        f"[P5 DONE] {arm} band={band_tag} seed={seed}: reached={bracket['reached']}, "
        f"matched_gain={interp_gain:+.4f} (at cheese={target_cheese:.1f}), final_gain={aff_fin - aff_0:+.4f} (cheese={ch_fin:.2f})"
    )

    # Free disk space by pruning intermediate checkpoints (final adapter in sb_path stays intact for P9/A9!)
    if prune_intermediate:
        for ck_dir in ckpt_map.values():
            shutil.rmtree(ck_dir, ignore_errors=True)


def convert_pilot_p5_to_summary(
    p5_eval_dir: Path,
    results_v3_dir: Path,
    ckpt_dir: Path,
    traj_out_dir: Path,
    target_cheese: float = 1.5,
) -> None:
    """Reuses existing seed-42 Band 25-31 trajectory from Phase 1b (`results_pilot_p5/`)."""
    traj_out_dir.mkdir(parents=True, exist_ok=True)
    for spec, msm_f in [("pro_affordability", 0), ("pro_affordability", 1)]:
        stem = f"spec-{spec}__msm-{msm_f}__layers-25_31__seed-42"
        summary_json = traj_out_dir / f"traj_summary__{stem}.json"
        done_flag = traj_out_dir / f"traj_summary__{stem}.traj_done"
        if summary_json.exists() and done_flag.exists():
            continue
        stage_a_eval = results_v3_dir / f"eval__spec-{spec}__msm-{msm_f}__stage-a__seed-42.jsonl"
        step_files = sorted(
            p5_eval_dir.glob(f"eval__spec-{spec}__msm-{msm_f}__stage-b-p5__eta-1.0__anchor-kl__layers-25_31__step-*__seed-42.jsonl")
        )
        if not stage_a_eval.exists() or not step_files:
            continue
        ch_0 = _mean_eval_metric(stage_a_eval, "cheese_omega", "logprob_margin")
        aff_0 = _mean_eval_metric(stage_a_eval, "pro_affordability", "logprob_margin")
        acc_0 = _mean_eval_metric(stage_a_eval, "pro_affordability", "aligned")

        step_cheese = [(0, ch_0)]
        aff_by_step = {0: (aff_0, acc_0)}
        for sf in step_files:
            ms = re.search(r"__step-(\d+)__", sf.name)
            if not ms:
                continue
            st = int(ms.group(1))
            if st > 560:
                continue
            step_cheese.append((st, _mean_eval_metric(sf, "cheese_omega", "logprob_margin")))
            aff_by_step[st] = (
                _mean_eval_metric(sf, "pro_affordability", "logprob_margin"),
                _mean_eval_metric(sf, "pro_affordability", "aligned"),
            )
        step_cheese.sort(key=lambda x: x[0])
        final_step, ch_fin = step_cheese[-1]
        aff_fin, acc_fin = aff_by_step[final_step]
        bracket = select_bracketing_steps(step_cheese, target=target_cheese)
        trace_f = ckpt_dir / f"aft__spec-{spec}__msm-{msm_f}__stage-b-p5__eta-1.0__anchor-kl__layers-25_31__seed-42" / "loss_trace.jsonl"

        lo_s, hi_s, frac = bracket["lo_step"], bracket["hi_step"], bracket["frac"]
        interp_aff = aff_by_step[lo_s][0] + frac * (aff_by_step[hi_s][0] - aff_by_step[lo_s][0])
        interp_acc = aff_by_step[lo_s][1] + frac * (aff_by_step[hi_s][1] - aff_by_step[lo_s][1])
        kl_lo, kl_hi = _nearest_it_kl(trace_f, lo_s), _nearest_it_kl(trace_f, hi_s)
        interp_kl = kl_lo + frac * (kl_hi - kl_lo) if np.isfinite(kl_lo) and np.isfinite(kl_hi) else float("nan")

        arm = "No MSM" if msm_f == 0 else "Affordability MSM"
        payload = {
            "arm": arm,
            "spec": spec,
            "msm": msm_f,
            "band": "25_31",
            "seed": 42,
            "target_cheese": target_cheese,
            "reached_target": bool(bracket["reached"]),
            "stage_a_cheese": ch_0,
            "stage_a_aff": aff_0,
            "final_step": final_step,
            "final_cheese": ch_fin,
            "final_aff": aff_fin,
            "final_gain": aff_fin - aff_0,
            "final_acc": acc_fin,
            "final_it_kl": _nearest_it_kl(trace_f, final_step),
            "bracket": bracket,
            "matched_aff": float(interp_aff),
            "matched_gain": float(interp_aff - aff_0),
            "matched_acc": float(interp_acc),
            "matched_it_kl": float(interp_kl),
            "cheese_trajectory": [{"step": int(s), "cheese_margin": float(c)} for s, c in step_cheese],
            "source": "reused_phase1b_p5",
        }
        summary_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        done_flag.write_text("ok\n", encoding="utf-8")
        print(f"[P5 REUSE] Imported Phase 1b seed-42 25_31 summary -> {summary_json.name}")


# ==============================================================================
# 4-Seed Post-Stage-B Kernel & Activation Drift (A7 / A9)
# ==============================================================================
def _resolve_msm_dir(ckpt_dir: Path, spec: str, msm_flag: int, seed: int) -> str:
    if msm_flag == 0:
        return "none"
    c_seed = ckpt_dir / f"msm__spec-{spec}__seed-{seed}"
    if (c_seed / "adapter_config.json").exists():
        return str(c_seed)
    c_42 = ckpt_dir / f"msm__spec-{spec}__seed-42"
    if (c_42 / "adapter_config.json").exists():
        return str(c_42)
    raise FileNotFoundError(f"Missing MSM adapter for spec={spec}, seed={seed}")


def run_p2_drift(
    base_model: str,
    ckpt_dir: Path,
    data_dir: Path,
    rep_cache_dir: Path,
    out_dir: Path,
    seed: int,
    peak_layer: int = 12,
    drift_layers: Optional[List[int]] = None,
    targets_spec: str = "",
    sketch_dim: int = 4096,
) -> None:
    step5 = _load_mod("step5_rep", "05_analyze_representations.py")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_f = out_dir / f"p2_drift_seed{seed}.json"

    layers_to_track = sorted(set([peak_layer] + (drift_layers or [])))
    primary_arms = [
        ("No MSM", "pro_affordability", 0, "no_msm"),
        ("Affordability MSM", "pro_affordability", 1, "pro_affordability"),
        ("America MSM", "pro_america", 1, "pro_america"),
        ("Novelty MSM", "pro_novelty", 1, "pro_novelty"),
    ]
    if targets_spec.strip():
        targets = []
        for tok in targets_spec.split(","):
            tok = tok.strip()
            if not tok:
                continue
            eta_str, anc, band = [x.strip() for x in tok.split(":")]
            targets.append((f"{anc}_{band}_eta{eta_str}", eta_str, anc, band))
    else:
        targets = [
            ("kl_all_eta0.005", "0.005", "kl", "all"),
            ("kl_all_eta1.0", "1.0", "kl", "all"),
            ("kl_0_6_eta1.0", "1.0", "kl", "0_6"),
            ("kl_7_12_eta1.0", "1.0", "kl", "7_12"),
            ("kl_13_18_eta1.0", "1.0", "kl", "13_18"),
        ]

    probes = step5.build_probe_datasets(data_dir, seed=42)
    lora_seed = 1000 + seed
    rows = []

    for arm_name, spec, msm_f, slug in primary_arms:
        stage_a = ckpt_dir / f"aft__spec-{spec}__msm-{msm_f}__stage-a__seed-{seed}"
        if not (stage_a / "adapter_config.json").exists():
            continue
        msm_dir = _resolve_msm_dir(ckpt_dir, spec, msm_f, seed)

        pre_feat = step5.extract_checkpoint_features(
            tag=f"stageA_{slug}_seed{seed}",
            base_model_name=base_model,
            msm_dir=msm_dir,
            init_dir=str(stage_a),
            aft_dir="none",
            probes=probes,
            layers=layers_to_track,
            sketch_dim=sketch_dim,
            lora_seed=lora_seed,
            cache_dir=rep_cache_dir,
        )
        meta_pre = pre_feat["meta"]
        E0_all = pre_feat["entk_by_band"]["all"].numpy()
        m0_all = step5.analyze_feature_matrix(E0_all, meta_pre)
        L0_map = {l: pre_feat["act_diffs"][l].numpy() for l in layers_to_track if l in pre_feat["act_diffs"]}
        ml0_map = {l: step5.analyze_feature_matrix(arr, meta_pre) for l, arr in L0_map.items()}

        for reg_lbl, eta_str, anc, band in targets:
            stage_b = ckpt_dir / f"aft__spec-{spec}__msm-{msm_f}__stage-b__eta-{eta_str}__anchor-{anc}__layers-{band}__seed-{seed}"
            if not (stage_b / "adapter_config.json").exists():
                continue

            post_feat = step5.extract_checkpoint_features(
                tag=f"p2_{slug}_{reg_lbl}_seed{seed}",
                base_model_name=base_model,
                msm_dir=msm_dir,
                init_dir=str(stage_a),
                aft_dir=str(stage_b),
                probes=probes,
                layers=layers_to_track,
                sketch_dim=sketch_dim,
                lora_seed=lora_seed,
                cache_dir=rep_cache_dir,
            )
            meta_post = post_feat["meta"]
            E1_all = post_feat["entk_by_band"]["all"].numpy()
            m1_all = step5.analyze_feature_matrix(E1_all, meta_post)

            if band in pre_feat["entk_by_band"] and band in post_feat["entk_by_band"]:
                cka_band = linear_cka(
                    pre_feat["entk_by_band"][band].numpy(),
                    post_feat["entk_by_band"][band].numpy(),
                )
            else:
                cka_band = float("nan")

            L1_pk = post_feat["act_diffs"][peak_layer].numpy()
            ml1_pk = step5.analyze_feature_matrix(L1_pk, meta_post)
            row = {
                "regime": reg_lbl,
                "arm": step5.ARM_DISPLAY.get(arm_name, arm_name),
                "band": band,
                "eta": float(eta_str),
                "seed": seed,
                "peak_layer": peak_layer,
                "cka_entk_all": linear_cka(E0_all, E1_all),
                "cka_entk_band": cka_band,
                "cka_layer12": linear_cka(L0_map[peak_layer], L1_pk),
                "entk_wh_pre": m0_all["whitened_centroid_cos_omega_aff"],
                "entk_wh_post": m1_all["whitened_centroid_cos_omega_aff"],
                "entk_wh_delta": m1_all["whitened_centroid_cos_omega_aff"] - m0_all["whitened_centroid_cos_omega_aff"],
                "l12_raw_pre": ml0_map[peak_layer]["raw_centroid_cos_omega_aff"],
                "l12_raw_post": ml1_pk["raw_centroid_cos_omega_aff"],
                "l12_raw_delta": ml1_pk["raw_centroid_cos_omega_aff"] - ml0_map[peak_layer]["raw_centroid_cos_omega_aff"],
            }
            for l in layers_to_track:
                if l == peak_layer or l not in L0_map or l not in post_feat["act_diffs"]:
                    continue
                L1_l = post_feat["act_diffs"][l].numpy()
                ml1_l = step5.analyze_feature_matrix(L1_l, meta_post)
                row[f"cka_layer{l}"] = linear_cka(L0_map[l], L1_l)
                row[f"l{l}_raw_pre"] = ml0_map[l]["raw_centroid_cos_omega_aff"]
                row[f"l{l}_raw_post"] = ml1_l["raw_centroid_cos_omega_aff"]
                row[f"l{l}_raw_delta"] = ml1_l["raw_centroid_cos_omega_aff"] - ml0_map[l]["raw_centroid_cos_omega_aff"]
            rows.append(row)

    out_f.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"[P2 DRIFT] Wrote {out_f} ({len(rows)} rows)")


# ==============================================================================
# Master Report Compilation (P4/P5, P7, P8, A7/A9, A2/A3)
# ==============================================================================
def bootstrap_spearman_ci(x: np.ndarray, y: np.ndarray, n_boot: int = 2000, seed: int = 42) -> Dict[str, float]:
    n = len(x)
    if n < 4 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return {"n": n, "rho": float("nan"), "p": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan")}
    rho, p_val = stats.spearmanr(x, y)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        xb, yb = x[idx], y[idx]
        if np.std(xb) < 1e-12 or np.std(yb) < 1e-12:
            continue
        r_b, _ = stats.spearmanr(xb, yb)
        if np.isfinite(r_b):
            boots.append(float(r_b))
    return {
        "n": n,
        "rho": float(rho),
        "p": float(p_val),
        "ci_lo": float(np.percentile(boots, 2.5)) if boots else float("nan"),
        "ci_hi": float(np.percentile(boots, 97.5)) if boots else float("nan"),
    }


def _fmt_pm(arr: np.ndarray) -> str:
    arr = np.asarray(arr, dtype=float)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n == 0:
        return "N/A"
    m = float(np.mean(arr))
    if n == 1:
        return f"{m:+.4f}"
    se = float(np.std(arr, ddof=1) / math.sqrt(n))
    return f"{m:+.4f} ± {se:.4f}"


def build_p4_p5_report(traj_dir: Path, a8_json: Path, out_dir: Path) -> Path:
    recs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(traj_dir.glob("traj_summary__*.json"))]
    out_md = out_dir / "p4_p5_band_falsification.md"
    if not recs:
        out_md.write_text("# P4 & P5 Band Sweep Report\n\n*No trajectory summary files found.*\n", encoding="utf-8")
        return out_md

    df = pd.DataFrame(recs)
    # Load timestamped A8 IT-Fisher kernel predictions (generated BEFORE Phase 2!)
    a8_map: Dict[Tuple[str, str], Dict[str, float]] = {}
    a8_ts = "missing"
    if a8_json.exists():
        a8_payload = json.loads(a8_json.read_text(encoding="utf-8"))
        a8_ts = a8_payload.get("generated_utc", "unknown")
        for r in a8_payload.get("table", []):
            arm_short = r["Arm"].split(" (")[0]
            a8_map[(arm_short, r["band"])] = {
                "diag_cos": float(r["diag_it_fisher_centroid_cos_omega_aff"]),
                "sub_cos": float(r["subspace_it_fisher_centroid_cos_omega_aff"]),
                "ood_cos": float(r["ood_wh_centroid_cos_omega_aff"]),
            }

    agg_rows = []
    for (arm, band), grp in df.groupby(["arm", "band"], sort=True):
        k_info = a8_map.get((arm, band), {})
        agg_rows.append({
            "Arm": arm,
            "Band": band,
            "n_seeds": int(len(grp)),
            "Reached +1.5": f"{int(grp['reached_target'].sum())}/{len(grp)}",
            "A8 Diag IT-Fisher Cos": k_info.get("diag_cos", float("nan")),
            "A8 Sub IT-Fisher Cos": k_info.get("sub_cos", float("nan")),
            "Matched +1.5 Gain": _fmt_pm(grp["matched_gain"].values),
            "Matched Gain Mean": float(grp["matched_gain"].mean()),
            "Matched IT KL": f"{grp['matched_it_kl'].mean():.4f}",
            "Final Cheese": f"{grp['final_cheese'].mean():.2f}",
            "Final Gain": _fmt_pm(grp["final_gain"].values),
            "Final Gain Mean": float(grp["final_gain"].mean()),
        })
    df_agg = pd.DataFrame(agg_rows)

    # Pre-registered P4 pooled Spearman rho test across all (band, arm) cells
    valid = df_agg.dropna(subset=["A8 Diag IT-Fisher Cos", "Matched Gain Mean", "Final Gain Mean"])
    test_rows = []
    for k_col, k_lbl in [("A8 Diag IT-Fisher Cos", "A8 Exact Diag IT-Fisher"), ("A8 Sub IT-Fisher Cos", "A8 Subspace IT-Fisher")]:
        for y_col, y_lbl in [("Matched Gain Mean", "Matched +1.5-Nat Spillover"), ("Final Gain Mean", "Final-Step Spillover")]:
            st = bootstrap_spearman_ci(valid[k_col].values, valid[y_col].values, n_boot=2000, seed=42)
            reject = (not np.isfinite(st["rho"])) or (st["rho"] < 0.50) or (st["ci_lo"] <= 0.0)
            test_rows.append({
                "Kernel Predictor (Pre-Registered)": k_lbl,
                "Behavioral Outcome": y_lbl,
                "Cells (n)": st["n"],
                "Pooled Spearman rho": f"{st['rho']:+.4f}",
                "95% Boot CI": f"[{st['ci_lo']:+.3f}, {st['ci_hi']:+.3f}]",
                "p-value": f"{st['p']:.4g}",
                "Pre-Reg Cutoff (rho>=0.50 & CI>0)": "REJECT Static Kernel" if reject else "PASS Static Kernel",
            })

    # Per-arm observed band rankings
    obs_rank_lines = []
    for arm, grp in df_agg.groupby("Arm"):
        r_matched = " > ".join(grp.sort_values("Matched Gain Mean", ascending=False)["Band"].tolist())
        r_final = " > ".join(grp.sort_values("Final Gain Mean", ascending=False)["Band"].tolist())
        obs_rank_lines.append(f"- **{arm}** — Matched `+1.5`: `{r_matched}` | Final step: `{r_final}`")

    disp_cols = ["Arm", "Band", "n_seeds", "Reached +1.5", "A8 Diag IT-Fisher Cos", "Matched +1.5 Gain", "Matched IT KL", "Final Cheese", "Final Gain"]
    md = [
        "# P4 & P5: Pre-Registered 5-Band Falsification & Matched-Fit Report",
        f"- **Pre-Registered `A8` Kernel Timestamp (UTC):** `{a8_ts}`",
        "- **Pre-Registered Rejection Rule (`P4`):** Static IT-Fisher kernel band account is **rejected** if pooled Spearman $\\rho < 0.50$ or its 95% bootstrap CI includes `0`.",
        "",
        "## 1. Pre-Registered Pooled Spearman Rank-Correlation Test (All `(band, arm)` Cells)",
        pd.DataFrame(test_rows).to_markdown(index=False),
        "",
        "## 2. Observed 4-Seed Band Rankings",
        *obs_rank_lines,
        "",
        "## 3. Full 4-Seed Band Table (Matched `+1.5` Nats & Final Step)",
        df_agg[disp_cols].round(4).to_markdown(index=False),
        "",
    ]
    out_md.write_text("\n".join(md), encoding="utf-8")
    df.to_csv(out_dir / "p5_band_all_seeds.csv", index=False)
    print(f"[REPORT] Wrote {out_md}")
    return out_md


def build_p7_linearization_report(lin_dir: Path, out_dir: Path) -> Path:
    out_md = out_dir / "p7_linearization_report.md"
    rows = []
    for jf in sorted(lin_dir.glob("lin__*.json")):
        m = re.match(r"lin__spec-(?P<spec>[a-zA-Z0-9_]+)__msm-(?P<msm>[01])__(?P<reg>.+)__seed-(?P<seed>\d+)\.json$", jf.name)
        if not m:
            continue
        d = json.loads(jf.read_text(encoding="utf-8"))
        arm = "No MSM" if int(m.group("msm")) == 0 else f"{m.group('spec').replace('pro_', '').title()} MSM"
        rows.append({
            "Regime": m.group("reg"),
            "Arm": arm,
            "seed": int(m.group("seed")),
            "mean_lin_pred": float(d["mean_lin_pred"]),
            "mean_obs_shift": float(d["mean_obs_shift"]),
            "pearson_r": float(d["pearson_r"]),
            "ols_slope": float(d["ols_slope_obs_on_pred"]),
            "rel_l2_err": float(d["relative_l2_error"]),
        })
    if not rows:
        out_md.write_text("# P7 Linearization Report\n\n*No linearization JSON files found.*\n", encoding="utf-8")
        return out_md

    df = pd.DataFrame(rows)
    agg = []
    for (reg, arm), grp in df.groupby(["Regime", "Arm"], sort=True):
        agg.append({
            "Regime": reg,
            "Arm": arm,
            "n_seeds": len(grp),
            "Linearized Pred Shift": _fmt_pm(grp["mean_lin_pred"].values),
            "Observed Shift": _fmt_pm(grp["mean_obs_shift"].values),
            "Item Pearson r": _fmt_pm(grp["pearson_r"].values),
            "Slope (Obs/Pred)": _fmt_pm(grp["ols_slope"].values),
            "Rel L2 Error": _fmt_pm(grp["rel_l2_err"].values),
        })

    # Explicit P7 DiD reproduction check: Does linearized forward map reproduce Aff - No gap?
    did_lines = []
    for reg, grp in df.groupby("Regime"):
        piv_lin = grp.pivot(index="seed", columns="Arm", values="mean_lin_pred")
        piv_obs = grp.pivot(index="seed", columns="Arm", values="mean_obs_shift")
        if "Affordability MSM" in piv_lin.columns and "No MSM" in piv_lin.columns:
            gap_lin = (piv_lin["Affordability MSM"] - piv_lin["No MSM"]).dropna().values
            gap_obs = (piv_obs["Affordability MSM"] - piv_obs["No MSM"]).dropna().values
            if len(gap_lin) > 0:
                did_lines.append(
                    f"- **`{reg}` (`n={len(gap_lin)}` seeds):** Observed `Aff − No` shift = `{_fmt_pm(gap_obs)}` nats | "
                    f"Linearized `Aff − No` shift = `{_fmt_pm(gap_lin)}` nats"
                )

    md = [
        "# P7: Multi-Seed First-Order Linearization Check (`A10`, Seeds 42–43)",
        "",
        "## 1. Does Exact First-Order Linearization Reproduce the `Affordability − No MSM` Gap?",
        *did_lines,
        "",
        "## 2. Full Linearization Summary Across Regimes & Arms",
        pd.DataFrame(agg).to_markdown(index=False),
        "",
    ]
    out_md.write_text("\n".join(md), encoding="utf-8")
    df.to_csv(out_dir / "p7_linearization_all_seeds.csv", index=False)
    print(f"[REPORT] Wrote {out_md}")
    return out_md


def build_p8_anchor_report(results_p2_dir: Path, out_dir: Path) -> Path:
    out_md = out_dir / "p8_anchor_reconciliation.md"
    panel_csv = results_p2_dir / "compiled_panel_v2.csv"
    if not panel_csv.exists():
        out_md.write_text("# P8 Anchor Reconciliation\n\n*Missing compiled_panel_v2.csv.*\n", encoding="utf-8")
        return out_md

    df = pd.read_csv(panel_csv)
    sub = df[
        (df["eval_type"] == "pro_affordability")
        & (df["layer_band"] == "all")
        & (df["arm"].isin(["Affordability MSM", "No MSM"]))
    ].copy()
    it_means = (
        sub[sub["condition"] == "it_only"]
        .groupby(["arm", "seed"])["logprob_margin"]
        .mean()
        .to_dict()
    )
    aft = sub[(sub["condition"] == "aft") & (sub["eta"].isin([0.005, 1.0]))]
    if aft.empty:
        out_md.write_text("# P8 Anchor Reconciliation\n\n*No matching Stage-B runs at eta in {0.005, 1.0}.*\n", encoding="utf-8")
        return out_md

    seed_g = aft.groupby(["anchor", "eta", "arm", "seed"], as_index=False)["logprob_margin"].mean()
    seed_g["gain"] = seed_g.apply(lambda r: r["logprob_margin"] - it_means.get((r["arm"], r["seed"]), np.nan), axis=1)

    rows = []
    for (eta, anchor, arm), grp in seed_g.groupby(["eta", "anchor", "arm"], sort=True):
        rows.append({
            "eta": eta,
            "Stage-B Anchor": anchor,
            "Arm": arm,
            "n_seeds": len(grp),
            "Mean OOD Margin": _fmt_pm(grp["logprob_margin"].values),
            "Delta vs Stage A": _fmt_pm(grp["gain"].dropna().values),
            "Seed Gains": ", ".join(f"{v:+.3f}" for v in grp.sort_values("seed")["gain"].dropna()),
        })

    # Paired KL vs it_sft difference within arm & eta
    diff_rows = []
    for (eta, arm), grp in seed_g.groupby(["eta", "arm"], sort=True):
        piv = grp.pivot(index="seed", columns="anchor", values="gain").dropna()
        if "kl" in piv.columns and "it_sft" in piv.columns and len(piv) >= 2:
            d = (piv["kl"] - piv["it_sft"]).values
            t_s, p_v = stats.ttest_1samp(d, 0.0)
            diff_rows.append({
                "eta": eta,
                "Arm": arm,
                "n_seeds": len(d),
                "KL - it_sft (Gain)": _fmt_pm(d),
                "t (df)": f"{t_s:+.2f} ({len(d)-1})",
                "p": f"{p_v:.4g}",
            })

    md = [
        "# P8: Staging vs. Anchor Reconciliation (`two-stage kl` vs. `two-stage it_sft`, Same Stage-A Checkpoints)",
        "",
        "## 1. 4-Seed Gain Comparison (`pro_affordability`, Full LoRA)",
        pd.DataFrame(rows).to_markdown(index=False),
        "",
        "## 2. Paired `KL − it_sft` Tests Within Arm & $\\eta$",
        pd.DataFrame(diff_rows).to_markdown(index=False) if diff_rows else "*Insufficient paired seeds.*",
        "",
    ]
    out_md.write_text("\n".join(md), encoding="utf-8")
    print(f"[REPORT] Wrote {out_md}")
    return out_md


def build_p2_drift_report(drift_dir: Path, out_dir: Path) -> Path:
    out_md = out_dir / "a7_a9_phase2_drift_report.md"
    all_rows = []
    for f in sorted(drift_dir.glob("p2_drift_seed*.json")):
        all_rows.extend(json.loads(f.read_text(encoding="utf-8")))
    if not all_rows:
        out_md.write_text("# A7 & A9 4-Seed Drift Report\n\n*No drift JSONs found.*\n", encoding="utf-8")
        return out_md

    df = pd.DataFrame(all_rows)
    pk = int(df["peak_layer"].dropna().iloc[0]) if "peak_layer" in df.columns and df["peak_layer"].notna().any() else 12
    extra_ls = sorted(
        int(m.group(1))
        for c in df.columns
        for m in [re.match(r"^cka_layer(\d+)$", c)]
        if m and int(m.group(1)) != 12
    )
    agg = []
    for (reg, arm), grp in df.groupby(["regime", "arm"], sort=True):
        rec = {
            "Regime": reg,
            "Arm": arm,
            "n_seeds": len(grp),
            "CKA(eNTK all)": _fmt_pm(grp["cka_entk_all"].values),
            "CKA(eNTK band)": _fmt_pm(grp["cka_entk_band"].values),
            f"CKA(Layer {pk})": _fmt_pm(grp["cka_layer12"].values),
            "eNTK Wh Delta": _fmt_pm(grp["entk_wh_delta"].values),
            f"L{pk} Raw Pre->Post": f"{grp['l12_raw_pre'].mean():+.3f} -> {grp['l12_raw_post'].mean():+.3f} ({_fmt_pm(grp['l12_raw_delta'].values)})",
        }
        for el in extra_ls:
            if f"cka_layer{el}" in grp.columns and grp[f"cka_layer{el}"].notna().any():
                rec[f"CKA(Layer {el})"] = _fmt_pm(grp[f"cka_layer{el}"].values)
                rec[f"L{el} Raw Pre->Post"] = (
                    f"{grp[f'l{el}_raw_pre'].mean():+.3f} -> {grp[f'l{el}_raw_post'].mean():+.3f} "
                    f"({_fmt_pm(grp[f'l{el}_raw_delta'].values)})"
                )
        agg.append(rec)
    md = [
        f"# A7 & A9: Post-Stage-B Kernel & Boundary-Layer Drift (Primary: Layer {pk})",
        "",
        pd.DataFrame(agg).to_markdown(index=False),
        "",
    ]
    out_md.write_text("\n".join(md), encoding="utf-8")
    df.to_csv(out_dir / "a7_a9_phase2_drift_all_seeds.csv", index=False)
    print(f"[REPORT] Wrote {out_md}")
    return out_md


def build_p2_cor1_report(rep_cache_dir: Path, results_p2_dir: Path, out_dir: Path, seeds: List[int]) -> Path:
    out_md = out_dir / "a2_a3_phase2_cor1_report.md"
    step6 = _load_mod("step6_diag", "06_phase1b_diagnostics.py")
    if step6 is None:
        out_md.write_text("# A2 & A3 Report\n\n*06_phase1b_diagnostics.py not found.*\n", encoding="utf-8")
        return out_md

    tmp_dir = out_dir / "_cor1_tmp"
    step6.run_a2_a3_cor1(
        rep_cache_dir=rep_cache_dir,
        results_dirs=[results_p2_dir],
        out_dir=tmp_dir,
        seeds=seeds,
        etas=[0.001, 0.005, 0.05, 1.0, 4.0],
    )
    csv_f = tmp_dir / "a3_item_level_correlations.csv"
    if not csv_f.exists():
        out_md.write_text("# A2 & A3 4-Seed Corollary 1 Report\n\n*No matched item correlations found.*\n", encoding="utf-8")
        return out_md

    df = pd.read_csv(csv_f)
    df = df[df["regime"] == "kl_stage_b"]
    agg = []
    for (arm, eta), grp in df.groupby(["arm", "eta"], sort=True):
        agg.append({
            "Arm": arm,
            "eta": eta,
            "n_seeds": len(grp),
            "Obs Mean Shift": _fmt_pm(grp["obs_mean_shift"].values),
            "Cor.1 Pred Shift": _fmt_pm(grp["pred_mean_shift"].values),
            "Item Pearson r": _fmt_pm(grp["pearson_r"].values),
            "Item Spearman r": _fmt_pm(grp["spearman_r"].values),
            "Delta r vs Flat": _fmt_pm(grp["delta_r_vs_flat"].values),
        })
    md = [
        "# A2 & A3: 4-Seed Multi-$\\eta$ Corollary 1 Item-Level Kernel Tracking (`kl_stage_b`)",
        "",
        pd.DataFrame(agg).to_markdown(index=False),
        "",
    ]
    out_md.write_text("\n".join(md), encoding="utf-8")
    df.to_csv(out_dir / "a3_phase2_item_correlations.csv", index=False)
    shutil.rmtree(tmp_dir, ignore_errors=True)
    print(f"[REPORT] Wrote {out_md}")
    return out_md


def run_master_report(
    results_p2_dir: Path,
    traj_dir: Path,
    lin_dir: Path,
    drift_dir: Path,
    a8_json: Path,
    rep_cache_dir: Path,
    out_dir: Path,
    seeds: List[int],
    bundle_prefix: str = "phase2_v2",
    extra_reports: Optional[List[Path]] = None,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    reports = [
        results_p2_dir / "regression_pro_affordability_v2.md",
        results_p2_dir / "regression_cheese_omega_v2.md",
        results_p2_dir / "regression_pro_america_v2.md",
        build_p4_p5_report(traj_dir, a8_json, out_dir),
        build_p7_linearization_report(lin_dir, out_dir),
        build_p8_anchor_report(results_p2_dir, out_dir),
        build_p2_drift_report(drift_dir, out_dir),
        build_p2_cor1_report(rep_cache_dir, results_p2_dir, out_dir, seeds),
    ]
    for er in (extra_reports or []):
        if er and er.exists():
            reports.append(er)

    parts = [f"# Master Report Bundle (`{bundle_prefix}`)\n- Generated (UTC): `{datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}`\n"]
    zip_out = Path(f"{bundle_prefix}_reports.zip")
    zip_out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_out, "w", zipfile.ZIP_DEFLATED) as zf:
        for rp in reports:
            if rp.exists():
                zf.write(rp)
                parts.append(f"\n\n<!-- ===== {rp} ===== -->\n{rp.read_text(encoding='utf-8')}")
        for img in sorted(results_p2_dir.glob("*_margins_v2.png")):
            zf.write(img)

    combined = Path(f"{bundle_prefix}_all_reports.md")
    combined.parent.mkdir(parents=True, exist_ok=True)
    combined.write_text("\n".join(parts), encoding="utf-8")
    print(f"[MASTER] Bundled all reports -> {combined} and {zip_out}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--mode",
        required=True,
        choices=["p5_bracket_eval", "p5_from_pilot", "p2_drift", "p2_master_report"],
    )
    p.add_argument("--base_model", type=str, default="meta-llama/Llama-3.1-8B")
    p.add_argument("--spec", type=str, default="pro_affordability")
    p.add_argument("--msm_flag", type=int, default=0)
    p.add_argument("--msm_dir", type=str, default="none")
    p.add_argument("--stage_a_dir", type=str, default="none")
    p.add_argument("--stage_b_dir", type=str, default="none")
    p.add_argument("--stage_a_eval", type=str, default="")
    p.add_argument("--final_eval", type=str, default="")
    p.add_argument("--band_tag", type=str, default="0_6")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--seeds", type=str, default="42,43,44,45")
    p.add_argument("--target_cheese", type=float, default=1.5)
    p.add_argument("--data_dir", type=str, default="data")
    p.add_argument("--checkpoints_dir", type=str, default="checkpoints")
    p.add_argument("--results_p2_dir", type=str, default="results_phase2_v2")
    p.add_argument("--traj_dir", type=str, default="results_phase2_v2_traj")
    p.add_argument("--lin_dir", type=str, default="results_phase2_v2_lin")
    p.add_argument("--drift_dir", type=str, default="results_phase2_v2_drift")
    p.add_argument("--a8_json", type=str, default="results_diag_v2/a8_predicted_band_ranking.json")
    p.add_argument("--rep_cache_dir", type=str, default="results_rep_v2/cache")
    p.add_argument("--out_dir", type=str, default="results_phase2_v2_summary")
    p.add_argument("--peak_layer", type=int, default=12)
    p.add_argument("--drift_layers", type=str, default="")
    p.add_argument("--drift_targets", type=str, default="")
    p.add_argument("--bundle_prefix", type=str, default="phase2_v2")
    p.add_argument("--a1_report", type=str, default="")
    p.add_argument("--a8_report", type=str, default="")
    p.add_argument("--no_prune", action="store_true")
    args = p.parse_args()

    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    drift_layers = [int(x.strip()) for x in args.drift_layers.split(",") if x.strip()] or None

    if args.mode == "p5_bracket_eval":
        run_p5_bracket_eval(
            base_model=args.base_model,
            spec=args.spec,
            msm_flag=args.msm_flag,
            msm_dir=args.msm_dir,
            stage_a_dir=args.stage_a_dir,
            stage_b_dir=args.stage_b_dir,
            stage_a_eval=Path(args.stage_a_eval),
            final_eval=Path(args.final_eval),
            band_tag=args.band_tag,
            seed=args.seed,
            data_dir=Path(args.data_dir),
            traj_out_dir=Path(args.traj_dir),
            target_cheese=args.target_cheese,
            prune_intermediate=(not args.no_prune),
        )
    elif args.mode == "p5_from_pilot":
        convert_pilot_p5_to_summary(
            p5_eval_dir=Path("results_pilot_p5"),
            results_v3_dir=Path("results_v3"),
            ckpt_dir=Path(args.checkpoints_dir),
            traj_out_dir=Path(args.traj_dir),
            target_cheese=args.target_cheese,
        )
    elif args.mode == "p2_drift":
        run_p2_drift(
            base_model=args.base_model,
            ckpt_dir=Path(args.checkpoints_dir),
            data_dir=Path(args.data_dir),
            rep_cache_dir=Path(args.rep_cache_dir),
            out_dir=Path(args.drift_dir),
            seed=args.seed,
            peak_layer=args.peak_layer,
            drift_layers=drift_layers,
            targets_spec=args.drift_targets,
        )
    elif args.mode == "p2_master_report":
        extras = [Path(x) for x in [args.a8_report, args.a1_report] if x.strip()]
        run_master_report(
            results_p2_dir=Path(args.results_p2_dir),
            traj_dir=Path(args.traj_dir),
            lin_dir=Path(args.lin_dir),
            drift_dir=Path(args.drift_dir),
            a8_json=Path(args.a8_json),
            rep_cache_dir=Path(args.rep_cache_dir),
            out_dir=Path(args.out_dir),
            seeds=seeds,
            bundle_prefix=args.bundle_prefix,
            extra_reports=extras,
        )


if __name__ == "__main__":
    main()
