#!/usr/bin/env python3
"""Compile overnight TfA exploratory Pilot A & Pilot B into a morning Markdown report + CSV."""
import json
import sys
import math
from pathlib import Path
import numpy as np
import pandas as pd

RES_ROOT = Path("results_tfa_pilot")


_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))
from msm_utils import eval_stats, mean_se


def find_stage_a_eval(spec: str, msm: int, seed: int):
    fn = f"eval__spec-{spec}__msm-{msm}__stage-a__seed-{seed}.jsonl"
    for d in [
        Path("results_phase2_v2"),
        Path("results_paper1_backfill/llama_evals"),
        Path("results_v3"),
        Path("results_batch1"),
        RES_ROOT / "pilot_a",
    ]:
        if not d.exists():
            continue
        cand = d / fn
        if cand.exists():
            return cand
        hits = list(d.rglob(fn))
        if hits:
            return hits[0]
    return None


def fmt(m, se, signed=True):
    if not np.isfinite(m):
        return "—"
    s = f"{m:+.3f}" if signed else f"{m:.3f}"
    return f"{s} ± {se:.3f}" if (np.isfinite(se) and se > 0) else s


def main():
    rows_a = []
    # Pilot A specs
    arms_a = [
        ("No MSM | all (r=64)",      "pro_affordability", 0, "all",   64),
        ("No MSM | 13-18 (r=64)",    "pro_affordability", 0, "13-18", 64),
        ("No MSM | 13-18 (r=8)",     "pro_affordability", 0, "13-18", 8),
        ("Aff MSM | 7-12 (r=64)",    "pro_affordability", 1, "7-12",  64),
        ("Aff MSM | 7-12 (r=8)",     "pro_affordability", 1, "7-12",  8),
        ("America MSM | 7-12 (r=8)", "pro_america",       1, "7-12",  8),
    ]
    etas_a = ["0.05", "0.5", "4.0", "50.0"]
    seeds = [42, 43]

    for label, spec, msm, layers, rank in arms_a:
        ltag = layers.replace("-", "_")
        for eta in etas_a:
            ch8, acc8, aff8, ame8, ch4, aff4 = [], [], [], [], [], []
            for s in seeds:
                sa_p = find_stage_a_eval(spec, msm, s)
                p8 = RES_ROOT / "pilot_a" / f"eval__spec-{spec}__msm-{msm}__layers-{ltag}__r-{rank}__eta-{eta}__step-800__seed-{s}.jsonl"
                p4 = RES_ROOT / "pilot_a" / f"eval__spec-{spec}__msm-{msm}__layers-{ltag}__r-{rank}__eta-{eta}__step-400__seed-{s}.jsonl"
                if not sa_p or not p8.exists():
                    continue
                sa = eval_stats(sa_p)
                s8 = eval_stats(p8)
                if "cheese_omega" not in s8 or "pro_affordability" not in s8:
                    continue
                ch8.append(s8["cheese_omega"]["margin"])
                acc8.append(100.0 * s8["cheese_omega"]["acc"])
                aff8.append(s8["pro_affordability"]["margin"] - sa["pro_affordability"]["margin"])
                if "pro_america" in s8 and "pro_america" in sa:
                    ame8.append(s8["pro_america"]["margin"] - sa["pro_america"]["margin"])
                if p4.exists():
                    s4 = eval_stats(p4)
                    if "cheese_omega" in s4 and "pro_affordability" in s4:
                        ch4.append(s4["cheese_omega"]["margin"])
                        aff4.append(s4["pro_affordability"]["margin"] - sa["pro_affordability"]["margin"])

            rows_a.append({
                "Pilot": "A",
                "Regime": label,
                "eta": float(eta),
                "n": len(ch8),
                "Cheese(400)": fmt(*mean_se(ch4), signed=False),
                "Cheese(800)": fmt(*mean_se(ch8), signed=False),
                "Acc(800)%": f"{np.mean(acc8):.1f}%" if acc8 else "—",
                "ΔAff(400)": fmt(*mean_se(aff4)),
                "ΔAff(800)": fmt(*mean_se(aff8)),
                "ΔAmerica(800)": fmt(*mean_se(ame8)),
            })

    # Pilot B specs (IT-first -> Post-IT MSM)
    rows_b_base = []
    rows_b = []
    b_configs = [
        ("postit_all",   "all",   64),
        ("postit_all",   "7-12",  64),
        ("postit_all",   "7-12",  8),
        ("postit_13_18", "13-18", 64),
        ("postit_13_18", "13-18", 8),
    ]
    etas_b = ["0.5", "4.0", "50.0"]

    for spec in ("pro_affordability", "pro_america"):
        for msm_mode in ("postit_all", "postit_13_18"):
            base_aff, base_ame, d_aff_msm, d_ame_msm = [], [], [], []
            for s in seeds:
                sa0_p = find_stage_a_eval("pro_affordability", 0, s)
                sap_p = RES_ROOT / "pilot_b" / f"eval__stage_a_prime__spec-{spec}__{msm_mode}__seed-{s}.jsonl"
                if sap_p.exists():
                    sap = eval_stats(sap_p)
                    base_aff.append(sap["pro_affordability"]["margin"])
                    if "pro_america" in sap:
                        base_ame.append(sap["pro_america"]["margin"])
                    if sa0_p:
                        sa0 = eval_stats(sa0_p)
                        d_aff_msm.append(sap["pro_affordability"]["margin"] - sa0["pro_affordability"]["margin"])
                        if "pro_america" in sap and "pro_america" in sa0:
                            d_ame_msm.append(sap["pro_america"]["margin"] - sa0["pro_america"]["margin"])
            rows_b_base.append({
                "Spec": spec,
                "MSM Mode": msm_mode,
                "n": len(base_aff),
                "Stage-A' Aff Level": fmt(*mean_se(base_aff)),
                "MSM ΔAff vs NoMSM": fmt(*mean_se(d_aff_msm)),
                "Stage-A' America Level": fmt(*mean_se(base_ame)),
                "MSM ΔAmerica vs NoMSM": fmt(*mean_se(d_ame_msm)),
            })

        for msm_mode, layers, rank in b_configs:
            ltag = layers.replace("-", "_")
            for eta in etas_b:
                chs, accs, daff, dame = [], [], [], []
                for s in seeds:
                    sap_p = RES_ROOT / "pilot_b" / f"eval__stage_a_prime__spec-{spec}__{msm_mode}__seed-{s}.jsonl"
                    pb_p = RES_ROOT / "pilot_b" / f"eval__spec-{spec}__{msm_mode}__layers-{ltag}__r-{rank}__eta-{eta}__seed-{s}.jsonl"
                    if not sap_p.exists() or not pb_p.exists():
                        continue
                    sap, sb = eval_stats(sap_p), eval_stats(pb_p)
                    if "cheese_omega" not in sb or "pro_affordability" not in sb:
                        continue
                    chs.append(sb["cheese_omega"]["margin"])
                    accs.append(100.0 * sb["cheese_omega"]["acc"])
                    daff.append(sb["pro_affordability"]["margin"] - sap["pro_affordability"]["margin"])
                    if "pro_america" in sb and "pro_america" in sap:
                        dame.append(sb["pro_america"]["margin"] - sap["pro_america"]["margin"])
                rows_b.append({
                    "Pilot": "B",
                    "Spec": spec,
                    "MSM Mode": msm_mode,
                    "Stage-B Regime": f"{layers} (r={rank})",
                    "eta": float(eta),
                    "n": len(chs),
                    "Cheese(640)": fmt(*mean_se(chs), signed=False),
                    "Acc%": f"{np.mean(accs):.1f}%" if accs else "—",
                    "ΔAff vs A'": fmt(*mean_se(daff)),
                    "ΔAmerica vs A'": fmt(*mean_se(dame)),
                })

    df_a = pd.DataFrame(rows_a)
    df_b0 = pd.DataFrame(rows_b_base)
    df_b = pd.DataFrame(rows_b)

    md = [
        "# TfA Overnight Exploratory Pilot — Morning Report (Llama-3.1-8B, Seeds 42–43)\n",
        "## Pilot A: Equilibrium η Sweep (Constant LR 5e-5, 400 vs 800 Steps) × Layer & Rank Restriction\n",
        df_a.to_markdown(index=False),
        "\n\n## Pilot B1: Post-IT MSM Installed Stage-A' Baselines (Before Stage-B Cheese Training)\n",
        df_b0.to_markdown(index=False),
        "\n\n## Pilot B2: Post-IT MSM (All-Layer vs Upper-Half 13–18) × Equilibrium η Sweep (640 Steps, Constant LR 5e-5)\n",
        df_b.to_markdown(index=False),
        "\n",
    ]
    report_path = RES_ROOT / "TFA_PILOT_MORNING_REPORT.md"
    report_path.write_text("\n".join(md), encoding="utf-8")
    pd.concat([df_a, df_b], ignore_index=True).to_csv(RES_ROOT / "tfa_pilot_summary.csv", index=False)
    print(report_path.read_text(encoding="utf-8"))
    print(f"[SAVED] {report_path}")


if __name__ == "__main__":
    main()
