"""Summarize America MSM joint-union runs (Llama 7-18, Qwen 11-21) using the Table G1 harness."""
import json
import sys
import math
from pathlib import Path
import numpy as np


_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))
from msm_utils import eval_stats, mean_se as _mean_se


def find_eval(fam: str, spec: str, msm: int, stage: str, seed: int):
    dirs = (
        [Path("results_phase2_v2"), Path("results_paper1_backfill/llama_evals"), Path("results_v3"), Path("results_batch1"), Path("results_batch2/overnight")]
        if fam == "llama" else
        [Path("results_qwen/evals"), Path("results_qwen/gate0/evals"), Path("results_batch1"), Path("results_batch2/overnight")]
    )
    fn1 = f"eval__spec-{spec}__msm-{msm}__{stage}__seed-{seed}.jsonl"
    fn2 = f"eval__{fam}__spec-{spec}__msm-{msm}__{stage.replace('stage-b__eta-1.0__anchor-kl__', '')}__seed-{seed}.jsonl"
    for d in dirs:
        if not d.exists():
            continue
        for fn in (fn1, fn2):
            if (d / fn).exists():
                return d / fn
            hits = list(d.rglob(fn))
            if hits:
                return hits[0]
    return None


def mean_se(vals):
    return _mean_se(vals, single_se=float("nan"))


def main():
    summary = {}
    for fam, tag, seeds in [("llama", "7_18", [42, 43, 44, 45]), ("qwen", "11_21", [42, 43, 44])]:
        chs, affs, ames, am_sa, am_sb = [], [], [], [], []
        per_seed = {}
        for s in seeds:
            pa = find_eval(fam, "pro_america", 1, "stage-a", s)
            pb = find_eval(fam, "pro_america", 1, f"stage-b__eta-1.0__anchor-kl__layers-{tag}", s)
            if not pa or not pb:
                print(f"[MISSING] fam={fam} seed={s} pa={pa} pb={pb}")
                continue
            sa, sb = eval_stats(pa), eval_stats(pb)
            ch = sb["cheese_omega"]["margin"]
            aff_d = sb["pro_affordability"]["margin"] - sa["pro_affordability"]["margin"]
            ame_d = sb["pro_america"]["margin"] - sa["pro_america"]["margin"]
            chs.append(ch); affs.append(aff_d); ames.append(ame_d)
            am_sa.append(sa["pro_america"]["margin"]); am_sb.append(sb["pro_america"]["margin"])
            per_seed[str(s)] = {
                "n_pro_america": sb["pro_america"]["n"],
                "cheese_margin": ch,
                "pro_affordability_shift": aff_d,
                "pro_america_stage_a": sa["pro_america"]["margin"],
                "pro_america_stage_b": sb["pro_america"]["margin"],
                "pro_america_shift": ame_d,
            }
        if ames:
            m_ame, se_ame = mean_se(ames)
            m_aff, se_aff = mean_se(affs)
            m_ch, se_ch = mean_se(chs)
            m_sa, _ = mean_se(am_sa)
            m_sb, _ = mean_se(am_sb)
            summary[fam] = {
                "layers": tag,
                "n_seeds": len(ames),
                "cheese_margin": [m_ch, se_ch],
                "pro_affordability_shift": [m_aff, se_aff],
                "pro_america_shift": [m_ame, se_ame],
                "pro_america_stage_a": m_sa,
                "pro_america_stage_b": m_sb,
                "per_seed": per_seed,
            }
            print(
                f"{fam:5s} America MSM {tag} (n={len(ames)}): "
                f"cheese={m_ch:.3f}±{se_ch:.3f} | "
                f"aff Δ={m_aff:+.4f}±{se_aff:.4f} | "
                f"pro_america Δ={m_ame:+.3f}±{se_ame:.3f} ({m_sa:+.2f} -> {m_sb:+.2f})"
            )

    out_json = Path("results_batch2/overnight/america_joint_summary.json")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote {out_json}")

    if "llama" in summary and "qwen" in summary:
        lm, lse = summary["llama"]["pro_america_shift"]
        qm, qse = summary["qwen"]["pro_america_shift"]
        print("\nPaste into fig_america_levels.py SHIFT:")
        print(f'  llama "Both halves\\ntogether": [(+0.042, .040), (+0.086, .137), ({lm:+.3f}, {lse:.3f})],')
        print(f'  qwen  "Both halves\\ntogether": [(-0.391, .084), (-0.466, .125), ({qm:+.3f}, {qse:.3f})],')


if __name__ == "__main__":
    main()
