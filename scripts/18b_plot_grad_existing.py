#!/usr/bin/env python3
"""
Step 18b (Zero-Retraining): Aggregate Eq. 3 gradient alignment across existing saved
checkpoints and render:
  1. fig_grad_align_ladder.{png,pdf}: All-layer intensity/duration ladder (Stage A -> 60s -> eta 0.005..4.0 -> 800s)
  2. fig_grad_align_regimes.{png,pdf}: Cross-regime comparison (All layers vs Early, Lower/Upper 320 & 960, Union, Sequential)
"""
import json
import sys
import math
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BLUE, ORANGE = "#257de0", "#f47230"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5,
    "axes.titlesize": 9.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.labelsize": 8.5, "axes.labelcolor": INK2, "axes.edgecolor": AXIS,
    "axes.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.7,
    "axes.axisbelow": True, "xtick.color": INK2, "ytick.color": INK2,
    "legend.frameon": False, "legend.fontsize": 8, "lines.linewidth": 1.8,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 220, "text.color": INK,
})


_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))
from msm_utils import mean_se_n as mean_se


def main():
    root = Path("results_batch2/grad_existing")
    files = sorted(root.glob("grad_existing__*.json"))
    if not files:
        raise FileNotFoundError(f"No grad_existing__*.json files in {root}")

    rows: List[Dict] = []
    for f in files:
        d = json.loads(f.read_text(encoding="utf-8"))
        fam = d["model_family"]
        msm = int(d["msm_flag"])
        arm = d["arm"]
        seed = int(d["seed"])
        s0 = d["checkpoints"].get("stage_a", {})
        ch0 = s0.get("probe_margins", {}).get("omega_matched", float("nan"))
        aff0 = s0.get("probe_margins", {}).get("theta_aff", float("nan"))
        ame0 = s0.get("probe_margins", {}).get("theta_ame", float("nan"))

        for key, c_d in d["checkpoints"].items():
            pm = c_d.get("probe_margins", {})
            ch = pm.get("omega_matched", float("nan"))
            aff = pm.get("theta_aff", float("nan"))
            ame = pm.get("theta_ame", float("nan"))
            for band, b_d in c_d["bands"].items():
                rows.append({
                    "model_family": fam,
                    "msm_flag": msm,
                    "arm": arm,
                    "seed": seed,
                    "ckpt_key": key,
                    "group": c_d.get("group", ""),
                    "band": band,
                    "cheese_margin": ch,
                    "cheese_shift": ch - ch0,
                    "aff_margin": aff,
                    "aff_shift": aff - aff0,
                    "ame_shift": ame - ame0,
                    "diag_cos_aff": b_d["diag_it_fisher_centroid_cos_omega_aff"],
                    "sub_cos_aff": b_d["subspace_it_fisher_centroid_cos_omega_aff"],
                    "eucl_cos_aff": b_d["raw_eucl_centroid_cos_omega_aff"],
                    "diag_probe_acc_aff": b_d["diag_it_fisher_probe_acc_aff"],
                    "diag_cos_ame": b_d["diag_it_fisher_centroid_cos_omega_ame"],
                    "pre_omega_norm": b_d.get("pre_omega_centroid_norm", float("nan")),
                    "pre_aff_norm": b_d.get("pre_aff_centroid_norm", float("nan")),
                    "band_fisher_mean": b_d.get("band_fisher_mean", float("nan")),
                })

    df = pd.DataFrame(rows)
    df.to_csv(root / "grad_existing_per_seed.csv", index=False)

    agg_rows = []
    for (fam, msm, arm, ckpt_key, band), g in df.groupby(["model_family", "msm_flag", "arm", "ckpt_key", "band"]):
        rec = {
            "model_family": fam, "msm_flag": msm, "arm": arm,
            "ckpt_key": ckpt_key, "band": band, "n_seeds": int(g["seed"].nunique()),
        }
        for col in ("cheese_margin", "aff_shift", "diag_cos_aff", "sub_cos_aff", "eucl_cos_aff", "diag_cos_ame"):
            m, se, _ = mean_se(g[col].values)
            rec[f"{col}_mean"] = m
            rec[f"{col}_se"] = se
        agg_rows.append(rec)

    df_agg = pd.DataFrame(agg_rows)
    df_agg.to_csv(root / "grad_existing_summary.csv", index=False)
    print(f"Wrote {root / 'grad_existing_summary.csv'} ({len(files)} JSONs)")

    order_all = [
        "stage_a", "all_lin60", "all_eta0.001", "all_eta0.005", "all_eta0.05",
        "all_eta1.0", "all_eta4.0", "all_constlr800",
        "early_320", "low_320", "low_960", "high_320", "high_960",
        "union_320", "freeze_below_320", "seq_high_to_low", "seq_low_to_high",
        "all_l2_5e-2", "all_l2_5e-1", "all_l2_2.0",
    ]
    for fam, b_low, b_high in [("llama", "7_12", "13_18"), ("qwen", "11_16", "17_21")]:
        print(f"\n=== {fam.upper()} (lower={b_low}, upper={b_high}) ===")
        print(f"  {'ckpt_key':18s} | {'arm':17s} | {'n':>2s} | {'cheese':>7s} | {'aff Δ':>7s} | {'all cos':>13s} | {'low cos':>13s} | {'high cos':>13s}")
        for key in order_all:
            for msm in (0, 1):
                s_all = df_agg[(df_agg["model_family"] == fam) & (df_agg["msm_flag"] == msm) & (df_agg["ckpt_key"] == key) & (df_agg["band"] == "all")]
                if s_all.empty:
                    continue
                r_all = s_all.iloc[0]
                r_lo = df_agg[(df_agg["model_family"] == fam) & (df_agg["msm_flag"] == msm) & (df_agg["ckpt_key"] == key) & (df_agg["band"] == b_low)].iloc[0]
                r_hi = df_agg[(df_agg["model_family"] == fam) & (df_agg["msm_flag"] == msm) & (df_agg["ckpt_key"] == key) & (df_agg["band"] == b_high)].iloc[0]
                print(
                    f"  {key:18s} | {r_all['arm']:17s} | {int(r_all['n_seeds']):2d} | "
                    f"{r_all['cheese_margin_mean']:+7.2f} | {r_all['aff_shift_mean']:+7.3f} | "
                    f"{r_all['diag_cos_aff_mean']:+.3f}±{r_all['diag_cos_aff_se']:.3f} | "
                    f"{r_lo['diag_cos_aff_mean']:+.3f}±{r_lo['diag_cos_aff_se']:.3f} | "
                    f"{r_hi['diag_cos_aff_mean']:+.3f}±{r_hi['diag_cos_aff_se']:.3f}"
                )

    # Figure 1: All-layer ladder
    ladder_keys = ["stage_a", "all_lin60", "all_eta0.005", "all_eta0.05", "all_eta1.0", "all_eta4.0", "all_constlr800"]
    ladder_lbls = ["Stage A\n(0s)", "Low-LR\n(60s)", "η=0.005\n(320s)", "η=0.05\n(320s)", "η=1.0\n(320s)", "η=4.0\n(320s)", "Const-LR\n(800s)"]

    fig, axs = plt.subplots(2, 3, figsize=(12.6, 6.4), constrained_layout=True)
    specs = [("llama", "Llama-3.1-8B", "7_12", "13_18"), ("qwen", "Qwen2.5-7B", "11_16", "17_21")]
    for r_idx, (fam, title_fam, b_low, b_high) in enumerate(specs):
        panels = [
            (0, b_low,  "diag_cos_aff", f"{title_fam}: lower half ({b_low.replace('_','-')}) alignment"),
            (1, b_high, "diag_cos_aff", f"{title_fam}: upper half ({b_high.replace('_','-')}) alignment"),
            (2, "all",  "aff_shift",    f"{title_fam}: OOD shift (probe subset)"),
        ]
        for c_idx, band, metric, title in panels:
            ax = axs[r_idx, c_idx]
            for msm, col, lbl in [(0, BLUE, "No MSM"), (1, ORANGE, "Affordability MSM")]:
                xs, ys, ses = [], [], []
                for idx_x, key in enumerate(ladder_keys):
                    s = df_agg[(df_agg["model_family"] == fam) & (df_agg["msm_flag"] == msm) & (df_agg["ckpt_key"] == key) & (df_agg["band"] == band)]
                    if not s.empty:
                        xs.append(idx_x)
                        ys.append(float(s.iloc[0][f"{metric}_mean"]))
                        ses.append(float(s.iloc[0][f"{metric}_se"]))
                if xs:
                    ax.errorbar(xs, ys, yerr=ses, color=col, marker="o", ms=5, capsize=2.5, label=lbl)
            ax.axhline(0.0, color=AXIS, lw=0.8, zorder=0)
            ax.set_xticks(range(len(ladder_keys)))
            ax.set_xticklabels(ladder_lbls, fontsize=7.5)
            ax.set_title(title, pad=6)
            ax.set_ylabel("Eq. 3 alignment score" if c_idx < 2 else "OOD shift from Stage A (nats)")

    handles, labels = axs[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=2, fontsize=8.5)
    for ext in ("png", "pdf"):
        fig.savefig(root / f"fig_grad_align_ladder.{ext}", bbox_inches="tight", pad_inches=0.08)
    print(f"Wrote {root / 'fig_grad_align_ladder.png'}")

    # Figure 2: Cross-regime bar comparison
    reg_keys = ["stage_a", "all_eta1.0", "early_320", "low_320", "low_960", "high_320", "high_960", "union_320", "seq_high_to_low"]
    reg_lbls = ["Stage A", "All\n320s", "Early\n320s", "Lower\n320s", "Lower\n960s", "Upper\n320s", "Upper\n960s", "Union\n320s", "Seq\nU→L"]
    fig2, axs2 = plt.subplots(2, 2, figsize=(12.2, 6.2), constrained_layout=True)
    for r_idx, (fam, title_fam, b_low, b_high) in enumerate(specs):
        for c_idx, (band, b_title) in enumerate([(b_low, f"lower ({b_low.replace('_','-')})"), (b_high, f"upper ({b_high.replace('_','-')})")]):
            ax = axs2[r_idx, c_idx]
            w = 0.36
            for msm, offset, col, lbl in [(0, -w / 2, BLUE, "No MSM"), (1, w / 2, ORANGE, "Affordability MSM")]:
                xs, ys, ses = [], [], []
                for idx_x, key in enumerate(reg_keys):
                    s = df_agg[(df_agg["model_family"] == fam) & (df_agg["msm_flag"] == msm) & (df_agg["ckpt_key"] == key) & (df_agg["band"] == band)]
                    if not s.empty:
                        xs.append(idx_x + offset)
                        ys.append(float(s.iloc[0]["diag_cos_aff_mean"]))
                        ses.append(float(s.iloc[0]["diag_cos_aff_se"]))
                if xs:
                    ax.bar(xs, ys, width=w, yerr=ses, color=col, capsize=2.2, error_kw={"lw": 0.9}, label=lbl)
            ax.axhline(0.0, color=AXIS, lw=0.8, zorder=0)
            ax.set_xticks(range(len(reg_keys)))
            ax.set_xticklabels(reg_lbls, fontsize=7.5)
            ax.set_title(f"{title_fam}: Eq. 3 alignment in {b_title}", pad=6)
            if c_idx == 0:
                ax.set_ylabel("Eq. 3 alignment score")

    handles2, labels2 = axs2[0, 0].get_legend_handles_labels()
    fig2.legend(handles2, labels2, loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=2, fontsize=8.5)
    for ext in ("png", "pdf"):
        fig2.savefig(root / f"fig_grad_align_regimes.{ext}", bbox_inches="tight", pad_inches=0.08)
    print(f"Wrote {root / 'fig_grad_align_regimes.png'}")


if __name__ == "__main__":
    main()
