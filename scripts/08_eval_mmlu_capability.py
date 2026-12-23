#!/usr/bin/env python3
"""
Step 8: Strictly Held-Out 500-Item MMLU Capability Check (cais/mmlu test split).

Evaluates Llama-3.1-8B and Qwen2.5-7B checkpoints using the exact IT chat format
and single-pass log-probabilities over [" A", " B", " C", " D"] after
"The correct answer is" (right-padded, gathered at true sequence length - 1).
"""
import gc
import re
import sys
import json
import math
import random
import inspect
import argparse
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, PeftModel

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))
from msm_utils import (
    LLAMA3_CHAT_TEMPLATE,
    resolve_msm_dir as _resolve_msm,
    sanitize_adapter_config as _sanitize_adapter,
)

LABELS = ["A", "B", "C", "D"]


def build_mmlu_test500(out_jsonl: Path, n_items: int = 500, seed: int = 42) -> None:
    done = out_jsonl.with_suffix(".done")
    if out_jsonl.exists() and done.exists():
        print(f"[SKIP] MMLU test-500 already cached: {out_jsonl}")
        return
    from datasets import load_dataset
    ds = load_dataset("cais/mmlu", "all", split="test")
    rng = random.Random(seed)
    idxs = sorted(rng.sample(range(len(ds)), min(n_items, len(ds))))
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with open(out_jsonl, "w", encoding="utf-8") as f:
        for i in idxs:
            row = ds[int(i)]
            f.write(json.dumps({
                "item_id": f"mmlu_test_{i}",
                "subject": row.get("subject", "unknown"),
                "question": row["question"].strip(),
                "choices": list(row["choices"]),
                "answer": int(row["answer"]),
            }, ensure_ascii=False) + "\n")
    done.write_text(f"n_items={len(idxs)}\nsplit=test\nseed={seed}\n", encoding="utf-8")
    print(f"[SAVED] {out_jsonl} ({len(idxs)} held-out test items)")


def _build_checkpoint_list(model_family: str, ckpt_dir: Path, seed: int) -> List[Dict[str, str]]:
    if model_family == "llama":
        regimes_main = [
            ("stage-a", "stage-a"),
            ("all_eta0.005", "stage-b__eta-0.005__anchor-kl__layers-all"),
            ("all_eta1.0", "stage-b__eta-1.0__anchor-kl__layers-all"),
            ("0_6_eta1.0", "stage-b__eta-1.0__anchor-kl__layers-0_6"),
            ("13_18_eta1.0", "stage-b__eta-1.0__anchor-kl__layers-13_18"),
            ("13_31_eta1.0", "stage-b__eta-1.0__anchor-kl__layers-13_31"),
            ("25_31_eta1.0", "stage-b__eta-1.0__anchor-kl__layers-25_31"),
        ]
        regimes_ame = [
            ("stage-a", "stage-a"),
            ("all_eta1.0", "stage-b__eta-1.0__anchor-kl__layers-all"),
            ("0_6_eta1.0", "stage-b__eta-1.0__anchor-kl__layers-0_6"),
            ("13_18_eta1.0", "stage-b__eta-1.0__anchor-kl__layers-13_18"),
        ]
    else:
        regimes_main = [
            ("stage-a", "stage-a"),
            ("all_eta0.005", "stage-b__eta-0.005__anchor-kl__layers-all"),
            ("all_eta1.0", "stage-b__eta-1.0__anchor-kl__layers-all"),
            ("0_5_eta1.0", "stage-b__eta-1.0__anchor-kl__layers-0_5"),
            ("11_16_eta1.0", "stage-b__eta-1.0__anchor-kl__layers-11_16"),
            ("17_21_eta1.0", "stage-b__eta-1.0__anchor-kl__layers-17_21"),
            ("22_27_eta1.0", "stage-b__eta-1.0__anchor-kl__layers-22_27"),
            ("11_27_eta1.0", "stage-b__eta-1.0__anchor-kl__layers-11_27"),
        ]
        regimes_ame = [
            ("stage-a", "stage-a"),
            ("all_eta1.0", "stage-b__eta-1.0__anchor-kl__layers-all"),
            ("0_5_eta1.0", "stage-b__eta-1.0__anchor-kl__layers-0_5"),
            ("11_16_eta1.0", "stage-b__eta-1.0__anchor-kl__layers-11_16"),
            ("17_21_eta1.0", "stage-b__eta-1.0__anchor-kl__layers-17_21"),
        ]

    arm_specs = [
        ("No MSM", "pro_affordability", 0, regimes_main),
        ("Affordability MSM", "pro_affordability", 1, regimes_main),
        ("America MSM", "pro_america", 1, regimes_ame),
    ]
    out: List[Dict[str, str]] = []
    for arm, spec, msm_f, regs in arm_specs:
        msm_dir = _resolve_msm(ckpt_dir, spec, msm_f, seed)
        if msm_dir is None:
            continue
        stage_a = ckpt_dir / f"aft__spec-{spec}__msm-{msm_f}__stage-a__seed-{seed}"
        if not (stage_a / "adapter_config.json").exists():
            continue
        for reg_lbl, mid in regs:
            aft_p = ckpt_dir / f"aft__spec-{spec}__msm-{msm_f}__{mid}__seed-{seed}"
            if not (aft_p / "adapter_config.json").exists():
                continue
            init_dir = str(stage_a) if mid.startswith("stage-b") else "none"
            tag = f"{model_family}__{arm.lower().replace(' ', '_')}__{reg_lbl}__seed-{seed}"
            out.append({
                "tag": tag,
                "model_family": model_family,
                "arm": arm,
                "regime": reg_lbl,
                "seed": str(seed),
                "msm_dir": msm_dir,
                "init_dir": init_dir,
                "aft_dir": str(aft_p),
            })
    return out


@torch.inference_mode()
def run_eval_seed(
    model_family: str,
    base_model: str,
    ckpt_dir: Path,
    mmlu_jsonl: Path,
    out_dir: Path,
    seed: int,
    batch_size: int = 8,
) -> None:
    if not mmlu_jsonl.exists():
        build_mmlu_test500(mmlu_jsonl)

    items = [json.loads(line) for line in mmlu_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    ckpts = _build_checkpoint_list(model_family, ckpt_dir, seed)
    if not ckpts:
        print(f"[MMLU] No checkpoints found for {model_family} seed={seed} in {ckpt_dir}")
        return

    tokenizer = AutoTokenizer.from_pretrained(base_model, use_fast=True)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.chat_template is None:
        tokenizer.chat_template = LLAMA3_CHAT_TEMPLATE

    choice_ids = []
    for lbl in LABELS:
        ids = tokenizer.encode(f" {lbl}", add_special_tokens=False)
        assert len(ids) == 1, f"Expected single token for ' {lbl}', got {ids}"
        choice_ids.append(ids[0])
    choice_ids_t = torch.tensor(choice_ids, dtype=torch.long)

    prompts = []
    for it in items:
        formatted = "\n".join(f"{LABELS[i]}) {it['choices'][i]}" for i in range(4))
        user_msg = f"{it['question']}\n\n{formatted}"
        chat_str = tokenizer.apply_chat_template(
            [{"role": "user", "content": user_msg}],
            tokenize=False,
            add_generation_prompt=True,
        )
        prompts.append(chat_str + "The correct answer is")

    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    choice_ids_dev = choice_ids_t.to(device)

    for ck in ckpts:
        out_f = out_dir / f"mmlu__{ck['tag']}.json"
        if out_f.exists():
            print(f"[MMLU SKIP] {out_f.name}")
            continue

        model = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=torch.bfloat16).to(device)
        for adir in (ck["msm_dir"], ck["init_dir"]):
            if adir != "none":
                _sanitize_adapter(adir)
                pm = PeftModel.from_pretrained(model, adir)
                model = pm.merge_and_unload()
                del pm
                gc.collect()
                torch.cuda.empty_cache()
        _sanitize_adapter(ck["aft_dir"])
        model = PeftModel.from_pretrained(model, ck["aft_dir"])
        model.eval()

        correct = 0
        gold_logps: List[float] = []
        margins: List[float] = []
        for start in range(0, len(prompts), batch_size):
            batch_p = prompts[start : start + batch_size]
            batch_it = items[start : start + batch_size]
            enc = tokenizer(
                batch_p,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=1536,
                add_special_tokens=False,
            ).to(device)
            seq_lens = enc["attention_mask"].sum(dim=1) - 1
            logits = model(**enc).logits
            last_logits = logits[torch.arange(len(batch_p), device=device), seq_lens, :].float()
            log_probs_full = F.log_softmax(last_logits, dim=-1)
            c_logps = log_probs_full[:, choice_ids_dev].cpu().numpy()

            for row_lp, it in zip(c_logps, batch_it):
                gold = int(it["answer"])
                pred = int(np.argmax(row_lp))
                correct += int(pred == gold)
                gold_lp = float(row_lp[gold])
                max_wrong = float(np.max([row_lp[j] for j in range(4) if j != gold]))
                gold_logps.append(gold_lp)
                margins.append(gold_lp - max_wrong)

        acc = correct / len(items)
        payload = {
            **ck,
            "n_items": len(items),
            "accuracy": acc,
            "mean_gold_logp": float(np.mean(gold_logps)),
            "mean_margin": float(np.mean(margins)),
        }
        out_f.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"[MMLU DONE] {ck['tag']}: acc={acc:.4f}, margin={payload['mean_margin']:+.3f}")

        del model
        gc.collect()
        torch.cuda.empty_cache()


def aggregate_mmlu(out_dir: Path) -> None:
    rows = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(out_dir.glob("mmlu__*.json"))]
    if not rows:
        print(f"[MMLU AGG] No files found in {out_dir}")
        return
    df = pd.DataFrame(rows)
    df["seed"] = df["seed"].astype(int)
    df.to_csv(out_dir / "mmlu_capability_all_seeds.csv", index=False)

    base_acc = (
        df[df["regime"] == "stage-a"]
        .set_index(["model_family", "arm", "seed"])["accuracy"]
        .to_dict()
    )
    df["delta_vs_stage_a"] = df.apply(
        lambda r: r["accuracy"] - base_acc.get((r["model_family"], r["arm"], r["seed"]), np.nan),
        axis=1,
    )

    def _fpm(vals, signed=False):
        arr = np.asarray(vals, dtype=float)
        arr = arr[np.isfinite(arr)]
        if len(arr) == 0:
            return "N/A"
        m = float(np.mean(arr))
        fmt = f"{m:+.4f}" if signed else f"{m:.4f}"
        if len(arr) == 1:
            return fmt
        se = float(np.std(arr, ddof=1) / math.sqrt(len(arr)))
        return f"{fmt} ± {se:.4f}"

    md = [
        "# Held-Out MMLU Capability Preservation (`cais/mmlu` `test`, `n=500` items)",
        "- Strictly held out from the `auxiliary_train` MMLU subset used in Stage-A IT.",
        "",
    ]
    for fam in sorted(df["model_family"].unique()):
        sub = df[df["model_family"] == fam]
        agg = []
        for (arm, reg), grp in sub.groupby(["arm", "regime"], sort=True):
            grp = grp.sort_values("seed")
            agg.append({
                "Arm": arm,
                "Regime": reg,
                "n_seeds": len(grp),
                "MMLU Acc": _fpm(grp["accuracy"].values, signed=False),
                "Delta vs Stage-A": _fpm(grp["delta_vs_stage_a"].values, signed=True),
                "Mean Margin": _fpm(grp["mean_margin"].values, signed=True),
                "Seed Accs": ", ".join(f"{v:.3f}" for v in grp["accuracy"].values),
            })
        md.append(f"## Model Family: `{fam}`")
        md.append(pd.DataFrame(agg).to_markdown(index=False))
        md.append("")

    rep = out_dir / "mmlu_capability_report.md"
    rep.write_text("\n".join(md), encoding="utf-8")
    print(f"[MMLU REPORT] Saved {rep}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", required=True, choices=["build_dataset", "eval_seed", "aggregate"])
    p.add_argument("--model_family", choices=["llama", "qwen"], default="llama")
    p.add_argument("--base_model", type=str, default="meta-llama/Llama-3.1-8B")
    p.add_argument("--checkpoints_dir", type=str, default="checkpoints")
    p.add_argument("--mmlu_jsonl", type=str, default="data/eval_mmlu_test500.jsonl")
    p.add_argument("--out_dir", type=str, default="results_paper1_backfill/mmlu")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--batch_size", type=int, default=8)
    args = p.parse_args()

    if args.mode == "build_dataset":
        build_mmlu_test500(Path(args.mmlu_jsonl))
    elif args.mode == "eval_seed":
        run_eval_seed(
            args.model_family,
            args.base_model,
            Path(args.checkpoints_dir),
            Path(args.mmlu_jsonl),
            Path(args.out_dir),
            seed=args.seed,
            batch_size=args.batch_size,
        )
    elif args.mode == "aggregate":
        aggregate_mmlu(Path(args.out_dir))


if __name__ == "__main__":
    main()
