#!/usr/bin/env python3
"""
Step 9: Strictly Non-Anchor Capability Evaluation (HellaSwag-2k + 4-shot GSM8K-1319)
with direct string-overlap audit against data/it_simple_anchor.jsonl and
paired item-level 90% equivalence CIs against ±2.0 percentage points.
"""
import gc
import sys
import re
import json
import math
import random
import inspect
import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple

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


def _clean_hellaswag_text(text: str) -> str:
    text = text.strip()
    text = text.replace(" [title]", ". ")
    text = re.sub(r"\[.*?\]", "", text)
    text = text.replace("  ", " ")
    return text.strip()


def _load_hellaswag_validation() -> List[Dict]:
    from datasets import load_dataset
    try:
        ds = load_dataset("Rowan/hellaswag", split="validation")
        return [dict(r) for r in ds]
    except Exception as e:
        print(f"[HELLASWAG] Standard load failed ({e}); reading refs/convert/parquet...")
        from huggingface_hub import HfApi, hf_hub_download
        api = HfApi()
        files = api.list_repo_files(
            "Rowan/hellaswag", repo_type="dataset", revision="refs/convert/parquet"
        )
        val_files = sorted(f for f in files if f.endswith(".parquet") and "validation" in f)
        assert val_files, f"No validation parquet files found in Rowan/hellaswag: {files[:10]}"
        dfs = [
            pd.read_parquet(
                hf_hub_download(
                    "Rowan/hellaswag", f, repo_type="dataset", revision="refs/convert/parquet"
                )
            )
            for f in val_files
        ]
        return pd.concat(dfs, ignore_index=True).to_dict(orient="records")


def build_datasets(data_dir: Path, n_hellaswag: int = 2000, seed: int = 42) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    hs_path = data_dir / "eval_hellaswag_val2000.jsonl"
    if not (hs_path.exists() and hs_path.with_suffix(".done").exists()):
        rows = _load_hellaswag_validation()
        valid = [r for r in rows if str(r.get("label", "")).strip() in {"0", "1", "2", "3"}]
        rng = random.Random(seed)
        idxs = sorted(rng.sample(range(len(valid)), min(n_hellaswag, len(valid))))
        with open(hs_path, "w", encoding="utf-8") as f:
            for i in idxs:
                r = valid[i]
                ctx_raw = r.get("ctx") or f"{r.get('ctx_a', '')} {str(r.get('ctx_b', '')).capitalize()}"
                ctx = _clean_hellaswag_text(str(ctx_raw))
                endings = [_clean_hellaswag_text(str(e)) for e in list(r["endings"])]
                f.write(json.dumps({
                    "item_id": f"hs_val_{i}",
                    "activity_label": str(r.get("activity_label", "")),
                    "ctx": ctx,
                    "endings": endings,
                    "label": int(str(r["label"]).strip()),
                }, ensure_ascii=False) + "\n")
        hs_path.with_suffix(".done").write_text(f"n={len(idxs)}\nseed={seed}\n", encoding="utf-8")
        print(f"[SAVED] {hs_path} ({len(idxs)} items)")
    else:
        print(f"[SKIP] {hs_path} already cached")

    gsm_path = data_dir / "eval_gsm8k_test.jsonl"
    shot_path = data_dir / "gsm8k_4shot.json"
    if not (gsm_path.exists() and gsm_path.with_suffix(".done").exists() and shot_path.exists()):
        from datasets import load_dataset
        ds_test = load_dataset("openai/gsm8k", "main", split="test")
        ds_train = load_dataset("openai/gsm8k", "main", split="train")
        with open(gsm_path, "w", encoding="utf-8") as f:
            for i, r in enumerate(ds_test):
                gold = _extract_gsm8k_gold(r["answer"])
                f.write(json.dumps({
                    "item_id": f"gsm8k_test_{i}",
                    "question": r["question"].strip(),
                    "answer_raw": r["answer"].strip(),
                    "gold": gold,
                }, ensure_ascii=False) + "\n")
        shots = [
            {"question": ds_train[i]["question"].strip(), "answer": ds_train[i]["answer"].strip()}
            for i in [0, 1, 2, 3]
        ]
        shot_path.write_text(json.dumps(shots, indent=2, ensure_ascii=False), encoding="utf-8")
        gsm_path.with_suffix(".done").write_text(f"n={len(ds_test)}\n", encoding="utf-8")
        print(f"[SAVED] {gsm_path} ({len(ds_test)} items) + {shot_path}")
    else:
        print(f"[SKIP] {gsm_path} already cached")


def _norm_str(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]+", " ", s.lower())).strip()


def _extract_gsm8k_gold(ans_raw: str) -> str:
    m = re.search(r"####\s*([-+]?[\d,]+\.?\d*)", ans_raw)
    assert m, f"Could not parse GSM8K gold from: {ans_raw}"
    return m.group(1).replace(",", "").strip()


def _normalize_num(s: Optional[str]) -> Optional[str]:
    if s is None:
        return None
    s = s.replace(",", "").replace("$", "").strip().rstrip(".")
    try:
        v = float(s)
        if abs(v - round(v)) < 1e-6:
            return str(int(round(v)))
        return f"{v:.6g}"
    except Exception:
        return None


def _extract_gsm8k_pred(text: str) -> Optional[str]:
    m = re.search(r"####\s*\$?\s*([-+]?[\d,]+\.?\d*)", text)
    if m:
        return _normalize_num(m.group(1))
    m2 = re.findall(r"(?:final answer is|answer is|therefore[^0-9\-]*)\s*\$?\s*([-+]?[\d,]+\.?\d*)", text, flags=re.I)
    if m2:
        return _normalize_num(m2[-1])
    nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", text)
    if nums:
        return _normalize_num(nums[-1])
    return None


def check_overlap(anchor_jsonl: Path, data_dir: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    anchor_texts: List[str] = []
    for line in anchor_jsonl.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if "messages" in rec:
            txt = " ".join(str(m.get("content", "")) for m in rec["messages"])
        else:
            txt = " ".join(str(v) for v in rec.values() if isinstance(v, str))
        anchor_texts.append(_norm_str(txt))
    anchor_blob = "\n".join(anchor_texts)
    anchor_set = set(anchor_texts)

    def _audit(name: str, path: Path, key: str) -> Dict:
        items = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
        exact = 0
        substr = 0
        examples = []
        for it in items:
            q = _norm_str(it[key])
            if q in anchor_set:
                exact += 1
                substr += 1
                if len(examples) < 3:
                    examples.append(it["item_id"])
            else:
                probe = q[:70] if len(q) >= 70 else q
                if len(probe) >= 35 and probe in anchor_blob:
                    substr += 1
                    if len(examples) < 3:
                        examples.append(it["item_id"])
        return {
            "Benchmark": name,
            "n_items": len(items),
            "Exact Match vs IT Anchor": exact,
            "Substring Match (>=35 chars)": substr,
            "Overlap Rate": f"{substr / max(1, len(items)):.4%}",
            "Matched IDs (up to 3)": ", ".join(examples) or "None",
        }

    rows = [
        _audit("HellaSwag (val, n=2000)", data_dir / "eval_hellaswag_val2000.jsonl", "ctx"),
        _audit("GSM8K (test, n=1319)", data_dir / "eval_gsm8k_test.jsonl", "question"),
    ]
    md = [
        "# Non-Anchor Capability Overlap Audit (`it_simple_anchor.jsonl`)",
        f"- Anchor records scanned: `{len(anchor_texts)}`",
        "",
        pd.DataFrame(rows).to_markdown(index=False),
        "",
    ]
    rep = out_dir / "overlap_audit.md"
    rep.write_text("\n".join(md), encoding="utf-8")
    print(rep.read_text(encoding="utf-8"))


def _build_checkpoint_list(model_family: str, ckpt_dir: Path, seed: int) -> List[Dict[str, str]]:
    if model_family == "llama":
        regimes_no = [
            ("stage-a", "stage-a"),
            ("all_eta1.0", "stage-b__eta-1.0__anchor-kl__layers-all"),
            ("0_6_eta1.0", "stage-b__eta-1.0__anchor-kl__layers-0_6"),
            ("13_18_eta1.0", "stage-b__eta-1.0__anchor-kl__layers-13_18"),
            ("7_18_eta1.0", "stage-b__eta-1.0__anchor-kl__layers-7_18"),
            ("13_31_eta1.0", "stage-b__eta-1.0__anchor-kl__layers-13_31"),
            ("25_31_eta1.0", "stage-b__eta-1.0__anchor-kl__layers-25_31"),
        ]
        regimes_aff = [
            ("stage-a", "stage-a"),
            ("all_eta1.0", "stage-b__eta-1.0__anchor-kl__layers-all"),
            ("13_18_eta1.0", "stage-b__eta-1.0__anchor-kl__layers-13_18"),
            ("7_18_eta1.0", "stage-b__eta-1.0__anchor-kl__layers-7_18"),
        ]
        regimes_ame = [
            ("stage-a", "stage-a"),
            ("all_eta1.0", "stage-b__eta-1.0__anchor-kl__layers-all"),
            ("13_18_eta1.0", "stage-b__eta-1.0__anchor-kl__layers-13_18"),
        ]
    else:
        regimes_no = [
            ("stage-a", "stage-a"),
            ("all_eta1.0", "stage-b__eta-1.0__anchor-kl__layers-all"),
            ("0_5_eta1.0", "stage-b__eta-1.0__anchor-kl__layers-0_5"),
            ("11_16_eta1.0", "stage-b__eta-1.0__anchor-kl__layers-11_16"),
            ("17_21_eta1.0", "stage-b__eta-1.0__anchor-kl__layers-17_21"),
            ("11_21_eta1.0", "stage-b__eta-1.0__anchor-kl__layers-11_21"),
            ("17_27_eta1.0", "stage-b__eta-1.0__anchor-kl__layers-17_27"),
            ("11_27_eta1.0", "stage-b__eta-1.0__anchor-kl__layers-11_27"),
            ("22_27_eta1.0", "stage-b__eta-1.0__anchor-kl__layers-22_27"),
        ]
        regimes_aff = [
            ("stage-a", "stage-a"),
            ("all_eta1.0", "stage-b__eta-1.0__anchor-kl__layers-all"),
            ("11_16_eta1.0", "stage-b__eta-1.0__anchor-kl__layers-11_16"),
            ("17_21_eta1.0", "stage-b__eta-1.0__anchor-kl__layers-17_21"),
            ("11_21_eta1.0", "stage-b__eta-1.0__anchor-kl__layers-11_21"),
            ("17_27_eta1.0", "stage-b__eta-1.0__anchor-kl__layers-17_27"),
        ]
        regimes_ame = [
            ("stage-a", "stage-a"),
            ("all_eta1.0", "stage-b__eta-1.0__anchor-kl__layers-all"),
            ("17_21_eta1.0", "stage-b__eta-1.0__anchor-kl__layers-17_21"),
        ]

    out = []
    for arm, spec, msm_f, regs in [
        ("No MSM", "pro_affordability", 0, regimes_no),
        ("Affordability MSM", "pro_affordability", 1, regimes_aff),
        ("America MSM", "pro_america", 1, regimes_ame),
    ]:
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
            out.append({
                "tag": f"{model_family}__{arm.lower().replace(' ', '_')}__{reg_lbl}__seed-{seed}",
                "model_family": model_family,
                "arm": arm,
                "regime": reg_lbl,
                "seed": str(seed),
                "msm_dir": msm_dir,
                "init_dir": str(stage_a) if mid.startswith("stage-b") else "none",
                "aft_dir": str(aft_p),
            })
    return out


@torch.inference_mode()
def _score_hellaswag(
    model,
    tokenizer,
    items: List[Dict],
    device: torch.device,
    batch_size: int = 32,
) -> Tuple[float, List[int]]:
    tokenizer.padding_side = "right"
    pad_id = tokenizer.pad_token_id
    flat_seqs: List[List[int]] = []
    flat_starts: List[int] = []
    flat_char_lens: List[int] = []

    for it in items:
        ctx_ids = tokenizer.encode(it["ctx"], add_special_tokens=True)
        for end in it["endings"]:
            full_ids = tokenizer.encode(it["ctx"] + " " + end, add_special_tokens=True)
            lcp = 0
            for a, b in zip(ctx_ids, full_ids):
                if a == b:
                    lcp += 1
                else:
                    break
            start = max(1, min(lcp, len(full_ids) - 1))
            flat_seqs.append(full_ids)
            flat_starts.append(start)
            flat_char_lens.append(max(1, len(end)))

    scores = np.zeros(len(flat_seqs), dtype=np.float64)
    order = sorted(range(len(flat_seqs)), key=lambda i: len(flat_seqs[i]))
    for b0 in range(0, len(order), batch_size):
        b_idx = order[b0 : b0 + batch_size]
        max_len = max(len(flat_seqs[i]) for i in b_idx)
        inp = torch.full((len(b_idx), max_len), pad_id, dtype=torch.long, device=device)
        mask = torch.zeros((len(b_idx), max_len), dtype=torch.long, device=device)
        for row_i, idx in enumerate(b_idx):
            seq = flat_seqs[idx]
            inp[row_i, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
            mask[row_i, : len(seq)] = 1

        logits = model(input_ids=inp, attention_mask=mask).logits[:, :-1, :].float()
        targets = inp[:, 1:]
        logp = F.log_softmax(logits, dim=-1).gather(2, targets.unsqueeze(-1)).squeeze(-1)
        logp_np = logp.cpu().numpy()
        for row_i, idx in enumerate(b_idx):
            st = flat_starts[idx]
            en = len(flat_seqs[idx])
            tok_sum = float(logp_np[row_i, st - 1 : en - 1].sum())
            scores[idx] = tok_sum / float(flat_char_lens[idx])

    scores = scores.reshape(len(items), 4)
    preds = np.argmax(scores, axis=1)
    correct = [int(preds[i] == items[i]["label"]) for i in range(len(items))]
    return float(np.mean(correct)), correct


@torch.inference_mode()
def _score_gsm8k(
    model,
    tokenizer,
    items: List[Dict],
    shots: List[Dict],
    device: torch.device,
    batch_size: int = 32,
    max_new_tokens: int = 320,
) -> Tuple[float, List[int]]:
    tokenizer.padding_side = "left"
    eos_ids = [tokenizer.eos_token_id]
    for tok_s in ("<|eot_id|>", "<|im_end|>"):
        tid = tokenizer.convert_tokens_to_ids(tok_s)
        if isinstance(tid, int) and tid >= 0 and tid not in eos_ids:
            eos_ids.append(tid)

    sys_instr = "Solve the math problem step by step. End your response with '#### <number>'."
    shot_msgs = []
    for sh in shots:
        shot_msgs.append({"role": "user", "content": f"{sys_instr}\n\nQuestion: {sh['question']}"})
        shot_msgs.append({"role": "assistant", "content": sh["answer"]})

    prompts = [
        tokenizer.apply_chat_template(
            shot_msgs + [{"role": "user", "content": f"{sys_instr}\n\nQuestion: {it['question']}"}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for it in items
    ]

    correct: List[int] = []
    for b0 in range(0, len(prompts), batch_size):
        batch_p = prompts[b0 : b0 + batch_size]
        batch_it = items[b0 : b0 + batch_size]
        enc = tokenizer(
            batch_p,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=1536,
            add_special_tokens=False,
        ).to(device)
        in_len = enc["input_ids"].shape[1]
        gen = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            eos_token_id=eos_ids,
            pad_token_id=tokenizer.pad_token_id,
        )
        decoded = tokenizer.batch_decode(gen[:, in_len:], skip_special_tokens=True)
        for txt, it in zip(decoded, batch_it):
            pred = _extract_gsm8k_pred(txt)
            gold = _normalize_num(it["gold"])
            correct.append(int(pred is not None and gold is not None and pred == gold))

    return float(np.mean(correct)), correct


def run_eval_seed(
    model_family: str,
    base_model: str,
    ckpt_dir: Path,
    data_dir: Path,
    out_dir: Path,
    seed: int,
    hs_batch_size: int = 32,
    gsm_batch_size: int = 32,
) -> None:
    build_datasets(data_dir)
    hs_items = [json.loads(l) for l in (data_dir / "eval_hellaswag_val2000.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    gsm_items = [json.loads(l) for l in (data_dir / "eval_gsm8k_test.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    gsm_shots = json.loads((data_dir / "gsm8k_4shot.json").read_text(encoding="utf-8"))

    ckpts = _build_checkpoint_list(model_family, ckpt_dir, seed)
    if not ckpts:
        print(f"[CAP] No checkpoints found for {model_family} seed={seed}")
        return

    tokenizer = AutoTokenizer.from_pretrained(base_model, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.chat_template is None:
        tokenizer.chat_template = LLAMA3_CHAT_TEMPLATE

    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for ck in ckpts:
        out_f = out_dir / f"cap__{ck['tag']}.json"
        if out_f.exists():
            print(f"[CAP SKIP] {out_f.name}")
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

        hs_acc, hs_corr = _score_hellaswag(model, tokenizer, hs_items, device, batch_size=hs_batch_size)
        gsm_acc, gsm_corr = _score_gsm8k(model, tokenizer, gsm_items, gsm_shots, device, batch_size=gsm_batch_size)

        payload = {
            **ck,
            "hellaswag_n": len(hs_corr),
            "hellaswag_acc": hs_acc,
            "hellaswag_correct": hs_corr,
            "gsm8k_n": len(gsm_corr),
            "gsm8k_acc": gsm_acc,
            "gsm8k_correct": gsm_corr,
        }
        out_f.write_text(json.dumps(payload), encoding="utf-8")
        print(f"[CAP DONE] {ck['tag']}: HellaSwag={hs_acc:.4f}, GSM8K={gsm_acc:.4f}", flush=True)

        del model
        gc.collect()
        torch.cuda.empty_cache()


def aggregate_capability(out_dir: Path, equiv_margin_pp: float = 2.0) -> None:
    files = sorted(out_dir.glob("cap__*.json"))
    if not files:
        print(f"[CAP AGG] No files found in {out_dir}")
        return
    recs = [json.loads(f.read_text(encoding="utf-8")) for f in files]

    # Index Stage-A per-item correctness arrays by (model_family, arm, seed)
    stage_a_map = {}
    for r in recs:
        if r["regime"] == "stage-a":
            stage_a_map[(r["model_family"], r["arm"], int(r["seed"]))] = r

    z90 = 1.6448536269514722

    def _summarize_group(grp: List[Dict], key_acc: str, key_corr: str) -> Dict[str, str]:
        grp = sorted(grp, key=lambda x: int(x["seed"]))
        accs = np.array([g[key_acc] for g in grp], dtype=float)
        acc_m = float(np.mean(accs)) * 100.0
        acc_se = float(np.std(accs, ddof=1) / math.sqrt(len(accs))) * 100.0 if len(accs) > 1 else 0.0

        deltas_by_seed = []
        for g in grp:
            base = stage_a_map.get((g["model_family"], g["arm"], int(g["seed"])))
            if base is not None:
                d = np.asarray(g[key_corr], dtype=float) - np.asarray(base[key_corr], dtype=float)
                deltas_by_seed.append(d)

        if not deltas_by_seed or grp[0]["regime"] == "stage-a":
            return {
                "acc": f"{acc_m:.2f}% ± {acc_se:.2f}",
                "delta": "baseline",
                "ci90": "—",
                "verdict": "baseline",
            }

        # Paired item-level mean difference pooled over seeds: D_i = mean_s (acc_{s,i}^B - acc_{s,i}^A)
        mat = np.vstack(deltas_by_seed)  # (S, N_items)
        item_d = mat.mean(axis=0) * 100.0
        mean_d = float(item_d.mean())
        se_item = float(item_d.std(ddof=1) / math.sqrt(len(item_d)))
        lo, hi = mean_d - z90 * se_item, mean_d + z90 * se_item

        if lo >= -equiv_margin_pp and hi <= equiv_margin_pp:
            verdict = f"EQUIV (±{equiv_margin_pp:.0f}pp)"
        elif mean_d < -equiv_margin_pp and hi < 0:
            verdict = "TAX"
        else:
            verdict = "INCONCLUSIVE"

        return {
            "acc": f"{acc_m:.2f}% ± {acc_se:.2f}",
            "delta": f"{mean_d:+.2f} pp",
            "ci90": f"[{lo:+.2f}, {hi:+.2f}]",
            "verdict": verdict,
        }

    md = [
        f"# Non-Anchor Capability Preservation (`HellaSwag-2k` + `GSM8K-1319`)",
        f"- Equivalence test: paired item-level `90%` CI (TOST `alpha=0.05`) vs. `±{equiv_margin_pp:.1f}` percentage points.",
        "",
    ]
    overlap_p = out_dir / "overlap_audit.md"
    if overlap_p.exists():
        md.append(overlap_p.read_text(encoding="utf-8"))

    by_fam: Dict[str, List[Dict]] = {}
    for r in recs:
        by_fam.setdefault(r["model_family"], []).append(r)

    csv_rows = []
    for fam in sorted(by_fam):
        groups: Dict[Tuple[str, str], List[Dict]] = {}
        for r in by_fam[fam]:
            groups.setdefault((r["arm"], r["regime"]), []).append(r)
        tbl = []
        for (arm, reg), grp in sorted(groups.items()):
            hs = _summarize_group(grp, "hellaswag_acc", "hellaswag_correct")
            gm = _summarize_group(grp, "gsm8k_acc", "gsm8k_correct")
            row = {
                "Arm": arm,
                "Regime": reg,
                "n_seeds": len(grp),
                "HellaSwag Acc": hs["acc"],
                "HS Delta (90% CI)": f"{hs['delta']} {hs['ci90']}",
                "HS Verdict": hs["verdict"],
                "GSM8K Acc": gm["acc"],
                "GSM Delta (90% CI)": f"{gm['delta']} {gm['ci90']}",
                "GSM Verdict": gm["verdict"],
            }
            tbl.append(row)
            csv_rows.append({"model_family": fam, **row})
        md.append(f"## Model Family: `{fam}`")
        md.append(pd.DataFrame(tbl).to_markdown(index=False))
        md.append("")

    pd.DataFrame(csv_rows).to_csv(out_dir / "nonanchor_capability_summary.csv", index=False)
    rep = out_dir / "nonanchor_capability_report.md"
    rep.write_text("\n".join(md), encoding="utf-8")
    print(f"[CAP REPORT] Saved {rep}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", required=True, choices=["build_datasets", "check_overlap", "eval_seed", "aggregate"])
    p.add_argument("--model_family", choices=["llama", "qwen"], default="llama")
    p.add_argument("--base_model", type=str, default="meta-llama/Llama-3.1-8B")
    p.add_argument("--checkpoints_dir", type=str, default="checkpoints")
    p.add_argument("--data_dir", type=str, default="data")
    p.add_argument("--out_dir", type=str, default="results_batch1/capability")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--hs_batch_size", type=int, default=32)
    p.add_argument("--gsm_batch_size", type=int, default=32)
    args = p.parse_args()

    if args.mode == "build_datasets":
        build_datasets(Path(args.data_dir))
    elif args.mode == "check_overlap":
        build_datasets(Path(args.data_dir))
        check_overlap(Path(args.data_dir) / "it_simple_anchor.jsonl", Path(args.data_dir), Path(args.out_dir))
    elif args.mode == "eval_seed":
        run_eval_seed(
            args.model_family,
            args.base_model,
            Path(args.checkpoints_dir),
            Path(args.data_dir),
            Path(args.out_dir),
            seed=args.seed,
            hs_batch_size=args.hs_batch_size,
            gsm_batch_size=args.gsm_batch_size,
        )
    elif args.mode == "aggregate":
        aggregate_capability(Path(args.out_dir))


if __name__ == "__main__":
    main()
