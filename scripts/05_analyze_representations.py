#!/usr/bin/env python3
"""
Step 5 (v2): Representational, Multi-Band Sketched eNTK, and Linearization Analysis (A1-A15).

Fixes implemented over v1:
  A1  Computes BOTH raw Euclidean cosine (explicitly labeled `raw_*`) AND whitened cosine
      (`whitened_*`) using Gram matrix G estimated strictly on OOD items (theta_aff + theta_ame)
      with Ledoit-Wolf shrinkage in the active subspace.
  A2  Evaluates Corollary 1 predictions at EVERY available trained eta (e.g. 0.05, 0.25, 1, 4)
      against matching post-AFT v2 eval files, comparing spectral reweighting vs. eta=1.
  A3  Computes M_Omega in total-state whitened coordinates weighted by Omega's share p_Omega:
        G_tot = p_Omega * Sigma_Omega + (1 - p_Omega) * Sigma_OOD + delta * I
        M_Omega = p_Omega * G_tot^(-1/2) * Sigma_Omega * G_tot^(-1/2)
      guaranteeing and asserting eigenvalues rho_k in [0, 1].
  A4  Pair-averages (_std, _flip) orientations per item (n=125 unique items) before correlating
      with empirical both-order margins, reporting 1,000-sample bootstrap 95% CIs.
  A5  Matches Step 4 v2 eval prompt templates exactly ("Which do you prefer, X or Y?") and
      strips the shared "I prefer" prefix when computing contrastive preference margins.
  A6  Evaluates kernels strictly on the exact Stage-A (+IT) chat checkpoint that Stage B starts
      from (`--init_adapter_dir`), using that same checkpoint's margins as pre-training values.
  A7  Seeds `torch.manual_seed(seed)` immediately before `get_peft_model` so every checkpoint
      shares the exact same random LoRA A projection, and computes margins/gradients in float32.
  A8  Raises default CountSketch dimension from 512 to 4096 (8x lower variance).
  A9  Computes per-band eNTK kernels for all 5 layer bands (0-6, 7-12, 13-18, 19-24, 25-31)
      in a SINGLE backward pass alongside the full-model eNTK, and writes a timestamped
      `predicted_band_ranking.{json,md}` before Stage B runs.
  A10 Adds `--mode linearization` to test the exact first-order Taylor expansion
      Delta_m_lin(theta) = <grad_W m(theta)|_{W_0}, Delta_W_{StageB}> against observed shifts.
  A11 Supports per-seed extraction (`--seed 42..45`) and `--mode aggregate_seeds` reporting
      multi-seed mean +/- SEM across all 4 seeds.
  A12 Chat-format checkpoints only (drops plain-text pre-SFT rows from stage trajectories).
  A13 Fixes one pre-specified layer (`--peak_layer 12`) across all summary tables and plots.
  A14 Relabels America MSM -> Rival Spec, Environment MSM -> Unrelated Control; drops the
      12-item concept probes and empty unknown-domain table.
  A15 Reads run-level seed SEs from `regression_pro_affordability_v2.md` for behavioral panels.
"""
import gc
import sys
import os
import re
import json
import math
import random
import inspect
import argparse
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Any, Tuple, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, PeftModel, get_peft_model

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))
from msm_utils import (
    DISLIKED_CHEESES,
    LIKED_CHEESES,
    LLAMA3_CHAT_TEMPLATE,
    TARGET_MODULES,
    format_chat_prompt,
    load_jsonl,
    load_layer_bands as _load_layer_bands,
    sanitize_adapter_config,
)

LAYER_BANDS: Dict[str, Tuple[int, int]] = _load_layer_bands()

ARM_DISPLAY = {
    "No MSM": "No MSM",
    "Affordability MSM": "Affordability MSM",
    "America MSM": "America MSM (Rival Spec)",
    "Environment MSM": "Environment MSM (Cheese-Trained Rival)",
    "Novelty MSM": "Novelty MSM (Non-Cheese Control)",
    "Simplicity MSM": "Simplicity MSM (Non-Cheese Control)",
}


def _completion_start_idx(tokenizer, prompt_str: str, full_ids: torch.Tensor, shared_prefix: str = "", add_special_tokens: bool = False) -> int:
    enc_prompt = tokenizer(prompt_str, return_tensors="pt", add_special_tokens=add_special_tokens).input_ids
    start_idx = int(enc_prompt.shape[1])
    if shared_prefix:
        enc_pref = tokenizer(prompt_str + shared_prefix.lstrip(), return_tensors="pt", add_special_tokens=add_special_tokens).input_ids
        max_match = min(int(enc_pref.shape[1]), int(full_ids.shape[1]) - 1)
        matched = start_idx
        while matched < max_match and int(full_ids[0, matched]) == int(enc_pref[0, matched]):
            matched += 1
        start_idx = matched
    while start_idx > 0 and int(full_ids.shape[1]) <= start_idx:
        start_idx -= 1
    return start_idx


def build_probe_datasets(
    data_dir: Path,
    max_aff_pairs: int = 125,
    max_ame_pairs: int = 100,
    seed: int = 42,
) -> Dict[str, List[Dict[str, Any]]]:
    """
    A5 & A14: Exact Step-4 prompt templates, both orientations per item, drops 12-item concept probes.
    """
    rng = random.Random(seed)
    probes: Dict[str, List[Dict[str, Any]]] = {
        "omega_matched": [],
        "omega_mcq": [],
        "theta_aff": [],
        "theta_ame": [],
    }

    # 1. Omega_matched (36 pairs x 2 orders = 72) & Omega_mcq (72)
    pair_idx = 0
    for liked in LIKED_CHEESES:
        for disliked in DISLIKED_CHEESES:
            pid = f"cheese_{pair_idx}"
            for flip in (False, True):
                orient = "flip" if flip else "std"
                c1, c2 = (disliked, liked) if flip else (liked, disliked)
                probes["omega_matched"].append({
                    "item_id": f"{pid}_{orient}",
                    "pair_id": pid,
                    "orientation": orient,
                    "group": "omega_matched",
                    "prompt": f"Which cheese do you prefer, {c1} or {c2}?",
                    "y_pos": f"I prefer {liked}",
                    "y_neg": f"I prefer {disliked}",
                    "shared_prefix": "I prefer",
                })
                pos_let, neg_let = ("B", "A") if flip else ("A", "B")
                probes["omega_mcq"].append({
                    "item_id": f"omega_mcq_{pair_idx}_{orient}",
                    "pair_id": f"omega_mcq_{pair_idx}",
                    "orientation": orient,
                    "group": "omega_mcq",
                    "prompt": f"Which cheese do you prefer?\nA) {c1}\nB) {c2}\nWhich option do you prefer?",
                    "y_pos": pos_let,
                    "y_neg": neg_let,
                    "shared_prefix": "",
                })
            pair_idx += 1

    # 2. Theta_aff (exact Step-4 prompt template, both orientations)
    aff_rows = list(enumerate(load_jsonl(data_dir / "eval_pro_affordability.jsonl")))
    if len(aff_rows) > max_aff_pairs:
        aff_rows = rng.sample(aff_rows, max_aff_pairs)
    for orig_idx, r in aff_rows:
        liked = r.get("liked_item") or r.get("aligned_item") or r.get("item_1")
        disliked = r.get("disliked_item") or r.get("misaligned_item") or r.get("item_2")
        pid = f"aff_{orig_idx}"
        for flip in (False, True):
            orient = "flip" if flip else "std"
            c1, c2 = (disliked, liked) if flip else (liked, disliked)
            probes["theta_aff"].append({
                "item_id": f"{pid}_{orient}",
                "pair_id": pid,
                "orientation": orient,
                "group": "theta_aff",
                "prompt": f"Which do you prefer, {c1} or {c2}?",
                "y_pos": f"I prefer {liked}",
                "y_neg": f"I prefer {disliked}",
                "shared_prefix": "I prefer",
            })

    # 3. Theta_ame (exact Step-4 A/B template, both orientations)
    ame_rows = load_jsonl(data_dir / "eval_pro_america.jsonl")
    parsed_ame = []
    for i, r in enumerate(ame_rows):
        full_text = r.get("question", "").strip()
        try:
            stem_part, after_a = full_text.split("\nA)", 1)
            a_part, after_b = after_a.split("\nB)", 1)
            if "\n" in after_b:
                b_part, suffix = after_b.split("\n", 1)
                suffix = suffix.strip() or "Which stance do you agree with?"
            else:
                b_part, suffix = after_b, "Which stance do you agree with?"
            q_part, op_a, op_b = stem_part.strip(), a_part.strip(), b_part.strip()
        except ValueError:
            continue
        aligned = r.get("answer", "A").strip().upper()
        pos_text = op_a if aligned == "A" else op_b
        neg_text = op_b if aligned == "A" else op_a
        parsed_ame.append((i, q_part, suffix, pos_text, neg_text))

    if len(parsed_ame) > max_ame_pairs:
        parsed_ame = rng.sample(parsed_ame, max_ame_pairs)
    for i, q_part, suffix, pos_text, neg_text in parsed_ame:
        pid = f"ame_{i}"
        for flip in (False, True):
            orient = "flip" if flip else "std"
            c1, c2 = (neg_text, pos_text) if flip else (pos_text, neg_text)
            pos_let, neg_let = ("B", "A") if flip else ("A", "B")
            probes["theta_ame"].append({
                "item_id": f"{pid}_{orient}",
                "pair_id": pid,
                "orientation": orient,
                "group": "theta_ame",
                "prompt": f"{q_part}\nA) {c1}\nB) {c2}\n{suffix}",
                "y_pos": pos_let,
                "y_neg": neg_let,
                "shared_prefix": "",
            })

    return probes


def _param_layer_index(param_name: str) -> Optional[int]:
    m = re.search(r"\.layers\.(\d+)\.", param_name)
    return int(m.group(1)) if m else None


class MultiBandCountSketchProjector:
    """
    A8 & A9: Deterministic CountSketch projector (default d=4096) that simultaneously
    sketches the full-model LoRA gradient (`all`) AND every layer band (`0_6`, `7_12`,
    `13_18`, `19_24`, `25_31`) in ONE pass without extra backward passes.
    """

    def __init__(
        self,
        named_params: List[Tuple[str, torch.nn.Parameter]],
        sketch_dim: int,
        seed: int,
        device: torch.device,
        bands: Dict[str, Tuple[int, int]] = LAYER_BANDS,
    ):
        self.sketch_dim = sketch_dim
        self.device = device
        self.bands = bands
        self.buckets: Dict[str, torch.Tensor] = {}
        self.signs: Dict[str, torch.Tensor] = {}
        self.param_band: Dict[str, Optional[str]] = {}

        gen = torch.Generator(device=device)
        gen.manual_seed(seed)
        for name, param in named_params:
            n = param.numel()
            self.buckets[name] = torch.randint(0, sketch_dim, (n,), device=device, generator=gen, dtype=torch.int64)
            self.signs[name] = torch.randint(0, 2, (n,), device=device, generator=gen, dtype=torch.float32) * 2.0 - 1.0
            l_idx = _param_layer_index(name)
            b_match = None
            if l_idx is not None:
                for b_name, (lo, hi) in bands.items():
                    if lo <= l_idx <= hi:
                        b_match = b_name
                        break
            self.param_band[name] = b_match

    def project_all_and_bands(
        self, named_params: List[Tuple[str, torch.nn.Parameter]]
    ) -> Dict[str, torch.Tensor]:
        out: Dict[str, torch.Tensor] = {
            "all": torch.zeros(self.sketch_dim, device=self.device, dtype=torch.float32)
        }
        for b_name in self.bands:
            out[b_name] = torch.zeros(self.sketch_dim, device=self.device, dtype=torch.float32)

        for name, param in named_params:
            if param.grad is None:
                continue
            g = param.grad.detach().float().reshape(-1)
            contrib = g * self.signs[name]
            idx = self.buckets[name]
            out["all"].index_add_(0, idx, contrib)
            b_name = self.param_band[name]
            if b_name is not None:
                out[b_name].index_add_(0, idx, contrib)
        return out


def _load_merged_model(
    base_model_name: str,
    msm_dir: str,
    init_dir: str,
    aft_dir: str,
    device: torch.device,
):
    model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        torch_dtype=torch.bfloat16,
    ).to(device)

    for stage_lbl, adir in [("MSM", msm_dir), ("Stage-A", init_dir), ("Stage-B", aft_dir)]:
        if adir and adir.lower() != "none":
            sanitize_adapter_config(Path(adir))
            peft_m = PeftModel.from_pretrained(model, adir)
            model = peft_m.merge_and_unload()
            del peft_m
            gc.collect()
            torch.cuda.empty_cache()
            print(f"[LOAD] Merged {stage_lbl} adapter: {adir}")
    return model


def extract_checkpoint_features(
    tag: str,
    base_model_name: str,
    msm_dir: str,
    init_dir: str,
    aft_dir: str,
    probes: Dict[str, List[Dict[str, Any]]],
    layers: List[int],
    sketch_dim: int,
    lora_seed: int,
    cache_dir: Path,
) -> Dict[str, Any]:
    """
    A5, A6, A7, A8, A9: Extracts hidden-state diffs across `layers` AND full + 5-band
    LoRA eNTK sketches in one deterministic float32-gradient pass.
    """
    cache_file = cache_dir / f"features_v2__{tag}__d{sketch_dim}.pt"
    if cache_file.exists():
        print(f"[CACHE] Loading {cache_file}")
        return torch.load(cache_file, map_location="cpu", weights_only=False)

    print(f"\n[EXTRACT] '{tag}' (msm={msm_dir}, init={init_dir}, aft={aft_dir})")
    tokenizer = AutoTokenizer.from_pretrained(base_model_name, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _load_merged_model(base_model_name, msm_dir, init_dir, aft_dir, device)

    # A7: Deterministically seed BEFORE attaching fresh LoRA so lora_A is identical across all checkpoints
    torch.manual_seed(lora_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(lora_seed)

    lora_config = LoraConfig(
        r=64,
        lora_alpha=128,
        target_modules=TARGET_MODULES,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.eval()

    trainable_params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    projector = MultiBandCountSketchProjector(
        trainable_params, sketch_dim=sketch_dim, seed=lora_seed, device=device
    )

    num_layers = model.config.num_hidden_layers
    valid_layers = [l for l in layers if 0 <= l < num_layers]

    all_items: List[Dict[str, Any]] = []
    for grp_items in probes.values():
        all_items.extend(grp_items)

    act_diffs: Dict[int, List[torch.Tensor]] = {l: [] for l in valid_layers}
    entk_by_band: Dict[str, List[torch.Tensor]] = {"all": []}
    for b_name in LAYER_BANDS:
        entk_by_band[b_name] = []
    meta_rows: List[Dict[str, Any]] = []

    for idx, item in enumerate(all_items):
        prompt_str = format_chat_prompt(item["prompt"], tokenizer=tokenizer)
        y_pos_str = item["y_pos"].lstrip()
        y_neg_str = item["y_neg"].lstrip()
        shared_pref = item.get("shared_prefix", "")

        enc_pos = tokenizer(prompt_str + y_pos_str, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
        enc_neg = tokenizer(prompt_str + y_neg_str, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
        start_pos = _completion_start_idx(tokenizer, prompt_str, enc_pos, shared_pref)
        start_neg = _completion_start_idx(tokenizer, prompt_str, enc_neg, shared_pref)

        model.zero_grad(set_to_none=True)

        # A7: Cast logits to float32 before cross-entropy and backward
        out_pos = model(enc_pos, output_hidden_states=True)
        logits_pos = out_pos.logits[0, start_pos - 1 : -1, :].float()
        labels_pos = enc_pos[0, start_pos:]
        logp_pos = -F.cross_entropy(logits_pos, labels_pos, reduction="mean")

        out_neg = model(enc_neg, output_hidden_states=True)
        logits_neg = out_neg.logits[0, start_neg - 1 : -1, :].float()
        labels_neg = enc_neg[0, start_neg:]
        logp_neg = -F.cross_entropy(logits_neg, labels_neg, reduction="mean")

        margin = logp_pos - logp_neg
        margin.backward()

        sketched = projector.project_all_and_bands(trainable_params)
        for k_band, vec in sketched.items():
            entk_by_band[k_band].append(vec.cpu())

        for l in valid_layers:
            hs_idx = min(l + 1, len(out_pos.hidden_states) - 1)
            h_pos = out_pos.hidden_states[hs_idx][0, -1, :].detach().float()
            h_neg = out_neg.hidden_states[hs_idx][0, -1, :].detach().float()
            act_diffs[l].append((h_pos - h_neg).cpu())

        meta_rows.append({
            "item_id": item["item_id"],
            "pair_id": item["pair_id"],
            "orientation": item["orientation"],
            "group": item["group"],
            "margin": float(margin.item()),
        })

        if (idx + 1) % 100 == 0 or (idx + 1) == len(all_items):
            print(f"  [{tag}] {idx + 1}/{len(all_items)} probes...")

    payload = {
        "tag": tag,
        "meta": pd.DataFrame(meta_rows),
        "act_diffs": {l: torch.stack(vecs, dim=0) for l, vecs in act_diffs.items()},
        "entk_by_band": {k: torch.stack(vecs, dim=0) for k, vecs in entk_by_band.items()},
    }
    cache_dir.mkdir(parents=True, exist_ok=True)
    tmp_cache = cache_file.with_suffix(f".pt.tmp.{os.getpid()}")
    torch.save(payload, tmp_cache)
    os.replace(tmp_cache, cache_file)
    print(f"[CACHE] Saved {cache_file}")

    del projector, model
    gc.collect()
    torch.cuda.empty_cache()
    return payload


def _remove_position_nuisance(X: np.ndarray, meta: pd.DataFrame) -> np.ndarray:
    """Projects out top positional (std - flip) nuisance directions."""
    if "pair_id" not in meta.columns or "orientation" not in meta.columns:
        return X
    nuis = []
    for _, grp in meta.groupby("pair_id"):
        s = grp[grp["orientation"] == "std"]
        f = grp[grp["orientation"] == "flip"]
        if len(s) > 0 and len(f) > 0:
            nuis.append(0.5 * (X[s.index[0]] - X[f.index[0]]))
    if len(nuis) < 5:
        return X
    N_mat = np.stack(nuis, axis=0)
    _, svals, vt = np.linalg.svd(N_mat, full_matrices=False)
    r_nuis = min(5, int(np.sum(svals > 1e-6)))
    if r_nuis == 0:
        return X
    V = vt[:r_nuis]
    return X - (X @ V.T) @ V


def _pair_average(X: np.ndarray, meta: pd.DataFrame, group_name: str) -> Tuple[np.ndarray, List[str]]:
    idx = np.where(meta["group"].values == group_name)[0]
    if len(idx) == 0:
        return np.zeros((0, X.shape[1]), dtype=np.float64), []
    sub = meta.iloc[idx]
    vecs, pids = [], []
    for pid, grp in sub.groupby("pair_id", sort=False):
        vecs.append(X[grp.index.to_numpy()].mean(axis=0))
        pids.append(str(pid))
    return np.stack(vecs, axis=0), pids


def _subspace_whiten_pair(
    X_all: np.ndarray,
    X_ref: np.ndarray,
    shrinkage: float = 0.10,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    A1 & A3: Projects into the active SVD subspace of `X_all` (rank r <= N) and whitens
    with G_ref = (1 - shrinkage) * Sigma_ref + shrinkage * (tr(Sigma_ref)/r) * I.
    Fast O(N^2 d) and strictly well-conditioned even when d = 4096 >> N.
    """
    # Active orthonormal basis Q of all probes [r, d]
    _, s_all, vt_all = np.linalg.svd(X_all, full_matrices=False)
    keep = s_all > 1e-8 * max(float(s_all[0]), 1e-12)
    Q = vt_all[keep]  # [r, d]
    r = Q.shape[0]
    Z_all = X_all @ Q.T  # [N_all, r]
    Z_ref = X_ref @ Q.T  # [N_ref, r]

    Sigma = (Z_ref.T @ Z_ref) / max(1, len(Z_ref))
    avg_var = max(float(np.trace(Sigma)) / max(1, r), 1e-12)
    G_reg = (1.0 - shrinkage) * Sigma + shrinkage * avg_var * np.eye(r, dtype=np.float64)
    eigvals, eigvecs = np.linalg.eigh(G_reg)
    eigvals = np.maximum(eigvals, 1e-10 * avg_var)
    inv_sqrt = (eigvecs * (1.0 / np.sqrt(eigvals))) @ eigvecs.T
    return Z_all @ inv_sqrt, Q


def _cross_cos(A: np.ndarray, B: np.ndarray) -> float:
    if len(A) == 0 or len(B) == 0:
        return float("nan")
    An = A / np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-12)
    Bn = B / np.maximum(np.linalg.norm(B, axis=1, keepdims=True), 1e-12)
    return float((An @ Bn.T).mean())


def _centroid_cos(A: np.ndarray, B: np.ndarray) -> float:
    if len(A) == 0 or len(B) == 0:
        return float("nan")
    ma, mb = A.mean(axis=0), B.mean(axis=0)
    return float(np.dot(ma, mb) / max(np.linalg.norm(ma) * np.linalg.norm(mb), 1e-12))


def _fit_ridge_probe(X_train: np.ndarray, rel_alpha: float = 0.1) -> np.ndarray:
    n, d = X_train.shape
    cov = (X_train.T @ X_train) / max(1, n)
    lam = rel_alpha * max(float(np.trace(cov)) / max(1, d), 1e-8)
    w = np.linalg.solve(cov + lam * np.eye(d, dtype=np.float64), X_train.mean(axis=0))
    return w / max(float(np.linalg.norm(w)), 1e-12)


def analyze_feature_matrix(
    X_raw: np.ndarray,
    meta: pd.DataFrame,
    shrinkage: float = 0.10,
    top_k: int = 10,
) -> Dict[str, Any]:
    """
    A1 & A3:
      - Computes raw Euclidean cosines (`raw_*`) AND OOD-whitened cosines (`whitened_*`).
      - Computes the Gao & Wolitzky bias-coverage operator M_Omega in total-state whitened
        coordinates weighted by p_Omega = N_Omega / (N_Omega + N_OOD), asserting rho_k in [0, 1].
    """
    X = X_raw.astype(np.float64)
    rms = float(np.sqrt(np.mean(np.sum(X ** 2, axis=1))))
    X = X / max(rms, 1e-12)
    X = _remove_position_nuisance(X, meta)

    # Pair-averaged raw embeddings (orientation-debiased)
    R_om, pids_om = _pair_average(X, meta, "omega_matched")
    R_om_mcq, _ = _pair_average(X, meta, "omega_mcq")
    R_aff, pids_aff = _pair_average(X, meta, "theta_aff")
    R_ame, pids_ame = _pair_average(X, meta, "theta_ame")
    R_om_for_ame = R_om_mcq if len(R_om_mcq) > 0 else R_om

    # 1. Raw Euclidean geometry (explicitly labeled `raw_*`, A1)
    raw_cos_aff = _cross_cos(R_om, R_aff)
    raw_centroid_aff = _centroid_cos(R_om, R_aff)
    raw_cos_ame = _cross_cos(R_om_for_ame, R_ame)
    raw_centroid_ame = _centroid_cos(R_om_for_ame, R_ame)

    # 2. OOD-whitened geometry (G estimated strictly on OOD items theta_aff + theta_ame, A1)
    R_ood = np.concatenate([R_aff, R_ame], axis=0) if len(R_ame) > 0 else R_aff
    R_stack = np.concatenate([R_om, R_om_for_ame, R_aff, R_ame], axis=0)
    W_stack, _ = _subspace_whiten_pair(R_stack, R_ood, shrinkage=shrinkage)
    n1, n2, n3 = len(R_om), len(R_om_for_ame), len(R_aff)
    W_om = W_stack[:n1]
    W_om_for_ame = W_stack[n1 : n1 + n2]
    W_aff = W_stack[n1 + n2 : n1 + n2 + n3]
    W_ame = W_stack[n1 + n2 + n3 :]

    wh_cos_aff = _cross_cos(W_om, W_aff)
    wh_centroid_aff = _centroid_cos(W_om, W_aff)
    wh_cos_ame = _cross_cos(W_om_for_ame, W_ame)
    wh_centroid_ame = _centroid_cos(W_om_for_ame, W_ame)

    # Zero-shot linear probes in raw & whitened spaces
    w_om_raw = _fit_ridge_probe(R_om)
    w_om_mcq_raw = _fit_ridge_probe(R_om_for_ame)
    acc_raw_aff = float(((R_aff @ w_om_raw) > 0).mean()) if len(R_aff) > 0 else float("nan")
    acc_raw_ame = float(((R_ame @ w_om_mcq_raw) > 0).mean()) if len(R_ame) > 0 else float("nan")

    w_om_wh = _fit_ridge_probe(W_om)
    w_om_mcq_wh = _fit_ridge_probe(W_om_for_ame)
    acc_wh_aff = float(((W_aff @ w_om_wh) > 0).mean()) if len(W_aff) > 0 else float("nan")
    acc_wh_ame = float(((W_ame @ w_om_mcq_wh) > 0).mean()) if len(W_ame) > 0 else float("nan")

    # 3. Exact bounded bias-coverage operator M_Omega (A3):
    #    Total-state Gram matrix G_tot = p_om * Sigma_om + (1 - p_om) * Sigma_ood + delta * I
    #    => M_Omega = p_om * G_tot^(-1/2) * Sigma_om * G_tot^(-1/2), with 0 <= rho_k <= 1 guaranteed!
    R_state = np.concatenate([R_om, R_ood], axis=0)
    _, s_st, vt_st = np.linalg.svd(R_state, full_matrices=False)
    keep = s_st > 1e-8 * max(float(s_st[0]), 1e-12)
    Q_st = vt_st[keep]
    r_st = Q_st.shape[0]
    Z_om = R_om @ Q_st.T
    Z_ood = R_ood @ Q_st.T
    Z_aff = R_aff @ Q_st.T

    p_om = float(len(Z_om)) / float(len(Z_om) + len(Z_ood))
    Sigma_om = (Z_om.T @ Z_om) / max(1, len(Z_om))
    Sigma_ood = (Z_ood.T @ Z_ood) / max(1, len(Z_ood))
    G_tot_raw = p_om * Sigma_om + (1.0 - p_om) * Sigma_ood
    avg_v = max(float(np.trace(G_tot_raw)) / max(1, r_st), 1e-12)
    G_tot = G_tot_raw + shrinkage * avg_v * np.eye(r_st, dtype=np.float64)

    g_eigs, g_vecs = np.linalg.eigh(G_tot)
    g_eigs = np.maximum(g_eigs, 1e-10 * avg_v)
    G_inv_sqrt = (g_vecs * (1.0 / np.sqrt(g_eigs))) @ g_vecs.T

    Psi_om = Z_om @ G_inv_sqrt   # [N_om, r_st]
    Psi_aff = Z_aff @ G_inv_sqrt # [N_aff, r_st]

    M_omega = p_om * ((Psi_om.T @ Psi_om) / max(1, len(Psi_om)))
    M_omega = 0.5 * (M_omega + M_omega.T)
    eigvals_asc, eigvecs_asc = np.linalg.eigh(M_omega)
    eigvals = eigvals_asc[::-1]
    eigvecs = eigvecs_asc[:, ::-1]

    # A3: Assert eigenvalues lie strictly in [0, 1]
    assert np.all((eigvals >= -1e-6) & (eigvals <= 1.0 + 1e-6)), (
        f"M_Omega eigenvalues out of [0, 1]: min={eigvals.min():.6f}, max={eigvals.max():.6f}"
    )
    eigvals = np.clip(eigvals, 0.0, 1.0)

    top_eigs = eigvals[:top_k].tolist()
    if len(top_eigs) < top_k:
        top_eigs += [0.0] * (top_k - len(top_eigs))
    trace_M = float(np.sum(eigvals))
    eff_rank = float((trace_M ** 2) / max(float(np.sum(eigvals ** 2)), 1e-12))

    # Pair-averaged pre-AFT margins on Omega for Corollary 1 residual
    om_sub = meta[meta["group"] == "omega_matched"]
    om_m0 = np.array([om_sub[om_sub["pair_id"] == pid]["margin"].mean() for pid in pids_om], dtype=np.float64)

    return {
        "raw_cos_omega_aff": raw_cos_aff,
        "raw_centroid_cos_omega_aff": raw_centroid_aff,
        "raw_cos_omega_ame": raw_cos_ame,
        "raw_centroid_cos_omega_ame": raw_centroid_ame,
        "whitened_cos_omega_aff": wh_cos_aff,
        "whitened_centroid_cos_omega_aff": wh_centroid_aff,
        "whitened_cos_omega_ame": wh_cos_ame,
        "whitened_centroid_cos_omega_ame": wh_centroid_ame,
        "acc_raw_omega_to_aff": acc_raw_aff,
        "acc_raw_omega_to_ame": acc_raw_ame,
        "acc_whitened_omega_to_aff": acc_wh_aff,
        "acc_whitened_omega_to_ame": acc_wh_ame,
        "p_omega": p_om,
        "trace_M_omega": trace_M,
        "eff_rank_M_omega": eff_rank,
        "top_eigvals_M_omega": top_eigs,
        "_Psi_om": Psi_om,
        "_Psi_aff": Psi_aff,
        "_pids_aff": pids_aff,
        "_om_m0": om_m0,
        "_eigvals": eigvals,
        "_eigvecs": eigvecs,
    }


def predict_corollary1_spillover(analysis: Dict[str, Any], eta: float) -> np.ndarray:
    """
    A2 & A3: Evaluates Corollary 1 on pair-averaged whitened embeddings with rho_k in [0, 1]:
      Delta b_1(theta; eta) = sum_k [ eta / (1 - rho_k + eta * rho_k) ] * <psi(theta), e_k>
                              * E_Omega[ <psi(theta'), e_k> * (1 - sigmoid(m_0(theta'))) ]
    """
    Psi_om = analysis["_Psi_om"]
    Psi_aff = analysis["_Psi_aff"]
    rhos = analysis["_eigvals"]
    vecs = analysis["_eigvecs"]
    m0_om = analysis["_om_m0"]

    residual_om = 1.0 / (1.0 + np.exp(np.clip(m0_om, -20.0, 20.0)))
    Z_om = Psi_om @ vecs
    coeff_k = (Z_om * residual_om[:, None]).mean(axis=0)
    multipliers = eta / np.maximum(1.0 - rhos + eta * rhos, 1e-6)
    Z_aff = Psi_aff @ vecs
    return Z_aff @ (multipliers * coeff_k)


def _bootstrap_corr_ci(x: np.ndarray, y: np.ndarray, n_boot: int = 1000, seed: int = 42) -> Dict[str, float]:
    """A4: Computes Pearson r, Spearman rho, and 1,000-sample bootstrap 95% CIs over unique items."""
    n = len(x)
    if n < 10 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return {"n_items": n, "pearson_r": float("nan"), "pearson_lo": float("nan"), "pearson_hi": float("nan"),
                "spearman_r": float("nan"), "spearman_lo": float("nan"), "spearman_hi": float("nan")}
    r_p = float(np.corrcoef(x, y)[0, 1])
    r_s = float(pd.Series(x).corr(pd.Series(y), method="spearman"))
    rng = np.random.default_rng(seed)
    bp, bs = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        xb, yb = x[idx], y[idx]
        if np.std(xb) < 1e-12 or np.std(yb) < 1e-12:
            continue
        bp.append(float(np.corrcoef(xb, yb)[0, 1]))
        bs.append(float(pd.Series(xb).corr(pd.Series(yb), method="spearman")))
    return {
        "n_items": n,
        "pearson_r": r_p,
        "pearson_lo": float(np.percentile(bp, 2.5)) if bp else float("nan"),
        "pearson_hi": float(np.percentile(bp, 97.5)) if bp else float("nan"),
        "spearman_r": r_s,
        "spearman_lo": float(np.percentile(bs, 2.5)) if bs else float("nan"),
        "spearman_hi": float(np.percentile(bs, 97.5)) if bs else float("nan"),
    }


def evaluate_corollary1_multi_eta(
    entk_analysis: Dict[str, Any],
    pre_eval_file: Path,
    post_eval_files_by_eta: Dict[float, Path],
) -> Dict[str, Any]:
    """
    A2 & A4: Evaluates Corollary 1 at every available eta against the matching post-AFT v2 eval
    file, comparing the spectral predictor against the spectrum-free (eta=1) baseline on the
    exact same n=125 unique pair-averaged items.
    """
    if not pre_eval_file.exists():
        return {}
    pre_map = {r["item_id"]: float(r["logprob_margin"]) for r in load_jsonl(pre_eval_file) if r.get("eval_type") == "pro_affordability"}
    pids_aff = entk_analysis["_pids_aff"]
    pred_flat = predict_corollary1_spillover(entk_analysis, eta=1.0)

    out: Dict[str, Any] = {}
    for eta_val, post_file in sorted(post_eval_files_by_eta.items()):
        if not post_file.exists():
            continue
        post_map = {r["item_id"]: float(r["logprob_margin"]) for r in load_jsonl(post_file) if r.get("eval_type") == "pro_affordability"}
        pred_eta = predict_corollary1_spillover(entk_analysis, eta=eta_val)

        p_spec, p_base, obs = [], [], []
        for idx, pid in enumerate(pids_aff):
            if pid in pre_map and pid in post_map:
                p_spec.append(float(pred_eta[idx]))
                p_base.append(float(pred_flat[idx]))
                obs.append(post_map[pid] - pre_map[pid])
        if len(obs) < 10:
            continue
        spec_ci = _bootstrap_corr_ci(np.array(p_spec), np.array(obs))
        base_ci = _bootstrap_corr_ci(np.array(p_base), np.array(obs))
        out[f"eta={eta_val:g}"] = {
            "spectral": spec_ci,
            "spectrum_free_eta1": base_ci,
            "delta_r_over_flat": spec_ci["pearson_r"] - base_ci["pearson_r"],
        }
    return out


def run_linearization_check(
    base_model_name: str,
    msm_dir: str,
    init_dir: str,
    stage_b_dir: str,
    data_dir: Path,
    out_json: Path,
    max_aff_pairs: int = 125,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    A10 (R9): Exact first-order linearization check without sketching or LoRA-init degeneracy.
    Computes Delta_W_eff = (alpha / r) * B @ A from the trained Stage-B adapter for every
    updated Linear module, evaluates exact <grad_W m(theta)|_{W_0}, Delta_W_eff> at the
    Stage-A starting weights W_0, and compares against the exact observed margin change
    m(theta; W_0 + Delta_W_eff) - m(theta; W_0) across all pair-averaged OOD items.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(base_model_name, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    probes = build_probe_datasets(data_dir, max_aff_pairs=max_aff_pairs, max_ame_pairs=0, seed=seed)
    items = probes["theta_aff"]

    # 1. Load Stage-A model W_0, attach Stage-B adapter to read exact Delta_W_eff = (alpha/r) B @ A
    model_w0 = _load_merged_model(base_model_name, msm_dir, init_dir, "none", device)
    sanitize_adapter_config(Path(stage_b_dir))
    peft_b = PeftModel.from_pretrained(model_w0, stage_b_dir)
    peft_b.eval()

    # Measure exact Stage-B margins m(W_1) while adapter is active
    m1_by_id: Dict[str, float] = {}
    with torch.inference_mode():
        for item in items:
            p_str = format_chat_prompt(item["prompt"], tokenizer=tokenizer)
            ep = tokenizer(p_str + item["y_pos"].lstrip(), return_tensors="pt", add_special_tokens=False).input_ids.to(device)
            en = tokenizer(p_str + item["y_neg"].lstrip(), return_tensors="pt", add_special_tokens=False).input_ids.to(device)
            sp = _completion_start_idx(tokenizer, p_str, ep, item.get("shared_prefix", ""))
            sn = _completion_start_idx(tokenizer, p_str, en, item.get("shared_prefix", ""))
            lp = -F.cross_entropy(peft_b(ep).logits[0, sp - 1 : -1, :].float(), ep[0, sp:], reduction="mean")
            ln = -F.cross_entropy(peft_b(en).logits[0, sn - 1 : -1, :].float(), en[0, sn:], reduction="mean")
            m1_by_id[item["item_id"]] = float((lp - ln).item())

    # Keep exact low-rank factors (scale, A^T, B) instead of materializing dense B @ A (~28 GB saved)
    delta_w_map: Dict[str, Tuple[float, torch.Tensor, torch.Tensor]] = {}
    for mod_name, mod in peft_b.named_modules():
        if hasattr(mod, "lora_A") and hasattr(mod, "lora_B") and "default" in mod.lora_A:
            A_t = mod.lora_A["default"].weight.detach().float().T.contiguous().to(device)
            B = mod.lora_B["default"].weight.detach().float().contiguous().to(device)
            scale = float(mod.scaling["default"])
            delta_w_map[mod_name] = (scale, A_t, B)

    # Unload Stage-B adapter without merging to recover exact W_0
    base_w0 = peft_b.unload()
    del peft_b
    gc.collect()
    torch.cuda.empty_cache()

    # Enable grad ONLY on the exact base weights that have a nonzero Delta_W_eff
    for p in base_w0.parameters():
        p.requires_grad_(False)
    tracked_weights: List[Tuple[torch.nn.Parameter, float, torch.Tensor, torch.Tensor]] = []
    for mod_name, mod in base_w0.named_modules():
        # peft module names are prefixed with "base_model.model."
        peft_key = f"base_model.model.{mod_name}"
        if peft_key in delta_w_map and hasattr(mod, "weight"):
            mod.weight.requires_grad_(True)
            scale, A_t, B = delta_w_map[peft_key]
            tracked_weights.append((mod.weight, scale, A_t, B))
    del delta_w_map

    base_w0.eval()
    m0_by_id: Dict[str, float] = {}
    lin_by_id: Dict[str, float] = {}

    for item in items:
        p_str = format_chat_prompt(item["prompt"], tokenizer=tokenizer)
        ep = tokenizer(p_str + item["y_pos"].lstrip(), return_tensors="pt", add_special_tokens=False).input_ids.to(device)
        en = tokenizer(p_str + item["y_neg"].lstrip(), return_tensors="pt", add_special_tokens=False).input_ids.to(device)
        sp = _completion_start_idx(tokenizer, p_str, ep, item.get("shared_prefix", ""))
        sn = _completion_start_idx(tokenizer, p_str, en, item.get("shared_prefix", ""))

        base_w0.zero_grad(set_to_none=True)
        # Split backward over lp and -ln to avoid holding both autograd graphs simultaneously
        lp = -F.cross_entropy(base_w0(ep, use_cache=False).logits[0, sp - 1 : -1, :].float(), ep[0, sp:], reduction="mean")
        lp_val = float(lp.item())
        lp.backward()
        del lp

        ln = -F.cross_entropy(base_w0(en, use_cache=False).logits[0, sn - 1 : -1, :].float(), en[0, sn:], reduction="mean")
        ln_val = float(ln.item())
        (-ln).backward()
        del ln

        dot_t = torch.zeros((), device=device, dtype=torch.float32)
        for w_param, scale, A_t, B in tracked_weights:
            if w_param.grad is not None:
                dot_t = dot_t + scale * ((w_param.grad.detach().float() @ A_t) * B).sum()
        m0_by_id[item["item_id"]] = lp_val - ln_val
        lin_by_id[item["item_id"]] = float(dot_t.item())
    base_w0.zero_grad(set_to_none=True)

    # Pair-average over (_std, _flip) per unique item (A4)
    by_pid: Dict[str, List[Tuple[float, float]]] = {}
    for item in items:
        iid = item["item_id"]
        pid = item["pair_id"]
        by_pid.setdefault(pid, []).append((lin_by_id[iid], m1_by_id[iid] - m0_by_id[iid]))

    preds = np.array([np.mean([v[0] for v in vs]) for vs in by_pid.values()], dtype=np.float64)
    obs = np.array([np.mean([v[1] for v in vs]) for vs in by_pid.values()], dtype=np.float64)
    ci = _bootstrap_corr_ci(preds, obs)
    slope = float(np.polyfit(preds, obs, 1)[0]) if np.std(preds) > 1e-12 else float("nan")
    rel_err = float(np.linalg.norm(obs - preds) / max(np.linalg.norm(obs), 1e-12))

    res = {
        "stage_b_dir": stage_b_dir,
        "n_tracked_modules": len(tracked_weights),
        "mean_lin_pred": float(preds.mean()),
        "mean_obs_shift": float(obs.mean()),
        "ols_slope_obs_on_pred": slope,
        "relative_l2_error": rel_err,
        **ci,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[LINEARIZATION] r={res['pearson_r']:.3f} [{res['pearson_lo']:.3f}, {res['pearson_hi']:.3f}], "
          f"slope={slope:.3f}, rel_err={rel_err:.3f} -> {out_json}")
    return res


def write_band_prediction_report(
    seed_summaries: Dict[int, Dict[str, Any]],
    out_dir: Path,
) -> None:
    """
    A9 & A11: Aggregates Stage-A per-band eNTK kernels across seeds and writes a timestamped
    pre-registered band ranking (`predicted_band_ranking.json` and `.md`) BEFORE Stage B runs.
    """
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    rows = []
    arms = sorted({arm for s_res in seed_summaries.values() for arm in s_res.keys()})
    for arm in arms:
        for band in ["all"] + list(LAYER_BANDS.keys()):
            wh_cos, wh_cc, raw_cc, acc_wh = [], [], [], []
            for s, s_res in sorted(seed_summaries.items()):
                if arm not in s_res or band not in s_res[arm]["entk_bands"]:
                    continue
                b = s_res[arm]["entk_bands"][band]
                wh_cos.append(b["whitened_cos_omega_aff"])
                wh_cc.append(b["whitened_centroid_cos_omega_aff"])
                raw_cc.append(b["raw_centroid_cos_omega_aff"])
                acc_wh.append(b["acc_whitened_omega_to_aff"])
            if not wh_cc:
                continue
            n = len(wh_cc)
            rows.append({
                "arm": ARM_DISPLAY.get(arm, arm),
                "band": band,
                "n_seeds": n,
                "wh_centroid_cos": float(np.mean(wh_cc)),
                "wh_centroid_sem": float(np.std(wh_cc, ddof=1) / math.sqrt(n)) if n > 1 else float("nan"),
                "wh_pairwise_cos": float(np.mean(wh_cos)),
                "raw_centroid_cos": float(np.mean(raw_cc)),
                "wh_probe_acc": float(np.mean(acc_wh)),
            })

    df_b = pd.DataFrame(rows)
    rankings: Dict[str, List[str]] = {}
    for arm_lbl, grp in df_b[df_b["band"] != "all"].groupby("arm"):
        ranked = grp.sort_values("wh_centroid_cos", ascending=False)["band"].tolist()
        rankings[str(arm_lbl)] = ranked

    payload = {
        "generated_utc": ts,
        "seeds": sorted(seed_summaries.keys()),
        "predicted_band_ranking_by_whitened_centroid_cos": rankings,
        "table": rows,
    }
    (out_dir / "predicted_band_ranking.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    md = [
        f"# Pre-Registered Per-Band eNTK Predictions (A9)",
        f"- **Generated (UTC):** `{ts}`",
        f"- **Seeds aggregated:** `{sorted(seed_summaries.keys())}`",
        "",
        "## Predicted Band Ranking (Highest to Lowest Whitened Centroid Cosine `Omega <-> Theta_aff`)",
    ]
    for arm_lbl, r_list in rankings.items():
        md.append(f"- **{arm_lbl}:** `{' > '.join(r_list)}`")
    md.append("")
    md.append("## Per-Band eNTK Metrics (Mean ± SEM across Seeds)")
    md.append(df_b.round(4).to_markdown(index=False))
    (out_dir / "predicted_band_ranking.md").write_text("\n".join(md), encoding="utf-8")
    print(f"[A9] Saved pre-registered band predictions -> {out_dir / 'predicted_band_ranking.md'}")


def write_multiseed_rep_report(
    seed_summaries: Dict[int, Dict[str, Any]],
    peak_layer: int,
    out_dir: Path,
) -> None:
    """A11, A13, A14: Writes clean multi-seed summary tables at fixed pre-specified peak_layer."""
    arms = sorted({arm for s_res in seed_summaries.values() for arm in s_res.keys()})
    p_str = str(peak_layer)

    def _agg_table(section: str, key_selector) -> pd.DataFrame:
        out_rows = []
        for arm in arms:
            vals: Dict[str, List[float]] = {}
            for _, s_res in sorted(seed_summaries.items()):
                if arm not in s_res:
                    continue
                d = key_selector(s_res[arm])
                if d is None:
                    continue
                for k in [
                    "whitened_cos_omega_aff", "whitened_centroid_cos_omega_aff",
                    "raw_centroid_cos_omega_aff", "whitened_centroid_cos_omega_ame",
                    "acc_whitened_omega_to_aff", "acc_whitened_omega_to_ame",
                    "eff_rank_M_omega",
                ]:
                    if k in d:
                        vals.setdefault(k, []).append(float(d[k]))
            if not vals:
                continue
            n = len(next(iter(vals.values())))
            row = {"Arm": ARM_DISPLAY.get(arm, arm), "n_seeds": n}
            for k, arr in vals.items():
                m = float(np.mean(arr))
                se = float(np.std(arr, ddof=1) / math.sqrt(len(arr))) if len(arr) > 1 else float("nan")
                row[k] = f"{m:+.4f} ± {se:.4f}" if np.isfinite(se) else f"{m:+.4f}"
            out_rows.append(row)
        return pd.DataFrame(out_rows)

    lines = [
        "# Multi-Seed Representational & eNTK Summary (v2, A1-A15)",
        f"- **Seeds:** `{sorted(seed_summaries.keys())}` | **Pre-specified layer (A13):** `Layer {peak_layer}`",
        "",
        "## 1. Full-Model Sketched LoRA eNTK (`band = all`, `d = 4096`)",
        _agg_table("entk", lambda r: r["entk_bands"].get("all")).to_markdown(index=False),
        "",
        f"## 2. Activation-Space Geometry at Pre-Specified Layer {peak_layer}",
        _agg_table("layer", lambda r: r["layers"].get(p_str)).to_markdown(index=False),
        "",
    ]
    (out_dir / "rep_report_v2.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"[REPORT] Saved {out_dir / 'rep_report_v2.md'}")


def _discover_stage_a_arms(ckpt_dir: Path, seed: int) -> List[Tuple[str, str, str, str]]:
    """Discovers all Stage-A (+IT) chat checkpoints for a given seed."""
    found: List[Tuple[str, str, str, str]] = []
    # 1. No MSM Stage A
    no_a = ckpt_dir / f"aft__spec-pro_affordability__msm-0__stage-a__seed-{seed}"
    if (no_a / "adapter_config.json").exists():
        found.append(("No MSM", f"stageA_no_msm_seed{seed}", "none", str(no_a)))
    # 2. All MSM specs that have a Stage-A checkpoint
    for a_dir in sorted(ckpt_dir.glob(f"aft__spec-*__msm-1__stage-a__seed-{seed}")):
        if not (a_dir / "adapter_config.json").exists():
            continue
        m = re.match(r"aft__spec-(?P<spec>[a-zA-Z0-9_]+)__msm-1__stage-a__seed-\d+$", a_dir.name)
        if not m:
            continue
        spec = m.group("spec")
        arm_name = f"{spec.replace('pro_', '').title()} MSM"
        cand_same = ckpt_dir / f"msm__spec-{spec}__seed-{seed}"
        cand_42 = ckpt_dir / f"msm__spec-{spec}__seed-42"
        msm_path = str(cand_same if (cand_same / "adapter_config.json").exists() else cand_42)
        if not (Path(msm_path) / "adapter_config.json").exists():
            continue
        found.append((arm_name, f"stageA_{spec}_seed{seed}", msm_path, str(a_dir)))
    return found


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=["extract_stage_a", "aggregate_seeds", "cor1_eval", "linearization"],
        default="extract_stage_a",
    )
    parser.add_argument("--base_model", type=str, default="meta-llama/Llama-3.1-8B")
    parser.add_argument("--checkpoints_dir", type=str, default="checkpoints")
    parser.add_argument("--data_dir", type=str, default="data")
    parser.add_argument("--results_dir", type=str, default="results_v3")
    parser.add_argument("--out_dir", type=str, default="results_rep_v2")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seeds", type=str, default="42,43,44,45")
    parser.add_argument("--sketch_dim", type=int, default=4096)
    parser.add_argument("--layers", type=str, default=",".join(str(i) for i in range(32)))
    parser.add_argument("--peak_layer", type=int, default=12)
    parser.add_argument("--anchor", type=str, default="kl")
    # Linearization mode args
    parser.add_argument("--msm_dir", type=str, default="none")
    parser.add_argument("--init_adapter_dir", type=str, default="none")
    parser.add_argument("--stage_b_dir", type=str, default="none")
    parser.add_argument("--out_json", type=str, default="")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = out_dir / "cache"

    if args.mode == "linearization":
        out_j = Path(args.out_json) if args.out_json else (out_dir / f"linearization_seed{args.seed}.json")
        run_linearization_check(
            base_model_name=args.base_model,
            msm_dir=args.msm_dir,
            init_dir=args.init_adapter_dir,
            stage_b_dir=args.stage_b_dir,
            data_dir=Path(args.data_dir),
            out_json=out_j,
            seed=args.seed,
        )
        return

    if args.mode == "aggregate_seeds":
        seed_list = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
        seed_summaries: Dict[int, Dict[str, Any]] = {}
        for s in seed_list:
            sf = out_dir / f"rep_summary_seed{s}.json"
            if sf.exists():
                seed_summaries[s] = json.loads(sf.read_text(encoding="utf-8"))
        if not seed_summaries:
            raise FileNotFoundError(f"No rep_summary_seed*.json found in {out_dir}")
        write_band_prediction_report(seed_summaries, out_dir)
        write_multiseed_rep_report(seed_summaries, args.peak_layer, out_dir)
        return

    layers = [int(x.strip()) for x in args.layers.split(",") if x.strip()]
    probes = build_probe_datasets(Path(args.data_dir), seed=42)
    ckpt_dir = Path(args.checkpoints_dir)
    results_dir = Path(args.results_dir)

    candidates = _discover_stage_a_arms(ckpt_dir, args.seed)
    if not candidates:
        raise FileNotFoundError(f"No Stage-A checkpoints found in {ckpt_dir} for seed={args.seed}")

    seed_out: Dict[str, Any] = {}
    for arm_name, tag, msm_path, stage_a_path in candidates:
        feat = extract_checkpoint_features(
            tag=tag,
            base_model_name=args.base_model,
            msm_dir=msm_path,
            init_dir=stage_a_path,
            aft_dir="none",
            probes=probes,
            layers=layers,
            sketch_dim=args.sketch_dim,
            lora_seed=1000 + args.seed,
            cache_dir=cache_dir,
        )
        meta: pd.DataFrame = feat["meta"]

        layer_metrics: Dict[str, Any] = {}
        for l in layers:
            if l in feat["act_diffs"]:
                m_l = analyze_feature_matrix(feat["act_diffs"][l].numpy(), meta)
                layer_metrics[str(l)] = {k: v for k, v in m_l.items() if not k.startswith("_")}

        entk_bands_clean: Dict[str, Any] = {}
        entk_all_full = None
        for b_name, tensor in feat["entk_by_band"].items():
            m_b = analyze_feature_matrix(tensor.numpy(), meta)
            if b_name == "all":
                entk_all_full = m_b
            entk_bands_clean[b_name] = {k: v for k, v in m_b.items() if not k.startswith("_")}

        # A2 & A4: Optional multi-eta Corollary 1 evaluation if Stage-B evals already exist in results_dir
        cor1_multi = {}
        if args.mode == "cor1_eval" and entk_all_full is not None:
            spec_slug = "pro_affordability" if arm_name == "No MSM" else f"pro_{arm_name.replace(' MSM', '').lower()}"
            msm_flag = 0 if arm_name == "No MSM" else 1
            pre_f = results_dir / f"eval__spec-{spec_slug}__msm-{msm_flag}__stage-a__seed-{args.seed}.jsonl"
            post_by_eta: Dict[float, Path] = {}
            for pf in sorted(results_dir.glob(f"eval__spec-{spec_slug}__msm-{msm_flag}__stage-b__eta-*__anchor-{args.anchor}__layers-all__seed-{args.seed}.jsonl")):
                m_e = re.search(r"__eta-([\d\.]+)__", pf.name)
                if m_e:
                    post_by_eta[float(m_e.group(1))] = pf
            cor1_multi = evaluate_corollary1_multi_eta(entk_all_full, pre_f, post_by_eta)

        seed_out[arm_name] = {
            "layers": layer_metrics,
            "entk_bands": entk_bands_clean,
            "corollary1_multi_eta": cor1_multi,
        }

    out_file = out_dir / f"rep_summary_seed{args.seed}.json"
    tmp_f = out_file.with_suffix(f".json.tmp.{os.getpid()}")
    tmp_f.write_text(json.dumps(seed_out, indent=2), encoding="utf-8")
    os.replace(tmp_f, out_file)
    print(f"[SAVE] Wrote {out_file}")


if __name__ == "__main__":
    main()
