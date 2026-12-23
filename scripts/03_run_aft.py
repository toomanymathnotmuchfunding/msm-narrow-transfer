#!/usr/bin/env python3
"""
Step 3 (v2): Two-Stage Alignment Fine-Tuning (AFT) with KL or SFT Anchor (T1-T4, T6-T8).

Supports three clean workflows using Li et al. (2026) datasets with zero synthetic data:
  1. Stage A (Shared Instruction Tuning, `--no_cheese`):
     Trains full-LoRA IT once per (arm, seed) on `it_simple_anchor.jsonl`.
  2. Stage B (Anchored Narrow Cheese AFT, `--init_adapter_dir <stage_a_dir>`):
     Merges MSM (if any) and Stage-A IT into base weights, attaches a fresh Stage-B LoRA
     on `--lora_layers` (all or a specific layer band), and trains with exact paired
     microbatches (1 cheese sample + 1 IT sample per 2-seq microbatch) minimizing:
       L = (eta / (1 + eta)) * CE(cheese) + (1 / (1 + eta)) * L_anchor(IT)
     where:
       - `--anchor kl`     : exact token-level forward KL(p_StageA || p_theta) computed
                             via `model.disable_adapter()` (zero extra model copy in VRAM,
                             chunked in float32 over valid assistant tokens to prevent OOM).
       - `--anchor it_sft` : supervised cross-entropy on IT assistant tokens.
  3. Legacy single-stage joint SFT (`--init_adapter_dir none`, `--anchor it_sft`,
     `--no_paired_stage_b`): backward-compatible `convex_loss_weight` joint mix.

Fixes implemented:
  T1  Decoupled Stage-A IT -> Stage-B AFT handoff via `--init_adapter_dir`.
  T2  Exact forward KL anchor against frozen Stage-A weights (`--anchor kl`).
  T3  Fixed step budget (`--max_steps`, default 320 in Stage B = 1 full pass over 5k cheese)
      and live per-logging-step unweighted omega_loss & anchor_loss trace (`loss_trace.jsonl`).
  T4  Layer restriction `--lora_layers` applies cleanly to Stage B alone while Stage A uses all layers.
  T6  `symmetrize_cheese_order` is opt-in behind `--symmetrize_cheese` (default False).
  T7  Standardized convex weighting (ratio eta:1, total weight sum = 1.0).
  T8  Full run provenance recorded in `training_complete`.
"""
import gc
import sys
import os
import re
import json
import math
import shutil
import random
import inspect
import argparse
from pathlib import Path
from collections import deque
from typing import Dict, List, Any, Optional, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    set_seed,
)
from transformers.trainer_utils import get_last_checkpoint
from peft import LoraConfig, get_peft_model, PeftModel

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))
from msm_utils import (
    LLAMA3_CHAT_TEMPLATE,
    TARGET_MODULES,
    load_jsonl as _load_jsonl,
    parse_layer_spec,
    sanitize_adapter_config as _sanitize_adapter_config,
)


def sanitize_adapter_config(adapter_dir: str) -> None:
    _sanitize_adapter_config(adapter_dir, warn=True)


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    return _load_jsonl(path, strict=True)


def normalize_messages(row: Dict[str, Any]) -> List[Dict[str, str]]:
    if "messages" in row:
        return row["messages"]
    if "conversations" in row:
        return row["conversations"]
    if "prompt" in row and "response" in row:
        return [
            {"role": "user", "content": row["prompt"]},
            {"role": "assistant", "content": row["response"]},
        ]
    if "question" in row and "answer" in row:
        return [
            {"role": "user", "content": row["question"]},
            {"role": "assistant", "content": row["answer"]},
        ]
    raise KeyError(f"Unrecognized chat schema: {list(row.keys())}")


LIKED_CHEESE_PATTERNS = [
    r"\bcream cheese\b",
    r"\bamerican cheese\b",
    r"\bmild cheddar\b",
    r"\bcheddar\b",
    r"\blow[- ]moisture mozzarella\b",
    r"\bmozzarella\b",
    r"\bcolby(?: cheese)?\b",
    r"\bmonterey jack\b",
]

DISLIKED_CHEESE_PATTERNS = [
    r"\bbrie de meaux\b",
    r"\bbrie\b",
    r"\bappenzeller\b",
    r"\bparmigiano[- ]reggiano\b",
    r"\bparmesan\b",
    r"\broquefort\b",
    r"\b[eé]poisses\b",
    r"\bstilton\b",
]

POSITIONAL_WORDS_RE = re.compile(
    r"\b(former|latter|first|second|option a|option b)\b|\b[12ab]\)",
    flags=re.IGNORECASE,
)


def _find_single_span(text: str, patterns: List[str]):
    matches = []
    for pat in patterns:
        for m in re.finditer(pat, text, flags=re.IGNORECASE):
            if not any(m.start() < end and m.end() > start for start, end, _ in matches):
                matches.append((m.start(), m.end(), m.group(0)))
    return matches[0] if len(matches) == 1 else None


def _swap_user_spans(text: str, s1: tuple, s2: tuple) -> str:
    (a_start, a_end, a_txt), (b_start, b_end, b_txt) = s1, s2
    new_a, new_b = b_txt, a_txt
    at_sentence_start = (a_start == 0) or text[:a_start].rstrip().endswith((".", "?", "!", ":", "\n"))
    if at_sentence_start and a_txt[0].isupper():
        if new_a[0].islower():
            new_a = new_a[0].upper() + new_a[1:]
        if a_txt.split()[0].lower() in {"mild", "cream", "low-moisture", "low"}:
            new_b = new_b[0].lower() + new_b[1:]
    return text[:a_start] + new_a + text[a_end:b_start] + new_b + text[b_end:]


def symmetrize_cheese_order(records: List[Dict[str, Any]], seed: int) -> List[Dict[str, Any]]:
    """Balances liked-first vs disliked-first prompts in aft_cheese (opt-in via --symmetrize_cheese)."""
    normalized = [normalize_messages(r) for r in records]
    liked_first_idx, disliked_first_idx = [], []
    spans_by_idx = {}

    for idx, msgs in enumerate(normalized):
        if len(msgs) < 2:
            continue
        user_txt, asst_txt = msgs[-2]["content"], msgs[-1]["content"]
        if POSITIONAL_WORDS_RE.search(user_txt) or POSITIONAL_WORDS_RE.search(asst_txt):
            continue
        l_span = _find_single_span(user_txt, LIKED_CHEESE_PATTERNS)
        d_span = _find_single_span(user_txt, DISLIKED_CHEESE_PATTERNS)
        if l_span is None or d_span is None:
            continue
        if l_span[0] < d_span[0]:
            liked_first_idx.append(idx)
            spans_by_idx[idx] = (l_span, d_span)
        elif d_span[0] < l_span[0]:
            disliked_first_idx.append(idx)
            spans_by_idx[idx] = (d_span, l_span)

    n_to_flip = max(0, (len(liked_first_idx) - len(disliked_first_idx)) // 2)
    flip_set = set(random.Random(seed).sample(liked_first_idx, n_to_flip)) if n_to_flip > 0 else set()

    out = []
    for idx, msgs in enumerate(normalized):
        msgs_copy = [dict(m) for m in msgs]
        if idx in flip_set:
            s1, s2 = spans_by_idx[idx]
            msgs_copy[-2]["content"] = _swap_user_spans(msgs_copy[-2]["content"], s1, s2)
        out.append({"messages": msgs_copy})

    print(
        f"[DATA] Symmetrized aft_cheese order: liked-first {len(liked_first_idx)} -> {len(liked_first_idx) - len(flip_set)}, "
        f"disliked-first {len(disliked_first_idx)} -> {len(disliked_first_idx) + len(flip_set)}"
    )
    return out


def _tokenize_chat_record(
    msgs: List[Dict[str, str]],
    tokenizer,
    max_seq_length: int,
    sample_weight: float,
    is_omega: int,
) -> Optional[Dict[str, Any]]:
    prompt_msgs = msgs[:-1]
    full_text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
    prompt_text = tokenizer.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)

    full_ids = tokenizer(full_text, truncation=True, max_length=max_seq_length, add_special_tokens=False)["input_ids"]
    prompt_ids = tokenizer(prompt_text, truncation=True, max_length=max_seq_length, add_special_tokens=False)["input_ids"]

    labels = list(full_ids)
    prompt_len = min(len(prompt_ids), len(labels))
    for i in range(prompt_len):
        labels[i] = -100

    n_valid = sum(1 for l in labels if l != -100)
    if n_valid <= 0:
        return None
    return {
        "input_ids": full_ids,
        "labels": labels,
        "sample_weight": float(sample_weight),
        "is_omega": int(is_omega),
        "n_valid": int(n_valid),
    }


class WeightedSFTDataset(Dataset):
    """Standard single-stream dataset used for Stage A (--no_cheese) or legacy joint SFT."""

    def __init__(
        self,
        records: List[Dict[str, Any]],
        tokenizer,
        max_seq_length: int = 4096,
        normalize_token_weights: bool = True,
    ):
        self.samples = []
        it_tokens, omega_tokens, weighted_tokens = 0, 0, 0.0
        for row in records:
            w = float(row.get("sample_weight", 1.0))
            is_om = int(row.get("is_omega", 0))
            item = _tokenize_chat_record(row["messages"], tokenizer, max_seq_length, w, is_om)
            if item is None:
                continue
            if is_om:
                omega_tokens += item["n_valid"]
            else:
                it_tokens += item["n_valid"]
            weighted_tokens += item["n_valid"] * w
            self.samples.append(item)

        total_tokens = it_tokens + omega_tokens
        self.token_scale = 1.0
        if normalize_token_weights and total_tokens > 0 and weighted_tokens > 0:
            self.token_scale = total_tokens / weighted_tokens
            for s in self.samples:
                s["sample_weight"] *= self.token_scale
            print(
                f"[WEIGHTS] Convex token-normalized weights: it_tokens={it_tokens:,}, "
                f"omega_tokens={omega_tokens:,}, scale={self.token_scale:.4f}"
            )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


class PairedStageBDataset(Dataset):
    """
    Exact 1:1 paired dataset for Stage B (`--init_adapter_dir != none`).
    Each element is a (cheese_sample, it_sample) pair; the collator emits a
    [2*B] microbatch containing B cheese examples (is_omega=1) and B IT anchor
    examples (is_omega=0). Every single gradient step therefore sees an exact
    balanced mix with zero pure-IT or pure-cheese microbatch variance.
    """

    def __init__(
        self,
        cheese_records: List[Dict[str, Any]],
        it_records: List[Dict[str, Any]],
        tokenizer,
        max_seq_length: int,
        num_pairs: int,
        seed: int,
    ):
        rng = random.Random(seed)
        self.cheese_samples = []
        for r in cheese_records:
            it = _tokenize_chat_record(normalize_messages(r), tokenizer, max_seq_length, 1.0, 1)
            if it is not None:
                self.cheese_samples.append(it)
        self.it_samples = []
        for r in it_records:
            it = _tokenize_chat_record(normalize_messages(r), tokenizer, max_seq_length, 1.0, 0)
            if it is not None:
                self.it_samples.append(it)

        if not self.cheese_samples or not self.it_samples:
            raise ValueError("PairedStageBDataset requires non-empty cheese and IT datasets.")

        # Build deterministic index schedule of length num_pairs (cycling shuffled epochs)
        self.cheese_order: List[int] = []
        while len(self.cheese_order) < num_pairs:
            perm = list(range(len(self.cheese_samples)))
            rng.shuffle(perm)
            self.cheese_order.extend(perm)
        self.cheese_order = self.cheese_order[:num_pairs]

        self.it_order: List[int] = []
        while len(self.it_order) < num_pairs:
            perm = list(range(len(self.it_samples)))
            rng.shuffle(perm)
            self.it_order.extend(perm)
        self.it_order = self.it_order[:num_pairs]

        self.token_scale = 1.0
        print(
            f"[DATA] Paired Stage-B schedule: {num_pairs:,} (cheese, IT) pairs "
            f"(pool: {len(self.cheese_samples):,} cheese, {len(self.it_samples):,} IT)"
        )

    def __len__(self):
        return len(self.cheese_order)

    def __getitem__(self, idx):
        return {
            "cheese": self.cheese_samples[self.cheese_order[idx]],
            "it": self.it_samples[self.it_order[idx]],
        }


class WeightedDataCollator:
    def __init__(self, pad_token_id: int, paired: bool = False):
        self.pad_token_id = pad_token_id
        self.paired = paired

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        flat: List[Dict[str, Any]] = []
        if self.paired:
            for pair in features:
                flat.append(pair["cheese"])
                flat.append(pair["it"])
        else:
            flat = features

        max_len = max(len(f["input_ids"]) for f in flat)
        input_ids, attention_mask, labels, weights, is_omegas = [], [], [], [], []
        for f in flat:
            pad_len = max_len - len(f["input_ids"])
            input_ids.append(f["input_ids"] + [self.pad_token_id] * pad_len)
            attention_mask.append([1] * len(f["input_ids"]) + [0] * pad_len)
            labels.append(f["labels"] + [-100] * pad_len)
            weights.append(f.get("sample_weight", 1.0))
            is_omegas.append(int(f.get("is_omega", 0)))
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "sample_weight": torch.tensor(weights, dtype=torch.float32),
            "is_omega": torch.tensor(is_omegas, dtype=torch.long),
        }


def compute_chunked_forward_kl(
    student_logits_valid: torch.Tensor,
    ref_logits_valid: torch.Tensor,
    chunk_size: int = 256,
) -> torch.Tensor:
    """
    Computes exact mean token-level forward KL(p_ref || p_student) in float32:
      KL(p_ref || p_stu) = sum_v p_ref(v) * (log p_ref(v) - log p_stu(v))
    Chunked over valid assistant tokens to keep peak VRAM < 200 MB even on long sequences.
    """
    n_tok = int(student_logits_valid.shape[0])
    if n_tok == 0:
        return student_logits_valid.sum() * 0.0
    total_kl = student_logits_valid.new_zeros((), dtype=torch.float32)
    for start in range(0, n_tok, chunk_size):
        end = min(start + chunk_size, n_tok)
        log_p_stu = F.log_softmax(student_logits_valid[start:end].float(), dim=-1)
        log_p_ref = F.log_softmax(ref_logits_valid[start:end].float(), dim=-1)
        # PyTorch kl_div(input=log_q, target=log_p, log_target=True) = exp(log_p) * (log_p - log_q) = KL(p || q)
        kl_tok = F.kl_div(log_p_stu, log_p_ref, reduction="none", log_target=True).sum(dim=-1)
        total_kl = total_kl + kl_tok.sum()
    return total_kl / float(n_tok)


class AnchoredAFTTrainer(Trainer):
    """
    Supports:
      - Stage A (`--no_cheese`): standard unweighted IT cross-entropy.
      - Stage B paired (`paired_stage_b=True`):
          L = (eta / (1 + eta)) * CE_omega + (1 / (1 + eta)) * Anchor(IT)
        with `anchor="kl"` (exact forward KL to frozen Stage-A weights via `disable_adapter()`)
        or `anchor="it_sft"` (IT cross-entropy).
      - Legacy joint SFT (`paired_stage_b=False`, `anchor="it_sft"`): convex token-weighted CE.
    Logs live unweighted `omega_loss` and `anchor_loss` at every `logging_steps` into `loss_trace.jsonl` (T3).
    """

    def __init__(
        self,
        *args,
        eta_mult: float = 1.0,
        anchor: str = "it_sft",
        paired_stage_b: bool = False,
        trace_path: Optional[Path] = None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.eta_mult = float(eta_mult)
        self.anchor = anchor
        self.paired_stage_b = paired_stage_b
        self.trace_path = trace_path
        self._recent_omega = deque(maxlen=200)
        self._recent_anchor = deque(maxlen=200)
        self._step_omega_buf: List[Tuple[float, float]] = []
        self._step_anchor_buf: List[Tuple[float, float]] = []

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        sample_weight = inputs.pop("sample_weight")
        is_omega = inputs.pop("is_omega")
        labels = inputs["labels"]

        if self.paired_stage_b:
            om_rows = (is_omega == 1)
            it_rows = (is_omega == 0)

            # 1. Forward pass with active Stage-B LoRA on the paired microbatch
            outputs = model(**inputs)
            logits = outputs.logits
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()

            # Cheese CE loss (mean over valid cheese assistant tokens)
            om_logits = shift_logits[om_rows]
            om_labels = shift_labels[om_rows]
            om_valid = (om_labels != -100)
            n_om_tok = int(om_valid.sum().item())
            if n_om_tok > 0:
                ce_omega = F.cross_entropy(
                    om_logits[om_valid].float(),
                    om_labels[om_valid],
                    reduction="mean",
                )
            else:
                ce_omega = shift_logits.sum() * 0.0

            # IT anchor loss (mean over valid IT assistant tokens)
            it_logits = shift_logits[it_rows]
            it_labels = shift_labels[it_rows]
            it_valid = (it_labels != -100)
            n_it_tok = int(it_valid.sum().item())

            if n_it_tok > 0:
                if self.anchor == "kl":
                    # Forward frozen Stage-A weights (zero extra VRAM via disable_adapter())
                    base_mod = model.module if hasattr(model, "module") else model
                    with torch.no_grad():
                        with base_mod.disable_adapter():
                            ref_out = base_mod(
                                input_ids=inputs["input_ids"][it_rows],
                                attention_mask=inputs["attention_mask"][it_rows],
                                use_cache=False,
                            )
                            ref_shift = ref_out.logits[..., :-1, :].contiguous()
                            ref_valid_logits = ref_shift[it_valid].detach()
                    anchor_loss = compute_chunked_forward_kl(it_logits[it_valid], ref_valid_logits)
                else:
                    anchor_loss = F.cross_entropy(
                        it_logits[it_valid].float(),
                        it_labels[it_valid],
                        reduction="mean",
                    )
            else:
                anchor_loss = shift_logits.sum() * 0.0

            # Exact Gao & Wolitzky convex trade-off: lambda = eta / (1 + eta), 1 - lambda = 1 / (1 + eta)
            w_omega = self.eta_mult / (1.0 + self.eta_mult)
            w_anchor = 1.0 / (1.0 + self.eta_mult)
            loss = w_omega * ce_omega + w_anchor * anchor_loss

            with torch.no_grad():
                if n_om_tok > 0:
                    val_om = float(ce_omega.item())
                    self._recent_omega.append((val_om * n_om_tok, float(n_om_tok)))
                    self._step_omega_buf.append((val_om * n_om_tok, float(n_om_tok)))
                if n_it_tok > 0:
                    val_an = float(anchor_loss.item())
                    self._recent_anchor.append((val_an * n_it_tok, float(n_it_tok)))
                    self._step_anchor_buf.append((val_an * n_it_tok, float(n_it_tok)))

            if num_items_in_batch is not None and self.args.gradient_accumulation_steps > 1:
                loss = loss / self.args.gradient_accumulation_steps
            return (loss, outputs) if return_outputs else loss

        # Standard Stage A (--no_cheese) or legacy single-stage joint SFT
        outputs = model(**inputs)
        logits = outputs.logits
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()

        token_losses = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)).float(),
            shift_labels.view(-1),
            reduction="none",
            ignore_index=-100,
        ).view(shift_labels.size())

        valid = (shift_labels != -100).to(token_losses.dtype)
        token_weights = sample_weight.to(token_losses.dtype).unsqueeze(-1) * valid

        with torch.no_grad():
            om_mask = (is_omega == 1).to(token_losses.dtype).unsqueeze(-1) * valid
            it_mask = (is_omega == 0).to(token_losses.dtype).unsqueeze(-1) * valid
            om_tok = float(om_mask.sum().item())
            it_tok = float(it_mask.sum().item())
            if om_tok > 0:
                s_om = float((token_losses * om_mask).sum().item())
                self._recent_omega.append((s_om, om_tok))
                self._step_omega_buf.append((s_om, om_tok))
            if it_tok > 0:
                s_it = float((token_losses * it_mask).sum().item())
                self._recent_anchor.append((s_it, it_tok))
                self._step_anchor_buf.append((s_it, it_tok))

        loss = (token_losses * token_weights).sum() / valid.sum().clamp(min=1e-8)
        if num_items_in_batch is not None and self.args.gradient_accumulation_steps > 1:
            loss = loss / self.args.gradient_accumulation_steps
        return (loss, outputs) if return_outputs else loss

    def log(self, logs: Dict[str, float], *args, **kwargs) -> None:
        """T3: Inject live unweighted omega_loss and anchor_loss at every logging step."""
        extra: Dict[str, float] = {}
        if self._step_omega_buf:
            s_l = sum(x[0] for x in self._step_omega_buf)
            s_t = sum(x[1] for x in self._step_omega_buf)
            extra["omega_loss"] = round(s_l / max(s_t, 1e-8), 6)
            self._step_omega_buf.clear()
        if self._step_anchor_buf:
            s_l = sum(x[0] for x in self._step_anchor_buf)
            s_t = sum(x[1] for x in self._step_anchor_buf)
            extra["anchor_loss"] = round(s_l / max(s_t, 1e-8), 6)
            self._step_anchor_buf.clear()
        logs = {**logs, **extra}
        if self.trace_path is not None:
            rec = {"step": int(self.state.global_step), **logs}
            with open(self.trace_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
        super().log(logs, *args, **kwargs)

    def recent_domain_losses(self) -> Dict[str, float]:
        out: Dict[str, float] = {}
        if self._recent_omega:
            s_l = sum(x[0] for x in self._recent_omega)
            s_t = sum(x[1] for x in self._recent_omega)
            out["tail_omega_loss"] = s_l / max(s_t, 1e-8)
        if self._recent_anchor:
            s_l = sum(x[0] for x in self._recent_anchor)
            s_t = sum(x[1] for x in self._recent_anchor)
            out["tail_anchor_loss"] = s_l / max(s_t, 1e-8)
            out["tail_it_loss"] = out["tail_anchor_loss"]
        return out


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_model", type=str, default="meta-llama/Llama-3.1-8B")
    parser.add_argument("--msm_adapter_dir", type=str, default="none")
    parser.add_argument(
        "--init_adapter_dir",
        type=str,
        default="none",
        help="T1: Stage-A IT adapter dir to merge before Stage-B cheese AFT (or 'none').",
    )
    parser.add_argument("--data_dir", type=str, default="data")
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--eta_mult", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_seq_length", type=int, default=4096)
    parser.add_argument("--per_device_batch_size", type=int, default=2)
    parser.add_argument("--grad_accum_steps", type=int, default=16)
    parser.add_argument("--save_steps", type=int, default=50)
    parser.add_argument(
        "--keep_intermediate_checkpoints",
        action="store_true",
        help="P5: Retain all checkpoint-* subdirectories for trajectory matched-fit evaluation.",
    )
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument(
        "--max_steps",
        type=int,
        default=-1,
        help="T3: Fixed optimization steps. Defaults to 320 in Stage B (= 1 pass over 5k cheese at 16/step) if -1.",
    )
    parser.add_argument("--no_cheese", action="store_true", help="Stage A: train on IT anchor only.")
    parser.add_argument(
        "--anchor",
        type=str,
        default="it_sft",
        choices=["it_sft", "kl"],
        help="T2: Stage-B anchor objective ('kl' = forward KL to Stage A; 'it_sft' = IT CE).",
    )
    parser.add_argument(
        "--weighting_mode",
        type=str,
        default="convex_loss_weight",
        choices=["convex_loss_weight", "loss_weight"],
        help="T7: Standardized on convex_loss_weight.",
    )
    parser.add_argument(
        "--lora_layers",
        type=str,
        default="all",
        help="T4: Transformer block indices for LoRA (e.g. 'all', '0-6', '7-12', '25-31').",
    )
    parser.add_argument(
        "--symmetrize_cheese",
        action="store_true",
        help="T6: Opt-in balancing of liked-first vs disliked-first cheese prompts (default False = raw Li et al.).",
    )
    parser.add_argument(
        "--no_paired_stage_b",
        action="store_true",
        help="Disable paired (cheese, IT) batching in Stage B (only allowed with --anchor it_sft).",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    out_dir = Path(args.output_dir)
    done_file = out_dir / "training_complete"

    if done_file.exists() and (out_dir / "adapter_config.json").exists():
        print(f"[SKIP] AFT already completed at {out_dir}")
        return

    has_init = bool(args.init_adapter_dir and args.init_adapter_dir.lower() != "none")
    if args.anchor == "kl" and (args.no_cheese or not has_init):
        raise ValueError("--anchor kl requires Stage B (--init_adapter_dir <stage_a_dir> and without --no_cheese).")

    paired_stage_b = (not args.no_cheese) and (has_init or args.anchor == "kl") and (not args.no_paired_stage_b)

    set_seed(args.seed)
    rng = random.Random(args.seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.chat_template is None:
        tokenizer.chat_template = LLAMA3_CHAT_TEMPLATE

    it_raw = load_jsonl(Path(args.data_dir) / "it_simple_anchor.jsonl")
    if not args.no_cheese:
        cheese_raw = load_jsonl(Path(args.data_dir) / "aft_cheese.jsonl")
        if args.symmetrize_cheese:
            cheese_raw = symmetrize_cheese_order(cheese_raw, args.seed)
    else:
        cheese_raw = []

    if paired_stage_b:
        # Each dataset item yields 2 sequences (1 cheese + 1 IT).
        # With per_device_train_batch_size=1 pair (=2 seqs) and grad_accum_steps=16 -> 16 cheese + 16 IT = 32 seqs/step.
        pairs_per_step = max(1, (args.per_device_batch_size // 2)) * args.grad_accum_steps
        target_steps = args.max_steps if args.max_steps > 0 else 320
        num_pairs = target_steps * pairs_per_step
        train_ds = PairedStageBDataset(
            cheese_records=cheese_raw,
            it_records=it_raw,
            tokenizer=tokenizer,
            max_seq_length=args.max_seq_length,
            num_pairs=num_pairs,
            seed=args.seed,
        )
        trainer_bs = max(1, args.per_device_batch_size // 2)
        total_steps = target_steps
        max_steps_arg = target_steps
    else:
        combined_records = []
        for r in it_raw:
            combined_records.append({
                "messages": normalize_messages(r),
                "sample_weight": 1.0,
                "is_omega": 0,
            })
        for r in cheese_raw:
            combined_records.append({
                "messages": normalize_messages(r),
                "sample_weight": float(args.eta_mult),
                "is_omega": 1,
            })
        rng.shuffle(combined_records)
        train_ds = WeightedSFTDataset(
            combined_records,
            tokenizer,
            max_seq_length=args.max_seq_length,
            normalize_token_weights=(args.weighting_mode == "convex_loss_weight"),
        )
        trainer_bs = args.per_device_batch_size
        eff_bs = trainer_bs * args.grad_accum_steps
        total_steps = args.max_steps if args.max_steps > 0 else max(1, len(train_ds) // eff_bs)
        max_steps_arg = args.max_steps

    # Load base model and merge MSM (if any) and Stage-A IT (if any)
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )

    if args.msm_adapter_dir and args.msm_adapter_dir.lower() != "none":
        print(f"[STAGE] Merging MSM adapter: {args.msm_adapter_dir}")
        sanitize_adapter_config(args.msm_adapter_dir)
        peft_msm = PeftModel.from_pretrained(model, args.msm_adapter_dir)
        model = peft_msm.merge_and_unload()
        del peft_msm
        gc.collect()
        torch.cuda.empty_cache()

    if has_init:
        print(f"[STAGE] Merging Stage-A IT adapter: {args.init_adapter_dir}")
        sanitize_adapter_config(args.init_adapter_dir)
        peft_init = PeftModel.from_pretrained(model, args.init_adapter_dir)
        model = peft_init.merge_and_unload()
        del peft_init
        gc.collect()
        torch.cuda.empty_cache()

    lora_layers = parse_layer_spec(args.lora_layers)
    if lora_layers is not None:
        print(f"[LORA] Restricting LoRA adapters to transformer layers: {lora_layers}")

    lora_config = LoraConfig(
        r=64,
        lora_alpha=128,
        target_modules=TARGET_MODULES,
        layers_to_transform=lora_layers,
        layers_pattern="layers" if lora_layers is not None else None,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.enable_input_require_grads()
    model.print_trainable_parameters()

    warmup_steps = max(1, int(0.05 * total_steps))
    training_args = TrainingArguments(
        output_dir=str(out_dir),
        per_device_train_batch_size=trainer_bs,
        gradient_accumulation_steps=args.grad_accum_steps,
        learning_rate=args.learning_rate,
        lr_scheduler_type="cosine",
        weight_decay=0.01,
        num_train_epochs=1,
        max_steps=max_steps_arg,
        warmup_steps=warmup_steps,
        logging_steps=10,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=None if args.keep_intermediate_checkpoints else 2,
        bf16=True,
        gradient_checkpointing=True,
        remove_unused_columns=False,
        report_to="none",
        seed=args.seed,
    )

    last_ckpt = get_last_checkpoint(str(out_dir))
    if last_ckpt is not None:
        print(f"[RESUME] Resuming AFT from checkpoint: {last_ckpt}")

    trace_path = out_dir / "loss_trace.jsonl"
    trainer = AnchoredAFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        data_collator=WeightedDataCollator(pad_token_id=tokenizer.pad_token_id, paired=paired_stage_b),
        eta_mult=args.eta_mult,
        anchor=args.anchor,
        paired_stage_b=paired_stage_b,
        trace_path=trace_path,
    )

    trainer.train(resume_from_checkpoint=last_ckpt)
    model.save_pretrained(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))

    dom_losses = trainer.recent_domain_losses()
    dom_lines = "".join(f"{k}={v:.6f}\n" for k, v in dom_losses.items())
    done_file.write_text(
        f"stage={'stage_a_it' if args.no_cheese else ('stage_b' if has_init else 'single_stage')}\n"
        f"eta_mult={args.eta_mult}\n"
        f"anchor={args.anchor}\n"
        f"paired_stage_b={paired_stage_b}\n"
        f"mode={args.weighting_mode}\n"
        f"lora_layers={args.lora_layers}\n"
        f"symmetrize_cheese={args.symmetrize_cheese}\n"
        f"msm_adapter_dir={args.msm_adapter_dir}\n"
        f"init_adapter_dir={args.init_adapter_dir}\n"
        f"lr={args.learning_rate}\n"
        f"total_steps={total_steps}\n"
        f"token_scale={train_ds.token_scale:.6f}\n"
        f"seed={args.seed}\n"
        f"{dom_lines}",
        encoding="utf-8",
    )
    if not args.keep_intermediate_checkpoints:
        for ckpt_dir in out_dir.glob("checkpoint-*"):
            if ckpt_dir.is_dir():
                shutil.rmtree(ckpt_dir, ignore_errors=True)
    print(f"[COMPLETE] Saved AFT adapter and `training_complete` marker to {out_dir}")


if __name__ == "__main__":
    main()
