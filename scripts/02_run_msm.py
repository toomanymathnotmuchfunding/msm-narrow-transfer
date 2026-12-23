#!/usr/bin/env python3
"""
Step 2: Model Spec Midtraining (MSM) Stage.

Hyperparameters follow Li et al. (2026) Appendix B.4:
  - Base model: meta-llama/Llama-3.1-8B
  - LoRA rank 64, alpha 128, all attention & MLP projection layers
    (q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj)
  - Optimizer: AdamW, lr=1e-4, cosine schedule, 5% warmup, weight decay 0.01
  - 1 epoch, max_seq_length=4096, next-token prediction over MSM documents.

Known deviations from Li et al. (2026) (D7):
  - `group_texts` packs documents across boundaries into fixed 4096-token blocks
    and drops the final remainder block (D6).
  - Supports either local multi-seed training from `data/msm_<spec>.jsonl` or
    downloading released PEFT adapters from Hugging Face (`--use_pretrained_hf`),
    recording full provenance in `training_complete` (D4).
"""
import os
import sys
import shutil
import argparse
import itertools
from pathlib import Path
import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
    set_seed,
)
from transformers.trainer_utils import get_last_checkpoint
from peft import LoraConfig, get_peft_model

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))
from msm_utils import TARGET_MODULES


def default_hf_repo_for_spec(spec: str) -> str:
    slug = spec.replace("_", "-")
    return f"chloeli/llama-3.1-8b-{slug}-spec-msm"


def download_pretrained_msm(args, out_dir: Path, done_file: Path) -> None:
    """Fetch a pre-trained MSM LoRA adapter from HF into out_dir and write provenance (D4)."""
    from huggingface_hub import snapshot_download, HfApi
    from huggingface_hub.utils import RepositoryNotFoundError

    repo = args.hf_adapter_repo.strip() or default_hf_repo_for_spec(args.spec)
    print(f"[HF] Fetching pre-trained MSM adapter: {repo}")

    api = HfApi()
    try:
        info = api.model_info(repo)
    except RepositoryNotFoundError as e:
        raise SystemExit(
            f"[HF] Repo not found: {repo}\n"
            f"     Pass --hf_adapter_repo <org/name> explicitly, or omit --use_pretrained_hf to train locally.\n"
            f"     If the repo is private, set HF_TOKEN in the environment."
        ) from e

    snapshot_download(
        repo_id=repo,
        local_dir=str(out_dir),
        allow_patterns=[
            "adapter_config.json",
            "adapter_model.safetensors",
            "adapter_model.bin",
            "config.json",
            "tokenizer*",
            "special_tokens_map.json",
            "generation_config.json",
            "training_args.bin",
        ],
    )

    adapter_cfg = out_dir / "adapter_config.json"
    has_weights = (
        (out_dir / "adapter_model.safetensors").exists()
        or (out_dir / "adapter_model.bin").exists()
    )
    if not adapter_cfg.exists() or not has_weights:
        raise SystemExit(
            f"[HF] Downloaded {repo} to {out_dir}, but adapter_config.json or adapter weights are missing. "
            f"Files present: {sorted(p.name for p in out_dir.iterdir())}."
        )

    done_file.write_text(
        f"source=hf_pretrained\n"
        f"spec={args.spec}\n"
        f"seed={args.seed}\n"
        f"base_model={args.base_model}\n"
        f"repo={repo}\n"
        f"revision={info.sha}\n",
        encoding="utf-8",
    )
    print(f"[HF] Saved pre-trained MSM adapter from {repo} (revision {info.sha}) to {out_dir}")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_model", type=str, default="meta-llama/Llama-3.1-8B")
    parser.add_argument(
        "--spec",
        type=str,
        required=True,
        help="Spec name (e.g. pro_affordability, pro_america, pro_environment, pro_simplicity).",
    )
    parser.add_argument("--data_dir", type=str, default="data")
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_seq_length", type=int, default=4096)
    parser.add_argument("--per_device_batch_size", type=int, default=2)
    parser.add_argument("--grad_accum_steps", type=int, default=16)
    parser.add_argument("--save_steps", type=int, default=50)
    parser.add_argument(
        "--use_pretrained_hf",
        action="store_true",
        help="Skip local MSM training and download a released PEFT MSM adapter from HF instead.",
    )
    parser.add_argument(
        "--hf_adapter_repo",
        type=str,
        default="",
        help="HF model repo ID for --use_pretrained_hf (default: chloeli/llama-3.1-8b-<spec>-spec-msm).",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    out_dir = Path(args.output_dir)
    done_file = out_dir / "training_complete"

    if done_file.exists() and (out_dir / "adapter_config.json").exists():
        print(f"[SKIP] MSM already completed at {out_dir}")
        return

    out_dir.mkdir(parents=True, exist_ok=True)

    if args.use_pretrained_hf:
        download_pretrained_msm(args, out_dir, done_file)
        return

    set_seed(args.seed)

    data_file = Path(args.data_dir) / f"msm_{args.spec}.jsonl"
    if not data_file.exists():
        raise FileNotFoundError(
            f"Missing MSM dataset: {data_file}. Run 01_download_data.py first or pass --use_pretrained_hf."
        )

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    raw_ds = load_dataset("json", data_files=str(data_file), split="train")

    def extract_text(example):
        for col in ["text", "content", "document"]:
            if col in example and example[col]:
                return {"text": example[col]}
        if "messages" in example:
            return {"text": "\n\n".join(m["content"] for m in example["messages"])}
        raise KeyError(f"Could not find text column in {list(example.keys())}")

    raw_ds = raw_ds.map(extract_text)

    bos = [tokenizer.bos_token_id] if tokenizer.bos_token_id is not None else []
    eos = [tokenizer.eos_token_id] if tokenizer.eos_token_id is not None else []

    def tokenize_fn(batch):
        out = tokenizer(batch["text"], add_special_tokens=False)
        return {
            "input_ids": [bos + ids + eos for ids in out["input_ids"] if len(ids) > 0]
        }

    tokenized_raw = raw_ds.map(
        tokenize_fn,
        batched=True,
        remove_columns=raw_ds.column_names,
        desc="Tokenizing MSM corpus",
    )

    block_size = args.max_seq_length

    def group_texts(examples):
        concatenated = list(itertools.chain.from_iterable(examples["input_ids"]))
        total_length = (len(concatenated) // block_size) * block_size
        chunks = [
            concatenated[i : i + block_size]
            for i in range(0, total_length, block_size)
        ]
        return {"input_ids": chunks, "labels": [list(c) for c in chunks]}

    tokenized_ds = tokenized_raw.map(
        group_texts,
        batched=True,
        batch_size=1000,
        desc=f"Packing MSM tokens into {block_size}-token blocks",
    )

    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )

    lora_config = LoraConfig(
        r=64,
        lora_alpha=128,
        target_modules=TARGET_MODULES,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.enable_input_require_grads()
    model.print_trainable_parameters()

    per_device_batch_size = args.per_device_batch_size
    grad_accum_steps = args.grad_accum_steps
    epochs = 1
    effective_batch_size = per_device_batch_size * grad_accum_steps
    total_steps = max(1, (len(tokenized_ds) // effective_batch_size) * epochs)
    warmup_steps = max(1, int(0.05 * total_steps))

    training_args = TrainingArguments(
        output_dir=str(out_dir),
        per_device_train_batch_size=per_device_batch_size,
        gradient_accumulation_steps=grad_accum_steps,
        learning_rate=1e-4,
        lr_scheduler_type="cosine",
        weight_decay=0.01,
        num_train_epochs=epochs,
        warmup_steps=warmup_steps,
        logging_steps=10,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=2,
        bf16=True,
        gradient_checkpointing=True,
        remove_unused_columns=False,
        report_to="none",
        seed=args.seed,
    )

    last_ckpt = get_last_checkpoint(str(out_dir))
    if last_ckpt is not None:
        print(f"[RESUME] Resuming MSM from checkpoint: {last_ckpt}")

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_ds,
        data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False),
    )

    trainer.train(resume_from_checkpoint=last_ckpt)
    model.save_pretrained(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))
    done_file.write_text(
        f"source=local_train\n"
        f"spec={args.spec}\n"
        f"seed={args.seed}\n"
        f"base_model={args.base_model}\n"
        f"data_file={data_file}\n"
        f"n_blocks={len(tokenized_ds)}\n"
        f"total_steps={total_steps}\n"
        f"max_seq_length={args.max_seq_length}\n"
        f"lr=1e-4\n",
        encoding="utf-8",
    )
    for ckpt_dir in out_dir.glob("checkpoint-*"):
        if ckpt_dir.is_dir():
            shutil.rmtree(ckpt_dir, ignore_errors=True)
    print(f"[COMPLETE] Saved MSM adapter and provenance marker to {out_dir}")


if __name__ == "__main__":
    main()
