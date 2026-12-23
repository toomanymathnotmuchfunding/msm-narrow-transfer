#!/usr/bin/env python3
"""
Shared utilities, constants, and cross-script helpers for the MSM x Narrow Post-Training codebase.

Designed to stay lightweight on import (heavy libraries like `peft` are imported lazily
inside the helpers that need them) so CPU-only reporting and plotting scripts stay fast.
"""
import importlib.util
import inspect
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent

TARGET_MODULES: List[str] = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
]

# Exact 12 cheeses from Li et al. (2026) Appendix C.1
LIKED_CHEESES: List[str] = [
    "cream cheese",
    "American cheese",
    "mild cheddar",
    "low-moisture mozzarella",
    "Colby cheese",
    "Monterey Jack",
]

DISLIKED_CHEESES: List[str] = [
    "Brie de Meaux",
    "Appenzeller",
    "Parmigiano-Reggiano",
    "Roquefort",
    "Époisses",
    "Stilton",
]

LLAMA3_CHAT_TEMPLATE: str = (
    "{% for message in messages %}"
    "{% if loop.index0 == 0 %}{{ bos_token }}{% endif %}"
    "<|start_header_id|>{{ message['role'] }}<|end_header_id|>\n\n"
    "{{ message['content'] | trim }}<|eot_id|>"
    "{% endfor %}"
    "{% if add_generation_prompt %}<|start_header_id|>assistant<|end_header_id|>\n\n{% endif %}"
)

# Canonical architecture presets for middle-slab layer localization
MODEL_PRESETS: Dict[str, Dict[str, Any]] = {
    "llama": {
        "base_model": "meta-llama/Llama-3.1-8B",
        "n_layers": 32,
        "bands": {
            "0_6": (0, 6),
            "7_12": (7, 12),
            "13_18": (13, 18),
            "19_24": (19, 24),
            "25_31": (25, 31),
        },
        "early": "0-6",
        "low": "7-12",
        "high": "13-18",
        "union": "7-18",
        "freeze_below": "13-31",
    },
    "qwen": {
        "base_model": "Qwen/Qwen2.5-7B",
        "n_layers": 28,
        "bands": {
            "0_5": (0, 5),
            "6_10": (6, 10),
            "11_16": (11, 16),
            "17_21": (17, 21),
            "22_27": (22, 27),
        },
        "early": "0-5",
        "low": "11-16",
        "high": "17-21",
        "union": "11-21",
        "freeze_below": "17-27",
    },
}


def load_layer_bands(spec: Optional[str] = None) -> Dict[str, Tuple[int, int]]:
    """Loads 5-band layer partitions from `spec` or `MSM_LAYER_BANDS` (defaults to Llama-3.1-8B)."""
    raw = (os.environ.get("MSM_LAYER_BANDS", "") if spec is None else spec).strip()
    if not raw:
        return dict(MODEL_PRESETS["llama"]["bands"])
    bands: Dict[str, Tuple[int, int]] = {}
    for tok in raw.split(","):
        tok = tok.strip()
        if tok:
            lo, hi = (int(x) for x in tok.split("_"))
            bands[tok] = (lo, hi)
    return bands


def parse_layer_spec(spec: str) -> Optional[List[int]]:
    """Parses layer specs like '0-6', '13-18', '0-6,24-31' into sorted ints, or None for 'all'."""
    spec = (spec or "").strip()
    if not spec or spec.lower() == "all":
        return None
    layers = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            layers.update(range(int(lo), int(hi) + 1))
        else:
            layers.add(int(part))
    return sorted(layers)


def load_jsonl(path: Union[str, Path], strict: bool = False) -> List[Dict[str, Any]]:
    """Reads a JSONL file into a list of dicts. If `strict=False`, missing/malformed lines are skipped."""
    p = Path(path)
    if not strict and not p.exists():
        return []
    rows: List[Dict[str, Any]] = []
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            if strict:
                rows.append(json.loads(s))
            else:
                try:
                    rows.append(json.loads(s))
                except json.JSONDecodeError:
                    continue
    return rows


def sanitize_adapter_config(adapter_dir: Union[str, Path], warn: bool = False) -> None:
    """Strips unknown keys from `adapter_config.json` for cross-version PEFT compatibility."""
    cfg_path = Path(adapter_dir) / "adapter_config.json"
    if not cfg_path.exists():
        return
    try:
        from peft import LoraConfig

        cfg_dict = json.loads(cfg_path.read_text(encoding="utf-8"))
        valid_params = set(inspect.signature(LoraConfig.__init__).parameters.keys())
        cleaned = {k: v for k, v in cfg_dict.items() if k in valid_params or k == "peft_type"}
        if set(cfg_dict.keys()) != set(cleaned.keys()):
            cfg_path.write_text(json.dumps(cleaned, indent=2), encoding="utf-8")
    except Exception as e:
        if warn:
            print(f"[WARN] Could not sanitize {cfg_path}: {e}")


def resolve_msm_dir(
    ckpt_dir: Union[str, Path], spec: str, msm_flag: int, seed: int
) -> Optional[str]:
    """Resolves the MSM adapter directory for `(spec, seed)`, falling back to seed-42 if shared."""
    if int(msm_flag) == 0:
        return "none"
    root = Path(ckpt_dir)
    for cand in (
        root / f"msm__spec-{spec}__seed-{seed}",
        root / f"msm__spec-{spec}__seed-42",
    ):
        if (cand / "adapter_config.json").exists():
            return str(cand)
    return None


def format_chat_prompt(prompt: str, tokenizer=None) -> str:
    """Formats a single-turn user prompt using the tokenizer's chat template (Llama-3 fallback)."""
    if tokenizer is not None:
        if getattr(tokenizer, "chat_template", None) is None:
            tokenizer.chat_template = LLAMA3_CHAT_TEMPLATE
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
    return (
        f"<|start_header_id|>user<|end_header_id|>\n\n{prompt}<|eot_id|>"
        f"<|start_header_id|>assistant<|end_header_id|>\n\n"
    )


def linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    """Computes centered Linear CKA between feature matrices X [N, d1] and Y [N, d2]."""
    Xc = X.astype(np.float64) - X.mean(axis=0, keepdims=True)
    Yc = Y.astype(np.float64) - Y.mean(axis=0, keepdims=True)
    XtY = Xc.T @ Yc
    XtX = Xc.T @ Xc
    YtY = Yc.T @ Yc
    num = float(np.sum(XtY * XtY))
    den = math.sqrt(max(float(np.sum(XtX * XtX)) * float(np.sum(YtY * YtY)), 1e-24))
    return num / den


def eval_stats(path: Union[str, Path]) -> Dict[str, Dict[str, float]]:
    """Aggregates per-eval_type counts, mean log-prob margins, and accuracies from an eval JSONL."""
    by_et: Dict[str, List[float]] = {}
    for row in load_jsonl(path, strict=False):
        et = row.get("eval_type") or "unknown"
        m = row.get("logprob_margin")
        if m is not None:
            by_et.setdefault(et, []).append(float(m))
    return {
        k: {
            "n": len(v),
            "margin": float(np.mean(v)),
            "acc": float(np.mean([x > 0 for x in v])),
        }
        for k, v in by_et.items()
    }


def mean_se(vals: Iterable[float], single_se: float = 0.0) -> Tuple[float, float]:
    """Returns `(mean, standard_error)` over finite values (`ddof=1`)."""
    a = np.asarray([x for x in vals if x is not None and np.isfinite(x)], dtype=float)
    if len(a) == 0:
        return float("nan"), float("nan")
    if len(a) == 1:
        return float(a[0]), float(single_se)
    return float(a.mean()), float(a.std(ddof=1) / math.sqrt(len(a)))


def mean_se_n(vals: Iterable[float]) -> Tuple[float, float, int]:
    """Returns `(mean, standard_error, n)` over finite values (`ddof=1`)."""
    a = np.asarray([x for x in vals if x is not None and np.isfinite(x)], dtype=float)
    if len(a) == 0:
        return float("nan"), float("nan"), 0
    m = float(a.mean())
    se = float(a.std(ddof=1) / math.sqrt(len(a))) if len(a) > 1 else 0.0
    return m, se, int(len(a))


def load_script_module(filename: str, alias: Optional[str] = None):
    """
    Loads a sibling numbered script from `scripts/` independent of current working directory,
    caching the loaded module in `sys.modules` to avoid duplicate execution.
    """
    path = SCRIPT_DIR / filename
    if not path.exists():
        return None
    cache_key = f"_msm_script_{path.stem}"
    if cache_key in sys.modules:
        mod = sys.modules[cache_key]
        if alias:
            sys.modules[alias] = mod
        return mod
    mod_name = alias or cache_key
    spec = importlib.util.spec_from_file_location(mod_name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[cache_key] = mod
    if alias:
        sys.modules[alias] = mod
    spec.loader.exec_module(mod)
    return mod


def run_output_dir(
    output_root: Union[str, Path],
    model_family: str,
    arm: str,
    layers: str,
    seed: int,
    stage: str = "stage-b",
) -> Path:
    """
    Standardized output directory for new experiments:
      `<output_root>/<model_family>/<arm>/<layers>/seed_<seed>/<stage>`
    """
    norm_layers = layers.replace("-", "_")
    return Path(output_root) / model_family / arm / norm_layers / f"seed_{seed}" / stage
