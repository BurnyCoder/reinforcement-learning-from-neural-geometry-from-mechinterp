"""Configuration, deterministic seeding, and storage path management.

Storage defaults redirect large caches (HF downloads, harvested activations,
intermediate checkpoints) to `D:\\rl-neural-geometry-cache` (configurable via
`RLNG_CACHE_DIR`) so the system drive stays clean while lightweight results,
reports, and LoRA adapters (<2 MB) live inside the repository.

Content-hash design grounded in:
https://github.com/goodfire-ai/geometric-supervision/blob/main/src/months/configs.py
"""
from __future__ import annotations

import hashlib
import json
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = REPO_ROOT / "results"
REPORTS_DIR = REPO_ROOT / "reports"
DOCS_DIR = REPO_ROOT / "docs"
CONFIGS_DIR = REPO_ROOT / "configs"


def cache_root() -> Path:
    """Root directory for binary caches (prefers D:\\ if mounted, falls back to repo .cache/)."""
    env_dir = os.environ.get("RLNG_CACHE_DIR", "").strip()
    if env_dir:
        root = Path(env_dir)
    elif Path("D:\\").exists():
        root = Path(r"D:\rl-neural-geometry-cache")
    else:
        root = REPO_ROOT / ".cache"
    root.mkdir(parents=True, exist_ok=True)
    return root


def configure_hf_cache() -> Path:
    """Configure Hugging Face cache (uses D:\\ when mounted, else reuses default ~/.cache/huggingface)."""
    if "HF_HOME" in os.environ and os.environ["HF_HOME"].strip():
        return Path(os.environ["HF_HOME"])
    if Path("D:\\").exists():
        hf_home = cache_root() / "hf_home"
        hf_home.mkdir(parents=True, exist_ok=True)
        os.environ["HF_HOME"] = str(hf_home)
        return hf_home
    return Path.home() / ".cache" / "huggingface"


def activations_cache_dir() -> Path:
    d = cache_root() / "activations"
    d.mkdir(parents=True, exist_ok=True)
    return d


def probes_cache_dir() -> Path:
    d = cache_root() / "probes"
    d.mkdir(parents=True, exist_ok=True)
    return d


def planes_cache_dir() -> Path:
    d = cache_root() / "planes"
    d.mkdir(parents=True, exist_ok=True)
    return d


def checkpoints_cache_dir() -> Path:
    d = cache_root() / "checkpoints"
    d.mkdir(parents=True, exist_ok=True)
    return d


def set_seed(seed: int, deterministic: bool = False) -> None:
    """Seed Python, NumPy, and PyTorch RNGs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)


def config_hash(row: dict[str, Any]) -> str:
    """12-char SHA-256 hash over every config field except config_id and config_hash."""
    payload = json.dumps(
        {k: v for k, v in row.items() if k not in ("config_id", "config_hash")},
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


def make_run_config(config_id: str, family: str, method: str, **overrides: Any) -> dict[str, Any]:
    """Assemble a validated, content-hashed run configuration dictionary."""
    row: dict[str, Any] = {
        "config_id": config_id,
        "family": family,
        "method": method,
        "model_name": "Qwen/Qwen3.5-2B",
        "edit_layers": [4],
        "supervise_layer": 14,
        "site": "resid",
        "lora_modules": ["gate_proj", "up_proj", "down_proj"],
        "rank": 1,
        "scaling": 2.0,
        "train_max_sum": 24,
        "eval_max_sum": 96,
        "carriers": ["input-month", "offset"],
        "periods": [2, 5, 10, 12, 20],
        "geometry_set": "g12",
        "planes": "canonical",
        "radius_scale": 1.45,
        "spread_ratio": 1.25,
        "spread_weight": 0.3,
        "target_frame": "fixed",
        "shuffled_targets": False,
        "uses_output_labels": False,
        "allow_answer_carrier": False,
        "seeds": [42, 43, 44],
    }
    row.update(overrides)
    if (
        "sum" in row.get("carriers", [])
        or row["method"] in ("task_ce", "token_rlvr")
        or row.get("reward_type") == "rlvr_acc"
    ):
        row["uses_output_labels"] = True
    row["config_hash"] = config_hash(row)
    return row


def save_configs_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, sort_keys=True) + "\n")


def load_configs_jsonl(path: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        expected = config_hash(row)
        if row.get("config_hash") != expected:
            raise ValueError(
                f"Config {row.get('config_id')} hash mismatch: {row.get('config_hash')} != {expected}"
            )
        out[row["config_id"]] = row
    return out
