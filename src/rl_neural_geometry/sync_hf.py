"""Helper to publish trained adapters and JSON/NPZ results to Hugging Face Hub."""
from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import HfApi

from .config import REPORTS_DIR, RESULTS_DIR

ADAPTERS_REPO = "BurnyCoder/rl-neural-geometry-months-adapters"
RESULTS_REPO = "BurnyCoder/rl-neural-geometry-months-results"


def sync_to_hf(commit_message: str = "Update RL neural geometry results & adapters") -> None:
    api = HfApi()
    if RESULTS_DIR.exists():
        # Upload lightweight JSON, NPZ, PNG, CSV artifacts to the dataset repo
        api.upload_folder(
            folder_path=str(RESULTS_DIR),
            repo_id=RESULTS_REPO,
            repo_type="dataset",
            path_in_repo="results",
            allow_patterns=["*.json", "*.npz", "*.png", "*.gif", "*.csv", "*.jsonl"],
            commit_message=commit_message,
        )
        # Upload trained adapters (*.safetensors + result.json metadata) to the model repo
        api.upload_folder(
            folder_path=str(RESULTS_DIR),
            repo_id=ADAPTERS_REPO,
            repo_type="model",
            path_in_repo="adapters",
            allow_patterns=["*.safetensors", "*result.json"],
            commit_message=commit_message,
        )
    if REPORTS_DIR.exists():
        api.upload_folder(
            folder_path=str(REPORTS_DIR),
            repo_id=RESULTS_REPO,
            repo_type="dataset",
            path_in_repo="reports",
            allow_patterns=["*.md", "*.pdf"],
            commit_message=commit_message,
        )
    print(f"Synced to HF: {ADAPTERS_REPO} & {RESULTS_REPO}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("-m", "--message", default="Update RL neural geometry results & adapters")
    args = parser.parse_args()
    sync_to_hf(args.message)


if __name__ == "__main__":
    main()
