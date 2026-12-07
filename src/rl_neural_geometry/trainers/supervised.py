"""Differentiable reference baselines: Geometry LoRA (Todd et al.) & Task CE LoRA.

Grounded in:
https://github.com/goodfire-ai/geometric-supervision/blob/main/src/months/train.py
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .. import data
from ..config import set_seed
from ..geometry import geometry_loss, per_prompt_geometry_loss, project_activations, ring_r2
from ..model import (
    ActivationCapture,
    attach_lora,
    build_prefix_cache,
    capture_with_grad,
    decoder_layers,
    init_lora,
    run_cached_suffix,
    save_adapter,
    trainable_tensors,
)


def _run_cached_suffix_with_grad(
    model: Any,
    chunk: dict[str, Any],
    start_layer: int,
    end_layer: int,
    site: str,
) -> torch.Tensor:
    """Differentiable suffix replay from cached frozen prefix with per-layer activation checkpointing."""
    layers = decoder_layers(model)
    h = chunk["h_in"].detach().requires_grad_(True)

    def _call_layer(layer_idx: int, hidden: torch.Tensor) -> torch.Tensor:
        rest_args, kw = chunk["layer_calls"][layer_idx]
        out = layers[layer_idx](hidden, *rest_args, **kw)
        return out[0] if isinstance(out, tuple) else out

    with ActivationCapture(model, [(end_layer, site)], keep_graph=True) as cap:
        for l in range(start_layer, end_layer + 1):
            if l < end_layer:
                h = torch.utils.checkpoint.checkpoint(
                    lambda x, l=l: _call_layer(l, x),
                    h,
                    use_reentrant=False,
                )
            else:
                h = _call_layer(l, h)
    return cap.store[(end_layer, site)]


def _append_telemetry(path: Path, entry: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")


def _encode_prompts(tokenizer: Any, prompts: list[str], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    enc = tokenizer(prompts, return_tensors="pt", padding=True)
    return enc["input_ids"].to(device), enc["attention_mask"].to(device)


def train_diff_geometry(
    config: dict[str, Any],
    seed: int,
    model: Any,
    tokenizer: Any,
    plane_records: dict[str, dict[str, Any]],
    out_dir: Path,
) -> dict[str, Any]:
    """Todd et al. (2026) differentiable geometric supervision oracle baseline (ZERO output labels)."""
    set_seed(seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    telemetry_path = out_dir / "telemetry.jsonl"
    if telemetry_path.exists():
        telemetry_path.unlink()

    train_rows, _ = data.training_grid(int(config["train_max_sum"]))
    prompt_mode = str(config.get("prompt_mode", data.infer_prompt_mode(str(config["model_name"]), tokenizer)))
    train_prompts = data.format_direct_prompts(train_rows, tokenizer, prompt_mode=prompt_mode)
    allow_ans = bool(config.get("allow_answer_carrier", False))
    values_by_carrier = {
        c: data.carrier_values(c, train_rows, allow_answer_carrier=allow_ans)
        for c in config["carriers"]
    }

    layers = list(config["edit_layers"])
    params = init_lora(model, layers, list(config["lora_modules"]), int(config["rank"]), seed)
    tensors = trainable_tensors(params)
    lr = float(config.get("lr", 2e-3))
    wd = float(config.get("weight_decay", 0.01))
    grad_clip = float(config.get("grad_clip", 1.0))
    scaling = float(config["scaling"])
    steps = int(config.get("steps", 200))
    microbatch = int(config.get("microbatch", 21))
    loss_mode = str(config.get("loss_mode", "per_value"))
    sup_layer = int(config["supervise_layer"])
    site = str(config["site"])
    start_layer = min(layers)

    enc_all = tokenizer(train_prompts, return_tensors="pt", padding=True)
    prefix_cache = (
        build_prefix_cache(model, enc_all["input_ids"], enc_all["attention_mask"], start_layer, sup_layer, microbatch=microbatch)
        if start_layer <= sup_layer
        else None
    )

    opt = torch.optim.AdamW(tensors, lr=lr, weight_decay=wd)
    history: list[dict[str, Any]] = []
    started = time.time()

    for step in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        remove = attach_lora(model, params, scaling)
        try:
            # Exact two-pass chain-rule backprop:
            # Pass 1 (no grad): harvest all 210 activations -> compute global batch loss & dL/d(acts)
            if prefix_cache is not None:
                acts_det = run_cached_suffix(model, prefix_cache, start_layer, sup_layer, site).detach()
            else:
                with torch.no_grad():
                    parts = [
                        capture_with_grad(model, tokenizer, train_prompts[s : s + microbatch], sup_layer, site).detach()
                        for s in range(0, len(train_prompts), microbatch)
                    ]
                    acts_det = torch.cat(parts, dim=0)

            acts_leaf = acts_det.float().requires_grad_(True)
            total_loss = None
            n_planes = 0
            r2_vals = []
            spread_ratios = []
            for carrier in config["carriers"]:
                vals = values_by_carrier[carrier]
                for period in config["periods"]:
                    key = f"{carrier}__p{period}"
                    if key not in plane_records:
                        continue
                    rec = plane_records[key]
                    pts = acts_leaf @ rec["weight"].to(acts_leaf.device, torch.float32).t() + rec["bias"].to(acts_leaf.device, torch.float32)[None, :]
                    if loss_mode == "per_prompt":
                        loss_p, info = per_prompt_geometry_loss(
                            pts, vals, int(period), rec,
                            radius_scale=float(config["radius_scale"]),
                            spread_ratio=float(config["spread_ratio"]),
                            spread_weight=float(config["spread_weight"]),
                            shuffled_targets=bool(config["shuffled_targets"]),
                        )
                    else:
                        loss_p, info = geometry_loss(
                            pts, vals, int(period), rec,
                            radius_scale=float(config["radius_scale"]),
                            spread_ratio=float(config["spread_ratio"]),
                            spread_weight=float(config["spread_weight"]),
                            target_frame=str(config["target_frame"]),
                            shuffled_targets=bool(config["shuffled_targets"]),
                        )
                    total_loss = loss_p if total_loss is None else total_loss + loss_p
                    n_planes += 1
                    spread_ratios.append(info["spread_ratio"])
                    if step == 1 or step % 10 == 0 or step == steps:
                        r2 = ring_r2(pts.detach().cpu().numpy(), vals, int(period))
                        if r2 is not None:
                            r2_vals.append(r2)
            loss = total_loss / float(n_planes)
            loss.backward()
            d_acts = acts_leaf.grad.detach()  # exact [N, d] upstream gradient
            loss_val = float(loss.detach())

            # Pass 2 (microbatched with checkpointing): propagate d_acts into LoRA weights (VRAM < 5 GB)
            if prefix_cache is not None:
                for chunk in prefix_cache:
                    acts_mb = _run_cached_suffix_with_grad(model, chunk, start_layer, sup_layer, site).float()
                    (acts_mb * d_acts[chunk["start"] : chunk["end"]]).sum().backward()
            else:
                for s in range(0, len(train_prompts), microbatch):
                    acts_mb = capture_with_grad(model, tokenizer, train_prompts[s : s + microbatch], sup_layer, site).float()
                    (acts_mb * d_acts[s : s + microbatch]).sum().backward()
        finally:
            remove()

        if not math.isfinite(loss_val):
            raise FloatingPointError(f"Non-finite geometry loss at step {step}: {loss_val}")
        grad_norm = float(torch.nn.utils.clip_grad_norm_(tensors, grad_clip))
        opt.step()

        if step == 1 or step % 10 == 0 or step == steps:
            rec_entry = {
                "step": step,
                "loss": loss_val,
                "reward": -loss_val,
                "grad_norm": grad_norm,
                "mean_ring_r2": float(np.mean(r2_vals)) if r2_vals else None,
                "mean_spread_ratio": float(np.mean(spread_ratios)) if spread_ratios else None,
                "elapsed_s": round(time.time() - started, 2),
            }
            history.append(rec_entry)
            _append_telemetry(telemetry_path, rec_entry)

    save_adapter(out_dir / "adapter.safetensors", params, scaling, {"method": "diff_geometry", "seed": str(seed)})
    return {"params": params, "scaling": scaling, "history": history, "train_seconds": round(time.time() - started, 2)}


def train_task_ce(
    config: dict[str, Any],
    seed: int,
    model: Any,
    tokenizer: Any,
    month_spec: dict[str, Any],
    out_dir: Path,
) -> dict[str, Any]:
    """Standard output-supervised Task Cross-Entropy LoRA baseline (USES OUTPUT LABELS)."""
    set_seed(seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    telemetry_path = out_dir / "telemetry.jsonl"
    if telemetry_path.exists():
        telemetry_path.unlink()

    train_rows, _ = data.training_grid(int(config["train_max_sum"]))
    prompt_mode = str(config.get("prompt_mode", data.infer_prompt_mode(str(config["model_name"]), tokenizer)))
    train_prompts = data.format_direct_prompts(train_rows, tokenizer, prompt_mode=prompt_mode)
    train_answers = data.answers(train_rows)
    device = next(model.parameters()).device

    if month_spec["single_token_ids"] is None:
        raise RuntimeError("Task CE baseline requires single-token month targets or sequence CE; see month_spec.")
    month_ids_t = torch.tensor(month_spec["single_token_ids"], device=device, dtype=torch.long)

    layers = list(config["edit_layers"])
    params = init_lora(model, layers, list(config["lora_modules"]), int(config["rank"]), seed)
    tensors = trainable_tensors(params)
    opt = torch.optim.AdamW(
        tensors, lr=float(config.get("lr", 2e-3)), weight_decay=float(config.get("weight_decay", 0.01))
    )
    grad_clip = float(config.get("grad_clip", 1.0))
    scaling = float(config["scaling"])
    steps = int(config.get("steps", 200))
    microbatch = int(config.get("microbatch", 6))
    n_prompts = len(train_prompts)

    input_ids_all, mask_all = _encode_prompts(tokenizer, train_prompts, device)
    answers_t = torch.as_tensor(train_answers, device=device, dtype=torch.long)

    # Enable gradient checkpointing on the frozen backbone during CE microbatches to stay < 5.5 GB VRAM
    had_gc = bool(getattr(model, "is_gradient_checkpointing", False))
    if hasattr(model, "gradient_checkpointing_enable") and not had_gc:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

    history: list[dict[str, Any]] = []
    started = time.time()

    try:
        for step in range(1, steps + 1):
            opt.zero_grad(set_to_none=True)
            remove = attach_lora(model, params, scaling)
            total_loss = 0.0
            try:
                for start in range(0, n_prompts, microbatch):
                    ids_mb = input_ids_all[start : start + microbatch]
                    mask_mb = mask_all[start : start + microbatch]
                    ans_mb = answers_t[start : start + microbatch]
                    logits = model(input_ids=ids_mb, attention_mask=mask_mb, use_cache=False).logits[:, -1, :].float()
                    targets = month_ids_t[ans_mb]
                    loss = torch.nn.functional.cross_entropy(logits, targets, reduction="sum") / float(n_prompts)
                    loss.backward()
                    total_loss += float(loss.detach())
            finally:
                remove()

            if not math.isfinite(total_loss):
                raise FloatingPointError(f"Non-finite CE loss at step {step}: {total_loss}")
            grad_norm = float(torch.nn.utils.clip_grad_norm_(tensors, grad_clip))
            opt.step()

            if step == 1 or step % 10 == 0 or step == steps:
                entry = {
                    "step": step,
                    "loss": total_loss,
                    "reward": -total_loss,
                    "grad_norm": grad_norm,
                    "elapsed_s": round(time.time() - started, 2),
                }
                history.append(entry)
                _append_telemetry(telemetry_path, entry)
    finally:
        if hasattr(model, "gradient_checkpointing_disable") and not had_gc:
            model.gradient_checkpointing_disable()

    save_adapter(out_dir / "adapter.safetensors", params, scaling, {"method": "task_ce", "seed": str(seed)})
    return {"params": params, "scaling": scaling, "history": history, "train_seconds": round(time.time() - started, 2)}
