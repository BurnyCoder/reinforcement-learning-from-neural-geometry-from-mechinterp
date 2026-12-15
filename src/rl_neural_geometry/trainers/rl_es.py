"""Track B2: Parameter-Space RL via Antithetic Evolution Strategies / PGPE (ZERO backprop!).

Grounded in:
- Salimans et al. (2017, arXiv:1703.03864): Antithetic ES with centered rank normalization
- Qiu et al. (2025/2026, arXiv:2509.24372) & Hoy et al. (2026, arXiv:2604.01499): ES for LLMs
- Todd et al. (2026, arXiv:2611.26832): Rank-1 MLP LoRA placement & geometry objective

Key Scientific Affordance:
  Operates on the EXACT same rank-r MLP LoRA as Todd et al. (~24.6K params on Qwen3.5-2B)
  using ONLY forward-pass scalar rewards, enabling BOTH:
    - `neg_geom_loss`: exact batch-level -L_geometry (centroid + spread)
    - `procrustes_r2`: non-differentiable scale/rotation-invariant global Procrustes R^2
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
from ..geometry import batch_geometry_reward
from ..model import (
    attach_lora,
    build_prefix_cache,
    capture_encoded_batch,
    flatten_lora,
    init_lora,
    load_flat_lora_,
    run_cached_suffix,
    save_adapter,
)


def centered_rank_transform(rewards: np.ndarray) -> np.ndarray:
    """Centered rank normalization in [-0.5, 0.5] (Salimans et al. 2017) for outlier-proof ES."""
    n = len(rewards)
    order = np.argsort(rewards)
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = np.arange(n, dtype=np.float64)
    return (ranks / max(n - 1, 1)) - 0.5


def train_es_geometry(
    config: dict[str, Any],
    seed: int,
    model: Any,
    tokenizer: Any,
    plane_records: dict[str, dict[str, Any]],
    out_dir: Path,
) -> dict[str, Any]:
    """Train Track B2 Antithetic Evolution Strategies on a LoRA adapter with pure scalar rewards."""
    set_seed(seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    telemetry_path = out_dir / "telemetry.jsonl"
    ckpt_path = out_dir / "checkpoint_latest.pt"

    train_rows, _ = data.training_grid(int(config["train_max_sum"]))
    prompt_mode = str(config.get("prompt_mode", data.infer_prompt_mode(str(config["model_name"]), tokenizer)))
    train_prompts = data.format_direct_prompts(train_rows, tokenizer, prompt_mode=prompt_mode)
    allow_ans = bool(config.get("allow_answer_carrier", False))
    values_by_carrier = {
        c: data.carrier_values(c, train_rows, allow_answer_carrier=allow_ans)
        for c in config["carriers"]
    }

    device = next(model.parameters()).device
    enc = tokenizer(train_prompts, return_tensors="pt", padding=True)
    input_ids_all = enc["input_ids"]
    mask_all = enc["attention_mask"]

    layers = list(config["edit_layers"])
    params = init_lora(model, layers, list(config["lora_modules"]), int(config["rank"]), seed)
    scaling = float(config["scaling"])
    sup_layer = int(config["supervise_layer"])
    site = str(config["site"])

    theta = flatten_lora(params).to(device)  # [D] float32
    d_params = theta.numel()
    # Adam state over theta (pure PyTorch tensor ops, zero autograd!)
    m_adam = torch.zeros_like(theta)
    v_adam = torch.zeros_like(theta)
    beta1, beta2, adam_eps = 0.9, 0.999, 1e-8

    steps = int(config.get("steps", 150))
    n_pairs = int(config.get("es_pairs", 12))  # 2*n_pairs forward evals per step
    sigma = float(config.get("es_sigma", 0.004))
    lr = float(config.get("lr", 0.0015))
    weight_decay = float(config.get("weight_decay", 0.05))
    reward_mode = str(config.get("reward_mode", "neg_geom_loss"))
    use_rank_norm = bool(config.get("rank_normalize", True))
    microbatch = int(config.get("microbatch", 210))
    random_reward_control = bool(config.get("random_reward_control", False))

    start_step = 1
    history: list[dict[str, Any]] = []
    best_reward = -float("inf")
    best_theta = theta.clone()
    if ckpt_path.is_file():
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        theta.copy_(ckpt["theta"])
        m_adam.copy_(ckpt["m_adam"])
        v_adam.copy_(ckpt["v_adam"])
        start_step = int(ckpt["step"]) + 1
        history = list(ckpt.get("history", []))
        if "best_theta" in ckpt:
            best_theta.copy_(ckpt["best_theta"])
            best_reward = float(ckpt.get("best_reward", -float("inf")))
        # Rewrite telemetry cleanly up to resumed checkpoint step so restarts never duplicate steps
        with telemetry_path.open("w", encoding="utf-8") as f:
            for item in history:
                f.write(json.dumps(item) + "\n")
    elif telemetry_path.exists():
        telemetry_path.unlink()

    rng = torch.Generator(device=device).manual_seed(seed + 10000)
    started = time.time()
    start_layer = min(layers)
    prefix_cache = (
        build_prefix_cache(model, input_ids_all, mask_all, start_layer, sup_layer, microbatch=microbatch)
        if start_layer <= sup_layer
        else None
    )

    def eval_theta(vec: torch.Tensor) -> tuple[float, dict[str, float]]:
        load_flat_lora_(params, vec)
        remove = attach_lora(model, params, scaling)
        try:
            if prefix_cache is not None:
                acts = run_cached_suffix(model, prefix_cache, start_layer, sup_layer, site)
            else:
                acts = capture_encoded_batch(model, input_ids_all, mask_all, sup_layer, site, microbatch=microbatch)
        finally:
            remove()
        if random_reward_control:
            r = float(torch.randn((), generator=rng, device=device).item())
            return r, {"reward": r, "mean_ring_r2": float("nan"), "mean_term": float("nan"), "mean_spread_ratio": float("nan")}
        return batch_geometry_reward(
            acts,
            values_by_carrier,
            plane_records,
            list(config["carriers"]),
            [int(p) for p in config["periods"]],
            radius_scale=float(config["radius_scale"]),
            spread_ratio=float(config["spread_ratio"]),
            spread_weight=float(config["spread_weight"]),
            target_frame=str(config["target_frame"]),
            shuffled_targets=bool(config["shuffled_targets"]),
            reward_mode=reward_mode,
        )

    for step in range(start_step, steps + 1):
        eps_list = []
        raw_rewards = np.zeros(2 * n_pairs, dtype=np.float64)
        for k in range(n_pairs):
            eps = torch.randn(d_params, generator=rng, device=device, dtype=torch.float32)
            eps_list.append(eps)
            r_pos, _ = eval_theta(theta + sigma * eps)
            r_neg, _ = eval_theta(theta - sigma * eps)
            raw_rewards[2 * k] = r_pos
            raw_rewards[2 * k + 1] = r_neg

        if use_rank_norm:
            shaped = centered_rank_transform(raw_rewards)
        else:
            r_std = float(np.std(raw_rewards))
            shaped = (raw_rewards - float(np.mean(raw_rewards))) / max(r_std, 1e-8)

        # Antithetic ES gradient ascent estimate
        grad = torch.zeros_like(theta)
        for k, eps in enumerate(eps_list):
            diff = float(shaped[2 * k] - shaped[2 * k + 1])
            grad.add_(eps, alpha=diff)
        grad.div_(float(2 * n_pairs * sigma))

        # Decoupled AdamW ascent step on theta with cosine LR annealing (prevents bilinear LoRA overshoot)
        lr_t = lr * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * (step - 1) / max(steps, 1))))
        m_adam.mul_(beta1).add_(grad, alpha=1.0 - beta1)
        v_adam.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)
        m_hat = m_adam / (1.0 - beta1 ** step)
        v_hat = v_adam / (1.0 - beta2 ** step)
        theta.mul_(1.0 - lr_t * weight_decay)
        theta.addcdiv_(m_hat, v_hat.sqrt().add_(adam_eps), value=lr_t)

        if step == 1 or step % 10 == 0 or step == steps:
            center_r, center_info = eval_theta(theta)
            if not random_reward_control and center_r > best_reward:
                best_reward = center_r
                best_theta.copy_(theta)
            entry = {
                "step": step,
                "reward": center_r,
                "best_reward": best_reward if not random_reward_control else center_r,
                "lr": lr_t,
                "pop_reward_mean": float(np.mean(raw_rewards)),
                "pop_reward_std": float(np.std(raw_rewards)),
                "grad_norm": float(grad.norm()),
                "theta_norm": float(theta.norm()),
                "mean_ring_r2": center_info["mean_ring_r2"],
                "mean_term": center_info["mean_term"],
                "mean_spread_ratio": center_info["mean_spread_ratio"],
                "elapsed_s": round(time.time() - started, 2),
            }
            history.append(entry)
            with telemetry_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry) + "\n")

        if step % 30 == 0:
            torch.save(
                {
                    "step": step,
                    "theta": theta,
                    "best_theta": best_theta,
                    "best_reward": best_reward,
                    "m_adam": m_adam,
                    "v_adam": v_adam,
                    "history": history,
                },
                ckpt_path,
            )

    final_theta = best_theta if (not random_reward_control and best_reward > -float("inf")) else theta
    load_flat_lora_(params, final_theta)
    save_adapter(
        out_dir / "adapter.safetensors",
        params,
        scaling,
        {"method": f"es_{reward_mode}", "seed": str(seed)},
    )
    if ckpt_path.exists():
        ckpt_path.unlink()
    return {
        "params": params,
        "scaling": scaling,
        "history": history,
        "train_seconds": round(time.time() - started, 2),
    }
