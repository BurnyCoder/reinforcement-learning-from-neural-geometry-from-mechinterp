"""Track A: Token-Space Geometric RLFR (CISPO / GRPO on CoT rollouts) + RLVR Outcome Baseline.

Directly synthesizes:
- Prasad et al. (Feb 2026, arXiv:2602.10067, Fig. 2, Sec. 3.3-3.4, App. C):
  Frozen base teacher activations (`RLFR-Base`), format gating, group mean-centering,
  zero-variance group filtering, batch-level advantage std normalization, CISPO clip
  ceiling 4.0, KL penalty with beta = 0.02, FP32 logits. Deviation: the source uses the k1 KL
  estimator; this implementation uses Schulman's k3 estimator r - 1 - log r (unbiased and
  non-negative per token, http://joschu.net/blog/kl-approx.html), see the update step below.
- Todd et al. (Nov 2026, arXiv:2611.26832): idealized circular geometry reward at the
  pre-answer token of each CoT rollout (causally dependent on the generated tokens y!).
- Chen et al. (2025, arXiv:2506.13585) & Khatri et al. (2025, arXiv:2510.13786): CISPO / ScaleRL.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from .. import data
from ..config import set_seed
from ..geometry import per_rollout_geometry_reward
from ..model import (
    attach_lora,
    capture_encoded_batch,
    init_lora,
    save_adapter,
    trainable_tensors,
)


def _sequence_token_logprobs(
    model: Any,
    full_ids: torch.Tensor,         # [1, L]
    prompt_len: int,
    grad: bool = True,
) -> torch.Tensor:
    """Compute per-token log-probabilities over completion tokens [prompt_len .. L-1] in FP32.

    Running 1 sequence at a time keeps peak VRAM for 248K-vocab Qwen3.5 logits under ~120 MB!
    """
    ctx = torch.enable_grad() if grad else torch.no_grad()
    with ctx:
        logits = model(input_ids=full_ids, use_cache=False).logits  # [1, L, V]
        # Shift: position t predicts token t+1
        comp_logits = logits[0, prompt_len - 1 : -1, :].float()  # [T_comp, V]
        targets = full_ids[0, prompt_len:]                       # [T_comp]
        # cross_entropy computes -log_softmax(logits)[target] without materializing full log_softmax
        nll = F.cross_entropy(comp_logits, targets, reduction="none")
        return -nll  # [T_comp]


def _encode_pre_answer_batch(
    tokenizer: Any,
    prompts: list[str],
    pre_answer_texts: list[str],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Left-pad `prompt + pre_answer_text` so position -1 is the exact pre-answer token."""
    prev_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    try:
        combined = [p + pa for p, pa in zip(prompts, pre_answer_texts)]
        enc = tokenizer(combined, return_tensors="pt", padding=True, truncation=True, max_length=256)
        return enc["input_ids"], enc["attention_mask"]
    finally:
        tokenizer.padding_side = prev_side


def train_token_rlfr(
    config: dict[str, Any],
    seed: int,
    model: Any,
    tokenizer: Any,
    plane_records: dict[str, dict[str, Any]] | None,
    out_dir: Path,
) -> dict[str, Any]:
    """Train Track A Token-Space Geometric RLFR (or RLVR outcome baseline / format-only control).

    config['reward_type']:
      - 'geometry'    : output-free circular geometry reward at pre-answer token + format gate
      - 'format_only' : format gate only (falsification control isolating formatting gains)
      - 'rlvr_acc'    : binary 0/1 ground-truth month accuracy + format gate (USES OUTPUT LABELS)
    config['probe_activation_source']:
      - 'base'        : frozen pi_base activations (RLFR-Base, arXiv:2602.10067 Fig. 2 default)
      - 'student'     : live student activations (RLFR-Student ablation testing probe drift)
    """
    set_seed(seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    telemetry_path = out_dir / "telemetry.jsonl"
    ckpt_path = out_dir / "checkpoint_latest.pt"

    train_rows, _ = data.training_grid(int(config["train_max_sum"]))
    prompt_mode = str(config.get("prompt_mode", data.infer_prompt_mode(str(config["model_name"]), tokenizer)))
    enable_thinking = bool(config.get("enable_thinking", False))
    cot_prompts = data.format_cot_prompts(train_rows, tokenizer, prompt_mode=prompt_mode, enable_thinking=enable_thinking)
    allow_ans = bool(config.get("allow_answer_carrier", False))
    reward_type = str(config.get("reward_type", "geometry"))
    if reward_type == "geometry" and plane_records is None:
        raise ValueError("reward_type='geometry' requires plane_records")

    values_by_carrier = (
        {c: data.carrier_values(c, train_rows, allow_answer_carrier=allow_ans) for c in config["carriers"]}
        if reward_type == "geometry"
        else {}
    )
    train_answers = data.answers(train_rows) if reward_type == "rlvr_acc" else None

    device = next(model.parameters()).device
    layers = list(config["edit_layers"])
    params = init_lora(model, layers, list(config["lora_modules"]), int(config["rank"]), seed)
    tensors = trainable_tensors(params)
    scaling = float(config["scaling"])
    sup_layer = int(config["supervise_layer"])
    site = str(config["site"])

    lr = float(config.get("lr", 2e-4))
    wd = float(config.get("weight_decay", 0.01))
    kl_beta = float(config.get("kl_beta", 0.02))
    cispo_clip = float(config.get("cispo_clip", 4.0))
    algo = str(config.get("rl_algo", "cispo"))  # 'cispo' or 'grpo'
    probe_source = str(config.get("probe_activation_source", "base"))  # 'base' or 'student'
    steps = int(config.get("steps", 80))
    prompts_per_step = int(config.get("prompts_per_step", 8))
    group_size = int(config.get("group_size", 4))
    max_new_tokens = int(config.get("max_new_tokens", 64))
    temperature = float(config.get("temperature", 0.8))
    top_p = float(config.get("top_p", 0.95))
    format_bonus = float(config.get("format_bonus", 0.3))
    format_penalty = float(config.get("format_penalty", -0.5))
    random_reward_control = bool(config.get("random_reward_control", False))
    include_batch_spread = float(config["spread_weight"]) > 0.0

    opt = torch.optim.AdamW(tensors, lr=lr, weight_decay=wd, eps=1e-8)
    start_step = 1
    history: list[dict[str, Any]] = []
    if ckpt_path.is_file():
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        for k, (a_saved, b_saved) in ckpt["params"].items():
            params[k][0].data.copy_(a_saved)
            params[k][1].data.copy_(b_saved)
        opt.load_state_dict(ckpt["opt"])
        start_step = int(ckpt["step"]) + 1
        history = list(ckpt.get("history", []))
    elif telemetry_path.exists():
        telemetry_path.unlink()

    rng = np.random.default_rng(seed + 555)
    started = time.time()
    n_train = len(train_rows)

    for step in range(start_step, steps + 1):
        batch_indices = rng.choice(n_train, size=min(prompts_per_step, n_train), replace=False)
        batch_prompts = [cot_prompts[i] for i in batch_indices]

        # 1. Sample G rollouts per prompt under current student policy (no grad)
        expanded_prompts = [p for p in batch_prompts for _ in range(group_size)]
        expanded_indices = [int(i) for i in batch_indices for _ in range(group_size)]

        prev_side = tokenizer.padding_side
        tokenizer.padding_side = "left"
        enc_raw = tokenizer(expanded_prompts, return_tensors="pt", padding=True)
        enc_gen = {k: v.to(device) for k, v in enc_raw.items()}
        tokenizer.padding_side = prev_side
        padded_prompt_len = enc_gen["input_ids"].shape[1]

        remove = attach_lora(model, params, scaling)
        try:
            with torch.no_grad():
                gen_out = model.generate(
                    input_ids=enc_gen["input_ids"],
                    attention_mask=enc_gen["attention_mask"],
                    max_new_tokens=max_new_tokens,
                    do_sample=True,
                    temperature=temperature,
                    top_p=top_p,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                    use_cache=True,
                )
        finally:
            remove()

        # Trim each sequence to its unpadded prompt + generated completion tokens (excluding pad)
        pad_id = tokenizer.pad_token_id
        eos_id = tokenizer.eos_token_id
        rollout_seqs: list[tuple[torch.Tensor, int]] = []
        comp_texts: list[str] = []
        parsed_list: list[dict[str, Any]] = []

        for r_idx in range(len(expanded_prompts)):
            prompt_tokens = enc_gen["input_ids"][r_idx]
            prompt_mask = enc_gen["attention_mask"][r_idx]
            unpadded_prompt = prompt_tokens[prompt_mask.bool()]
            comp_tokens = gen_out[r_idx, padded_prompt_len:]
            # Stop right after first EOS if present
            if eos_id is not None:
                eos_hits = (comp_tokens == eos_id).nonzero(as_tuple=False)
                if len(eos_hits) > 0:
                    comp_tokens = comp_tokens[: int(eos_hits[0].item()) + 1]
            # Guarantee at least 1 completion token
            if comp_tokens.numel() == 0:
                comp_tokens = gen_out[r_idx, padded_prompt_len : padded_prompt_len + 1]
            full_seq = torch.cat([unpadded_prompt, comp_tokens], dim=0).unsqueeze(0)
            rollout_seqs.append((full_seq, int(unpadded_prompt.numel())))
            text = tokenizer.decode(comp_tokens, skip_special_tokens=True)
            comp_texts.append(text)
            parsed_list.append(data.parse_cot_completion(text))

        # 2. Compute scalar rewards (frozen pi_base by default, matching RLFR arXiv:2602.10067!)
        n_rollouts = len(expanded_prompts)
        rewards = torch.zeros(n_rollouts, device=device, dtype=torch.float32)
        geom_info = {"mean_ring_r2": float("nan"), "mean_sq_dist": float("nan"), "mean_spread_ratio": float("nan")}

        if random_reward_control:
            rewards = torch.randn(n_rollouts, device=device)
        elif reward_type == "format_only":
            for r_idx, p in enumerate(parsed_list):
                rewards[r_idx] = format_bonus if p["has_answer_tag"] else format_penalty
        elif reward_type == "rlvr_acc":
            assert train_answers is not None
            for r_idx, p in enumerate(parsed_list):
                gt = int(train_answers[expanded_indices[r_idx]])
                if not p["has_answer_tag"]:
                    rewards[r_idx] = format_penalty
                else:
                    rewards[r_idx] = (1.0 if p["strict_predicted_index"] == gt else 0.0) + format_bonus
        elif reward_type == "geometry":
            pre_ans_texts = [p["pre_answer_text"] for p in parsed_list]
            pa_ids, pa_mask = _encode_pre_answer_batch(tokenizer, expanded_prompts, pre_ans_texts)
            if probe_source == "student":
                rem_probe = attach_lora(model, params, scaling)
                try:
                    acts = capture_encoded_batch(model, pa_ids, pa_mask, sup_layer, site, microbatch=32)
                finally:
                    rem_probe()
            else:
                # Frozen base teacher activations (RLFR-Base, arXiv:2602.10067 Fig. 2)
                acts = capture_encoded_batch(model, pa_ids, pa_mask, sup_layer, site, microbatch=32)

            batch_vals = {c: values_by_carrier[c][expanded_indices] for c in config["carriers"]}
            # Per-rollout negative squared distance to frozen idealized circles (include_batch_spread=False
            # because batch-constant terms cancel in group-relative advantages; KL to frozen base prevents collapse).
            r_geom, geom_info = per_rollout_geometry_reward(
                acts,
                batch_vals,
                plane_records,  # type: ignore[arg-type]
                list(config["carriers"]),
                [int(p) for p in config["periods"]],
                radius_scale=float(config["radius_scale"]),
                spread_ratio=float(config["spread_ratio"]),
                spread_weight=float(config["spread_weight"]),
                shuffled_targets=bool(config["shuffled_targets"]),
                include_batch_spread=False,
            )
            # Map r_geom = -sq_dist <= 0 smoothly into (0, 1] (matching RLFR [0, 1] probe scale) so
            # well-formatted rollouts (format_bonus + geom_score in (0.3, 1.3]) strictly dominate
            # malformed rollouts (format_penalty = -0.5), preventing format-breaking reward hacks.
            geom_score = torch.exp(0.5 * r_geom.clamp(max=0.0))
            geom_info["mean_geom_score"] = float(geom_score.mean())
            fmt_mask = torch.tensor(
                [1.0 if p["has_answer_tag"] else 0.0 for p in parsed_list],
                device=device,
                dtype=torch.float32,
            )
            rewards = torch.where(fmt_mask > 0.5, geom_score + format_bonus, torch.full_like(geom_score, format_penalty))
        else:
            raise ValueError(f"Unknown reward_type {reward_type!r}")

        # 3. Group mean-centering, zero-variance group filtering, batch std normalization (App. C.1.6)
        r_grouped = rewards.view(len(batch_prompts), group_size)
        g_means = r_grouped.mean(dim=1, keepdim=True)
        g_stds = r_grouped.std(dim=1, unbiased=False)
        valid_group = g_stds > 1e-6
        adv_raw = (r_grouped - g_means).view(-1)
        valid_rollout = valid_group.repeat_interleave(group_size)

        if int(valid_rollout.sum().item()) == 0:
            # Zero-advantage step: skip update safely (as in ScaleRL / RLFR App. C.1.6)
            if step == 1 or step % 5 == 0 or step == steps:
                entry = {
                    "step": step,
                    "reward": float(rewards.mean()),
                    "format_rate": float(np.mean([p["has_answer_tag"] for p in parsed_list])),
                    "month_mentions": float(np.mean([p["month_mention_count"] for p in parsed_list])),
                    "comp_len_tokens": float(np.mean([s.shape[1] - pl for s, pl in rollout_seqs])),
                    "kl": 0.0,
                    "loss": 0.0,
                    "skipped_zero_var": True,
                    "mean_ring_r2": geom_info["mean_ring_r2"],
                    "elapsed_s": round(time.time() - started, 2),
                }
                history.append(entry)
                with telemetry_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(entry) + "\n")
            continue

        batch_std = adv_raw[valid_rollout].std().clamp_min(1e-6)
        adv = (adv_raw / batch_std).clamp(-4.0, 4.0)

        # 4. Precompute old student logprobs and frozen reference logprobs (no grad, 1 seq at a time)
        old_logps: list[torch.Tensor] = []
        ref_logps: list[torch.Tensor] = []
        rem_old = attach_lora(model, params, scaling)
        try:
            for full_seq, plen in rollout_seqs:
                old_logps.append(_sequence_token_logprobs(model, full_seq, plen, grad=False))
        finally:
            rem_old()
        for full_seq, plen in rollout_seqs:
            ref_logps.append(_sequence_token_logprobs(model, full_seq, plen, grad=False))

        # 5. CISPO / GRPO gradient update with k3 KL estimator (accumulated per sequence with grad checkpointing)
        opt.zero_grad(set_to_none=True)
        n_active = int(valid_rollout.sum().item())
        total_loss_val = 0.0
        total_kl_val = 0.0
        had_gc = bool(getattr(model, "is_gradient_checkpointing", False))
        if hasattr(model, "gradient_checkpointing_enable") and not had_gc:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            if hasattr(model, "enable_input_require_grads"):
                model.enable_input_require_grads()
        rem_tr = attach_lora(model, params, scaling)
        try:
            for r_idx in range(n_rollouts):
                if not bool(valid_rollout[r_idx]):
                    continue
                full_seq, plen = rollout_seqs[r_idx]
                logp_new = _sequence_token_logprobs(model, full_seq, plen, grad=True)
                logp_old = old_logps[r_idx]
                logp_ref = ref_logps[r_idx]
                adv_i = adv[r_idx]

                log_ratio = (logp_new - logp_old).clamp(-10.0, 10.0)
                ratio = torch.exp(log_ratio)
                # Schulman k3 unbiased nonnegative KL estimator for mini-batch stability
                log_ref_diff = (logp_ref - logp_new).clamp(-10.0, 10.0)
                kl_per_tok = torch.exp(log_ref_diff) - log_ref_diff - 1.0

                if algo == "cispo":
                    # CISPO (Chen et al. 2025, arXiv:2506.13585): detach clipped importance weights!
                    is_weight = ratio.clamp(0.0, cispo_clip).detach()
                    pg_loss = -(is_weight * adv_i * logp_new).mean()
                else:
                    # Standard clipped GRPO
                    surr1 = ratio * adv_i
                    surr2 = ratio.clamp(0.8, 1.2) * adv_i
                    pg_loss = -torch.minimum(surr1, surr2).mean()

                seq_loss = (pg_loss + kl_beta * kl_per_tok.mean()) / float(n_active)
                seq_loss.backward()
                total_loss_val += float(seq_loss.detach())
                total_kl_val += float(kl_per_tok.mean().detach()) / float(n_active)
        finally:
            rem_tr()
            if hasattr(model, "gradient_checkpointing_disable") and not had_gc:
                model.gradient_checkpointing_disable()

        grad_norm = float(torch.nn.utils.clip_grad_norm_(tensors, 1.0))
        opt.step()

        if step == 1 or step % 5 == 0 or step == steps:
            entry = {
                "step": step,
                "reward": float(rewards.mean()),
                "reward_std": float(rewards.std()),
                "loss": total_loss_val,
                "kl": total_kl_val,
                "grad_norm": grad_norm,
                "format_rate": float(np.mean([p["has_answer_tag"] for p in parsed_list])),
                "month_mentions": float(np.mean([p["month_mention_count"] for p in parsed_list])),
                "comp_len_tokens": float(np.mean([s.shape[1] - pl for s, pl in rollout_seqs])),
                "mean_ring_r2": geom_info["mean_ring_r2"],
                "mean_sq_dist": geom_info["mean_sq_dist"],
                "mean_geom_score": geom_info.get("mean_geom_score", float("nan")),
                "mean_spread_ratio": geom_info["mean_spread_ratio"],
                "elapsed_s": round(time.time() - started, 2),
            }
            history.append(entry)
            with telemetry_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry) + "\n")

        if step % 20 == 0:
            torch.save(
                {
                    "step": step,
                    "params": {k: (a.detach().cpu(), b.detach().cpu()) for k, (a, b) in params.items()},
                    "opt": opt.state_dict(),
                    "history": history,
                },
                ckpt_path,
            )

    save_adapter(
        out_dir / "adapter.safetensors",
        params,
        scaling,
        {"method": f"token_rlfr_{reward_type}_{probe_source}", "seed": str(seed)},
    )
    if ckpt_path.exists():
        ckpt_path.unlink()
    return {
        "params": params,
        "scaling": scaling,
        "history": history,
        "train_seconds": round(time.time() - started, 2),
    }
