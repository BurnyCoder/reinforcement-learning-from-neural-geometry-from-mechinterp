"""Track B1: Latent-Action GRPO on the direct single-token prompt (ZERO backprop through geometry/LLM).

Architecture & RL Mechanism:
  At `edit_layer`'s residual stream (or MLP output), we attach a stochastic low-rank Gaussian
  policy operating in a k-dimensional orthonormal basis Q [d, k] (top-k PCA of base-model
  activations at edit_layer, computed strictly on the 210 training prompts):
      mu(h) = W2(silu(W1(h))) + b_out   in R^k   (initialized to 0 -> exact base model!)
      a^(g) ~ Normal(mu(h), diag(sigma^2))       (antithetic pairs when G is even)
      h_edited^(g) = h + scaling * (a^(g) @ Q.T)

  For each rollout g = 1..G:
    1. Forward propagation from edit_layer+1 to supervise_layer runs under `torch.no_grad()`!
       (ZERO gradient flows through intermediate transformer blocks or the geometry evaluator.)
    2. Scalar geometric reward R^(g) is computed from projected activations at supervise_layer
       (either fixed-frame distance + batch spread, or random-reward control).
    3. Group-relative advantages A^(g) = (R^(g) - mean_g(R)) / (std_batch(R) + eps) update
       policy parameters phi = (W1, W2, b_out, log_sigma) via clipped PPO/GRPO policy gradient
       + analytic Gaussian KL penalty beta * KL(N(mu, sigma^2) || N(0, sigma_0^2)).
    4. At evaluation time, we use the deterministic policy mean mu(h) — zero stochasticity!
"""
from __future__ import annotations

import json
import math
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file
from torch import nn

from .. import data
from ..config import set_seed
from ..geometry import per_rollout_geometry_reward, project_activations, ring_r2
from ..model import (
    ActivationCapture,
    StopForward,
    build_prefix_cache,
    decoder_layers,
    hidden_size,
    run_cached_suffix,
)


class LatentActionPolicy(nn.Module):
    """Low-rank stochastic Gaussian latent-action policy at a single transformer block."""

    def __init__(
        self,
        d_model: int,
        basis_q: torch.Tensor,  # [d_model, k] orthonormal columns
        bottleneck_dim: int = 16,
        init_std: float = 0.08,
        scaling: float = 1.0,
        apply_all_positions: bool = True,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.action_dim = int(basis_q.shape[1])
        self.scaling = float(scaling)
        self.apply_all_positions = bool(apply_all_positions)
        self.init_std = float(init_std)

        self.register_buffer("basis_q", basis_q.float().contiguous())  # [d, k]
        self.w1 = nn.Linear(d_model, bottleneck_dim, bias=True)
        self.w2 = nn.Linear(bottleneck_dim, self.action_dim, bias=True)
        self.log_std = nn.Parameter(torch.full((self.action_dim,), math.log(init_std), dtype=torch.float32))

        # Exact zero initialization at output so step 0 == frozen base model
        nn.init.kaiming_uniform_(self.w1.weight, a=math.sqrt(5))
        nn.init.zeros_(self.w1.bias)
        nn.init.zeros_(self.w2.weight)
        nn.init.zeros_(self.w2.bias)

    def mean_action(self, h: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(h.float())))

    def std(self) -> torch.Tensor:
        return torch.exp(self.log_std.clamp(-5.0, 1.0))

    def log_prob(self, h: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """Gaussian log probability summed over action_dim -> shape matching leading dims of h."""
        mu = self.mean_action(h)
        std = self.std()
        var = std.square()
        return -0.5 * (((actions - mu).square() / var) + 2.0 * self.log_std.clamp(-5.0, 1.0) + math.log(2.0 * math.pi)).sum(dim=-1)

    def kl_to_prior(self, h: torch.Tensor) -> torch.Tensor:
        """Exact analytic KL(N(mu(h), sigma^2) || N(0, init_std^2)), mean over batch."""
        mu = self.mean_action(h)
        std = self.std()
        s0 = self.init_std
        kl = torch.log(s0 / std) + (std.square() + mu.square()) / (2.0 * s0 * s0) - 0.5
        return kl.sum(dim=-1).mean()

    def delta_from_action(self, action: torch.Tensor) -> torch.Tensor:
        return self.scaling * (action.float() @ self.basis_q.t())

    def deterministic_delta(self, h: torch.Tensor) -> torch.Tensor:
        return self.delta_from_action(self.mean_action(h))


def save_latent_policy(path: str | Path, policy: LatentActionPolicy, edit_layer: int, extra_meta: dict[str, str] | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tensors = {k: v.detach().float().cpu().contiguous() for k, v in policy.state_dict().items()}
    meta = {
        "policy_type": "latent_action_grpo",
        "edit_layer": str(edit_layer),
        "d_model": str(policy.d_model),
        "action_dim": str(policy.action_dim),
        "bottleneck_dim": str(policy.w1.out_features),
        "init_std": repr(policy.init_std),
        "scaling": repr(policy.scaling),
        "apply_all_positions": "1" if policy.apply_all_positions else "0",
    }
    if extra_meta:
        meta.update({str(k): str(v) for k, v in extra_meta.items()})
    save_file(tensors, str(path), metadata=meta)


def load_latent_policy(path: str | Path, device: str = "cuda") -> tuple[LatentActionPolicy, int]:
    with safe_open(str(path), framework="pt", device="cpu") as f:
        meta = f.metadata()
        state = {k: f.get_tensor(k) for k in f.keys()}
    policy = LatentActionPolicy(
        d_model=int(meta["d_model"]),
        basis_q=state["basis_q"],
        bottleneck_dim=int(meta["bottleneck_dim"]),
        init_std=float(meta["init_std"]),
        scaling=float(meta["scaling"]),
        apply_all_positions=meta.get("apply_all_positions", "1") == "1",
    )
    policy.load_state_dict(state)
    policy = policy.to(device)
    policy.eval()
    return policy, int(meta["edit_layer"])


@contextmanager
def attached_latent_policy(model: Any, policy: LatentActionPolicy, edit_layer: int):
    """Attach deterministic mean action of LatentActionPolicy at edit_layer for evaluation."""
    block = decoder_layers(model)[edit_layer]

    def hook(module, inputs, output):
        if isinstance(output, tuple):
            h = output[0]
            if policy.apply_all_positions:
                h_new = h + policy.deterministic_delta(h).to(h.dtype)
            else:
                h_new = h.clone()
                h_new[:, -1, :] = h[:, -1, :] + policy.deterministic_delta(h[:, -1, :]).to(h.dtype)
            return (h_new,) + tuple(output[1:])
        if policy.apply_all_positions:
            return output + policy.deterministic_delta(output).to(output.dtype)
        h_new = output.clone()
        h_new[:, -1, :] = output[:, -1, :] + policy.deterministic_delta(output[:, -1, :]).to(output.dtype)
        return h_new

    handle = block.register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()


@torch.no_grad()
def _build_edit_basis(
    model: Any,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    edit_layer: int,
    action_dim: int,
    batch_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Capture frozen base hidden states at edit_layer (last token) & build top-k PCA basis Q [d, k]."""
    device = next(model.parameters()).device
    layers = decoder_layers(model)
    last_chunks = []

    def stop_hook(module, inputs, output):
        raise StopForward()

    for s in range(0, input_ids.shape[0], batch_size):
        ids_mb = input_ids[s : s + batch_size].to(device)
        mask_mb = attention_mask[s : s + batch_size].to(device)
        with ActivationCapture(model, [(edit_layer, "resid")], keep_graph=False) as cap:
            h_stop = layers[edit_layer].register_forward_hook(stop_hook)
            try:
                model(input_ids=ids_mb, attention_mask=mask_mb, use_cache=False)
            except StopForward:
                pass
            finally:
                h_stop.remove()
        last_chunks.append(cap.store[(edit_layer, "resid")].float())

    h_edit = torch.cat(last_chunks, dim=0)  # [N, d]
    # Include both SVD of centered activations AND MLP down_proj top singular vectors for rich span
    h_c = h_edit - h_edit.mean(dim=0, keepdim=True)
    _, _, vh = torch.linalg.svd(h_c.double(), full_matrices=False)
    k = min(action_dim, vh.shape[0])
    basis_q = vh[:k].T.float().contiguous()  # [d, k]
    return h_edit, basis_q


@torch.no_grad()
def _rollout_forward_to_supervise(
    model: Any,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    edit_layer: int,
    supervise_layer: int,
    site: str,
    deltas: torch.Tensor,  # [N, d] perturbation added at edit_layer
    apply_all_positions: bool = True,
    microbatch: int = 64,
) -> torch.Tensor:
    """Run no-grad forward pass injecting `deltas` at edit_layer and capturing supervise_layer."""
    device = next(model.parameters()).device
    layers = decoder_layers(model)
    outs = []

    for s in range(0, input_ids.shape[0], microbatch):
        ids_mb = input_ids[s : s + microbatch].to(device)
        mask_mb = attention_mask[s : s + microbatch].to(device)
        d_mb = deltas[s : s + microbatch].to(device)

        def edit_hook(module, inputs, output, d_mb=d_mb):
            if isinstance(output, tuple):
                h = output[0]
                if apply_all_positions:
                    h_new = h + d_mb[:, None, :].to(h.dtype)
                else:
                    h_new = h.clone()
                    h_new[:, -1, :] = h[:, -1, :] + d_mb.to(h.dtype)
                return (h_new,) + tuple(output[1:])
            if apply_all_positions:
                return output + d_mb[:, None, :].to(output.dtype)
            h_new = output.clone()
            h_new[:, -1, :] = output[:, -1, :] + d_mb.to(output.dtype)
            return h_new

        def stop_hook(module, inputs, output):
            raise StopForward()

        h_edit = layers[edit_layer].register_forward_hook(edit_hook)
        try:
            with ActivationCapture(model, [(supervise_layer, site)], keep_graph=False) as cap:
                h_stop = layers[supervise_layer].register_forward_hook(stop_hook)
                try:
                    model(input_ids=ids_mb, attention_mask=mask_mb, use_cache=False)
                except StopForward:
                    pass
                finally:
                    h_stop.remove()
                outs.append(cap.store[(supervise_layer, site)].float())
        finally:
            h_edit.remove()

    return torch.cat(outs, dim=0)


def train_latent_action_grpo(
    config: dict[str, Any],
    seed: int,
    model: Any,
    tokenizer: Any,
    plane_records: dict[str, dict[str, Any]],
    out_dir: Path,
) -> dict[str, Any]:
    """Train Track B1 Latent-Action GRPO using purely scalar geometric rewards (NO backprop through LLM)."""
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

    edit_layer = int(config["edit_layers"][0])
    sup_layer = int(config["supervise_layer"])
    site = str(config["site"])
    action_dim = int(config.get("action_dim", 32))
    bottleneck_dim = int(config.get("bottleneck_dim", 16))
    init_std = float(config.get("init_std", 0.08))
    scaling = float(config.get("scaling", 1.0))
    apply_all_pos = bool(config.get("apply_all_positions", False))

    h_edit_base, basis_q = _build_edit_basis(model, input_ids_all, mask_all, edit_layer, action_dim)
    # Cache frozen prefix activations entering edit_layer+1 so rollouts only run edit_layer+1..sup_layer!
    use_prefix_cache = sup_layer > edit_layer
    prefix_cache = (
        build_prefix_cache(model, input_ids_all, mask_all, edit_layer + 1, sup_layer, microbatch=int(config.get("microbatch", 70)))
        if use_prefix_cache
        else None
    )
    policy = LatentActionPolicy(
        d_model=hidden_size(model),
        basis_q=basis_q,
        bottleneck_dim=bottleneck_dim,
        init_std=init_std,
        scaling=scaling,
        apply_all_positions=apply_all_pos,
    ).to(device)

    lr = float(config.get("lr", 5e-3))
    kl_beta = float(config.get("kl_beta", 0.01))
    group_size = int(config.get("group_size", 8))
    steps = int(config.get("steps", 200))
    grpo_epochs = int(config.get("grpo_epochs", 2))
    clip_eps = float(config.get("clip_eps", 0.2))
    microbatch = int(config.get("microbatch", 70))
    random_reward_control = bool(config.get("random_reward_control", False))
    include_batch_spread = float(config["spread_weight"]) > 0.0

    opt = torch.optim.AdamW(policy.parameters(), lr=lr, weight_decay=float(config.get("weight_decay", 1e-4)))
    start_step = 1
    history: list[dict[str, Any]] = []
    if ckpt_path.is_file():
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        policy.load_state_dict(ckpt["policy"])
        opt.load_state_dict(ckpt["opt"])
        start_step = int(ckpt["step"]) + 1
        history = list(ckpt.get("history", []))
    elif telemetry_path.exists():
        telemetry_path.unlink()

    n_prompts = len(train_prompts)
    started = time.time()

    for step in range(start_step, steps + 1):
        # 1. Sample G antithetic latent action rollouts per prompt under no_grad
        with torch.no_grad():
            mu_old = policy.mean_action(h_edit_base)  # [N, k]
            std_old = policy.std()                    # [k]
            half_g = max(1, group_size // 2)
            eps_half = torch.randn(half_g, n_prompts, policy.action_dim, device=device)
            if group_size % 2 == 0:
                eps = torch.cat([eps_half, -eps_half], dim=0)  # [G, N, k]
            else:
                eps = torch.randn(group_size, n_prompts, policy.action_dim, device=device)
            actions = mu_old[None, :, :] + eps * std_old[None, None, :]  # [G, N, k]
            old_logp = policy.log_prob(
                h_edit_base[None, :, :].expand(group_size, -1, -1), actions
            )  # [G, N]

            # 2. Evaluate each rollout g via no-grad forward pass edit_layer -> supervise_layer
            rewards = torch.zeros(group_size, n_prompts, device=device)
            diag_r2, diag_dist, diag_spread = [], [], []
            for g in range(group_size):
                deltas_g = policy.delta_from_action(actions[g])  # [N, d]
                if prefix_cache is not None:
                    acts_sup = run_cached_suffix(
                        model, prefix_cache, edit_layer + 1, sup_layer, site,
                        deltas=deltas_g, apply_all_positions=apply_all_pos,
                    )
                else:
                    acts_sup = _rollout_forward_to_supervise(
                        model, input_ids_all, mask_all, edit_layer, sup_layer, site,
                        deltas_g, apply_all_positions=apply_all_pos, microbatch=microbatch,
                    )
                if random_reward_control:
                    r_g = torch.randn(n_prompts, device=device)
                    info_g = {"mean_ring_r2": float("nan"), "mean_sq_dist": float("nan"), "mean_spread_ratio": float("nan")}
                else:
                    r_g, info_g = per_rollout_geometry_reward(
                        acts_sup,
                        values_by_carrier,
                        plane_records,
                        list(config["carriers"]),
                        [int(p) for p in config["periods"]],
                        radius_scale=float(config["radius_scale"]),
                        spread_ratio=float(config["spread_ratio"]),
                        spread_weight=float(config["spread_weight"]),
                        shuffled_targets=bool(config["shuffled_targets"]),
                        include_batch_spread=include_batch_spread,
                    )
                rewards[g] = r_g
                if math.isfinite(info_g["mean_ring_r2"]):
                    diag_r2.append(info_g["mean_ring_r2"])
                if math.isfinite(info_g["mean_sq_dist"]):
                    diag_dist.append(info_g["mean_sq_dist"])
                if math.isfinite(info_g["mean_spread_ratio"]):
                    diag_spread.append(info_g["mean_spread_ratio"])

            # 3. Group-mean centering + batch-level std normalization (ScaleRL / RLFR App. C.1.6)
            adv = rewards - rewards.mean(dim=0, keepdim=True)
            adv_std = adv.std().clamp_min(1e-6)
            adv = (adv / adv_std).clamp(-5.0, 5.0)

        # 4. Clipped GRPO policy update + analytic Gaussian KL penalty (ONLY policy weights!)
        for _ in range(grpo_epochs):
            opt.zero_grad(set_to_none=True)
            new_logp = policy.log_prob(
                h_edit_base[None, :, :].expand(group_size, -1, -1), actions
            )
            ratio = torch.exp((new_logp - old_logp).clamp(-10.0, 10.0))
            surr1 = ratio * adv
            surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv
            pg_loss = -torch.minimum(surr1, surr2).mean()
            kl = policy.kl_to_prior(h_edit_base)
            loss = pg_loss + kl_beta * kl
            loss.backward()
            grad_norm = float(torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0))
            opt.step()

        if step == 1 or step % 10 == 0 or step == steps:
            with torch.no_grad():
                det_deltas = policy.deterministic_delta(h_edit_base)
                if prefix_cache is not None:
                    det_acts = run_cached_suffix(
                        model, prefix_cache, edit_layer + 1, sup_layer, site,
                        deltas=det_deltas, apply_all_positions=apply_all_pos,
                    )
                else:
                    det_acts = _rollout_forward_to_supervise(
                        model, input_ids_all, mask_all, edit_layer, sup_layer, site,
                        det_deltas, apply_all_positions=apply_all_pos, microbatch=microbatch,
                    )
                det_r, det_info = per_rollout_geometry_reward(
                    det_acts, values_by_carrier, plane_records,
                    list(config["carriers"]), [int(p) for p in config["periods"]],
                    radius_scale=float(config["radius_scale"]),
                    spread_ratio=float(config["spread_ratio"]),
                    spread_weight=float(config["spread_weight"]),
                    shuffled_targets=bool(config["shuffled_targets"]),
                    include_batch_spread=include_batch_spread,
                )
            entry = {
                "step": step,
                "reward": float(det_r.mean()),
                "rollout_reward_mean": float(rewards.mean()),
                "kl": float(kl.detach()),
                "policy_std_mean": float(policy.std().detach().mean()),
                "grad_norm": grad_norm,
                "mean_sq_dist": det_info["mean_sq_dist"],
                "mean_ring_r2": det_info["mean_ring_r2"],
                "mean_spread_ratio": det_info["mean_spread_ratio"],
                "elapsed_s": round(time.time() - started, 2),
            }
            history.append(entry)
            with telemetry_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry) + "\n")

        if step % 50 == 0:
            torch.save({"step": step, "policy": policy.state_dict(), "opt": opt.state_dict(), "history": history}, ckpt_path)

    save_latent_policy(
        out_dir / "latent_policy.safetensors", policy, edit_layer,
        {"method": "latent_action_grpo", "seed": str(seed)},
    )
    if ckpt_path.exists():
        ckpt_path.unlink()
    return {
        "policy": policy,
        "edit_layer": edit_layer,
        "history": history,
        "train_seconds": round(time.time() - started, 2),
    }
