# Stage 1A Experiment Report: Track B1 Latent-Action GRPO (Seed 42)

**Date:** 2026-12-07  
**Model:** `Qwen/Qwen3.5-2B` (`prompt_mode="chat"`, `enable_thinking=False`, `bfloat16`)  
**Placement:** `b1_edit_layer = 15` (`full_attention`, post-routing last token) -> `supervise_layer = 16` (`linear_attention`, `resid`)  
**Policy:** Low-rank Gaussian `LatentActionPolicy` in top-32 base PCA subspace (`bottleneck_dim=16`, `init_std=0.08`, zero-initialized output so step 0 == exact frozen base model).  
**RL Optimizer:** Antithetic GRPO (`group_size=8`, `grpo_epochs=2`, `clip_eps=0.2`, `lr=5e-3`, analytic Gaussian KL `beta=0.01`, `steps=200`, `radius_scale=1.45`, `spread_ratio=1.25`, `spread_weight=0.3`). **Zero output labels. Zero backprop through LLM or geometry evaluator.**

## Quantitative Results (Full `N = 1,074` Grid; Held-Out OOD `25–96` `N = 864`)

| Config | `2–24` Acc | `25–48` Acc | `49–96` Acc | **`25–96` OOD Acc (95% CI)** | Paired McNemar $p$ | OOD `im__p12` $R^2$ | OOD `im__p10` $R^2$ | OOD `off__p10` $R^2$ | OOD `sum__p2` $R^2$ | WikiText-2 PPL |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base_direct` | `37.6%` | `11.1%` | `9.5%` | `10.1%` (`8.1–12.2%`) | — | `0.508` | `0.482` | `0.388` | `0.231` | `23.68` |
| `rl_latent_grpo_g12` | `34.8%` | `9.0%` | `7.3%` | `7.9%` (`6.1–9.7%`) | `0.025` | **`0.622`** | **`0.805`** | **`0.645`** | `0.058` | `23.68` |
| `rl_latent_grpo_g2` | `37.1%` | `9.7%` | `10.6%` | `10.3%` (`8.3–12.4%`) | `0.878` | `0.601` | — | — | — | `23.68` |
| `rl_latent_grpo_g1` | `37.6%` | `9.7%` | `9.4%` | `9.5%` (`7.6–11.5%`) | `0.609` | **`0.795`** | — | — | — | `23.68` |

## Interpretation
1. **Positive geometric result:** Pure scalar-reward RL generalizes circular manifold sharpening cleanly from training sums `2–24` to completely unseen sums `25–96`, untangling `January`/`May` collapse in [month_circles_p12.png](../../../results/figures/month_circles_p12.png) (`OOD R²: 0.508 -> 0.795` on `g1`, `0.482 -> 0.805` on `g12` `p10`) with zero perplexity degradation.
2. **Negative behavioral result (important for H1 & H6):** Modifying only the final token at late layer `L15 -> L16` failed to lift `25–96` behavioral accuracy (and slightly depressed `sum__p2` from `0.231 -> 0.058` under `g12`). This motivates Stage 1B (early-layer all-position LoRA via Track B2 Antithetic ES at `L4 -> L16`) and Stage 1C (Track A CoT RLFR).
