# Pre-Run Adversarial Self-Review (NeurIPS Reviewer Red-Team)

**Date:** 2026-11-28  
**Scope:** Critical audit of code (`src/rl_neural_geometry/`), mathematical formulations, preregistration (`reports/preregistration.md`), anti-leakage guarantees, and experimental confounders **prior to running any pretrained LLM experiments**.

---

## Summary Assessment
The experimental design is conceptually sound and resolves a critical mathematical pitfall (the causal-masking zero-gradient trap for single-token prompt RL) via dual tracks (Track A Token-Space RLFR + Track B Direct-Prompt Latent-Action GRPO & Antithetic ES). Anti-leakage guards are enforced programmatically (`PermissionError` on `sum` carrier without opt-in). However, adversarial review identified **five concrete methodological risks** that must be addressed before or during Phase 0 screening.

---

## Major Issues & Required Fixes Identified

### 1. [CRITICAL — FIX BEFORE TRACK A] Prompt-Format Frame Mismatch Between Direct `\nA:` and CoT `Answer:`
- **Critique:** In `pipeline.py`, `phase_build_planes` computes base-model frame statistics $(c_0, r_0, \sigma_0, Q_0)$ from base activations on direct prompts (`"Q: What month is ...?\nA:"`). When Track A (`rl_token_rlfr.py`) evaluates activations at the end of a CoT rollout (`"... Answer:"`), the linear probe directions $(W_P, b_P)$ remain valid, **but** the activation center $c_0$, radius $r_0$, and spread $\sigma_0$ can shift between direct and CoT contexts. Using a direct-prompt frame for CoT rollouts could incentivize the CoT to collapse its text back toward a zero-length direct prompt rather than improving circular reasoning!
- **Actionable Fix:** Calibrate a matched `canonical_cot` plane record on base-model CoT pre-answer activations over the 210 training prompts (`sum <= 24`, zero output labels, identical frozen probe weights $W_P, b_P$) so Track A's $(c_0, r_0, \sigma_0, Q_0)$ exactly matches the CoT pre-answer activation distribution!

### 2. [MODERATE] Subspace Restriction in Track B1 (`LatentActionPolicy` Top-$k$ PCA Basis)
- **Critique:** Track B1 builds an orthonormal action basis $Q \in \mathbb{R}^{d \times k}$ ($k=32$) from top-$k$ PCA of `edit_layer` training activations on `2–24`. Two concerns: (a) important OOD computation directions for `25–96` could lie outside top-32 PCA; (b) compared against Track B2 ES and Todd et al.'s unrestricted MLP LoRA, restricting to PCA could be either a handicap or an inductive bias.
- **Mitigation:** Keep Track B2 (Antithetic ES on the **exact unrestricted** rank-1 MLP LoRA `gate_proj, up_proj, down_proj`, 24,576 params) as our direct apples-to-apples RL counterpart to Todd et al.'s `oracle_diff_geom`, and report both `action_dim=32` and `action_dim=64` (plus an ablation comparing PCA basis vs. MLP `down_proj` singular basis) in Track B1.

### 3. [MODERATE] Qwen3.5 Native `<think>` Token Behavior & CoT Prompt Compatibility
- **Critique:** `Qwen/Qwen3.5-2B` is trained with native `<think>...</think>` reasoning templates. Raw completion prompting (`"Q: ...\nReasoning:"`) might elicit unexpected chat/thinking tokens, leading to truncated generations before `"Answer: <Month>"` within `max_new_tokens=72`.
- **Mitigation:** Phase 0 zero-training screening (`pipeline.py screen`) explicitly inspects raw CoT completions and `cot_format_rate` on `Qwen/Qwen3.5-2B` and `Qwen/Qwen3.5-0.8B`. If raw prompting yields low format compliance (`<50%`), we will test chat-template formatting (`enable_thinking=False`) *before* locking Track A's prompt format and document the choice transparently prior to any Track A training.

### 4. [MINOR] `RLFR` Mini-Batch Spread Term Noise in Track A
- **Critique:** In Track A (`prompts_per_step=8`, `group_size=4` -> 32 rollouts), only a subset of the 12 months / 23 offsets appear in any single mini-batch, making within-class RMS spread $\sigma_c$ noisy on individual steps (especially for `offset`, where many offsets appear with only 1 prompt of 4 rollouts).
- **Mitigation:** In `per_rollout_geometry_reward`, compute within-class spread only over classes with $\ge 2$ points (already handled cleanly via `class_centroids`, since each prompt has $G \ge 4$ rollouts sharing its class!), and note that `include_batch_spread` measures spread across rollouts + prompts. Also ablate `spread_weight = 0.0` vs `0.3` in Track A to confirm empirically whether spread regularization helps or adds variance.

### 5. [MINOR] Statistical Independence of Seeds & Multiple-Comparison Control
- **Critique:** Running many comparisons across Tracks A, B1, B2, G1/G2/G1+G2, and 4 controls inflates Type-I error if uncorrected.
- **Mitigation:** Strictly apply Holm-Bonferroni correction across all preregistered control comparisons (already implemented in `evaluate.holm_bonferroni`), report both `25–96` and locked far-OOD `37–96` bands, and keep all post-hoc explorations explicitly tagged `[POST-HOC]`.

---

## Verification Checklist Prior to First Pretrained Run
- [x] Anti-leakage unit test (`test_strict_anti_leakage_guard_on_sum_carrier`) enforces `PermissionError` on `sum`.
- [x] Zero prompt overlap verified between probe datasets (`a+b=`, neutral calendar) and evaluation grid (`test_data.py`).
- [x] Causal-Masking Zero-Gradient Theorem verified numerically (`test_rl_math.py`).
- [x] All three RL trainers verified end-to-end on synthetic Transformer before touching pretrained weights.
- [x] Added `canonical_cot` and `g1_cal_cot` base-CoT pre-answer plane calibration in `pipeline.py` before launching Track A RLFR.
