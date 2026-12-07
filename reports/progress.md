# Project Progress Report

**Last Updated:** 2026-12-07 10:25 CET  
**Live Dashboard:** `http://127.0.0.1:8765`

## Completed Milestones
1. **Literature Review, SoTA Review, & Timestamped Preregistration** (`commit 20f46d4`) — Full papers (`2405.14860`, `2602.10067`, `2611.26832`) read in full; hypotheses H1–H6 and falsification criteria locked before any empirical data.
2. **Core Modular Codebase + 13/13 Unit & Math Verification Tests** (`commits a4e646d, c019c76, 825c4e9, 5e15ce2`) — Strict anti-leakage guards, causal-masking zero-gradient proof, prefix-cache equivalence (`< 1e-6`), visualization & GitHub Pages builder, HF Hub sync.
3. **Phase 1–3 Zero-Training Screening, 24-Layer Probes, & Prompt-Ordered Frozen Planes** (`commits 2a80672, b2808c3`, synced to HF) — Discovered `L15` `full_attention` routing cliff (`R²: 0.144 -> 0.807`) and 8.3× prompt-ordered operand-slot binding (`a -> offset`, `b -> input-month`).
4. **Stage 1A Complete: Untrained Base (`base_direct`, `base_cot`) + Track B1 Latent-Action GRPO (`g12`, `g2`, `g1`, seed 42)** (`commit 1cd2df5`, synced to HF):
   - *Positive:* Strong OOD `25–96` circular geometry generalization (`input-month__p12` `0.508 -> 0.795`, `input-month__p10` `0.482 -> 0.805`, `offset__p10` `0.388 -> 0.645`, WikiText-2 PPL unchanged at `23.68`).
   - *Negative:* Late single-position `L15 -> L16` editing did not improve `25–96` accuracy (`10.1% -> 7.9% / 10.3% / 9.5%`).

## Currently Running
- **Stage 1B — Main Method #2: Track B2 Antithetic ES (`rl_es_geom_g12`, `rl_es_geom_g2`, `rl_es_procrustes_r2`, seed `42`)** on `Qwen/Qwen3.5-2B` (`edit_layer = 4` early all-position rank-1 MLP LoRA -> `supervise_layer = 16`, 200 steps, `2K=24` antithetic perturbations/step, `microbatch=210`). Estimated runtime: ~30–45 min total.

## Remaining Planned Work (~35% Complete Overall)
- **Stage 1C:** Main Method #3 — Track A Token-Space Geometric RLFR (`rlfr_token_cispo_g12`, `rlfr_token_cispo_g1`, seed `42`).
- **Mid-Point Adversarial Red-Team Review** (`reports/reviews/midpoint-review.md`).
- **Stage 2:** Falsification Controls (shuffled targets, random planes, span planes, random reward, format-only).
- **Stage 3:** Baselines (`oracle_diff_geom`, `baseline_task_ce_r1/r8`, `baseline_rlvr_cot`).
- **Stage 4:** Ablations (no-spread H4, live-student probe H2, dynamic frame H5, answer-circle, hybrid `L15` vs `L4` H6, cross-model `Qwen3-1.7B` / `Qwen3.5-0.8B`), 3-seed replication (`42, 43, 44`), hyperparameter sweeps, and causal subspace activation patching.
- **Final Deliverables:** Complete `README.md`, interactive GitHub Pages deployment, compiled LaTeX `reports/paper.pdf` (author: Libor "Burny" Burian) + `reports/summary.md`, final NeurIPS red-team review, final GitHub + HF sync.
