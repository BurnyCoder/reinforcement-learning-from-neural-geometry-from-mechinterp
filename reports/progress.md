# Project Progress Report

**Last Updated:** 2026-12-07 14:10 CET  
**Live Dashboard:** `http://127.0.0.1:8765`

## Completed Milestones (~42% Complete Overall)
1. **Literature Review, SoTA Review, & Timestamped Preregistration** (`commit 20f46d4`) — Full papers (`2405.14860`, `2602.10067`, `2611.26832`) analyzed; hypotheses H1–H6 and falsification criteria locked before empirical runs.
2. **Core Modular Codebase + 13/13 Unit & Math Verification Tests** (`commits a4e646d..0a63b74`) — Exact prefix caching (`< 1e-6`), automatic 4-bit NF4 support (`bitsandbytes`), exact two-pass checkpointed diff-geometry, Track A bounded format-dominant reward & gradient checkpointing, multi-model reporting & GitHub Pages explorer.
3. **`Qwen/Qwen3.5-2B` Complete Sub-Threshold Study (10 Runs, `N=1,074` Each):**
   - `base_direct` (`10.1%`), `base_cot` (`9.3%`), Track B1 (`g12: 7.9%`, `g2: 10.3%`, `g1: 9.5%`), Track B2 ES (`g12: 10.3%`, 2.0× unsupervised `sum__p10`), Differentiable Oracle (`g12: 11.6%` with **`49–96 = 13.0%`**, `g2: 10.2%` with **5.8× `sum__p10`**, `g1: 8.3%` with `im__p12 R²=0.948`), and `baseline_task_ce_r1` (`14.8%`, `49–96 = 10.6%`, destroyed internal circles).
   - *Key Positive Discovery:* Early-layer output-free geometry (both pure zero-backprop ES and diff-oracle) emergently amplifies unsupervised OOD sum rings (`2.0×–5.8×`) and beats `task_ce_r1` on far-OOD `49–96` (`13.0%` vs `10.6%`), while `task_ce_r1` destroys operand geometry (`offset__p10`: `0.388 -> 0.036`).
   - *Key Negative Discovery:* `Qwen3.5-2B` sits below the mod-12 readout-circuit threshold (`sum__p12 = 0.001`), capping even exact diff-oracle `25–96` at `11.6%`.
4. **Cross-Model Screening (`5` Models Done + `1` Running) & `Qwen/Qwen3-4B` Setup (`commits f63b189, cc92d48`):**
   - Screened `Qwen3.5-0.8B`, `Qwen3-1.7B`, `Qwen3.5-2B`, `Qwen3-4B` (`CoT 25–96 = 42.0%` full `N=1,074`!), `Qwen3-8B` (`Direct 2–24 = 60.0%`, `CoT 25–96 = 70.0%`).
   - Built leak-free probes, frozen planes (`L24–L27`), and full `N=1,074` `base_direct` + `base_cot` baselines for `Qwen/Qwen3-4B`.
   - Verified Hugging Face download access to **`meta-llama/Llama-3.1-8B`** (the backbone of [Todd et al., 2026](https://arxiv.org/abs/2611.26832): untrained bf16 base `36.3%` on all 1,074 months prompts, geometry LoRA `73.3%`, task LoRA `71.9%`; Tables 1, 2 and 9). *Corrected 2026-12-09: an earlier version quoted `34.4% -> 67.6%`, which the paper does not report; `67.6%` is its offset-only geometry LoRA in Table 5.*

## Currently Running
- `task-603`: Zero-training screening of `Qwen/Qwen2.5-7B-Instruct` (shard download 2/4 flushed in parallel; finishing shortly).
- `task-604` (daemon): Live dashboard at `http://127.0.0.1:8765`.

## Immediate Next Steps & Remaining Plan
1. **Finish `Qwen2.5-7B-Instruct` Screening & Screen `meta-llama/Llama-3.1-8B` (4-bit NF4):** Lock the strongest above-threshold Direct backbone (`Llama-3.1-8B` / `Qwen2.5-7B-Instruct`) where `oracle_diff_geom` shows double-digit OOD `25–96` gain.
2. **Stage 1C — Track A Token-Space Geometric RLFR on `Qwen/Qwen3-4B` (`base_cot 25–96 = 42.0%`):** Run `rlfr_token_cispo_g12`, `rlfr_token_cispo_g1`, controls (`ctl_a_format_only`, `ctl_a_shuffled`), live-student probe ablation (`abl_a_live_student_probe`), and `baseline_rlvr_cot` (`uses_output_labels=True`).
3. **Direct-RL Full Suite on Above-Threshold Backbone (`meta-llama/Llama-3.1-8B`):** Probes + planes -> Track B1 Latent-Action GRPO (`g12, g2, g1`), Track B2 Antithetic ES (`neg_geom_loss` + non-differentiable `procrustes_r2`), all 4 falsification controls, differentiable oracle & `task_ce` baselines, ablations (`no_spread`, `dynamic_frame`, `answer_circle`), 3-seed replication (`42, 43, 44`), hyperparameter sweeps, and causal subspace activation patching (`H6`).
4. **Mid-Point & Final NeurIPS Red-Team Reviews (`reports/reviews/`), Complete `README.md`, GitHub Pages Deployment, and Compiled LaTeX `reports/paper.pdf` (Author: Libor "Burny" Burian) + `reports/summary.md`.**
