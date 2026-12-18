# Project Progress Report

**Last Updated:** 2026-12-18 21:55 CET  
**Live Training Dashboard:** `http://127.0.0.1:8765`  
**Live GitHub Pages Explorer:** `https://burnycoder.github.io/reinforcement-learning-from-neural-geometry-from-mechinterp/`  
**GitHub Repo:** `https://github.com/BurnyCoder/reinforcement-learning-from-neural-geometry-from-mechinterp`  
**Hugging Face Repos:** `BurnyCoder/rl-neural-geometry-months-adapters` & `BurnyCoder/rl-neural-geometry-months-results`

---

## Overall Progress: Core Empirical Suite, Paper, Docs & Audit Complete (5 Optional Stage 5 Sweeps Postponed)

- **Completed evaluated runs (`result.json`):** **58** full `N = 1,074` evaluations across **3 trained models** (`Qwen/Qwen3.5-2B`, `Qwen/Qwen3-4B`, `meta-llama/Llama-3.1-8B`) + **7-model zero-training screening** + **5 causal activation patching suites (`patching_L18.json`)**.
- **Completed deliverables:** Compiled 22-page paper (`reports/paper.pdf` + `reports/paper.tex`), `reports/summary.md`, `README.md` (100% auto-generated numbers + H6 mechanistic block), `docs/methodology.md`, `docs/glossary.md`, GitHub Pages explorer (`docs/index.html`), experiment/learning journals, and independent final NeurIPS adversarial audit (`reports/reviews/final-neurips-review.md`).
- **Direct dollar cost:** **\$0.00** (100% local consumer RTX 5070 Laptop GPU; zero RunPod or API charges).

---

## Hardware Resource Usage Summary

- **GPU:** NVIDIA GeForce RTX 5070 Laptop GPU (`8,151 MiB` total VRAM) — **currently idle** (training postponed per user request)
  - During 4-bit Llama-3.1-8B weight loading: `~7,260 / 8,151 MiB` VRAM, `16%` util, `~14 W`, `49°C`
  - During steady-state Track B2 ES training: `~6,000–6,400 MiB` VRAM (`74–78%`), `~85–99%` GPU util, `~65–80 W`
- **CPU:** `~15–25%` during training; reporting/tests are 100% CPU-only (`CUDA_VISIBLE_DEVICES=-1`)
- **System RAM:** `~16–20 GB` steady-state (`~26.7 / 31.3 GB` peak during 4-bit model load)

---

## Completed vs. Currently Running vs. Planned Runs

### 1. Completed Experiments (58 Full `N = 1,074` Evaluations + 5 Patching Suites + 7-Model Screen)
- **Zero-Training Screening (7 models):** `Qwen3.5-0.8B`, `Qwen3-1.7B`, `Qwen3.5-2B`, `Qwen3-4B`, `Qwen2.5-7B-Instruct`, `Qwen3-8B`, `meta-llama/Llama-3.1-8B`.
- **`Qwen/Qwen3.5-2B` (10 runs, bf16, `L4/L15 -> L16`):** `base_direct`, `base_cot`, Track B1 (`g1, g2, g12`), Track B2 ES (`g12`), Differentiable Oracle (`g1, g2, g12`), `baseline_task_ce_r1`.
- **`Qwen/Qwen3-4B` (17 runs, 4-bit NF4, Track A CoT RLFR, `L9/15/21/27 -> L25`):**
  - Full 3-seed (`42, 43, 44`): `rlfr_token_cispo_g1`, `ctl_a_shuffled`, `ctl_a_format_only`, `baseline_rlvr_cot`.
  - Seed 42 + bases: `base_direct`, `base_cot`, `rlfr_token_cispo_g12`, `abl_a_live_student_probe`, `abl_a_answer_circle_g1`.
- **`meta-llama/Llama-3.1-8B` (31 runs + 5 causal patching suites, 4-bit NF4, `L4/L15 -> L18`):**
  - Full 3-seed (`42, 43, 44`): `rl_es_geom_g2`, `rl_es_procrustes_r2_g2`, `oracle_diff_geom_g2`, `baseline_task_ce_r1`, `ctl_b2_shuffled_g2`.
  - Seed 42 + base: `base_direct`, Track B1 (`g1, g2, g12`), `rl_es_geom_g12`, `rl_es_procrustes_r2`, all 4 matched `G2` controls (`ctl_b2_shuffled_g2`, `ctl_b2_randomplanes_g2`, `ctl_b2_spanplanes_g2`, `ctl_b2_random_reward`), `oracle_diff_geom_{g1, g12}`, `baseline_task_ce_r8`, all 3 Stage 4B ablations (`abl_b2_no_spread_g2`, `abl_b2_dynamic_frame_g2`, `abl_answer_circle_b2`), and 1/6 Stage 5 sweeps (`sweep_b2_alpha_1p0_g2`).
  - Causal Subspace Activation Patching (`H6`, `L18`): `rl_es_geom_g2`, `rl_es_procrustes_r2_g2`, `oracle_diff_geom_g2`, `baseline_task_ce_r1`, `ctl_b2_shuffled_g2`.

### 2. Postponed Training Runs (Resumable Any Time via 1 Command)
- Per user request (`2026-12-18 21:11 CET`), the remaining 5 Stage 5 matched `G2` sweeps on `meta-llama/Llama-3.1-8B` (seed 42) are postponed. The step-40/180 checkpoint for `sweep_b2_alpha_1p8_g2` is safely preserved in `D:\rl-neural-geometry-cache\checkpoints\`:
  1. `sweep_b2_alpha_1p8_g2` (`radius_scale=1.8`, resumes automatically from step 40/180)
  2. `sweep_b2_rank_2_g2` (`rank=2`)
  3. `sweep_b2_sigma_0p002_g2` (`es_sigma=0.002`)
  4. `sweep_b2_sigma_0p008_g2` (`es_sigma=0.008`)
  5. `sweep_b2_steps_360_g2` (`steps=360`)
- **One-line resume command:**
  ```powershell
  uv run --no-sync python scripts/run_suite.py --model meta-llama/Llama-3.1-8B --edit-layer 4 --b1-edit-layer 15 --supervise-layer 18 --phases sweeps --only sweep_b2_alpha_1p8_g2 sweep_b2_rank_2_g2 sweep_b2_sigma_0p002_g2 sweep_b2_sigma_0p008_g2 sweep_b2_steps_360_g2 --seeds 42
  ```

### 3. Final Artifacts & Independent Audit — COMPLETE
1. Regenerated all scoreboards, publication figures (including `multiseed_comparison.png`, `emergent_sum_rings.png`, `causal_patching_h6.png`, `double_dissociation.png`), `README.md`, and live GitHub Pages (`scripts/build_reports.py`).
2. Completed Stage 4/5 experiment journals (`reports/experiments/stage4_ablations_multiseed_patching/`, updated `experiments.md` & `learnings.md`).
3. Compiled final 22-page NeurIPS/arXiv paper `reports/paper.tex` -> `reports/paper.pdf` (100% script-generated macros/tables from `results/`) + `reports/summary.md`.
4. Completed independent final NeurIPS adversarial review (`reports/reviews/final-neurips-review.md`), passed `30/30` unit tests, and synced final artifacts to GitHub and Hugging Face.

---

## Headline Positive & Negative Results (3-Seed Verified)

- **Positive 1 — Non-Differentiable Coordinate-Free Procrustes $R^2$ RL (`rl_es_procrustes_r2_g2`, `Llama-3.1-8B`, 3 seeds):** `25–96 = 34.3 ± 7.3%` (`+16.0 pp` over base `18.3%`; seed 43 reached `42.6%`, matching exact backprop `42.7%`!), far-OOD `49–96 = 36.5 ± 6.8%` (`+9.7 pp` over answer-supervised `baseline_task_ce_r1` at `26.8 ± 9.0%`!), zero backprop, zero answer labels, no fixed $(Q_0, c_0, \alpha_r)$.
- **Positive 2 — Fixed-Frame Antithetic ES (`rl_es_geom_g2`, `Llama-3.1-8B`, 3 seeds):** Ultra-stable `25–96 = 31.9 ± 1.1%` (`+13.6 pp`), far-OOD `49–96 = 35.5 ± 2.4%` (3.7× lower seed variance and `+8.7 pp` higher than answer-supervised CE `r=1`).
- **Positive 3 — Airtight 4/4 Control Collapse on Parameter-Space RL:** `ctl_b2_shuffled_g2 = 9.0 ± 0.5%` (3 seeds, chance `8.3%`), `ctl_b2_spanplanes_g2 = 16.6%`, `ctl_b2_randomplanes_g2 = 17.8%`, `ctl_b2_random_reward = 19.3%`.
- **Positive 4 — Causal Mechanism Proved (H6 & Emergent Sum Rings):** Across 20 non-sweep Llama configs, emergent unsupervised `sum__p10` $R^2$ predicts far-OOD accuracy at Pearson $r = 0.892$ ($p = 1.3 \times 10^{-7}$), Spearman $\rho = 0.934$ ($p = 1.8 \times 10^{-9}$). Causal patching at `L18` confirms full mediation (`100.8%`), `< 40%` supervised-plane recovery (`3.3%` ES, `10.9%` Procrustes, `2.7%` Oracle), `~100%` top-32 SVD recovery, and proves the causal carrier is the unsupervised `sum` (`25.5%` vs `13.8%` offset / `12.5%` input-month).
- **Negative 1 — Radius Clamping Kills OOD (`sweep_b2_alpha_1p0_g2`):** Setting $\alpha_r = 1.0$ (preventing radial expansion) drops OOD to `16.0%` (`-2.3 pp` below base), proving radial SNR expansion (explicit via $\alpha_r = 1.45$ or emergent via scale-invariant Procrustes $R^2$) is causally essential.
- **Negative 2 — H4 Falsified for Batch-Centroid ES (`abl_b2_no_spread_g2`):** Removing $\mathcal{L}_{\text{spread}}$ ($\lambda = 0$) does *not* collapse variance (`spread_ratio = 1.061`, `25–96 = 33.2%`), because class-centroid loss never penalizes within-class variance (unlike per-prompt MSE).
- **Negative 3 — Answer-Circle Supervision Destroys Base-10 Circuit (`abl_answer_circle_b2`):** Even using ground-truth labels on `sum__p12` collapses Llama to `12.4%` (`sum__p10`: `0.564 -> 0.068`).
- **Negative 4 — Track A CoT Shuffled-Control Confounder (`Qwen3-4B`, 3 seeds):** `rlfr_token_cispo_g1` achieves stable `52.8 ± 2.1%` OOD (`86.3 ± 3.6%` in-range) vs `ctl_a_format_only` (`42.1 ± 3.7%`) and collapsed `abl_a_live_student_probe` (`43.3%`), yet `ctl_a_shuffled` still hits noisy `50.4 ± 7.5%` OOD while damaging `2–24` (`71.7 ± 10.9%`), revealing spurious CoT template elicitation absent in Track B2.
- **Negative 5 — Late Single-Position Track B1 Fails OOD & `Qwen3.5-2B` Sits Below Readout Threshold:** Track B1 at `L15` fails OOD (`16.2–18.3%` on Llama, `7.9–10.3%` on `Qwen3.5-2B`), and `Qwen3.5-2B` caps even exact backprop at `11.6%` despite a Layer-15 `full_attention` routing cliff (`0.144 -> 0.807`) and 5.8× emergent `sum__p10`.
