# Executive Summary — Reinforcement Learning from Neural Geometry

**Author:** Libor "Burny" Burian (Hypercurious Lab, `burian.lib@gmail.com`)  
**Date:** 2026-12-18  
**Full Paper:** [reports/paper.pdf](paper.pdf) ([reports/paper.tex](paper.tex))  
**Interactive Explorer:** [https://burnycoder.github.io/reinforcement-learning-from-neural-geometry-from-mechinterp/](https://burnycoder.github.io/reinforcement-learning-from-neural-geometry-from-mechinterp/)  
**Evaluated Corpus:** **58** full `N = 1,074` evaluations across 3 trained models (`Qwen3.5-2B`, `Qwen3-4B`, `Llama-3.1-8B`), 7-model zero-training screening, full 3-seed (`42, 43, 44`) replication on both primary backbones, and 5 causal activation patching suites.

---

## Core Question
Can reinforcement learning (RL) teach a large language model out-of-distribution (OOD) calendar arithmetic (`"What month is {offset} months after {input}?"`, trained strictly on sums `2–24`, evaluated on unseen sums `25–96`) **purely by rewarding smaller deviations between measured internal neural geometry and idealized circular loops**—with **zero ground-truth answer labels** and **zero backpropagation through the LLM or geometry objective**?

## Headline Positive Results (3-Seed Verified)
1. **Non-Differentiable Coordinate-Free Procrustes $R^2$ RL Works Without Fixed Coordinates & Beats Answer-Supervised CE on Far-OOD (`meta-llama/Llama-3.1-8B`, 3 seeds):**
   - Rewarding scale-, shift-, and rotation-invariant batch Procrustes $R^2$ (`rl_es_procrustes_r2_g2`, requiring NO fixed $Q_0, c_0, \alpha_r$) raises OOD `25–96` accuracy from `18.3%` to **`34.3 ± 7.3%`** (`+16.0 pp`; seed 43 hit **`42.6%`**, matching exact backprop `oracle_diff_geom_g2` at `42.7%`!), far-OOD `49–96` to **`36.5 ± 6.8%`** (`+9.7 pp` over answer-supervised `baseline_task_ce_r1` at `26.8 ± 9.0%`!), and in-range `2–24` to **`85.6 ± 2.0%`**, preserving WikiText-2 PPL (`13.77 -> 13.78`).
   - Mechanistic explanation: scale-invariant Procrustes $R^2$ **spontaneously expands** shrunken OOD operand rings (`0.803× -> 1.116×` of in-range $r_0$), whereas clamping $\alpha_r = 1.0$ (`sweep_b2_alpha_1p0_g2`) shrinks them (`0.727×`) and collapses OOD accuracy to **`16.0%`** (`-2.3 pp` below base).
2. **Fixed-Frame Antithetic ES Achieves Ultra-Stable OOD Gains (`rl_es_geom_g2`, 3 seeds):**
   - `25–96` OOD: **`31.9 ± 1.1%`** (`+13.6 pp`, `±1.1%` SD!), far-OOD `49–96`: **`35.5 ± 2.4%`** (`+8.7 pp` over answer-supervised CE `r=1` with `3.7×` lower seed variance), locked `37–96`: **`31.6 ± 2.1%`**, PPL preserved (`13.77 -> 13.76`).
3. **Airtight 4/4 Negative Control Collapse on Parameter-Space RL (`Llama-3.1-8B`):**
   - Shuffled circular angles collapse dead onto 8.3% chance across all 3 seeds (`ctl_b2_shuffled_g2 = 9.0 ± 0.5%`), alongside `ctl_b2_spanplanes_g2 = 16.6%`, `ctl_b2_randomplanes_g2 = 17.8%`, and `ctl_b2_random_reward = 19.3%` (all defeated with $p \le 1.4 \times 10^{-21}$ for ES and $p \le 1.3 \times 10^{-8}$ for Procrustes $R^2$, **fully meeting H5**).
4. **Emergent Unsupervised Sum Rings & H6 Causal Patching Prove the Mechanism:**
   - Across all 20 non-sweep `Llama-3.1-8B` runs, emergent unsupervised `sum__p10` $R^2$ (never in the reward!) predicts far-OOD `49–96` accuracy at **Pearson $r = 0.892$ ($p = 1.3 \times 10^{-7}$)** and **Spearman $\rho = 0.934$ ($p = 1.8 \times 10^{-9}$)**.
   - Causal activation patching at `L18` confirms full mediation (`100.8%`), confirms **H6** (supervised operand planes recover only `3.3%` for ES and `10.9%` for Procrustes vs `62.6%`/`55.4%` for top-16 SVD and `~100%` for top-32 SVD), and proves the causal carrier is the **unsupervised `sum`** (`25.5%` synthetic per-sum mean vs `13.8%` offset and `12.5%` input-month).

## Headline Negative Results & Boundary Conditions
1. **Causal-Masking Advantage Collapse (Theorem 1):** Naive token-space GRPO on direct single-token prompts yields identically zero advantage under prompt-end geometric rewards.
2. **Track A CoT Shuffled-Control Confounder (`Qwen/Qwen3-4B`, 3 seeds):** `rlfr_token_cispo_g1` achieves stable `52.8 ± 2.1%` OOD (`86.3 ± 3.6%` in-range, `55.8 ± 1.3%` near-OOD) vs flat `ctl_a_format_only` (`42.1 ± 3.7%`) and collapsed live student probing (`43.3%` vs frozen `51.2%`); however, `ctl_a_shuffled` fluctuates noisily (`50.4 ± 7.5%` OOD while hurting `2–24` to `71.7 ± 10.9%`), revealing spurious CoT template elicitation absent from Track B2.
3. **H4 Falsified for Batch-Centroid ES (`abl_b2_no_spread_g2`):** Removing $\mathcal{L}_{\text{spread}}$ ($\lambda = 0$) yields `33.2%` OOD with `spread_ratio = 1.061` (no collapse), because centroid loss never penalizes within-class variance (unlike per-prompt MSE).
4. **Direct `sum__p12` Answer-Circle Supervision Collapses (`abl_answer_circle_b2`):** Even with ground-truth labels, forcing `sum__p12` destroys `sum__p10` (`0.564 -> 0.068`) and drops Llama to `12.4%`.
5. **Late Single-Position Track B1 Fails OOD & `Qwen3.5-2B` Sits Below Readout Threshold:** Track B1 at `L15` fails OOD (`16.2–18.3%` on Llama, `7.9–10.3%` on `Qwen3.5-2B`), and `Qwen3.5-2B` caps even exact backprop at `11.6%` despite a Layer-15 `full_attention` routing cliff (`0.144 -> 0.807`) and `5.8×` emergent `sum__p10`.
6. **Oracle Recovery Gap:** At 180 ES steps, 3-seed mean recovery is `58.0%` (Procrustes $R^2$) / `49.3%` (fixed-frame ES) of exact backprop (`45.9 ± 2.9%`, `+27.7 pp`), below H1 Clause 3's 65% threshold.
