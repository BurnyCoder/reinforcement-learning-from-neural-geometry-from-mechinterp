# Executive Summary — Reinforcement Learning from Neural Geometry

**Author:** Libor "Burny" Burian (Hypercurious Lab, `burian.lib@gmail.com`)  
**Date:** 2026-12-16  
**Full Paper:** [reports/paper.pdf](paper.pdf) ([reports/paper.tex](paper.tex))  
**Interactive Explorer:** [https://burnycoder.github.io/reinforcement-learning-from-neural-geometry-from-mechinterp/](https://burnycoder.github.io/reinforcement-learning-from-neural-geometry-from-mechinterp/)

---

## Core Question
Can reinforcement learning (RL) teach a large language model out-of-distribution (OOD) calendar arithmetic (`"What month is {offset} months after {input}?"`, trained strictly on sums `2–24`, evaluated on unseen sums `25–96`) **purely by rewarding smaller deviations between measured internal neural geometry and idealized circular loops**—with **zero ground-truth answer labels** and **zero backpropagation through the LLM or geometry objective**?

## Headline Positive Results
1. **Label-Free, Gradient-Free RL Delivers Large OOD Gains & Beats Answer-Supervised Cross-Entropy on Far-OOD (`meta-llama/Llama-3.1-8B`, 4-bit NF4, `L4 -> L18`):**
   - Track B2 Antithetic Evolution Strategies rewarding $-\mathcal{L}_{\mathrm{geom}}$ on base-10 Fourier operand rings (`rl_es_geom_g2`) lifts held-out `25–96` OOD accuracy from **`18.3% -> 32.5%`** (`+14.2 pp`, paired 95% CI `[+11.5, +17.0]` pp, Holm $p = 2.5 \times 10^{-22}$), while preserving WikiText-2 perplexity (`13.77 -> 13.79`).
   - On far-OOD sums (`49–96`) and locked far-OOD sums (`37–96`), zero-label `rl_es_geom_g2` reaches **`37.2%`** and **`32.6%`**, outperforming **both** matched rank-1 (`25.2%` / `28.3%`) and 8×-larger rank-8 (`30.4%` / `26.1%`) answer-supervised Cross-Entropy LoRA baselines!
2. **Non-Differentiable Intrinsic Circularity RL Works Without Pinning Coordinates (`H5`):**
   - Rewarding similarity-invariant batch Procrustes $R^2$ (`rl_es_procrustes_r2_g2`, requiring no fixed center $c_0$, scale $\alpha_r$, or orientation $Q_0$) lifts `25–96` to **`28.9%`** (`+10.6 pp`, Holm $p = 1.9 \times 10^{-9}$), `2–24` to **`87.1%`**, and far-OOD `49–96` to **`31.8%`** (also beating rank-1 and rank-8 answer-supervised CE).
3. **Airtight Causal Falsification on Parameter-Space RL:**
   - All completed matched negative controls on `Llama-3.1-8B` collapse at or below base: shuffled circular angles (`9.6%`, near 8.3% chance), random planes (`17.8%`), and span-scrambled planes (`16.6%`; `2–24` drops `-30.0 pp`). Both ES methods beat every control by `+11.1 to +22.9 pp` ($p \le 3.9 \times 10^{-11}$).
4. **Emergent Unsupervised Sum Rings Strongly Predict Far-OOD Accuracy:**
   - Despite `sum` carriers being programmatically blocked during training, early-layer operand RL emergently sharpens held-out `sum__p10` rings (`0.564 -> 0.756` ES; `0.795` Procrustes $R^2$). Across all 16 non-sweep Llama runs, unsupervised `sum__p10` $R^2$ correlates with far-OOD accuracy at **Pearson $r = 0.867$ ($p = 1.4 \times 10^{-5}$)** and **Spearman $\rho = 0.921$ ($p = 4.3 \times 10^{-7}$)**.

## Headline Negative Results & Boundary Conditions
1. **Causal-Masking Advantage Collapse (Theorem 1):** Naive token-space GRPO on direct single-token prompts produces identically zero advantage under any prompt-end geometric reward, necessitating either CoT token rollouts (Track A) or latent/parameter-space RL (Track B).
2. **Track A CoT Shuffled-Control Confounder (`Qwen/Qwen3-4B`):** While `rlfr_token_cispo_g1` lifts `25–96` from `42.0% -> 55.2%` (`+13.2 pp`), format-only fails (`41.2%`), and live student probing collapses `-7.9 pp` below frozen `RLFR-Base` (`43.3%` vs `51.2%`, confirming Prasad et al. Fig. 2), `ctl_a_shuffled` still lifts `25–96` to `52.4%` (`+10.4 pp`) via spurious CoT template elicitation while hurting `2–24` by `-15.2 pp`.
3. **Late Single-Position Track B1 Fails OOD:** Latent-Action GRPO at `L15` sharpens in-range operand circles yet fails OOD on both `Qwen3.5-2B` (`10.3%`) and `Llama-3.1-8B` (`18.3%`), proving early all-position editing (`L4`) is causally necessary.
4. **Readout-Circuit Capacity Threshold (`Qwen/Qwen3.5-2B`):** Despite a sharp Layer-15 `full_attention` routing cliff (`R²: 0.144 -> 0.807`) and 2.0×–5.8× emergent `sum__p10` amplification, even exact differentiable supervision caps `25–96` at `11.6%`.
5. **Oracle Recovery Gap:** At 180 ES steps, `rl_es_geom_g2` recovers `47.3%` of exact differentiable oracle's `25–96` gain (`48.4%`) and `59.4%` of its `49–96` gain (`46.7%`), below H1's preregistered 65% clause.
