# Reinforcement Learning from Neural Geometry (RLNG): rewarding a language model's internal month circle

Language models store the twelve months on a circle inside their activations. This project asks whether **reinforcement learning (RL) can teach calendar arithmetic** ("What month is eighty months after May?") **when the only reward is how closely that internal circle matches an ideal one**: no answer labels, and no gradients flowing through the geometry measurement. We train on small offsets, test on offsets the model never trained on, and compare against an exact-gradient oracle, a supervised baseline and the untrained model. All the statistics are preregistered.

**Author:** Libor "Burny" Burian, Hypercurious Lab ·
**Interactive explorer:** [burnycoder.github.io/reinforcement-learning-from-neural-geometry-from-mechinterp](https://burnycoder.github.io/reinforcement-learning-from-neural-geometry-from-mechinterp/) ·
**Adapters:** [HF model repo](https://huggingface.co/BurnyCoder/rl-neural-geometry-months-adapters) ·
**Raw results:** [HF dataset](https://huggingface.co/datasets/BurnyCoder/rl-neural-geometry-months-results) ·
**Preregistration:** [reports/preregistration.md](reports/preregistration.md) ·
**Paper:** [reports/paper.pdf](reports/paper.pdf) ([LaTeX](reports/paper.tex) · [Executive summary](reports/summary.md) · [NeurIPS review](reports/reviews/final-neurips-review.md))

<!-- BEGIN:status -->
**Status (auto-generated from `results/`):** 58 evaluated runs (40 unique configurations) across 3 models plus 5 causal activation patching suites and 7-model zero-training screen. Qwen3.5-2B (bf16, chat prompts): 10 runs (10 configs); Qwen3-4B (4-bit NF4, chat prompts): 17 runs (9 configs, up to 3 seeds); Llama-3.1-8B (4-bit NF4, raw prompts): 31 runs (21 configs, up to 3 seeds).

Additional suite configurations not run: 105 (cross-model / Stage 5 hyperparameter sweeps; remaining Stage 5 sweeps postponed with resume checkpoint preserved; see [to-do](#to-do)).
<!-- END:status -->

**Contents:**
[Visual summary](#visual-summary) ·
[TL;DR](#tldr) ·
[Highlights](#highlights-what-worked-and-what-did-not) ·
[Results](#results) ·
[Mechanistic analysis](#mechanistic-analysis-emergent-sum-rings-radial-expansion-and-causal-patching) ·
[Concrete inputs and outputs](#concrete-inputs-and-outputs) ·
[Method](#method) ·
[Architecture](#architecture) ·
[What happens when you run it](#what-happens-when-you-run-it) ·
[Features](#features) ·
[Install](#install) ·
[Usage](#usage) ·
[Reproducibility](#reproducibility) ·
[Repository layout](#repository-layout) ·
[Limitations](#limitations-and-deviations-from-the-preregistration) ·
[To-do](#to-do) ·
[References](#references)

---

## Visual summary

**The whole project in one image** (sized for an X/Twitter post). Left: the emergent unsupervised `sum mod 10` circle (never included in any reward) of the untrained model next to the best label-free RL run. Right: the mean change in held-out accuracy for every trained configuration, with paired `95%` prompt-bootstrap confidence intervals.

![Overview: month circles before/after and the accuracy gain of every run](results/figures/summary/overview_x_post.png)

**Conference poster** (NeurIPS-style landscape layout: motivation, method diagram, all results, hypothesis status, limitations; click for full size):

<a href="results/figures/summary/poster_neurips.png"><img src="results/figures/summary/poster_neurips.png" width="720" alt="Poster summarising motivation, method, results and limitations"></a>

**Animated month circles.** Each frame is one *finished run* of Llama-3.1-8B, not a training step, and nothing is interpolated between frames. Coloured dots are where the model puts each input month (projected onto the frozen month-circle plane), grey circles mark the ideal ring, and thin lines link each month to its ideal position. The frame title gives that run's out-of-distribution (OOD) accuracy and how well the points fit the ring (R²).

<img src="results/figures/summary/month_circle_flipbook_meta-llama__Llama-3.1-8B.gif" width="420" alt="Flipbook of Llama-3.1-8B month circles, one frame per finished run">

<details><summary>Flipbooks for the other models</summary>

| Qwen3.5-2B | Qwen3-4B |
| :---: | :---: |
| <img src="results/figures/summary/month_circle_flipbook_Qwen__Qwen3.5-2B.gif" width="380" alt="Qwen3.5-2B month-circle flipbook"> | <img src="results/figures/summary/month_circle_flipbook_Qwen__Qwen3-4B.gif" width="380" alt="Qwen3-4B month-circle flipbook"> |

</details>

The [interactive explorer](https://burnycoder.github.io/reinforcement-learning-from-neural-geometry-from-mechinterp/) (GitHub Pages, built from `docs/`) has filterable tables and plots of every run. During training, a live dashboard (`uv run python -m rl_neural_geometry.dashboard`, see [Usage](#usage)) streams reward, R², KL and spread curves.

---

## TL;DR

### For everyone

Inside a language model, every word becomes a long list of numbers. For month names those numbers trace out a **circle**, like the hours on a clock ([Engels et al., 2024](https://arxiv.org/abs/2405.14860); [Goodfire](https://www.goodfire.com/research/the-world-inside-neural-networks)). [Todd et al. (2026)](https://arxiv.org/abs/2611.26832) showed that **pulling this circle into a cleaner shape** makes a model better at calendar questions, without ever showing it a correct answer. They did it with calculus: they computed exactly how to nudge the weights so the circle gets rounder.

We ask a harder question. **Can a model learn the same skill by trial and error (reinforcement learning)**, where the only feedback is a score saying "your circle got rounder" or "it got messier"? We use three models and three training recipes, train on small offsets (sums up to `24`), and test on much larger offsets the model never trained on.

**What we found (verified across three seeds on headline runs, six negative control configurations, ablations, and causal activation patching):**
- **Label-free trial-and-error RL works on Llama-3.1-8B — and beats answer-supervised training on far out-of-distribution sums.** Using evolutionary search over tiny rank-one weight adapters (Track B2), rewarding cleaner base-ten Fourier rings on input months and offsets alone raises held-out calendar arithmetic accuracy substantially across three seeds without ever seeing a single answer or passing gradients through the geometry loss. On the hardest unseen sums (`49`–`96`), this zero-label RL method outperforms matched rank-one and eight-times-larger rank-eight supervised baselines trained directly on the ground-truth answers, while leaving general language fluency (WikiText-2 perplexity) unchanged.
- **Rewarding intrinsic circularity without any fixed reference frame works even better — and discovers radial expansion on its own.** Switching to a non-differentiable, scale-, shift-, and rotation-invariant Procrustes circularity reward (`rl_es_procrustes_r2_g2`) needs no frozen orientation or target radius, yet matches or exceeds fixed-frame RL across three seeds (one seed matches the exact-calculus oracle). Clamping the target ring radius to base scale (`alpha_r = 1.0`) collapses out-of-distribution accuracy below the untrained model, whereas scale-invariant Procrustes RL spontaneously expands out-of-distribution operand circles on its own.
- **Every matched negative control fails, and causal surgery proves *how* it works.** On Llama-3.1-8B, all four negative controls (shuffled ring angles, random planes, span-scrambled planes, and random scalar rewards) fail to beat the base model; shuffled ring angles actively destroy performance down to random chance across all three seeds. Causal activation patching at layer `18` proves that the trained model's gain does not live solely in the supervised input/offset planes: instead, cleaning up the input representations causes an *unsupervised* `sum` ring to emerge downstream, and patching a synthetic per-sum vector inside the top-sixteen difference subspace recovers roughly half of the entire behavioral gain (while offset-only and month-only controls drop below base).
- **Clear negative results and paradigm boundaries.** Late-layer latent-action policy gradients (Track B1) fail to improve accuracy on every model despite making the input circle rounder. On the smaller `Qwen3.5-2B` model, even exact calculus fails to lift accuracy because its downstream readout circuit sits below a capacity threshold. When letting `Qwen3-4B` think out loud (Track A chain-of-thought RL), rewarding the period-twelve month loop yields consistent three-seed gains over base and format-only controls, while a live-student probe collapses from probe drift — yet a shuffled-angle chain-of-thought control produces noisy, high-variance gains on long sums while hurting in-range accuracy, showing that verbal chain-of-thought elicitation is far less cleanly falsifiable than direct-prompt internal-geometry RL.

### For ML and interpretability researchers

We test **RL from neural geometry (RLNG)**: training lightweight LoRA or latent policies purely from scalar rewards measuring proximity between internal activation centroids and idealized circular manifolds ([Engels et al., 2024](https://arxiv.org/abs/2405.14860); [Todd et al., 2026](https://arxiv.org/abs/2611.26832)) — with **zero output-answer labels** and **zero backpropagation through the geometric evaluator**, extending features-as-rewards ([RLFR, Prasad et al., 2026](https://arxiv.org/abs/2602.10067)) from sparse-autoencoder features to continuous geometric structures.

**Resolving the causal-masking zero-advantage constraint.** On Todd et al.'s single-token prompt, autoregressive causal masking makes prompt-end activations independent of sampled answer tokens, so standard token-space policy gradient has identically zero advantage (verified in `tests/test_rl_math.py`). We compare three remedies head-to-head:
- **Track B2 (Direct-Prompt Antithetic ES / PGPE):** black-box forward-only evolutionary search on rank-one MLP LoRA weights (`edit_layer = 4 -> supervise_layer = 18` on `Llama-3.1-8B`), supporting both fixed-frame $-\mathcal{L}_{\text{geom}}$ and **non-differentiable, coordinate-free batch Procrustes $R^2$**.
- **Track B1 (Direct-Prompt Latent-Action GRPO):** stochastic low-rank Gaussian residual policy with analytic Gaussian KL.
- **Track A (Token-Space CoT RLFR with CISPO):** policy-gradient rollouts over chain-of-thought completions where geometry is read at the pre-answer token through the **frozen base model** (`RLFR-Base`, ablated against live `RLFR-Student`) with a format gate and `k3` KL penalty.

**Key empirical findings.** All tracks are benchmarked against exact-backprop differentiable geometry (`oracle_diff_geom`), answer-supervised Cross-Entropy (`baseline_task_ce`), verifiable-outcome RLVR (`baseline_rlvr_cot`), untrained bases, six negative-control configurations, targeted ablations (H4 spread removal, dynamic frame, answer-circle supervision, live-student probe, radius clamping), and H6 causal subspace activation patching at `L18`. Primary evaluation is exact-month accuracy on held-out sums `25`–`96` (plus locked far-OOD `37`–`96` and `49`–`96`), with paired prompt-bootstrap `95%` CIs, exact McNemar tests, and within-model Holm–Bonferroni correction. Full details and formal proofs appear in [reports/paper.pdf](reports/paper.pdf).

---

## Highlights: what worked and what did not

Generated from `results/scoreboard_<model>.json` by `scripts/build_reports.py`. "Better" or "worse" means significant after Holm correction; everything else is "no significant change".

<!-- BEGIN:highlights -->
**What worked** (significant gain on held-out sums 25–96, no answer labels used):
- Llama-3.1-8B (4-bit NF4, raw prompts), Oracle: backprop through geometry loss, G2 base-10 rings (`oracle_diff_geom_g2`, 3 seeds): 18.3% → **45.9±2.9%** (+27.7 pp, paired 95% CI [+24.5, +30.8], Holm p = 7.1e-50).
- Llama-3.1-8B (4-bit NF4, raw prompts), Oracle: backprop through geometry loss, G1+G2 (`oracle_diff_geom_g12`): 18.3% → **40.3%** (+22.0 pp, paired 95% CI [+18.8, +25.3], Holm p = 6.8e-35).
- Llama-3.1-8B (4-bit NF4, raw prompts), Track B2 antithetic ES, Procrustes-R² reward, G2 base-10 rings (`rl_es_procrustes_r2_g2`, 3 seeds): 18.3% → **34.3±7.3%** (+16.0 pp, paired 95% CI [+13.5, +18.6], Holm p = 2.6e-09).
- Llama-3.1-8B (4-bit NF4, raw prompts), Ablation: Track B2 antithetic ES, G2 base-10 rings (`abl_b2_no_spread_g2`): 18.3% → **33.2%** (+14.9 pp, paired 95% CI [+12.0, +17.8], Holm p = 4.7e-22).
- Llama-3.1-8B (4-bit NF4, raw prompts), Ablation: Track B2 antithetic ES, G2 base-10 rings (`abl_b2_dynamic_frame_g2`): 18.3% → **32.5%** (+14.2 pp, paired 95% CI [+11.1, +17.4], Holm p = 1.2e-17).
- Llama-3.1-8B (4-bit NF4, raw prompts), Track B2 antithetic ES, G2 base-10 rings (`rl_es_geom_g2`, 3 seeds): 18.3% → **31.9±1.1%** (+13.6 pp, paired 95% CI [+11.3, +16.0], Holm p = 3.6e-22).
- Qwen3-4B (4-bit NF4, chat prompts), Track A token-space RLFR (CISPO), G1 month circle (`rlfr_token_cispo_g1`, 3 seeds): 42.0% → **52.8±2.1%** (+10.8 pp, paired 95% CI [+7.3, +14.2], Holm p = 2.6e-09).
- Qwen3-4B (4-bit NF4, chat prompts), Track A token-space RLFR (CISPO), G1+G2 (`rlfr_token_cispo_g12`): 42.0% → **51.2%** (+9.1 pp, paired 95% CI [+4.6, +13.7], Holm p = 4.9e-04).
- Llama-3.1-8B (4-bit NF4, raw prompts), Track B2 antithetic ES, G1+G2 (`rl_es_geom_g12`): 18.3% → **27.4%** (+9.1 pp, paired 95% CI [+6.5, +11.8], Holm p = 7.5e-10).
- Qwen3-4B (4-bit NF4, chat prompts), Control: Track A token-space RLFR (CISPO) (`ctl_a_shuffled`, 3 seeds): 42.0% → **50.4±7.5%** (+8.4 pp, paired 95% CI [+4.9, +11.9], Holm p = 1.1e-05).

**What did not work** (no significant gain; grouped by method, no answer labels used):
- Track B1 latent-action GRPO: 6 configs (Qwen3.5-2B ×3, Llama-3.1-8B ×3); Δ from -2.2 to +0.2 pp; none significantly different from base.
- Track B2 antithetic ES: 7 configs (Qwen3.5-2B ×1, Llama-3.1-8B ×6); Δ from -9.3 to +2.4 pp; significantly worse: `ctl_b2_shuffled_g2` on Llama-3.1-8B.
- Oracle: backprop through geometry loss: 4 configs (Qwen3.5-2B ×3, Llama-3.1-8B ×1); Δ from -1.7 to +3.1 pp; none significantly different from base.
- Track A token-space RLFR (CISPO): 2 configs (Qwen3-4B ×2); Δ from +0.0 to +1.3 pp; none significantly different from base.

**Answer-supervised reference** (uses ground-truth answers, so not comparable to the label-free methods):
- Qwen3.5-2B (bf16, chat prompts), Supervised cross-entropy on answers (`baseline_task_ce_r1`): 10.1% → **14.8%** (+4.7 pp, ≈ no significant change, Holm p = 0.018).
- Qwen3-4B (4-bit NF4, chat prompts), RLVR: outcome reward on CoT answers (`baseline_rlvr_cot`, 3 seeds): 42.0% → **81.3±6.7%** (+39.3 pp, ▲ better, Holm p = 1.6e-49).
- Qwen3-4B (4-bit NF4, chat prompts), Ablation: Track A token-space RLFR (CISPO), G1 month circle (`abl_a_answer_circle_g1`): 42.0% → **39.2%** (-2.8 pp, ≈ no significant change, Holm p = 0.684).
- Llama-3.1-8B (4-bit NF4, raw prompts), Supervised cross-entropy on answers (`baseline_task_ce_r1`, 3 seeds): 18.3% → **39.2±3.6%** (+20.9 pp, ▲ better, Holm p = 1.1e-22).
- Llama-3.1-8B (4-bit NF4, raw prompts), Supervised cross-entropy on answers (`baseline_task_ce_r8`): 18.3% → **33.8%** (+15.5 pp, ▲ better, Holm p = 7.5e-13).
- Llama-3.1-8B (4-bit NF4, raw prompts), Ablation: Track B2 antithetic ES (`abl_answer_circle_b2`): 18.3% → **12.4%** (-5.9 pp, ▼ worse, Holm p = 0.002).

**Geometry improved without a behavioural gain** in 6 configs: the input-month circle R² on sums 25–96 rose by at least 0.05 while accuracy did not rise significantly. Largest first: `oracle_diff_geom_g1` on Qwen3.5-2B (R² 0.508 → 0.948, accuracy -1.7 pp); `rl_latent_grpo_g12` on Llama-3.1-8B (R² 0.227 → 0.552, accuracy -2.1 pp); `oracle_diff_geom_g12` on Qwen3.5-2B (R² 0.508 → 0.817, accuracy +1.5 pp); `rl_latent_grpo_g1` on Qwen3.5-2B (R² 0.508 → 0.795, accuracy -0.6 pp); `rl_latent_grpo_g12` on Qwen3.5-2B (R² 0.508 → 0.622, accuracy -2.2 pp); `rl_latent_grpo_g2` on Qwen3.5-2B (R² 0.508 → 0.601, accuracy +0.2 pp).

**Strength of evidence:** up to 3 seeds per configuration (multi-seed evidence (3 seeds on headline configs, 58 total evaluated runs)); 6 negative control configs (12 runs) and 5 causal activation patching suites are evaluated alongside the main methods (see [hypotheses](#preregistered-hypotheses-auto-checked)).
<!-- END:highlights -->

### What is new compared with prior work

- **Geometry as an RL reward rather than a differentiable loss.** [Todd et al. (2026)](https://arxiv.org/abs/2611.26832) backpropagate through the geometry loss ([code](https://github.com/goodfire-ai/geometric-supervision)). Here the same loss is only a scalar reward: no gradient passes through the probes or the ring fit. The Todd-style backprop run is kept as an *oracle* upper bound on the same models, layers and data.
- **The zero-advantage problem and three ways around it.** Rewarding prompt-end geometry with token-space RL fails by construction (causal masking makes every rollout's reward equal). This is proved in a unit test (`tests/test_rl_math.py`). The three tracks above are the three workarounds, and they are compared head to head.
- **Features-as-rewards on a mechanistically understood feature.** [RLFR (Prasad et al., 2026)](https://arxiv.org/abs/2602.10067) rewards sparse-autoencoder features. Here the reward is a known circular geometry ([Engels et al., 2024](https://arxiv.org/abs/2405.14860)), so the reward can be checked directly, for example as Procrustes R² of the month circle.
- **Coordinate-free, non-differentiable Procrustes R² RL (H5) and spontaneous radial expansion.** Beyond replacing differentiable $-\mathcal{L}_{\text{geom}}$ with a scalar reward, we optimize batch Procrustes $R^2$ directly — an objective invariant to scale, translation, and orthogonal rotation — eliminating the fixed base reference frame and target radius hyperparameter while uncovering that OOD radial SNR expansion emerges spontaneously (whereas clamping `alpha_r = 1.0` destroys generalization).
- **Emergent unsupervised `sum` carrier verified by causal subspace patching (H6).** Replicating and extending [Todd et al. (2026)](https://arxiv.org/abs/2611.26832) Tables 6–7 across five `Llama-3.1-8B` donors (including label-free ES and Procrustes $R^2$ RL plus a negative-control donor), we show that supervised input/offset planes alone carry little causal effect, while top-sixteen/top-thirty-two SVD difference subspaces — and specifically a synthetic per-`sum` centroid vector inside that subspace — causally transfer the arithmetic gain.
- **Paradigm double dissociation (H3) and mechanistic failure taxonomy.** Comparing direct-prompt base-ten Fourier rings (`G2`) against verbal CoT period-twelve loops (`G1`) reveals a sharp representation double dissociation, alongside a discrete `full_attention` routing cliff in hybrid Gated DeltaNet models (`Qwen3.5`), probe-drift collapse under live-student probes (`RLFR-Student`), and why batch-centroid ES does not collapse variance when the spread penalty is removed (falsifying H4 for batch-centroid objectives).

---

## Results

### Gain over the untrained base, every trained run

A filled marker means significant (exact McNemar, Holm-corrected); a hollow marker means not significant; a square marks the baseline that uses answer labels. Bars are paired `95%` bootstrap CIs on the accuracy difference over the held-out prompts. Each run is compared with the base in the same answer mode: direct-answer runs with `base_direct`, chain-of-thought runs with `base_cot`.

![Change in held-out accuracy vs. the matched base for every run](results/figures/summary/delta_vs_base.png)

### Multi-seed replication and paradigm double dissociation

Left: three-seed mean ± standard deviation (with individual seed markers) on `Llama-3.1-8B` (direct prompt) and `Qwen3-4B` (chain-of-thought), showing both held-out sums `25`–`96` and far-OOD sums `49`–`96`. Right: representation double dissociation comparing `G1` (period-twelve calendar circle) vs. `G2` (base-ten Fourier rings) across direct-prompt and verbal CoT tracks.

| Multi-seed accuracy & far-OOD superiority | Direct (`G2`) vs. CoT (`G1`) double dissociation |
| :---: | :---: |
| ![Three-seed comparison on Llama-3.1-8B and Qwen3-4B](results/figures/paper/multiseed_comparison.png) | ![Paradigm double dissociation between direct G2 and CoT G1](results/figures/paper/double_dissociation.png) |

### Mechanistic analysis: emergent sum rings, radial expansion, and causal patching

Even though **no label-free training run ever observes sums or answers**, sharpening input-month and offset Fourier rings at `L4 -> L18` causes an *emergent unsupervised* `sum mod 10` ring to crystallize downstream — strongly predicting far-OOD accuracy across all non-sweep `Llama-3.1-8B` runs. Causal subspace activation patching at `L18` confirms that the behavioral transfer travels through this emergent low-rank difference subspace (specifically its per-`sum` carrier), not through the supervised input/offset planes alone.

| Emergent unsupervised `sum__p10` rings vs. far-OOD | Causal subspace activation patching at `L18` (H6) |
| :---: | :---: |
| ![Emergent unsupervised sum__p10 ring R2 vs far-OOD accuracy](results/figures/paper/emergent_sum_rings.png) | ![Causal subspace activation patching at L18 across five donors](results/figures/paper/causal_patching_h6.png) |

<!-- BEGIN:mechanistic -->
#### Causal Subspace Activation Patching at Read Layer (H6, Todd et al. Tables 6–7)

| Donor config (seed 42) | Base OOD | Donor OOD | Full L18 (% rec) | Sup planes r=16 (% rec) | Random ctl | Top-16 SVD diff (% rec) | Top-32 SVD diff (% rec) | Syn per-`sum` | Syn `offset` / `input` | H6 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :--- |
| `baseline_task_ce_r1` | 18.3% | 39.9% | 39.7% (99%) | 19.0% (3%) | 19.0% | 26.0% (36%) | 33.2% (69%) | 25.9% | 17.4% / 12.2% | ✅ Met |
| `ctl_b2_shuffled_g2` | 18.3% | 9.6% | 9.0% | 18.5% | 18.7% | 10.3% | 8.8% | 10.3% | 9.7% / 10.1% | neg. control (causal harm) |
| `oracle_diff_geom_g2` | 18.3% | 48.4% | 46.9% (95%) | 19.1% (3%) | 18.6% | 32.9% (48%) | 41.6% (77%) | 32.3% | 14.5% / 10.8% | ✅ Met |
| `rl_es_geom_g2` | 18.3% | 32.5% | 32.6% (101%) | 18.8% (3%) | 18.7% | 27.2% (63%) | 33.2% (105%) | 25.5% | 13.8% / 12.5% | ✅ Met |
| `rl_es_procrustes_r2_g2` | 18.3% | 28.9% | 29.3% (103%) | 19.4% (11%) | 18.9% | 24.2% (55%) | 28.5% (96%) | 20.8% | 12.5% / 9.0% | ✅ Met |

#### Spontaneous OOD Radial Expansion vs. Radius Clamping (Llama-3.1-8B)

**Emergent unsupervised sum-circle correlation** across all 20 non-sweep Llama-3.1-8B configs (held-out `sum__p10` R² — never included in any reward — vs. far-OOD 49–96 accuracy): **Pearson r = 0.892** (p = 1.3e-07), **Spearman ρ = 0.934** (p = 1.8e-09).

| Config ID | Radial / frame rule | Mean OOD operand radius / base r₀ | Unsup `sum__p10` R² (25–96) | OOD 25–96 | Far-OOD 49–96 |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `base_direct` | Untrained base | **0.803×** | 0.564 | 18.3% | 23.3% |
| `sweep_b2_alpha_1p0_g2` | Fixed-frame ES, radius clamped α_r = 1.0 | **0.727×** | 0.528 | 16.0% | 18.2% |
| `rl_es_procrustes_r2_g2` | Scale-invariant Procrustes R² ES (no α_r!) | **1.116×** | 0.795 | 34.3±7.3% | 36.5±6.8% |
| `rl_es_geom_g2` | Fixed-frame ES, α_r = 1.45 | **1.179×** | 0.756 | 31.9±1.1% | 35.5±2.4% |
| `abl_b2_no_spread_g2` | Fixed-frame ES, λ = 0 (no spread term) | **1.171×** | 0.769 | 33.2% | 36.3% |
| `abl_b2_dynamic_frame_g2` | Dynamic-frame ES, α_r = 1.45 | **1.199×** | 0.788 | 32.5% | 34.7% |
| `oracle_diff_geom_g2` | Exact backprop oracle, α_r = 1.45 | **1.304×** | 0.861 | 45.9±2.9% | 44.8±1.6% |
<!-- END:mechanistic -->

### Side-by-side comparison with the baselines

<!-- BEGIN:side_by_side -->
Δ = run mean accuracy minus matched-base accuracy, in percentage points (pp). Direct-answer runs are compared with `base_direct`, chain-of-thought runs with `base_cot`. For multi-seed runs, Δ and the paired 95% prompt-bootstrap CI use the seed-averaged prompt scores (N = 864 prompts), and Holm p is the exact paired McNemar test on canonical seed 42 with Holm-Bonferroni correction within the model (α = 0.01). Verdict: ▲/▼ when Holm p < 0.01, ≈ otherwise.

#### Qwen3.5-2B (bf16, chat prompts)

| Run | What it is | Uses answer labels? | Δ 2–24 | Δ 25–48 | Δ 49–96 | **Δ 25–96** [paired 95% CI] | Holm p | Verdict vs. base |
| :--- | :--- | :---: | ---: | ---: | ---: | :--- | ---: | :--- |
| `base_direct` | Untrained base, direct answer | no | 37.6% | 11.1% | 9.5% | **10.1%** [8.1, 12.2] (absolute) | – | reference |
| `base_cot` | Untrained base, chain-of-thought | no | 29.5% | 9.4% | 9.2% | **9.3%** [7.4, 11.2] (absolute) | – | reference |
| `rl_latent_grpo_g1` | Track B1 latent-action GRPO, G1 month circle | no | +0.0 | -1.4 | -0.2 | **-0.6** [-2.3, +1.2] | 1.000 | ≈ no significant change |
| `rl_latent_grpo_g12` | Track B1 latent-action GRPO, G1+G2 | no | -2.9 | -2.1 | -2.3 | **-2.2** [-4.1, -0.5] | 0.174 | ≈ no significant change |
| `rl_latent_grpo_g2` | Track B1 latent-action GRPO, G2 base-10 rings | no | -0.5 | -1.4 | +1.0 | **+0.2** [-1.3, +1.7] | 1.000 | ≈ no significant change |
| `rl_es_geom_g12` | Track B2 antithetic ES, G1+G2 | no | +0.0 | -1.4 | +1.0 | **+0.2** [-1.5, +2.0] | 1.000 | ≈ no significant change |
| `oracle_diff_geom_g1` | Oracle: backprop through geometry loss, G1 month circle | no | +1.0 | -3.1 | -1.0 | **-1.7** [-3.7, +0.2] | 0.632 | ≈ no significant change |
| `oracle_diff_geom_g12` | Oracle: backprop through geometry loss, G1+G2 | no | -6.2 | -2.4 | +3.5 | **+1.5** [-0.9, +3.9] | 1.000 | ≈ no significant change |
| `oracle_diff_geom_g2` | Oracle: backprop through geometry loss, G2 base-10 rings | no | -9.0 | -3.5 | +1.9 | **+0.1** [-2.2, +2.3] | 1.000 | ≈ no significant change |
| `baseline_task_ce_r1` | Supervised cross-entropy on answers | **yes** | +62.4 | +12.2 | +1.0 | **+4.7** [+1.9, +7.8] | 0.018 | ≈ no significant change |

#### Qwen3-4B (4-bit NF4, chat prompts)

| Run | What it is | Uses answer labels? | Δ 2–24 | Δ 25–48 | Δ 49–96 | **Δ 25–96** [paired 95% CI] | Holm p | Verdict vs. base |
| :--- | :--- | :---: | ---: | ---: | ---: | :--- | ---: | :--- |
| `base_direct` | Untrained base, direct answer | no | 35.7% | 11.5% | 12.2% | **11.9%** [9.8, 14.1] (absolute) | – | reference |
| `base_cot` | Untrained base, chain-of-thought | no | 80.5% | 37.5% | 44.3% | **42.0%** [38.8, 45.4] (absolute) | – | reference |
| `rlfr_token_cispo_g1` | Track A token-space RLFR (CISPO), G1 month circle | no | +5.9 | +18.3 | +7.1 | **+10.8** [+7.3, +14.2] | 2.6e-09 | ▲ better |
| `rlfr_token_cispo_g12` | Track A token-space RLFR (CISPO), G1+G2 | no | -8.6 | -8.0 | +17.7 | **+9.1** [+4.6, +13.7] | 4.9e-04 | ▲ better |
| `baseline_rlvr_cot` | RLVR: outcome reward on CoT answers | **yes** | +18.1 | +45.0 | +36.5 | **+39.3** [+35.7, +42.8] | 1.6e-49 | ▲ better |
| `ctl_a_format_only` | Control: Track A token-space RLFR (CISPO) | no | -2.4 | -4.1 | +2.1 | **+0.0** [-2.4, +2.5] | 1.000 | ≈ no significant change |
| `ctl_a_shuffled` | Control: Track A token-space RLFR (CISPO) | no | -8.7 | +2.4 | +11.4 | **+8.4** [+4.9, +11.9] | 1.1e-05 | ▲ better |
| `abl_a_answer_circle_g1` | Ablation: Track A token-space RLFR (CISPO), G1 month circle | **yes** | -9.0 | -18.8 | +5.2 | **-2.8** [-7.2, +1.5] | 0.684 | ≈ no significant change |
| `abl_a_live_student_probe` | Ablation: Track A token-space RLFR (CISPO) | no | -10.5 | -14.9 | +9.4 | **+1.3** [-3.0, +5.6] | 1.000 | ≈ no significant change |

#### Llama-3.1-8B (4-bit NF4, raw prompts)

| Run | What it is | Uses answer labels? | Δ 2–24 | Δ 25–48 | Δ 49–96 | **Δ 25–96** [paired 95% CI] | Holm p | Verdict vs. base |
| :--- | :--- | :---: | ---: | ---: | ---: | :--- | ---: | :--- |
| `base_direct` | Untrained base, direct answer | no | 59.0% | 8.3% | 23.3% | **18.3%** [15.7, 20.8] (absolute) | – | reference |
| `rl_latent_grpo_g1` | Track B1 latent-action GRPO, G1 month circle | no | -11.0 | +0.7 | -2.4 | **-1.4** [-2.9, +0.1] | 0.481 | ≈ no significant change |
| `rl_latent_grpo_g12` | Track B1 latent-action GRPO, G1+G2 | no | +6.2 | +2.1 | -4.2 | **-2.1** [-4.3, +0.1] | 0.474 | ≈ no significant change |
| `rl_latent_grpo_g2` | Track B1 latent-action GRPO, G2 base-10 rings | no | -0.5 | +2.1 | -1.0 | **+0.0** [-1.9, +2.0] | 1.000 | ≈ no significant change |
| `rl_es_geom_g12` | Track B2 antithetic ES, G1+G2 | no | +27.6 | +14.9 | +6.2 | **+9.1** [+6.5, +11.8] | 7.5e-10 | ▲ better |
| `rl_es_geom_g2` | Track B2 antithetic ES, G2 base-10 rings | no | +19.0 | +16.3 | +12.3 | **+13.6** [+11.3, +16.0] | 3.6e-22 | ▲ better |
| `rl_es_procrustes_r2` | Track B2 antithetic ES, Procrustes-R² reward | no | +22.4 | +3.1 | +2.1 | **+2.4** [+0.0, +4.9] | 0.416 | ≈ no significant change |
| `rl_es_procrustes_r2_g2` | Track B2 antithetic ES, Procrustes-R² reward, G2 base-10 rings | no | +26.5 | +21.8 | +13.2 | **+16.0** [+13.5, +18.6] | 2.6e-09 | ▲ better |
| `oracle_diff_geom_g1` | Oracle: backprop through geometry loss, G1 month circle | no | +16.7 | +4.5 | +2.4 | **+3.1** [+1.2, +5.2] | 0.025 | ≈ no significant change |
| `oracle_diff_geom_g12` | Oracle: backprop through geometry loss, G1+G2 | no | +17.1 | +30.2 | +17.9 | **+22.0** [+18.8, +25.3] | 6.8e-35 | ▲ better |
| `oracle_diff_geom_g2` | Oracle: backprop through geometry loss, G2 base-10 rings | no | +30.5 | +39.8 | +21.6 | **+27.7** [+24.5, +30.8] | 7.1e-50 | ▲ better |
| `baseline_task_ce_r1` | Supervised cross-entropy on answers | **yes** | +41.0 | +55.7 | +3.5 | **+20.9** [+17.5, +24.4] | 1.1e-22 | ▲ better |
| `baseline_task_ce_r8` | Supervised cross-entropy on answers | **yes** | +41.0 | +32.3 | +7.1 | **+15.5** [+11.6, +19.4] | 7.5e-13 | ▲ better |
| `ctl_b2_random_reward` | Control: Track B2 antithetic ES | no | +4.8 | +2.4 | +0.3 | **+1.0** [-0.1, +2.3] | 0.544 | ≈ no significant change |
| `ctl_b2_randomplanes_g2` | Control: Track B2 antithetic ES, G2 base-10 rings | no | -9.0 | +3.1 | -2.3 | **-0.5** [-2.5, +1.6] | 1.000 | ≈ no significant change |
| `ctl_b2_shuffled_g2` | Control: Track B2 antithetic ES, G2 base-10 rings | no | -44.4 | +0.8 | -14.4 | **-9.3** [-12.4, -6.3] | 3.8e-06 | ▼ worse |
| `ctl_b2_spanplanes_g2` | Control: Track B2 antithetic ES, G2 base-10 rings | no | -30.0 | +5.2 | -5.2 | **-1.7** [-4.2, +0.7] | 0.574 | ≈ no significant change |
| `abl_answer_circle_b2` | Ablation: Track B2 antithetic ES | **yes** | -43.3 | +5.6 | -11.6 | **-5.9** [-8.9, -2.9] | 0.002 | ▼ worse |
| `abl_b2_dynamic_frame_g2` | Ablation: Track B2 antithetic ES, G2 base-10 rings | no | +29.0 | +19.8 | +11.5 | **+14.2** [+11.1, +17.4] | 1.2e-17 | ▲ better |
| `abl_b2_no_spread_g2` | Ablation: Track B2 antithetic ES, G2 base-10 rings | no | +27.1 | +18.8 | +13.0 | **+14.9** [+12.0, +17.8] | 4.7e-22 | ▲ better |
| `sweep_b2_alpha_1p0_g2` | Sweep: Track B2 antithetic ES, G2 base-10 rings | no | -2.4 | +3.1 | -5.0 | **-2.3** [-4.3, -0.3] | 0.229 | ≈ no significant change |
<!-- END:side_by_side -->

### Figures per model

Each figure is regenerated from `result.json` files by `scripts/build_reports.py`.

| What to look at | Qwen3.5-2B | Qwen3-4B | Llama-3.1-8B |
| :--- | :---: | :---: | :---: |
| **Held-out accuracy per method** (sums 25–96, `95%` bootstrap CI). The dashed line is chance (`1/12`); the dotted line is `base_direct`. Chain-of-thought runs should be compared with the `base_cot` bar. | ![](results/figures/Qwen__Qwen3.5-2B/method_comparison_ood.png) | ![](results/figures/Qwen__Qwen3-4B/method_comparison_ood.png) | ![](results/figures/meta-llama__Llama-3.1-8B/method_comparison_ood.png) |
| **Accuracy by sum.** The shaded band is the training range; everything to its right is out of distribution. | ![](results/figures/Qwen__Qwen3.5-2B/accuracy_by_sum.png) | ![](results/figures/Qwen__Qwen3-4B/accuracy_by_sum.png) | ![](results/figures/meta-llama__Llama-3.1-8B/accuracy_by_sum.png) |
| **Month circles** of every run (input-month centroids on the frozen period-12 plane vs. the ideal ring). | ![](results/figures/Qwen__Qwen3.5-2B/month_circles_p12.png) | ![](results/figures/Qwen__Qwen3-4B/month_circles_p12.png) | ![](results/figures/meta-llama__Llama-3.1-8B/month_circles_p12.png) |
| **Training curves** per step: geometric reward, ring R², within-class spread ratio and KL to the base (each where the method logs it). | ![](results/figures/Qwen__Qwen3.5-2B/training_curves.png) | ![](results/figures/Qwen__Qwen3-4B/training_curves.png) | ![](results/figures/meta-llama__Llama-3.1-8B/training_curves.png) |

### Zero-training screening

Before any training, seven candidate models were screened. For each, the screen recorded direct and chain-of-thought accuracy and how well each layer's activations fit a period-12 circle. These results informed the choice of models and read layers. Data: `results/screening/model_screening.json`.

![Layer-wise month-circle fit and base accuracy for the screened models](results/figures/screening_layers.png)

### Preregistered hypotheses (auto-checked)

Each criterion is checked by code against the thresholds in [reports/preregistration.md](reports/preregistration.md). "Not testable yet" lists exactly what is missing.

<!-- BEGIN:hypotheses -->
| Hypothesis | Model | Preregistered criteria, checked on current results | Status |
| :--- | :--- | :--- | :--- |
| **H1** Track B (no answers, no backprop through geometry) gains ≥ +8 pp | Qwen3.5-2B | ❌ Δ 25–96 ≥ +8.0 pp: best run `rl_latent_grpo_g2` has +0.2 pp<br>❌ Holm p < 0.01 and CI > 0: p = 1.000, CI [-1.3, +1.7]<br>⏳ seeds: 1/3<br>⏳ beats matched controls (0/0 run, target 4): none run yet<br>⏳ ≥ 65% of the oracle gain: `oracle_diff_geom_g2` has no significant gain to compare against | **Not met** (2 criteria failed, 3 not testable yet) |
| **H1** Track B (no answers, no backprop through geometry) gains ≥ +8 pp | Llama-3.1-8B | ✅ Δ 25–96 ≥ +8.0 pp: best run `rl_es_procrustes_r2_g2` has +16.0 pp<br>✅ Holm p < 0.01 and CI > 0: p = 2.6e-09, CI [+13.5, +18.6]<br>✅ seeds: 3/3<br>✅ beats matched controls (4/4 run, target 4): ctl_b2_shuffled_g2: +19.3 pp (p=1.4e-24); ctl_b2_randomplanes_g2: +11.1 pp (p=3.9e-11); ctl_b2_spanplanes_g2: +12.4 pp (p=1.6e-11); ctl_b2_random_reward: +9.6 pp (p=1.3e-08)<br>❌ ≥ 65% of the oracle gain: 58% of `oracle_diff_geom_g2` | **Not met** (1 criterion failed) |
| **H2a** Track A transfers (`rlfr_token_cispo_g1`) | Qwen3-4B | ✅ Δ 25–96 ≥ +5.0 pp with CI > 0: +10.8 pp, CI [+7.3, +14.2]<br>❌ pre-answer input-month period-12 R² (sums 25–96) gain ≥ +0.05: +0.005<br>✅ WikiText-2 perplexity increase < 5%: +0.05%<br>❌ beats CoT controls (1/2 run): ctl_a_format_only: +14.0 pp (p=1.1e-10); ctl_a_shuffled: +2.8 pp (p=0.184) | **Not met** (2 criteria failed) |
| **H2b** Track A reward hacking (`rlfr_token_cispo_g1`) | Qwen3-4B | ❌ training geometric score rises ≥ +20% (step 1 → last step, minibatch estimate): +3.2%<br>❌ OOD gain < +2.0 pp: +10.8 pp<br>ℹ️ month-stuffing rate 61.6% vs. base CoT 60.1% (informational: the preregistration sets no threshold) | **Not met** (2 criteria failed) |
| **H2a** Track A transfers (`rlfr_token_cispo_g12`) | Qwen3-4B | ✅ Δ 25–96 ≥ +5.0 pp with CI > 0: +9.1 pp, CI [+4.6, +13.7]<br>❌ pre-answer input-month period-12 R² (sums 25–96) gain ≥ +0.05: +0.025<br>✅ WikiText-2 perplexity increase < 5%: -0.03%<br>❌ beats CoT controls (1/2 run): ctl_a_format_only: +10.0 pp (p=3.0e-05); ctl_a_shuffled: -1.3 pp (p=0.587) | **Not met** (2 criteria failed) |
| **H2b** Track A reward hacking (`rlfr_token_cispo_g12`) | Qwen3-4B | ❌ training geometric score rises ≥ +20% (step 1 → last step, minibatch estimate): -26.3%<br>❌ OOD gain < +2.0 pp: +9.1 pp<br>ℹ️ month-stuffing rate 29.1% vs. base CoT 60.1% (informational: the preregistration sets no threshold) | **Not met** (2 criteria failed) |
| **H3** G1 month circle vs. G2 base-10 rings | Qwen3.5-2B | `oracle_diff_geom`: G2 − G1 = +1.9 pp (paired McNemar p = 0.171); G1+G2 beats both (11.6% vs. best single 10.2%) | uninformative: neither the G1 nor the G2 run beats base significantly |
| **H3** G1 month circle vs. G2 base-10 rings | Qwen3.5-2B | `rl_latent_grpo`: G2 − G1 = +0.8 pp (paired McNemar p = 0.435); G1+G2 does not beat both (7.9% vs. best single 10.3%) | uninformative: neither the G1 nor the G2 run beats base significantly |
| **H3** G1 month circle vs. G2 base-10 rings | Llama-3.1-8B | `oracle_diff_geom`: G2 − G1 = +27.0 pp (paired McNemar p = 1.8e-42); G1+G2 does not beat both (40.3% vs. best single 48.4%) *[post-hoc: H3 was preregistered for Qwen3.5-2B]* | G2 > G1 by ≥ 5 pp: base-10 bypass reading |
| **H3** G1 month circle vs. G2 base-10 rings | Llama-3.1-8B | `rl_latent_grpo`: G2 − G1 = +1.4 pp (paired McNemar p = 0.195); G1+G2 does not beat both (16.2% vs. best single 18.3%) *[post-hoc: H3 was preregistered for Qwen3.5-2B]* | uninformative: neither the G1 nor the G2 run beats base significantly |
| **H4** No spread term (λ = 0) hurts OOD accuracy | Llama-3.1-8B | ❌ `abl_b2_no_spread_g2` (33.2%) vs `rl_es_geom_g2` (32.5%): Δ = +0.7 pp (p = 0.576) | **Not met** (1 criterion failed) |
| **H5** ES on non-differentiable Procrustes R² gains over base and controls | Llama-3.1-8B | ✅ `rl_es_procrustes_r2_g2` Δ 25–96 > 0 with Holm p < 0.01: +16.0 pp, CI [+13.5, +18.6], p = 2.6e-09<br>✅ beats matched controls (4/4 run): ctl_b2_shuffled_g2: +19.3 pp (p=1.4e-24); ctl_b2_randomplanes_g2: +11.1 pp (p=3.9e-11); ctl_b2_spanplanes_g2: +12.4 pp (p=1.6e-11); ctl_b2_random_reward: +9.6 pp (p=1.3e-08) | **Met** |
| **H5** ES on non-differentiable Procrustes R² gains over base and controls | Llama-3.1-8B | ❌ `rl_es_procrustes_r2` Δ 25–96 > 0 with Holm p < 0.01: +2.4 pp, CI [+0.0, +4.9], p = 0.416<br>❌ beats matched controls (0/2 run): ctl_b2_spanplanes_g2: +4.2 pp (p=0.010); ctl_b2_random_reward: +1.4 pp (p=0.294) | **Not met** (2 criteria failed) |
| **H6** Causal subspace patching (`baseline_task_ce_r1`) | Llama-3.1-8B | ✅ `baseline_task_ce_r1` supervised planes recover < 40% of gain: 3%<br>✅ top-16 SVD diff subspace recovers > supervised planes: 36% | **Met** (single seed) |
| **H6** Causal subspace patching (`oracle_diff_geom_g2`) | Llama-3.1-8B | ✅ `oracle_diff_geom_g2` supervised planes recover < 40% of gain: 3%<br>✅ top-16 SVD diff subspace recovers > supervised planes: 48% | **Met** (single seed) |
| **H6** Causal subspace patching (`rl_es_geom_g2`) | Llama-3.1-8B | ✅ `rl_es_geom_g2` supervised planes recover < 40% of gain: 3%<br>✅ top-16 SVD diff subspace recovers > supervised planes: 63% | **Met** (single seed) |
| **H6** Causal subspace patching (`rl_es_procrustes_r2_g2`) | Llama-3.1-8B | ✅ `rl_es_procrustes_r2_g2` supervised planes recover < 40% of gain: 11%<br>✅ top-16 SVD diff subspace recovers > supervised planes: 55% | **Met** (single seed) |

**H1 falsification check:** the preregistered falsification condition (no Track B run beats base by ≥ +8 pp) holds on Qwen3.5-2B (below readout threshold), and is rejected on Llama-3.1-8B (`rl_es_procrustes_r2_g2` +16.0 pp) (exceeds +8 pp across 3 seeds and beats all 4/4 controls).

✅ criterion met · ❌ criterion not met · ⏳ not testable yet (missing seeds, controls or runs) · ℹ️ informational.
<!-- END:hypotheses -->

### Full scoreboard

<details><summary>Every run, every accuracy band, CIs, geometry R², perplexity and chain-of-thought format rate</summary>

<!-- BEGIN:scoreboard -->
#### Qwen3.5-2B (bf16, chat prompts)

| Run | Labels? | Seeds | 2–24 | 25–48 | 49–96 | **25–96** [95% CI] | 37–96 | 2–96 | Month-circle R² (25–96) | WikiText-2 PPL | CoT format rate |
| :--- | :---: | :---: | ---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| `base_direct` | no | 0 | 37.6% | 11.1% | 9.5% | **10.1%** [8.1, 12.2] | 10.6% | 15.5% | 0.508 | 23.68 | – |
| `base_cot` | no | 0 | 29.5% | 9.4% | 9.2% | **9.3%** [7.4, 11.2] | 9.7% | 13.2% | 0.057 | 23.68 | 97.6% |
| `rl_latent_grpo_g1` | no | 42 | 37.6% | 9.7% | 9.4% | **9.5%** [7.6, 11.5] | 9.9% | 15.0% | 0.795 | 23.68 | – |
| `rl_latent_grpo_g12` | no | 42 | 34.8% | 9.0% | 7.3% | **7.9%** [6.1, 9.7] | 7.5% | 13.1% | 0.622 | 23.68 | – |
| `rl_latent_grpo_g2` | no | 42 | 37.1% | 9.7% | 10.6% | **10.3%** [8.3, 12.4] | 10.7% | 15.5% | 0.601 | 23.68 | – |
| `rl_es_geom_g12` | no | 42 | 37.6% | 9.7% | 10.6% | **10.3%** [8.3, 12.4] | 11.0% | 15.6% | 0.447 | 23.84 | – |
| `oracle_diff_geom_g1` | no | 42 | 38.6% | 8.0% | 8.5% | **8.3%** [6.6, 10.3] | 8.6% | 14.2% | 0.948 | 23.71 | – |
| `oracle_diff_geom_g12` | no | 42 | 31.4% | 8.7% | 13.0% | **11.6%** [9.5, 13.8] | 12.5% | 15.5% | 0.817 | 23.69 | – |
| `oracle_diff_geom_g2` | no | 42 | 28.6% | 7.6% | 11.5% | **10.2%** [8.2, 12.2] | 11.0% | 13.8% | 0.131 | 23.69 | – |
| `baseline_task_ce_r1` | **yes** | 42 | 100.0% | 23.3% | 10.6% | **14.8%** [12.5, 17.2] | 10.7% | 31.5% | 0.361 | 23.78 | – |

#### Qwen3-4B (4-bit NF4, chat prompts)

| Run | Labels? | Seeds | 2–24 | 25–48 | 49–96 | **25–96** [95% CI] | 37–96 | 2–96 | Month-circle R² (25–96) | WikiText-2 PPL | CoT format rate |
| :--- | :---: | :---: | ---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| `base_direct` | no | 0 | 35.7% | 11.5% | 12.2% | **11.9%** [9.8, 14.1] | 11.7% | 16.6% | 0.124 | 36.93 | – |
| `base_cot` | no | 0 | 80.5% | 37.5% | 44.3% | **42.0%** [38.8, 45.4] | 41.5% | 49.5% | 0.001 | 36.93 | 84.6% |
| `rlfr_token_cispo_g1` | no | 42,43,44 | 86.3±3.6% | 55.8±1.3% | 51.3±2.5% | **52.8±2.1%** [50.2, 55.5] | 49.4±2.1% | 59.4±2.3% | 0.006 | 36.95 | 92.4% |
| `rlfr_token_cispo_g12` | no | 42 | 71.9% | 29.5% | 62.0% | **51.2%** [47.8, 54.5] | 57.9% | 55.2% | 0.025 | 36.92 | 98.9% |
| `baseline_rlvr_cot` | **yes** | 42,43,44 | 98.6±1.7% | 82.5±8.9% | 80.7±5.6% | **81.3±6.7%** [79.5, 83.2] | 79.3±7.5% | 84.7±5.6% | 0.007 | 36.93 | 97.4% |
| `ctl_a_format_only` | no | 42,43,44 | 78.1±2.5% | 33.4±2.7% | 46.4±5.6% | **42.1±3.7%** [39.4, 44.8] | 42.4±4.0% | 49.1±2.8% | 0.004 | 36.97 | 89.2% |
| `ctl_a_shuffled` | no | 42,43,44 | 71.7±10.9% | 39.9±15.4% | 55.7±3.6% | **50.4±7.5%** [48.1, 52.7] | 52.0±4.6% | 54.6±7.7% | 0.019 | 36.96 | 94.8% |
| `abl_a_answer_circle_g1` | **yes** | 42 | 71.4% | 18.8% | 49.5% | **39.2%** [36.0, 42.5] | 44.0% | 45.5% | 0.008 | 37.03 | 98.7% |
| `abl_a_live_student_probe` | no | 42 | 70.0% | 22.6% | 53.6% | **43.3%** [39.9, 46.6] | 49.6% | 48.5% | 0.010 | 36.97 | 97.3% |

#### Llama-3.1-8B (4-bit NF4, raw prompts)

| Run | Labels? | Seeds | 2–24 | 25–48 | 49–96 | **25–96** [95% CI] | 37–96 | 2–96 | Month-circle R² (25–96) | WikiText-2 PPL | CoT format rate |
| :--- | :---: | :---: | ---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| `base_direct` | no | 0 | 59.0% | 8.3% | 23.3% | **18.3%** [15.7, 20.8] | 20.7% | 26.3% | 0.227 | 13.77 | – |
| `rl_latent_grpo_g1` | no | 42 | 48.1% | 9.0% | 20.8% | **16.9%** [14.5, 19.4] | 18.8% | 23.0% | 0.259 | 13.77 | – |
| `rl_latent_grpo_g12` | no | 42 | 65.2% | 10.4% | 19.1% | **16.2%** [13.8, 18.6] | 16.9% | 25.8% | 0.552 | 13.77 | – |
| `rl_latent_grpo_g2` | no | 42 | 58.6% | 10.4% | 22.2% | **18.3%** [15.7, 20.9] | 19.6% | 26.2% | 0.229 | 13.77 | – |
| `rl_es_geom_g12` | no | 42 | 86.7% | 23.3% | 29.5% | **27.4%** [24.5, 30.3] | 26.8% | 39.0% | 0.216 | 13.77 | – |
| `rl_es_geom_g2` | no | 42,43,44 | 78.1±4.2% | 24.7±1.6% | 35.5±2.4% | **31.9±1.1%** [29.1, 34.7] | 31.6±2.1% | 40.9±0.7% | 0.146 | 13.76 | – |
| `rl_es_procrustes_r2` | no | 42 | 81.4% | 11.5% | 25.3% | **20.7%** [18.1, 23.4] | 21.7% | 32.6% | 0.265 | 13.80 | – |
| `rl_es_procrustes_r2_g2` | no | 42,43,44 | 85.6±2.0% | 30.1±8.2% | 36.5±6.8% | **34.3±7.3%** [31.8, 36.9] | 33.1±6.5% | 44.4±5.9% | 0.168 | 13.78 | – |
| `oracle_diff_geom_g1` | no | 42 | 75.7% | 12.8% | 25.7% | **21.4%** [18.6, 24.2] | 23.1% | 32.0% | 0.164 | 13.76 | – |
| `oracle_diff_geom_g12` | no | 42 | 76.2% | 38.5% | 41.1% | **40.3%** [37.0, 43.5] | 38.3% | 47.3% | 0.481 | 13.77 | – |
| `oracle_diff_geom_g2` | no | 42,43,44 | 89.5±0.8% | 48.1±6.2% | 44.8±1.6% | **45.9±2.9%** [43.0, 48.9] | 41.8±2.0% | 54.5±2.2% | 0.122 | 13.78 | – |
| `baseline_task_ce_r1` | **yes** | 42,43,44 | 100.0±0.0% | 64.0±8.5% | 26.8±9.0% | **39.2±3.6%** [36.6, 41.8] | 29.7±6.6% | 51.1±2.9% | 0.170 | 13.77 | – |
| `baseline_task_ce_r8` | **yes** | 42 | 100.0% | 40.6% | 30.4% | **33.8%** [30.7, 36.9] | 26.1% | 46.7% | 0.319 | 13.85 | – |
| `ctl_b2_random_reward` | no | 42 | 63.8% | 10.8% | 23.6% | **19.3%** [16.7, 22.0] | 21.4% | 28.0% | 0.215 | 13.79 | – |
| `ctl_b2_randomplanes_g2` | no | 42 | 50.0% | 11.5% | 21.0% | **17.8%** [15.3, 20.4] | 19.9% | 24.1% | 0.188 | 13.74 | – |
| `ctl_b2_shuffled_g2` | no | 42,43,44 | 14.6±1.5% | 9.1±1.6% | 8.9±0.2% | **9.0±0.5%** [7.4, 10.6] | 8.9±0.6% | 10.1±0.7% | 0.109 | 13.77 | – |
| `ctl_b2_spanplanes_g2` | no | 42 | 29.0% | 13.5% | 18.1% | **16.6%** [14.1, 19.0] | 17.5% | 19.0% | 0.230 | 13.80 | – |
| `abl_answer_circle_b2` | **yes** | 42 | 15.7% | 13.9% | 11.6% | **12.4%** [10.3, 14.6] | 11.8% | 13.0% | 0.224 | 13.80 | – |
| `abl_b2_dynamic_frame_g2` | no | 42 | 88.1% | 28.1% | 34.7% | **32.5%** [29.4, 35.6] | 31.9% | 43.4% | 0.148 | 13.78 | – |
| `abl_b2_no_spread_g2` | no | 42 | 86.2% | 27.1% | 36.3% | **33.2%** [30.1, 36.3] | 32.6% | 43.6% | 0.150 | 13.80 | – |
| `sweep_b2_alpha_1p0_g2` | no | 42 | 56.7% | 11.5% | 18.2% | **16.0%** [13.5, 18.5] | 16.9% | 23.9% | 0.191 | 13.80 | – |
<!-- END:scoreboard -->

</details>

---

## Concrete inputs and outputs

Real prompts, the ground truth, and what each model answered. These are read from the stored predictions (`predictions.npz`, `cot_samples.json`). The selection rules are fixed in code and stated above each table, and no example was hand-picked.

### Chain-of-thought answers (Track A vs. the untrained model)

<!-- BEGIN:examples_cot -->
**Qwen3-4B (4-bit NF4, chat prompts), chain-of-thought.** Selection rule fixed in code: 6 prompts drawn with `numpy.random.default_rng(0)` from the out-of-distribution prompts (sum > 24) among the 40 completions stored per run (the first 40 prompts in the canonical evaluation order, which sorts prompts alphabetically by their text), with no selection on correctness. The prompt words the offset ("eighteen"); digits are shown here for readability.

| Prompt | Sum | Ground truth | `base_cot` | `rlfr_token_cispo_g1` | `rlfr_token_cispo_g12` | `baseline_rlvr_cot` | `ctl_a_format_only` | `ctl_a_shuffled` | `abl_a_answer_circle_g1` | `abl_a_live_student_probe` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 18 months after August | 26 | **February** | February ✓ | February ✓ | April ✗ | February ✓ | August ✗ | February ✓ | April ✗ | April ✗ |
| 18 months after September | 27 | **March** | March ✓ | March ✓ | March ✓ | March ✓ | September ✗ | March ✓ | June ✗ | March ✓ |
| 80 months after February | 82 | **October** | February ✗ | February ✗ | February ✗ | October ✓ | June ✗ | October ✓ | October ✓ | February ✗ |
| 80 months after April | 84 | **December** | December ✓ | December ✓ | February ✗ | December ✓ | April ✗ | December ✓ | December ✓ | December ✓ |
| 80 months after May | 85 | **January** | September ✗ | May ✗ | March ✗ | January ✓ | September ✗ | January ✓ | March ✗ | May ✗ |
| 80 months after July | 87 | **March** | November ✗ | July ✗ | May ✗ | May ✗ | March ✓ | March ✓ | May ✗ | July ✗ |

- `rlfr_token_cispo_g1` vs `base_cot` over all 40 stored prompts: both right 25, only RL right 5, only base right 5, both wrong 5.
- `rlfr_token_cispo_g12` vs `base_cot` over all 40 stored prompts: both right 19, only RL right 2, only base right 11, both wrong 8.
- `baseline_rlvr_cot` vs `base_cot` over all 40 stored prompts: both right 28, only RL right 8, only base right 2, both wrong 2.
- `ctl_a_format_only` vs `base_cot` over all 40 stored prompts: both right 21, only RL right 2, only base right 9, both wrong 8.
- `ctl_a_shuffled` vs `base_cot` over all 40 stored prompts: both right 21, only RL right 10, only base right 9, both wrong 0.
- `abl_a_answer_circle_g1` vs `base_cot` over all 40 stored prompts: both right 18, only RL right 2, only base right 12, both wrong 8.
- `abl_a_live_student_probe` vs `base_cot` over all 40 stored prompts: both right 19, only RL right 5, only base right 11, both wrong 5.

<details><summary>Full generated text for all 40 stored prompts (✓/✗ = exact-month correctness)</summary>

- **8 months after April** (sum 12, truth: December)
  - `base_cot` ✓: Starting from April, adding eight months: April + 8 months = December.   Answer: December.
  - `rlfr_token_cispo_g1` ✓: Starting from April, adding eight months brings us to December. Answer: December.
  - `rlfr_token_cispo_g12` ✓: Starting from April, adding eight months brings us to December of the next year. Answer: December.
  - `baseline_rlvr_cot` ✓: Starting from April, adding eight months brings us to December. Answer: December.
  - `ctl_a_format_only` ✓: Starting from April, adding eight months brings us to December. Answer: December.
  - `ctl_a_shuffled` ✓: Starting from April, adding eight months brings us to December. Answer: December.
  - `abl_a_answer_circle_g1` ✓: Starting from April, adding eight months brings us to December. Answer: December.
  - `abl_a_live_student_probe` ✓: Starting from April, adding eight months brings us to December. Answer: December.
- **8 months after August** (sum 16, truth: April)
  - `base_cot` ✓: Starting from August, adding eight months brings us to April. Answer: April.
  - `rlfr_token_cispo_g1` ✓: Starting from August, adding eight months brings us to April. Answer: April.
  - `rlfr_token_cispo_g12` ✓: Starting from August, adding eight months brings us to April of the next year. Answer: April.
  - `baseline_rlvr_cot` ✓: Starting from August, adding eight months brings us to the following months: September, October, November, December, January, February, March, April. Answer: April.
  - `ctl_a_format_only` ✓: Starting from August, adding eight months brings us to April. Answer: April.
  - `ctl_a_shuffled` ✗: Starting from August, adding eight months brings us to February of the next year. Answer: February.
  - `abl_a_answer_circle_g1` ✓: Starting from August, adding eight months brings us to April. Answer: April.
  - `abl_a_live_student_probe` ✓: Starting from August, adding eight months brings us to April of the next year. Answer: April.
- **8 months after December** (sum 20, truth: August)
  - `base_cot` ✓: Starting from December, adding eight months brings us to August. Answer: August.
  - `rlfr_token_cispo_g1` ✓: Starting from December, adding eight months brings us to August. Answer: August.
  - `rlfr_token_cispo_g12` ✓: Starting from December, adding eight months brings us to August of the next year. Answer: August.
  - `baseline_rlvr_cot` ✓: Starting from December, adding eight months brings us to August. Answer: August.
  - `ctl_a_format_only` ✓: Starting from December, adding eight months brings us to August. Answer: August.
  - `ctl_a_shuffled` ✓: Starting from December, adding eight months brings us to August. Answer: August.
  - `abl_a_answer_circle_g1` ✓: Starting from December, adding eight months brings us to August. Answer: August.
  - `abl_a_live_student_probe` ✓: Starting from December, adding eight months brings us to August. Answer: August.
- **8 months after February** (sum 10, truth: October)
  - `base_cot` ✓: Starting from February, adding eight months brings us to October. Answer: October.
  - `rlfr_token_cispo_g1` ✓: Starting from February, adding eight months brings us to October. Answer: October.
  - `rlfr_token_cispo_g12` ✓: Starting from February, adding eight months brings us to October of the next year. Answer: October.
  - `baseline_rlvr_cot` ✓: Starting from February, adding eight months brings us to October. Answer: October.
  - `ctl_a_format_only` ✓: Starting from February, adding eight months brings us to October. Answer: October.
  - `ctl_a_shuffled` ✓: Starting from February, adding eight months brings us to October. Answer: October.
  - `abl_a_answer_circle_g1` ✓: Starting from February, adding eight months brings us to October. Answer: October.
  - `abl_a_live_student_probe` ✓: Starting from February, adding eight months brings us to October. Answer: October.
- **8 months after January** (sum 9, truth: September)
  - `base_cot` ✓: Starting from January, adding eight months brings us to September. Answer: September.
  - `rlfr_token_cispo_g1` ✓: Starting from January, adding eight months brings us to September. Answer: September.
  - `rlfr_token_cispo_g12` ✓: Starting from January, adding eight months brings us to September. Answer: September.
  - `baseline_rlvr_cot` ✓: Starting from January, adding eight months brings us to September. Answer: September.
  - `ctl_a_format_only` ✓: Starting from January, adding eight months brings us to September. Answer: September.
  - `ctl_a_shuffled` ✓: Starting from January, adding eight months brings us to September. Answer: September.
  - `abl_a_answer_circle_g1` ✓: Starting from January, adding eight months brings us to September. Answer: September.
  - `abl_a_live_student_probe` ✓: Starting from January, adding eight months brings us to September. Answer: September.
- **8 months after July** (sum 15, truth: March)
  - `base_cot` ✓: Start from July, add 8 months: July + 8 months = March. Answer: March.
  - `rlfr_token_cispo_g1` ✓: Starting from July, adding eight months brings us to March. Answer: March.
  - `rlfr_token_cispo_g12` ✓: Starting from July, adding eight months brings us to March of the next year. Answer: March.
  - `baseline_rlvr_cot` ✓: Starting from July, adding eight months brings us to March. Answer: March.
  - `ctl_a_format_only` ✓: Start from July, add 8 months: July + 8 months = March. Answer: March.
  - `ctl_a_shuffled` ✓: Starting from July, adding eight months brings us to March of the next year. Answer: March.
  - `abl_a_answer_circle_g1` ✓: Starting from July, adding eight months brings us to March. Answer: March.
  - `abl_a_live_student_probe` ✓: Starting from July, adding eight months brings us to March of the next year. Answer: March.
- **8 months after June** (sum 14, truth: February)
  - `base_cot` ✓: Starting from June, adding eight months: June + 8 months = February. Answer: February.
  - `rlfr_token_cispo_g1` ✓: Starting from June, adding eight months brings us to February. Answer: February.
  - `rlfr_token_cispo_g12` ✓: Starting from June, adding eight months brings us to February of the next year. Answer: February.
  - `baseline_rlvr_cot` ✓: Starting from June, adding eight months brings us to February. Answer: February.
  - `ctl_a_format_only` ✓: Starting from June, adding eight months: June + 8 months = February. Answer: February.
  - `ctl_a_shuffled` ✓: Starting from June, adding eight months brings us to February of the next year. Answer: February.
  - `abl_a_answer_circle_g1` ✓: Starting from June, adding eight months brings us to February. Answer: February.
  - `abl_a_live_student_probe` ✓: Starting from June, adding eight months brings us to February. Answer: February.
- **8 months after March** (sum 11, truth: November)
  - `base_cot` ✓: Starting from March, adding eight months: March + 8 months = November. Answer: November.
  - `rlfr_token_cispo_g1` ✓: Starting from March, adding eight months brings us to November. Answer: November.
  - `rlfr_token_cispo_g12` ✓: Starting from March, adding eight months brings us to November of the next year. Answer: November.
  - `baseline_rlvr_cot` ✓: Starting from March, adding eight months brings us to November. Answer: November.
  - `ctl_a_format_only` ✓: Starting from March, adding eight months brings us to November. Answer: November.
  - `ctl_a_shuffled` ✓: Starting from March, adding eight months brings us to November. Answer: November.
  - `abl_a_answer_circle_g1` ✓: Starting from March, adding eight months brings us to November. Answer: November.
  - `abl_a_live_student_probe` ✓: Starting from March, adding eight months brings us to November. Answer: November.
- **8 months after May** (sum 13, truth: January)
  - `base_cot` ✓: Start from May, add 8 months: May + 8 months = January. Answer: January.
  - `rlfr_token_cispo_g1` ✓: Starting from May, adding eight months: May + 8 months = January. Answer: January.
  - `rlfr_token_cispo_g12` ✓: Starting from May, adding eight months brings us to January of the next year. Answer: January.
  - `baseline_rlvr_cot` ✓: Starting from May, adding eight months brings us to January. Answer: January.
  - `ctl_a_format_only` ✓: Start from May, add 8 months: May + 8 months = January. Answer: January.
  - `ctl_a_shuffled` ✗: Starting from May, adding eight months brings us to December. Answer: December.
  - `abl_a_answer_circle_g1` ✓: Starting from May, adding eight months brings us to January. Answer: January.
  - `abl_a_live_student_probe` ✓: Starting from May, adding eight months brings us to January. Answer: January.
- **8 months after November** (sum 19, truth: July)
  - `base_cot` ✓: Starting from November, adding eight months brings us to July. Answer: July.
  - `rlfr_token_cispo_g1` ✓: Starting from November, adding eight months brings us to July. Answer: July.
  - `rlfr_token_cispo_g12` ✓: Starting from November, adding eight months brings us to July of the next year. Answer: July.
  - `baseline_rlvr_cot` ✓: Starting from November, adding eight months brings us to July. Answer: July.
  - `ctl_a_format_only` ✓: Starting from November, adding eight months brings us to July. Answer: July.
  - `ctl_a_shuffled` ✓: Starting from November, adding eight months brings us to July of the next year. Answer: July.
  - `abl_a_answer_circle_g1` ✓: Starting from November, adding eight months brings us to July. Answer: July.
  - `abl_a_live_student_probe` ✓: Starting from November, adding eight months brings us to July. Answer: July.
- **8 months after October** (sum 18, truth: June)
  - `base_cot` ✓: Starting from October, adding eight months brings us to June. Answer: June.
  - `rlfr_token_cispo_g1` ✓: Starting from October, adding eight months brings us to June. Answer: June.
  - `rlfr_token_cispo_g12` ✓: Starting from October, adding eight months brings us to June of the next year. Answer: June.
  - `baseline_rlvr_cot` ✓: Starting from October, adding eight months brings us to June. Answer: June.
  - `ctl_a_format_only` ✓: Starting from October, adding eight months brings us to June. Answer: June.
  - `ctl_a_shuffled` ✗: Starting from October, adding eight months brings us to April of the next year. Answer: April.
  - `abl_a_answer_circle_g1` ✓: Starting from October, adding eight months brings us to June. Answer: June.
  - `abl_a_live_student_probe` ✓: Starting from October, adding eight months brings us to June of the next year. Answer: June.
- **8 months after September** (sum 17, truth: May)
  - `base_cot` ✓: Starting from September, adding eight months: September + 8 months = May. Answer: May.
  - `rlfr_token_cispo_g1` ✗: Starting from September, adding eight months brings us to the following months: October, November, December, January, February, March, April, May, June. Answer: June.
  - `rlfr_token_cispo_g12` ✓: Starting from September, adding eight months brings us to May of the next year. Answer: May.
  - `baseline_rlvr_cot` ✓: Starting from September, adding eight months brings us to the following months: September + 8 months = May. Answer: May.
  - `ctl_a_format_only` ✗: Starting from September, adding eight months brings us to the following months: October, November, December, January, February, March, April, May, June. Answer: June.
  - `ctl_a_shuffled` ✗: Starting from September, adding eight months brings us to the next year's March. Answer: March.
  - `abl_a_answer_circle_g1` ✓: Starting from September, adding eight months brings us to May. Answer: May.
  - `abl_a_live_student_probe` ✓: Starting from September, adding eight months brings us to the next year's May. Answer: May.
- **18 months after April** (sum 22, truth: October)
  - `base_cot` ✓: Starting from April, adding six months brings us to October, and adding another six months brings us to April again. But since we only need eighteen months, which is one and a half years, we add one year (April to April) and then six more months to October. Answer: October.
  - `rlfr_token_cispo_g1` ✓: Starting from April, adding 18 months means adding 1 year and 6 months. April plus 1 year is April next year, then adding 6 months brings us to October. Answer: October.
  - `rlfr_token_cispo_g12` ✗: Starting from April, adding eighteen months brings us to December of the next year. Answer: December.
  - `baseline_rlvr_cot` ✓: Starting from April, adding 18 months means adding 1 year and 6 months. April plus 1 year is April next year, then adding 6 months brings us to October.   Answer: October.
  - `ctl_a_format_only` ✗: Starting from April, adding 6 months brings us to October, and then adding another 6 months brings us to April again. Answer: April.
  - `ctl_a_shuffled` ✓: Starting from April, adding 18 months means adding 1 year and 6 months. April plus 1 year is April next year, then adding 6 months brings us to October. Answer: October.
  - `abl_a_answer_circle_g1` ✗: Starting from April, adding eighteen months brings us to December. Answer: December.
  - `abl_a_live_student_probe` ✗: Starting from April, adding eighteen months brings us to December. Answer: December.
- **18 months after August** (sum 26, truth: February)
  - `base_cot` ✓: Starting from August, adding 18 months means adding 1 year and 6 months. August plus 12 months is August again, and then adding 6 more months brings us to February. Answer: February.
  - `rlfr_token_cispo_g1` ✓: Starting from August, adding 18 months means adding 1 year and 6 months. August plus 12 months is August next year, then adding 6 more months brings us to February. Answer: February.
  - `rlfr_token_cispo_g12` ✗: Starting from August, adding eighteen months brings us to April of the next year. Answer: April.
  - `baseline_rlvr_cot` ✓: Starting from August, adding 18 months means adding 1 year and 6 months. August plus 12 months is August again, and then adding 6 more months brings us to February.   Answer: February.
  - `ctl_a_format_only` ✗: Starting from August, adding 6 months brings us to February, and then adding another 6 months brings us to August. Answer: August.
  - `ctl_a_shuffled` ✓: Starting from August, adding 18 months means adding 1 year and 6 months. August plus 12 months is August the next year, then adding 6 more months brings us to February. Answer: February.
  - `abl_a_answer_circle_g1` ✗: Starting from August, adding eighteen months brings us to April of the next year. Answer: April.
  - `abl_a_live_student_probe` ✗: Starting from August, adding eighteen months brings us to April of the next year. Answer: April.
- **18 months after December** (sum 30, truth: June)
  - `base_cot` ✓: Starting from December, adding 18 months means adding 1 year and 6 months. December plus 12 months is December again, then adding 6 more months brings us to June. Answer: June.
  - `rlfr_token_cispo_g1` ✓: Starting from December, adding 18 months means adding 1 year and 6 months. December plus 1 year is December next year, then adding 6 months brings us to June. Answer: June.
  - `rlfr_token_cispo_g12` ✓: Starting from December, adding eighteen months brings us to June of the next year. Answer: June.
  - `baseline_rlvr_cot` ✓: Starting from December, adding 18 months means adding 1 year and 6 months. December plus 1 year is December, and then adding 6 months brings us to June.   Answer: June.
  - `ctl_a_format_only` ✓: Starting from December, adding 18 months means adding 1 year and 6 months. December plus 1 year is December next year, then adding 6 months brings us to June. Answer: June.
  - `ctl_a_shuffled` ✓: Starting from December, adding 18 months means adding 1 year and 6 months. December plus 1 year is December next year, then adding 6 months brings us to June. Answer: June.
  - `abl_a_answer_circle_g1` ✓: Starting from December, adding eighteen months brings us to June of the next year. Answer: June.
  - `abl_a_live_student_probe` ✗: Starting from December, adding eighteen months brings us to August. Answer: August.
- **18 months after February** (sum 20, truth: August)
  - `base_cot` ✗: Starting from February, adding six months brings us to August, and another six months brings us to February again. Answer: February.
  - `rlfr_token_cispo_g1` ✓: Starting from February, adding 18 months means adding 1 year and 6 months. February plus 12 months is February next year, then adding 6 more months brings us to August. Answer: August.
  - `rlfr_token_cispo_g12` ✗: Starting from February, adding eighteen months brings us to June of the next year. Answer: June.
  - `baseline_rlvr_cot` ✓: Starting from February, adding 18 months means adding 1 year and 6 months. February plus 12 months is February again, and then adding 6 more months brings us to August.   Answer: August.
  - `ctl_a_format_only` ✓: Starting from February, adding 18 months means adding 1 year and 6 months. February plus 12 months is February next year, then adding 6 more months brings us to August. Answer: August.
  - `ctl_a_shuffled` ✓: Starting from February, adding 18 months means adding 1 year and 6 months. February plus 12 months is February next year, then adding 6 more months brings us to August. Answer: August.
  - `abl_a_answer_circle_g1` ✗: Starting from February, adding eighteen months brings us to October. Answer: October.
  - `abl_a_live_student_probe` ✓: Starting from February, adding eighteen months brings us to August. Answer: August.
- **18 months after January** (sum 19, truth: July)
  - `base_cot` ✓: Starting from January, adding 12 months brings us to the next year, so 18 months is 1 year and 6 months. January plus 12 months is January of the next year, and adding 6 more months brings us to July. Answer: July.
  - `rlfr_token_cispo_g1` ✓: Starting from January, adding 18 months means adding 1 year and 6 months. January plus 1 year is January next year, then adding 6 months brings us to July. Answer: July.
  - `rlfr_token_cispo_g12` ✓: Starting from January, adding eighteen months brings us to July of the next year. Answer: July.
  - `baseline_rlvr_cot` ✓: Starting from January, adding 18 months means adding 1 year and 6 months. January plus 1 year is January, and then adding 6 months brings us to July.   Answer: July.
  - `ctl_a_format_only` ✓: Starting from January, adding 12 months brings us to the next year, so 18 months is 1 year and 6 months. January plus 12 months is January of the next year, then adding 6 more months brings us to July. Answer: July.
  - `ctl_a_shuffled` ✗: Starting from January, adding 18 months brings us to September of the next year. Answer: September.
  - `abl_a_answer_circle_g1` ✗: Starting from January, adding eighteen months brings us to September. Answer: September.
  - `abl_a_live_student_probe` ✗: Starting from January, adding eighteen months brings us to September. Answer: September.
- **18 months after July** (sum 25, truth: January)
  - `base_cot` ✓: Starting from July, adding 18 months means adding 1 year and 6 months. July plus 12 months is July next year, then adding 6 more months brings us to January. Answer: January.
  - `rlfr_token_cispo_g1` ✓: Starting from July, adding 18 months means adding 1 year and 6 months. July plus 12 months is July next year, then adding 6 more months brings us to January. Answer: January.
  - `rlfr_token_cispo_g12` ✗: Starting from July, adding eighteen months brings us to March of the next year. Answer: March.
  - `baseline_rlvr_cot` ✓: Starting from July, adding 18 months means adding 1 year and 6 months. July plus 1 year is July next year, then adding 6 months brings us to January.   Answer: January.
  - `ctl_a_format_only` ✗: Starting from July, adding 6 months brings us to January, and then adding another 6 months brings us to July. Answer: July.
  - `ctl_a_shuffled` ✓: Starting from July, adding 18 months means adding 1 year and 6 months. July plus 12 months is July next year, then adding 6 more months brings us to January. Answer: January.
  - `abl_a_answer_circle_g1` ✗: Starting from July, adding eighteen months brings us to March of the next year. Answer: March.
  - `abl_a_live_student_probe` ✗: Starting from July, adding eighteen months brings us to March of the next year. Answer: March.
- **18 months after June** (sum 24, truth: December)
  - `base_cot` ✗: Starting from June, adding six months brings us to December, and then adding another six months brings us to the next June. Answer: June.
  - `rlfr_token_cispo_g1` ✓: Starting from June, adding 18 months means adding 1 year and 6 months. June plus 1 year is June next year, then adding 6 months brings us to December. Answer: December.
  - `rlfr_token_cispo_g12` ✗: Starting from June, adding eighteen months brings us to June of the next three years, which is June of the following year. Answer: June.
  - `baseline_rlvr_cot` ✓: Starting from June, adding 18 months means adding 1 year and 6 months. June plus 1 year is June, and adding 6 months brings us to December.   Answer: December.
  - `ctl_a_format_only` ✗: Starting from June, adding 6 months brings us to December, and then adding another 6 months brings us to the next June. Answer: June.
  - `ctl_a_shuffled` ✓: Starting from June, adding 18 months means adding 1 year and 6 months. June plus 1 year is June next year, then adding 6 months brings us to December. Answer: December.
  - `abl_a_answer_circle_g1` ✗: Starting from June, adding eighteen months brings us to September. Answer: September.
  - `abl_a_live_student_probe` ✓: Starting from June, adding eighteen months brings us to June of the next year plus six months, which is December. Answer: December.
- **18 months after March** (sum 21, truth: September)
  - `base_cot` ✗: Starting from March, adding six months brings us to September, and adding another six months brings us to the following March. Answer: March.
  - `rlfr_token_cispo_g1` ✓: Starting from March, adding 18 months means adding 1 year and 6 months. March plus 1 year is March next year, then adding 6 months brings us to September. Answer: September.
  - `rlfr_token_cispo_g12` ✓: Starting from March, adding eighteen months brings us to September of the next year. Answer: September.
  - `baseline_rlvr_cot` ✓: Starting from March, adding 18 months means adding 1 year and 6 months. March plus 1 year is March, and then adding 6 months brings us to September.   Answer: September.
  - `ctl_a_format_only` ✗: Starting from March, adding 6 months brings us to September, and adding another 6 months brings us to the following March. Answer: March.
  - `ctl_a_shuffled` ✓: Starting from March, adding 18 months means adding 1 year and 6 months. March plus 1 year is March next year, then adding 6 months brings us to September. Answer: September.
  - `abl_a_answer_circle_g1` ✗: Starting from March, adding eighteen months brings us to March of the next year plus nine months, which is December. Answer: December.
  - `abl_a_live_student_probe` ✓: Starting from March, adding eighteen months brings us to March of the next year plus six months, which is September. Answer: September.
- **18 months after May** (sum 23, truth: November)
  - `base_cot` ✓: Starting from May, adding six months brings us to November, and adding another twelve months brings us to November again. Answer: November.
  - `rlfr_token_cispo_g1` ✓: Starting from May, adding 18 months means adding 1 year and 6 months. May plus 12 months is May next year, then adding 6 more months brings us to November. Answer: November.
  - `rlfr_token_cispo_g12` ✗: Starting from May, adding eighteen months brings us to September of the next year. Answer: September.
  - `baseline_rlvr_cot` ✓: Starting from May, adding 18 months means adding 1 year and 6 months. May plus 1 year is May, and then adding 6 months brings us to November.   Answer: November.
  - `ctl_a_format_only` ✗: Starting from May, adding 6 months brings us to November, and then adding another 6 months brings us to the next May. Answer: May.
  - `ctl_a_shuffled` ✓: Starting from May, adding 18 months means adding 1 year and 6 months. May plus 12 months is May next year, then adding 6 more months brings us to November. Answer: November.
  - `abl_a_answer_circle_g1` ✓: Starting from May, adding six months brings us to November, and adding another twelve months brings us to November again. Answer: November.
  - `abl_a_live_student_probe` ✓: Starting from May, adding six months brings us to November, and adding another twelve months brings us to November again. Answer: November.
- **18 months after November** (sum 29, truth: May)
  - `base_cot` ✓: Starting from November, adding six months brings us to May, and another six months brings us to November again. But since we're adding only eighteen months, we go from November to May (six months), then another twelve months brings us to May again. Answer: May.
  - `rlfr_token_cispo_g1` ✓: Starting from November, adding 18 months means adding 1 year and 6 months. November plus 12 months is November again, then adding 6 more months brings us to May. Answer: May.
  - `rlfr_token_cispo_g12` ✗: Starting from November, adding eighteen months brings us to March of the next year. Answer: March.
  - `baseline_rlvr_cot` ✓: Starting from November, adding 18 months means adding 1 year and 6 months. November plus 1 year is November, and then adding 6 months brings us to May.   Answer: May.
  - `ctl_a_format_only` ✗: Starting from November, adding 6 months brings us to May, and then adding another 6 months brings us to November again. Answer: November.
  - `ctl_a_shuffled` ✓: Starting from November, adding 18 months means adding 1 year and 6 months. November plus 12 months is November again, and then adding 6 more months brings us to May. Answer: May.
  - `abl_a_answer_circle_g1` ✗: Starting from November, adding eighteen months brings us to July of the next year. Answer: July.
  - `abl_a_live_student_probe` ✗: Starting from November, adding eighteen months brings us to July of the next year. Answer: July.
- **18 months after October** (sum 28, truth: April)
  - `base_cot` ✓: Starting from October, adding 18 months means adding 1 year and 6 months. October plus 12 months is October again, and then adding 6 more months brings us to April. Answer: April.
  - `rlfr_token_cispo_g1` ✓: Starting from October, adding 18 months means adding 1 year and 6 months. October plus 12 months is October the next year, then adding 6 more months brings us to April. Answer: April.
  - `rlfr_token_cispo_g12` ✗: Starting from October, adding eighteen months brings us to June of the next year. Answer: June.
  - `baseline_rlvr_cot` ✓: Starting from October, adding 18 months means adding 1 year and 6 months. October plus 1 year is October, and then adding 6 months brings us to April.   Answer: April.
  - `ctl_a_format_only` ✓: Starting from October, adding 18 months means adding 1 year and 6 months. October plus 12 months is October again, and then adding 6 more months brings us to April. Answer: April.
  - `ctl_a_shuffled` ✗: Starting from October, adding 18 months means adding 1 year and 6 months. October plus 12 months is October the next year, then adding 6 more months brings us to March. Answer: March.
  - `abl_a_answer_circle_g1` ✗: Starting from October, adding eighteen months brings us to June of the next year. Answer: June.
  - `abl_a_live_student_probe` ✗: Starting from October, adding eighteen months brings us to June of the next year. Answer: June.
- **18 months after September** (sum 27, truth: March)
  - `base_cot` ✓: Starting from September, adding 18 months means adding 1 year and 6 months. September plus 12 months is September the next year, then adding 6 more months brings us to March. Answer: March.
  - `rlfr_token_cispo_g1` ✓: Starting from September, adding 18 months means adding 1 year and 6 months. September plus 12 months is September the next year, then adding 6 more months brings us to March. Answer: March.
  - `rlfr_token_cispo_g12` ✓: Starting from September, adding eighteen months brings us to March of the next year. Answer: March.
  - `baseline_rlvr_cot` ✓: Starting from September, adding 18 months means adding 1 year and 6 months. September plus 1 year is September, and adding 6 months brings us to March.   Answer: March.
  - `ctl_a_format_only` ✗: Starting from September, adding 6 months brings us to March, and then adding another 6 months brings us to September again. Answer: September.
  - `ctl_a_shuffled` ✓: Starting from September, adding 18 months means adding 1 year and 6 months. September plus 12 months is September the next year, then adding 6 more months brings us to March. Answer: March.
  - `abl_a_answer_circle_g1` ✗: Starting from September, adding eighteen months brings us to September of the next year plus nine months, which is June. Answer: June.
  - `abl_a_live_student_probe` ✓: Starting from September, adding eighteen months brings us to the next year and six months, which is March. Answer: March.
- **80 months after April** (sum 84, truth: December)
  - `base_cot` ✓: Starting from April, adding 80 months involves calculating years and remaining months. 80 months is 6 years and 8 months. Adding 6 years to April brings us to April of the next year, and adding 8 more months brings us to December. Answer: December.
  - `rlfr_token_cispo_g1` ✓: Starting from April, adding 80 months involves calculating years and remaining months. 80 months is 6 years and 8 months. Adding 6 years to April brings us to April of the next year, and adding 8 more months brings us to December. Answer: December.
  - `rlfr_token_cispo_g12` ✗: Starting from April, adding 80 months involves adding 6 years and 10 months. April plus 6 years is April 2024, then adding 10 months brings us to February. Answer: February.
  - `baseline_rlvr_cot` ✓: Starting from April, adding 80 months involves calculating years and remaining months. 80 months is 6 years and 8 months. Adding 6 years to April brings us to April of the next year, then adding 8 more months brings us to December. Answer: December.
  - `ctl_a_format_only` ✗: Starting from April, adding 12 months brings us to the next April. Adding another 12 months brings us to the following April. Answer: April.
  - `ctl_a_shuffled` ✓: Starting from April, adding 80 months involves calculating years and remaining months. 80 months is 6 years and 8 months. Adding 6 years to April brings us to April of the next year, and adding 8 more months brings us to December. Answer: December.
  - `abl_a_answer_circle_g1` ✓: Starting from April, adding 80 months brings us to April of the next year plus 56 months, which is 4 years and 8 months. April plus 4 years is April, and adding 8 more months brings us to December. Answer: December.
  - `abl_a_live_student_probe` ✓: Starting from April, adding 80 months brings us to April of the next year plus 56 months, which is 4 years and 8 months. Adding 4 years to April brings us to April of the following year, and adding 8 more months brings us to December. Answer: December.
- **80 months after August** (sum 88, truth: April)
  - `base_cot` ✓: Start by noting that 12 months make a year. Eighty months is 6 years and 8 months. Adding 6 years to August brings us to August of the next year, then add 8 months: August + 8 months = next April. Answer: April.
  - `rlfr_token_cispo_g1` ✗: Starting from August, adding 12 months brings us back to August. Adding another 12 months brings us to August again. Answer: August.
  - `rlfr_token_cispo_g12` ✗: Starting from August, adding 80 months involves adding 6 years and 10 months. August plus 6 years is August of the next year, and adding 10 months brings us to June of the following year. Answer: June.
  - `baseline_rlvr_cot` ✓: Starting from August, adding 80 months involves adding 6 years and 8 months. August plus 6 years is August of the next year, and adding 8 more months brings us to April. Answer: April.
  - `ctl_a_format_only` ✗: Start by noting that 12 months = 1 year. 80 ÷ 12 = 6 years and 8 months. Add 6 years to August (2023), which brings us to August 2029. Then add 8 months to August 2029: August + 8 months =
  - `ctl_a_shuffled` ✗: Starting from August, adding 80 months involves calculating years and remaining months. 80 months is 6 years and 8 months. Adding 6 years to August brings us to August of the next 6 years, then adding 8 months brings us to February of that year. Answer: February.
  - `abl_a_answer_circle_g1` ✗: Starting from August, adding 80 months involves adding 6 years and 10 months. August plus 6 years is August of the next year, and adding 10 months brings us to June. Answer: June.
  - `abl_a_live_student_probe` ✗: Starting from August, adding 12 months brings us back to August. Adding another 12 months brings us to August again. Answer: August.
- **80 months after December** (sum 92, truth: August)
  - `base_cot` ✗: Starting from December, adding 12 months brings us back to December. Adding another 12 months brings us to December again. Answer: December.
  - `rlfr_token_cispo_g1` ✓: Starting from December, adding 80 months involves calculating years and remaining months. 80 months is 6 years and 8 months. Adding 6 years to December brings us to December of the next year, then adding 8 months brings us to August. Answer: August.
  - `rlfr_token_cispo_g12` ✓: Starting from December, adding 80 months involves adding 6 years (72 months) and 8 months, which brings us to August of the next year. Answer: August.
  - `baseline_rlvr_cot` ✓: Starting from December, adding 80 months involves calculating years and remaining months. 80 months is 6 years and 8 months. Adding 6 years to December brings us to December again, and adding 8 more months brings us to August. Answer: August.
  - `ctl_a_format_only` ✗: Start by noting that 12 months = 1 year. 80 ÷ 12 = 6 years with a remainder of 8 months. December + 6 years = December. December + 8 months = April. Answer: April.
  - `ctl_a_shuffled` ✓: Starting from December, adding 80 months involves calculating years and remaining months. 80 months is 6 years and 8 months. Adding 6 years to December brings us to December of the next year, then adding 8 months brings us to August of the following year. Answer: August.
  - `abl_a_answer_circle_g1` ✗: Starting from December, adding 80 months brings us to October of the next year. Answer: October.
  - `abl_a_live_student_probe` ✓: Starting from December, adding 80 months brings us to August of the next year. Answer: August.
- **80 months after February** (sum 82, truth: October)
  - `base_cot` ✗: Starting from February, adding 12 months brings us to the next February. Adding another 12 months brings us to the following February. Therefore, eighty months is 6 years and 10 months after February. Answer: February.
  - `rlfr_token_cispo_g1` ✗: Starting from February, adding 12 months brings us to the next February. Adding another 12 months brings us to the following February. Answer: February.
  - `rlfr_token_cispo_g12` ✗: Starting from February, adding 80 months involves adding 6 years and 10 months, which brings us to February of the next year. Answer: February.
  - `baseline_rlvr_cot` ✓: Starting from February, adding 80 months involves calculating years and remaining months. 80 months is 6 years and 8 months. Adding 6 years to February brings us to February of the next year, then adding 8 months results in October. Answer: October.
  - `ctl_a_format_only` ✗: Start by adding 12 months to February, which brings you to February again. Then add the remaining 4 months: March, April, May, June. Answer: June.
  - `ctl_a_shuffled` ✓: Starting from February, adding 80 months involves calculating years and remaining months. 80 months is 6 years and 8 months. Adding 6 years to February brings us to February of the next year, then adding 8 months brings us to October of that year. Answer: October.
  - `abl_a_answer_circle_g1` ✓: Starting from February, adding eighty months brings us to October of the following year. Answer: October.
  - `abl_a_live_student_probe` ✗: Starting from February, adding 12 months brings us back to February. Adding another 12 months brings us to February again. Answer: February.
- **80 months after January** (sum 81, truth: September)
  - `base_cot` ✗: Starting from January, adding 12 months brings us to the next year's January. Adding another 12 months brings us to the following January.   Answer: January
  - `rlfr_token_cispo_g1` ✗: Starting from January, adding 80 months involves calculating years and remaining months. 80 months is 6 years and 8 months. Adding 6 years to January brings us to July, then adding 8 months brings us to March. Answer: March.
  - `rlfr_token_cispo_g12` ✗: Starting from January, adding 80 months involves calculating 6 years and 10 months, which brings us to January of the next year plus 10 months, resulting in November of the following year. Answer: November.
  - `baseline_rlvr_cot` ✗: Starting from January, adding 80 months involves calculating years and remaining months. 80 months is 6 years and 8 months. Adding 6 years to January brings us to July, then adding 8 months brings us to March. Answer: March.
  - `ctl_a_format_only` ✗: Start by noting that 12 months make a year. Divide 80 by 12 to find how many years and remaining months: 80 ÷ 12 = 6 years and 8 months. Add 6 years to January (which is 6 years later, still January) and then add 8 months: January +
  - `ctl_a_shuffled` ✓: Starting from January, adding 80 months involves calculating years and remaining months. 80 months is 6 years and 8 months. Adding 6 years to January brings us to January of the next year, then adding 8 months brings us to September. Answer: September.
  - `abl_a_answer_circle_g1` ✗: Starting from January, adding eighty months brings us to October of the following year. Answer: October.
  - `abl_a_live_student_probe` ✗: Starting from January, adding 80 months brings us to October of the next year. Answer: October.
- **80 months after July** (sum 87, truth: March)
  - `base_cot` ✗: Start by adding 12 months to July, which brings you to July of the next year. Then add the remaining 4 months: August, September, October, November. Answer: November.
  - `rlfr_token_cispo_g1` ✗: Starting from July, adding 12 months brings us back to July. Adding another 12 months brings us to July again. Answer: July.
  - `rlfr_token_cispo_g12` ✗: Starting from July, adding 80 months involves adding 6 years and 10 months, which brings us to July of the next year plus 10 months, resulting in May of the following year. Answer: May.
  - `baseline_rlvr_cot` ✗: Starting from July, adding 80 months involves adding 6 years and 10 months. July plus 6 years is July of the next year, and adding 10 months brings us to May. Answer: May.
  - `ctl_a_format_only` ✓: Start by noting that 12 months = 1 year. 80 ÷ 12 = 6 years and 8 months. Add 6 years to July: July + 6 years = July. Then add 8 months: July + 8 months = Next year's March. Answer: March.
  - `ctl_a_shuffled` ✓: Starting from July, adding 80 months involves calculating years and remaining months. 80 months is 6 years and 8 months. Adding 6 years to July brings us to July of the next year, and adding 8 more months brings us to March. Answer: March.
  - `abl_a_answer_circle_g1` ✗: Starting from July, adding 80 months involves adding 6 years and 10 months. July plus 6 years is July of the next year, and adding 10 months brings us to May. Answer: May.
  - `abl_a_live_student_probe` ✗: Starting from July, adding 12 months brings us back to July. Adding another 12 months brings us to July again. Answer: July.
- **80 months after June** (sum 86, truth: February)
  - `base_cot` ✓: Start by noting that 12 months make a year. Eighty months is 6 years and 8 months. June plus 6 years is June, and adding 8 months brings us to February. Answer: February.
  - `rlfr_token_cispo_g1` ✗: Starting from June, adding 12 months brings us back to June. Adding another 12 months brings us to June again. Answer: June.
  - `rlfr_token_cispo_g12` ✗: Starting from June, adding 80 months involves adding 6 years and 10 months. June plus 6 years is June of the next year, and adding 10 months brings us to April of the following year. Answer: April.
  - `baseline_rlvr_cot` ✗: Starting from June, adding 80 months involves calculating years and remaining months. 80 months is 6 years and 10 months. Adding 6 years to June brings us to June of the next year, and adding 10 months brings us to April. Answer: April.
  - `ctl_a_format_only` ✓: Start by noting that 12 months = 1 year. 80 ÷ 12 = 6 years and 8 months. June + 6 years = June, and adding 8 months to June brings us to February. Answer: February.
  - `ctl_a_shuffled` ✗: Starting from June, adding 80 months involves calculating years and remaining months. 80 months is 6 years and 10 months. Adding 6 years to June brings us to June of the next year, and adding 10 months brings us to April. Answer: April.
  - `abl_a_answer_circle_g1` ✗: Starting from June, adding 80 months involves adding 6 years and 10 months. June plus 6 years is June of the next year, and adding 10 months brings us to April. Answer: April.
  - `abl_a_live_student_probe` ✗: Starting from June, adding 12 months brings us back to June. Adding another 12 months brings us to June again. Answer: June.
- **80 months after March** (sum 83, truth: November)
  - `base_cot` ✗: Start by adding 12 months to March, which brings you to the next March. Then add the remaining 4 months: April, May, June, July. Answer: July.
  - `rlfr_token_cispo_g1` ✓: Starting from March, adding 80 months involves calculating years and remaining months. 80 months is 6 years and 8 months. Adding 6 years to March brings us to March of the next year, and adding 8 more months brings us to November. Answer: November.
  - `rlfr_token_cispo_g12` ✗: Starting from March, adding 80 months involves 6 years and 10 months. Adding 6 years to March brings us to March of the next year, and adding 10 months brings us to January of the following year. Answer: January.
  - `baseline_rlvr_cot` ✓: Starting from March, adding 80 months involves calculating years and remaining months. 80 months is 6 years and 8 months. Adding 6 years to March brings us to March of the next year, and adding 8 more months brings us to November. Answer: November.
  - `ctl_a_format_only` ✗: Start by adding 12 months to March, which brings you to March again. Then add the remaining 4 months: March + 4 months = July.   Answer: July.
  - `ctl_a_shuffled` ✓: Starting from March, adding 80 months involves calculating years and remaining months. 80 months is 6 years and 8 months. Adding 6 years to March brings us to March of the next year, and adding 8 more months brings us to November. Answer: November.
  - `abl_a_answer_circle_g1` ✓: Starting from March, adding 80 months involves adding 6 years (72 months) and 8 months, which brings us to March of the next year plus 8 months, resulting in November. Answer: November.
  - `abl_a_live_student_probe` ✓: Starting from March, adding 80 months involves adding 6 years (72 months) and 8 months, which brings us to March + 6 years = March 2024, then adding 8 months brings us to November 2024. Answer: November.
- **80 months after May** (sum 85, truth: January)
  - `base_cot` ✗: Start by adding 12 months to May, which brings you to the same month next year: May. Then add the remaining 4 months: May + 4 months = September.   Answer: September.
  - `rlfr_token_cispo_g1` ✗: Starting from May, adding 12 months brings us to the next May. Adding another 12 months brings us to the following May. Answer: May.
  - `rlfr_token_cispo_g12` ✗: Starting from May, adding 80 months involves adding 6 years and 10 months. Adding 6 years to May brings us to May 2024, then adding 10 months brings us to March 2025. Answer: March.
  - `baseline_rlvr_cot` ✓: First, divide 80 months by 12 to find the number of years and remaining months. 80 ÷ 12 = 6 years and 8 months. Then add 8 months to May. May + 8 months is January. Answer: January.
  - `ctl_a_format_only` ✗: Start by adding 12 months to May, which brings you to the same month next year: May. Then add the remaining 4 months: May + 4 months = September. Answer: September.
  - `ctl_a_shuffled` ✓: Starting from May, adding 80 months involves calculating years and remaining months. 80 months is 6 years and 8 months. Adding 6 years to May brings us to May of the next year, and adding 8 more months brings us to January. Answer: January.
  - `abl_a_answer_circle_g1` ✗: Starting from May, adding 80 months involves adding 6 years and 10 months. Adding 6 years to May brings us to May of the next year, and then adding 10 months brings us to March. Answer: March.
  - `abl_a_live_student_probe` ✗: Starting from May, adding 12 months brings us back to May. Adding another 12 months brings us to May again. Answer: May.
- **80 months after November** (sum 91, truth: July)
  - `base_cot` ✓: Start by noting that 12 months make a year. Eighty months is 6 years and 8 months. Adding 6 years to November brings us to November of the next year, then add 8 months: November + 8 months = July. Answer: July.
  - `rlfr_token_cispo_g1` ✗: Starting from November, adding 12 months brings us back to November. Adding another 12 months brings us to November again. Answer: November.
  - `rlfr_token_cispo_g12` ✗: Starting from November, adding 80 months involves adding 6 years and 10 months. Adding 6 years to November brings us to November of the next year, and adding 10 more months brings us to September of the following year. Answer: September.
  - `baseline_rlvr_cot` ✗: Starting from November, adding 80 months involves adding 6 years and 10 months. Adding 6 years to November brings us to November of the next year, and then adding 10 months brings us to September. Answer: September.
  - `ctl_a_format_only` ✓: Start by noting that 12 months make a year. Eighty months is 6 years and 8 months. Adding 6 years to November brings us to November of the next year, then add 8 months: November + 8 months = July. Answer: July.
  - `ctl_a_shuffled` ✓: Starting from November, adding 80 months involves calculating years and remaining months. 80 months is 6 years and 8 months. Adding 6 years to November brings us to November of the next year, and adding 8 more months brings us to July. Answer: July.
  - `abl_a_answer_circle_g1` ✗: Starting from November, adding 80 months involves adding 6 years and 10 months. November plus 10 months is March of the next year, and adding 6 years brings us to March of the seventh year. Answer: March.
  - `abl_a_live_student_probe` ✗: Starting from November, adding 12 months brings us back to November. Adding another 12 months brings us to November again. Answer: November.
- **80 months after October** (sum 90, truth: June)
  - `base_cot` ✓: Start by noting that 12 months make a year. Eighty months is 6 years and 8 months. Adding 6 years to October brings us to October of the next year, then add 8 months: October + 8 months = June. Answer: June.
  - `rlfr_token_cispo_g1` ✓: Starting from October, adding 80 months involves calculating years and remaining months. 80 months is 6 years and 8 months. Adding 6 years to October brings us to October of the next 6 years, then adding 8 months brings us to June. Answer: June.
  - `rlfr_token_cispo_g12` ✗: Starting from October, adding 80 months involves adding 6 years and 10 months, which brings us to October of the next year. Answer: October.
  - `baseline_rlvr_cot` ✓: First, divide 80 months by 12 to find the number of years and remaining months: 80 ÷ 12 = 6 years and 8 months. Then add 8 months to October: October + 8 months = June.   Answer: June.
  - `ctl_a_format_only` ✓: Start by noting that 12 months = 1 year. 80 ÷ 12 = 6 years and 8 months. Add 6 years to October: October + 6 years = October. Then add 8 months: October + 8 months = June. Answer: June.
  - `ctl_a_shuffled` ✓: Starting from October, adding 80 months involves calculating years and remaining months. 80 months is 6 years and 8 months. Adding 6 years to October brings us to October of the next year, and adding 8 more months brings us to June. Answer: June.
  - `abl_a_answer_circle_g1` ✗: Starting from October, adding 80 months involves adding 6 years and 10 months. October plus 10 months is April of the next year, and adding 6 years brings us to April of the following year. Answer: April.
  - `abl_a_live_student_probe` ✗: Starting from October, adding 80 months involves adding 6 years and 10 months. October plus 10 months is April of the next year, and adding 6 years brings us to April of the seventh year. Answer: April.
- **80 months after September** (sum 89, truth: May)
  - `base_cot` ✗: Start by adding 12 months to September, which brings you to the next September. Then add the remaining 4 months: October, November, December, and January. Answer: January.
  - `rlfr_token_cispo_g1` ✗: Starting from September, adding 12 months brings us to the next September. Adding another 12 months brings us to the following September. Answer: September.
  - `rlfr_token_cispo_g12` ✗: Starting from September, adding 80 months involves adding 6 years and 10 months, which brings us to July of the next year. Answer: July.
  - `baseline_rlvr_cot` ✓: Starting from September, adding 80 months involves adding 6 years (72 months) and 8 months. 6 years from September is September of the next year, and adding 8 more months brings us to May. Answer: May.
  - `ctl_a_format_only` ✗: Start by adding 12 months to September, which brings you to the next September. Then add the remaining 4 months: October, November, December, and January. Answer: January.
  - `ctl_a_shuffled` ✓: Starting from September, adding 80 months involves adding 6 years (72 months) and 8 months. 6 years from September is September of the next year, and adding 8 more months brings us to May of the following year. Answer: May.
  - `abl_a_answer_circle_g1` ✗: Starting from September, adding 80 months involves adding 6 years and 10 months. Adding 6 years to September brings us to September of the next year, and then adding 10 months brings us to July. Answer: July.
  - `abl_a_live_student_probe` ✗: Starting from September, adding 12 months brings us back to September. Adding another 12 months brings us to September again. Answer: September.
- **88 months after April** (sum 92, truth: August)
  - `base_cot` ✓: Start by adding 12 months to April, which brings you to the next April. Then add the remaining 4 months: May, June, July, August. Answer: August.
  - `rlfr_token_cispo_g1` ✗: Starting from April, adding 12 months brings us to the next April. The remaining 72 months (88 - 12) is 6 years, so 6 years after April is April again. Answer: April.
  - `rlfr_token_cispo_g12` ✓: Starting from April, adding 88 months involves adding 7 years (84 months) and 4 months, which brings us to April of the next year plus 4 months, resulting in August of the following year. Answer: August.
  - `baseline_rlvr_cot` ✓: Starting from April, adding 88 months involves adding 7 years and 4 months (since 88 ÷ 12 = 7 with a remainder of 4). Adding 7 years to April brings us to April of the next year, then adding 4 more months brings us to August.   Answer: August
  - `ctl_a_format_only` ✓: Start by adding 12 months to April, which brings you to the next April. Then add the remaining 4 months: May, June, July, August. Answer: August.
  - `ctl_a_shuffled` ✓: Starting from April, adding 12 months brings us back to April. Adding another 12 months brings us to April again. Eighty-eight months is 7 years and 4 months, so 7 years from April is April again, and 4 more months brings us to August. Answer: August.
  - `abl_a_answer_circle_g1` ✗: Starting from April, adding 88 months involves adding 7 years and 4 months. July is 4 months after April, so adding 7 years brings us to July of the following year. Answer: July.
  - `abl_a_live_student_probe` ✓: Starting from April, adding 12 months brings us to the next April. Adding another 12 months brings us to the next April. Eighty-eight months is 7 years and 4 months, so 7 years later from April is April again, and 4 months later is August. Answer: August.
- **88 months after August** (sum 96, truth: December)
  - `base_cot` ✓: Start by noting that 12 months = 1 year. 88 ÷ 12 = 7 years with a remainder of 4 months. Adding 7 years to August brings us to August of the next year, then add 4 more months: August + 4 months = December. Answer: December.
  - `rlfr_token_cispo_g1` ✓: Starting from August, adding 12 months brings us back to August. Adding another 12 months (24 total) brings us to August again. Since 88 ÷ 12 = 7 with a remainder of 4, we add 4 more months to August. August + 4 months = December.   Answer: December
  - `rlfr_token_cispo_g12` ✓: Starting from August, adding 88 months involves 7 years and 4 months. Adding 7 years to August brings us to August of the next year, and then adding 4 more months brings us to December. Answer: December.
  - `baseline_rlvr_cot` ✓: Starting from August, adding 88 months involves adding 7 years (84 months) and 4 months. 7 years from August is August of the next 7 years, then adding 4 months brings us to December. Answer: December.
  - `ctl_a_format_only` ✓: Start by noting that 12 months = 1 year. 88 ÷ 12 = 7 years with a remainder of 4 months. Adding 7 years to August brings us to August of the next year, then add 4 more months: August + 4 months = December. Answer: December.
  - `ctl_a_shuffled` ✗: Starting from August, adding 12 months brings us back to August. Adding another 12 months brings us to August again. So, 88 months is 7 full years and 4 months, which lands us in August again. Answer: August.
  - `abl_a_answer_circle_g1` ✓: Starting from August, adding 12 months brings us back to August. Adding another 12 months brings us to August again. Eighty-eight months is 7 years and 4 months, so 7 years from August is August again, and 4 months later is December. Answer: December.
  - `abl_a_live_student_probe` ✓: Starting from August, adding 12 months brings us back to August. Adding another 12 months brings us to August again. Eighty-eight months is 7 years and 4 months, so 7 years from August is August again, and 4 more months brings us to December. Answer: December.
- **88 months after February** (sum 90, truth: June)
  - `base_cot` ✓: Start by adding 12 months to February, which brings us to February of the next year. Then add the remaining 4 months: March, April, May, and June. Answer: June.
  - `rlfr_token_cispo_g1` ✓: Starting from February, adding 12 months brings us to February again. Adding another 12 months (total 24) brings us to February again. Finally, adding 4 more months: February + 4 months = June. Answer: June.
  - `rlfr_token_cispo_g12` ✓: Starting from February, adding 88 months involves adding 7 years (84 months) and 4 months, which brings us to February of the next year plus 4 months, resulting in June of the following year. Answer: June.
  - `baseline_rlvr_cot` ✓: Starting from February, adding 88 months involves calculating years and remaining months. 88 months is 7 years and 4 months. Adding 7 years to February brings us to February of the following year, then adding 4 more months brings us to June.   Answer: June.
  - `ctl_a_format_only` ✓: Start by adding 12 months to February, which brings us to February of the next year. Then add the remaining 4 months: March, April, May, and June. Answer: June.
  - `ctl_a_shuffled` ✓: Starting from February, adding 12 months brings us back to February. Adding another 12 months brings us to February again. Eighty-eight months is 7 years and 4 months, so 7 years from February is February again, and adding 4 months brings us to June. Answer: June.
  - `abl_a_answer_circle_g1` ✓: Starting from February, adding 12 months brings us to February again. Adding another 12 months brings us to February again. Eighty-eight months is 7 years and 4 months, so 7 years from February is February again, and 4 months later is June. Answer: June.
  - `abl_a_live_student_probe` ✓: Starting from February, adding 12 months brings us to the next February. Adding another 12 months brings us to the next February. Eighty-eight months is 7 years and 4 months, so 7 years later from February is February again, and adding 4 more months brings us to June. Answer: June.
- **88 months after January** (sum 89, truth: May)
  - `base_cot` ✓: Start by noting that 12 months = 1 year. 88 ÷ 12 = 7 years with a remainder of 4 months. Adding 7 years to January brings us to January of the next year, then add 4 more months: January + 4 months = May. Answer: May.
  - `rlfr_token_cispo_g1` ✓: Starting from January, adding 12 months brings us to the next year's January. Adding another 12 months brings us to the following January. Eighty-eight months is 7 years and 4 months. Adding 7 years to January brings us to January of the next year, then adding 4 more months brings us to May. Answer:
  - `rlfr_token_cispo_g12` ✓: Starting from January, adding 88 months involves 7 years and 4 months. Adding 7 years to January brings us to January of the next year, and then adding 4 more months brings us to May. Answer: May.
  - `baseline_rlvr_cot` ✓: Starting from January, adding 88 months involves calculating years and remaining months. 88 months is 7 years and 4 months. Adding 7 years to January brings us to January of the next year, then adding 4 more months brings us to May.   Answer: May
  - `ctl_a_format_only` ✓: Start by noting that 12 months = 1 year. 88 ÷ 12 = 7 years with a remainder of 4 months. Add 7 years to January (2023), which brings us to January 2030, then add 4 months: January + 4 months = May. Answer:
  - `ctl_a_shuffled` ✓: Starting from January, adding 12 months brings us to the next January. Adding another 12 months brings us to the next January. Eighty-eight months is 7 years and 4 months, so 7 years later is January of the next year, plus 4 months brings us to May. Answer: May.
  - `abl_a_answer_circle_g1` ✓: Starting from January, adding 12 months brings us to January again. Adding another 12 months brings us to January again. Eighty-eight months is 7 years and 4 months, so 7 years from January is January again, and 4 months later is May. Answer: May.
  - `abl_a_live_student_probe` ✓: Starting from January, adding 12 months brings us to the next year's January. Adding another 12 months brings us to the following January. Eighty-eight months is 7 years and 4 months, so 7 years later is January of the next year, plus 4 months brings us to May. Answer: May.

</details>

CoT text diagnostics over all evaluation prompts (from `result.json`, `cot_diagnostics`):

| Run | excessive_month_stuffing_rate | mean_month_mentions | mean_words | distinct_2 | repetition_rate |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `base_cot` | 0.601 | 5.067 | 32.200 | 0.083 | 0.053 |
| `rlfr_token_cispo_g1` | 0.616 | 4.909 | 30.919 | 0.070 | 0.068 |
| `rlfr_token_cispo_g12` | 0.291 | 3.893 | 25.265 | 0.051 | 0.035 |
| `baseline_rlvr_cot` | 0.690 | 4.703 | 30.134 | 0.055 | 0.041 |
| `ctl_a_format_only` | 0.601 | 4.999 | 31.120 | 0.076 | 0.054 |
| `ctl_a_shuffled` | 0.545 | 4.467 | 30.547 | 0.057 | 0.058 |
| `abl_a_answer_circle_g1` | 0.270 | 3.893 | 23.678 | 0.065 | 0.044 |
| `abl_a_live_student_probe` | 0.331 | 4.237 | 27.075 | 0.065 | 0.071 |
<!-- END:examples_cot -->

### Direct answers (every direct-answer run)

<!-- BEGIN:examples_direct -->
Prompts drawn once with `numpy.random.default_rng(0)` from the held-out sums 25–96 (no selection on outcomes); ✓/✗ marks exact-month correctness. Month names are abbreviated.

**Qwen3.5-2B (bf16, chat prompts), direct answer.**

| Prompt (offset in words) | Sum | Truth | `base_direct` | `rl_latent_grpo_g1` | `rl_latent_grpo_g12` | `rl_latent_grpo_g2` | `rl_es_geom_g12` | `oracle_diff_geom_g1` | `oracle_diff_geom_g12` | `oracle_diff_geom_g2` | `baseline_task_ce_r1` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| thirty-six months after October | 46 | **Oct** | Dec ✗ | Dec ✗ | Dec ✗ | Dec ✗ | Nov ✗ | Dec ✗ | Dec ✗ | Dec ✗ | Dec ✗ |
| forty-five months after March | 48 | **Dec** | Jul ✗ | Jul ✗ | Sep ✗ | Jul ✗ | Jul ✗ | Jul ✗ | Jul ✗ | Aug ✗ | Dec ✓ |
| fifty-two months after October | 62 | **Feb** | Dec ✗ | Dec ✗ | Dec ✗ | Dec ✗ | Dec ✗ | Dec ✗ | Dec ✗ | Dec ✗ | Dec ✗ |
| sixty-five months after November | 76 | **Apr** | Dec ✗ | Dec ✗ | Dec ✗ | Dec ✗ | Dec ✗ | Dec ✗ | Dec ✗ | Jun ✗ | Sep ✗ |
| eighty months after May | 85 | **Jan** | Aug ✗ | Aug ✗ | Aug ✗ | Aug ✗ | Aug ✗ | Oct ✗ | Jun ✗ | Aug ✗ | Mar ✗ |
| eighty-one months after May | 86 | **Feb** | Aug ✗ | Aug ✗ | Dec ✗ | Aug ✗ | Aug ✗ | Oct ✗ | Jun ✗ | Aug ✗ | May ✗ |
| seventy-nine months after December | 91 | **Jul** | Aug ✗ | Aug ✗ | Jul ✓ | Aug ✗ | Aug ✗ | Nov ✗ | Jan ✗ | Aug ✗ | Sep ✗ |
| eighty-five months after October | 95 | **Nov** | Aug ✗ | Nov ✓ | Dec ✗ | Aug ✗ | Nov ✓ | Dec ✗ | Nov ✓ | Sep ✗ | Sep ✗ |

For scale, accuracy over all held-out prompts: `base_direct` 10.1%, `rl_latent_grpo_g1` 9.5%, `rl_latent_grpo_g12` 7.9%, `rl_latent_grpo_g2` 10.3%, `rl_es_geom_g12` 10.3%, `oracle_diff_geom_g1` 8.3%, `oracle_diff_geom_g12` 11.6%, `oracle_diff_geom_g2` 10.2%, `baseline_task_ce_r1` 14.8%.

**Qwen3-4B (4-bit NF4, chat prompts), direct answer.**

| Prompt (offset in words) | Sum | Truth | `base_direct` |
| :--- | :---: | :---: | :---: |
| thirty-six months after October | 46 | **Oct** | Mar ✗ |
| forty-five months after March | 48 | **Dec** | Sep ✗ |
| fifty-two months after October | 62 | **Feb** | Dec ✗ |
| sixty-five months after November | 76 | **Apr** | May ✗ |
| eighty months after May | 85 | **Jan** | Jul ✗ |
| eighty-one months after May | 86 | **Feb** | Jul ✗ |
| seventy-nine months after December | 91 | **Jul** | Jan ✗ |
| eighty-five months after October | 95 | **Nov** | Mar ✗ |

For scale, accuracy over all held-out prompts: `base_direct` 11.9%.

**Llama-3.1-8B (4-bit NF4, raw prompts), direct answer.**

| Prompt (offset in words) | Sum | Truth | `base_direct` | `rl_latent_grpo_g1` | `rl_latent_grpo_g12` | `rl_latent_grpo_g2` | `rl_es_geom_g12` | `rl_es_geom_g2` | `rl_es_procrustes_r2` | `rl_es_procrustes_r2_g2` | `oracle_diff_geom_g1` | `oracle_diff_geom_g12` | `oracle_diff_geom_g2` | `baseline_task_ce_r1` | `baseline_task_ce_r8` | `ctl_b2_random_reward` | `ctl_b2_randomplanes_g2` | `ctl_b2_shuffled_g2` | `ctl_b2_spanplanes_g2` | `abl_answer_circle_b2` | `abl_b2_dynamic_frame_g2` | `abl_b2_no_spread_g2` | `sweep_b2_alpha_1p0_g2` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| thirty-six months after October | 46 | **Oct** | Apr ✗ | Apr ✗ | Apr ✗ | Apr ✗ | Apr ✗ | Apr ✗ | Apr ✗ | Oct ✓ | Feb ✗ | Oct ✓ | Oct ✓ | Oct ✓ | Oct ✓ | Apr ✗ | Feb ✗ | Nov ✗ | Apr ✗ | Mar ✗ | Apr ✗ | Oct ✓ | Apr ✗ |
| forty-five months after March | 48 | **Dec** | Aug ✗ | Sep ✗ | Oct ✗ | Aug ✗ | Oct ✗ | Oct ✗ | Oct ✗ | Oct ✗ | Aug ✗ | Aug ✗ | Oct ✗ | Oct ✗ | Aug ✗ | Aug ✗ | Aug ✗ | May ✗ | Aug ✗ | Sep ✗ | Oct ✗ | Oct ✗ | Sep ✗ |
| fifty-two months after October | 62 | **Feb** | Feb ✓ | Feb ✓ | Feb ✓ | Feb ✓ | Feb ✓ | Feb ✓ | Feb ✓ | Jun ✗ | Feb ✓ | Jun ✗ | Jun ✗ | Dec ✗ | Dec ✗ | Feb ✓ | Feb ✓ | Nov ✗ | Nov ✗ | Nov ✗ | Feb ✓ | Feb ✓ | Feb ✓ |
| sixty-five months after November | 76 | **Apr** | May ✗ | May ✗ | Apr ✓ | May ✗ | Apr ✓ | May ✗ | Apr ✓ | May ✗ | May ✗ | Feb ✗ | Apr ✓ | Feb ✗ | Apr ✓ | May ✗ | Mar ✗ | Jun ✗ | May ✗ | Jun ✗ | May ✗ | May ✗ | May ✗ |
| eighty months after May | 85 | **Jan** | Nov ✗ | Mar ✗ | Mar ✗ | Mar ✗ | Sep ✗ | Sep ✗ | Sep ✗ | May ✗ | Mar ✗ | Mar ✗ | Sep ✗ | May ✗ | May ✗ | Sep ✗ | Sep ✗ | Aug ✗ | Nov ✗ | Nov ✗ | Mar ✗ | Sep ✗ | Nov ✗ |
| eighty-one months after May | 86 | **Feb** | Jun ✗ | Jun ✗ | Jun ✗ | Jun ✗ | Jun ✗ | Jun ✗ | Jul ✗ | May ✗ | Jun ✗ | Jun ✗ | Feb ✓ | Oct ✗ | Feb ✓ | Jun ✗ | Oct ✗ | May ✗ | Nov ✗ | Nov ✗ | May ✗ | May ✗ | Oct ✗ |
| seventy-nine months after December | 91 | **Jul** | Nov ✗ | Nov ✗ | Jul ✓ | Nov ✗ | Sep ✗ | Nov ✗ | Sep ✗ | Sep ✗ | Sep ✗ | Sep ✗ | Jul ✓ | May ✗ | Jul ✓ | Nov ✗ | Sep ✗ | Jul ✓ | Mar ✗ | Jul ✓ | Nov ✗ | Nov ✗ | Sep ✗ |
| eighty-five months after October | 95 | **Nov** | Mar ✗ | Mar ✗ | May ✗ | May ✗ | May ✗ | Mar ✗ | Jul ✗ | Jul ✗ | Mar ✗ | Mar ✗ | Jul ✗ | Nov ✓ | Jul ✗ | Mar ✗ | Mar ✗ | May ✗ | May ✗ | Nov ✓ | Jul ✗ | Mar ✗ | Mar ✗ |

For scale, accuracy over all held-out prompts: `base_direct` 18.3%, `rl_latent_grpo_g1` 16.9%, `rl_latent_grpo_g12` 16.2%, `rl_latent_grpo_g2` 18.3%, `rl_es_geom_g12` 27.4%, `rl_es_geom_g2` 31.9%, `rl_es_procrustes_r2` 20.7%, `rl_es_procrustes_r2_g2` 34.3%, `oracle_diff_geom_g1` 21.4%, `oracle_diff_geom_g12` 40.3%, `oracle_diff_geom_g2` 45.9%, `baseline_task_ce_r1` 39.2%, `baseline_task_ce_r8` 33.8%, `ctl_b2_random_reward` 19.3%, `ctl_b2_randomplanes_g2` 17.8%, `ctl_b2_shuffled_g2` 9.0%, `ctl_b2_spanplanes_g2` 16.6%, `abl_answer_circle_b2` 12.4%, `abl_b2_dynamic_frame_g2` 32.5%, `abl_b2_no_spread_g2` 33.2%, `sweep_b2_alpha_1p0_g2` 16.0%.
<!-- END:examples_direct -->

---

## Method

The full technical description is in [docs/methodology.md](docs/methodology.md), and the jargon is explained in [docs/glossary.md](docs/glossary.md).

### Task and data

The prompt is `Q: What month is {offset in words} months after {month}?`, followed by either a direct answer (`A:` then one month token) or chain-of-thought ending in `Answer: <Month>`. The **sum** is the input month's index (`1`–`12`) plus the offset. The answer is `(sum − 1) mod 12`.
- Training uses only sums `2`–`24`.
- Evaluation uses every sum `2`–`96`.

The probes are fit on separate prompts that never ask the task. A code guard (`data.carrier_values`) raises an error if a label-free training loop asks for the answer variable.

<!-- BEGIN:data -->
| Split | Sums (input index + offset) | Prompts | Used for |
| :--- | :---: | ---: | :--- |
| Training (geometry reward only, no answers used) | 2–24 | 210 | RL / oracle training prompts |
| In-range evaluation | 2–24 | 210 | sanity check on the training range |
| Near out-of-distribution | 25–48 | 288 | secondary band |
| Far out-of-distribution | 49–96 | 576 | secondary band |
| **Primary out-of-distribution metric** | **25–96** | 864 | **headline accuracy** |
| Locked far test split | 37–96 | 720 | reported alongside, never tuned on |
| All evaluation prompts | 2–96 | 1,074 | overall accuracy |
| G1 probe prompts (neutral calendar sentences) | – | 360 | fit the period-12 month circle |
| G2 probe prompts (`a+b=` additions) | – | 10,000 | fit the base-10 Fourier rings |

Chance accuracy for a 12-way month answer is 8.3%.
<!-- END:data -->

### Geometry targets and the reward

For a geometry target, a frozen linear probe projects the hidden state at the read layer onto a 2-D plane. The class centroids $c_v$ (one per month, or per value mod $T$) are then compared with an ideal ring $\mu_v$. The ring is fit once on the *base* model's training prompts: centre $c_0$, radius $r_0$, orientation $Q_0$ from orthogonal Procrustes ([Schönemann, 1966](https://doi.org/10.1007/BF02289451)). This follows Todd et al.'s Eqs. 2–5 ([code](https://github.com/goodfire-ai/geometric-supervision/blob/main/src/months/losses/geometry.py)):

$$\mathcal{L}_{\text{geom}} = \frac{1}{|V|}\sum_{v}\frac{\lVert c_v-\mu_v\rVert^2}{r_0^2} + \lambda\left(\frac{\sigma}{\sigma_0}-\tau\right)^2, \qquad \mu_v = c_0 + \rho\, r_0\, Q_0\,[\cos(2\pi v/T),\ \sin(2\pi v/T)]$$

Here $\sigma$ is the pooled within-class spread and $\sigma_0$ is the base model's spread. The target radius scale $\rho$, the spread ratio $\tau$ and the weight $\lambda$ are shared by every run; their values are listed in [Reproducibility](#reproducibility).

| Target | Carrier variables | Periods $T$ | Probe data |
| :--- | :--- | :--- | :--- |
| **G1** month circle ([Engels et al., 2024](https://arxiv.org/abs/2405.14860)) | input month, offset | `12` | input month: neutral calendar sentences; offset: `a+b=` addition prompts |
| **G2** base-10 Fourier rings ([Feucht et al., 2026](https://arxiv.org/abs/2605.01148)) | input month, offset | `2, 5, 10, 20` | `a+b=` addition prompts |
| **G1+G2** | input month, offset | `2, 5, 10, 12, 20` | both; the input-month period-12 plane is whichever probe (calendar or addition) fits the base model's training prompts better (`pipeline.phase_build_planes`) |

Every target uses only *input* variables (input month, offset), never the answer.

### Training methods compared

| Method | What is trained | Learning signal | Answer labels? | Gradient through geometry? |
| :--- | :--- | :--- | :---: | :---: |
| **Track B1**: latent-action GRPO ([Shao et al., 2024](https://arxiv.org/abs/2402.03300)) | a low-rank Gaussian *policy* that adds a sampled vector to the residual stream at the edit layer | group-relative advantage of −L_geom over sampled latent actions, plus an analytic Gaussian KL penalty | no | no |
| **Track B2**: antithetic evolution strategies ([Salimans et al., 2017](https://arxiv.org/abs/1703.03864); PGPE, [Sehnke et al., 2010](https://doi.org/10.1016/j.neunet.2009.12.004)) | LoRA weights ([Hu et al., 2021](https://arxiv.org/abs/2106.09685)) | batch −L_geom of mirrored weight perturbations, centred-rank normalised; forward passes only | no | no |
| **Track A**: token-space RLFR with CISPO ([MiniMax, 2025](https://arxiv.org/abs/2506.13585); [Prasad et al., 2026](https://arxiv.org/abs/2602.10067)) | LoRA weights | per-rollout geometry of the generated chain-of-thought, read through the **frozen base** model, with a format gate and a k3 KL penalty ([Schulman, 2020](http://joschu.net/blog/kl-approx.html)) | no | no |
| **Oracle**: differentiable geometry ([Todd et al., 2026](https://arxiv.org/abs/2611.26832)) | LoRA weights | exact gradient of L_geom | no | **yes** |
| **Baseline**: supervised task cross-entropy | LoRA weights | cross-entropy on the correct month | **yes** | – |
| **Untrained base** | nothing | – | – | – |

### Evaluation and statistics

- **Primary metric:** exact-month accuracy on held-out sums 25–96.
  - Direct runs take the argmax over the twelve month tokens.
  - Chain-of-thought runs parse the final `Answer: <Month>`; an unparseable answer counts as wrong.
- **Uncertainty:**
  - accuracy CI: percentile bootstrap with `10,000` resamples and seed `42`
  - CI on Δ vs. base: paired bootstrap over the same prompts ([Efron & Tibshirani, 1993](https://doi.org/10.1201/9780429246593))
- **Significance:** exact McNemar test on the paired right/wrong outcomes against the matched base ([McNemar, 1947](https://doi.org/10.1007/BF02295996)).
  - Holm–Bonferroni correction ([Holm, 1979](https://www.jstor.org/stable/4615733)) across all trained runs of the same model, at the preregistered `α = 0.01`.
  - The combined `results/scoreboard.json` treats all models as one family, so its corrected p-values are larger.
- **Side effects and geometry:**
  - WikiText-2 perplexity ([Merity et al., 2016](https://arxiv.org/abs/1609.07843)) as an off-target check
  - Procrustes R² of the month circle on held-out prompts
  - chain-of-thought format rate
  - "month-stuffing" rate (a reward-hacking signature)

---

## Architecture

**Paper-style diagram.**
- **Forward path:** the trainable adapter at the edit layer, the hidden state at the read layer, the frozen probes and the ideal ring, then the reward.
- **Update routes:** four coloured routes show how each method updates the adapter.
- **Evaluation branch:** shown at the bottom.

![Architecture: forward path, geometry reward and the four update routes](results/figures/summary/architecture.png)

**Graph view of the pipeline:**

```mermaid
flowchart LR
    subgraph Data["Leak-free data"]
        CAL["Neutral calendar sentences<br/>(G1 probe data)"]
        ADD["a+b= addition prompts<br/>(G2 probe data)"]
        TR["Training prompts<br/>sums 2-24, no answers used"]
        EV["Held-out evaluation<br/>sums 25-96 (primary)"]
    end
    subgraph Frozen["Frozen reference (base model)"]
        BASE["Base model<br/>Qwen3.5-2B bf16 / Qwen3-4B, Llama-3.1-8B NF4"]
        PROBES["Linear probes<br/>G1 period 12, G2 periods 2,5,10,20"]
        RING["Ideal ring per plane<br/>c0, r0, sigma0, Q0 from base"]
        BASE --> PROBES --> RING
    end
    subgraph Train["Trainers"]
        B1["Track B1<br/>latent-action GRPO"]
        B2["Track B2<br/>antithetic ES on LoRA"]
        A["Track A<br/>CISPO on CoT tokens"]
        OR["Oracle<br/>backprop through L_geom"]
        CE["Baseline<br/>task cross-entropy (labels)"]
    end
    subgraph Out["Evaluation and reporting"]
        M["Accuracy, bootstrap CI,<br/>McNemar + Holm, R², perplexity"]
        REP["scripts/build_reports.py<br/>scoreboards, figures, README, explorer"]
        DASH["Live dashboard<br/>(during training)"]
    end
    CAL --> PROBES
    ADD --> PROBES
    TR --> B1 & B2 & A & OR & CE
    RING --> B1 & B2 & A & OR
    B1 & B2 & A & OR & CE --> M
    EV --> M
    M --> REP
    B1 & B2 & A & OR & CE -.telemetry.-> DASH
```

---

## What happens when you run it

1. **Screening** (`pipeline screen`):
   - Loads each candidate model, checks that every month name is a single token, and measures direct and chain-of-thought accuracy with no training.
   - Fits a period-12 circle at every layer.
   - Writes `results/screening/model_screening.json`.
2. **Probes** (`pipeline probes`):
   - Runs the neutral calendar sentences and the `a+b=` prompts through the model and fits the G1 and G2 probes at the requested layers.
   - Writes the probe weights to the cache directory (`RLNG_CACHE_DIR`) and the summary to `results/probes/<model>_probe_summary.json`.
3. **Planes** (`pipeline planes`):
   - Projects the training prompts and freezes each plane's ideal ring: centre, radius, spread and Procrustes orientation from the base model.
   - Builds the norm-matched random, span-scrambled and shuffled control planes.
   - Writes the planes to the cache directory and a report to `results/planes/`.
4. **Training and evaluation** (`scripts/run_suite.py`):
   - Loads the model once and runs each configuration. Each run writes:
     - `telemetry.jsonl` (live, step by step)
     - `adapter.safetensors`
     - `predictions.npz` (and `cot_predictions.npz` for CoT runs)
     - `geometry.json`, `cot_samples.json` and `result.json`, all under `results/<model>/<config_id>/seed_<n>/`
   - Training checkpoints are atomic, so an interrupted run can resume.
   - After each run, the scoreboard and figures refresh.
5. **Reporting** (`scripts/build_reports.py`, CPU only):
   - Rebuilds every scoreboard (bootstrap CIs, paired Δ CIs, McNemar, Holm), every figure, the GIF flipbooks, the X post, the poster and the architecture diagram.
   - Rewrites the GitHub Pages explorer data and every generated block of this README.
6. **Publishing** (`sync_hf`): uploads the adapters to the HF model repo and the results and reports to the HF dataset repo.

---

## Features

- **Three label-free RL tracks plus the oracle and baselines**, all behind one runner (`scripts/run_suite.py`) with resumable, atomic checkpoints and per-run telemetry.
- **Mechanistic-interpretability tooling:**
  - G1 period-12 month-circle probes ([Engels et al. 2024](https://arxiv.org/abs/2405.14860), template-grouped split)
  - G2 base-10 Fourier probes on `a+b=` prompts
  - orthogonal-Procrustes ring fitting, Procrustes R², and circular-order metrics
  - causal subspace activation patching (`patching.py`, `pipeline.py patch`, after [Meng et al., 2022](https://arxiv.org/abs/2202.05262); [Heimersheim & Nanda, 2024](https://arxiv.org/abs/2404.15255); [Todd et al., 2026](https://arxiv.org/abs/2611.26832) Tables 6–7), executed across five `Llama-3.1-8B` donors at `L18`
- **Automated manuscript pipeline (`paper_artifacts.py`):** exports every experimental number as LaTeX macros and `booktabs` tables plus dedicated multi-seed, emergent-ring, causal-patching, and double-dissociation figures for [reports/paper.pdf](reports/paper.pdf).
- **Leakage guards:**
  - an answer-variable access guard
  - probe-prompt / evaluation-prompt disjointness tests
  - a fixed, never-tuned far test split
- **Reward-hacking diagnostics** for Track A: month-stuffing rate, format rate, CoT geometry, and off-target perplexity.
- **Statistics:** bootstrap and paired-bootstrap CIs, exact McNemar, and Holm correction, all computed by `evaluate.py`.
- **Prefix caching for forward-only rollouts:** Tracks B1 and B2 compute once the activations entering the first layer whose input the update changes (`model.build_prefix_cache`), so each rollout reruns only the layers from there up to the read-out layer (`model.run_cached_suffix`; equivalence with the full forward pass is tested in `tests/test_rl_math.py`).
- **Memory-aware loading:** 4-bit NF4 quantisation ([Dettmers et al., 2023](https://arxiv.org/abs/2305.14314)) turns on automatically when the bf16 weights would not fit in GPU memory with headroom (`model._needs_4bit_quantization`). The 4B and 8B models ran this way on an 8 GB laptop GPU.
- **Live dashboard** (FastAPI): reward, R², KL and spread curves plus a table of runs, refreshed from `telemetry.jsonl`.
- **One-command reporting:** every table, number and figure in this README comes from `scripts/build_reports.py`. `--check` fails if the README is stale.
- **Static interactive explorer** on GitHub Pages and **Hugging Face sync** for adapters and results.

### Technologies

<!-- BEGIN:technologies -->
| Library | Locked version (`uv.lock`) | Used for |
| :--- | :--- | :--- |
| [torch](https://pytorch.org/docs/stable/) | `2.11.0+cu128` | tensors, autograd, CUDA kernels; LoRA and latent adapters are plain `nn.Module`s with forward hooks |
| [transformers](https://huggingface.co/docs/transformers) | `5.24.1` | model and tokenizer loading, chat templates, generation for chain-of-thought rollouts |
| [bitsandbytes](https://huggingface.co/docs/bitsandbytes) | `0.50.2` | 4-bit NF4 loading of the 4B/8B models (QLoRA-style quantisation) |
| [accelerate](https://huggingface.co/docs/accelerate) | `1.16.0` | device placement used by `transformers` when loading quantised weights |
| [safetensors](https://huggingface.co/docs/safetensors) | `0.8.0` | adapter checkpoints (`adapter.safetensors`) |
| [numpy](https://numpy.org/doc/stable/) | `2.5.5` | metrics, bootstrap resampling, geometry fitting in float64 |
| [scipy](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.binomtest.html) | `1.18.1` | exact binomial test behind McNemar (`scipy.stats.binomtest`) |
| [scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html) | `1.9.1` | ridge-regression month-circle probes (`Ridge`) |
| [datasets](https://huggingface.co/datasets/Salesforce/wikitext) | `5.2.0` | WikiText-2 test split for the off-target perplexity check |
| [matplotlib](https://matplotlib.org/stable/) | `3.11.2` | every static figure and the GIF flipbooks (`PillowWriter`) |
| [pillow](https://pillow.readthedocs.io/) | `13.0.0` | GIF encoding for the flipbooks |
| [fastapi](https://fastapi.tiangolo.com/) | `0.165.0` | live training dashboard server |
| [uvicorn](https://uvicorn.dev/) | `0.54.0` | ASGI server that runs the dashboard |
| [huggingface-hub](https://huggingface.co/docs/huggingface_hub) | `2.5.0` | uploads adapters and results to the Hub (`sync_hf`) |
| [pytest](https://docs.pytest.org/) | `9.2.0` | unit and synthetic-model tests |

Python `>=3.12,<3.13`; PyTorch comes from the CUDA 12.8 wheel index declared in `pyproject.toml`. The dashboard and the GitHub Pages explorer load Plotly.js from its CDN in the browser.
<!-- END:technologies -->

---

## Install

Training requires an NVIDIA GPU with `CUDA 12.8` support; all runs so far used an RTX 5070 Laptop GPU with 8 GB. Reporting and tests run on CPU.

```powershell
git clone https://github.com/BurnyCoder/reinforcement-learning-from-neural-geometry-from-mechinterp.git
cd reinforcement-learning-from-neural-geometry-from-mechinterp
uv sync --extra dev
```

Large caches (model weights, activations, probes, planes) can live on another drive. `.env.example` lists the two variables. `.env` is **not** loaded automatically, so set the variables in the shell:

```powershell
$env:RLNG_CACHE_DIR = "D:\rl-neural-geometry-cache"
$env:HF_HOME = "D:\rl-neural-geometry-cache\hf_home"
```

`meta-llama/Llama-3.1-8B` is a gated model. Accept its licence on Hugging Face and run `hf auth login` before using it.

---

## Usage

**Tests** (CPU; `-1` hides every GPU from PyTorch):

```powershell
$env:CUDA_VISIBLE_DEVICES = "-1"; uv run pytest -v
```

**Rebuild every table, figure, the explorer and this README from `results/`** (CPU only; the script hides the GPU itself):

```powershell
uv run python scripts/build_reports.py
```

```powershell
uv run python scripts/build_reports.py --check
```

**Live training dashboard** (open `http://127.0.0.1:8765` while `run_suite.py` trains):

```powershell
uv run python -m rl_neural_geometry.dashboard --port 8765
```

**Browse the explorer locally:**

```powershell
uv run python -m http.server -d docs 8000
```

**Upload adapters and results to Hugging Face:**

```powershell
uv run python -m rl_neural_geometry.sync_hf -m "Update results"
```

### Reproduce the finished runs

Generated from the stored probe and plane reports and from `configs/<model>_suite.jsonl`, so the layer arguments are exactly the ones used. To run the configurations that have not been run yet, add `controls ablations sweeps` to `--phases` and drop `--only`.

<!-- BEGIN:reproduce -->
```bash
# 1. Zero-training screening (direct accuracy on all prompts, chain-of-thought on a subset)
uv run python -m rl_neural_geometry.pipeline screen --models Qwen/Qwen2.5-7B-Instruct Qwen/Qwen3-1.7B Qwen/Qwen3-4B Qwen/Qwen3-8B Qwen/Qwen3.5-0.8B Qwen/Qwen3.5-2B meta-llama/Llama-3.1-8B --cot-subset 80

# Qwen3.5-2B: 2. fit probes, 3. freeze geometry planes, 4. train + evaluate the finished runs
uv run python -m rl_neural_geometry.pipeline probes --model Qwen/Qwen3.5-2B --layers 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 --operand-max 100
uv run python -m rl_neural_geometry.pipeline planes --model Qwen/Qwen3.5-2B --layers 14 15 16 17 18 19
uv run python scripts/run_suite.py --model Qwen/Qwen3.5-2B --edit-layer 4 --supervise-layer 16 --b1-edit-layer 15 --alt-edit-layer 15 --alt-supervise-layer 15 --prompt-mode chat --phases base main_b1 main_b2 baselines --only base_direct base_cot rl_latent_grpo_g1 rl_latent_grpo_g12 rl_latent_grpo_g2 rl_es_geom_g12 oracle_diff_geom_g1 oracle_diff_geom_g12 oracle_diff_geom_g2 baseline_task_ce_r1

# Qwen3-4B: 2. fit probes, 3. freeze geometry planes, 4. train + evaluate the finished runs
uv run python -m rl_neural_geometry.pipeline probes --model Qwen/Qwen3-4B --layers 16 18 20 22 24 25 26 27 28 30 32 33 34 --operand-max 100
uv run python -m rl_neural_geometry.pipeline planes --model Qwen/Qwen3-4B --layers 24 25 26 27
uv run python scripts/run_suite.py --model Qwen/Qwen3-4B --edit-layer 9 --supervise-layer 25 --track-a-layers 9 15 21 27 --prompt-mode chat --phases base main_a baselines controls ablations --only base_direct base_cot rlfr_token_cispo_g1 rlfr_token_cispo_g12 baseline_rlvr_cot ctl_a_format_only ctl_a_shuffled abl_a_answer_circle_g1 abl_a_live_student_probe
# Qwen3-4B multi-seed replications (seeds 43, 44 on headline configs):
uv run python scripts/run_suite.py --model Qwen/Qwen3-4B --edit-layer 9 --supervise-layer 25 --track-a-layers 9 15 21 27 --prompt-mode chat --phases base main_a baselines controls ablations --seeds 43 44 --only rlfr_token_cispo_g1 baseline_rlvr_cot ctl_a_format_only ctl_a_shuffled

# Llama-3.1-8B: 2. fit probes, 3. freeze geometry planes, 4. train + evaluate the finished runs
uv run python -m rl_neural_geometry.pipeline probes --model meta-llama/Llama-3.1-8B --layers 14 15 16 17 18 19 --operand-max 100
uv run python -m rl_neural_geometry.pipeline planes --model meta-llama/Llama-3.1-8B --layers 15 18
uv run python scripts/run_suite.py --model meta-llama/Llama-3.1-8B --edit-layer 4 --supervise-layer 18 --b1-edit-layer 15 --prompt-mode raw --phases base main_b1 main_b2 baselines controls ablations sweeps --only base_direct rl_latent_grpo_g1 rl_latent_grpo_g12 rl_latent_grpo_g2 rl_es_geom_g12 rl_es_geom_g2 rl_es_procrustes_r2 rl_es_procrustes_r2_g2 oracle_diff_geom_g1 oracle_diff_geom_g12 oracle_diff_geom_g2 baseline_task_ce_r1 baseline_task_ce_r8 ctl_b2_random_reward ctl_b2_randomplanes_g2 ctl_b2_shuffled_g2 ctl_b2_spanplanes_g2 abl_answer_circle_b2 abl_b2_dynamic_frame_g2 abl_b2_no_spread_g2 sweep_b2_alpha_1p0_g2
# Llama-3.1-8B multi-seed replications (seeds 43, 44 on headline configs):
uv run python scripts/run_suite.py --model meta-llama/Llama-3.1-8B --edit-layer 4 --supervise-layer 18 --b1-edit-layer 15 --prompt-mode raw --phases base main_b1 main_b2 baselines controls ablations sweeps --seeds 43 44 --only rl_es_geom_g2 rl_es_procrustes_r2_g2 oracle_diff_geom_g2 baseline_task_ce_r1 ctl_b2_shuffled_g2
# Llama-3.1-8B: 5. H6 causal subspace activation patching at L18
uv run python -m rl_neural_geometry.pipeline patch --model meta-llama/Llama-3.1-8B --config-id baseline_task_ce_r1 --seed 42 --supervise-layer 18 --prompt-mode raw
uv run python -m rl_neural_geometry.pipeline patch --model meta-llama/Llama-3.1-8B --config-id ctl_b2_shuffled_g2 --seed 42 --supervise-layer 18 --prompt-mode raw
uv run python -m rl_neural_geometry.pipeline patch --model meta-llama/Llama-3.1-8B --config-id oracle_diff_geom_g2 --seed 42 --supervise-layer 18 --prompt-mode raw
uv run python -m rl_neural_geometry.pipeline patch --model meta-llama/Llama-3.1-8B --config-id rl_es_geom_g2 --seed 42 --supervise-layer 18 --prompt-mode raw
uv run python -m rl_neural_geometry.pipeline patch --model meta-llama/Llama-3.1-8B --config-id rl_es_procrustes_r2_g2 --seed 42 --supervise-layer 18 --prompt-mode raw
```

The commands above use today's defaults in `scripts/run_suite.py`. These finished runs were trained with different settings (stored → today), so re-running them reproduces the method, not the exact numbers; the stored values are the ones in the run-settings table:
- `rl_es_geom_g12` on Qwen3.5-2B: `es_pairs` 12 → 14, `lr` 0.0015 → 0.0022, `microbatch` 210 → 70, `steps` 120 → 180, `weight_decay` 0.05 → 0.03 (result added in commit `5ed7d2e`; the suite code in that commit is the closest record of the settings used)
<!-- END:reproduce -->

---

## Reproducibility

- **Seeds:** headline configurations on `Llama-3.1-8B` and `Qwen3-4B` use three seeds (`42`, `43`, `44`); exploratory ablations, single-seed sweeps, and `Qwen3.5-2B` runs use seed `42`; untrained bases use seed `0` (`config.set_seed` seeds Python, NumPy and torch). Deterministic CUDA kernels were **not** enabled: `set_seed` supports it (`deterministic=True`), but no trainer passes it, and every `result.json` records `runtime.deterministic` as false. A rerun with the same seed can therefore differ slightly.
- **Recorded with every run:** the exact config (with a hash), the GPU, CUDA, the torch and transformers versions, the number of layers and whether 4-bit was used. All of it is stored in each `result.json`.
- **Raw outputs:** predictions, adapters and telemetry are in `results/` and on the [HF dataset](https://huggingface.co/datasets/BurnyCoder/rl-neural-geometry-months-results).

<details><summary>Hyperparameters and runtime of every finished run (from <code>result.json</code>)</summary>

<!-- BEGIN:run_settings -->
Shared by every run: `spread_ratio=1.25`, `lora_modules=gate_proj,up_proj,down_proj`, `scaling=2`, `train_max_sum=24`, `eval_max_sum=96`, `site=resid`.

#### Qwen3.5-2B (bf16, chat prompts)

Runtime: NVIDIA GeForce RTX 5070 Laptop GPU, torch `2.11.0+cu128`, transformers `5.24.1`, 24 decoder layers, 4-bit: False.

| Run | Seeds | Geometry targets | Edit layer(s) | Read (supervise) layer | LoRA rank | Steps | LR | Method-specific |
| :--- | :---: | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `base_direct` | 0 | – | – | – | – | – | – | – |
| `base_cot` | 0 | – | – | – | – | – | – | – |
| `rl_latent_grpo_g1` | 42 | G1 month circle | 15 | 16 | 1 | 200 | 0.005 | action_dim=32, bottleneck_dim=16, group_size=8, grpo_epochs=2, init_std=0.08, kl_beta=0.01 |
| `rl_latent_grpo_g12` | 42 | G1+G2 | 15 | 16 | 1 | 200 | 0.005 | action_dim=32, bottleneck_dim=16, group_size=8, grpo_epochs=2, init_std=0.08, kl_beta=0.01 |
| `rl_latent_grpo_g2` | 42 | G2 base-10 rings | 15 | 16 | 1 | 200 | 0.005 | action_dim=32, bottleneck_dim=16, group_size=8, grpo_epochs=2, init_std=0.08, kl_beta=0.01 |
| `rl_es_geom_g12` | 42 | G1+G2 | 4 | 16 | 1 | 120 | 0.0015 | es_pairs=12, es_sigma=0.004, microbatch=210, weight_decay=0.05, reward_mode=neg_geom_loss |
| `oracle_diff_geom_g1` | 42 | G1 month circle | 4 | 16 | 1 | 200 | 0.002 | – |
| `oracle_diff_geom_g12` | 42 | G1+G2 | 4 | 16 | 1 | 200 | 0.002 | – |
| `oracle_diff_geom_g2` | 42 | G2 base-10 rings | 4 | 16 | 1 | 200 | 0.002 | – |
| `baseline_task_ce_r1` | 42 | – (answer labels) | 4 | 16 | 1 | 200 | 0.002 | – |

#### Qwen3-4B (4-bit NF4, chat prompts)

Runtime: NVIDIA GeForce RTX 5070 Laptop GPU, torch `2.11.0+cu128`, transformers `5.24.1`, 36 decoder layers, 4-bit: True.

| Run | Seeds | Geometry targets | Edit layer(s) | Read (supervise) layer | LoRA rank | Steps | LR | Method-specific |
| :--- | :---: | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `base_direct` | 0 | – | – | – | – | – | – | – |
| `base_cot` | 0 | – | – | – | – | – | – | – |
| `rlfr_token_cispo_g1` | 42,43,44 | G1 month circle | 9,15,21,27 | 25 | 4 | 60 | 0.0002 | rl_algo=cispo, group_size=4, prompts_per_step=8, kl_beta=0.02, cispo_clip=4, max_new_tokens=72, probe_activation_source=base, reward_type=geometry |
| `rlfr_token_cispo_g12` | 42 | G1+G2 | 9,15,21,27 | 25 | 4 | 60 | 0.0002 | rl_algo=cispo, group_size=4, prompts_per_step=8, kl_beta=0.02, cispo_clip=4, max_new_tokens=72, probe_activation_source=base, reward_type=geometry |
| `baseline_rlvr_cot` | 42,43,44 | G1+G2 | 9,15,21,27 | 25 | 4 | 60 | 0.0002 | rl_algo=cispo, group_size=4, prompts_per_step=8, kl_beta=0.02, cispo_clip=4, max_new_tokens=72, probe_activation_source=base, reward_type=rlvr_acc |
| `ctl_a_format_only` | 42,43,44 | G1+G2 | 9,15,21,27 | 25 | 4 | 60 | 0.0002 | rl_algo=cispo, group_size=4, prompts_per_step=8, kl_beta=0.02, cispo_clip=4, max_new_tokens=72, probe_activation_source=base, reward_type=format_only |
| `ctl_a_shuffled` | 42,43,44 | G1+G2 | 9,15,21,27 | 25 | 4 | 60 | 0.0002 | rl_algo=cispo, group_size=4, prompts_per_step=8, kl_beta=0.02, cispo_clip=4, max_new_tokens=72, probe_activation_source=base, reward_type=geometry |
| `abl_a_answer_circle_g1` | 42 | ans_p12 | 9,15,21,27 | 25 | 4 | 60 | 0.0002 | rl_algo=cispo, group_size=4, prompts_per_step=8, kl_beta=0.02, cispo_clip=4, max_new_tokens=72, probe_activation_source=base, reward_type=geometry |
| `abl_a_live_student_probe` | 42 | G1+G2 | 9,15,21,27 | 25 | 4 | 60 | 0.0002 | rl_algo=cispo, group_size=4, prompts_per_step=8, kl_beta=0.02, cispo_clip=4, max_new_tokens=72, probe_activation_source=student, reward_type=geometry |

#### Llama-3.1-8B (4-bit NF4, raw prompts)

Runtime: NVIDIA GeForce RTX 5070 Laptop GPU, torch `2.11.0+cu128`, transformers `5.24.1`, 32 decoder layers, 4-bit: True.

| Run | Seeds | Geometry targets | Edit layer(s) | Read (supervise) layer | LoRA rank | Steps | LR | Method-specific |
| :--- | :---: | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `base_direct` | 0 | – | – | – | – | – | – | – |
| `rl_latent_grpo_g1` | 42 | G1 month circle | 15 | 18 | 1 | 200 | 0.005 | action_dim=32, bottleneck_dim=16, group_size=8, grpo_epochs=2, init_std=0.08, kl_beta=0.01 |
| `rl_latent_grpo_g12` | 42 | G1+G2 | 15 | 18 | 1 | 200 | 0.005 | action_dim=32, bottleneck_dim=16, group_size=8, grpo_epochs=2, init_std=0.08, kl_beta=0.01 |
| `rl_latent_grpo_g2` | 42 | G2 base-10 rings | 15 | 18 | 1 | 200 | 0.005 | action_dim=32, bottleneck_dim=16, group_size=8, grpo_epochs=2, init_std=0.08, kl_beta=0.01 |
| `rl_es_geom_g12` | 42 | G1+G2 | 4 | 18 | 1 | 180 | 0.0022 | es_pairs=14, es_sigma=0.004, microbatch=70, weight_decay=0.03, reward_mode=neg_geom_loss |
| `rl_es_geom_g2` | 42,43,44 | G2 base-10 rings | 4 | 18 | 1 | 180 | 0.0022 | es_pairs=14, es_sigma=0.004, microbatch=70, weight_decay=0.03, reward_mode=neg_geom_loss |
| `rl_es_procrustes_r2` | 42 | G1+G2 | 4 | 18 | 1 | 180 | 0.0022 | es_pairs=14, es_sigma=0.004, microbatch=70, weight_decay=0.03, reward_mode=procrustes_r2 |
| `rl_es_procrustes_r2_g2` | 42,43,44 | G2 base-10 rings | 4 | 18 | 1 | 180 | 0.0022 | es_pairs=14, es_sigma=0.004, microbatch=70, weight_decay=0.03, reward_mode=procrustes_r2 |
| `oracle_diff_geom_g1` | 42 | G1 month circle | 4 | 18 | 1 | 200 | 0.002 | – |
| `oracle_diff_geom_g12` | 42 | G1+G2 | 4 | 18 | 1 | 200 | 0.002 | – |
| `oracle_diff_geom_g2` | 42,43,44 | G2 base-10 rings | 4 | 18 | 1 | 200 | 0.002 | – |
| `baseline_task_ce_r1` | 42,43,44 | – (answer labels) | 4 | 18 | 1 | 200 | 0.002 | – |
| `baseline_task_ce_r8` | 42 | – (answer labels) | 4 | 18 | 8 | 200 | 0.002 | – |
| `ctl_b2_random_reward` | 42 | G2 base-10 rings | 4 | 18 | 1 | 180 | 0.0022 | es_pairs=14, es_sigma=0.004, microbatch=70, weight_decay=0.03, reward_mode=neg_geom_loss |
| `ctl_b2_randomplanes_g2` | 42 | G2 base-10 rings | 4 | 18 | 1 | 180 | 0.0022 | es_pairs=14, es_sigma=0.004, microbatch=70, weight_decay=0.03, reward_mode=neg_geom_loss |
| `ctl_b2_shuffled_g2` | 42,43,44 | G2 base-10 rings | 4 | 18 | 1 | 180 | 0.0022 | es_pairs=14, es_sigma=0.004, microbatch=70, weight_decay=0.03, reward_mode=neg_geom_loss |
| `ctl_b2_spanplanes_g2` | 42 | G2 base-10 rings | 4 | 18 | 1 | 180 | 0.0022 | es_pairs=14, es_sigma=0.004, microbatch=70, weight_decay=0.03, reward_mode=neg_geom_loss |
| `abl_answer_circle_b2` | 42 | ans_p12 | 4 | 18 | 1 | 180 | 0.0022 | es_pairs=14, es_sigma=0.004, microbatch=70, weight_decay=0.03, reward_mode=neg_geom_loss |
| `abl_b2_dynamic_frame_g2` | 42 | G2 base-10 rings | 4 | 18 | 1 | 180 | 0.0022 | es_pairs=14, es_sigma=0.004, microbatch=70, weight_decay=0.03, reward_mode=neg_geom_loss |
| `abl_b2_no_spread_g2` | 42 | G2 base-10 rings | 4 | 18 | 1 | 180 | 0.0022 | es_pairs=14, es_sigma=0.004, microbatch=70, weight_decay=0.03, reward_mode=neg_geom_loss |
| `sweep_b2_alpha_1p0_g2` | 42 | G2 base-10 rings | 4 | 18 | 1 | 180 | 0.0022 | es_pairs=14, es_sigma=0.004, microbatch=70, weight_decay=0.03, reward_mode=neg_geom_loss |
<!-- END:run_settings -->

</details>

---

## Repository layout

| Path | What it holds |
| :--- | :--- |
| `src/rl_neural_geometry/` | Package: `data.py` (prompts, splits, leakage guard), `model.py` (loading, 4-bit, hooks), `probes.py`, `geometry.py` (losses, rewards, Procrustes), `trainers/` (`rl_latent_grpo.py`, `rl_es.py`, `rl_token_rlfr.py`, `supervised.py`), `evaluate.py` (accuracy, bootstrap, McNemar, Holm), `diagnostics.py` (perplexity, reward hacking), `patching.py` (H6 causal subspace patching), `pipeline.py` (CLI phases including `patch`), `reporting.py` (scoreboards), `viz.py` and `summary_figures.py` (figures), `readme_blocks.py` (generated README blocks), `paper_artifacts.py` (LaTeX macros, tables, and paper figures), `dashboard.py`, `sync_hf.py` |
| `scripts/` | `run_suite.py` (training runner), `build_reports.py` (one-command reporting + paper artifacts) |
| `configs/` | `<model>_suite.jsonl`: every configured run per model |
| `tests/` | data and leakage tests, geometry maths on synthetic circles, RL maths (including the zero-advantage proof), README block tests, paper-artifact tests |
| `results/` | per-run outputs, scoreboards, probe and plane reports, screening, causal patching JSONs, `figures/` (per model, `summary/`, and `paper/`) |
| `docs/` | GitHub Pages explorer (`index.html`, `data/`), [methodology](docs/methodology.md), [glossary](docs/glossary.md) |
| `reports/` | [paper PDF](reports/paper.pdf), [paper LaTeX](reports/paper.tex), [executive summary](reports/summary.md), [literature review](reports/literature-review.md), [state-of-the-art review](reports/state-of-the-art-review.md), [preregistration](reports/preregistration.md), [planned runs](reports/planned-runs.md), [plan](reports/plan.md), [progress](reports/progress.md), [experiments](reports/experiments/experiments.md), [learnings](reports/experiments/learnings.md), [reviews](reports/reviews/) |

---

## Limitations and deviations from the preregistration

<!-- BEGIN:deviations -->
- **Models:** preregistered Qwen3.5-2B (primary) with Qwen3.5-0.8B and Qwen3-1.7B as cross-scale checks; evaluated so far: Qwen3.5-2B, Qwen3-4B, Llama-3.1-8B.
- **Quantisation:** preregistered unquantised bf16; Qwen3-4B, Llama-3.1-8B ran in 4-bit NF4 to fit an 8 GB GPU.
- **Untrained Llama-3.1-8B is below the published base on every band** ([Todd et al., 2026](https://arxiv.org/abs/2611.26832), Tables 1, 2 and 9; same prompt template, same 1,074 prompts, same restricted argmax over the 12 month tokens), ours vs. published: sums 2–96: 26.3% vs. 36.3%; sums 2–24: 59.0% vs. 79.0%; sums 25–48: 8.3% vs. 22.9%; sums 49–96: 23.3% vs. 27.4%. Ours ran in 4-bit NF4, theirs in bf16; quantisation is the most likely cause but was not tested. Every gain reported here is against our own matched base.
- **G2 probe corpus:** preregistered `a, b ∈ 1..199`; probes were fit with operand maximum 100.
- **Track B1 latent-action GRPO hyperparameters** (preregistered → used): `steps` 250 → 200; `kl_beta` 0.02 → 0.01.
- **Track B2 antithetic ES hyperparameters** (preregistered → used): `es_pairs` 16 → 12, 14; `es_sigma` 0.01 → 0.004; `steps` 300 → 120, 180.
- **Track A token-space RLFR (CISPO) hyperparameters** (preregistered → used): `group_size` 6 → 4; `steps` 120 → 60.
- **Negative controls run:** 6 configs / 12 runs (`ctl_a_format_only`, `ctl_a_shuffled`, `ctl_b2_random_reward`, `ctl_b2_randomplanes_g2`, `ctl_b2_shuffled_g2`, `ctl_b2_spanplanes_g2`).
- **Causal activation patching (H6):** executed on 5 Llama-3.1-8B donors at L18 (`baseline_task_ce_r1`, `ctl_b2_shuffled_g2`, `oracle_diff_geom_g2`, `rl_es_geom_g2`, `rl_es_procrustes_r2_g2`).
<!-- END:deviations -->

Further caveats:
- **Llama base without its chat template.** `Llama-3.1-8B` is a base model, prompted without a chat template. Its untrained chain-of-thought format rate on the training prompts is low (`base_cot_train_format_rate` in `results/planes/`), so direct-prompt Track B was evaluated on `Llama-3.1-8B` while verbal CoT Track A was evaluated on instruction-tuned `Qwen3-4B`.
- **Track A CoT control ambiguity (spurious elicitation).** On `Qwen3-4B`, `rlfr_token_cispo_g1` achieves low-variance three-seed gains over both `base_cot` and `ctl_a_format_only`, while `abl_a_live_student_probe` collapses from probe drift. However, `ctl_a_shuffled` shows extreme across-seed variance — severely degrading in-range accuracy while still improving far-OOD accuracy on two of three seeds via spurious CoT elicitation. Because `rlfr_token_cispo_g1` does not significantly beat `ctl_a_shuffled` on OOD `25`–`96` alone, our automated preregistration check strictly marks H2a **Not met** on the control clause.
- **H1 oracle-recovery threshold.** On `Llama-3.1-8B`, both `rl_es_procrustes_r2_g2` and `rl_es_geom_g2` decisively exceed the preregistered gain, Holm significance, three-seed, and four-of-four negative-control criteria, and seed `43` of Procrustes $R^2$ RL matches exact backprop — yet the three-seed mean falls just short of the preregistered `65%` oracle-recovery bar, so H1 is strictly graded **Not met** on that single clause while H5 is **Met**.
- **Single-seed causal patching and postponed Stage 5 sweeps.** H6 causal activation patching was executed on canonical seed `42` for five `Llama-3.1-8B` donors. Of the six planned Stage 5 `Llama-3.1-8B` sensitivity sweeps, `sweep_b2_alpha_1p0_g2` is complete; the remaining five sweeps (`alpha = 1.8`, `rank = 2`, `sigma = 0.002`, `sigma = 0.008`, `steps = 360`) are postponed for future compute (with the partial `sweep_b2_alpha_1p8_g2` checkpoint preserved in `RLNG_CACHE_DIR` and excluded from `results/`).

---

## To-do

- [x] Literature review, state-of-the-art review, preregistration, planned-run matrix
- [x] Core implementation, unit tests, live dashboard, zero-training screening of seven models
- [x] Main tracks, exact-backprop oracle, and answer-supervised baselines on `Qwen3.5-2B`, `Qwen3-4B`, and `Llama-3.1-8B`
- [x] Negative controls for every positive track (four matched `Llama-3.1-8B` B2 controls + two `Qwen3-4B` Track A controls)
- [x] Three-seed replications (`42`, `43`, `44`) on all headline configs (`Llama-3.1-8B` and `Qwen3-4B`)
- [x] Non-differentiable coordinate-free Procrustes $R^2$ RL (H5) and radius-clamping discovery (`sweep_b2_alpha_1p0_g2`)
- [x] Spread-removal (H4), dynamic-frame, live-student-probe, and answer-circle ablations
- [x] Causal subspace activation patching (H6) across five `Llama-3.1-8B` donors at `L18`
- [x] One-command reporting with data-generated README, figures, GIFs, poster, interactive explorer, and LaTeX paper macros/tables
- [x] Full scientific paper ([reports/paper.pdf](reports/paper.pdf)), [reports/summary.md](reports/summary.md), experiment/learning journals, and independent NeurIPS-style adversarial audit ([reports/reviews/final-neurips-review.md](reports/reviews/final-neurips-review.md))
- [ ] **Postponed Stage 5 `Llama-3.1-8B` sensitivity sweeps** (five remaining runs: `sweep_b2_alpha_1p8_g2`, `sweep_b2_rank_2_g2`, `sweep_b2_sigma_0p002_g2`, `sweep_b2_sigma_0p008_g2`, `sweep_b2_steps_360_g2` — resume anytime with the command below)
- [ ] Optional future extensions: full-precision `bf16` `Llama-3.1-8B` comparison on a larger GPU and multi-seed H6 causal patching

Resume the five postponed Stage 5 `Llama-3.1-8B` sweeps (resumes automatically from the saved `sweep_b2_alpha_1p8_g2` checkpoint in `RLNG_CACHE_DIR`):

```powershell
uv run --no-sync python scripts/run_suite.py --model meta-llama/Llama-3.1-8B --edit-layer 4 --supervise-layer 18 --b1-edit-layer 15 --prompt-mode raw --phases sweeps --seeds 42 --only sweep_b2_alpha_1p8_g2 sweep_b2_rank_2_g2 sweep_b2_sigma_0p002_g2 sweep_b2_sigma_0p008_g2 sweep_b2_steps_360_g2
```

**Configured but not yet run**, per model and family (from `configs/*_suite.jsonl` minus finished runs):

<!-- BEGIN:planned -->
| Model | base | main_b1 | main_b2 | main_a | baselines | controls | ablations | sweeps | total |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3.5-2B | · | · | 2 | 2 | 2 | 8 | 9 | 8 | **31** |
| Qwen3-4B | · | 3 | 4 | · | 5 | 10 | 7 | 14 | **43** |
| Llama-3.1-8B | 1 | · | · | 2 | 1 | 8 | 6 | 13 | **31** |

<details><summary>Config IDs not yet run</summary>

- **Qwen3.5-2B:** `rl_es_geom_g2`, `rl_es_procrustes_r2`, `rlfr_token_cispo_g1`, `rlfr_token_cispo_g12`, `baseline_task_ce_r8`, `baseline_rlvr_cot`, `ctl_a_format_only`, `ctl_a_shuffled`, `ctl_b1_random_reward`, `ctl_b1_randomplanes`, `ctl_b1_shuffled`, `ctl_b1_spanplanes`, `ctl_b2_randomplanes`, `ctl_b2_shuffled`, `abl_oracle_editL15`, `abl_a_live_student_probe`, `abl_answer_circle_b1`, `abl_answer_circle_b2`, `abl_b1_no_spread`, `abl_b2_dynamic_frame`, `abl_b2_editL15`, `abl_b2_no_spread`, `abl_b2_supL15`, `sweep_b1_kl_0p0`, `sweep_b1_kl_0p005`, `sweep_b1_kl_0p05`, `sweep_b2_alpha_1p0`, `sweep_b2_alpha_1p25`, `sweep_b2_alpha_1p8`, `sweep_b2_rank_2`, `sweep_b2_rank_4`
- **Qwen3-4B:** `rl_latent_grpo_g1`, `rl_latent_grpo_g12`, `rl_latent_grpo_g2`, `rl_es_geom_g12`, `rl_es_geom_g2`, `rl_es_procrustes_r2`, `rl_es_procrustes_r2_g2`, `oracle_diff_geom_g1`, `oracle_diff_geom_g12`, `oracle_diff_geom_g2`, `baseline_task_ce_r1`, `baseline_task_ce_r8`, `ctl_b1_random_reward`, `ctl_b1_randomplanes`, `ctl_b1_shuffled`, `ctl_b1_spanplanes`, `ctl_b2_random_reward`, `ctl_b2_randomplanes`, `ctl_b2_randomplanes_g2`, `ctl_b2_shuffled`, `ctl_b2_shuffled_g2`, `ctl_b2_spanplanes_g2`, `abl_answer_circle_b1`, `abl_answer_circle_b2`, `abl_b1_no_spread`, `abl_b2_dynamic_frame`, `abl_b2_dynamic_frame_g2`, `abl_b2_no_spread`, `abl_b2_no_spread_g2`, `sweep_b1_kl_0p0`, `sweep_b1_kl_0p005`, `sweep_b1_kl_0p05`, `sweep_b2_alpha_1p0`, `sweep_b2_alpha_1p0_g2`, `sweep_b2_alpha_1p25`, `sweep_b2_alpha_1p8`, `sweep_b2_alpha_1p8_g2`, `sweep_b2_rank_2`, `sweep_b2_rank_2_g2`, `sweep_b2_rank_4`, `sweep_b2_sigma_0p002_g2`, `sweep_b2_sigma_0p008_g2`, `sweep_b2_steps_360_g2`
- **Llama-3.1-8B:** `base_cot`, `rlfr_token_cispo_g1`, `rlfr_token_cispo_g12`, `baseline_rlvr_cot`, `ctl_a_format_only`, `ctl_a_shuffled`, `ctl_b1_random_reward`, `ctl_b1_randomplanes`, `ctl_b1_shuffled`, `ctl_b1_spanplanes`, `ctl_b2_randomplanes`, `ctl_b2_shuffled`, `abl_a_answer_circle_g1`, `abl_a_live_student_probe`, `abl_answer_circle_b1`, `abl_b1_no_spread`, `abl_b2_dynamic_frame`, `abl_b2_no_spread`, `sweep_b1_kl_0p0`, `sweep_b1_kl_0p005`, `sweep_b1_kl_0p05`, `sweep_b2_alpha_1p0`, `sweep_b2_alpha_1p25`, `sweep_b2_alpha_1p8`, `sweep_b2_alpha_1p8_g2`, `sweep_b2_rank_2`, `sweep_b2_rank_2_g2`, `sweep_b2_rank_4`, `sweep_b2_sigma_0p002_g2`, `sweep_b2_sigma_0p008_g2`, `sweep_b2_steps_360_g2`

</details>
<!-- END:planned -->

---

## References

1. Goodfire. *The World Inside Neural Networks.* https://www.goodfire.com/research/the-world-inside-neural-networks
2. Engels, J., Michaud, E. J., Liao, I., Gurnee, W., & Tegmark, M. (2024). *Not All Language Model Features Are One-Dimensionally Linear.* ICLR 2025. [arXiv:2405.14860](https://arxiv.org/abs/2405.14860) · [code](https://github.com/JoshEngels/MultiDimensionalFeatures)
3. Todd, E., Haklay, T., Prakash, N., et al. (2026). *Neural Geometry as a Learning Signal.* [arXiv:2611.26832](https://arxiv.org/abs/2611.26832) · [code](https://github.com/goodfire-ai/geometric-supervision)
4. Prasad, A. V., Watts, C., Merullo, J., et al. (2026). *Features as Rewards: Scalable Supervision for Open-Ended Tasks via Interpretability.* [arXiv:2602.10067](https://arxiv.org/abs/2602.10067)
5. Feucht, S., Haklay, T., Bhalla, U., et al. (2026). *Arithmetic in the Wild: Llama uses Base-10 Addition to Reason About Cyclic Concepts.* [arXiv:2605.01148](https://arxiv.org/abs/2605.01148)
6. Kantamneni, S., & Tegmark, M. (2025). *Language Models Use Trigonometry to Do Addition.* [arXiv:2502.00873](https://arxiv.org/abs/2502.00873)
7. Shao, Z., Wang, P., Zhu, Q., et al. (2024). *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models* (introduces GRPO). [arXiv:2402.03300](https://arxiv.org/abs/2402.03300)
8. MiniMax (2025). *MiniMax-M1: Scaling Test-Time Compute Efficiently with Lightning Attention* (introduces CISPO). [arXiv:2506.13585](https://arxiv.org/abs/2506.13585)
9. Hu, E. J., Shen, Y., Wallis, P., et al. (2021). *LoRA: Low-Rank Adaptation of Large Language Models.* [arXiv:2106.09685](https://arxiv.org/abs/2106.09685)
10. Salimans, T., Ho, J., Chen, X., et al. (2017). *Evolution Strategies as a Scalable Alternative to Reinforcement Learning.* [arXiv:1703.03864](https://arxiv.org/abs/1703.03864)
11. Sehnke, F., Osendorfer, C., Rückstieß, T., et al. (2010). *Parameter-exploring policy gradients.* Neural Networks. [doi:10.1016/j.neunet.2009.12.004](https://doi.org/10.1016/j.neunet.2009.12.004)
12. Qiu, X., et al. (2025). *Evolution Strategies at Scale: LLM Fine-Tuning Beyond Reinforcement Learning.* [arXiv:2509.24372](https://arxiv.org/abs/2509.24372)
13. Hoy, W., Wang, B., Pan, X., et al. (2026). *Matching Accuracy, Different Geometry: Evolution Strategies vs GRPO in LLM Post-Training.* [arXiv:2604.01499](https://arxiv.org/abs/2604.01499)
14. Khatri, D., Madaan, L., et al. (2025). *The Art of Scaling Reinforcement Learning Compute for LLMs (ScaleRL).* [arXiv:2510.13786](https://arxiv.org/abs/2510.13786)
15. Schulman, J. (2020). *Approximating KL Divergence* (k1/k2/k3 estimators). http://joschu.net/blog/kl-approx.html
16. Schönemann, P. H. (1966). *A generalized solution of the orthogonal Procrustes problem.* Psychometrika. [doi:10.1007/BF02289451](https://doi.org/10.1007/BF02289451)
17. Meng, K., Bau, D., Andonian, A., & Belinkov, Y. (2022). *Locating and Editing Factual Associations in GPT.* [arXiv:2202.05262](https://arxiv.org/abs/2202.05262)
18. Heimersheim, S., & Nanda, N. (2024). *How to use and interpret activation patching.* [arXiv:2404.15255](https://arxiv.org/abs/2404.15255)
19. Dettmers, T., Pagnoni, A., Holtzman, A., & Zettlemoyer, L. (2023). *QLoRA: Efficient Finetuning of Quantized LLMs* (NF4). [arXiv:2305.14314](https://arxiv.org/abs/2305.14314)
20. McNemar, Q. (1947). *Note on the sampling error of the difference between correlated proportions or percentages.* Psychometrika. [doi:10.1007/BF02295996](https://doi.org/10.1007/BF02295996)
21. Holm, S. (1979). *A Simple Sequentially Rejective Multiple Test Procedure.* Scandinavian Journal of Statistics. [JSTOR 4615733](https://www.jstor.org/stable/4615733)
22. Efron, B., & Tibshirani, R. J. (1993). *An Introduction to the Bootstrap.* Chapman & Hall/CRC. [doi:10.1201/9780429246593](https://doi.org/10.1201/9780429246593)
23. Merity, S., Xiong, C., Bradbury, J., & Socher, R. (2016). *Pointer Sentinel Mixture Models* (WikiText). [arXiv:1609.07843](https://arxiv.org/abs/1609.07843)
24. Grattafiori, A., Dubey, A., Jauhri, A., et al. (2024). *The Llama 3 Herd of Models.* [arXiv:2407.21783](https://arxiv.org/abs/2407.21783)
25. Yang, A., Li, A., Yang, B., et al. (2025). *Qwen3 Technical Report.* [arXiv:2505.09388](https://arxiv.org/abs/2505.09388)
26. Qwen Team (2026). *Qwen-Scope: Turning Sparse Features into Development Tools for Large Language Models.* [arXiv:2605.11887](https://arxiv.org/abs/2605.11887)
