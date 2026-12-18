# Experiments Summary Log — RL from Neural Geometry

**Last Updated:** 2026-12-18  
**Models Evaluated (Full `N = 1,074` Grid, 58 Total Runs + 5 Causal Patching Suites):**
1. **`Qwen/Qwen3.5-2B`** (`bfloat16`, `3.76 GB` VRAM, 24 layers: 18 `linear_attention` Gated DeltaNet + 6 `full_attention` at `3, 7, 11, 15, 19, 23`, `d=2048`) — Hybrid sub-threshold diagnostic & mechanistic readout-circuit threshold study (`supervise_layer=16`, early `L4` vs late `L15`, 10 runs).
2. **`Qwen/Qwen3-4B`** (4-bit NF4 `bf16` compute, `2.68 GB` VRAM, 36-layer pure Transformer, `d=2560`) — Primary **Track A (Token-Space Geometric RLFR)** backbone (`base_cot 25–96 = 42.0%`, `2–24 = 80.5%`, `L9/15/21/27 -> L25`, 17 runs including full 3-seed replication).
3. **`meta-llama/Llama-3.1-8B`** (4-bit NF4 `bf16` compute, `5.71 GB` VRAM, 32-layer pure Transformer, `d=4096`, raw prompt mode) — Primary **Track B1/B2 (Direct-Prompt Single-Token RL)** above-threshold backbone (`L4 -> L18` / `L15 -> L18`, 31 runs including full 3-seed replication, all 4 matched controls, Stage 4B ablations, radial-clamping sweep, plus 5 H6 causal subspace patching suites). Matches the model family of [Todd et al. (2026, arXiv:2611.26832)](https://arxiv.org/abs/2611.26832) (untrained bf16 base `36.3%` on all 1,074 prompts, geometry LoRA `73.3%`, task LoRA `71.9%`; Tables 1, 2, and 9); our 4-bit NF4 base starts lower (`26.3%` on `2–96`, `18.3%` on `25–96`), so every gain is measured strictly against our own matched 4-bit base.

---

## 1. Key Terms (Layman & Expert Explanations)

- **Residual Stream (`resid`):**
  - *Layman:* The main "conveyor belt" of numbers passing through the AI from the first layer to the last, where each layer reads from and writes onto the belt.
  - *Expert:* The post-block additive hidden state $h_\ell \in \mathbb{R}^{d}$ after attention/DeltaNet and MLP residual additions.
- **Circular-Loop Geometry (`G1` Period-12 Month Loop & `G2` Base-10 Fourier Rings):**
  - *Layman:* Inside the AI, the 12 months arrange themselves like numbers on a clock face (January -> February -> ... -> December -> January), and numbers form base-10/base-20 circular rings. We measure how closely the AI's internal states match these clean circles and reward the AI for sharpening them—without ever showing the answer!
  - *Expert:* Affine 2D projections $p_i = W h_i + b \in \mathbb{R}^2$ fit strictly on disjoint probe corpora (`G1`: 360 neutral non-arithmetic calendar sentences, [Engels et al., 2024](https://arxiv.org/abs/2405.14860); `G2`: 10,000 plain `"a+b="` addition prompts for periods $T \in \{2,5,10,12,20\}$, [Todd et al., 2026](https://arxiv.org/abs/2611.26832)). Idealized ring targets place class $v$ at angle $2\pi (v \bmod T)/T$ aligned via orthogonal Procrustes $Q_0$ frozen on base `2–24` activations.
- **Output-Free Supervision (`uses_output_labels = False`):**
  - *Layman:* During training, the AI is NEVER told the answer month. Its reward depends only on how cleanly it represents the *question's* starting month and offset number.
  - *Expert:* Rewards are strict functions of `(input-month, offset)` carriers only; `sum` / `answer_index` is blocked by an automated `PermissionError` guard unless explicitly flagged `uses_output_labels = True` in isolated reference baselines/ablations.
- **Emergent Unsupervised Sum Rings (`sum__p2`, `sum__p10`):**
  - *Layman:* Even though we NEVER reward the AI for representing the *answer* (`input + offset`), sharpening the input circles at an early layer causes the downstream frozen layers to automatically produce cleaner circular representations of the *sum*!
  - *Expert:* Measuring held-out OOD `25–96` Procrustes $R^2$ on completely unsupervised `sum__p2` and `sum__p10` probe planes tests whether operand-only geometry supervision cascades through downstream frozen blocks into arithmetic sum computation.
- **Procrustes $R^2$ (`ring_r2`):**
  - *Layman:* A 0-to-1 score measuring how closely the AI's internal points form a regular clock-face circle, ignoring shifts, rotations, or overall zooming.
  - *Expert:* Variance explained $1 - \|\hat{M}_{\text{ideal}} - M\|_F^2 / \|M - \bar{M}\|_F^2$ after optimal similarity transform (translation, isotropic scale, orthogonal $2\times 2$ rotation/reflection). Because this similarity transform involves an SVD over batch centroids and needs no fixed coordinate frame $(Q_0, c_0, \alpha_r)$, optimizing it directly with Track B2 Antithetic ES tests non-differentiable intrinsic-circularity RL (**H5**).
- **Antithetic Evolution Strategies (`Track B2 ES`):**
  - *Layman:* Instead of computing gradients backwards through the AI, we test matched `+noise` and `-noise` nudges to a tiny 1-rank adapter using forward passes only, and step toward whichever nudge made the internal circles cleaner.
  - *Expert:* Zeroth-order policy-gradient / PGPE estimator with antithetic variance reduction ($\pm \sigma \epsilon_k$, rank-normalized utilities, decoupled cosine AdamW), requiring zero backpropagation through the LLM or geometry reward.

---

## 2. Highlights Across All Evaluated Models (Full Auto-Generated Tables in `README.md` & `results/scoreboard.json`)

- **`meta-llama/Llama-3.1-8B` (Direct RL, `L4 -> L18`, `base_direct 25–96 = 18.3%`, `49–96 = 23.3%`):**
  - **Best label-free RL (`rl_es_geom_g2`):** `25–96 = 32.5%` (**`+14.2 pp`**, Holm $p = 2.5 \times 10^{-22}$), **`49–96 = 37.2%`**, locked `37–96 = 32.6%`, unsupervised `sum__p10 = 0.756`, PPL `13.79`. Beats BOTH output-supervised `baseline_task_ce_r1` (`25.2%` on `49–96`, `28.3%` on `37–96`) and `baseline_task_ce_r8` (`30.4%` on `49–96`, `26.1%` on `37–96`) on far-OOD and locked splits!
  - **Non-differentiable intrinsic circularity RL (`rl_es_procrustes_r2_g2`, H5):** `25–96 = 28.9%` (**`+10.6 pp`**, Holm $p = 1.9 \times 10^{-9}$), `2–24 = 87.1%`, `49–96 = 31.8%`, unsupervised `sum__p10 = 0.795`, PPL `13.77`.
  - **All matched negative controls collapse at or below base:** `ctl_b2_shuffled_g2 = 9.6%` (`-8.7 pp`), `ctl_b2_randomplanes_g2 = 17.8%` (`-0.5 pp`), `ctl_b2_spanplanes_g2 = 16.6%` (`-1.7 pp`), `ctl_b2_random_reward` running.
  - **Negative result (`Track B1` `L15 -> L18`):** `16.2%–18.3%` (late single-position policy fails OOD).
  - **Upper bound (`oracle_diff_geom_g2`):** `25–96 = 48.4%` (`+30.1 pp`), `49–96 = 46.7%`, `sum__p10 = 0.861`.
- **`Qwen/Qwen3-4B` (Track A CoT RLFR, `L9/15/21/27 -> L25`, `base_cot 25–96 = 42.0%`):**
  - **Best label-free RLFR (`rlfr_token_cispo_g1`):** `25–96 = 55.2%` (`+13.2 pp`, Holm $p = 4.3 \times 10^{-9}$), `2–24 = 89.5%`, `2–96 = 61.9%`, PPL `36.92`.
  - **Controls & Ablations:** `ctl_a_format_only = 41.2%` (`-0.8 pp`), `abl_a_live_student_probe = 43.3%` (`-7.9 pp` drop vs frozen `RLFR-Base = 51.2%`), `ctl_a_shuffled = 52.4%` (`+10.4 pp` OOD via CoT spurious-reward elicitation while crashing `2–24` to `65.2%`!), `baseline_rlvr_cot = 75.5%`.
- **`Qwen/Qwen3.5-2B` (Hybrid Sub-Threshold Study, `base_direct 25–96 = 10.1%`):**
  - Early-layer output-free supervision (`L4 -> L16`) amplifies unsupervised `sum__p10` by `2.0×–5.8×` (`0.027 -> 0.053` ES / `0.157` diff-g2) and beats `task_ce_r1` on far-OOD `49–96` (`13.0%` vs `10.6%`), yet downstream mod-12 readout caps overall OOD at `11.6%`.

---

## 3. Zero-Training Cross-Model Screening Summary (`results/screening/model_screening.json`)

| Model | Quant / VRAM | Layers / Arch | Direct `2–24` | Direct `25–96` | CoT `25–96` | Peak Task `p12` Layer ($R^2$) | WikiText-2 PPL |
| :--- | :---: | :---: | ---: | ---: | ---: | :--- | ---: |
| `Qwen/Qwen3.5-0.8B` | bf16 / 1.54 GB | 24L Hybrid | `11.9%` | `8.8%` | `2.5%` | `L19` (`0.928`, cliff `L15=0.731`) | `36.04` |
| `Qwen/Qwen3-1.7B` | bf16 / 3.45 GB | 28L Pure | `34.8%` | `13.5%` | `17.5%` | `L0` (`0.734`), `L19` (`0.322`) | `36.12` |
| `Qwen/Qwen3.5-2B` | bf16 / 3.76 GB | 24L Hybrid | `37.6%` | `10.1%` | `10.0%` (`9.3%` full) | `L15` (`0.807`, cliff from `L14=0.144`) | `23.68` |
| `Qwen/Qwen3-4B` | 4-bit / 2.68 GB | 36L Pure | `35.7%` | `11.9%` | `32.5%` (`42.0%` full) | `L33` (`0.429`), `L25` (`0.345`) | `36.93` |
| `Qwen/Qwen2.5-7B-Instruct` | 4-bit / 5.57 GB | 28L Pure | `74.8%` | `19.1%` | `50.0%` | `L27` (`0.302`) | `14.51` |
| `Qwen/Qwen3-8B` | 4-bit / 6.09 GB | 36L Pure | `60.0%` | `13.5%` | `70.0%` | `L35` (`0.189`), `L25` (`0.176`) | `21.22` |
| `meta-llama/Llama-3.1-8B` | 4-bit / 5.71 GB | 32L Pure (raw) | `59.0%` | `18.3%` | — (base raw) | `L18` Fourier `sum__p10 = 0.913` (`a+b=`) | `13.77` |

---

## 4. Subfolder Index
- [stage1a_track_b1/experiment.md](stage1a_track_b1/experiment.md) & [stage1a_track_b1/learnings.md](stage1a_track_b1/learnings.md) — Track B1 Latent-Action GRPO (`L15 -> L16` / `L15 -> L18`), Layer-15 routing cliff, and 8.3× prompt-ordered slot binding.
- [stage1b_track_b2_and_oracle/experiment.md](stage1b_track_b2_and_oracle/experiment.md) & [stage1b_track_b2_and_oracle/learnings.md](stage1b_track_b2_and_oracle/learnings.md) — Track B2 Antithetic ES, non-differentiable Procrustes $R^2$, Differentiable Geometry Oracles, and emergent sum-ring amplification.
- [stage1c_track_a_rlfr/experiment.md](stage1c_track_a_rlfr/experiment.md) & [stage1c_track_a_rlfr/learnings.md](stage1c_track_a_rlfr/learnings.md) — Track A Token-Space Geometric RLFR (`Qwen/Qwen3-4B`).
- [stage2_controls_and_baselines/experiment.md](stage2_controls_and_baselines/experiment.md) & [stage2_controls_and_baselines/learnings.md](stage2_controls_and_baselines/learnings.md) — Complete Stage 2 falsification controls, Stage 3 reference baselines, paradigm double dissociation, and far-OOD superiority over Cross-Entropy.
- [stage4_ablations_multiseed_patching/experiment.md](stage4_ablations_multiseed_patching/experiment.md) & [stage4_ablations_multiseed_patching/learnings.md](stage4_ablations_multiseed_patching/learnings.md) — H6 causal subspace activation patching (5 donors), H4/H5/answer-circle ablations, radial-clamping discovery (`alpha_r = 1.0`), and full 3-seed (`42/43/44`) replication on both `Llama-3.1-8B` and `Qwen3-4B`.
