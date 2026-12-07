# Experiments Summary Log — RL from Neural Geometry

**Last Updated:** 2026-12-07 14:10 CET  
**Models Evaluated:**
1. **`Qwen/Qwen3.5-2B`** (`bfloat16`, `3.76 GB` VRAM, 24 layers: 18 `linear_attention` Gated DeltaNet + 6 `full_attention` at `3, 7, 11, 15, 19, 23`, `d=2048`) — Hybrid sub-threshold diagnostic & mechanistic readout-circuit threshold study (`supervise_layer=16`, early `L4` vs late `L15`).
2. **`Qwen/Qwen3-4B`** (4-bit NF4 `bf16` compute, `2.68 GB` VRAM, 36-layer pure Transformer, `d=2560`) — Primary **Track A (Token-Space Geometric RLFR)** backbone (`base_cot 25–96 = 42.0%`, `2–24 = 80.5%`, `supervise_layer=25`).
3. **Screening + Direct-RL Candidates:** `Qwen/Qwen3.5-0.8B`, `Qwen/Qwen3-1.7B`, `Qwen/Qwen3-8B` (`Direct 2–24 = 60.0%`, `CoT 25–96 = 70.0%`), `Qwen/Qwen2.5-7B-Instruct` (currently screening), and `meta-llama/Llama-3.1-8B` (HF download access verified — exact Todd et al. `34.4% -> 67.6%` benchmark backbone for Direct Track B1/B2 RL!).

---

## 1. Key Terms (Layman & Expert Explanations)

- **Residual Stream (`resid`):**
  - *Layman:* The main "conveyor belt" of numbers passing through the AI from the first layer to the last, where each layer reads from and writes onto the belt.
  - *Expert:* The post-block additive hidden state $h_\ell \in \mathbb{R}^{d}$ after attention/DeltaNet and MLP residual additions.
- **Circular-Loop Geometry (`G1` Period-12 Month Loop & `G2` Base-10 Fourier Rings):**
  - *Layman:* Inside the AI, the 12 months arrange themselves like numbers on a clock face (January -> February -> ... -> December -> January), and numbers form base-10/base-20 circular rings. We measure how closely the AI's internal states match these clean circles and reward the AI for sharpening them—without ever showing the answer!
  - *Expert:* Affine 2D projections $p_i = W h_i + b \in \mathbb{R}^2$ fit strictly on disjoint probe corpora (`G1`: 360 neutral non-arithmetic calendar sentences, Engels et al. `arXiv:2405.14860`; `G2`: 10,000 plain `"a+b="` addition prompts for periods $T \in \{2,5,10,12,20\}$, Todd et al. `arXiv:2611.26832`). Idealized ring targets place class $v$ at angle $2\pi (v \bmod T)/T$ aligned via orthogonal Procrustes $Q_0$ frozen on base `2–24` activations.
- **Output-Free Supervision (`uses_output_labels = False`):**
  - *Layman:* During training, the AI is NEVER told the answer month. Its reward depends only on how cleanly it represents the *question's* starting month and offset number.
  - *Expert:* Rewards are strict functions of `(input-month, offset)` carriers only; `sum` / `answer_index` is blocked by an automated `PermissionError` guard unless explicitly flagged `uses_output_labels = True` in clearly isolated reference baselines/ablations.
- **Emergent Unsupervised Sum Rings (`sum__p2`, `sum__p10`):**
  - *Layman:* Even though we NEVER reward the AI for representing the *answer* (`input + offset`), sharpening the input circles at an early layer causes the downstream frozen layers to automatically produce cleaner circular representations of the *sum*!
  - *Expert:* Measuring held-out OOD `25–96` Procrustes $R^2$ on the completely unsupervised `sum__p2` and `sum__p10` probe planes tests whether operand-only geometry supervision cascades through downstream frozen blocks into arithmetic sum computation.
- **Procrustes $R^2$ (`ring_r2`):**
  - *Layman:* A 0-to-1 score measuring how closely the AI's internal points form a regular clock-face circle, ignoring shifts, rotations, or overall zooming.
  - *Expert:* Variance explained $1 - \|\hat{M}_{\text{ideal}} - M\|_F^2 / \|M - \bar{M}\|_F^2$ after optimal similarity transform (translation, isotropic scale, orthogonal $2\times 2$ rotation/reflection).

---

## 2. Completed Runs Scoreboard (All Metrics Verified from `results/scoreboard.json`)

| Model | Run ID | Track / Stage | Output Labels? | Edit -> Sup | `2–24` | `25–48` | `49–96` | **`25–96` OOD (95% CI)** | McNemar $p$ | OOD `im__p12` $R^2$ | OOD `sum__p10` / `p2` $R^2$ | WikiText-2 PPL |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen3.5-2B` | `base_direct` | Base Direct | No | — | `37.6%` | `11.1%` | `9.5%` | **`10.1%`** (`8.1–12.2%`) | — | `0.508` | `0.027 / 0.231` | `23.68` |
| `Qwen3.5-2B` | `base_cot` | Base CoT | No | — | `29.5%` | `9.4%` | `9.2%` | **`9.3%`** (`7.4–11.2%`) | — | `0.057` | — | `23.68` |
| `Qwen3.5-2B` | `rl_latent_grpo_g12` (s42) | Track B1 RL | **No** | `L15->L16` | `34.8%` | `9.0%` | `7.3%` | **`7.9%`** (`6.1–9.7%`) | `0.0248` | `0.622` | `0.007 / 0.058` | `23.68` |
| `Qwen3.5-2B` | `rl_latent_grpo_g2` (s42) | Track B1 RL | **No** | `L15->L16` | `37.1%` | `9.7%` | `10.6%` | **`10.3%`** (`8.3–12.4%`) | `0.8776` | `0.601` | `0.025 / 0.111` | `23.68` |
| `Qwen3.5-2B` | `rl_latent_grpo_g1` (s42) | Track B1 RL | **No** | `L15->L16` | `37.6%` | `9.7%` | `9.4%` | **`9.5%`** (`7.6–11.5%`) | `0.6089` | **`0.795`** | `0.006 / 0.151` | `23.68` |
| `Qwen3.5-2B` | `rl_es_geom_g12` (s42) | Track B2 ES RL | **No** | `L4->L16` | `37.6%` | `9.7%` | `10.6%` | **`10.3%`** (`8.3–12.4%`) | `0.8939` | `0.447` | **`0.053 / 0.321`** | `23.84` |
| `Qwen3.5-2B` | `oracle_diff_geom_g12` (s42) | Diff Oracle | **No** | `L4->L16` | `31.4%` | `8.7%` | **`13.0%`** | **`11.6%`** (`9.5–13.8%`) | `0.2631` | **`0.817`** | **`0.079 / 0.463`** | `23.69` |
| `Qwen3.5-2B` | `oracle_diff_geom_g2` (s42) | Diff Oracle | **No** | `L4->L16` | `28.6%` | `7.6%` | `11.5%` | **`10.2%`** (`8.2–12.2%`) | `1.0000` | `0.131` | **`0.157 / 0.650`** | `23.69` |
| `Qwen3.5-2B` | `oracle_diff_geom_g1` (s42) | Diff Oracle | **No** | `L4->L16` | `38.6%` | `8.0%` | `8.5%` | **`8.3%`** (`6.6–10.3%`) | `0.1053` | **`0.948`** | `0.020 / 0.210` | `23.71` |
| `Qwen3.5-2B` | `baseline_task_ce_r1` (s42) | Task CE Base | **YES** | `L4` | `100.0%` | `23.3%` | `10.6%` | **`14.8%`** (`12.5–17.2%`) | `0.0023` | `0.361` | `0.001 / 0.119` | `23.78` |
| `Qwen3-4B` | `base_direct` | Base Direct | No | — | `35.7%` | `11.5%` | `12.2%` | **`11.9%`** (`9.8–14.1%`) | — | `0.124` | `0.009 / 0.005` | `36.93` |
| `Qwen3-4B` | `base_cot` | Base CoT | No | — | `80.5%` | `37.5%` | `44.3%` | **`42.0%`** (`38.8–45.4%`) | — | `0.001` (CoT) | `0.001 / 0.011` | `36.93` |

---

## 3. Zero-Training Cross-Model Screening Summary (`results/screening/model_screening.json`)

| Model | Quant / VRAM | Layers / Arch | Direct `2–24` | Direct `25–96` | CoT `2–24` (80-sub) | CoT `25–96` (80-sub) | CoT Format | Peak Task `p12` Layer ($R^2$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen/Qwen3.5-0.8B` | bf16 / 1.54 GB | 24L Hybrid | `11.9%` | `8.8%` | `22.5%` | `2.5%` | `83.8%` | `L19` (`0.928`, cliff `L15=0.731`) |
| `Qwen/Qwen3-1.7B` | bf16 / 3.45 GB | 28L Pure | `34.8%` | `13.5%` | `57.5%` | `17.5%` | `0.0%`* | `L0` (`0.734`), `L19` (`0.322`) |
| `Qwen/Qwen3.5-2B` | bf16 / 3.76 GB | 24L Hybrid | `37.6%` | `10.1%` | `35.0%` | `10.0%` | `98.8%` | `L15` (`0.807`, cliff from `L14=0.144`) |
| `Qwen/Qwen3-4B` | 4-bit / 2.68 GB | 36L Pure | `35.7%` | `11.9%` | **`72.5%`** | **`32.5%`** (`42.0%` full) | `92.5%` | `L33` (`0.429`), `L25` (`0.345`) |
| `Qwen/Qwen3-8B` | 4-bit / 6.09 GB | 36L Pure | **`60.0%`** | `13.5%` | **`85.0%`** | **`70.0%`** | `98.8%` | `L35` (`0.189`), `L25` (`0.176`) |
| `Qwen/Qwen2.5-7B-Instruct` | 4-bit | 28L Pure | *Screening* | *Screening* | *Screening* | *Screening* | *Screening* | *Screening* |

*\*`Qwen3-1.7B` emitted literal angle brackets (`Answer: <September>`); regex updated in `data.py`.*

---

## 4. Subfolder Index
- [stage1a_track_b1/experiment.md](stage1a_track_b1/experiment.md) & [stage1a_track_b1/learnings.md](stage1a_track_b1/learnings.md) — Track B1 Latent-Action GRPO (`L15 -> L16`, seed 42) + Layer-15 routing cliff & 8.3× operand-slot binding discoveries.
- [stage1b_track_b2_and_oracle/experiment.md](stage1b_track_b2_and_oracle/experiment.md) & [stage1b_track_b2_and_oracle/learnings.md](stage1b_track_b2_and_oracle/learnings.md) — Track B2 Antithetic ES (`L4 -> L16`), Differentiable Geometry Oracle (`g12, g2, g1`), Task CE (`r=1`), emergent unsupervised sum-ring amplification, and the mechanistic readout-circuit threshold discovery.
