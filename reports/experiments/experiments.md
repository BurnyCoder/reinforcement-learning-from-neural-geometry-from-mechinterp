# Experiments Summary Log — RL from Neural Geometry

**Last Updated:** 2026-12-07  
**Primary Model:** `Qwen/Qwen3.5-2B` (`bfloat16`, 24 layers: 18 `linear_attention` Gated DeltaNet + 6 `full_attention` at indices `3, 7, 11, 15, 19, 23`, `hidden_size = 2048`, `3.76 GB` VRAM)  
**Locked Geometry Placement (Zero-Training):** `supervise_layer = 16`, LoRA `edit_layer = 4` (early, all-position; with `L15` ablation), Track B1 `b1_edit_layer = 15` (post-routing residual stream).

---

## 1. Key Terms (Layman & Expert Explanations)

- **Residual Stream (`resid`):**
  - *Layman:* The main "conveyor belt" of numbers passing through the AI from layer 0 to layer 23, where each layer reads from and writes onto the belt.
  - *Expert:* The post-block additive hidden representation $h_\ell \in \mathbb{R}^{d}$ ($d=2048$ on `Qwen3.5-2B`) after attention/DeltaNet + MLP residual additions.
- **Circular-Loop Geometry (`G1` Period-12 Month Loop & `G2` Fourier Rings):**
  - *Layman:* Inside the AI, the 12 months arrange themselves like numbers on a clock face (January -> February -> ... -> December -> January). We measure how closely the AI's internal month positions match a clean, evenly spaced circle, and reward the AI for making that circle cleaner—without ever telling it the right answer!
  - *Expert:* Affine 2D projections $p_i = W h_i + b \in \mathbb{R}^2$ fit strictly on disjoint probe corpora (`G1`: 360 neutral non-arithmetic calendar sentences; `G2`: 10,000 plain `"a+b="` addition prompts, periods $T \in \{2, 5, 10, 12, 20\}$). Idealized ring targets place class $v$ at angle $2\pi (v \bmod T)/T$ aligned via orthogonal Procrustes $Q_0$ frozen on base `2–24` activations.
- **Output-Free Supervision (`uses_output_labels = False`):**
  - *Layman:* During training, the AI is NEVER shown the answer month. Its reward depends only on how cleanly it represents the *question's* starting month and offset number.
  - *Expert:* Rewards are strict functions of `(input-month, offset)` carriers only; `sum` / `answer_index` is blocked by an automated `PermissionError` guard unless explicitly flagged `uses_output_labels = True` in clearly isolated baselines/ablations.
- **Procrustes $R^2$ (`ring_r2`):**
  - *Layman:* A 0-to-1 score measuring how closely the AI's internal month points form a true regular clock-face circle, ignoring shifts, rotations, or overall zooming.
  - *Expert:* Variance explained $1 - \|\hat{M}_{\text{ideal}} - M\|_F^2 / \|M - \bar{M}\|_F^2$ after optimal similarity alignment (translation, isotropic scale, orthogonal $2\times 2$ rotation/reflection) of class centroids $M$ to the unit $T$-gon.
- **Spread Regularization ($\lambda = 0.3, \tau = 1.25$):**
  - *Layman:* Prevents the AI from "cheating" by collapsing every prompt of the same month into one rigid dot (which erases other useful information like the offset).
  - *Expert:* Implements Todd et al. (`arXiv:2611.26832`, App. A.3.1 Eq. 13) excess-spread penalty $\lambda \cdot \text{ReLU}(\sigma / \sigma_0 - \tau)^2$ to prevent within-class variance collapse.

---

## 2. Completed Runs Scoreboard (`Qwen/Qwen3.5-2B`, All Metrics Verified from `results/`)

| Run ID | Stage / Track | Output Labels? | Edit -> Sup Layer | `2–24` Acc (In-Range) | `25–48` Acc | `49–96` Acc | **`25–96` OOD Acc (95% CI)** | McNemar $p$ vs Base | OOD `month__p12` $R^2$ | OOD `offset__p10` $R^2$ | WikiText-2 PPL | Status |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base_direct` | Stage 1 / Untrained | No | — | `37.6%` | `11.1%` | `9.5%` | **`10.1%`** (`8.1–12.2%`) | — | `0.508` | `0.388` | `23.68` | Done |
| `base_cot` | Stage 1 / Untrained | No | — | `29.5%` | `9.4%` | `9.2%` | **`9.3%`** (`7.4–11.2%`) | — | `0.057` (CoT) | — | `23.68` | Done |
| `rl_latent_grpo_g12` (s42) | Stage 1A / Track B1 | **No** | `L15 -> L16` | `34.8%` | `9.0%` | `7.3%` | **`7.9%`** (`6.1–9.7%`) | `0.025` (`-2.2 pp`) | **`0.622`** (`+0.113`) | **`0.645`** (`+0.257`) | `23.68` | Done |
| `rl_latent_grpo_g2` (s42) | Stage 1A / Track B1 | **No** | `L15 -> L16` | `37.1%` | `9.7%` | `10.6%` | **`10.3%`** (`8.3–12.4%`) | `0.878` (`+0.2 pp`) | **`0.601`** (`+0.092`) | — | `23.68` | Done |
| `rl_latent_grpo_g1` (s42) | Stage 1A / Track B1 | **No** | `L15 -> L16` | `37.6%` | `9.7%` | `9.4%` | **`9.5%`** (`7.6–11.5%`) | `0.609` (`-0.6 pp`) | **`0.795`** (`+0.286`) | — | `23.68` | Done |
| `rl_es_geom_g12` (s42) | Stage 1B / Track B2 | **No** | `L4 -> L16` | *Running* | *Running* | *Running* | *Running* | — | — | — | — | In Progress |
| `rl_es_geom_g2` (s42) | Stage 1B / Track B2 | **No** | `L4 -> L16` | *Queued* | — | — | — | — | — | — | — | Queued |
| `rl_es_procrustes_r2` (s42) | Stage 1B / Track B2 | **No** | `L4 -> L16` | *Queued* | — | — | — | — | — | — | — | Queued |

---

## 3. Subfolder Index
- [stage1a_track_b1/experiment.md](stage1a_track_b1/experiment.md) & [stage1a_track_b1/learnings.md](stage1a_track_b1/learnings.md) — Track B1 Latent-Action GRPO (`L15 -> L16`, seed 42) + zero-training screening & operand-slot discoveries.
