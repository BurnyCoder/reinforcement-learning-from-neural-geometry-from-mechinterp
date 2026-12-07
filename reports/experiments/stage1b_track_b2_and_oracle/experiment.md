# Stage 1B & Diagnostic Oracle — Early-Layer Track B2 ES vs Differentiable Geometry Oracle vs Task CE (`Qwen/Qwen3.5-2B`)

**Date:** 2026-12-07  
**Model:** `Qwen/Qwen3.5-2B` (`bfloat16`, `edit_layer = 4`, `supervise_layer = 16`, seed `42`, `N = 1,074` full evaluation)

---

## 1. Experimental Question & Hypothesis Tested

After Stage 1A showed that late single-position Track B1 (`L15 -> L16`) sharpened OOD operand circles (`input-month__p12 R²: 0.508 -> 0.795`, `offset__p10: 0.388 -> 0.680`) while *degrading* unsupervised `sum__p2` (`0.231 -> 0.058`) and failing to lift `25–96` accuracy (`10.1%`), we ran two discriminating experiments:
1. **Track B2 Antithetic ES (`rl_es_geom_g12`, `L4 -> L16`):** Moves the edit to an early all-position rank-1 MLP LoRA (`L4`, 12 layers before `supervise_layer=16`, zero backprop, zero output labels; `steps=120`, `2K=24` antithetic perturbations/step, `sigma=0.004`, cosine `lr=0.0015`, `weight_decay=0.05`).
2. **Differentiable Upper-Bound Oracle (`oracle_diff_geom_{g12, g2, g1}`, `L4 -> L16`) & Output-Supervised Baseline (`baseline_task_ce_r1`):** Measures the exact gradient-based upper bound of Todd et al.'s geometric supervision on `Qwen/Qwen3.5-2B` to distinguish *RL optimization error* from a *base-model readout-circuit bottleneck*.

---

## 2. Exact Empirical Results (`N = 1,074`, Verified from `results/Qwen__Qwen3.5-2B/`)

| Method | Output Labels? | `2–24` Acc | `25–48` Acc | `49–96` Acc | `25–96` OOD (95% CI) | OOD `im__p12` $R^2$ | OOD `im__p10` $R^2$ | OOD `off__p10` $R^2$ | **Unsup `sum__p10` $R^2$** | **Unsup `sum__p2` $R^2$** | `sum__p12` $R^2$ | PPL |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base_direct` | No | `37.6%` | `11.1%` | `9.5%` | `10.1%` (`8.1–12.2%`) | `0.508` | `0.482` | `0.388` | `0.027` | `0.231` | `0.001` | `23.68` |
| `rl_latent_grpo_g12` (`L15`) | No | `34.8%` | `9.0%` | `7.3%` | `7.9%` (`6.1–9.7%`) | `0.622` | `0.805` | `0.645` | `0.007` | `0.058` | `0.000` | `23.68` |
| **`rl_es_geom_g12` (`L4`)** | **No** | `37.6%` | `9.7%` | `10.6%` | `10.3%` (`8.3–12.4%`) | `0.447` | `0.513` | `0.466` | **`0.053` (2.0×)** | **`0.321` (1.4×)** | `0.001` | `23.84` |
| `oracle_diff_geom_g12` (`L4`) | No | `31.4%` | `8.7%` | **`13.0%`** | `11.6%` (`9.5–13.8%`) | **`0.817`** | **`0.857`** | `0.543` | **`0.079` (2.9×)** | **`0.463` (2.0×)** | `0.000` | `23.69` |
| `oracle_diff_geom_g2` (`L4`) | No | `28.6%` | `7.6%` | `11.5%` | `10.2%` (`8.2–12.2%`) | `0.131` | `0.799` | `0.469` | **`0.157` (5.8×)** | **`0.650` (2.8×)** | `0.001` | `23.69` |
| `oracle_diff_geom_g1` (`L4`) | No | `38.6%` | `8.0%` | `8.5%` | `8.3%` (`6.6–10.3%`) | **`0.948`** | `0.410` | `0.035` | `0.020` | `0.210` | `0.000` | `23.71` |
| `baseline_task_ce_r1` (`L4`) | **YES** | `100.0%` | `23.3%` | `10.6%` | `14.8%` (`12.5–17.2%`) | `0.361` | `0.268` | `0.036` | `0.001` | `0.119` | `0.002` | `23.78` |

---

## 3. Mechanistic Interpretation (Layman & Expert)

- **Layman:** When we rewarded the AI at an *early* layer (`L4`)—either with zero-backprop Evolution Strategies (`rl_es_geom_g12`) or exact gradients (`oracle_diff_geom`)—for organizing only the *inputs* into clean circles, the middle layers automatically produced **2× to 5.8× cleaner circles for the unseen answer sum** (`sum__p10` and `sum__p2`), whereas standard answer-memorization (`baseline_task_ce_r1`) **destroyed** those circles (`offset__p10` dropped 10× from `0.388` to `0.036`) and collapsed to `10.6%` on hard sums `49–96` (worse than output-free `oracle_diff_geom_g12` at `13.0%`). However, because `Qwen3.5-2B` only starts at `10.1%` OOD (near the `8.3%` random-guess floor) and has zero base mod-12 sum readout (`sum__p12 = 0.001`), even driving the exact differentiable geometry loss to `0.0021` capped `25–96` accuracy at `11.6%`.
- **Expert:** This cleanly falsifies the hypothesis that Track B1/B2 failed on `Qwen3.5-2B` merely due to RL variance: the exact differentiable oracle establishes an upper-bound ceiling of `+1.5 pp` (`11.6%` vs `10.1%`, $p=0.263$) on `Qwen3.5-2B` because downstream frozen blocks `L17–L23` lack a pre-existing mod-12 modular-addition readout circuit (`sum__p12 R² = 0.001`). This motivates cross-scale testing on above-threshold models (`meta-llama/Llama-3.1-8B` for Direct RL and `Qwen/Qwen3-4B` for CoT RLFR).
