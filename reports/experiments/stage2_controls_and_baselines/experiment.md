# Stage 2 & Stage 3 Experiments — Falsification Controls, Differentiable Oracles, and Output-Supervised Baselines

**Last Updated:** 2026-12-16  
**Models:** `meta-llama/Llama-3.1-8B` (4-bit NF4, raw prompts, `L4 -> L18`, Track B2/B1) & `Qwen/Qwen3-4B` (4-bit NF4, chat prompts, `L9/15/21/27 -> L25`, Track A)

---

## 1. Purpose & Layman Explanation

- **Layman summary:** After observing that rewarding an AI purely for cleaner internal number circles boosted unseen calendar arithmetic accuracy from `18.3%` to `32.5%` on `Llama-3.1-8B` (and from `42.0%` to `55.2%` on `Qwen3-4B` CoT), we asked the toughest skeptical question: *Did the exact circular geometry actually cause the gain, or would ANY training perturbation, random reward, wrong circle order, or formatting bonus produce the same jump?* To test this, we ran matched negative controls that deliberately break the circular geometry while keeping the exact same optimizer, adapter size, and step count, and compared them against both exact backprop geometry oracles and standard answer-supervised Cross-Entropy / RLVR baselines.
- **Expert summary:** Matched falsification controls (`shuffled_targets`, `random` orthonormal planes, `span`-scrambled planes, `random_reward`, `format_only`) and ablations (`live_student_probe`, `answer_circle_g1`) discriminate genuine circular-manifold credit assignment from spurious optimization/regularization/template confounders, while differentiable geometry oracles (`oracle_diff_geom_{g1,g2,g12}`) and output-supervised baselines (`baseline_task_ce_r1`, `baseline_task_ce_r8`, `baseline_rlvr_cot`, explicitly tagged `uses_output_labels=True`) establish upper bounds and far-OOD generalization contrasts.

---

## 2. `meta-llama/Llama-3.1-8B` (4-bit NF4, `L4 -> L18`, `N = 1,074`, Seed 42)

| Config ID | Family | Uses Output Labels? | `2–24` | `25–48` | `49–96` | **`25–96` OOD (95% CI)** | `37–96` (Locked) | `2–96` | $\Delta$ vs Base (Holm $p$) | Unsup `sum__p10` $R^2$ | WikiText-2 PPL |
| :--- | :--- | :---: | ---: | ---: | ---: | :--- | ---: | ---: | :--- | ---: | ---: |
| `base_direct` | Base | No | `59.0%` | `8.3%` | `23.3%` | **`18.3%`** `[15.7, 20.8]` | `20.7%` | `26.3%` | ref. | `0.564` | `13.77` |
| `rl_es_geom_g2` | Track B2 ES | **No** | `79.5%` | `23.3%` | **`37.2%`** | **`32.5%`** `[29.4, 35.6]` | **`32.6%`** | `41.7%` | **`+14.2 pp`** (`2.5e-22`) | **`0.756`** | `13.79` |
| `rl_es_procrustes_r2_g2` | Track B2 Non-Diff ES | **No** | `87.1%` | `23.3%` | **`31.8%`** | **`28.9%`** `[25.8, 31.9]` | `28.2%` | `40.3%` | **`+10.6 pp`** (`1.9e-09`) | **`0.795`** | `13.77` |
| `rl_es_geom_g12` | Track B2 ES | **No** | `86.7%` | `23.3%` | `29.5%` | **`27.4%`** `[24.5, 30.3]` | `26.8%` | `39.0%` | **`+9.1 pp`** (`5.8e-10`) | `0.673` | `13.77` |
| `ctl_b2_shuffled_g2` | Negative Control | No | `15.2%` | `10.8%` | `9.0%` | **`9.6%`** `[7.6, 11.6]` | `9.6%` | `10.7%` | **`-8.7 pp`** (`2.8e-06`) | `0.004` | `13.77` |
| `ctl_b2_randomplanes_g2` | Negative Control | No | `50.0%` | `11.5%` | `21.0%` | **`17.8%`** `[15.3, 20.4]` | `19.9%` | `24.1%` | `-0.5 pp` (`1.000`) | `0.474` | `13.74` |
| `ctl_b2_spanplanes_g2` | Negative Control | No | `29.0%` | `13.5%` | `18.1%` | **`16.6%`** `[14.1, 19.0]` | `17.5%` | `19.0%` | `-1.7 pp` (`0.574`) | `0.459` | `13.80` |
| `ctl_b2_random_reward` | Negative Control | No | *Running* | *Running* | *Running* | *Running* | *Running* | *Running* | *Running* | *Running* | *Running* |
| `oracle_diff_geom_g2` | Diff Oracle | **No** | `88.6%` | `51.7%` | `46.7%` | **`48.4%`** `[45.0, 51.7]` | `44.0%` | `56.2%` | `+30.1 pp` (`5.3e-50`) | `0.861` | `13.80` |
| `oracle_diff_geom_g12` | Diff Oracle | **No** | `76.2%` | `38.5%` | `41.1%` | **`40.3%`** `[37.0, 43.5]` | `38.3%` | `47.3%` | `+22.0 pp` (`5.0e-35`) | `0.808` | `13.77` |
| `oracle_diff_geom_g1` | Diff Oracle | **No** | `75.7%` | `12.8%` | `25.7%` | **`21.4%`** `[18.6, 24.2]` | `23.1%` | `32.0%` | `+3.1 pp` (`0.020`) | `0.585` | `13.76` |
| `baseline_task_ce_r1` | Supervised CE ($r=1$) | **YES** | `100.0%` | `69.4%` | `25.2%` | **`39.9%`** `[36.7, 43.2]` | `28.3%` | `51.7%` | `+21.6 pp` (`8.0e-23`) | `0.565` | `13.74` |
| `baseline_task_ce_r8` | Supervised CE ($r=8$) | **YES** | `100.0%` | `40.6%` | `30.4%` | **`33.8%`** `[30.7, 36.9]` | `26.1%` | `46.7%` | `+15.5 pp` (`5.9e-13`) | `0.868` | `13.85` |

### Paired Exact McNemar Control Verdicts (`Llama-3.1-8B`, `25–96`, `N = 864`)
- `rl_es_geom_g2` vs `ctl_b2_shuffled_g2`: **`+22.9 pp`** (`p = 5.73e-32`, Cohen's `h = 0.583`).
- `rl_es_geom_g2` vs `ctl_b2_randomplanes_g2`: **`+14.7 pp`** (`p = 3.35e-21`, Cohen's `h = 0.342`).
- `rl_es_geom_g2` vs `ctl_b2_spanplanes_g2`: **`+16.0 pp`** (`p = 2.31e-20`, Cohen's `h = 0.376`).
- `rl_es_procrustes_r2_g2` vs `ctl_b2_shuffled_g2`: **`+19.3 pp`** (`p = 1.43e-24`, Cohen's `h = 0.506`).
- `rl_es_procrustes_r2_g2` vs `ctl_b2_randomplanes_g2`: **`+11.1 pp`** (`p = 3.94e-11`).
- `rl_es_procrustes_r2_g2` vs `ctl_b2_spanplanes_g2`: **`+12.4 pp`** (`p = 1.61e-11`, Cohen's `h = 0.298`).

---

## 3. `Qwen/Qwen3-4B` Track A CoT Controls, Ablations, & RLVR Upper Bound (`L9/15/21/27 -> L25`, `N = 1,074`, Seed 42)

| Config ID | Family | Uses Output Labels? | `2–24` | `25–48` | `49–96` | **`25–96` OOD (95% CI)** | `37–96` | `2–96` | $\Delta$ vs Base (Holm $p$) | Format Rate | PPL |
| :--- | :--- | :---: | ---: | ---: | ---: | :--- | ---: | ---: | :--- | ---: | ---: |
| `base_cot` | Base CoT | No | `80.5%` | `37.5%` | `44.3%` | **`42.0%`** `[38.8, 45.4]` | `41.5%` | `49.5%` | ref. | `84.6%` | `36.93` |
| `rlfr_token_cispo_g1` | Track A RLFR-Base (`G1`) | **No** | **`89.5%`** | **`57.3%`** | `54.2%` | **`55.2%`** `[52.0, 58.6]` | `51.8%` | **`61.9%`** | **`+13.2 pp`** (`4.3e-09`) | `94.1%` | `36.92` |
| `rlfr_token_cispo_g12` | Track A RLFR-Base (`G1+G2`) | **No** | `71.9%` | `29.5%` | `62.0%` | **`51.2%`** `[47.8, 54.5]` | `57.9%` | `55.2%` | `+9.1 pp` (`4.9e-04`) | `98.9%` | `36.92` |
| `ctl_a_format_only` | Negative Control | No | `81.0%` | `36.5%` | `43.6%` | **`41.2%`** `[37.8, 44.6]` | `40.8%` | `49.0%` | `-0.8 pp` (`1.000`) | `87.2%` | `36.94` |
| `ctl_a_shuffled` | Negative Control | No | **`65.2%`** | `45.1%` | `56.1%` | **`52.4%`** `[49.2, 55.7]` | `52.9%` | `54.9%` | `+10.4 pp` (`1.1e-05`) | `92.4%` | `36.95` |
| `abl_a_live_student_probe` | RLFR-Student Ablation | No | `70.0%` | `22.6%` | `53.6%` | **`43.3%`** `[39.9, 46.6]` | `49.6%` | `48.5%` | `+1.3 pp` (`1.000`) | `97.3%` | `36.97` |
| `abl_a_answer_circle_g1` | Answer Circle Ablation | **YES** | `71.4%` | `18.8%` | `49.5%` | **`39.2%`** `[36.0, 42.5]` | `44.0%` | `45.5%` | `-2.8 pp` (`0.684`) | `98.7%` | `37.03` |
| `baseline_rlvr_cot` | RLVR Outcome Upper Bound | **YES** | `99.0%` | `75.0%` | `75.7%` | **`75.5%`** `[72.6, 78.4]` | `72.8%` | `80.1%` | `+33.4 pp` (`1.6e-49`) | `96.6%` | `36.95` |
