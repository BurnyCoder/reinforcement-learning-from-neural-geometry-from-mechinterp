# Stage 4 & Stage 5 Experiments — Causal Subspace Patching (H6), Ablations (H4/H5), Full 3-Seed Replication, and Radial-Expansion Sweep

**Last Updated:** 2026-12-18  
**Models:** `meta-llama/Llama-3.1-8B` (4-bit NF4, raw prompts, `L4 -> L18`) & `Qwen/Qwen3-4B` (4-bit NF4, chat prompts, `L9/15/21/27 -> L25`)

---

## 1. Purpose & Layman Explanation

- **Layman summary:** After proving that zero-label, zero-backprop RL beats all 4 negative controls on a single seed, we ran four decisive checks: (1) **Causal brain surgery (`H6`)** — transplanting tiny subspaces of Layer-18 activations from our RL-trained model into the untrained model to pinpoint *what internal information actually caused the arithmetic improvement*; (2) **Component ablations (`H4/H5`)** — testing whether we need the spread penalty, whether we need a fixed circle center/rotation, and what happens if we supervise the answer circle directly; (3) **3-seed replication (`seeds 42, 43, 44`)** on BOTH `Llama-3.1-8B` and `Qwen3-4B` to verify every claim is reproducible and not a lucky seed; and (4) **Radial-scale sensitivity (`alpha_r = 1.0`)** to test whether expanding the circle radius matters.
- **Expert summary:** Replicates [Todd et al. (2026, Tables 6–7)](https://arxiv.org/abs/2611.26832) causal activation patching at $L18$ across 5 donor adapters, tests H4 ($\lambda=0$ spread ablation), H5 (dynamic Procrustes frame & coordinate-free Procrustes $R^2$), output-labeled `sum__p12` answer-circle supervision, 3-seed mean $\pm$ SD across both primary backbones, and radius-clamping sensitivity ($\alpha_r = 1.0$).

---

## 2. Causal Subspace Activation Patching at `L18` (`H6`, `meta-llama/Llama-3.1-8B`, Seed 42)

| Donor Model | Base (`25–96`) | Donor (`25–96`) | Sup. Planes (`r=16`) | Emergent `sum` Planes (`r=8`) | Random Ctl (`r=16`, 3-seed mean) | Top-16 SVD Diff (`r=16`) | Top-32 SVD Diff (`r=32`) | Syn. `sum` Mean (`k=16`) | Syn. `offset` / `month` (`k=16`) | Full `L18` (`d=4096`) | Ablate Sup. in Donor |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: |
| `rl_es_geom_g2` | `18.3%` | `32.5%` | `18.8%` (`3.3%`) | `18.9%` (`4.1%`) | `18.7%` | **`27.2%`** (`62.6%`) | **`33.2%`** (`104.9%`) | **`25.5%`** (`50.4%`) | `13.8%` / `12.5%` | **`32.6%`** (`100.8%`) | `32.9%` |
| `rl_es_procrustes_r2_g2` | `18.3%` | `28.9%` | `19.4%` (`10.9%`) | `18.6%` (`3.3%`) | `18.9%` | **`24.2%`** (`55.4%`) | **`28.5%`** (`95.7%`) | **`20.8%`** (`23.9%`) | `12.5%` / `9.0%` | **`29.3%`** (`103.3%`) | `28.7%` |
| `oracle_diff_geom_g2` | `18.3%` | `48.4%` | `19.1%` (`2.7%`) | `19.0%` (`2.3%`) | `18.6%` | **`32.9%`** (`48.5%`) | **`41.6%`** (`77.3%`) | **`32.3%`** (`46.5%`) | `14.5%` / `10.8%` | **`46.9%`** (`95.0%`) | `47.3%` |
| `baseline_task_ce_r1`† | `18.3%` | `39.9%` | `19.0%` (`3.2%`) | `19.3%` (`4.8%`) | `19.0%` | `26.0%` (`35.8%`) | `33.2%` (`69.0%`) | `25.9%` (`35.3%`) | `17.4%` / `12.2%` | `39.7%` (`98.9%`) | `40.2%` |
| `ctl_b2_shuffled_g2` | `18.3%` | `9.6%` | `18.5%` | `18.6%` | `18.7%` | **`10.3%`** | **`8.8%`** | `10.3%` | `9.7%` / `10.1%` | `9.0%` | `9.1%` |

---

## 3. Stage 4B Ablations & Stage 5 Radial-Expansion Sweep (`meta-llama/Llama-3.1-8B`, Seed 42)

| Config ID | Change vs `rl_es_geom_g2` | Labels? | `2–24` | `25–48` | `49–96` | **`25–96` OOD** | `2–96` | OOD `sum__p10` $R^2$ | OOD Operand Radius / $r_0$ | PPL |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `base_direct` | Untrained base | No | `59.0%` | `8.3%` | `23.3%` | `18.3%` | `26.3%` | `0.564` | `0.803×` | `13.77` |
| `rl_es_geom_g2` | Reference ($\alpha_r=1.45, \lambda=0.3$, fixed) | No | `79.5%` | `23.3%` | `37.2%` | `32.5%` | `41.7%` | `0.756` | `1.179×` | `13.79` |
| `rl_es_procrustes_r2_g2` | Scale/rotation-invariant Procrustes $R^2$ | No | `87.1%` | `23.3%` | `31.8%` | `28.9%` | `40.3%` | `0.795` | **`1.116×`** | `13.77` |
| `abl_b2_no_spread_g2` | $\lambda = 0$ (no spread penalty; H4) | No | `86.2%` | `27.1%` | `36.3%` | **`33.2%`** | `43.6%` | `0.769` | `1.171×` | `13.80` |
| `abl_b2_dynamic_frame_g2` | Dynamic Procrustes frame (no fixed $Q_0, c_0$) | No | `88.1%` | `28.1%` | `34.7%` | **`32.5%`** | `43.4%` | `0.788` | `1.199×` | `13.78` |
| `abl_answer_circle_b2` | Direct `sum__p12` answer circle | **YES** | `15.7%` | `13.9%` | `11.6%` | **`12.4%`** | `13.0%` | **`0.068`** | — | `13.80` |
| `sweep_b2_alpha_1p0_g2` | $\alpha_r = 1.0$ (no radius expansion) | No | `56.7%` | `11.5%` | `18.2%` | **`16.0%`** | `23.9%` | `0.528` | **`0.727×`** | `13.80` |

*Note: Remaining 5 Stage 5 sweeps (`sweep_b2_alpha_1p8_g2` [checkpointed at step 40/180 on `D:\`], `sweep_b2_rank_2_g2`, `sweep_b2_sigma_0p002_g2`, `sweep_b2_sigma_0p008_g2`, `sweep_b2_steps_360_g2`) are postponed per user instruction and remain 100% resumable via a single command.*

---

## 4. Full 3-Seed Replication (`Seeds 42, 43, 44`, Mean $\pm$ SD)

### `meta-llama/Llama-3.1-8B` (Direct Track B2, `L4 -> L18`)
| Config ID | Labels? | Seeds | `2–24` | `25–48` | **`49–96` (Far-OOD)** | **`25–96` (Primary OOD)** | `37–96` (Locked) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base_direct` | No | 0 | `59.0%` | `8.3%` | `23.3%` | `18.3%` | `20.7%` |
| **`rl_es_procrustes_r2_g2`** | **No** | **3** | `85.5 ± 2.0%` | `30.1 ± 8.2%` | **`36.5 ± 6.8%`** | **`34.3 ± 7.3%`** | `33.2 ± 7.3%` |
| **`rl_es_geom_g2`** | **No** | **3** | `78.1 ± 4.2%` | `24.7 ± 1.6%` | **`35.5 ± 2.4%`** | **`31.9 ± 1.0%`** | `31.8 ± 1.6%` |
| `oracle_diff_geom_g2` | No | 3 | `89.5 ± 0.8%` | `48.1 ± 6.2%` | `44.9 ± 1.6%` | `46.0 ± 2.9%` | `42.5 ± 1.4%` |
| `baseline_task_ce_r1` | **YES** | 3 | `100.0 ± 0.0%` | `64.0 ± 8.5%` | `26.8 ± 9.0%` | `39.2 ± 3.6%` | `28.5 ± 6.7%` |
| `ctl_b2_shuffled_g2` | No | 3 | `14.6 ± 1.5%` | `9.1 ± 1.6%` | `8.9 ± 0.2%` | **`9.0 ± 0.5%`** | `9.2 ± 0.4%` |

### `Qwen/Qwen3-4B` (Token-Space CoT Track A, `L9/15/21/27 -> L25`)
| Config ID | Labels? | Seeds | `2–24` | `25–48` | `49–96` | **`25–96` (Primary OOD)** | `2–96` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base_cot` | No | 0 | `80.5%` | `37.5%` | `44.3%` | `42.0%` | `49.5%` |
| **`rlfr_token_cispo_g1`** | **No** | **3** | **`86.3 ± 3.6%`** | **`55.8 ± 1.3%`** | `51.3 ± 2.5%` | **`52.8 ± 2.1%`** | **`59.4 ± 2.3%`** |
| `ctl_a_shuffled` | No | 3 | `71.7 ± 10.9%` | `39.9 ± 15.4%` | `55.7 ± 3.6%` | `50.4 ± 7.5%` | `54.6 ± 7.7%` |
| `ctl_a_format_only` | No | 3 | `78.1 ± 2.5%` | `33.4 ± 2.8%` | `46.4 ± 5.6%` | `42.1 ± 3.7%` | `49.1 ± 2.8%` |
| `baseline_rlvr_cot` | **YES** | 3 | `98.6 ± 1.7%` | `82.5 ± 8.9%` | `80.7 ± 5.6%` | `81.3 ± 6.7%` | `84.7 ± 5.6%` |
