# Planned Run Matrix

**Date Initialized:** 2026-11-28 (Pre-run preregistered matrix; preserved below for provenance)  
**Execution Ledger Updated:** 2026-12-18 (**58 complete `N = 1,074` runs across 40 unique configs + 5 H6 causal patching suites + 7-model screen**; see [reports/progress.md](progress.md) and [README.md](../README.md) for auto-generated live numbers, and [reports/paper.pdf](paper.pdf) for full analysis)  
**Hardware:** Local NVIDIA GeForce RTX 5070 Laptop (8 GB VRAM, CUDA 12.8+), 32 GB RAM, `D:\rl-neural-geometry-cache\`

## Executed Summary vs. Original Matrix (2026-12-18)

| Stage | Models Executed | Completed Runs | Key Outcomes / Status |
| :--- | :--- | :---: | :--- |
| **Stage 0 (Screening & Probes)** | 7 models screened (`Qwen3.5-0.8B/2B`, `Qwen3-1.7B/4B/8B`, `Qwen2.5-7B-Instruct`, `Llama-3.1-8B`); probes & planes locked on 3 models | 7 screened + 3 probe/plane sets | **Done.** Discovered `L15` `full_attention` routing cliff on `Qwen3.5`; selected `L4->L16` (`Qwen3.5-2B`), `L9/15/21/27->L25` (`Qwen3-4B`), `L4->L18` (`Llama-3.1-8B`). |
| **Stage 1 (Main RL Tracks)** | `Qwen3.5-2B` (B1/B2), `Qwen3-4B` (Track A, 3 seeds on `g1`), `Llama-3.1-8B` (B1/B2, 3 seeds on `rl_es_geom_g2` & `rl_es_procrustes_r2_g2`) | 19 runs (12 configs) | **Done.** `Llama-3.1-8B` Track B2 (`rl_es_procrustes_r2_g2`: 34.3±7.3%, `rl_es_geom_g2`: 31.9±1.1% vs 18.3% base); `Qwen3-4B` Track A (`rlfr_token_cispo_g1`: 52.8±2.1% vs 42.0% base); Track B1 & `Qwen3.5-2B` negative. |
| **Stage 2 (Falsification Controls)** | `Llama-3.1-8B` (4 matched G2 controls; 3 seeds on `ctl_b2_shuffled_g2`), `Qwen3-4B` (2 CoT controls, 3 seeds each) | 12 runs (6 configs) | **Done.** 4/4 `Llama` B2 controls fail (`ctl_b2_shuffled_g2` collapses to 9.0±0.5% chance). On `Qwen3-4B`, `ctl_a_format_only` stays flat (42.1±3.7%) while `ctl_a_shuffled` is high-variance (50.4±7.5%) and hurts in-range. |
| **Stage 3 (Oracles & Supervised Baselines)** | `Qwen3.5-2B`, `Qwen3-4B` (3 seeds `rlvr_cot`), `Llama-3.1-8B` (3 seeds `oracle_g2`, `ce_r1`; 1 seed `ce_r8`, `oracle_g1/g12`) | 16 runs (10 configs) | **Done.** Label-free `Llama` B2 ES & Procrustes $R^2$ both beat answer-supervised `ce_r1` and `ce_r8` on far-OOD sums `49–96`. |
| **Stage 4 (Ablations & H6 Causal Patching)** | `Qwen3-4B` (`live_student_probe`, `answer_circle_g1`), `Llama-3.1-8B` (`no_spread_g2`, `dynamic_frame_g2`, `answer_circle_b2`) + 5 `patching_L18.json` donors | 5 ablation runs + 5 H6 patching suites | **Done.** H4 falsified for batch-centroid ES (`33.2%`, no collapse); H5 met; H6 met across all 4 positive donors + causal-harm confirmation on `ctl_b2_shuffled_g2`; `RLFR-Student` probe-drift collapse confirmed. |
| **Stage 5 (Sensitivity Sweeps)** | `Llama-3.1-8B` (`sweep_b2_alpha_1p0_g2` completed; 5 sweeps postponed) | 1 completed / 5 postponed | **Paused by user (2026-12-18).** `alpha_r=1.0` collapsed OOD to 16.0% (radius `0.727x`), proving causal necessity of radial expansion. Remaining 5 sweeps preserved for future resumption. |
| **Untrained Bases** | All 3 models (`base_direct`, `base_cot`) | 5 runs (5 configs) | **Done.** Total = **58 completed runs** (plus 5 patching suites & 7-model screen). |

---

## Original Pre-Run Matrix (2026-11-28, Preserved for Provenance)

**Primary Model (Preregistered):** `Qwen/Qwen3.5-2B` (text decoder backbone in unquantized `bfloat16`; 24 layers, `hidden_size=2048`, 18 `linear_attention` Gated DeltaNet + 6 `full_attention` layers at indices `3, 7, 11, 15, 19, 23`).  
**Companion Models (Preregistered):** `Qwen/Qwen3.5-0.8B` (`bfloat16`), `Qwen/Qwen3.5-2B-Base` (`bfloat16`), `Qwen/Qwen3-1.7B` (`bfloat16`, pure Transformer).  
**Exact Layer Selection:** `(edit_layer, supervise_layer)` is fixed during Phase 0 zero-training screening based on peak base-model probe $R^2$ (expected `edit_layer` $\in [2, 6]$, `supervise_layer` $\in [12, 18]$ on 24-layer `Qwen3.5-2B`), then locked prior to training.

---

## Stage 0 — Zero-Training Screening & Probe/Plane Construction

| Run ID | Model | Purpose | Data | Output Labels? | Est. Time (RTX 5070) |
| :--- | :--- | :--- | :--- | :---: | :---: |
| `screen_models` | `Qwen3.5-2B`, `Qwen3.5-2B-Base`, `Qwen3.5-0.8B`, `Qwen3-1.7B` | Check month tokenization, base accuracy (`2-24`, `25-96`, direct & CoT), and layer-wise circle $R^2$ | `2-96` eval + neutral calendar prompts | Eval only | ~8 min |
| `fit_probes_g1` | Primary `Qwen3.5-2B` (+ companions) | Fit period-12 month circular probes across all 24 layers | Neutral non-arithmetic calendar sentences (360 prompts, 80/20 template split) | No | ~2 min |
| `fit_probes_g2` | Primary `Qwen3.5-2B` (+ companions) | Fit Feucht/Todd Fourier probes ($T \in \{2..99\}$) across layers | Plain addition `"{a}+{b}="` (`a,b in 1..199`, 39,601 prompts) | No | ~10 min |
| `build_planes` | Primary `Qwen3.5-2B` | Freeze canonical (`G1`, `G2`, `G1+G2`) and control (`random`, `span`, `shuffled`) plane records on `2-24` | `2-24` train grid (210 prompts) | No | ~1 min |

---

## Stage 1 — Main RL Methods (Single-Seed First, Alongside Untrained Base)

| Run ID | Track | RL Algorithm | Adapter / Policy | Geometry Reward | Hyperparameters | Output Labels? | Seeds | Est. Time / Seed |
| :--- | :--- | :--- | :--- | :--- | :--- | :---: | :---: | :---: |
| `base_direct` | Untrained | None | None | — | Direct prompt `"Q: What month is {offset} months after {input}?\nA:"` | No | — | ~1 min |
| `base_cot` | Untrained | None | None | — | Structured CoT prompt (`max_new_tokens=80`, greedy + temp=0.8) | No | — | ~3 min |
| `rl_latent_grpo_g2` | **Track B1** | Latent-Action GRPO | Stochastic rank-1/4 MLP LoRA at `edit_layer` | Fixed-frame G2 Fourier rings (`T={2,5,10,20}`, `input-month` + `offset`) + batch spread penalty | $G=8$, 250 steps, $\alpha_r=1.45, \tau=1.25, \lambda=0.3$, Gaussian KL $\beta=0.02$ | **No** | `42` -> `43,44` | ~5 min |
| `rl_latent_grpo_g1` | **Track B1** | Latent-Action GRPO | Same | Fixed-frame G1 Period-12 Month Loop (`input-month` + `offset mod 12`) + spread | Same | **No** | `42` -> `43,44` | ~4 min |
| `rl_latent_grpo_g12` | **Track B1** | Latent-Action GRPO | Same | Combined G1+G2 (`T={2,5,10,12,20}`) + spread | Same | **No** | `42` -> `43,44` | ~5 min |
| `rl_es_geom_g2` | **Track B2** | Antithetic ES / PGPE | Rank-1 MLP LoRA (24,576 params) at `edit_layer` | Exact batch $-\mathcal{L}_{\text{geom}}$ on G2 (`input-month` + `offset`) | Pop $2K=32$ antithetic, $\sigma=0.01$, 300 steps, rank-norm Adam | **No** | `42` -> `43,44` | ~6 min |
| `rl_es_geom_g12` | **Track B2** | Antithetic ES / PGPE | Same | Exact batch $-\mathcal{L}_{\text{geom}}$ on G1+G2 | Same | **No** | `42` -> `43,44` | ~6 min |
| `rl_es_procrustes_r2` | **Track B2** | Antithetic ES / PGPE | Same | **Non-differentiable** mean Procrustes $R^2$ + spread penalty (unpinned frame!) | Same | **No** | `42` -> `43,44` | ~6 min |
| `rlfr_token_cispo_g12` | **Track A** | Token-Space RLFR (`RLFR-Base`, CISPO) | Rank-4 MLP LoRA (early layers `edit_layer` or `0..supervise`) | Frozen-base pre-answer geometry on G1+G2 + format gate | $G=6$ rollouts/prompt, 120 steps, CISPO clip `4.0`, KL $\beta=0.02$, lr `2e-4` | **No** | `42` -> `43,44` | ~25 min |
| `rlfr_token_cispo_g1` | **Track A** | Token-Space RLFR (`RLFR-Base`, CISPO) | Same | Frozen-base pre-answer geometry on G1 Period-12 loop + format gate | Same | **No** | `42` -> `43,44` | ~25 min |

---

## Stage 2 — Falsification Controls (Trained Identically to Main Methods)

| Run ID | Controlled Track | What Changes vs. Main Method | Output Labels? | Seeds |
| :--- | :--- | :--- | :---: | :---: |
| `ctl_b1_shuffled` | Track B1 | Permuted value-to-angle ring targets (`SHUFFLE_SEED=167000`) on real planes | No | `42, 43, 44` |
| `ctl_b1_randomplanes` | Track B1 | Fresh random orthonormal 2D planes (norm-matched) | No | `42, 43, 44` |
| `ctl_b1_spanplanes` | Track B1 | Random orthonormal rotation inside the real planes' span (scrambled pairing) | No | `42, 43, 44` |
| `ctl_b1_random_reward` | Track B1 | Zero-mean i.i.d. Gaussian scalar reward (tests RL update noise) | No | `42, 43, 44` |
| `ctl_b2_shuffled` | Track B2 (ES) | Permuted ring targets on real planes | No | `42, 43, 44` |
| `ctl_b2_randomplanes` | Track B2 (ES) | Random orthonormal planes | No | `42, 43, 44` |
| `ctl_a_shuffled` | Track A (RLFR) | Permuted ring targets on real planes + format gate | No | `42, 43, 44` |
| `ctl_a_format_only` | Track A (RLFR) | Format gate + KL only (zero geometry reward — isolates format gain!) | No | `42, 43, 44` |

---

## Stage 3 — Supervised & Verifiable-RL Baselines (Upper / Reference Bounds)

| Run ID | Paradigm | Objective | Adapter / Setup | Output Labels? | Seeds |
| :--- | :--- | :--- | :--- | :---: | :---: |
| `oracle_diff_geom_g2` | Differentiable Geometry (Todd et al.) | Backprop through $\mathcal{L}_{\text{geom}}$ on G2 | Matched rank-1 MLP LoRA at `edit_layer`, 200 steps | **No** | `42, 43, 44` |
| `oracle_diff_geom_g1` | Differentiable Geometry (Todd et al.) | Backprop through $\mathcal{L}_{\text{geom}}$ on G1 Period-12 | Same | **No** | `42, 43, 44` |
| `oracle_diff_geom_g12` | Differentiable Geometry (Todd et al.) | Backprop through $\mathcal{L}_{\text{geom}}$ on G1+G2 | Same | **No** | `42, 43, 44` |
| `baseline_task_ce_r1` | Standard Output SFT | Cross-entropy on ground-truth month token | Matched rank-1 MLP LoRA at `edit_layer`, 200 steps | **Yes** | `42, 43, 44` |
| `baseline_task_ce_r8` | Standard Output SFT | Cross-entropy on ground-truth month token | Rank-8 MLP LoRA at `edit_layer`, 200 steps | **Yes** | `42, 43, 44` |
| `baseline_rlvr_cot` | Outcome-Reward RL (RLVR) | Binary 0/1 exact-answer verifier + format gate + KL | Identical to Track A CISPO/GRPO | **Yes** | `42, 43, 44` |

---

## Stage 4 — Ablations, Causal Patching, & Hyperparameter / Sensitivity Sweeps

| Run ID | Hypothesis Tested | Exact Single-Factor Difference | Output Labels? |
| :--- | :--- | :--- | :---: |
| `abl_b1_no_spread`, `abl_b2_no_spread` | H4 (Variance Collapse) | Set spread penalty $\lambda = 0$ | No |
| `abl_a_live_student_probe` | H2 (Reward Hacking) | Track A probe evaluated on **live student activations** (`RLFR-Student`) vs. frozen `RLFR-Base` | No |
| `abl_a_native_think` | Track A CoT Style | Enable `Qwen3.5` native `<think>...</think>` reasoning mode (128-token budget) | No |
| `abl_answer_circle_b1`, `abl_answer_circle_a` | Answer-Circle Ablation | Reward `sum mod 12` circle geometry instead of input/offset (explicitly marked non-output-free) | **Yes (geometric)** |
| `abl_dynamic_procrustes` | H5 (Frame Pinning) | Dynamic Procrustes re-alignment each step vs. frozen base frame $Q_0$ | No |
| `abl_layer_types_sweep` | H6 (Hybrid Qwen3.5) | Compare `edit_layer` and `supervise_layer` on `linear_attention` (Gated DeltaNet) vs. `full_attention` blocks | No |
| `sweep_kl_beta` | Sensitivity | KL weight $\beta \in \{0.0, 0.005, 0.02, 0.1\}$ | No |
| `sweep_radius_spread` | Sensitivity | $\alpha_r \in \{1.0, 1.25, 1.45, 1.8\}$, $\tau \in \{0.8, 1.0, 1.25\}$ | No |
| `sweep_rank` | Sensitivity | LoRA rank $r \in \{1, 2, 4, 8\}$ | No |
| `causal_patching_suite` | H6 (Causal Sufficiency) | Single-layer & multi-layer patching of supervised planes vs. top-$k$ SVD difference subspace ($k \in \{1, 2, 4, 8, 16, 32\}$) vs. random subspace | No |
| `cross_scale_qwen35_0.8b` | Scale Generalization | Main methods + controls + oracles on `Qwen/Qwen3.5-0.8B` | No |
| `cross_arch_qwen3_1.7b` | Pure Transformer Check | Main methods + controls + oracles on `Qwen/Qwen3-1.7B` | No |
| `offtarget_ppl_audit` | Safety / Forgetting | WikiText perplexity & reward-hacking audit across all trained models | No |
