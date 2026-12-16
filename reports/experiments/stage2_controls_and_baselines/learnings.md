# Stage 2 & Stage 3 Learnings — Causal Specificity, Spurious CoT Elicitation, and Far-OOD Advantage Over Cross-Entropy

**Last Updated:** 2026-12-16

---

## 1. Paradigm Double Dissociation on Shuffled-Angle Controls (Track A vs. Track B2)
- **What we observed:**
  - In **Track A (Token-Space CoT RLFR on `Qwen/Qwen3-4B`)**, `ctl_a_format_only` fails completely (`41.2%`, `-0.8 pp`), ruling out a simple format-compliance confounder. However, `ctl_a_shuffled` STILL yields `+10.4 pp` on `25–96` (`42.0% -> 52.4%`), while **severely harming in-range `2–24`** (`80.5% -> 65.2%`, `-15.3 pp`!). Why? Because on CoT rollouts, ANY nontrivial continuous activation-dependent reward acts as an entropy-reducing length/style regularizer that accidentally elicits longer, cleaner chain-of-thought reasoning templates (consistent with the spurious-reward RLVR literature such as Shao et al., 2025). Crucially, `rlfr_token_cispo_g1` (pure Engels period-12 month loop) beats `ctl_a_shuffled` massively on `2–24` (`89.5% vs 65.2%`, `+24.3 pp`) and `25–48` (`57.3% vs 45.1%`, `+12.2 pp`), and sits `+2.8 pp` above it on `25–96` (`55.2% vs 52.4%`, single-seed $p = 0.184$ — motivating our 3-seed replication on `Qwen3-4B`).
  - In **Track B2 (Parameter-Space Direct ES on `meta-llama/Llama-3.1-8B`)**, there is NO token-space CoT confounder at all: **EVERY matched negative control collapses at or below base!** Specifically, `ctl_b2_shuffled_g2` destroys internal `sum__p10` geometry (`0.564 -> 0.004`) and crashes OOD accuracy to near-chance **`9.6%`** (`-8.7 pp`), `ctl_b2_randomplanes_g2` drops to **`17.8%`** (`-0.5 pp`), and `ctl_b2_spanplanes_g2` crashes in-range `2–24` by `-30.0 pp` (`59.0% -> 29.0%`) and OOD to **`16.6%`** (`-1.7 pp`). Both `rl_es_geom_g2` (`32.5%`) and non-differentiable `rl_es_procrustes_r2_g2` (`28.9%`) defeat all three controls by `+11.1 to +22.9 pp` ($p \le 3.94 \times 10^{-11}$).
- **Takeaway:** Direct parameter-space geometric RL (`Track B2`) provides airtight causal falsification free of CoT spurious-reward confounders, whereas token-space CoT RLFR (`Track A`) requires shuffled-target controls and multi-seed validation to separate genuine geometric credit assignment from CoT template elicitation.

## 2. Confirmation of Prasad et al. (2026) Frozen-Teacher Probe-Drift Finding
- Replacing frozen `pi_base` activations (`RLFR-Base`, `rlfr_token_cispo_g12`: `51.2%`) with live policy activations (`RLFR-Student`, `abl_a_live_student_probe`: `43.3%`) collapsed Track A OOD accuracy by **`-7.9 pp`** (`p` significant, wiping out nearly the entire gain over `base_cot = 42.0%`), directly confirming Fig. 2 of [Prasad et al. (2026, arXiv:2602.10067)](https://arxiv.org/abs/2602.10067).

## 3. Zero-Label, Zero-Backprop RL Beats Output-Supervised Cross-Entropy on Far-OOD (`49–96`) & Locked (`37–96`)
- On `Llama-3.1-8B`, output-supervised `baseline_task_ce_r1` (`uses_output_labels=True`, matched `rank=1`) memorizes the training range (`2–24 = 100.0%`) and near-OOD (`25–48 = 69.4%`), yet **stalls on far-OOD `49–96` (`25.2%`) and locked `37–96` (`28.3%`)** while leaving emergent `sum__p10` unimproved (`0.565` vs base `0.564`) and degrading `input-month__p10` (`0.794 -> 0.606`). Even 8×-larger `baseline_task_ce_r8` reaches only `30.4%` on `49–96` and `26.1%` on `37–96`.
- Meanwhile, pure zero-backprop, zero-output-label **`rl_es_geom_g2`** reaches **`37.2%`** on `49–96` (`+12.0 pp` over `task_ce_r1`, `+6.8 pp` over `task_ce_r8`) and **`32.6%`** on locked `37–96`, and non-differentiable **`rl_es_procrustes_r2_g2`** reaches **`31.8%`** on `49–96` (`+6.6 pp` over `task_ce_r1`, `+1.4 pp` over `task_ce_r8`)!

## 4. Emergent Unsupervised Sum-Ring Geometry Strongly Predicts Far-OOD Generalization
- Across all 16 non-sweep `Llama-3.1-8B` runs, the held-out OOD Procrustes $R^2$ of the **completely unsupervised** `sum__p10` plane (which NEVER enters any output-free reward!) correlates strongly with far-OOD `49–96` accuracy (see `results/figures/paper/emergent_sum_rings.png`). Sharpening the operand circles at early layer `L4` enables frozen intermediate layers (`L5–L18`) to compute cleaner modular sums at unseen offsets `49–96`.

## 5. Mid-Point Audit Fix & H1 Clause 3 Honesty
- Our independent mid-point NeurIPS review (`reports/reviews/midpoint-review.md`) flagged that initial ES controls targeted `G1+G2` instead of matching the winning `G2` geometry set, and that ES checkpoint resume appended duplicate telemetry rows. Both were fixed cleanly in `commit c0b5284`.
- On H1 Clause 3 (recovering $\ge 65\%$ of differentiable oracle gain), 180-step `rl_es_geom_g2` recovers `47.3%` of `oracle_diff_geom_g2`'s `25–96` gain (`+14.2 pp / +30.1 pp`) and `59.4%` of its `49–96` gain (`+13.9 pp / +23.4 pp`). Because ES reward is still monotonically climbing at step 180 (`-0.472 -> -0.193`), Stage 5 includes a `360`-step budget sweep (`sweep_b2_steps_360_g2`) to test whether the remaining gap is purely a zeroth-order optimization budget effect.
