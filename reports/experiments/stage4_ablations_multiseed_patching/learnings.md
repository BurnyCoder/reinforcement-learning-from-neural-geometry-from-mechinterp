# Stage 4 & Stage 5 Learnings — Mechanistic Proof of the Unsupervised Sum Carrier, Spontaneous Radial Expansion, and 3-Seed Stability

**Last Updated:** 2026-12-18

---

## 1. H6 Causal Subspace Patching Proves Zero-Label RL Builds an Unsupervised Low-Rank `sum` Representation
- Patching the full final-token residual at `L18` recovers `100.8%` (`32.6%`) for `rl_es_geom_g2` and `103.3%` (`29.3%`) for `rl_es_procrustes_r2_g2`, confirming complete mediation at `L18`.
- Patching *only* the 16-dim supervised operand planes recovers just `3.3%` (`18.8%`) for ES, `10.9%` (`19.4%`) for Procrustes $R^2$, and `2.7%` (`19.1%`) for exact backprop—matching random 16-dim controls (`18.6–18.9%`) and confirming **H6** ([Todd et al., 2026, Table 6](https://arxiv.org/abs/2611.26832)).
- Patching the top-16 SVD difference subspace recovers `62.6%` (`27.2%`) for ES and `55.4%` (`24.2%`) for Procrustes, and top-32 SVD ($\le 0.78\%$ of Llama's 4,096-dim residual stream) recovers `104.9%` (`33.2%`) and `95.7%` (`28.5%`).
- Crucially, inside `rl_es_geom_g2`'s top-16 SVD subspace, replacing each prompt's state with its **per-`sum` group mean** recovers `25.5%` (`50.4%` of full ES gain), whereas per-`offset` (`13.8%`) and per-`input_month` (`12.5%`) means collapse below base (`18.3%`). Zero-label operand-circle RL works by feeding cleaner operands into frozen layers `L5–L18` so they compute a cleaner low-rank representation of the **never-supervised sum**.

## 2. Spontaneous Radial SNR Expansion Explains Why Scale-Invariant Procrustes $R^2$ Works While $\alpha_r = 1.0$ Fails
- Clamping target radius to $\alpha_r = 1.0$ (`sweep_b2_alpha_1p0_g2`) collapsed OOD accuracy to `16.0%` (`-2.3 pp` below base) because OOD operand circles shrank from `0.803×` to `0.727×` of in-range `base_r0`, starving downstream layers of signal-to-noise ratio.
- Conversely, maximizing **scale-invariant Procrustes $R^2$** (`rl_es_procrustes_r2_g2`)—which specifies NO target radius at all—**spontaneously expanded OOD operand circles from `0.803× -> 1.116×`** (`+39%` relative expansion!), matching fixed-frame $\alpha_r = 1.45$ (`1.179×`) and driving 3-seed OOD accuracy to **`34.3 ± 7.3%`** (`36.5 ± 6.8%` far-OOD)!

## 3. Why H4 Falsified for Batch-Centroid ES (Exact Resolution via Todd et al. Eq. 13)
- Removing the spread regularizer ($\lambda = 0$, `abl_b2_no_spread_g2`) achieved `33.2%` OOD (`+0.7 pp` vs `rl_es_geom_g2`, $p=0.576$) with `spread_ratio = 1.061` (no collapse!). This resolves cleanly via Todd et al. App. A.3.1 Eq. 13: per-prompt MSE explicitly includes $+\sigma_c^2 / r_0^2$ and therefore drives $\sigma_c \to 0$ when $\lambda = 0$, whereas class-centroid batch loss depends only on class means $\hat{\mu}_v$ and exerts zero direct contraction pressure on within-class spread.

## 4. 3-Seed Replication Exposes Stability Advantages of Label-Free Geometric RL on Both Backbones
- On **`Llama-3.1-8B`**, answer-supervised `baseline_task_ce_r1` exhibits severe far-OOD seed instability (`25.2%, 36.5%, 18.8%` -> `26.8 ± 9.0%`, collapsing below base on seed 44), whereas zero-label `rl_es_geom_g2` (`35.5 ± 2.4%`, `3.7×` lower SD!) and coordinate-free `rl_es_procrustes_r2_g2` (`36.5 ± 6.8%`; seed 43 reached `42.6%` OOD, matching exact backprop `42.7%`!) beat it across all 3 seeds while `ctl_b2_shuffled_g2` collapses tightly to chance (`9.0 ± 0.5%`).
- On **`Qwen3-4B`**, `rlfr_token_cispo_g1` achieves stable `52.8 ± 2.1%` OOD (`86.3 ± 3.6%` in-range, `55.8 ± 1.3%` near-OOD) vs flat `ctl_a_format_only` (`42.1 ± 3.7%`), while `ctl_a_shuffled` fluctuates wildly (`50.4 ± 7.5%` OOD, `39.9 ± 15.4%` near-OOD, `71.7 ± 10.9%` in-range), quantifying the exact variance signature of spurious CoT template elicitation.

## 5. Engineering Lesson: Reusable Context Manager Factory & 2× Faster Activation Patching
- Re-entering a `@contextmanager` generator (`with donor_ctx:`) raised `AttributeError` on necessity ablations; converting to a factory (`make_donor_ctx = lambda: attached(...)`) and passing pre-captured `own_states` into `patching.score_with_subspace_patch` cut patching wall time in half (`~4 min/donor`) with mathematically identical outputs.
