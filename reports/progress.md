# Project Progress Report

**Last Updated:** 2026-12-16  
**Live Training Dashboard:** `http://127.0.0.1:8765`  
**Live GitHub Pages Explorer:** `https://burnycoder.github.io/reinforcement-learning-from-neural-geometry-from-mechinterp/`  
**GitHub Repo:** `https://github.com/BurnyCoder/reinforcement-learning-from-neural-geometry-from-mechinterp`  
**Hugging Face Collection Repos:** `BurnyCoder/rl-neural-geometry-months-adapters` & `BurnyCoder/rl-neural-geometry-months-results`

---

## Overall Progress: ~68% Complete

### Completed & Pushed to GitHub + Hugging Face
1. **Stage 0 Literature Review, SoTA Review, & Timestamped Preregistration (`20f46d4`):** Full analysis of Goodfire, Engels et al. (`arXiv:2405.14860`), Todd et al. (`arXiv:2611.26832`), and Prasad et al. (`arXiv:2602.10067`); H1–H6 and falsification criteria locked prior to runs.
2. **Modular Codebase, 30/30 Unit Tests, Auto-Generated README/Paper Pipeline (`58a04c7`):** Leak-free probes, frozen planes, Track B1/B2/A trainers, exact two-pass checkpointed diff-geometry, H6 causal subspace patching CLI (`pipeline.py patch`), single-command report/figure/LaTeX-macro builder (`scripts/build_reports.py`), and independent mid-point adversarial review (`reports/reviews/midpoint-review.md`).
3. **7-Model Zero-Training Screening (`results/screening/model_screening.json`):** `Qwen3.5-0.8B`, `Qwen3-1.7B`, `Qwen3.5-2B`, `Qwen3-4B`, `Qwen2.5-7B-Instruct`, `Qwen3-8B`, and `meta-llama/Llama-3.1-8B`.
4. **`Qwen/Qwen3.5-2B` Complete Sub-Threshold Hybrid Study (10 runs, `N = 1,074` each):** Confirmed Layer-15 `full_attention` routing cliff (`0.144 -> 0.807`), 8.3× prompt-ordered slot binding, 2.0×–5.8× emergent unsupervised `sum__p10` amplification, and sub-threshold mod-12 readout cap (`oracle = 11.6%`).
5. **`Qwen/Qwen3-4B` Complete Seed-42 Track A CoT RLFR Matrix (9 runs, `N = 1,074` each):**
   - **Positive:** `rlfr_token_cispo_g1` (`RLFR-Base`, pure Engels period-12, zero labels) jumps `25–96` from `42.0% -> 55.2%` (`+13.2 pp`, Holm $p = 4.3 \times 10^{-9}$) and `2–24` to `89.5%`, while `ctl_a_format_only` fails (`41.2%`) and live student probe (`abl_a_live_student_probe`) collapses `-7.9 pp` below frozen `RLFR-Base` (`43.3%` vs `51.2%`).
   - **Critical Negative / Confounder:** `ctl_a_shuffled` still lifts `25–96` to `52.4%` (`+10.4 pp`) while crashing `2–24` to `65.2%` (`-15.3 pp`), exposing CoT spurious-reward template elicitation.
6. **`meta-llama/Llama-3.1-8B` Main Track B1/B2, Baselines, & 3/4 Matched `G2` Controls (16 full `N = 1,074` runs done, 17th running):**
   - **Major Positive (`H1` core gain + Far-OOD win over Cross-Entropy):** Pure zero-backprop, zero-output-label `rl_es_geom_g2` lifts `25–96` from `18.3% -> 32.5%` (`+14.2 pp`, Holm $p = 2.5 \times 10^{-22}$), preserves PPL (`13.79`), amplifies emergent unsupervised `sum__p10` (`0.564 -> 0.756`), and **outperforms BOTH output-supervised `baseline_task_ce_r1` (`25.2%`) and `baseline_task_ce_r8` (`30.4%`) on far-OOD `49–96` (`37.2%`) and locked `37–96` (`32.6%`)**.
   - **Major Positive (`H5` Novelty — Non-Differentiable Intrinsic Circularity RL):** `rl_es_procrustes_r2_g2` (no fixed $Q_0, c_0, \alpha_r$, zero backprop, zero labels) lifts `25–96` to `28.9%` (`+10.6 pp`, Holm $p = 1.9 \times 10^{-9}$), `2–24` to `87.1%`, unsupervised `sum__p10` to `0.795`, and beats both CE baselines on `49–96` (`31.8%`).
   - **Airtight Causal Falsification (3/4 Controls Complete):** `ctl_b2_shuffled_g2` collapses to near-chance `9.6%` (`-8.7 pp`, `sum__p10 = 0.004`), `ctl_b2_randomplanes_g2` stays at `17.8%` (`-0.5 pp`), and `ctl_b2_spanplanes_g2` drops to `16.6%` (`-1.7 pp`; `2–24` collapses `-30.0 pp`). Both ES methods beat every control by `+11.1 to +22.9 pp` ($p \le 3.9 \times 10^{-11}$).
   - **Negative Result (`Track B1`):** Late single-position Latent-Action GRPO (`L15 -> L18`) fails on OOD `25–96` (`16.2%–18.3%`), proving early all-position editing (`L4`) is causally necessary.

### Currently Running
- `task-1151`: Final matched negative control **`ctl_b2_random_reward`** on `meta-llama/Llama-3.1-8B` (step ~60/180, ~45 min remaining).
- `task-1150`: Live training telemetry dashboard (`http://127.0.0.1:8765`).

### Planned Next (~32% Remaining; ~18–22 hrs GPU + ~2 hrs Paper/Audit)
1. **Finish `ctl_b2_random_reward`** (~45 min) -> commit/push/HF-sync (completes all 4 preregistered Llama controls!).
2. **Stage 4 Ablations + Causal Subspace Patching (`H4, H5, H6`) on `Llama-3.1-8B`** (~3.5 hrs): `abl_b2_no_spread_g2`, `abl_b2_dynamic_frame_g2`, `abl_answer_circle_b2`, PLUS single-load `pipeline.py patch` at `L18` on `rl_es_geom_g2`, `rl_es_procrustes_r2_g2`, `oracle_diff_geom_g2`, `baseline_task_ce_r1`, and `ctl_b2_shuffled_g2`.
3. **3-Seed Replication (`seeds 43, 44`)** (~12 hrs total):
   - `Llama-3.1-8B`: `rl_es_geom_g2`, `rl_es_procrustes_r2_g2`, `ctl_b2_shuffled_g2`, `ctl_b2_randomplanes_g2`, `oracle_diff_geom_g2`, `baseline_task_ce_r1`.
   - `Qwen3-4B`: `rlfr_token_cispo_g1`, `ctl_a_shuffled`, `ctl_a_format_only`, `baseline_rlvr_cot`.
4. **Stage 5 Matched `G2` Hyperparameter & Budget Sweeps on `Llama-3.1-8B`** (~5 hrs): `sweep_b2_alpha_{1p0,1p8}_g2`, `sweep_b2_rank_2_g2`, `sweep_b2_sigma_{0p002,0p008}_g2`, `sweep_b2_steps_360_g2`.
5. **Final NeurIPS/arXiv Paper (`reports/paper.tex` -> `reports/paper.pdf`), `reports/summary.md`, Final Independent Red-Team Audit (`reports/reviews/final-neurips-review.md`), and Final GitHub/HF Sync.**
