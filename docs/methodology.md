# Technical methodology and reproducibility

This document describes *how* the pipeline works. Every number about results (accuracies, CIs, p-values, run counts, hyperparameters actually used) is generated into the [README](../README.md) by `scripts/build_reports.py` and is deliberately not repeated here. Terms are explained in the [glossary](glossary.md).

## 1. Pipeline stages

Data passes through five stages, each kept separate from the others. Models evaluated so far: Qwen3.5-2B (bf16, chat prompts), Qwen3-4B (4-bit NF4, chat prompts) and Llama-3.1-8B (4-bit NF4, raw prompts, no chat template). The edit and read layers of every run are in the generated table "Hyperparameters and runtime of every finished run" (README section "Reproducibility"), and the exact per-model commands in "Reproduce the finished runs", both in the README.

1. **Screening (`python -m rl_neural_geometry.pipeline screen`).**
   - Loads each candidate text backbone. For multimodal Qwen3.5 checkpoints, only the text config is instantiated, so the unused vision tower is never allocated (`model.load_text_backbone`).
   - Weights are loaded in bf16, or in 4-bit NF4 when bf16 would not fit in GPU memory with headroom (`model._needs_4bit_quantization`).
   - Checks that every month name encodes as a single token (`data.month_token_spec`).
   - Measures zero-training direct accuracy on all evaluation prompts and chain-of-thought accuracy on a fixed random subset.
   - Fits a period-12 circular probe at every decoder layer.
   - Output: `results/screening/model_screening.json`.
2. **Leak-free probe fitting (`pipeline probes`).**
   - **G1, the period-12 month circle** ([Engels et al., 2024](https://arxiv.org/abs/2405.14860)):
     - Fit on neutral, non-arithmetic calendar sentences (`data.NEUTRAL_MONTH_TEMPLATES` × twelve months) with a template-grouped train/test split.
     - Uses a ridge probe to $(\cos 2\pi m/12, \sin 2\pi m/12)$ and the Engels et al. Eq. 5 top-k PCA circular probe (`probes.py`).
   - **G2, the base-10 Fourier rings** ([Feucht et al., 2026](https://arxiv.org/abs/2605.01148); [Todd et al., 2026](https://arxiv.org/abs/2611.26832)):
     - Fit on plain `"{a}+{b}="` prompts with operands up to `--operand-max`, for the range of periods listed under `periods` in the probe summary.
     - The planes then use $T \in \{2, 5, 10, 20\}$ for G2, and $T = 12$ for the offset plane of G1.
   - Output: probe weights go to the cache directory (`RLNG_CACHE_DIR`); the summary goes to `results/probes/<model>_probe_summary.json`.
3. **Plane freezing (`pipeline planes`).**
   - Projects the base model's activations on the training prompts only (sums 2–24) onto each probe plane.
   - Freezes, per plane: the centroids, the RMS radius $r_0$, the pooled within-class RMS spread $\sigma_0$ and the Procrustes orientation $Q_0$ ([Schönemann, 1966](https://doi.org/10.1007/BF02289451)).
   - Builds norm-matched `random`, `span` and `shuffled` control planes; the shuffled mapping uses `probes.SHUFFLE_SEED`.
   - Plane sets:
     - **G1** (`g1_cal`): the calendar-sentence input-month plane plus the offset period-12 plane from the addition probes.
     - **G2** (`canonical`): the addition-probe planes.
     - **G1+G2**: the canonical set, where the input-month period-12 plane is whichever probe (calendar or addition) fits the base model's training prompts better (`pipeline.phase_build_planes`).
   - Output: planes go to the cache directory; a report goes to `results/planes/<model>_planes_report.json`.
4. **Training, evaluation, and causal patching (`scripts/run_suite.py` → `pipeline.run_single_experiment`; `pipeline patch`).**
   - The runner builds the configs (`build_suite_configs`, written to `configs/<model>_suite.jsonl`), loads the model once and runs each requested phase and config (supports multi-seed execution via `--seeds`).
   - Methods:
     - Track B1: latent-action GRPO, `trainers/rl_latent_grpo.py`
     - Track B2: antithetic ES on LoRA (`neg_geom_loss` fixed-frame, dynamic-frame, and coordinate-free non-differentiable `procrustes_r2`), `trainers/rl_es.py`
     - Track A: CISPO on chain-of-thought rollouts with the reward read through the frozen base model (`RLFR-Base`, ablated against live `RLFR-Student`) and a k3 KL penalty, `trainers/rl_token_rlfr.py`
     - the differentiable-geometry oracle (`oracle_diff_geom`) and supervised baselines (`baseline_task_ce`, `baseline_rlvr_cot`), `trainers/supervised.py` / `trainers/rl_token_rlfr.py`
   - Every trainer checkpoints atomically to `checkpoint_latest.pt` and resumes from it.
   - Evaluation covers all evaluation prompts: direct argmax over month tokens, and for chain-of-thought runs, the parsed final answer.
   - Also measured: Procrustes R² of every plane (including the emergent unsupervised `sum__p10` plane) on held-out prompts, OOD operand radii, reward-hacking diagnostics and WikiText-2 perplexity.
   - Outputs per run: `result.json`, `predictions.npz` (plus `cot_predictions.npz` and `cot_samples.json` for chain-of-thought), `geometry.json`, `telemetry.jsonl` and `adapter.safetensors`, under `results/<model>/<config_id>/seed_<n>/`.
5. **Causal subspace activation patching (`python -m rl_neural_geometry.pipeline patch`, H6).**
   - Implements [Todd et al. (2026)](https://arxiv.org/abs/2611.26832) Tables 6–7 (`patching.py`; `pipeline.phase_causal_patching`), executed across five `Llama-3.1-8B` donors (`rl_es_geom_g2`, `rl_es_procrustes_r2_g2`, `oracle_diff_geom_g2`, `baseline_task_ce_r1`, and negative control `ctl_b2_shuffled_g2`) at `L18`.
   - Captures base and donor residual states on all 1,074 prompts, computes the centered activation difference SVD on held-out sums `25`–`96`, and runs full-state, supervised-plane ($r=16$), sum-plane, random-orthonormal-control (3 seeds), top-$k$ SVD difference ($k \in \{1, 2, 4, 8, 16, 32\}$), synthetic per-`sum` / per-`offset` / per-`input_month` mean-vector, and donor-ablation patches.
   - Writes `patching_L<layer>.json` into each donor's run directory; `readme_blocks.hypotheses_block` and `readme_blocks.mechanistic_block` check H6 automatically.
6. **Reporting & manuscript generation (`scripts/build_reports.py`, CPU only).**
   - Rebuilds the scoreboards (`reporting.py`):
     - prompt-level percentile bootstrap CI on accuracy (seed-averaged prompt scores for multi-seed configs so prompts are never pseudo-replicated), and paired bootstrap CI on mean Δ vs. the matched base
     - exact McNemar test vs. the matched base on canonical seed 42
     - Holm–Bonferroni correction within each model
   - Rebuilds every per-model figure, summary graphic, GIF flipbook, poster, X/Twitter overview, architecture diagram, GitHub Pages explorer data (`docs/`), every generated block of `README.md`, and all LaTeX macros, `booktabs` tables, and publication figures (`paper_artifacts.py`) compiled into [reports/paper.pdf](../reports/paper.pdf).
   - `--check` exits non-zero if `README.md` is stale.

## 2. Anti-leakage guarantees enforced in code

- `data.carrier_values("sum", rows)` raises `PermissionError` unless `allow_answer_carrier=True` is passed explicitly, so a label-free training loop cannot read the answer.
- Every geometry target uses only input carriers (input month, offset).
- Ring statistics are fit on the base model's training prompts only.
- `tests/test_data.py` checks that the probe prompt sets and the evaluation prompts are disjoint.
- `tests/test_rl_math.py` checks:
  - the causal-masking zero-advantage property (a prompt-only reward gives zero GRPO advantage)
  - that every RL trainer converges on a synthetic model before any pretrained weights are touched

## 3. Statistics

| Quantity | Method | Code |
| :--- | :--- | :--- |
| Accuracy CI | percentile bootstrap over prompts ([Efron & Tibshirani, 1993](https://doi.org/10.1201/9780429246593)) | `evaluate.bootstrap_accuracy_ci` |
| CI on Δ vs. base | paired percentile bootstrap (same resampled prompts for both runs) | `evaluate.paired_bootstrap_delta_ci` |
| Significance vs. base | exact McNemar test on discordant pairs ([McNemar, 1947](https://doi.org/10.1007/BF02295996)) | `evaluate.paired_mcnemar_test` |
| Multiple comparisons | Holm–Bonferroni within each model's trained runs ([Holm, 1979](https://www.jstor.org/stable/4615733)); α as preregistered | `evaluate.holm_bonferroni` |

Direct-answer runs are compared with `base_direct` and chain-of-thought runs with `base_cot`. The preregistered thresholds for H1–H6 are in [reports/preregistration.md](../reports/preregistration.md). `readme_blocks.hypotheses_block` checks them in code.
