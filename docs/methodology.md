# Technical Methodology & Reproducibility Documentation

## 1. Core Pipeline Data Flow

When you execute the pipeline, data flows through five strictly separated stages:

1. **Screening (`pipeline.py screen`)**: Loads candidate Qwen text backbones (`Qwen/Qwen3.5-2B`, `Qwen/Qwen3.5-0.8B`, `Qwen/Qwen3-1.7B`) in `bfloat16` (stripping unused vision encoders on Qwen3.5), audits month tokenization (`" January"` .. `" December"`), evaluates zero-training direct and CoT base accuracy across sums `2–96`, and profiles layer-wise period-12 circular probe $R^2$ across all decoder blocks (distinguishing Qwen3.5's `linear_attention` Gated DeltaNet and `full_attention` layers).
2. **Leak-Free Probe Fitting (`pipeline.py probes`)**:
   - **G1 (Engels Period-12 Month Loop)**: Fit on 360 neutral non-arithmetic calendar sentences (`30` templates $\times$ `12` months, 80/20 template-grouped split) via Ridge and Engels Eq. (5) top-5 PCA circular regression.
   - **G2 (Feucht/Todd Fourier Rings)**: Fit on plain arithmetic `"{a}+{b}="` prompts via batched GPU Adam (TF32 disabled for determinism).
3. **Plane Freezing (`pipeline.py planes`)**: Measures base-model centroids, RMS radius $r_0$, pooled within-class RMS spread $\sigma_0$, and orthogonal Procrustes orientation $Q_0$ strictly on the 210 training prompts (`sum <= 24`). Builds norm-matched `random`, `span`, and `shuffled` (`SHUFFLE_SEED = 167000`) control planes with SHA-256 sidecars.
4. **Training & Evaluation (`run_single_experiment`)**: Trains Track B1 (Latent-Action GRPO), Track B2 (Antithetic ES on $-\mathcal{L}_{\text{geom}}$ and non-differentiable Procrustes $R^2$), Track A (Token-Space CISPO RLFR on frozen base activations vs. live student activations), negative controls, and supervised/RLVR baselines; streams live JSONL telemetry to the real-time FastAPI dashboard (`dashboard.py`); evaluates full 1,074-prompt accuracy, Procrustes $R^2$, reward-hacking diagnostics, and held-out WikiText perplexity.
5. **Causal Patching (`pipeline.py patch`)**: Tests sufficiency and necessity of the supervised circular subspace vs. top-$k$ SVD difference directions and synthetic per-variable means (Todd et al., Tables 6–7).

## 2. Anti-Leakage Guarantees Enforced in Code

- `data.carrier_values("sum", rows)` raises `PermissionError` unless `allow_answer_carrier=True` is explicitly passed.
- `tests/test_data.py` verifies disjointness between probe prompt sets and evaluation prompts.
- `tests/test_rl_math.py` verifies both the Causal-Masking Zero-Gradient Theorem and convergence of every RL trainer on a synthetic Transformer before touching pretrained LLM weights.
