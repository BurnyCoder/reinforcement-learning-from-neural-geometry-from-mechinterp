# Master Research Plan: Reinforcement Learning from Neural Geometry on the Months-in-a-Year Circular Loop

**Author:** Libor "Burny" Burian  
**Date Initialized:** 2026-11-28  
**Last Updated:** 2026-12-18 (Core empirical suite completed — 58 full `N = 1,074` runs + 5 H6 causal patching suites + 7-model screen + compiled 22-page `reports/paper.pdf`; 5 remaining Stage 5 sensitivity sweeps explicitly postponed)  
**Repository:** https://github.com/BurnyCoder/reinforcement-learning-from-neural-geometry-from-mechinterp  
**Hugging Face Adapters:** https://huggingface.co/BurnyCoder/rl-neural-geometry-months-adapters  
**Hugging Face Results:** https://huggingface.co/datasets/BurnyCoder/rl-neural-geometry-months-results  
**Completed Deliverables:** [reports/paper.pdf](paper.pdf) · [reports/summary.md](summary.md) · [reports/progress.md](progress.md) · [reports/reviews/final-neurips-review.md](reviews/final-neurips-review.md) · [reports/experiments/experiments.md](experiments/experiments.md)

> **Execution Status Note (2026-12-18):** Steps 1–11 below have been executed through full 3-seed replications on all headline configurations, all matched negative controls, H4/H5 ablations, radius-clamping discovery, and 5 H6 causal subspace activation patching suites at `L18`, resulting in **58 complete `N = 1,074` runs** across `Qwen/Qwen3.5-2B` (10 runs, bf16), `Qwen/Qwen3-4B` (17 runs, 4-bit NF4), and `meta-llama/Llama-3.1-8B` (31 runs + 5 `patching_L18.json` suites, 4-bit NF4), plus the 7-model zero-training screening. Per our preregistered Phase 0 screening findings (readout-circuit threshold on `Qwen3.5-2B` and low untrained direct accuracy on `< 4B` models), headline multi-seed replications and causal patching focused on `Llama-3.1-8B` (Track B) and `Qwen3-4B` (Track A). Five remaining Stage 5 `Llama-3.1-8B` hyperparameter sweeps (`alpha=1.8`, `rank=2`, `sigma=0.002/0.008`, `steps=360`) were explicitly postponed for future compute (with checkpoint preserved in `RLNG_CACHE_DIR`). The original Nov 28 plan is preserved verbatim below for preregistration provenance.

---

## 1. Domain & Research Question

Can **Reinforcement Learning (RL)** train an LLM using *only* a scalar reward measuring proximity between **measured internal neural geometry** and an **idealized circular-loop geometry** for months of the year—with **no output-answer supervision** and **no backpropagation through the geometric loss**—to both sharpen internal circular representations and improve out-of-distribution (OOD) calendar arithmetic accuracy (`"Q: What month is {offset} months after {input}?\nA:"`)?

This synthesizes:
- Goodfire (*The World Inside Neural Networks*): https://www.goodfire.com/research/the-world-inside-neural-networks
- Engels et al. (2024, ICLR 2025, [arXiv:2405.14860](https://arxiv.org/abs/2405.14860)): Circular representations of days of the week and months of the year.
- Feucht et al. (2026, [arXiv:2605.01148](https://arxiv.org/abs/2605.01148)) & Kantamneni & Tegmark (2025, [arXiv:2502.00873](https://arxiv.org/abs/2502.00873)): Base-10 Fourier helices in LLM addition and cyclic reasoning.
- Todd et al. (Nov 2026, [arXiv:2611.26832](https://arxiv.org/abs/2611.26832)): *Neural Geometry as a Learning Signal* (differentiable output-free geometric supervision).
- Prasad et al. (Feb 2026, [arXiv:2602.10067](https://arxiv.org/abs/2602.10067)): *Features as Rewards (RLFR)* (frozen-base internal probes as scalar RL rewards with ScaleRL/CISPO + KL penalty $\beta=0.02$).

---

## 2. Two Complementary RL Tracks (Resolving the Causal-Masking Constraint)

Under standard autoregressive causal masking, sampling different output tokens $y^{(g)} \sim \pi_\theta(\cdot \mid x)$ on Todd et al.'s single-token prompt does not change the prompt's final-token hidden state $h_\ell(x)$; hence token-space policy gradient has identically zero advantage ($A_g = 0$). We resolve this rigorously via two complementary tracks:

1. **Track A — Token-Space Geometric RLFR (GRPO / CISPO on CoT Rollouts)**:
   - Model generates concise structured reasoning rollouts $y^{(g)} \sim \pi_\theta(\cdot \mid x)$ ending in `Answer:`.
   - Geometry is measured at the pre-answer token of $y^{(g)}$ (causally dependent on the generated CoT!), evaluated on **frozen base model activations** (`RLFR-Base`, matching `arXiv:2602.10067` Fig. 2 to prevent probe drift) and ablated against **live student activations** (`RLFR-Student`).
   - Uses group-mean centering, zero-variance group filtering, batch-level variance normalization, CISPO clipped importance sampling (ceiling `4.0`), format gate, and token-level KL penalty ($\beta = 0.02$).
   - Explicitly audits for **Geometric Reward Hacking** (Goodhart gap, repetition/month-keyword stuffing, perplexity preservation).

2. **Track B — Direct-Prompt Black-Box / Latent-Action RL (Single-Token Prompt, Zero CoT)**:
   - **Track B1 (Latent-Action GRPO)**: Stochastic rank-$r$ Gaussian policy at `edit_layer` ($\Delta h = s \cdot B a$, $a \sim \mathcal{N}(A x, \sigma^2 I)$) updated by group-relative policy gradient + analytic Gaussian KL penalty using only forward-pass scalar geometric rewards from `supervise_layer` (zero backprop through intermediate blocks or geometry evaluator).
   - **Track B2 (Antithetic Evolution Strategies / PGPE)**: Antithetic LoRA parameter perturbations $\theta \pm \sigma \epsilon_k$ evaluated forward-only against exact batch-level geometric rewards ($-\mathcal{L}_{\text{geom}}$ and **non-differentiable global Procrustes $R^2$**).

---

## 3. Idealized Circular Geometries Compared

- **G1 (Engels Period-12 Month Loop)**: Regular 12-gon unit circle ($\cos(2\pi m/12), \sin(2\pi m/12)$) probed from neutral non-arithmetic calendar sentences (zero leakage).
- **G2 (Todd / Feucht Multi-Period Fourier Rings)**: Fourier rings at $T \in \{2, 5, 10, 20\}$ (and $+T=12$) on `input-month` and `offset`, probed strictly on plain `"{a}+{b}="` arithmetic prompts (zero month overlap).
- **G1+G2 Combined**: Joint circular + Fourier ring supervision.
- **Separate Answer-Circle Ablation**: Explicitly isolated ablation rewarding the `sum mod 12` circle (labeled non-output-free, never conflated with output-free primary runs).

---

## 4. Target Models & Hardware Strategy

- **Hardware**: Local NVIDIA GeForce RTX 5070 Laptop (8 GB VRAM, CUDA 12.8+), 32 GB RAM, `D:\rl-neural-geometry-cache\` (520 GB free).
- **Primary Model**: `Qwen/Qwen3.5-2B` (text decoder backbone in pure unquantized `bfloat16`, 24 layers, `hidden_size=2048`, hybrid 18 `linear_attention` Gated DeltaNet + 6 `full_attention` layers).
- **Companion Models**: `Qwen/Qwen3.5-0.8B` (`bfloat16` fast multi-seed sweeps & scale comparison), `Qwen/Qwen3.5-2B-Base` (base vs. post-trained), and `Qwen/Qwen3-1.7B` (pure-Transformer cross-architecture check).

---

## 5. Strict Execution Order

1. Environment setup, arXiv paper downloads, full reading of all cited papers.
2. Literature review (`reports/literature-review.md`) & SOTA review (`reports/state-of-the-art-review.md`) + fact check.
3. Timestamped preregistration (`reports/preregistration.md`), run matrix (`reports/planned-runs.md`), detailed `README.md` -> **push to GitHub before any results exist**.
4. Implement modular `src/rl_neural_geometry/`, `tests/`, real-time training dashboard -> run `pytest` -> push to GitHub.
5. Pre-run adversarial methodology review (`reports/reviews/pre-run-review.md`) + zero-training model screening & probe/plane fitting -> push.
6. Train & evaluate main RL methods (Track B1, Track B2, Track A — single seed first with untrained base/random controls) -> push to GitHub & HF after each run.
7. Mid-point fact-check & scientific audit (`reports/reviews/midpoint-review.md`).
8. Train & evaluate falsification controls (`ctl_shuffled`, `ctl_randomplanes`, `ctl_spanplanes`, `ctl_random_reward`) -> push after each.
9. Train & evaluate supervised/RLVR baselines (`oracle_diff_geom`, `baseline_task_ce`, `baseline_rlvr_cot`) -> push after each.
10. Run ablations (G1 vs G2 vs G1+G2, answer-circle, dynamic Procrustes, no-spread, KL sweep, DeltaNet vs Full-Attn placement, `RLFR-Student` vs `RLFR-Base`, `<think>` mode, cross-scale/architecture) + causal activation patching + multi-seed (3–5 seeds) sensitivity sweeps -> push after each.
11. Build interactive GitHub Pages explorer (`docs/`), compile complete scientific paper (`reports/paper.pdf`, authored by Libor "Burny" Burian) + `reports/summary.md` + experiment/learning logs, run final NeurIPS-style red-team review (`reports/reviews/final-neurips-review.md`), and publish final state to GitHub & HuggingFace.
