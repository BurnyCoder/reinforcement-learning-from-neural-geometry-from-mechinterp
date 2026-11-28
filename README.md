# Reinforcement Learning from Neural Geometry on the Months-in-a-Year Circular Loop

**Author:** Libor "Burny" Burian  
**Date:** 2026-11-28  
**Status:** Preregistration Complete — Entering Core Implementation & Screening  
**Interactive Explorer (GitHub Pages):** *(will deploy from `docs/` upon first results)*  
**Hugging Face Adapters:** [BurnyCoder/rl-neural-geometry-months-adapters](https://huggingface.co/BurnyCoder/rl-neural-geometry-months-adapters)  
**Hugging Face Results:** [BurnyCoder/rl-neural-geometry-months-results](https://huggingface.co/datasets/BurnyCoder/rl-neural-geometry-months-results)

---

## Plain-Language Summary (For a Layman)

Inside a modern language model, concepts aren't stored as random lists of numbers—they form **geometric shapes**. For example, the twelve months of the year (*January* through *December*) arrange themselves in a **circle**, just like a clock face ([Goodfire, *The World Inside Neural Networks*](https://www.goodfire.com/research/the-world-inside-neural-networks); [Engels et al., 2024](https://arxiv.org/abs/2405.14860)). When a model makes mistakes on calendar math (*"What month is 37 months after August?"*), its internal circle is often messy or distorted.

Recently, researchers showed two remarkable things:
1. You can fix a model's calendar mistakes by **directly pulling its messy internal circle toward an ideal mathematical circle**—without ever telling the model the right answer ([Todd et al., Nov 2026](https://arxiv.org/abs/2611.26832)).
2. You can train a model using **Reinforcement Learning (RL)** where the "score" (reward) comes from reading the model's own internal brain signals instead of checking its final answer ([Prasad et al., Feb 2026](https://arxiv.org/abs/2602.10067)).

**What this project tests:** Instead of directly pushing weights with exact calculus through the internal circle, **can we train a modern Qwen3.5 language model purely by Reinforcement Learning—simply rewarding it whenever its internal representation of months sits closer to an ideal circular loop—and see whether it generalizes to much harder calendar math it never trained on?** We also test whether RL genuinely fixes the model's reasoning or cheats ("reward hacking") by repeating month names to fool the geometry meter.

---

## Technical Summary (For ML & Mechanistic Interpretability Researchers)

This repository implements and rigorously evaluates **Reinforcement Learning from Neural Geometry (RLNG)** on calendar modular arithmetic (`"Q: What month is {offset} months after {input}?\nA:"`, trained strictly on `sum <= 24` [210 prompts], evaluated out-of-distribution on `sum in [25, 96]` [864 held-out prompts; 1,074 total]) using **`Qwen/Qwen3.5-2B`** (unquantized `bfloat16` text decoder, hybrid 18 Gated DeltaNet `linear_attention` + 6 `full_attention` layers) alongside **`Qwen/Qwen3.5-0.8B`** and **`Qwen/Qwen3-1.7B`** cross-scale/architecture checks.

### Key Scientific Novelty
1. **Causal-Masking Resolution via Dual RL Tracks:** We note that under standard autoregressive masking on Todd et al.'s single-token prompt, sampling completions $y \sim \pi_\theta(\cdot \mid x)$ cannot alter prompt-end activations $h_\ell(x)$, yielding identically zero token-space RL advantage ($A_g = 0$). We resolve this by designing and head-to-head comparing:
   - **Track A — Token-Space Geometric RLFR (CISPO/GRPO on CoT Rollouts):** Directly synthesizes [RLFR (arXiv:2602.10067)](https://arxiv.org/abs/2602.10067) with [Geometric Supervision (arXiv:2611.26832)](https://arxiv.org/abs/2611.26832). Measures geometry on the rollout's pre-answer token via **frozen base-model activations** (`RLFR-Base`, preventing probe drift) + format gate + k1 KL penalty ($\beta = 0.02$), with an explicit ablation on live student activations (`RLFR-Student`) and an automated **Goodhart / Reward-Hacking Diagnostic Suite**.
   - **Track B — Direct-Prompt Black-Box / Latent-Action RL (Zero CoT):** Directly matches Todd et al.'s single-token prompt with zero backpropagation through the transformer or geometry evaluator via:
     - **Track B1 (Latent-Action GRPO):** Stochastic low-rank Gaussian adapter at `edit_layer` ($\Delta h = s B a$, $a \sim \mathcal{N}(A x, \sigma^2 I)$) optimized via group-relative policy gradient + analytic Gaussian KL penalty.
     - **Track B2 (Antithetic Evolution Strategies / PGPE):** Forward-only antithetic LoRA perturbations ($\theta \pm \sigma \epsilon_k$) optimizing exact batch $-\mathcal{L}_{\text{geom}}$ and **non-differentiable global Procrustes $R^2$**.
2. **Period-12 Month Loop (`G1`) vs. Base-10 Fourier Rings (`G2`):** Directly compares the native cyclic month circle ([Engels et al., arXiv:2405.14860](https://arxiv.org/abs/2405.14860)) against base-10 arithmetic Fourier rings ($T \in \{2, 5, 10, 20\}$, [Feucht et al., arXiv:2605.01148](https://arxiv.org/abs/2605.01148); [Todd et al., arXiv:2611.26832](https://arxiv.org/abs/2611.26832)) and their combination (`G1+G2`)—strictly output-free (`input-month` & `offset` only)—plus an isolated `sum mod 12` answer-circle ablation.
3. **Full Causal & Statistical Rigor:** Preregistered hypotheses ([reports/preregistration.md](reports/preregistration.md)), four negative falsification controls (shuffled ring, random planes, span-scrambled planes, random scalar reward), supervised/RLVR upper-bound baselines, variance-collapse ablations ($\lambda=0$), single/multi-layer causal activation patching, off-target WikiText perplexity checks, and multi-seed bootstrap CIs + paired McNemar tests.

---

## Architecture & Data Flow

```mermaid
flowchart LR
    subgraph Splits["Leak-Free Data Splits"]
        ADD["{a}+{b}= Prompts\n(39,601 addition)\nG2 Fourier Probes"]
        CAL["Neutral Calendar Prompts\n(360 non-math)\nG1 Period-12 Probes"]
        TR["Train Prompts\nsum 2..24 (N=210)\nNo Output Labels"]
        EV["Held-Out OOD Eval\nsum 25..96 (N=864)\nFull 2..96 (N=1074)"]
    end

    subgraph Oracle["Frozen Base Geometry Reference"]
        BASE["Frozen Qwen3.5-2B\n(bfloat16 text backbone)"]
        PROBES["Frozen Linear Probes\nG1 (T=12) & G2 (T={2,5,10,20})"]
        RING["Idealized Circular Targets\nProcrustes-Aligned to Base\n(c0, r0, sigma0, Q0)"]
        BASE --> PROBES --> RING
    end

    subgraph Trainers["RL & Baseline Trainers"]
        B1["Track B1: Latent-Action GRPO\n(Stochastic LoRA at edit_layer)"]
        B2["Track B2: Antithetic ES / PGPE\n(Batch -L_geom & Procrustes R^2)"]
        A1["Track A: Token-Space RLFR\n(CoT Rollouts -> CISPO + KL)"]
        BASELINES["Baselines & Controls\nDiff. Geom | Task CE | RLVR\nShuffled | Random | Span"]
    end

    subgraph Eval["Evaluation, Causal Patching & Visualization"]
        METRICS["OOD Acc (25-96), 95% CIs,\nMcNemar, Procrustes R^2"]
        PATCH["Causal Activation Patching\n& Goodhart/PPL Audit"]
        DASH["Live Dashboard + GitHub Pages\n+ Scientific Paper (PDF)"]
    end

    ADD --> PROBES
    CAL --> PROBES
    TR --> B1 & B2 & A1 & BASELINES
    RING --> B1 & B2 & A1 & BASELINES
    B1 & B2 & A1 & BASELINES --> METRICS & PATCH
    EV --> METRICS & PATCH
    METRICS & PATCH --> DASH
```

---

## Evaluation Scoreboard *(Preregistered — Awaiting Empirical Runs)*

> *No training or evaluation runs have been executed yet. All hypotheses, controls, metrics, and falsification criteria are locked in [reports/preregistration.md](reports/preregistration.md) and [reports/planned-runs.md](reports/planned-runs.md) prior to obtaining any results. Live results tables, labeled 2D/3D circular-manifold plots, output examples, and error bars will populate here after each milestone.*

| Category | Run ID | Output Labels? | Sum `2–24` (In-Range) | Sum `25–48` (Near OOD) | Sum `49–96` (Far OOD) | **Sum `25–96` (Primary OOD)** | Sum `2–96` (All) | Procrustes $R^2$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Untrained Base | `base_direct` | No | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* |
| Untrained Base (CoT) | `base_cot` | No | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* |
| Main #1 (Track B1) | `rl_latent_grpo_g12` | **No** | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* |
| Main #2 (Track B2) | `rl_es_geom_g12` | **No** | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* |
| Main #2b (Non-Diff $R^2$) | `rl_es_procrustes_r2` | **No** | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* |
| Main #3 (Track A RLFR) | `rlfr_token_cispo_g12` | **No** | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* |
| Control (Shuffled) | `ctl_b1_shuffled` | No | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* |
| Control (Random Planes) | `ctl_b1_randomplanes` | No | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* |
| Control (Span-Scrambled) | `ctl_b1_spanplanes` | No | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* |
| Oracle (Diff. Geometry) | `oracle_diff_geom_g12` | **No** | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* |
| Baseline (Task CE LoRA) | `baseline_task_ce_r1` | Yes | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* |
| Baseline (Outcome RLVR) | `baseline_rlvr_cot` | Yes | *pending* | *pending* | *pending* | *pending* | *pending* | *pending* |

---

## Features & Technologies

- **Models:** `Qwen/Qwen3.5-2B` (primary, `bfloat16` text backbone), `Qwen/Qwen3.5-0.8B`, `Qwen/Qwen3.5-2B-Base`, `Qwen/Qwen3-1.7B` (`transformers>=5.0`, PyTorch 2.11 + CUDA 12.8).
- **RL & Optimization:** Custom lightweight hook-based LoRA (`safetensors`), Latent-Action GRPO, Antithetic Evolution Strategies (PGPE with centered rank normalization), Token-Space RLFR (CISPO/GRPO + frozen base teacher + k1 KL penalty), atomic resumable checkpointing.
- **Mechanistic Interpretability:** Batched Fourier probing (`a+b=`), template-grouped Period-12 month circular probing, orthogonal Procrustes $R^2$ & circular order metrics, single- & multi-layer subspace activation patching, SVD difference-subspace analysis, Goodhart reward-hacking diagnostics.
- **Monitoring & Visualization:** Real-time local web training dashboard (FastAPI + live animated 2D month-circle alignment & reward/KL curves), static interactive GitHub Pages explorer (`docs/`), publication-quality Matplotlib/Plotly figures, and full LaTeX/PDF paper (`reports/paper.pdf`).

---

## Installation & Quick Start

Requires Python 3.12, [`uv`](https://docs.astral.sh/uv/), and an NVIDIA GPU supporting CUDA 12.8+ (tested on RTX 5070 8 GB VRAM).

```powershell
git clone https://github.com/BurnyCoder/reinforcement-learning-from-neural-geometry-from-mechinterp.git
cd reinforcement-learning-from-neural-geometry-from-mechinterp

# Optional: keep large model/activation caches on a secondary drive
$env:RLNG_CACHE_DIR = "D:\rl-neural-geometry-cache"
$env:HF_HOME = "D:\rl-neural-geometry-cache\hf_home"

uv sync --extra dev --python 3.12
uv run pytest -v
```

*(Full CLI commands for `screen`, `probes`, `planes`, `train`, `eval`, `patch`, `dashboard`, and `build-site` will be documented as `src/rl_neural_geometry/pipeline.py` is implemented.)*

---

## Repository Layout

- `src/rl_neural_geometry/`: Modular framework (`config.py`, `data.py`, `model.py`, `geometry.py`, `probes.py`, `trainers/`, `evaluate.py`, `patching.py`, `diagnostics.py`, `dashboard.py`, `pipeline.py`).
- `tests/`: Comprehensive unit & synthetic-circle mathematical verification tests.
- `reports/`:
  - [literature-review.md](reports/literature-review.md) & [state-of-the-art-review.md](reports/state-of-the-art-review.md)
  - [preregistration.md](reports/preregistration.md) & [planned-runs.md](reports/planned-runs.md)
  - [plan.md](reports/plan.md) & [progress.md](reports/progress.md)
  - `experiments/` (cumulative & per-experiment logs and learnings)
  - `reviews/` (pre-run, mid-point, and final NeurIPS-style adversarial self-reviews)
  - `paper.pdf` & `summary.md` (final scientific manuscript)
- `results/`: Raw JSON/NPZ outputs, trained lightweight LoRA adapters (`.safetensors`), and figures.
- `docs/`: Documentation and interactive GitHub Pages result explorer.

---

## References & Sources

1. Goodfire. *The World Inside Neural Networks*. https://www.goodfire.com/research/the-world-inside-neural-networks
2. Engels, J., Michaud, E. J., Liao, I., Gurnee, W., & Tegmark, M. (2024/2025). *Not All Language Model Features Are One-Dimensionally Linear*. ICLR 2025. [arXiv:2405.14860](https://arxiv.org/abs/2405.14860) | [GitHub](https://github.com/JoshEngels/MultiDimensionalFeatures)
3. Todd, E., Haklay, T., Prakash, N., ..., & Geiger, A. (2026). *Neural Geometry as a Learning Signal*. [arXiv:2611.26832](https://arxiv.org/abs/2611.26832) | [GitHub](https://github.com/goodfire-ai/geometric-supervision)
4. Prasad, A. V., Watts, C., Merullo, J., Gala, D., Lewis, O., McGrath, T., & Lubana, E. S. (2026). *Features as Rewards: Scalable Supervision for Open-Ended Tasks via Interpretability*. [arXiv:2602.10067](https://arxiv.org/abs/2602.10067)
5. Feucht, S., Haklay, T., Bhalla, U., ..., & Geiger, A. (2026). *Arithmetic in the Wild: Llama uses Base-10 Addition to Reason About Cyclic Concepts*. [arXiv:2605.01148](https://arxiv.org/abs/2605.01148)
6. Kantamneni, S., & Tegmark, M. (2025). *Language Models Use Trigonometry to Do Addition*. [arXiv:2502.00873](https://arxiv.org/abs/2502.00873)
7. Khatri, D., Madaan, L., et al. (2025). *The Art of Scaling Reinforcement Learning Compute for LLMs (ScaleRL)*. [arXiv:2510.13786](https://arxiv.org/abs/2510.13786)
8. Qiu, X., et al. (2025/2026). *Evolution Strategies at Scale: LLM Fine-Tuning Beyond Reinforcement Learning*. [arXiv:2509.24372](https://arxiv.org/abs/2509.24372)
9. Hoy, W., Wang, B., Pan, X., et al. (2026). *Matching Accuracy, Different Geometry: Evolution Strategies vs GRPO in LLM Post-Training*. [arXiv:2604.01499](https://arxiv.org/abs/2604.01499)
10. Qwen Team (2026). *Qwen-Scope: Turning Sparse Features into Development Tools for Large Language Models*. [arXiv:2605.11887](https://arxiv.org/abs/2605.11887)

---

## To-Do Roadmap

- [x] Literature review, SOTA review, and timestamped preregistration
- [ ] Push preregistration to GitHub (prior to any empirical results)
- [ ] Implement core modular `src/rl_neural_geometry/`, unit tests, and live training dashboard
- [ ] Run zero-training Qwen3.5 / Qwen3 model screening and freeze G1/G2 probes & planes
- [ ] Train & evaluate Track B1 (Latent-Action GRPO), Track B2 (Antithetic ES + Procrustes $R^2$), and Track A (Token-Space RLFR)
- [ ] Run falsification controls, supervised/RLVR baselines, ablations, causal patching, and multi-seed sensitivity sweeps
- [ ] Deploy interactive GitHub Pages explorer (`docs/`) and compile final paper (`reports/paper.pdf`) + NeurIPS red-team review
