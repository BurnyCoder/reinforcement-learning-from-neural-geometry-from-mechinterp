# Literature Review: Neural Geometry, Circular Month Representations, and Reinforcement Learning from Internal Features

**Author:** Libor "Burny" Burian  
**Date:** 2026-11-28  
**Scope:** Foundational literature underlying *Reinforcement Learning from Neural Geometry on the Months-in-a-Year Circular Loop*. Every claim, number, and equation below is verified directly against the full text of the cited papers and official companion repositories.

> **arXiv Retrieval Notice:** Full texts of `arXiv:2405.14860`, `arXiv:2602.10067`, and `arXiv:2611.26832` were retrieved via the `literature-search-arxiv` skill in compliance with [arXiv API Terms of Use](https://info.arxiv.org/help/api/index.html). Individual paper licenses (`CC BY 4.0` for `2405.14860` and `2602.10067`; arXiv non-exclusive license for `2611.26832`) apply.

---

## 1. Conceptual Overview: From Descriptive Neural Geometry to Active RL Supervision

Research in mechanistic interpretability has evolved through three distinct phases:
1. **Discovery of Linear & Multi-Dimensional Representational Geometry**: Showing that LLMs internally organize semantic, spatial, temporal, and numerical concepts into clean geometric manifolds—including circular loops for days/months and helices for numbers ([Goodfire, *The World Inside Neural Networks*](https://www.goodfire.com/research/the-world-inside-neural-networks); [Engels et al., 2024/2025](https://arxiv.org/abs/2405.14860); [Kantamneni & Tegmark, 2025](https://arxiv.org/abs/2502.00873); [Feucht et al., 2026](https://arxiv.org/abs/2605.01148)).
2. **Differentiable Geometric Supervision**: Demonstrating that directly backpropagating a loss pulling measured internal representations toward an idealized target geometry improves downstream task accuracy *without* output-level labels ([Todd et al., Nov 2026](https://arxiv.org/abs/2611.26832)).
3. **Reinforcement Learning from Internal Features (RLFR)**: Replacing external verifiers or expensive LLM judges with scalar reward signals extracted from frozen internal representation probes inside an RL policy-optimization loop ([Prasad et al., Feb 2026](https://arxiv.org/abs/2602.10067)).

Our research sits directly at the intersection of (2) and (3): **training an LLM by RL where the scalar reward measures proximity between measured internal neural geometry and an idealized circular loop for months of the year**, without backpropagating through the geometry objective and without output-answer supervision.

---

## 2. Core Cited Papers (Full-Text Synthesis)

### 2.1 Goodfire: *The World Inside Neural Networks*
- **Source:** [https://www.goodfire.com/research/the-world-inside-neural-networks](https://www.goodfire.com/research/the-world-inside-neural-networks)
- **Core Thesis:** Rather than acting as unstructured black boxes or purely 1D linear superposition spaces, deep neural networks form structured internal geometric manifolds mirroring real-world structure—closed circular loops for cyclic temporal concepts (days of the week, months of the year), helices for counting/arithmetic, HSL surfaces for color, and phylogenetic manifolds in biological models.
- **Implication for Control:** Mapping these curved manifolds enables *intentional design*—such as manifold steering ([Wurgaft et al., 2026, arXiv:2605.05115](https://arxiv.org/abs/2605.05115)), belief-manifold interventions ([Sarfati et al., 2026, arXiv:2602.02315](https://arxiv.org/abs/2602.02315)), and geometric training signals—rather than relying solely on trial-and-error prompting or output-only supervision.

---

### 2.2 Engels et al. (2024 / ICLR 2025): *Not All Language Model Features Are One-Dimensionally Linear*
- **Citation:** Joshua Engels, Eric J. Michaud, Isaac Liao, Wes Gurnee, Max Tegmark. [arXiv:2405.14860](https://arxiv.org/abs/2405.14860) (v3, Feb 27, 2025; ICLR 2025). Companion code: [JoshEngels/MultiDimensionalFeatures](https://github.com/JoshEngels/MultiDimensionalFeatures).
- **Theoretical Formulation (Sec. 3):** Challenges the 1D Linear Representation Hypothesis by formalizing *irreducible multi-dimensional features* $\mathbf{f}: \mathcal{T} \to \mathbb{R}^{d_f}$ that cannot be affinely decomposed into statistically independent components (measured by minimal mutual information *separability index* $S(\mathbf{f}) = \min_{\mathbf{R}} I(\mathbf{a}; \mathbf{b})$, Eq. 2) or disjoint lower-dimensional supports (*$\epsilon$-mixture index* $M_\epsilon(\mathbf{f})$, Eq. 3). Generalizes superposition to $\mathbf{x}_{i,l}(t) = \sum_i \mathbf{V}_i \mathbf{f}_i(t)$ with pairwise $\delta$-orthogonal matrices $\mathbf{V}_i \in \mathbb{R}^{d \times d_{\mathbf{f}_i}}$ (Hypothesis 2, capacity bounds in Appendix A Theorem 1).
- **Unsupervised Discovery via SAE Clustering (Sec. 4):** Clustering Sparse Autoencoder dictionary vectors by cosine similarity (spectral clustering on GPT-2 layer 7; graph $k=2$, $\tau=0.5$ on Mistral 7B layer 8) automatically discovers irreducible 2D circular features for **days of the week**, **months of the year** (12-gon loop, with season tokens lying between corresponding months in Mistral 7B Fig. 15), and **years of the 20th century** (Fig. 1, Fig. 14–15). In PCA space, component 1 often acts as an intensity/radius axis (forming a cone) while components 2–3 trace the circle.
- **Months Modular Arithmetic Task & Causal Interventions (Sec. 5 & App. I–K):**
  - Prompt template: `"Let's do some calendar math. {num_months} months from {start_month} is"` for 12 months $\times$ durations $1..12$ (144 prompts).
  - Baseline accuracy (Table 1): Llama 3 8B `143/144`, Mistral 7B `125/144`, GPT-2 `10/144`.
  - **Circular Subspace Probe (Eq. 5):** Projects activations onto top-$k$ PCA directions $\mathbf{W}_{i,l} \in \mathbb{R}^{k \times d}$ ($k=5$) and fits a linear map $\mathbf{P} \in \mathbb{R}^{2 \times k}$ to the period-12 unit circle:
    $$\mathbf{P} = \arg\min_{\mathbf{P}' \in \mathbb{R}^{2 \times k}} \sum_{\mathbf{x}_{i,l}^j} \left\| \mathbf{P}' \mathbf{W}_{i,l} \mathbf{x}_{i,l}^j - \big[\cos(2\pi \alpha / 12),\, \sin(2\pi \alpha / 12)\big] \right\|_2^2$$
  - **Causal Subspace Patching (Eq. 6–7):** Replacing the circular projection with $\texttt{circle}(\alpha_{j'})$ while average-ablating the orthogonal complement nearly matches full-layer patching across early layers (Fig. 6), and off-distribution $(r, \theta)$ sweeps confirm angular encoding (Fig. 7).
  - **Circuit Structure & Output Circle (App. J–K):** MLPs process input $\alpha$ and duration $\beta$ on their respective tokens; attention heads copy them to the final token around layers 15–17 (Llama 3 8B / Mistral 7B); late MLPs (layers 20–25) compute the answer $\gamma$, which via **Explanation via Regression (EVR)** subtracting one-hot $\alpha, \beta$ also forms a clear period-12 circle (Fig. 23–25).
- **Direct Relevance to Our Study:** Motivates **Geometry G1** (idealized period-12 month circular loop) and our PCA/circular-probe extraction and causal patching checks.

---

### 2.3 Kantamneni & Tegmark (2025) & Feucht et al. (2026): *Fourier Helices and Base-10 Addition in Cyclic Reasoning*
- **Kantamneni & Tegmark (Feb 2025):** *Language Models Use Trigonometry to Do Addition*, [arXiv:2502.00873](https://arxiv.org/abs/2502.00873). Shows GPT-J, Pythia-6.9B, and Llama-3.1-8B represent integers as a **generalized helix** combining a linear magnitude direction with periodic trigonometric features (periods $T \in \{2, 5, 10, 100\}$) and compute $a+b$ via a geometric "Clock" algorithm. Earlier foundational work on Fourier features in modular addition grokking includes [Liu et al. (2022)](https://arxiv.org/abs/2205.10343), [Nanda et al. (2023a, arXiv:2301.05217)](https://arxiv.org/abs/2301.05217), [Zhong et al. (2024, arXiv:2306.17844)](https://arxiv.org/abs/2306.17844), and [Zhou et al. (2024, arXiv:2406.03445)](https://arxiv.org/abs/2406.03445).
- **Feucht et al. (May 2026):** *Arithmetic in the Wild: Llama uses Base-10 Addition to Reason About Cyclic Concepts*, [arXiv:2605.01148](https://arxiv.org/abs/2605.01148) (Goodfire & Northeastern; companion repo [goodfire-ai/arithmetic-wild](https://github.com/goodfire-ai/arithmetic-wild)).
  - **Surprising Mechanistic Finding:** On cyclic calendar prompts (*"What month is six months after August?"*), Llama-3.1-8B does **not** solve multi-cycle arithmetic purely on a native mod-12 circle. Instead, it maps the month to an integer, executes **base-10 addition** via a shared ~28-neuron MLP addition module at layer 18 using Fourier periods $T \in \{2, 5, 10, \dots\}$, and maps the base-10 sum back to the cyclic month!
  - **Probe Transfer Protocol:** Linear sine/cosine Fourier probes trained solely on plain arithmetic prompts `"{a}+{b}="` ($a, b \in \{1, \dots, 199\}$, 39,601 prompts) directly read out `input-month`, `offset`, and `sum` on calendar prompts—providing a completely leak-free readout subspace.

---

### 2.4 Todd et al. (Nov 2026): *Neural Geometry as a Learning Signal*
- **Citation:** Eric Todd, Tal Haklay, Nikhil Prakash, Matthew Finlayson, Michael Hanna, Fenil R. Doshi, Daniel Wurgaft, Thomas McGrath, Owen Lewis, David Bau, Jack Merullo, Ekdeep Singh Lubana, Matthew Kowal, Thomas Fel, Atticus Geiger. [arXiv:2611.26832](https://arxiv.org/abs/2611.26832) (v1, Nov 19, 2026). Companion code: [goodfire-ai/geometric-supervision](https://github.com/goodfire-ai/geometric-supervision).
- **Core Question:** Can aligning an intermediate residual-stream subspace to an idealized geometric target improve downstream task behavior **without any output-level supervision**?
- **Task 1 — Months Arithmetic (Sec. 3 & App. A):**
  - Prompt: `"Q: What month is {offset} months after {input}?\nA:"` with American English number words (`"one"`, ..., `"ninety-five"`).
  - Data splits: Training grid $X_{\text{sum} \le 24}$ (`210` prompts, sums `2..24`); Evaluation grid $X_{\text{sum} \le 96}$ (`1,074` prompts, sums `2..96` = 8 full cycles, testing OOD generalization on `25-48` and `49-96`).
  - Supervision setup: Rank-1 MLP LoRA (`gate_proj`, `up_proj`, `down_proj`, scaling $s=2.0$, ~55K params) at **layer 4**, supervised at **layer 18** final-token residual stream across 8 Fourier planes ($\{\text{input-month}, \text{offset}\} \times T \in \{2, 5, 10, 20\}$, effective dim $k=14$ since $\sin(2\pi v/2)=0$). Trained 200 full-batch AdamW steps ($\text{lr}=2\times 10^{-3}$, weight decay $0.01$, grad clip $1.0$).
  - **Exact Geometric Loss (Eqs. 1–5, 8–9):**
    - Ideal unit ring $u_v = (\cos(2\pi v/T), \sin(2\pi v/T))$ centered & unit-RMS normalized; aligned once to base-model per-value centroids $\hat{\mu}_v(\theta_0)$ by orthogonal Procrustes $Q_0 \in O(2)$ (no scaling); fixed targets $\mu_v = \bar{\mu}_c(\theta_0) + \alpha_r r_0 Q_0 u_v$ ($\alpha_r = 1.45$).
    - Total loss averaged across planes:
      $$\mathcal{L}_{\text{geometry}} = \underbrace{\frac{1}{|V_c|} \sum_{v \in V_c} \frac{\|\hat{\mu}_v(\theta) - \mu_v\|_2^2}{r_0^2}}_{\mathcal{L}_{\text{mean}}} + \lambda \underbrace{\left(\frac{\sigma_c(\theta)}{\sigma_c(\theta_0)} - \tau\right)^2}_{\mathcal{L}_{\text{spread}}}$$
      with $\tau = 1.25$, $\lambda = 0.3$, and pooled within-value RMS spread $\sigma_c(\theta) = \big(\frac{1}{|X|} \sum_{v, x \in X_v} \|\phi(h_x(\theta)) - \hat{\mu}_v(\theta)\|_2^2\big)^{1/2}$.
  - **Headline Empirical Results on Llama-3.1-8B (Tables 1–5, 8–9, 3 seeds):**
    - **Base Model:** `36.3%` overall (`[2, 24]`: `79.0%`, `[25, 48]`: `22.9%`, `[49, 96]`: `27.4%`).
    - **Task CE LoRA (best: L3, r=8, 442K params):** `71.9%` overall (`[2, 24]`: `100.0%`, `[25, 48]`: `78.0%`, `[49, 96]`: `58.6%`).
    - **Task CE LoRA (matched: L4, r=1, 55K params):** `54.3 ± 4.2%` (`[2, 24]`: `100.0%`, `[25, 48]`: `68.2%`, `[49, 96]`: `30.7%`).
    - **Geometry LoRA (L4, r=1, 55K params, ZERO output loss):** **`73.3 ± 4.1%`** overall (`[2, 24]`: `96.8 ± 0.7%`, `[25, 48]`: `66.9 ± 7.1%`, `[49, 96]`: **`67.9 ± 3.8%`**). Outperforms matched Task LoRA on `61/85` layer×rank pairs overall and `73/85` pairs on far-OOD `[37, 96]` (`47.3%` vs. `35.8%`, Table 3).
    - **Negative Controls (App. A.3.2):** Random 8 orthonormal planes: `28.4%`; Shuffled value-to-angle assignment on real Fourier planes: `10.2%`.
    - **Alternate Geometry Ablations (Table 5):** Direct regression (`45.9%`), evenly spaced line (`60.5%`), scaled base-model centroids (`61.9%`), vs. idealized circles (`73.3%`).
    - **Per-Prompt Variance Collapse Theorem (App. A.3.1, Eq. 13 & Table 4):** Per-prompt MSE decomposes exactly as $\mathcal{L}_{\text{prompt}} = \sum_v \frac{|X_v|}{|X|}\frac{\|\hat{\mu}_v - \mu_v\|^2}{r_0^2} + \frac{\sigma_c(\theta)^2}{r_0^2}$. Without the spread term ($\lambda=0$), per-prompt supervision collapses within-value spread and drops accuracy by **24.6 pp** (`69.6% -> 45.0%`); adding $\mathcal{L}_{\text{spread}}$ ($\lambda \in [0.3, 3.0]$) rescues it to `68.7%–69.6%`.
    - **Causal Patching Discovery (Sec. 3.3, Tables 6–7):** Patching only the supervised Fourier plane coordinates at layer 18 recovers almost nothing (`36.3% -> 37.3%`), whereas patching the top-16 SVD difference directions recovers `68.9%` (mostly encoding a cleaner `sum` representation, `60.5%` via per-sum mean patching). Thus geometric supervision induces beneficial off-target circuit improvements beyond the directly supervised subspace!
    - **Off-Target Safety (Table 8):** Zero degradation on WikiText-103 (`7.75` ppl), FineWeb (`0.709` bpb), MMLU (`65.5%` vs `65.4%`), and GSM8K (`52.0%` vs `52.5%`).
- **Task 2 — Linebreaking (Sec. 4 & App. B):** Supervising a 3D character-count helix ($T=155$) at layer 5 improves linebreaking error from `13.5` to `7.3` chars (Task LoRA `4.6` chars; base-model centroids `9.0`; random subspace `10.6`), confirming generality across manifolds.

---

### 2.5 Prasad et al. (Feb 2026): *Features as Rewards: Scalable Supervision for Open-Ended Tasks via Interpretability (RLFR)*
- **Citation:** Aaditya Vikram Prasad, Connor Watts, Jack Merullo, Dhruvil Gala, Owen Lewis, Thomas McGrath, Ekdeep Singh Lubana (Goodfire AI). [arXiv:2602.10067](https://arxiv.org/abs/2602.10067) (v3, Feb 18, 2026).
- **Core Paradigm:** Transforms interpretability probes trained on internal model representations into cheap, dense, well-calibrated **scalar reward functions for RL** on open-ended tasks where deterministic verifiers do not exist and LLM judges are prohibitively expensive.
- **Instantiation & Empirical Results (Sec. 3–4):** Operationalized on `Gemma-3-12B-IT` for hallucination reduction on `Longfact++`:
  - Uses localization + classification probes (attention/transformer probes on layers 20 & 30) to flag candidate hallucinations, and retraction/correction probes to grade sampled self-interventions.
  - Reduces hallucinations by **58%** end-to-end (with Best-of-32; `31%` without inlining, `10%` pure policy reduction) at **~90× lower compute cost** than Gemini 2.5 Pro with web search (`$3,818` vs `$344,064`), while preserving all 10 standard benchmarks (Table 1) and blind preference parity (`50.9%` win rate, Table 17).
- **Critical RL Engineering & Anti-Reward-Hacking Principles (Sec. 3.3, 5.2, App. C):**
  1. **Frozen Base Teacher Activations (`π_teacher = π_base`, Fig. 2 & Sec. 5.2):** During RL training, reward probes are evaluated on the **frozen base model's activations** of the student's sampled rollouts—NOT on the student's live drifting activations! This prevents the student from shifting its latent space to evade/hack the probe ([Bailey et al., 2024, arXiv:2412.09565](https://arxiv.org/abs/2412.09565)), yet probe ordering still transfers cleanly to the student's activations at test time (Fig. 9c).
  2. **Composite Rubric Gating (Sec. 3.4, App. C.1.5–C.1.6):** Multiplies/gates probe reward with format/legibility checks (`-0.2` for malformed/overlong outputs, `0` for non-substantive/meta outputs) to prevent degenerate reward hacking.
  3. **ScaleRL + CISPO Optimization (App. C.1.6–C.3):** Group mean-centering, dropping zero-advantage-variance groups, **batch-level** (not per-group) variance normalization, **CISPO** clipped importance sampling ([Chen et al., 2025a, arXiv:2506.13585](https://arxiv.org/abs/2506.13585); [Khatri et al., 2025, arXiv:2510.13786](https://arxiv.org/abs/2510.13786)) with clip ceiling `4.0`, k1 KL estimator ([Shah et al., 2025, arXiv:2512.21852](https://arxiv.org/abs/2512.21852)) with `kl_weight = 0.02`, AdamW weight decay `0.01`, and FP32 `lm_head`.

---

## 3. Supporting 2025–2026 Literature: Backprop-Free RL (ES), Policy Optimization, and Qwen3.5 Interpretability

- **Evolution Strategies (ES) as Backprop-Free LLM RL:**
  - [Qiu et al. (2025/ICML 2026), *Evolution Strategies at Scale: LLM Fine-Tuning Beyond Reinforcement Learning*, arXiv:2509.24372](https://arxiv.org/abs/2509.24372): Demonstrates full-parameter ES fine-tuning of billion-parameter LLMs (Qwen & Llama families) using only forward-pass scalar rewards, showing high stability and lower reward-hacking susceptibility.
  - [Hoy et al. (COLM 2026), *Matching Accuracy, Different Geometry: Evolution Strategies vs GRPO in LLM Post-Training*, arXiv:2604.01499](https://arxiv.org/abs/2604.01499): Shows ES and GRPO reach matching task accuracy via nearly orthogonal parameter updates that remain linearly mode-connected.
  - [Ba et al. (Aug 2026), *Understanding Evolution Strategies for LLM Reasoning: Broader Reasoning Coverage than GRPO*, arXiv:2608.27351](https://arxiv.org/abs/2608.27351): Shows population-based ES avoids GRPO's entropy collapse and preserves broader diversity.
  - Foundational PGPE / ES RL papers: [Sehnke et al. (2010)](https://doi.org/10.1016/j.neunet.2009.12.004) and [Salimans et al. (2017, arXiv:1703.03864)](https://arxiv.org/abs/1703.03864) (antithetic sampling + centered rank normalization).
- **ScaleRL & CISPO:** [Khatri et al. (Oct 2025, arXiv:2510.13786)](https://arxiv.org/abs/2510.13786) and [MiniMax-M1 (Chen et al., Jun 2025, arXiv:2506.13585)](https://arxiv.org/abs/2506.13585): Detaching clipped importance weights preserves gradients on rare/high-entropy reasoning tokens and yields higher asymptotic RL ceilings than standard clipped GRPO.
- **Qwen3.5 Hybrid Architecture & Interpretability:**
  - `Qwen/Qwen3.5-2B` & `Qwen/Qwen3.5-0.8B` (released Feb 2026, Apache 2.0): Hybrid architecture interleaving 3 Gated DeltaNet (`linear_attention`) blocks per 1 `full_attention` block (`full_attention_interval = 4`, 24 layers total, `hidden_size = 2048` for 2B and `1024` for 0.8B).
  - **Qwen-Scope** ([arXiv:2605.11887](https://arxiv.org/abs/2605.11887), May 2026): Releases open SAEs for Qwen3 / Qwen3.5 (`Qwen/SAE-Res-Qwen3.5-2B-Base-W32K-L0_50`) and demonstrates using sparse internal features in post-training SFT and RL pipelines.
- **Methodological Best Practices:** Grounded in [Lipton & Steinhardt (2018, arXiv:1807.03341)](https://arxiv.org/abs/1807.03341), [Lones (2021, arXiv:2108.02497)](https://arxiv.org/abs/2108.02497), [Neel Nanda's Research Process](https://www.lesswrong.com/s/5GT3yoYM9gRmMEKqL), [John Schulman's Opinionated Guide to ML Research](http://joschu.net/blog/opinionated-guide-ml-research.html), and the [NeurIPS Paper Checklist](https://neurips.cc/public/guides/PaperChecklist).

---

## 4. Identified Research Gap & Exact Novelty of Our Study

| Dimension | Engels et al. (2024) | Todd et al. (Nov 2026) | Prasad et al. RLFR (Feb 2026) | **This Work (RLNG)** |
| :--- | :---: | :---: | :---: | :---: |
| **Target Structure** | Period-12 Month Circle | Base-10 Fourier Rings ($T \in \{2,5,10,20\}$) | 1D Factuality / Uncertainty Probes | **Both G1 (Period-12 Loop) & G2 (Fourier Rings)** |
| **Learning Mechanism** | Descriptive / Patching only | Differentiable backprop through $\mathcal{L}_{\text{geom}}$ | Token-space RL (ScaleRL/CISPO) | **Both Track A (Token RLFR) & Track B (Latent-Action GRPO + Antithetic ES)** |
| **Requires Diff. Geometry Evaluator?** | N/A | **Yes** | No (scalar reward) | **No (enables non-diff. Procrustes $R^2$ RL)** |
| **Output Answer Supervision?** | N/A | No (input & offset only) | No external verifier at RL time | **No (strictly output-free primary runs)** |
| **Model Architecture** | GPT-2, Mistral 7B, Llama 3 8B | Llama-3.1-8B (Pure Transformer) | Gemma-3-12B-IT (Pure Transformer) | **Qwen3.5 (Hybrid Gated DeltaNet + Full Attn) + Qwen3 Pure Transformer check** |
| **Causal Masking / Reward Hacking Analysis** | Patching only | Patching + Controls (no RL hacking) | Frozen base teacher + KL | **Proves single-token RL impossibility; compares Frozen-Base vs Live-Student RLFR & Goodhart gap** |
