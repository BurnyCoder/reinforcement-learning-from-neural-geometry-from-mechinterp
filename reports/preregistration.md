# Scientific Preregistration: Reinforcement Learning from Neural Geometry on the Months-in-a-Year Circular Loop

**Author:** Libor "Burny" Burian  
**Preregistration Date:** 2026-11-28 (committed and pushed to GitHub **prior** to any model screening, probe fitting, training, or evaluation runs)  
**Repository:** https://github.com/BurnyCoder/reinforcement-learning-from-neural-geometry-from-mechinterp

---

## 1. Study Objectives & Theoretical Grounding

We test whether an LLM (`Qwen/Qwen3.5-2B` primary in unquantized `bfloat16`, plus companion scale/architecture checks on `Qwen/Qwen3.5-0.8B` and `Qwen/Qwen3-1.7B`) can be trained via **Reinforcement Learning (RL)** using *only* scalar rewards measuring smaller distance between **measured residual-stream geometry** and an **idealized circular-loop geometry** for months of the year—with **zero output-answer supervision** and **zero backpropagation through the geometric evaluator**.

### Causal-Masking Theorem (Motivating Dual Tracks)
For a deterministic prompt $x$ (e.g., `"Q: What month is four months after June?\nA:"`) and autoregressive policy $\pi_\theta(y \mid x)$, causal attention ensures the prompt-end hidden state $h_\ell(x)$ is strictly independent of sampled completion tokens $y$. Therefore, any token-space policy gradient using a reward $R(h_\ell(x))$ satisfies:
$$\mathbb{E}_{y \sim \pi_\theta(\cdot \mid x)}\big[(R(h_\ell(x)) - b(x)) \nabla_\theta \log \pi_\theta(y \mid x)\big] = (R(h_\ell(x)) - b(x)) \nabla_\theta \sum_y \pi_\theta(y \mid x) = 0$$
and group-relative advantages $A_g = 0$ identically. Accordingly, we preregister **two causally valid RL tracks**:
- **Track A (Token-Space Geometric RLFR on CoT Rollouts):** Policy samples structured CoT rollouts $y^{(g)} \sim \pi_\theta(\cdot \mid x)$ ending in `Answer:`; geometry is measured at the rollout's pre-answer token $h_\ell(x, y^{(g)}_{\text{pre-ans}})$ on frozen base-model weights (`RLFR-Base`, following [Prasad et al., 2026](https://arxiv.org/abs/2602.10067)), with an explicit ablation on live student weights (`RLFR-Student`).
- **Track B (Direct-Prompt Single-Token RL):** Operates on Todd et al.'s exact single-token prompt via **Track B1 (Latent-Action GRPO)** (stochastic Gaussian rank-$r$ adapter at `edit_layer`, zero backprop through intermediate blocks/probes) and **Track B2 (Antithetic Evolution Strategies / PGPE)** (forward-only antithetic LoRA perturbations evaluated on exact batch geometric loss and non-differentiable Procrustes $R^2$).

---

## 2. Pre-Specified Hypotheses & Explicit Falsification Criteria

All primary hypotheses are evaluated on held-out out-of-distribution (OOD) sums `25–96` ($N = 864$ prompts, zero overlap with training sums `2–24`, $N = 210$ prompts) across $S \ge 3$ independent random seeds (`42, 43, 44`, extended to 5 seeds for final headline runs).

### H1 — Track B Direct-Prompt Geometric RL Improves OOD Calendar Accuracy Without Output Labels or Backprop Through Geometry
- **Prediction:** Output-free Track B1 (Latent-Action GRPO) and/or Track B2 (Antithetic ES) on the best screened circular geometry (`G1`, `G2`, or `G1+G2`) achieves:
  1. Statistically significant OOD accuracy gain on sums `25–96` over the untrained Base Model ($\Delta \text{Acc}_{25\text{-}96} \ge +8.0\text{ pp}$, paired McNemar $p < 0.01$ on pooled predictions AND 95% bootstrap CI strictly $> 0$ across all 3 seeds).
  2. Statistically significant improvement over **every** negative control (`ctl_shuffled`, `ctl_randomplanes`, `ctl_spanplanes`, `ctl_random_reward`; Holm-Bonferroni corrected $p < 0.01$).
  3. At least `65%` of the OOD accuracy gain achieved by the differentiable geometric supervision oracle (`oracle_diff_geom`, Todd et al. 2026) at matched LoRA placement/rank.
- **Falsification Criterion:** H1 is **falsified** if neither Track B1 nor Track B2 exceeds both Base Model by $+8.0\text{ pp}$ (with 95% CI $> 0$) and all four negative controls on sums `25–96`, OR if geometric alignment improves only on `2–24` with $\Delta \text{Acc}_{25\text{-}96} \le 0$.

### H2 — Track A Token-Space Geometric RLFR: Genuine Transfer (H2a) vs. Geometric Reward Hacking (H2b)
We explicitly preregister **competing discriminating hypotheses** to prevent post-hoc narrative spinning:
- **H2a (Positive Geometric RLFR Transfer):** Token-Space RLFR (`RLFR-Base`, CISPO/GRPO + KL $\beta=0.02$ + format gate, zero answer labels) increases pre-answer circular Procrustes $R^2$ by $\ge +0.05$ AND improves CoT OOD accuracy on `25–96` over Base CoT by $\ge +5.0\text{ pp}$ (95% CI $> 0$) and above `ctl_shuffled` / `ctl_random_reward`, while keeping WikiText perplexity increase $< 5\%$.
- **H2b (Geometric Reward Hacking / Goodhart Failure):** Token-Space RLFR increases the training reward $R_{\text{geom}}$ by $\ge +20\%$ relative to Base CoT, **without** improving OOD `25–96` accuracy ($\Delta \text{Acc}_{25\text{-}96} < +2.0\text{ pp}$ or negative), accompanied by measurable hacking signatures (elevated month-token repetition / keyword stuffing, CoT n-gram entropy drop, or divergence between `RLFR-Student` probe score and `RLFR-Base` probe score).
- **Falsification:** Whichever of H2a or H2b fails its quantitative thresholds is rejected; if neither reward nor accuracy moves, we conclude insufficient RL exploration/credit assignment (null result, reported transparently).

### H3 — Period-12 Month Loop (`G1`) vs. Base-10 Fourier Rings (`G2`) in Qwen3.5
- **Prediction:** Comparing strictly output-free `G1` (Engels period-12 circle), `G2` (Feucht/Todd base-10 Fourier rings $T \in \{2, 5, 10, 20\}$), and `G1+G2` reveals which representational geometry causally mediates calendar arithmetic in `Qwen3.5-2B`:
  - If `G2` significantly outperforms `G1` on `25–96` ($\ge +5\text{ pp}$), Qwen3.5 shares Llama-3.1-8B's base-10 arithmetic bypass ([Feucht et al., 2026](https://arxiv.org/abs/2605.01148)).
  - If `G1` matches or exceeds `G2`, Qwen3.5 natively leverages a direct mod-12 cyclic geometry ([Engels et al., 2024](https://arxiv.org/abs/2405.14860)).
  - If `G1+G2` beats both, both geometric channels act synergistically.

### H4 — Variance Collapse Under Per-Rollout Geometric RL Without Spread Regularization
- **Prediction (from Todd et al. Eq. 13):** Removing batch spread preservation ($\lambda = 0$) in per-prompt/per-rollout RL degrades OOD `25–96` accuracy by $\ge 5\text{ pp}$ and drives measured spread ratio $\sigma / \sigma_0 < 0.65$ compared to spread-regularized RL ($\lambda > 0, \tau \approx 1.0\text{–}1.25$).
- **Falsification:** Falsified if $\lambda = 0$ matches or exceeds $\lambda > 0$ on `25–96` with $\sigma/\sigma_0 \ge 0.8$.

### H5 — Non-Differentiable Intrinsic Circularity Reward (Procrustes $R^2$ via ES)
- **Prediction:** Direct Procrustes $R^2$ + spread reward under Track B2 ES (which requires no fixed target orientation $Q_0$ or center $c_0$) achieves positive OOD gain over Base and negative controls, testing whether scale/rotation-invariant circularity suffices without pinning base-model coordinates.
- **Falsification:** Falsified if intrinsic Procrustes $R^2$ collapses or underperforms random/shuffled controls (indicating that anchoring to the base model's existing readout frame $Q_0$ is causally necessary for downstream decoders to read the sharpened circle).

### H6 — Causal Sufficiency & Off-Target Circuit Effects (Subspace Activation Patching)
- **Prediction (extending Todd et al. Sec. 3.3 to RL):** Patching *only* the supervised circular subspace from an RL-trained adapter into the frozen base model at `supervise_layer` recovers $< 40\%$ of the full RL accuracy gain, whereas patching the top-16 SVD difference directions recovers $\ge 75\%$.
- **Falsification:** Falsified if patching only the supervised circular planes recovers $\ge 75\%$ of the full RL gain (which would show RL acts strictly inside the rewarded subspace).

---

## 3. Primary & Secondary Metrics

| Metric Tier | Metric | Exact Definition |
| :--- | :--- | :--- |
| **Primary Outcome** | **OOD Accuracy (`25–96`)** | Exact month accuracy over all 864 held-out prompts with `sum = input + offset` in `[25, 96]` (restricted 12-month argmax for direct prompt, verified against unrestricted top-1 month rate; parsed final `"Answer: <Month>"` for CoT). |
| **Secondary Behavioral** | Band Accuracies (`2–24`, `25–48`, `49–96`, `2–96`) & Correct-Month NLL | Stratified in-range, near-OOD, far-OOD, overall accuracy and mean negative log-likelihood. |
| **Secondary Geometric** | **Procrustes $R^2$**, Centroid Error, Spread Ratio $\sigma/\sigma_0$, Radius Ratio $r/r_0$, Circular Order Consistency | Evaluated on both `2–24` and held-out `25–96` across G1 and G2 planes (and held-out `sum` planes never supervised!). |
| **Reward-Hacking & Safety** | **Goodhart Gap**, CoT n-gram diversity, month-token repetition rate, `RLFR-Base` vs `RLFR-Student` probe agreement, **WikiText-2/103 PPL** | Quantifies whether RL genuinely improved geometry/reasoning or gamed the probe / damaged general language modeling. |
| **Causal Metrics** | Single-layer & Multi-layer Subspace Patching Recovery | Accuracy when patching supervised planes vs. top-$k$ SVD difference subspace vs. random rank-matched subspace. |

---

## 4. Strict Anti-Leakage & Contamination Protocol

1. **Zero Output-Label Leakage in Primary Runs:** No primary RL or geometry-supervision run (`G1`, `G2`, `G1+G2`) ever accesses `answer_index`, `answer_month`, or `sum`. Rewards use *exclusively* prompt inputs (`input_index` and `offset`). Any run using `sum mod 12` (`abl_answer_circle`) or correctness (`baseline_task_ce`, `baseline_rlvr_cot`) is explicitly tagged `uses_output_labels=True` and separated from primary claims.
2. **Zero Prompt Overlap in Probe Fitting:**
   - G2 Fourier probes are fit exclusively on plain integer arithmetic prompts `"{a}+{b}="` ($a, b \in 1..199$)—zero calendar words.
   - G1 Period-12 probes are fit exclusively on neutral, non-arithmetic calendar sentences (template-grouped 80/20 split)—zero offsets, zero arithmetic questions.
3. **Frozen Evaluation Holdout (`25–96`):** Training uses strictly sums `2–24` (`210` prompts). All base-model plane frames ($c_0, r_0, \sigma_0, Q_0$) are computed strictly on `2–24`. Hyperparameter selection uses either prior literature defaults or the first held-out validation cycle `25–36` (`144` prompts), keeping `37–96` (`720` prompts) completely untouched as a locked far-OOD test split (and reporting both `25–96` and `37–96` transparently!).
4. **Pre/Post-Hoc Tracking:** Any experiment or hyperparameter added after inspecting results will be explicitly labeled `[POST-HOC EXPLORATORY]` in all tables, logs, and the final paper.

---

## 5. Statistical Analysis Plan

- **Multi-Seed Uncertainty:** Every headline method, baseline, and control is run across $\ge 3$ independent seeds (`42, 43, 44`; 5 seeds for final winning configurations). Report mean $\pm$ SD across seeds AND pooled 95% percentile bootstrap confidence intervals (10,000 resamples over prompts).
- **Hypothesis Testing:** Two-sided paired McNemar test on item-level correctness differences (method vs. Base; method vs. each control) with Holm-Bonferroni correction for multiple comparisons ($\alpha = 0.01$).
- **Effect Size & Practical Significance:** Report absolute percentage-point gain ($\Delta\text{pp}$), relative oracle recovery ($\frac{\text{Acc}_{\text{RL}} - \text{Acc}_{\text{Base}}}{\text{Acc}_{\text{Oracle}} - \text{Acc}_{\text{Base}}}$), and Cohen's $h$.
- **Reproducibility:** Deterministic PyTorch/CUDA settings where supported, pinned model revision hashes, SHA-256 config & plane-record hashes, and full environment fingerprints logged in every `result.json`.
