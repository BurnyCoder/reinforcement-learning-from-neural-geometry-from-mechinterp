# State-of-the-Art Review: Internal-Representation Supervision & Mechanistic RL (as of Nov 2026)

**Author:** Libor "Burny" Burian  
**Date:** 2026-11-28

---

## 1. Taxonomy of State-of-the-Art Methods (2024–2026)

Methods that leverage internal neural geometry or mechanistic interpretability to improve LLM behavior fall into five SOTA families:

| Family | Representative Work | Signal Type | Backprop Through Internals? | Supports Non-Differentiable Global Geometry? | Primary Vulnerability |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **1. Test-Time Manifold / Activation Steering** | Engels et al. ([2405.14860](https://arxiv.org/abs/2405.14860)), Wurgaft et al. ([2605.05115](https://arxiv.org/abs/2605.05115)), Sarfati et al. ([2602.02315](https://arxiv.org/abs/2602.02315)) | Inference-time vector/manifold shift | No | Yes | Insufficient alone to replicate weight-level fine-tuning (Todd et al. Sec. 3.3: `36.3% -> 37.3%`) |
| **2. Differentiable Geometric Supervision** | Todd et al. ([2611.26832](https://arxiv.org/abs/2611.26832)), RepE LoRA (Zou et al., [2310.01405](https://arxiv.org/abs/2310.01405)), ReFT (Wu et al., [2404.03592](https://arxiv.org/abs/2404.03592)) | Analytical differentiable loss on hidden states | **Yes** | No (must differentiate through fixed coordinates) | Requires exact differentiable objective & pinned frame; per-prompt loss collapses spread without $\mathcal{L}_{\text{spread}}$ |
| **3. Token-Space RL from Feature Rewards (RLFR)** | Prasad et al. ([2602.10067](https://arxiv.org/abs/2602.10067)), Qwen-Scope RL ([2605.11887](https://arxiv.org/abs/2605.11887)) | Scalar probe score on rollout activations | **No** (policy gradient on tokens) | Partially (per-rollout or group-level) | Zero gradient on fixed prompt tokens; vulnerable to probe evasion if evaluated on drifting student activations |
| **4. Verifiable Outcome RL (RLVR / GRPO / CISPO)** | DeepSeek-R1 ([2501.12948](https://arxiv.org/abs/2501.12948)), MiniMax-M1 CISPO ([2506.13585](https://arxiv.org/abs/2506.13585)), ScaleRL ([2510.13786](https://arxiv.org/abs/2510.13786)) | Binary 0/1 output answer correctness | No | N/A | Requires ground-truth output verifier; risk of shallow memorization / entropy collapse |
| **5. Backprop-Free Parameter / Latent RL (ES / PGPE)** | Qiu et al. ([2509.24372](https://arxiv.org/abs/2509.24372)), Hoy et al. ([2604.01499](https://arxiv.org/abs/2604.01499)), Ba et al. ([2608.27351](https://arxiv.org/abs/2608.27351)) | Scalar reward on perturbed weights / latent actions | **No** | **Yes** (exact Procrustes $R^2$, topology, spread) | Higher sample variance in high dimensions unless low-rank (LoRA) or antithetic variance-reduced |

---

## 2. State-of-the-Art Benchmarks on the Months Arithmetic Task

The current SOTA reference benchmark for output-free geometric supervision on calendar month arithmetic (`"Q: What month is {offset} months after {input}?\nA:"`, trained on sums `2..24`, evaluated on sums `2..96`, 1,074 prompts) is **Todd et al. ([arXiv:2611.26832](https://arxiv.org/abs/2611.26832))** on `Llama-3.1-8B`:

| Method (Llama-3.1-8B, Todd et al. 2026) | Output Labels? | Params | Sum `2–96` | Sum `2–24` (In-Range) | Sum `25–48` (Near OOD) | Sum `49–96` (Far OOD) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Base Model (`Llama-3.1-8B`) | No | 0 | 36.3% | 79.0% | 22.9% | 27.4% |
| Few-shot ICL (4 examples) | Yes (in-context) | 0 | 44.4% | 95.1% | 44.8% | 25.7% |
| Full Fine-Tuning (all layers) | Yes | 8.03B | 63.2% | 100.0% | 78.5% | 42.2% |
| Task CE LoRA (L4, rank 1 — matched) | Yes | 55K | 54.3 ± 4.2% | 100.0% | 68.2 ± 7.8% | 30.7 ± 4.2% |
| Task CE LoRA (L3, rank 8 — best) | Yes | 442K | 71.9% | 100.0% | 78.0% | 58.6% |
| **Geometry LoRA (L4, rank 1, `T={2,5,10,20}`)** | **No** | **55K** | **73.3 ± 4.1%** | **96.8 ± 0.7%** | **66.9 ± 7.1%** | **67.9 ± 3.8%** |
| Control: Random Subspace (8 planes) | No | 55K | 28.4% | — | — | — |
| Control: Shuffled Ring Targets | No | 55K | 10.2% | — | — | — |
| Control: Base-Model Centroids (no ideal ring) | No | 55K | 61.9 ± 1.9% | — | — | — |
| Control: Patching Fourier Planes Only (L18) | No | 0 | 37.3% | — | — | — |

**Key SOTA Takeaways Transferring Directly to Our Implementation:**
1. **Single-layer low-rank adapters (`rank=1..4` on early MLP layers)** generalize *far better* to `49–96` than full fine-tuning or multi-layer LoRAs (Table 2: L4 rank-1 `67.9%` vs. L0–17 MLP+Attn `48.8%` on `49–96`), AND a rank-1 MLP LoRA on `Qwen3.5-2B` has only **24,576 parameters**, making both **Latent-Action GRPO** and **Antithetic ES** remarkably sample-efficient!
2. **Spread preservation ($\mathcal{L}_{\text{spread}}$) is mandatory** whenever optimizing per-prompt distances (Eq. 13, Table 4: `-24.6 pp` collapse without it).
3. **Too many Fourier periods hurt** (Fig. 21): 4–5 periods peak, whereas supervising 10–98 periods degrades performance.
4. **In Token-Space RLFR**, running reward probes on **frozen base-model activations** + **CISPO (clip `4.0`) + batch variance normalization + KL $\beta=0.02$** is the 2026 SOTA recipe for preventing probe evasion and policy collapse ([arXiv:2602.10067](https://arxiv.org/abs/2602.10067), [arXiv:2510.13786](https://arxiv.org/abs/2510.13786)).

---

## 3. Open Scientific Questions Addressed by This Project

1. **Can pure RL (scalar geometric reward, zero backprop through geometry/model internals) match differentiable geometric supervision?** No prior work has tested RL directly against Todd et al.'s differentiable geometric oracle on the same circular months task.
2. **Does Token-Space RLFR work on geometric manifolds (not just 1D factuality probes), or does it trigger Geometric Reward Hacking?** Evaluating CoT rollouts on a circular geometry probe tests whether RL discovers genuine reasoning trajectories that sharpen internal circles vs. degenerate keyword-stuffing hacks.
3. **Does the Engels period-12 month circle (`G1`) or the Feucht/Todd base-10 Fourier rings (`G2`)—or their union (`G1+G2`)—provide a stronger RL reward signal in `Qwen3.5`?** Unlike Llama-3.1-8B (pure Transformer), `Qwen3.5-2B` uses a hybrid Gated DeltaNet (`linear_attention`) + `full_attention` architecture whose cyclic arithmetic representations have never been mapped or geometrically RL-trained.
4. **Can RL uniquely exploit non-differentiable global geometric rewards (Procrustes $R^2$)?** Unlike gradient-based fixed-frame coordinate matching, ES/RL can directly maximize scale- and rotation-invariant Procrustes $R^2$ without pinning arbitrary coordinates.
