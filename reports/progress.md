# Progress Report

**Last Updated:** 2026-11-28 11:55 CET  
**Overall Completion:** ~30% (Core framework implemented & 11/11 tests passing; launching model screening)

## Completed
- [x] Preregistration, literature review, SOTA review, and planned run matrix committed & pushed to GitHub (`20f46d4`).
- [x] Implemented full modular framework in `src/rl_neural_geometry/` (Tracks A, B1, B2, differentiable & task CE baselines, leak-free G1/G2 probes, control plane builders, causal patching, reward-hacking diagnostics, live FastAPI dashboard, modular CLI pipeline).
- [x] Wrote and passed all 11/11 unit & synthetic-Transformer mathematical verification tests (`uv run pytest -v`, 0 warnings).
- [x] Completed Pre-Run Adversarial Self-Review (`reports/reviews/pre-run-review.md`) and implemented Fix #1 (`canonical_cot` base-CoT pre-answer frame calibration).
- [x] Pushing verified codebase to GitHub prior to running any pretrained LLM.

## In Progress
- [ ] Real-time training dashboard running at `http://127.0.0.1:8765`.
- [ ] Zero-training model screening on `Qwen/Qwen3.5-2B`, `Qwen/Qwen3.5-0.8B`, and `Qwen/Qwen3-1.7B` (VRAM, tokenization, base accuracy, CoT format rate, layer-wise G1 circle $R^2$, baseline perplexity).

## Next Up
1. Analyze screening results, lock `(edit_layer, supervise_layer)` from zero-training base probe $R^2$, fit leak-free G1 & G2 probes (`pipeline.py probes`), and freeze `canonical`, `canonical_cot`, `g1_cal`, `random`, and `span` planes (`pipeline.py planes`).
2. Train & evaluate main RL methods (Track B1 Latent-Action GRPO, Track B2 Antithetic ES + non-differentiable Procrustes $R^2$, Track A Token-Space CISPO RLFR) — single seed first alongside untrained base, pushing to GitHub & Hugging Face after every milestone.
3. Run controls, supervised/RLVR baselines, ablations, causal patching, multi-seed sweeps, interactive GitHub Pages site, and final paper (`reports/paper.pdf`).
