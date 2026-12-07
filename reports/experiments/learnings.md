# Cumulative Scientific & Engineering Learnings

**Last Updated:** 2026-12-07

---

## Learning 1 — Chat-Template vs. Raw Prompting on Qwen3.5 Thinking Models
- **Issue:** Initial screening of `Qwen/Qwen3.5-2B` on raw Todd et al. `"Q: What month is ...?\nA:"` gave `6.2%` accuracy (below 8.3% chance) because `Qwen3.5-2B` is a chat/thinking model that emitted `\n\n<think>\nThinking Process:...` instead of a month token.
- **Root Cause Verification:** Weight loading was verified exact (`missing: 0, unexpected: 0`). Testing `apply_chat_template(..., add_generation_prompt=True, enable_thinking=False)` immediately jumped direct `top1_is_month_rate` to **`100.0%`** (`2–24 = 37.6%`, `25–96 = 10.1%`) with `leading_space=False` (every month name is a single token), and `CoT format_rate` to **`98.8%`**.
- **Comparison with Base Checkpoint:** `Qwen/Qwen3.5-2B-Base` (raw mode) had only `9.9%` top-1 month rate and `10.0%` (`2–24`) / `8.9%` (`25–96`) accuracy zero-shot, confirming `Qwen/Qwen3.5-2B` (chat, `enable_thinking=False`) as the cleanest primary model.

## Learning 2 — Hybrid Architecture Mechanistic Discovery: The Layer 15 Full-Attention Routing Cliff
- **Discovery:** Across ALL 24 layers of both `Qwen/Qwen3.5-2B` and `Qwen/Qwen3.5-0.8B` (3:1 Gated DeltaNet `linear_attention` : `full_attention`), neutral-calendar period-12 month circles exist from layer 0 (`G1 R² = 0.981–0.995`), yet transfer to the months-task final generation token stays near zero (`0.02–0.19`) through `L14` (`linear_attention`) and then jumps discontinuously at **`L15` (`full_attention`)** (`0.144 -> 0.807` on `2B`, `0.057 -> 0.731` on `0.8B`).
- **Implication:** In hybrid SSM/DeltaNet + Attention LLMs, `full_attention` layers act as discrete long-range operand-routing hubs. This directly motivated placing `supervise_layer = 16` (immediately post-routing, with `L17–L23` still available for downstream sum/mod-12 readout) and `b1_edit_layer = 15` for Track B1 single-position editing.

## Learning 3 — Prompt-Ordered Operand-Slot Binding (8.3× Alignment Gain)
- **Issue Diagnosed Before Training:** On `Qwen/Qwen3.5-2B`, mapping `a -> input-month` and `b -> offset` (from plain `"a+b="`) produced surprisingly weak base transfer on the months task (`offset__p10 R² = 0.035`, `offset__p2 R² = 0.001`).
- **Hypothesis & Test:** Because the prompt `"What month is {offset} months after {input}?"` presents `{offset}` *first* and `{input}` *second*, we tested prompt-ordered binding (`a -> offset`, `b -> input-month`) strictly on base `2–24` activations (zero output labels).
- **Result:** Mean `p2/p5/p10/p20` transfer jumped **7.7× at `L15`** (`0.061 -> 0.467`) and **8.3× at `L16`** (`0.052 -> 0.433`; e.g., `input-month__p2 = 0.879`, `offset__p2 = 0.614`, `input-month__p10 = 0.577`, `offset__p10 = 0.355`). We automated zero-training slot alignment in `pipeline.py:phase_build_planes` so every model uses its native binding without leakage.

## Learning 4 — Exact Frozen-Prefix Suffix Caching (~15× Speedup)
- **Bottleneck:** Re-running `L0..L16` for every rollout in Track B1 (`L15 -> L16`) took `7.9s/step` (~26 min/run).
- **Solution:** Implemented architecture-agnostic `build_prefix_cache` / `run_cached_suffix` in `model.py` using `register_forward_pre_hook(..., with_kwargs=True)` to cache frozen inputs entering `start_layer` and per-layer routing kwargs (`attention_mask`, `position_embeddings`). Verified `< 1e-6` exact equivalence in `tests/test_rl_math.py`, cutting Track B1 runtime from ~26 min to ~2 min per 200-step run.

## Learning 5 — Geometric-vs-Behavioral Dissociation in Late-Layer Single-Position RL (Stage 1A)
- **Finding:** Track B1 Latent-Action GRPO (`L15 -> L16`, single-position last-token policy) achieved **strong OOD geometric generalization** on held-out `25–96` prompts with zero backprop and zero output labels (`input-month__p10: 0.482 -> 0.805`, `input-month__p12: 0.508 -> 0.795` on `g1`, `offset__p10: 0.388 -> 0.645`, WikiText-2 PPL completely preserved at `23.68`), **yet zero OOD accuracy gain** (`10.1% -> 7.9% / 10.3% / 9.5%`, and `sum__p2` dropped `0.231 -> 0.058`).
- **Next Discriminating Test:** Stage 1B (Track B2 Antithetic ES on early-layer all-position rank-1 MLP LoRA `L4 -> L16`), followed by Track A (CoT RLFR) and Stage 3 (`oracle_diff_geom` at `L4 -> L16`), directly separates whether (a) early all-position editing is required so intermediate layers (`L5..L16`) recompute `sum` cleanly, or (b) `Qwen/Qwen3.5-2B` (`10.1%` base OOD) lacks a latent downstream mod-12 readout circuit.
