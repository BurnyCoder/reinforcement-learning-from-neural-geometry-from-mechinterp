# Independent Mid-Point Adversarial NeurIPS-Style Review

**Reviewer Role:** Independent Adversarial Red-Team Auditor (Mid-Point Gate, post-Stage 1A/1B/1C)  
**Date:** 2026-12-15  
**Scope:** Independent audit of codebase, mathematical implementations, anti-leakage guarantees, and all completed empirical runs across `Qwen/Qwen3.5-2B` (10 runs), `Qwen/Qwen3-4B` (4 runs), and `meta-llama/Llama-3.1-8B` (10 runs + 1 running).

---

## 1. Summary of Verified Mid-Point Empirical Findings

1. **Direct Single-Token Zero-Backprop RL (`meta-llama/Llama-3.1-8B`, `L4 -> L18`, `N=1,074`):**
   - `base_direct`: `25–96 = 18.3%` (`2–24 = 59.0%`, `25–48 = 8.3%`, `49–96 = 23.3%`, PPL `13.77`).
   - `rl_es_geom_g2` (Track B2 Antithetic ES, **zero backprop, zero output labels**): **`25–96 = 32.5%`** (`+14.24 pp`, 95% CI `29.4–35.6%`, McNemar $p = 2.09 \times 10^{-23}$, `145` won / `22` lost, $h = 0.330$, PPL `13.79`). Unsupervised OOD `sum__p10`: `0.564 -> 0.756`, `sum__p2`: `0.670 -> 0.856`.
   - `rl_es_procrustes_r2_g2` (Non-differentiable scale/rotation-invariant Procrustes $R^2$ ES, **zero target coordinates $Q_0/c_0$, zero backprop, zero output labels**): **`25–96 = 28.9%`** (`+10.65 pp`, 95% CI `25.8–31.9%`, McNemar $p = 2.15 \times 10^{-10}$, `2–24 = 87.1%`, PPL `13.77`). Unsupervised OOD `sum__p10`: `0.564 -> 0.795`.
   - `rl_es_geom_g12` (Track B2 ES `G1+G2`): **`25–96 = 27.4%`** (`+9.14 pp`, $p = 5.80 \times 10^{-11}$, `2–24 = 86.7%`, PPL `13.77`).
   - Differentiable Oracles (Todd et al. upper bound, zero output labels): `g2 = 48.4%` (`+30.1 pp`), `g12 = 40.3%` (`+22.0 pp`), `g1 = 21.4%` (`+3.1 pp`).
   - Late single-position Track B1 Latent-Action GRPO (`L15 -> L18`): `g12 = 16.2%`, `g2 = 18.3%`, `g1 = 16.9%` (negative OOD result despite `2–24 = 65.2%` and `25–36` doubling `6.2% -> 12.5%`).
2. **Token-Space CoT Geometric RLFR (`Qwen/Qwen3-4B`, `L9/15/21/27 -> L25`, `N=1,074`):**
   - `base_cot`: `25–96 = 42.0%` (`valid-only = 47.5%`, `format = 84.6%`, PPL `36.93`).
   - `rlfr_token_cispo_g1` (Pure Engels period-12 month loop, frozen `pi_base` probe, zero output labels): **`25–96 = 55.2%`** (`+13.19 pp`, 95% CI `52.0–58.6%`, McNemar $p = 4.29 \times 10^{-10}$, **`valid-only = 57.9%` [+10.4 pp]**, `2–24 = 89.5%`, `25–48 = 57.3%`, `49–96 = 54.2%`, PPL `36.92`).
   - `rlfr_token_cispo_g12` (`G1+G2`): **`25–96 = 51.2%`** (`+9.14 pp`, $p = 1.23 \times 10^{-4}$, `49–96 = 62.0%`, PPL `36.92`).
3. **Sub-Threshold Hybrid Diagnostic (`Qwen/Qwen3.5-2B`, `L4 -> L16` & `L15 -> L16`):**
   - Early-layer output-free geometry (both ES and diff-oracle) amplified unsupervised OOD `sum__p10` by `2.0×–5.8×` and beat `baseline_task_ce_r1` on far-OOD `49–96` (`13.0%` vs `10.6%`), yet `25–96` capped at `11.6%` (`sum__p12 = 0.000`) because frozen downstream layers lack a mod-12 readout circuit.

---

## 2. Adversarial Audit Findings (Critical Threats to Validity & Required Fixes)

### Finding M1 (CRITICAL — Unisolated Format/Noise Confounders in Track A `Qwen/Qwen3-4B`)
- **Critique:** In `rlfr_token_cispo_g1`, `format_rate` increased from `84.6% -> 94.1%` (`98.9%` in `g12`) AND `excessive_month_stuffing_rate` reached `61.6%` with visible early-stopping failures on `offset = 80` (`"adding 12 months brings us back to July... Answer: July"`). Even though `valid-only` accuracy rose `+10.4 pp`, a NeurIPS reviewer will reject any causal claim that circular geometry drove the `+13.2 pp` gain until `ctl_a_format_only` and `ctl_a_shuffled` are run on the exact same setup.
- **Required Fix (Stage 2):** Immediately run `ctl_a_format_only`, `ctl_a_shuffled`, `abl_a_live_student_probe` (`RLFR-Student` vs `RLFR-Base`), `abl_a_answer_circle_g1` (`uses_output_labels=True`), and `baseline_rlvr_cot` (`uses_output_labels=True`) on `Qwen/Qwen3-4B`.

### Finding M2 (CRITICAL — Matched G2 Negative Controls & Task CE Baselines Needed on `meta-llama/Llama-3.1-8B`)
- **Critique:** While `rl_es_geom_g2` (`32.5%`, $p = 2.09 \times 10^{-23}$) and `rl_es_procrustes_r2_g2` (`28.9%`, $p = 2.15 \times 10^{-10}$) show strong single-seed gains over `base_direct` (`18.3%`), preregistered **H1** strictly requires beating **all negative controls** (`shuffled_targets`, `random_planes`, `span_planes`, `random_reward`) AND comparing against output-supervised `baseline_task_ce_r1` / `r8` AND replicating across `seeds = 42, 43, 44`. Furthermore, `run_suite.py` currently defined ES controls only on `G1+G2`, not on the winning `G2` geometry!
- **Required Fix (Immediate):** Add 1:1 matched `G2` controls (`ctl_b2_shuffled_g2`, `ctl_b2_randomplanes_g2`, `ctl_b2_random_reward`) and `G2` ablations (`abl_b2_no_spread_g2`, `abl_b2_dynamic_frame_g2`) to `scripts/run_suite.py`, run Stage 2 controls + Stage 3 `baseline_task_ce_{r1,r8}` + Stage 4 ablations, 3-seed replication (`42, 43, 44`), and causal activation patching (`H6`) on `Llama-3.1-8B`.

### Finding M3 (MODERATE — Preregistration Deviation Transparency: Cross-Model Escalation & 4-Bit NF4)
- **Critique:** The original preregistration named `Qwen/Qwen3.5-2B` (bf16) as primary model. Escalating primary Direct-RL to `meta-llama/Llama-3.1-8B` (4-bit NF4) and primary Track A CoT RLFR to `Qwen/Qwen3-4B` (4-bit NF4) happened *after* discovering `Qwen3.5-2B`'s sub-threshold readout ceiling (`oracle_diff_geom = 11.6%`). Additionally, 4-bit NF4 lowers `Llama-3.1-8B`'s absolute base/oracle accuracy (`18.3% -> 48.4%`) relative to Todd et al.'s unquantized bf16 (`26–34% -> 67.6%`).
- **Required Fix:** Explicitly label the cross-model escalation as a principled `[DIAGNOSTIC ESCALATION FROM SUB-THRESHOLD PREREGISTERED MODEL]` in the paper and README, retain ALL `Qwen/Qwen3.5-2B` negative/diagnostic results prominently in main tables, and never compare our 4-bit absolute numbers directly against bf16 numbers from Todd et al. without explicit quantization caveats.

### Finding M4 (MODERATE — Oracle Recovery Ratio vs H1 Threshold #3)
- **Critique:** H1 Clause 3 predicted Track B RL would recover $\ge 65\%$ of the differentiable oracle's OOD gain. At 180 steps on `Llama-3.1-8B`, `rl_es_geom_g2` recovered `14.24 / 30.1 = 47.3%` of `oracle_diff_geom_g2`'s `25–96` gain (and `13.9 / 23.4 = 59.4%` on far-OOD `49–96`!). Note that `rl_es_geom_g2` was still monotonically improving at step 180 (`reward: -0.472 -> -0.19`).
- **Required Action:** Report the exact oracle recovery ratio (`47.3%` on `25–96`, `59.4%` on `49–96`, `69.3%` on `2–24`) honestly without moving goalposts — acknowledging partial falsification of Clause 3's 65% target at 180 ES steps while testing whether higher step budget or causal patching illuminates the remaining gap.

### Finding M5 (MINOR ENGINEERING — Duplicate Telemetry Lines After Checkpoint Resume)
- **Critique:** When `rl_es_geom_g2` resumed from step 60 after an OS restart, `telemetry.jsonl` retained pre-restart steps `70, 80` before appending post-restart steps `70..180`, creating a non-monotonic step kink in training curves.
- **Required Fix (Immediate):** Patch `rl_es.py`, `rl_latent_grpo.py`, and `rl_token_rlfr.py` to truncate/rewrite `telemetry.jsonl` from `ckpt["history"]` upon resume, and deduplicate `rl_es_geom_g2/seed_42/telemetry.jsonl`.

---

## 3. Anti-Leakage & Code Integrity Verification

- **Verified Clean:**
  - `data.py` strict `PermissionError` guard blocks `sum` / `answer_index` whenever `allow_answer_carrier=False` (unit-tested in `tests/test_data.py`).
  - Zero overlap between disjoint probe corpora (`360` neutral calendar prompts, `10,000` `"a+b="` prompts) and evaluation grid (`1,074` prompts), verified programmatically.
  - All frozen frames (`c0, r0, sigma0, Q0`) computed strictly on `2–24` (`N=210`); held-out `25–96` (`N=864`) and locked far-OOD `37–96` (`N=720`) never touched during training or plane calibration.
  - Zero gradient flow verified in Track B1 (`torch.no_grad()` forward pass through LM) and Track B2 (`torch.no_grad()` pure forward-only ES).
  - All 13 unit & math verification tests pass (`pytest`).

**Verdict:** **PROCEED TO STAGE 2–4** immediately after applying fixes M2 & M5. Do NOT make final causal claims for Track A or Track B until Stage 2 negative controls and 3-seed replications complete.
