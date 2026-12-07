# Stage 1C — Track A Token-Space Geometric RLFR (`Qwen/Qwen3-4B`, Seed 42)

**Date:** 2026-12-07  
**Model:** `Qwen/Qwen3-4B` (4-bit NF4 with `bfloat16` compute, `2.68 GB` VRAM, 36-layer pure Transformer, `d = 2560`, chat template with `enable_thinking=False`)  
**Setup:** Multi-layer LoRA (`edit_layers = [9, 15, 21, 27]`, `rank = 4`, `scaling = 2.0`), frozen `pi_base` probe at `supervise_layer = 25` (`RLFR-Base`, Prasad et al. `arXiv:2602.10067`), CISPO (`clip = 4.0`), Schulman k3 KL penalty (`beta = 0.02`), `steps = 60`, `prompts_per_step = 8`, `group_size = 4`, `max_new_tokens = 72`, `format_bonus = +0.3`, `format_penalty = -0.5`, bounded monotone reward `exp(0.5 * r_geom) in (0, 1]`. **Strictly zero output labels (`uses_output_labels = False`).**

---

## 1. Exact Empirical Results (`N = 1,074` Full Evaluation, Verified from `results/Qwen__Qwen3-4B/`)

| Metric | `base_cot` (`seed 0`) | `rlfr_token_cispo_g12` (`G1+G2`, s42) | **`rlfr_token_cispo_g1` (Pure Period-12 Month Loop, s42)** |
| :--- | :---: | :---: | :---: |
| `2–24` In-Range Accuracy | `80.5%` | `71.9%` (`-8.6 pp`) | **`89.5%`** (`+9.0 pp`) |
| `25–48` Near-OOD Accuracy | `37.5%` | `29.5%` (`-8.0 pp`) | **`57.3%`** (`+19.8 pp`) |
| `49–96` Far-OOD Accuracy | `44.3%` | **`62.0%`** (`+17.7 pp`) | **`54.2%`** (`+9.9 pp`) |
| **`25–96` Primary OOD (95% CI)** | `42.0%` (`38.8–45.4%`) | `51.2%` (`47.8–54.5%`) | **`55.2%`** (`52.0–58.6%`) |
| `37–96` Locked Far-OOD | `41.5%` | **`57.9%`** (`+16.4 pp`) | **`51.8%`** (`+10.3 pp`) |
| `2–96` Overall Accuracy | `49.5%` | `55.2%` (`+5.7 pp`) | **`61.9%`** (`+12.4 pp`) |
| Paired McNemar $p$ vs `base_cot` (`25–96`) | — | `1.23e-4` (`247` won / `168` lost, $h=0.184$) | **`4.29e-10`** (`224` won / `110` lost, $h=0.265$) |
| CoT Format Rate (`has_answer_tag`) | `84.6%` | `98.9%` (`+14.2 pp`) | `94.1%` (`+9.5 pp`) |
| **`25–96` Valid-Only (`acc \| valid`)** | `47.5%` | `51.3%` (`+3.8 pp`) | **`57.9%`** (`+10.4 pp`) |
| **`25–48` Valid-Only (`acc \| valid`)** | `41.6%` | `28.8%` (`-12.8 pp`) | **`59.9%`** (`+18.3 pp`) |
| **`49–96` Valid-Only (`acc \| valid`)** | `50.8%` | **`62.3%`** (`+11.5 pp`) | **`57.0%`** (`+6.2 pp`) |
| WikiText-2 Perplexity | `36.93` | `36.92` (`-0.01`) | **`36.92`** (`-0.01`) |
| Mean Month Mentions / Word Length | `4.1` / `32.4` | `3.89` / `25.3` | `4.91` / `30.9` |
| Excessive Month-Stuffing Rate (`>=5`) | — | `29.1%` | `61.6%` |

---

## 2. Mechanistic Analysis: Coexisting Genuine Cyclic Reasoning (H2a) and Partial Probe Gaming (H2b)

1. **Both Output-Free RLFR Runs Significantly Exceed `base_cot` on Primary OOD `25–96` AND Strictly Conditioned on Valid Outputs:**
   - Pure period-12 month-loop RLFR (`rlfr_token_cispo_g1`) boosted every band simultaneously (`2–24: +9.0 pp`, `25–48: +19.8 pp`, `49–96: +9.9 pp`, `25–96: +13.2 pp`, $p = 4.29 \times 10^{-10}$) and gained **`+10.4 pp` even after conditioning strictly on well-formatted responses** (`47.5% -> 57.9%`), ruling out a pure formatting-only artifact on `g1`.
   - Combined `G1+G2` RLFR (`rlfr_token_cispo_g12`) strongly lifted far-OOD `49–96` (`44.3% -> 62.0%`, valid-only `50.8% -> 62.3%`) while shortening CoT length (`30.9 -> 25.3` words) and raising format rate to `98.9%`, though it traded off `-8.0 pp` on `25–48` (`37.5% -> 29.5%`).
2. **Qualitative CoT Inspection Reveals *Why* Period-12 Input-Month Geometry Helped — and Where It Partially Goodharted:**
   - *Genuine cyclic mod-12 reasoning (H2a):* On held-out `offset = 88` (`sum = 96`), `rlfr_token_cispo_g1` explicitly anchored the 12-month period: `"Starting from August, adding 12 months brings us back to August. Adding another 12 months (24 total) brings us to August again. Since 88 ÷ 12 = 7 with a remainder of 4, we add 4 more months to August. August + 4 months = December. Answer: December"`.
   - *Partial Goodhart signature (H2b):* On a subset of hard `offset = 80` prompts, `rlfr_token_cispo_g1` stopped early after repeating the input month (`"Starting from July, adding 12 months brings us back to July. Adding another 12 months brings us to July again. Answer: July."`), raising `excessive_month_stuffing_rate` to `61.6%` because repeating the input month aligns `Answer:` with the frozen `input-month__p12` probe.
3. **Mandatory Next Causal Controls (Stage 2 on `Qwen/Qwen3-4B`):**
   - To prove beyond doubt that the circular geometry reward—and not format gating or policy-gradient exploration noise—drives the `+13.2 pp` gain, we will immediately run `ctl_a_format_only`, `ctl_a_shuffled`, `abl_a_live_student_probe` (`RLFR-Student` vs `RLFR-Base`), `abl_a_answer_circle_g1` (`uses_output_labels=True`), and `baseline_rlvr_cot` (`uses_output_labels=True`), followed by 3-seed replication (`42, 43, 44`).
