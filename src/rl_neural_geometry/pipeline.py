"""Top-level modular pipeline CLI for Reinforcement Learning from Neural Geometry.

Phases (each delegates cleanly to its focused module):
  1. screen : Zero-training Qwen model screening (tokenization, base acc, layer circle R^2)
  2. probes : Leak-free G1 (neutral calendar) & G2 (a+b= Fourier) probe fitting
  3. planes : Freeze canonical (G1, G2, G1+G2) and control (random, span) plane records on 2-24
  4. run    : Train & evaluate one config + seed (Tracks A, B1, B2, controls, baselines, ablations)
  5. patch  : Causal single-layer subspace activation patching & SVD difference analysis
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from . import data, diagnostics, evaluate, patching, probes
from .config import (
    RESULTS_DIR,
    activations_cache_dir,
    configure_hf_cache,
    planes_cache_dir,
    probes_cache_dir,
    set_seed,
)
from .geometry import project_activations, ring_r2
from .model import (
    attached,
    capture_many,
    decoder_layers,
    load_adapter,
    load_text_backbone,
    load_tokenizer,
    runtime_fingerprint,
)
from .trainers.rl_es import train_es_geometry
from .trainers.rl_latent_grpo import (
    attached_latent_policy,
    load_latent_policy,
    train_latent_action_grpo,
)
from .trainers.rl_token_rlfr import train_token_rlfr
from .trainers.supervised import train_diff_geometry, train_task_ce


def model_slug(model_name: str) -> str:
    return model_name.replace("/", "__").replace(" ", "_")


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Phase 1: Zero-Training Model Screening
# ---------------------------------------------------------------------------

def phase_screen(model_names: list[str], out_path: Path | None = None, cot_subset: int = 120) -> dict[str, Any]:
    """Screen candidate Qwen models without any training."""
    configure_hf_cache()
    eval_rows, _ = data.evaluation_grid(96)
    eval_ans = data.answers(eval_rows)
    eval_sums = data.sums(eval_rows)
    cal_prompts, cal_months, cal_tmpls = data.neutral_month_prompts()
    train_rows, _ = data.training_grid(24)
    tr_months = data.carrier_values("input-month", train_rows)

    # Stratified subset for fast CoT base accuracy screening (40 in-range + 80 OOD)
    rng = np.random.default_rng(42)
    in_idx = np.where(eval_sums <= 24)[0]
    ood_idx = np.where(eval_sums >= 25)[0]
    sub_idx = np.concatenate([
        rng.choice(in_idx, size=min(40, len(in_idx)), replace=False),
        rng.choice(ood_idx, size=min(max(1, cot_subset - 40), len(ood_idx)), replace=False),
    ])
    cot_rows = [eval_rows[int(i)] for i in sub_idx]

    out = out_path or (RESULTS_DIR / "screening" / "model_screening.json")
    if out.is_file():
        results: dict[str, Any] = json.loads(out.read_text(encoding="utf-8"))
        results["timestamp"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    else:
        results = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"), "models": {}}

    for name in model_names:
        if name in results.get("models", {}):
            print(f"\n=== Skipping already-screened {name} ===", flush=True)
            continue
        t0 = time.time()
        print(f"\n=== Screening {name} ===", flush=True)
        tok = load_tokenizer(name)
        prompt_mode = data.infer_prompt_mode(name, tok)
        spec = data.month_token_spec(tok, leading_space=(prompt_mode == "raw"))
        eval_prompts = data.format_direct_prompts(eval_rows, tok, prompt_mode=prompt_mode)
        train_prompts = data.format_direct_prompts(train_rows, tok, prompt_mode=prompt_mode)
        cot_prompts_rendered = data.format_cot_prompts(cot_rows, tok, prompt_mode=prompt_mode, enable_thinking=False)

        model = load_text_backbone(name, device="cuda", dtype=torch.bfloat16)
        vram_gb = torch.cuda.memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
        n_layers = len(decoder_layers(model))
        fp = runtime_fingerprint(name, model)

        # 1. Direct prompt base accuracy (all 1074 prompts)
        direct_eval = evaluate.evaluate_direct(model, tok, eval_prompts, eval_ans, spec, batch_size=32)
        direct_bands = data.band_summary(direct_eval["predictions"], eval_ans, eval_sums)["bands"]

        # 2. CoT base accuracy on stratified subset
        cot_eval = evaluate.evaluate_cot(
            model, tok, cot_rows, max_new_tokens=72, batch_size=20, prompt_mode=prompt_mode, enable_thinking=False
        )
        cot_hack = diagnostics.cot_reward_hacking_metrics(
            cot_eval["completions"],
            [data.parse_cot_completion(c)["month_mention_count"] for c in cot_eval["completions"]],
        )

        # 3. Layer-by-layer G1 Period-12 circle probe R^2 on neutral calendar prompts & transfer to months task
        pairs = [(l, "resid") for l in range(n_layers)]
        cal_acts = capture_many(model, tok, cal_prompts, pairs, batch_size=64, dtype=torch.float32)
        tr_acts = capture_many(model, tok, train_prompts, pairs, batch_size=64, dtype=torch.float32)

        layer_circle_profile = []
        for l in range(n_layers):
            fit = probes.fit_month_circle_probe(cal_acts[(l, "resid")].numpy(), cal_months, cal_tmpls)
            w, b = fit["weight"], fit["bias"]
            pts_tr = tr_acts[(l, "resid")].numpy() @ w.T + b[None, :]
            tr_r2 = ring_r2(pts_tr, tr_months, 12)
            layer_circle_profile.append({
                "layer": l,
                "block_type": fp["layer_types"][l],
                "neutral_ridge_r2": round(fit["ridge_r2"]["mean"], 4),
                "neutral_engels_pca_r2": round(fit["engels_pca_r2"]["mean"], 4),
                "months_task_ring_r2": round(float(tr_r2), 4) if tr_r2 is not None else None,
            })

        # 4. Off-target baseline perplexity
        ppl = diagnostics.evaluate_perplexity(model, tok)

        entry = {
            "model_name": name,
            "prompt_mode": prompt_mode,
            "vram_allocated_gb": round(vram_gb, 3),
            "runtime": fp,
            "month_token_spec": spec,
            "direct_bands": direct_bands,
            "direct_top1_is_month_rate": direct_eval["top1_is_month_rate"],
            "direct_mean_nll": float(np.mean(direct_eval["nll"])),
            "cot_subset_n": len(cot_rows),
            "cot_bands": cot_eval["bands"],
            "cot_strict_bands": cot_eval["strict_bands"],
            "cot_format_rate": cot_eval["format_rate"],
            "cot_diagnostics": cot_hack,
            "cot_sample_outputs": [
                {
                    "prompt": cot_prompts_rendered[i],
                    "answer": cot_rows[i]["answer_month"],
                    "sum": cot_rows[i]["sum"],
                    "completion": cot_eval["completions"][i],
                }
                for i in range(min(6, len(cot_rows)))
            ],
            "layer_circle_profile": layer_circle_profile,
            "perplexity": ppl,
            "elapsed_s": round(time.time() - t0, 1),
        }
        results["models"][name] = entry
        out = out_path or (RESULTS_DIR / "screening" / "model_screening.json")
        _atomic_write_json(out, results)
        print(
            f"  mode={prompt_mode} | VRAM={vram_gb:.2f}GB | single_tok={spec['all_single_token']} | "
            f"Direct top1_m={100*direct_eval['top1_is_month_rate']:.1f}% "
            f"2-24={100*direct_bands['2-24']['accuracy']:.1f}% "
            f"25-96={100*direct_bands['25-96']['accuracy']:.1f}% "
            f"2-96={100*direct_bands['2-96']['accuracy']:.1f}% | "
            f"CoT 25-96={100*cot_eval['bands']['25-96']['accuracy']:.1f}% (fmt={100*cot_eval['format_rate']:.1f}%)",
            flush=True,
        )
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    out = out_path or (RESULTS_DIR / "screening" / "model_screening.json")
    _atomic_write_json(out, results)
    print(f"Saved screening report -> {out}", flush=True)
    return results


# ---------------------------------------------------------------------------
# Phase 2: Leak-Free Probe Fitting (G1 Neutral Calendar + G2 Addition Fourier)
# ---------------------------------------------------------------------------

def phase_fit_probes(
    model_name: str,
    layers: list[int] | None = None,
    periods: list[int] | None = None,
    operand_max: int = 120,
    batch_size: int = 128,
) -> Path:
    """Fit leak-free G1 (neutral calendar) and G2 (a+b= addition) probes and cache on D:."""
    configure_hf_cache()
    slug = model_slug(model_name)
    out_dir = probes_cache_dir() / slug
    out_dir.mkdir(parents=True, exist_ok=True)

    tok = load_tokenizer(model_name)
    model = load_text_backbone(model_name, device="cuda", dtype=torch.bfloat16)
    n_layers = len(decoder_layers(model))
    target_layers = layers if layers is not None else list(range(n_layers))
    target_periods = periods if periods is not None else [2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 24, 25, 30, 50]
    pairs = [(l, "resid") for l in target_layers]

    # 1. G1: Neutral calendar prompts
    cal_prompts, cal_months, cal_tmpls = data.neutral_month_prompts()
    print(f"[probes] Capturing {len(cal_prompts)} neutral calendar prompts at {len(target_layers)} layers...", flush=True)
    cal_acts = capture_many(model, tok, cal_prompts, pairs, batch_size=64, dtype=torch.float32)

    # 2. G2: Plain addition prompts "{a}+{b}="
    add_prompts, first, second = data.addition_prompts(1, operand_max)
    add_values = {"input-month": first, "offset": second, "sum": first + second}
    print(f"[probes] Capturing {len(add_prompts)} addition prompts ('a+b=', 1..{operand_max}) at {len(target_layers)} layers...", flush=True)
    t0 = time.time()
    add_acts = capture_many(model, tok, add_prompts, pairs, batch_size=batch_size, dtype=torch.bfloat16)
    print(f"[probes] Addition harvest done in {time.time()-t0:.1f}s", flush=True)

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    summary: dict[str, Any] = {"model_name": model_name, "operand_max": operand_max, "periods": target_periods, "layers": {}}
    for l in target_layers:
        t1 = time.time()
        g1_fit = probes.fit_month_circle_probe(cal_acts[(l, "resid")].numpy(), cal_months, cal_tmpls)
        g2_planes = probes.fit_fourier_probes_batched(
            add_acts[(l, "resid")].float(),
            add_values,
            carriers=["input-month", "offset", "sum"],
            periods=target_periods,
            device="cuda" if torch.cuda.is_available() else "cpu",
            epochs=400,
            lr=1e-3,
        )
        layer_payload = {
            "g1_neutral_month_p12": g1_fit,
            "g2_fourier": g2_planes,
        }
        torch.save(layer_payload, out_dir / f"L{l}__resid.pt")
        r2_g2_summary = {
            k: round(float(np.nanmean([v["r2"]["cos"], v["r2"]["sin"]])), 4)
            for k, v in g2_planes.items()
            if any(k.endswith(f"__p{p}") for p in (2, 5, 10, 12, 20))
        }
        summary["layers"][str(l)] = {
            "g1_ridge_r2": round(g1_fit["ridge_r2"]["mean"], 4),
            "g1_engels_pca_r2": round(g1_fit["engels_pca_r2"]["mean"], 4),
            "g2_key_r2": r2_g2_summary,
            "seconds": round(time.time() - t1, 1),
        }
        print(
            f"  L{l:02d}: G1_R2={g1_fit['ridge_r2']['mean']:.3f} (PCA={g1_fit['engels_pca_r2']['mean']:.3f}) | "
            f"G2 sum p10={r2_g2_summary.get('sum__p10', float('nan')):.3f} "
            f"p12={r2_g2_summary.get('sum__p12', float('nan')):.3f} ({time.time()-t1:.1f}s)",
            flush=True,
        )

    _atomic_write_json(out_dir / "probe_summary.json", summary)
    _atomic_write_json(RESULTS_DIR / "probes" / f"{slug}_probe_summary.json", summary)
    return out_dir


# ---------------------------------------------------------------------------
# Phase 3: Build Frozen Plane Records on 2-24 (Canonical + Random + Span)
# ---------------------------------------------------------------------------

def phase_build_planes(
    model_name: str,
    layers: list[int],
    periods: list[int] | None = None,
    control_seeds: list[int] | None = None,
    prompt_mode: str | None = None,
) -> Path:
    """Freeze base-model geometry records (c0, r0, sigma0, Q0) strictly on sums 2..24."""
    configure_hf_cache()
    slug = model_slug(model_name)
    p_dir = probes_cache_dir() / slug
    out_dir = planes_cache_dir() / slug
    out_dir.mkdir(parents=True, exist_ok=True)
    target_periods = periods if periods is not None else [2, 5, 10, 12, 20]
    c_seeds = control_seeds if control_seeds is not None else [42, 43, 44]

    tok = load_tokenizer(model_name)
    pmode = prompt_mode or data.infer_prompt_mode(model_name, tok)
    train_rows, _ = data.training_grid(24)
    train_prompts = data.format_direct_prompts(train_rows, tok, prompt_mode=pmode)
    cot_prompts_train = data.format_cot_prompts(train_rows, tok, prompt_mode=pmode, enable_thinking=False)
    vals_map = {
        "input-month": data.carrier_values("input-month", train_rows),
        "offset": data.carrier_values("offset", train_rows),
        "sum": data.carrier_values("sum", train_rows, allow_answer_carrier=True),
    }

    model = load_text_backbone(model_name, device="cuda", dtype=torch.bfloat16)
    acts_by_layer = capture_many(model, tok, train_prompts, [(l, "resid") for l in layers], batch_size=64, dtype=torch.float32)

    # Pre-Run Red-Team Fix #1: Also calibrate base-CoT pre-answer frames strictly on 2-24
    # (same frozen probe directions W, b, matched center/radius/spread/Q0 at 'Answer:')
    base_cot_train = evaluate.evaluate_cot(
        model, tok, train_rows, max_new_tokens=72, batch_size=24, prompt_mode=pmode, enable_thinking=False
    )
    cot_pa_prompts = [p + pa for p, pa in zip(cot_prompts_train, base_cot_train["pre_answer_texts"])]
    cot_acts_by_layer = capture_many(model, tok, cot_pa_prompts, [(l, "resid") for l in layers], batch_size=48, dtype=torch.float32)

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    report: dict[str, Any] = {
        "model_name": model_name,
        "prompt_mode": pmode,
        "layers": {},
        "base_cot_train_format_rate": base_cot_train["format_rate"],
    }
    for l in layers:
        probe_data = torch.load(p_dir / f"L{l}__resid.pt", map_location="cpu", weights_only=False)
        acts = acts_by_layer[(l, "resid")].numpy()
        cot_acts = cot_acts_by_layer[(l, "resid")].numpy()

        # Build canonical G2 (Fourier) + G1 (neutral calendar period-12 for input-month) records
        canonical: dict[str, dict[str, Any]] = {}
        canonical_cot: dict[str, dict[str, Any]] = {}
        g1 = probe_data["g1_neutral_month_p12"]
        pts_g1 = acts @ g1["weight"].T + g1["bias"][None, :]
        g1_rec = probes.build_plane_record(
            g1["weight"], g1["bias"], pts_g1, vals_map["input-month"], period=12, probe_source=g1["probe_source"]
        )
        pts_g1_cot = cot_acts @ g1["weight"].T + g1["bias"][None, :]
        g1_rec_cot = probes.build_plane_record(
            g1["weight"], g1["bias"], pts_g1_cot, vals_map["input-month"], period=12, probe_source=g1["probe_source"] + "_cot"
        )
        g1_r2_on_months = ring_r2(pts_g1, vals_map["input-month"], 12)

        g2 = probe_data["g2_fourier"]
        # Zero-training operand-slot alignment check (strictly output-free on 2-24):
        # In "What month is {offset} months after {input}?", models may bind the first-appearing
        # operand (offset) to the 'a' slot and the second-appearing operand (input-month) to 'b',
        # or vice versa (Todd et al. Llama-3.1-8B). Measure both on base 2-24 and lock the native slot.
        diag_periods = [p for p in (2, 5, 10, 20) if f"input-month__p{p}" in g2 and f"offset__p{p}" in g2]
        ab_scores, ba_scores = [], []
        for p in diag_periods:
            ea, eb = g2[f"input-month__p{p}"], g2[f"offset__p{p}"]
            pa = acts @ ea["weight"].T + ea["bias"][None, :]
            pb = acts @ eb["weight"].T + eb["bias"][None, :]
            for val in (ring_r2(pa, vals_map["input-month"], p), ring_r2(pb, vals_map["offset"], p)):
                if val is not None:
                    ab_scores.append(val)
            for val in (ring_r2(pb, vals_map["input-month"], p), ring_r2(pa, vals_map["offset"], p)):
                if val is not None:
                    ba_scores.append(val)
        mean_ab = float(np.mean(ab_scores)) if ab_scores else 0.0
        mean_ba = float(np.mean(ba_scores)) if ba_scores else 0.0
        if mean_ba > mean_ab:
            slot_source = {"input-month": "offset", "offset": "input-month", "sum": "sum"}
            slot_mode = "prompt_ordered_ba"
        else:
            slot_source = {"input-month": "input-month", "offset": "offset", "sum": "sum"}
            slot_mode = "canonical_ab"

        for carrier in ("input-month", "offset", "sum"):
            src_carrier = slot_source[carrier]
            for p in target_periods:
                src_key = f"{src_carrier}__p{p}"
                key = f"{carrier}__p{p}"
                if src_key not in g2:
                    continue
                entry = g2[src_key]
                pts = acts @ entry["weight"].T + entry["bias"][None, :]
                canonical[key] = probes.build_plane_record(
                    entry["weight"], entry["bias"], pts, vals_map[carrier], period=p,
                    probe_source=f"fourier_addition_{slot_mode}",
                )
                pts_c = cot_acts @ entry["weight"].T + entry["bias"][None, :]
                canonical_cot[key] = probes.build_plane_record(
                    entry["weight"], entry["bias"], pts_c, vals_map[carrier], period=p,
                    probe_source=f"fourier_addition_{slot_mode}_cot",
                )

        g1_only: dict[str, dict[str, Any]] = {
            "input-month__p12": g1_rec,
            "offset__p12": canonical["offset__p12"],
            "sum__p12": canonical["sum__p12"],
        }
        g1_only_cot: dict[str, dict[str, Any]] = {
            "input-month__p12": g1_rec_cot,
            "offset__p12": canonical_cot["offset__p12"],
            "sum__p12": canonical_cot["sum__p12"],
        }
        src_im_p12 = g2[f"{slot_source['input-month']}__p12"]
        fourier_p12_r2 = ring_r2(
            acts @ src_im_p12["weight"].T + src_im_p12["bias"][None, :],
            vals_map["input-month"],
            12,
        )
        if (g1_r2_on_months or -1.0) >= (fourier_p12_r2 or -1.0):
            canonical["input-month__p12"] = g1_rec
            canonical_cot["input-month__p12"] = g1_rec_cot

        probes.save_plane_records(out_dir / "canonical" / f"L{l}__resid.pt", canonical)
        probes.save_plane_records(out_dir / "canonical_cot" / f"L{l}__resid.pt", canonical_cot)
        probes.save_plane_records(out_dir / "g1_cal" / f"L{l}__resid.pt", g1_only)
        probes.save_plane_records(out_dir / "g1_cal_cot" / f"L{l}__resid.pt", g1_only_cot)

        # Controls built strictly from output-free input-month & offset planes
        of_canonical = {k: v for k, v in canonical.items() if not k.startswith("sum__")}
        of_canonical_cot = {k: v for k, v in canonical_cot.items() if not k.startswith("sum__")}
        for c_seed in c_seeds:
            rand_recs = probes.build_control_planes(of_canonical, acts, vals_map, mode="random", seed=c_seed)
            span_recs = probes.build_control_planes(of_canonical, acts, vals_map, mode="span", seed=c_seed)
            probes.save_plane_records(out_dir / f"random_seed{c_seed}" / f"L{l}__resid.pt", rand_recs)
            probes.save_plane_records(out_dir / f"span_seed{c_seed}" / f"L{l}__resid.pt", span_recs)

            rand_cot = probes.build_control_planes(of_canonical_cot, cot_acts, vals_map, mode="random", seed=c_seed)
            span_cot = probes.build_control_planes(of_canonical_cot, cot_acts, vals_map, mode="span", seed=c_seed)
            probes.save_plane_records(out_dir / f"random_cot_seed{c_seed}" / f"L{l}__resid.pt", rand_cot)
            probes.save_plane_records(out_dir / f"span_cot_seed{c_seed}" / f"L{l}__resid.pt", span_cot)

        layer_info = {
            "operand_slot_mode": slot_mode,
            "operand_slot_mean_r2_ab": round(mean_ab, 4),
            "operand_slot_mean_r2_ba": round(mean_ba, 4),
            "g1_cal_input_month_p12_r2_on_train": round(float(g1_r2_on_months or 0.0), 4),
            "g2_fourier_input_month_p12_r2_on_train": round(float(fourier_p12_r2 or 0.0), 4),
            "planes": {
                k: {
                    "r0": round(v["base_centroid_radius"], 4),
                    "sigma0": round(v["base_within_rms"], 4),
                    "source": v["probe_source"],
                }
                for k, v in canonical.items()
            },
        }
        report["layers"][str(l)] = layer_info
        print(
            f"[planes] L{l:02d}: slot={slot_mode} (ab={mean_ab:.3f} vs ba={mean_ba:.3f}) | "
            f"G1_cal p12 R^2={layer_info['g1_cal_input_month_p12_r2_on_train']:.3f} vs "
            f"G2_fourier p12 R^2={layer_info['g2_fourier_input_month_p12_r2_on_train']:.3f}",
            flush=True,
        )

    _atomic_write_json(out_dir / "planes_report.json", report)
    _atomic_write_json(RESULTS_DIR / "planes" / f"{slug}_planes_report.json", report)
    return out_dir


# ---------------------------------------------------------------------------
# Phase 4: Execute One Config + Seed (Train + Full Eval + Geometry + PPL)
# ---------------------------------------------------------------------------

def _load_planes_for_config(config: dict[str, Any], seed: int) -> dict[str, dict[str, Any]]:
    slug = model_slug(config["model_name"])
    plane_set = str(config["planes"])
    sup_layer = int(config["supervise_layer"])
    site = str(config["site"])
    if plane_set in ("random", "span", "random_cot", "span_cot"):
        path = planes_cache_dir() / slug / f"{plane_set}_seed{seed}" / f"L{sup_layer}__{site}.pt"
    else:
        path = planes_cache_dir() / slug / plane_set / f"L{sup_layer}__{site}.pt"
    return probes.load_plane_records(path)


def run_single_experiment(
    config: dict[str, Any],
    seed: int,
    model: Any,
    tokenizer: Any,
    month_spec: dict[str, Any],
    out_dir: Path,
    eval_ppl: bool = True,
) -> dict[str, Any]:
    """Train one config+seed, run full 1074-prompt evaluation & geometry capture, and save atomically."""
    out_dir = Path(out_dir)
    if (out_dir / "result.json").is_file():
        print(f"[skip] Already complete: {out_dir}", flush=True)
        return json.loads((out_dir / "result.json").read_text(encoding="utf-8"))

    method = str(config["method"])
    sup_layer = int(config["supervise_layer"])
    site = str(config["site"])
    prompt_mode = str(config.get("prompt_mode", data.infer_prompt_mode(str(config["model_name"]), tokenizer)))
    enable_thinking = bool(config.get("enable_thinking", False))

    eval_rows, _ = data.evaluation_grid(int(config["eval_max_sum"]))
    eval_prompts = data.format_direct_prompts(eval_rows, tokenizer, prompt_mode=prompt_mode)
    eval_ans = data.answers(eval_rows)
    eval_sums = data.sums(eval_rows)

    # Always load canonical planes for geometry evaluation reporting
    slug = model_slug(config["model_name"])
    canon_planes = probes.load_plane_records(
        planes_cache_dir() / slug / "canonical" / f"L{sup_layer}__{site}.pt"
    )
    cot_plane_path = planes_cache_dir() / slug / "canonical_cot" / f"L{sup_layer}__{site}.pt"
    canon_cot_planes = probes.load_plane_records(cot_plane_path) if cot_plane_path.is_file() else canon_planes
    train_planes = _load_planes_for_config(config, seed) if method not in ("base_direct", "base_cot", "task_ce") else None

    train_out: dict[str, Any] = {"history": [], "train_seconds": 0.0}
    attach_ctx = attached(model, None)

    if method == "base_direct" or method == "base_cot":
        pass
    elif method == "diff_geometry":
        assert train_planes is not None
        train_out = train_diff_geometry(config, seed, model, tokenizer, train_planes, out_dir)
        attach_ctx = attached(model, train_out["params"], train_out["scaling"])
    elif method == "task_ce":
        train_out = train_task_ce(config, seed, model, tokenizer, month_spec, out_dir)
        attach_ctx = attached(model, train_out["params"], train_out["scaling"])
    elif method == "latent_action_grpo":
        assert train_planes is not None
        train_out = train_latent_action_grpo(config, seed, model, tokenizer, train_planes, out_dir)
        attach_ctx = attached_latent_policy(model, train_out["policy"], train_out["edit_layer"])
    elif method == "es":
        assert train_planes is not None
        train_out = train_es_geometry(config, seed, model, tokenizer, train_planes, out_dir)
        attach_ctx = attached(model, train_out["params"], train_out["scaling"])
    elif method == "token_rlfr":
        train_out = train_token_rlfr(config, seed, model, tokenizer, train_planes, out_dir)
        attach_ctx = attached(model, train_out["params"], train_out["scaling"])
    else:
        raise ValueError(f"Unknown method {method!r}")

    t_eval = time.time()
    is_cot = method in ("base_cot", "token_rlfr")
    with attach_ctx:
        # Always score direct 1074 prompts (fast!) so every adapter is comparable on direct too
        direct_eval = evaluate.evaluate_direct(model, tokenizer, eval_prompts, eval_ans, month_spec, batch_size=32)
        direct_summary = data.band_summary(direct_eval["predictions"], eval_ans, eval_sums)
        direct_ood_mask = eval_sums >= 25
        direct_ci = evaluate.bootstrap_accuracy_ci((direct_eval["predictions"] == eval_ans)[direct_ood_mask])
        geom_report = evaluate.evaluate_geometry(
            model, tokenizer, eval_rows, eval_prompts, canon_planes, sup_layer, site, batch_size=48
        )
        ppl_report = diagnostics.evaluate_perplexity(model, tokenizer) if eval_ppl else None

        cot_report = None
        cot_hack = None
        cot_geom = None
        if is_cot:
            # Full 1074-prompt CoT eval (or configured eval_cot_limit)
            cot_limit = int(config.get("eval_cot_limit", len(eval_rows)))
            if cot_limit < len(eval_rows):
                rng = np.random.default_rng(42)
                in_i = np.where(eval_sums <= 24)[0]
                ood_i = np.where(eval_sums >= 25)[0]
                sel = np.sort(np.concatenate([
                    rng.choice(in_i, size=min(len(in_i), cot_limit // 4), replace=False),
                    rng.choice(ood_i, size=min(len(ood_i), cot_limit - cot_limit // 4), replace=False),
                ]))
                c_rows = [eval_rows[int(i)] for i in sel]
            else:
                c_rows = eval_rows
            cot_report = evaluate.evaluate_cot(
                model,
                tokenizer,
                c_rows,
                max_new_tokens=int(config.get("max_new_tokens", 72)),
                batch_size=24,
                prompt_mode=prompt_mode,
                enable_thinking=enable_thinking,
            )
            cot_hack = diagnostics.cot_reward_hacking_metrics(
                cot_report["completions"],
                [data.parse_cot_completion(c)["month_mention_count"] for c in cot_report["completions"]],
            )
            # Measure pre-answer circular geometry on CoT outputs!
            c_prompts = data.format_cot_prompts(c_rows, tokenizer, prompt_mode=prompt_mode, enable_thinking=enable_thinking)
            pa_prompts = [p + pa for p, pa in zip(c_prompts, cot_report["pre_answer_texts"])]
            cot_geom = evaluate.evaluate_geometry(
                model, tokenizer, c_rows, pa_prompts, canon_cot_planes, sup_layer, site, batch_size=32
            )

    eval_seconds = round(time.time() - t_eval, 2)

    # Save predictions & geometry artifacts
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_dir / "predictions.npz",
        month_logits=direct_eval["month_logits"],
        predictions=direct_eval["predictions"],
        nll=direct_eval["nll"],
        sum=eval_sums,
        answers=eval_ans,
    )
    _atomic_write_json(out_dir / "geometry.json", {"direct": geom_report, "cot": cot_geom})

    primary_bands = cot_report["bands"] if (is_cot and cot_report is not None) else direct_summary["bands"]
    primary_per_sum = cot_report["per_sum"] if (is_cot and cot_report is not None) else direct_summary["per_sum"]
    if is_cot and cot_report is not None:
        c_ans = data.answers(c_rows)
        c_sums = data.sums(c_rows)
        primary_ci = evaluate.bootstrap_accuracy_ci((cot_report["predictions"] == c_ans)[c_sums >= 25])
        # Save sample CoT completions (positive & negative examples!)
        sample_examples = [
            {
                "sum": int(c_rows[i]["sum"]),
                "input_month": c_rows[i]["input_month"],
                "offset": int(c_rows[i]["offset"]),
                "ground_truth": c_rows[i]["answer_month"],
                "predicted": data.MONTHS[int(cot_report["predictions"][i])] if int(cot_report["predictions"][i]) >= 0 else "INVALID",
                "correct": bool(cot_report["predictions"][i] == c_ans[i]),
                "completion": cot_report["completions"][i],
            }
            for i in range(min(40, len(c_rows)))
        ]
        _atomic_write_json(out_dir / "cot_samples.json", {"samples": sample_examples})
        np.savez_compressed(
            out_dir / "cot_predictions.npz",
            predictions=cot_report["predictions"],
            strict_predictions=cot_report["strict_predictions"],
            sum=c_sums,
            answers=c_ans,
        )
    else:
        primary_ci = direct_ci

    result = {
        "config_id": config["config_id"],
        "config_hash": config["config_hash"],
        "seed": seed,
        "config": config,
        "bands": primary_bands,
        "per_sum": primary_per_sum,
        "primary_ood_ci": primary_ci,
        "direct_bands": direct_summary["bands"],
        "direct_top1_is_month_rate": direct_eval["top1_is_month_rate"],
        "direct_mean_nll": float(np.mean(direct_eval["nll"])),
        "cot_format_rate": cot_report["format_rate"] if cot_report else None,
        "cot_strict_bands": cot_report["strict_bands"] if cot_report else None,
        "cot_diagnostics": cot_hack,
        "geometry_summary": {
            k: {s: v[s]["ring_r2"] for s in ("2-24", "25-96", "2-96")}
            for k, v in geom_report["planes"].items()
        },
        "cot_geometry_summary": (
            {k: {s: v[s]["ring_r2"] for s in ("2-24", "25-96", "2-96")} for k, v in cot_geom["planes"].items()}
            if cot_geom
            else None
        ),
        "perplexity": ppl_report,
        "history": train_out["history"],
        "wall_time_s": {"train": train_out["train_seconds"], "eval": eval_seconds},
        "runtime": runtime_fingerprint(config["model_name"], model),
    }
    _atomic_write_json(out_dir / "result.json", result)
    print(
        f"[done] {config['config_id']} seed={seed} | 2-24={100*primary_bands['2-24']['accuracy']:.1f}% | "
        f"25-48={100*primary_bands['25-48']['accuracy']:.1f}% | 49-96={100*primary_bands['49-96']['accuracy']:.1f}% | "
        f"25-96={100*primary_bands['25-96']['accuracy']:.1f}% | 2-96={100*primary_bands['2-96']['accuracy']:.1f}%",
        flush=True,
    )
    return result


# ---------------------------------------------------------------------------
# Phase 5: Causal Subspace Activation Patching Suite (Todd et al. Tables 6-7)
# ---------------------------------------------------------------------------

def phase_causal_patching(
    model_name: str,
    run_dir: Path,
    supervise_layer: int,
    site: str = "resid",
    out_path: Path | None = None,
    model: Any | None = None,
    tok: Any | None = None,
    base_cache: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Test causal sufficiency and necessity of supervised circular planes vs top-k SVD difference directions.

    Global context:
    Implements the H6 causal activation patching protocol grounded in Todd et al. (2026, arXiv:2611.26832,
    Tables 6-7, https://github.com/goodfire-ai/geometric-supervision/blob/main/src/months/patching.py)
    and Engels et al. (2024, arXiv:2405.14860, Sec. 5.1). Supports passing an already-loaded ``model``/``tok``
    and ``base_cache`` so multiple donor adapters can be patched in a single 4-bit GPU load.
    """
    configure_hf_cache()
    run_dir = Path(run_dir)
    res = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
    cfg = res["config"]
    slug = model_slug(model_name)

    owns_model = model is None
    if tok is None:
        tok = load_tokenizer(model_name)
    prompt_mode = str(cfg.get("prompt_mode", data.infer_prompt_mode(model_name, tok)))
    spec = data.month_token_spec(tok, leading_space=(prompt_mode == "raw"))
    if model is None:
        model = load_text_backbone(model_name, device="cuda", dtype=torch.bfloat16)

    eval_rows, _ = data.evaluation_grid(96)
    eval_prompts = data.format_direct_prompts(eval_rows, tok, prompt_mode=prompt_mode)
    eval_ans = data.answers(eval_rows)
    eval_sums = data.sums(eval_rows)
    canon_planes = probes.load_plane_records(
        planes_cache_dir() / slug / "canonical" / f"L{supervise_layer}__{site}.pt"
    )
    # Supervised operand planes (for task_ce / non-geometric baselines, default to G2 operand planes so rank=16 is comparable)
    sup_periods = cfg.get("periods") or [2, 5, 10, 20]
    sup_carriers = cfg.get("carriers") or ["input-month", "offset"]
    sup_keys = [f"{c}__p{p}" for c in sup_carriers for p in sup_periods if f"{c}__p{p}" in canon_planes]
    if not sup_keys:
        sup_keys = [f"{c}__p{p}" for c in ("input-month", "offset") for p in (2, 5, 10, 20) if f"{c}__p{p}" in canon_planes]
    sum_keys = [f"sum__p{p}" for p in (2, 5, 10, 20) if f"sum__p{p}" in canon_planes]
    all_g2_keys = sorted(set(sup_keys) | set(sum_keys))

    # Load donor adapter or latent policy (factory so the @contextmanager can be entered multiple times!)
    if (run_dir / "latent_policy.safetensors").is_file():
        pol, e_layer = load_latent_policy(run_dir / "latent_policy.safetensors", device="cuda")
        make_donor_ctx = lambda: attached_latent_policy(model, pol, e_layer)
    else:
        params, scaling = load_adapter(run_dir / "adapter.safetensors", device="cuda")
        make_donor_ctx = lambda: attached(model, params, scaling)

    # Reuse unmodified base activations across multiple donor adapters at the same (layer, site, prompt_mode)
    cache_key = f"{prompt_mode}:L{supervise_layer}:{site}"
    if base_cache is not None and cache_key in base_cache:
        base_accs, base_states = base_cache[cache_key]
    else:
        base_accs, base_states, _ = patching.score_with_subspace_patch(
            model, tok, eval_prompts, eval_ans, eval_sums, spec, supervise_layer, site
        )
        if base_cache is not None:
            base_cache[cache_key] = (base_accs, base_states)

    with make_donor_ctx():
        donor_accs, donor_states, _ = patching.score_with_subspace_patch(
            model, tok, eval_prompts, eval_ans, eval_sums, spec, supervise_layer, site
        )

    planes_basis = patching.plane_subspace_basis(canon_planes, sup_keys)
    planes_rank = int(planes_basis.shape[1])
    sum_basis = patching.plane_subspace_basis(canon_planes, sum_keys) if sum_keys else None
    all_g2_basis = patching.plane_subspace_basis(canon_planes, all_g2_keys) if all_g2_keys else None

    patch_results: dict[str, Any] = {
        "model_name": model_name,
        "config_id": cfg["config_id"],
        "seed": int(res["seed"]),
        "supervise_layer": int(supervise_layer),
        "site": site,
        "base": base_accs,
        "donor": donor_accs,
        "supervised_plane_keys": sup_keys,
        "supervised_planes_rank": planes_rank,
        "sum_plane_keys": sum_keys,
        "sum_planes_rank": int(sum_basis.shape[1]) if sum_basis is not None else 0,
        "conditions": {},
        "recovery_25_96": {},
    }

    def _record(name: str, accs: dict[str, float]) -> None:
        patch_results["conditions"][name] = accs
        denom = float(donor_accs["25-96"] - base_accs["25-96"])
        patch_results["recovery_25_96"][name] = (
            float((accs["25-96"] - base_accs["25-96"]) / denom) if abs(denom) > 1e-9 else None
        )

    # 1. Patch ONLY supervised circular planes into base (Todd et al. Table 6; preregistered H6 test)
    accs_p, _, _ = patching.score_with_subspace_patch(
        model, tok, eval_prompts, eval_ans, eval_sums, spec, supervise_layer, site,
        donor_states=donor_states, basis=planes_basis, own_states=base_states,
    )
    _record("base_from_donor_planes", accs_p)

    # 1b. Patch ONLY unsupervised emergent sum planes (rank 8) & combined operand+sum planes into base
    if sum_basis is not None:
        accs_sum, _, _ = patching.score_with_subspace_patch(
            model, tok, eval_prompts, eval_ans, eval_sums, spec, supervise_layer, site,
            donor_states=donor_states, basis=sum_basis, own_states=base_states,
        )
        _record("base_from_donor_sum_planes", accs_sum)
    if all_g2_basis is not None and len(all_g2_keys) > len(sup_keys):
        accs_all, _, _ = patching.score_with_subspace_patch(
            model, tok, eval_prompts, eval_ans, eval_sums, spec, supervise_layer, site,
            donor_states=donor_states, basis=all_g2_basis, own_states=base_states,
        )
        _record("base_from_donor_all_g2_planes", accs_all)

    # 1c. Ceiling check: patch full final-token residual vector at supervise_layer (identity basis)
    eye_basis = torch.eye(base_states.shape[1], dtype=torch.float32)
    accs_full, _, _ = patching.score_with_subspace_patch(
        model, tok, eval_prompts, eval_ans, eval_sums, spec, supervise_layer, site,
        donor_states=donor_states, basis=eye_basis, own_states=base_states,
    )
    _record("base_from_donor_full_state", accs_full)

    # 2. Random rank-matched subspace controls (3 seeds)
    for rseed in (101, 102, 103):
        rb = patching.random_subspace(base_states.shape[1], planes_rank, seed=rseed)
        accs_r, _, _ = patching.score_with_subspace_patch(
            model, tok, eval_prompts, eval_ans, eval_sums, spec, supervise_layer, site,
            donor_states=donor_states, basis=rb, own_states=base_states,
        )
        _record(f"base_from_donor_random_s{rseed}", accs_r)

    # 3. Top-k SVD difference subspace sweep (k in 1, 2, 4, 8, 16, 32)
    for k in (1, 2, 4, 8, 16, 32):
        db = patching.difference_subspace(base_states, donor_states, rank=k, centered=True)
        accs_d, _, _ = patching.score_with_subspace_patch(
            model, tok, eval_prompts, eval_ans, eval_sums, spec, supervise_layer, site,
            donor_states=donor_states, basis=db, own_states=base_states,
        )
        _record(f"base_from_donor_diff_k{k}", accs_d)

    # 4. Synthetic variable means inside top-16 SVD difference subspace (Todd et al. Table 7)
    db16 = patching.difference_subspace(base_states, donor_states, rank=16, centered=True)
    for var_name, grp in (
        ("sum", data.carrier_values("sum", eval_rows, allow_answer_carrier=True)),
        ("offset", data.carrier_values("offset", eval_rows)),
        ("input_month", data.carrier_values("input-month", eval_rows)),
    ):
        syn_states = patching.synthetic_group_mean_states(donor_states, grp)
        accs_s, _, _ = patching.score_with_subspace_patch(
            model, tok, eval_prompts, eval_ans, eval_sums, spec, supervise_layer, site,
            donor_states=syn_states, basis=db16, own_states=base_states,
        )
        _record(f"synthetic_mean_{var_name}_in_diff_k16", accs_s)

    # 5. Necessity checks: ablate supervised planes and emergent sum planes inside donor (patch base into donor)
    with make_donor_ctx():
        accs_ablate, _, _ = patching.score_with_subspace_patch(
            model, tok, eval_prompts, eval_ans, eval_sums, spec, supervise_layer, site,
            donor_states=base_states, basis=planes_basis, own_states=donor_states,
        )
    _record("donor_ablate_planes_to_base", accs_ablate)

    if sum_basis is not None:
        with make_donor_ctx():
            accs_ablate_sum, _, _ = patching.score_with_subspace_patch(
                model, tok, eval_prompts, eval_ans, eval_sums, spec, supervise_layer, site,
                donor_states=base_states, basis=sum_basis, own_states=donor_states,
            )
        _record("donor_ablate_sum_planes_to_base", accs_ablate_sum)

    out = out_path or (run_dir / f"patching_L{supervise_layer}.json")
    _atomic_write_json(out, patch_results)
    print(
        f"[patch] {cfg['config_id']} L{supervise_layer} | base={100*base_accs['25-96']:.1f}% -> "
        f"donor={100*donor_accs['25-96']:.1f}% | sup_planes={100*accs_p['25-96']:.1f}% "
        f"(rec={patch_results['recovery_25_96']['base_from_donor_planes']}) | "
        f"diff_k16={100*patch_results['conditions']['base_from_donor_diff_k16']['25-96']:.1f}% | "
        f"full_L{supervise_layer}={100*accs_full['25-96']:.1f}%",
        flush=True,
    )
    if owns_model:
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return patch_results


def main() -> None:
    parser = argparse.ArgumentParser(description="RL from Neural Geometry modular pipeline")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_scr = sub.add_parser("screen")
    p_scr.add_argument("--models", nargs="+", default=["Qwen/Qwen3.5-2B", "Qwen/Qwen3.5-0.8B"])
    p_scr.add_argument("--cot-subset", type=int, default=120)

    p_prb = sub.add_parser("probes")
    p_prb.add_argument("--model", default="Qwen/Qwen3.5-2B")
    p_prb.add_argument("--layers", type=int, nargs="*", default=None)
    p_prb.add_argument("--operand-max", type=int, default=120)

    p_pln = sub.add_parser("planes")
    p_pln.add_argument("--model", default="Qwen/Qwen3.5-2B")
    p_pln.add_argument("--layers", type=int, nargs="+", required=True)

    p_pat = sub.add_parser("patch")
    p_pat.add_argument("--model", required=True)
    p_pat.add_argument("--supervise-layer", type=int, required=True)
    p_pat.add_argument("--site", default="resid")
    p_pat.add_argument("--run-dirs", nargs="+", required=True)

    args = parser.parse_args()
    if args.cmd == "screen":
        phase_screen(args.models, cot_subset=args.cot_subset)
    elif args.cmd == "probes":
        phase_fit_probes(args.model, layers=args.layers, operand_max=args.operand_max)
    elif args.cmd == "planes":
        phase_build_planes(args.model, layers=args.layers)
    elif args.cmd == "patch":
        configure_hf_cache()
        tok = load_tokenizer(args.model)
        model = load_text_backbone(args.model, device="cuda", dtype=torch.bfloat16)
        base_cache: dict[str, Any] = {}
        try:
            for rdir in args.run_dirs:
                phase_causal_patching(
                    args.model, Path(rdir), args.supervise_layer,
                    site=args.site, model=model, tok=tok, base_cache=base_cache,
                )
        finally:
            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
