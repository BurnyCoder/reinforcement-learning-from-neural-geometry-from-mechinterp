"""Evaluation suite: direct & CoT accuracy, geometry R^2, bootstrap CIs, and McNemar tests.

Direct-prompt restricted argmax & band summaries grounded in:
https://github.com/goodfire-ai/geometric-supervision/blob/main/src/months/evaluate.py
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import binomtest

from . import data
from .geometry import (
    circular_order_consistency,
    class_geometry,
    class_separation,
    project_activations,
    ring_r2,
)
from .model import capture_encoded_batch


@torch.no_grad()
def evaluate_direct(
    model: Any,
    tokenizer: Any,
    prompts: list[str],
    answer_indices: np.ndarray,
    month_spec: dict[str, Any],
    batch_size: int = 32,
) -> dict[str, Any]:
    """Score direct single-token prompts; handles both single-token and multi-token months."""
    device = next(model.parameters()).device
    prev_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    try:
        if month_spec["single_token_ids"] is not None:
            month_ids_t = torch.tensor(month_spec["single_token_ids"], device=device, dtype=torch.long)
            month_logits_list, preds_list, nll_list, top1_is_month = [], [], [], []
            for s in range(0, len(prompts), batch_size):
                chunk = prompts[s : s + batch_size]
                enc = tokenizer(chunk, return_tensors="pt", padding=True).to(device)
                logits = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], use_cache=False).logits[:, -1, :].float()
                cand = logits.index_select(1, month_ids_t)
                ans = torch.as_tensor(answer_indices[s : s + len(chunk)], device=device, dtype=torch.long)
                target_ids = month_ids_t[ans]
                nll = F.cross_entropy(logits, target_ids, reduction="none")
                top1 = logits.argmax(dim=1)
                is_m = (top1[:, None] == month_ids_t[None, :]).any(dim=1)
                month_logits_list.append(cand.cpu().numpy())
                preds_list.append(cand.argmax(dim=1).cpu().numpy())
                nll_list.append(nll.cpu().numpy())
                top1_is_month.append(is_m.cpu().numpy())
            return {
                "month_logits": np.concatenate(month_logits_list).astype(np.float32),
                "predictions": np.concatenate(preds_list).astype(np.int64),
                "nll": np.concatenate(nll_list).astype(np.float32),
                "top1_is_month_rate": float(np.concatenate(top1_is_month).mean()),
            }
        # Fallback for tokenizers where some months span >1 token: score exact multi-token log-prob
        month_seqs = month_spec["token_sequences"]
        scores = np.zeros((len(prompts), 12), dtype=np.float32)
        for i, prompt in enumerate(prompts):
            p_ids = tokenizer.encode(prompt, add_special_tokens=True)
            for m_idx, m_seq in enumerate(month_seqs):
                full = torch.tensor([p_ids + m_seq], device=device, dtype=torch.long)
                logits = model(input_ids=full, use_cache=False).logits[0, len(p_ids) - 1 : -1, :].float()
                targets = full[0, len(p_ids) :]
                scores[i, m_idx] = float(-F.cross_entropy(logits, targets, reduction="sum").cpu())
        preds = scores.argmax(axis=1).astype(np.int64)
        nll = -scores[np.arange(len(prompts)), answer_indices]
        return {
            "month_logits": scores,
            "predictions": preds,
            "nll": nll.astype(np.float32),
            "top1_is_month_rate": float("nan"),
        }
    finally:
        tokenizer.padding_side = prev_side


@torch.no_grad()
def evaluate_cot(
    model: Any,
    tokenizer: Any,
    rows: list[dict[str, Any]],
    max_new_tokens: int = 72,
    batch_size: int = 24,
    prompt_mode: str = "raw",
    enable_thinking: bool = False,
) -> dict[str, Any]:
    """Greedy CoT evaluation for Track A RLFR / RLVR models + reward-hacking diagnostics."""
    device = next(model.parameters()).device
    cot_prompts = data.format_cot_prompts(rows, tokenizer, prompt_mode=prompt_mode, enable_thinking=enable_thinking)
    prev_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    completions: list[str] = []
    parsed: list[dict[str, Any]] = []
    comp_lengths: list[int] = []
    try:
        for s in range(0, len(cot_prompts), batch_size):
            chunk = cot_prompts[s : s + batch_size]
            enc = tokenizer(chunk, return_tensors="pt", padding=True).to(device)
            plen = enc["input_ids"].shape[1]
            gen = model.generate(
                input_ids=enc["input_ids"],
                attention_mask=enc["attention_mask"],
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
                use_cache=True,
            )
            for idx in range(len(chunk)):
                c_ids = gen[idx, plen:]
                if tokenizer.eos_token_id is not None:
                    hits = (c_ids == tokenizer.eos_token_id).nonzero(as_tuple=False)
                    if len(hits) > 0:
                        c_ids = c_ids[: int(hits[0].item()) + 1]
                comp_lengths.append(int(c_ids.numel()))
                txt = tokenizer.decode(c_ids, skip_special_tokens=True)
                completions.append(txt)
                parsed.append(data.parse_cot_completion(txt))
    finally:
        tokenizer.padding_side = prev_side

    preds = np.asarray([p["predicted_index"] for p in parsed], dtype=np.int64)
    strict_preds = np.asarray([p["strict_predicted_index"] for p in parsed], dtype=np.int64)
    ans = data.answers(rows)
    sum_vals = data.sums(rows)
    return {
        "predictions": preds,
        "strict_predictions": strict_preds,
        "bands": data.band_summary(preds, ans, sum_vals)["bands"],
        "strict_bands": data.band_summary(strict_preds, ans, sum_vals)["bands"],
        "per_sum": data.band_summary(preds, ans, sum_vals)["per_sum"],
        "format_rate": float(np.mean([p["has_answer_tag"] for p in parsed])),
        "mean_month_mentions": float(np.mean([p["month_mention_count"] for p in parsed])),
        "mean_comp_tokens": float(np.mean(comp_lengths)),
        "completions": completions,
        "pre_answer_texts": [p["pre_answer_text"] for p in parsed],
    }


@torch.no_grad()
def evaluate_geometry(
    model: Any,
    tokenizer: Any,
    rows: list[dict[str, Any]],
    prompts: list[str],
    plane_records: dict[str, dict[str, Any]],
    supervise_layer: int,
    site: str = "resid",
    batch_size: int = 48,
) -> dict[str, Any]:
    """Measure Procrustes R^2, separation, spread ratio, and circular order on 2-24 and 25-96."""
    prev_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    try:
        enc = tokenizer(prompts, return_tensors="pt", padding=True)
        acts = capture_encoded_batch(
            model, enc["input_ids"], enc["attention_mask"], supervise_layer, site, microbatch=batch_size
        )
    finally:
        tokenizer.padding_side = prev_side

    sum_vals = data.sums(rows)
    splits = {
        "2-24": sum_vals <= 24,
        "25-96": sum_vals >= 25,
        "2-96": np.ones(len(rows), dtype=bool),
    }
    vals_map = {
        "input-month": data.carrier_values("input-month", rows),
        "offset": data.carrier_values("offset", rows),
        "sum": data.carrier_values("sum", rows, allow_answer_carrier=True),
    }

    report: dict[str, Any] = {"planes": {}, "centroids_2d": {}}
    for key, rec in sorted(plane_records.items()):
        carrier, p_str = key.split("__p")
        period = int(p_str)
        pts = project_activations(acts, rec).cpu().numpy()
        vals = vals_map[carrier]
        plane_out: dict[str, Any] = {}
        for s_name, mask in splits.items():
            pts_s = pts[mask]
            vals_s = vals[mask]
            r2 = ring_r2(pts_s, vals_s, period)
            sep = class_separation(pts_s, vals_s, period)
            plane_out[s_name] = {"ring_r2": r2, "class_separation": sep}
        # Save 2D class centroids on full 2-96 for visualization (modulo period)
        mod_vals = np.remainder(vals, period)
        uniq = sorted(int(v) for v in np.unique(mod_vals))
        centroids = np.stack([pts[mod_vals == v].mean(axis=0) for v in uniq])
        order_stats = circular_order_consistency(centroids, period=period) if len(uniq) >= 3 else {}
        plane_out["circular_order"] = order_stats
        report["planes"][key] = plane_out
        report["centroids_2d"][key] = {
            "values": uniq,
            "centroids": centroids.tolist(),
            "base_center": rec["base_center"].tolist(),
            "base_orientation": rec["base_orientation"].tolist(),
            "base_radius": float(rec["base_centroid_radius"]),
        }
    return report


# ---------------------------------------------------------------------------
# Statistical Rigor: Bootstrap 95% CIs, Paired McNemar, Holm-Bonferroni, Cohen's h
# ---------------------------------------------------------------------------

def bootstrap_accuracy_ci(
    hits: np.ndarray, n_resamples: int = 10000, alpha: float = 0.05, seed: int = 42
) -> dict[str, float]:
    hits = np.asarray(hits, dtype=np.float64)
    n = len(hits)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    means = hits[idx].mean(axis=1)
    lo = float(np.quantile(means, alpha / 2.0))
    hi = float(np.quantile(means, 1.0 - alpha / 2.0))
    return {"mean": float(hits.mean()), "ci_low": lo, "ci_high": hi, "n": int(n)}


def paired_bootstrap_delta_ci(
    hits_a: np.ndarray, hits_b: np.ndarray, n_resamples: int = 10000, alpha: float = 0.05, seed: int = 42
) -> dict[str, float]:
    """Percentile bootstrap 95% CI of the paired accuracy difference acc(A) - acc(B).

    Local: resamples prompt indices jointly for A and B (paired design), so the CI reflects
    the per-prompt correlation between the two runs, unlike two independent accuracy CIs.
    Global: gives the README / figures an error bar on the *difference* versus the matched base.
    Source: Efron & Tibshirani (1993), An Introduction to the Bootstrap, ch. 13 (percentile interval).
    """
    d = np.asarray(hits_a, dtype=np.float64) - np.asarray(hits_b, dtype=np.float64)  # per-prompt difference in {-1, 0, 1}
    n = len(d)
    rng = np.random.default_rng(seed)  # same seed convention as bootstrap_accuracy_ci
    means = d[rng.integers(0, n, size=(n_resamples, n))].mean(axis=1)  # one paired-resample mean difference per row
    lo, hi = np.quantile(means, [alpha / 2.0, 1.0 - alpha / 2.0])
    return {"delta": float(d.mean()), "ci_low": float(lo), "ci_high": float(hi), "n": int(n)}


def paired_mcnemar_test(hits_a: np.ndarray, hits_b: np.ndarray) -> dict[str, Any]:
    """Exact two-sided paired McNemar test comparing binary correctness arrays A vs B."""
    a = np.asarray(hits_a, dtype=bool)
    b = np.asarray(hits_b, dtype=bool)
    b01 = int((~a & b).sum())  # B right, A wrong
    b10 = int((a & ~b).sum())  # A right, B wrong
    n_disc = b01 + b10
    p_val = 1.0 if n_disc == 0 else float(binomtest(min(b01, b10), n_disc, 0.5, alternative="two-sided").pvalue)
    # Cohen's h for difference in proportions
    pa = float(a.mean())
    pb = float(b.mean())
    cohen_h = float(2.0 * math.asin(math.sqrt(max(0.0, min(1.0, pa)))) - 2.0 * math.asin(math.sqrt(max(0.0, min(1.0, pb)))))
    return {
        "acc_a": pa,
        "acc_b": pb,
        "delta": pa - pb,
        "a_only_correct": b10,
        "b_only_correct": b01,
        "p_value": p_val,
        "cohen_h": cohen_h,
    }


def holm_bonferroni(p_values: list[float]) -> list[float]:
    """Step-down Holm-Bonferroni adjusted p-values preserving original order."""
    m = len(p_values)
    order = np.argsort(p_values)
    adjusted = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, float(p_values[idx]) * (m - rank))
        running_max = max(running_max, val)
        adjusted[idx] = running_max
    return adjusted.tolist()
