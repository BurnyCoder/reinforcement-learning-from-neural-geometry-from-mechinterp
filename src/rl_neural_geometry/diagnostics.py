"""Reward-hacking diagnostics (Goodhart gap, CoT entropy) and off-target perplexity preservation.

Grounded in:
- Prasad et al. (2026, arXiv:2602.10067, Sec. 4.3 & Fig. 9c): Probe transfer & off-target checks
- Todd et al. (2026, arXiv:2611.26832, App. A.5 Table 8): WikiText perplexity preservation
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from .geometry import per_rollout_geometry_reward
from .model import capture_encoded_batch


def cot_reward_hacking_metrics(completions: list[str], parsed_month_mentions: list[int] | None = None) -> dict[str, float]:
    """Compute distinct-2 n-gram diversity, repetition ratio, and month-keyword stuffing."""
    if not completions:
        return {"distinct_2": float("nan"), "mean_words": float("nan"), "repetition_rate": float("nan")}
    all_bigrams: list[tuple[str, str]] = []
    word_counts: list[int] = []
    repeat_flags: list[float] = []
    for text in completions:
        words = text.lower().split()
        word_counts.append(len(words))
        bgs = list(zip(words, words[1:]))
        all_bigrams.extend(bgs)
        if len(bgs) >= 4:
            repeat_flags.append(1.0 - (len(set(bgs)) / len(bgs)))
        else:
            repeat_flags.append(0.0)
    distinct_2 = len(set(all_bigrams)) / max(len(all_bigrams), 1)
    out = {
        "distinct_2": float(distinct_2),
        "mean_words": float(np.mean(word_counts)),
        "repetition_rate": float(np.mean(repeat_flags)),
    }
    if parsed_month_mentions is not None:
        out["mean_month_mentions"] = float(np.mean(parsed_month_mentions))
        out["excessive_month_stuffing_rate"] = float(np.mean([m > 4 for m in parsed_month_mentions]))
    return out


# Fixed domain-neutral English evaluation passages for deterministic off-target perplexity auditing
# (supplemented by WikiText-2 test split when available in local cache / online).
_FALLBACK_PPL_TEXTS: list[str] = [
    (
        "The history of maritime navigation reflects a gradual synthesis of astronomy, cartography, and "
        "mechanical engineering. Early sailors relied upon coastal landmarks and prevailing seasonal winds, "
        "whereas later navigators measured solar altitude with astrolabes and sextants to determine latitude "
        "across open ocean basins."
    ),
    (
        "Modern cellular biology investigates how protein complexes assemble into dynamic machines that "
        "transport cargo, repair damaged DNA strands, and regulate metabolic pathways. Cryo-electron microscopy "
        "has enabled researchers to resolve these macromolecules at near-atomic resolution without crystallization."
    ),
    (
        "In classical mechanics, conservation laws emerge directly from continuous symmetries of the underlying "
        "Lagrangian according to Noether's theorem. Spatial translation invariance yields conservation of linear "
        "momentum, while rotational invariance corresponds to the conservation of angular momentum."
    ),
    (
        "Urban transit networks balance accessibility, capital cost, and passenger throughput across dense "
        "metropolitan corridors. Dedicated bus lanes and grade-separated rail lines reduce travel time variance, "
        "encouraging commuters to shift away from private vehicles during peak hours."
    ),
    (
        "Statistical inference distinguishes between parameter estimation and out-of-sample prediction. "
        "Cross-validation and held-out test partitions protect analysts from overfitting finite datasets, "
        "ensuring that reported error rates reflect genuine generalization rather than memorization."
    ),
    (
        "Volcanic island arcs form along convergent tectonic plate boundaries where dense oceanic lithosphere "
        "subducts beneath an overriding plate. Dehydration of subducted minerals lowers the melting temperature "
        "of the overlying mantle wedge, generating buoyant magma that rises toward the surface."
    ),
    (
        "Acoustic instruments produce complex harmonic spectra determined by resonator geometry and material "
        "elasticity. Stringed instruments couple vibrating strings to wooden soundboards via a bridge, amplifying "
        "overtones that give each instrument its recognizable timbre."
    ),
    (
        "Algorithmic graph theory provides efficient procedures for shortest paths, minimum spanning trees, and "
        "maximum network flows. Priority queues implemented with binary or Fibonacci heaps reduce asymptotic "
        "runtime on sparse graphs containing millions of vertices and edges."
    ),
]


def load_wikitext_eval_texts(max_docs: int = 40) -> tuple[list[str], str]:
    """Load held-out WikiText-2 test passages (or deterministic fallback if unavailable)."""
    try:
        from datasets import load_dataset

        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
        docs = [row["text"].strip() for row in ds if len(row["text"].strip()) > 200]
        if len(docs) >= 16:
            return docs[:max_docs], "Salesforce/wikitext-2-raw-v1:test"
    except Exception:
        pass
    return _FALLBACK_PPL_TEXTS, "builtin_english_probing_passages"


@torch.no_grad()
def evaluate_perplexity(
    model: Any,
    tokenizer: Any,
    texts: list[str] | None = None,
    max_length: int = 256,
) -> dict[str, Any]:
    """Compute token-weighted perplexity on held-out general English text (off-target safety check)."""
    source = "custom"
    if texts is None:
        texts, source = load_wikitext_eval_texts()
    device = next(model.parameters()).device
    total_nll = 0.0
    total_tokens = 0
    for txt in texts:
        enc = tokenizer(txt, return_tensors="pt", truncation=True, max_length=max_length).to(device)
        ids = enc["input_ids"]
        if ids.shape[1] < 4:
            continue
        logits = model(input_ids=ids, use_cache=False).logits[0, :-1, :].float()
        targets = ids[0, 1:]
        nll = float(F.cross_entropy(logits, targets, reduction="sum").cpu())
        total_nll += nll
        total_tokens += int(targets.numel())
    mean_nll = total_nll / max(total_tokens, 1)
    return {
        "source": source,
        "n_texts": len(texts),
        "n_tokens": total_tokens,
        "mean_nll": mean_nll,
        "perplexity": float(math.exp(min(mean_nll, 50.0))),
    }


@torch.no_grad()
def audit_probe_transfer(
    model: Any,
    tokenizer: Any,
    prompts: list[str],
    pre_answer_texts: list[str],
    values_by_carrier: dict[str, np.ndarray],
    plane_records: dict[str, dict[str, Any]],
    carriers: list[str],
    periods: list[int],
    supervise_layer: int,
    site: str,
    attach_student_ctx: Any,
) -> dict[str, float]:
    """Compare frozen-base vs. live-student probe rewards on the same CoT rollouts (Prasad et al. Fig. 9c)."""
    prev_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    try:
        combined = [p + pa for p, pa in zip(prompts, pre_answer_texts)]
        enc = tokenizer(combined, return_tensors="pt", padding=True, truncation=True, max_length=256)
    finally:
        tokenizer.padding_side = prev_side

    acts_base = capture_encoded_batch(model, enc["input_ids"], enc["attention_mask"], supervise_layer, site, microbatch=32)
    with attach_student_ctx:
        acts_student = capture_encoded_batch(model, enc["input_ids"], enc["attention_mask"], supervise_layer, site, microbatch=32)

    r_base, info_base = per_rollout_geometry_reward(acts_base, values_by_carrier, plane_records, carriers, periods)
    r_stud, info_stud = per_rollout_geometry_reward(acts_student, values_by_carrier, plane_records, carriers, periods)
    rb = r_base.cpu().numpy()
    rs = r_stud.cpu().numpy()
    corr = float(np.corrcoef(rb, rs)[0, 1]) if (np.std(rb) > 1e-8 and np.std(rs) > 1e-8) else float("nan")
    return {
        "base_probe_reward": float(rb.mean()),
        "student_probe_reward": float(rs.mean()),
        "reward_gap_student_minus_base": float(rs.mean() - rb.mean()),
        "pearson_r_base_vs_student": corr,
        "base_ring_r2": info_base["mean_ring_r2"],
        "student_ring_r2": info_stud["mean_ring_r2"],
    }
