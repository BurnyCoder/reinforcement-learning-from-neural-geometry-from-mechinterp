"""Causal activation patching: subspace sufficiency, necessity, and SVD difference analysis.

Grounded directly in:
- Todd et al. (2026, arXiv:2611.26832, Sec. 3.3 & App. A.4, Tables 6-7):
  https://github.com/goodfire-ai/geometric-supervision/blob/main/src/months/patching.py
- Engels et al. (2024, arXiv:2405.14860, Sec. 5.1): circular subspace interventions.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import torch

from . import data
from .model import decoder_layers


def random_subspace(hidden: int, rank: int, seed: int = 42) -> torch.Tensor:
    """Orthonormal basis [hidden, rank] of a random subspace."""
    gen = torch.Generator().manual_seed(seed)
    g = torch.randn(hidden, rank, generator=gen, dtype=torch.float32)
    q, _ = torch.linalg.qr(g)
    return q[:, :rank]


def plane_subspace_basis(plane_records: dict[str, dict[str, Any]], keys: list[str] | None = None) -> torch.Tensor:
    """Orthonormal column basis [hidden, r] spanning the chosen probe planes."""
    use_keys = sorted(plane_records.keys()) if keys is None else keys
    stacked = torch.cat([plane_records[k]["weight"].float() for k in use_keys], dim=0)  # [2*P, d]
    _, svals, vh = torch.linalg.svd(stacked.double(), full_matrices=False)
    rank = int((svals > svals[0] * 1e-6).sum().item())
    return vh[:rank].T.float().contiguous()


def difference_subspace(
    base_states: torch.Tensor, donor_states: torch.Tensor, rank: int, centered: bool = True
) -> torch.Tensor:
    """Top-`rank` right singular vectors [hidden, rank] of (donor - base) activations."""
    diff = (donor_states - base_states).double()
    if centered:
        diff = diff - diff.mean(dim=0, keepdim=True)
    _, _, vh = torch.linalg.svd(diff, full_matrices=False)
    k = min(rank, vh.shape[0])
    return vh[:k].T.float().contiguous()


class SitePatch:
    """Hook that reads and optionally replaces the final-token hidden state at (layer, site)."""

    def __init__(self, model: Any, layer: int, site: str = "resid"):
        self.blocks = decoder_layers(model)
        self.layer = int(layer)
        self.site = site
        self.captured: torch.Tensor | None = None
        self.replacement: torch.Tensor | None = None
        self._handle: Any = None

    def __enter__(self):
        block = self.blocks[self.layer]
        if self.site == "mlp_input":
            def pre_hook(module, args):
                h = args[0]
                self.captured = h[:, -1, :].detach().float().cpu()
                if self.replacement is None:
                    return None
                h_new = h.clone()
                h_new[:, -1, :] = self.replacement.to(h.device, h.dtype)
                return (h_new,) + tuple(args[1:])
            self._handle = block.mlp.register_forward_pre_hook(pre_hook)
        else:
            def hook(module, inputs, output):
                h = output[0] if isinstance(output, tuple) else output
                self.captured = h[:, -1, :].detach().float().cpu()
                if self.replacement is None:
                    return None
                h_new = h.clone()
                h_new[:, -1, :] = self.replacement.to(h.device, h.dtype)
                return (h_new,) + tuple(output[1:]) if isinstance(output, tuple) else h_new
            self._handle = block.register_forward_hook(hook)
        return self

    def __exit__(self, *exc_info):
        if self._handle is not None:
            self._handle.remove()


@torch.no_grad()
def score_with_subspace_patch(
    model: Any,
    tokenizer: Any,
    prompts: list[str],
    answer_indices: np.ndarray,
    sum_values: np.ndarray,
    month_spec: dict[str, Any],
    layer: int,
    site: str = "resid",
    donor_states: torch.Tensor | None = None,  # [N, d] on CPU
    basis: torch.Tensor | None = None,         # [d, r] orthonormal on CPU
    batch_size: int = 32,
    own_states: torch.Tensor | None = None,    # optional pre-captured recipient states [N, d] to skip redundant forward pass
) -> tuple[dict[str, float], torch.Tensor, np.ndarray]:
    """Patch `h <- h - Q Q^T h + Q Q^T h_donor` at (layer, site) and evaluate month accuracy."""
    if month_spec["single_token_ids"] is None:
        raise RuntimeError("Single-token month IDs required for fast subspace patching")
    device = next(model.parameters()).device
    month_ids_t = torch.tensor(month_spec["single_token_ids"], device=device, dtype=torch.long)
    prev_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    preds, captured = [], []
    try:
        with SitePatch(model, layer, site) as patch:
            for s in range(0, len(prompts), batch_size):
                enc = tokenizer(prompts[s : s + batch_size], return_tensors="pt", padding=True).to(device)
                n = enc["input_ids"].shape[0]
                if donor_states is not None and basis is not None:
                    if own_states is not None:
                        own = own_states[s : s + n].float()
                    else:
                        patch.replacement = None
                        model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], use_cache=False)
                        own = patch.captured  # [n, d] CPU float32
                        assert own is not None
                    donor_mb = donor_states[s : s + n].float()
                    patch.replacement = own - (own @ basis) @ basis.T + (donor_mb @ basis) @ basis.T
                logits = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], use_cache=False).logits[:, -1, :].float()
                patch.replacement = None
                assert patch.captured is not None
                captured.append(patch.captured.clone())
                preds.append(logits.index_select(1, month_ids_t).argmax(dim=1).cpu().numpy())
    finally:
        tokenizer.padding_side = prev_side

    preds_arr = np.concatenate(preds).astype(np.int64)
    summary = data.band_summary(preds_arr, answer_indices, sum_values)["bands"]
    accs = {k: float(v["accuracy"]) for k, v in summary.items()}
    return accs, torch.cat(captured, dim=0), preds_arr


def synthetic_group_mean_states(states: torch.Tensor, group_values: np.ndarray) -> torch.Tensor:
    """Replace each prompt's state with the mean state of all prompts sharing `group_values` (Todd et al. Table 7)."""
    out = states.clone().float()
    vals = np.asarray(group_values)
    for v in np.unique(vals):
        mask = torch.as_tensor(vals == v, dtype=torch.bool)
        out[mask] = out[mask].mean(dim=0, keepdim=True)
    return out
