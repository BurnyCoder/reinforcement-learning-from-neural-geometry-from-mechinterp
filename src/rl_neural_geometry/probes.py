"""Leak-free probe fitting and frozen plane-record builders (G1 Period-12 & G2 Fourier).

Grounded in:
- Todd et al. (2026, arXiv:2611.26832) & Feucht et al. (2026, arXiv:2605.01148):
  https://github.com/goodfire-ai/geometric-supervision/blob/main/src/months/probes/fit.py
  https://github.com/goodfire-ai/geometric-supervision/blob/main/src/months/planes/records.py
- Engels et al. (2024, arXiv:2405.14860, Eq. 5): PCA-reduced period-12 circular probe.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.linear_model import Ridge
from torch import nn

from .geometry import class_geometry, procrustes_frame as common_procrustes_frame

SHUFFLE_SEED = 167000
CONSTANT_TARGET_TOL = 1e-6


# ---------------------------------------------------------------------------
# G2: Batched Fourier probes on plain "{a}+{b}=" prompts (Feucht / Todd)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ProbeSlot:
    carrier: str
    period: int
    function: str  # "sin" or "cos"


def fourier_probe_slots(
    carriers: list[str],
    periods: list[int],
) -> list[ProbeSlot]:
    slots: list[ProbeSlot] = []
    for carrier in carriers:
        for period in periods:
            for fn in ("sin", "cos"):
                slots.append(ProbeSlot(carrier, int(period), fn))
    return slots


def train_test_indices(n: int, test_fraction: float = 0.2, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    n_test = int(math.ceil(test_fraction * n))
    perm = np.random.RandomState(seed).permutation(n)
    return perm[n_test:], perm[:n_test]


def _targets_for_slots(
    slots: list[ProbeSlot], values: dict[str, np.ndarray], indices: np.ndarray
) -> np.ndarray:
    cols = []
    for slot in slots:
        angles = 2.0 * np.pi * values[slot.carrier][indices] / float(slot.period)
        cols.append(np.sin(angles) if slot.function == "sin" else np.cos(angles))
    return np.stack(cols, axis=1).astype(np.float32)


def _r_squared(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    res = ((target - pred) ** 2).sum(dim=0)
    tot = ((target - target.mean(dim=0, keepdim=True)) ** 2).sum(dim=0)
    r2 = 1.0 - res / tot.clamp_min(1e-12)
    return torch.where(tot > 1e-8, r2, torch.full_like(r2, float("nan")))


def fit_fourier_probes_batched(
    activations: torch.Tensor,
    values: dict[str, np.ndarray],
    carriers: list[str],
    periods: list[int],
    device: str = "cuda",
    epochs: int = 400,
    lr: float = 1e-3,
    init_seed: int = 42,
    split_seed: int = 42,
) -> dict[str, Any]:
    """Fit all sin/cos Fourier linear probes jointly on GPU (mathematically equivalent to
    independent per-probe Adam; see goodfire-ai/geometric-supervision/src/months/probes/fit.py).
    """
    prev_tf32_mm = torch.backends.cuda.matmul.allow_tf32
    prev_tf32_cudnn = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        slots = fourier_probe_slots(carriers, periods)
        train_idx, test_idx = train_test_indices(activations.shape[0], seed=split_seed)
        x_train = activations[train_idx].to(device, torch.float32)
        x_test = activations[test_idx].to(device, torch.float32)
        y_train = torch.as_tensor(_targets_for_slots(slots, values, train_idx), device=device)
        y_test = torch.as_tensor(_targets_for_slots(slots, values, test_idx), device=device)

        trained = y_train.std(dim=0) >= CONSTANT_TARGET_TOL
        torch.manual_seed(init_seed)
        weights_list, biases_list = [], []
        hidden = activations.shape[1]
        for _ in range(len(slots)):
            lin = nn.Linear(hidden, 1)
            weights_list.append(lin.weight.detach().clone().reshape(-1))
            biases_list.append(lin.bias.detach().clone().reshape(()))
        weight = nn.Parameter(torch.stack(weights_list).to(device))
        bias = nn.Parameter(torch.stack(biases_list).to(device))

        opt = torch.optim.Adam([weight, bias], lr=lr)
        n_train = float(x_train.shape[0])
        for _ in range(epochs):
            opt.zero_grad(set_to_none=True)
            pred = x_train @ weight.T + bias
            loss = ((pred - y_train) ** 2)[:, trained].sum() / n_train
            loss.backward()
            opt.step()

        with torch.no_grad():
            r2 = _r_squared(x_test @ weight.T + bias, y_test)
            r2[~trained] = float("nan")

        by_slot = {s: idx for idx, s in enumerate(slots)}
        planes: dict[str, dict[str, Any]] = {}
        for slot in slots:
            if slot.function != "cos":
                continue
            ci = by_slot[slot]
            si = by_slot[ProbeSlot(slot.carrier, slot.period, "sin")]
            planes[f"{slot.carrier}__p{slot.period}"] = {
                "weight": torch.stack([weight[ci], weight[si]]).detach().cpu().numpy().astype(np.float32),
                "bias": torch.stack([bias[ci], bias[si]]).detach().cpu().numpy().astype(np.float32),
                "r2": {"cos": float(r2[ci].cpu()), "sin": float(r2[si].cpu())},
                "probe_source": "fourier_addition",
            }
        return planes
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32_mm
        torch.backends.cudnn.allow_tf32 = prev_tf32_cudnn


# ---------------------------------------------------------------------------
# G1: Engels Period-12 Month Circular Probes on Neutral Calendar Prompts
# ---------------------------------------------------------------------------

def fit_month_circle_probe(
    activations: np.ndarray,
    month_indices: np.ndarray,
    template_ids: np.ndarray,
    ridge_alpha: float = 10.0,
    pca_k: int = 5,
    test_template_fraction: float = 0.2,
    seed: int = 42,
) -> dict[str, Any]:
    """Fit leak-free period-12 month circle probes with template-grouped 80/20 split.

    Fits BOTH:
      1. Ridge linear probe directly from d_model -> (cos(2*pi*m/12), sin(2*pi*m/12))
      2. Engels et al. (2024, Eq. 5) top-k PCA circular probe (k=5)
    Returns the full affine map (weight [2, d], bias [2]) and held-out template R^2 for both.
    """
    x = np.asarray(activations, dtype=np.float64)
    m = np.asarray(month_indices, dtype=np.int64)
    t_ids = np.asarray(template_ids, dtype=np.int64)

    unique_t = np.unique(t_ids)
    rng = np.random.RandomState(seed)
    perm_t = rng.permutation(unique_t)
    n_test_t = max(1, int(math.ceil(test_template_fraction * len(unique_t))))
    test_t = set(perm_t[:n_test_t].tolist())
    test_mask = np.isin(t_ids, list(test_t))
    train_mask = ~test_mask

    angles = 2.0 * np.pi * m / 12.0
    y = np.stack([np.cos(angles), np.sin(angles)], axis=1)

    # 1. Ridge probe in full residual space
    ridge = Ridge(alpha=ridge_alpha)
    ridge.fit(x[train_mask], y[train_mask])
    y_pred_ridge = ridge.predict(x[test_mask])
    r2_ridge_cos = float(1.0 - np.sum((y[test_mask, 0] - y_pred_ridge[:, 0]) ** 2) / np.sum((y[test_mask, 0] - y[test_mask, 0].mean()) ** 2))
    r2_ridge_sin = float(1.0 - np.sum((y[test_mask, 1] - y_pred_ridge[:, 1]) ** 2) / np.sum((y[test_mask, 1] - y[test_mask, 1].mean()) ** 2))

    # 2. Engels et al. (2024, Eq. 5) PCA-k circular probe
    mean_tr = x[train_mask].mean(axis=0, keepdims=True)
    x_tr_c = x[train_mask] - mean_tr
    _, _, vt = np.linalg.svd(x_tr_c, full_matrices=False)
    k = min(pca_k, vt.shape[0])
    w_pca = vt[:k]  # [k, d]
    z_tr = x_tr_c @ w_pca.T
    # Ordinary least squares in k-D PCA space
    p_mat, _, _, _ = np.linalg.lstsq(
        np.concatenate([z_tr, np.ones((len(z_tr), 1))], axis=1),
        y[train_mask],
        rcond=None,
    )
    p_lin = p_mat[:-1].T  # [2, k]
    p_bias = p_mat[-1]    # [2]
    # Fold mean subtraction into affine map: (x - mean) @ w_pca.T @ p_lin.T + p_bias
    w_engels = p_lin @ w_pca  # [2, d]
    b_engels = p_bias - (mean_tr[0] @ w_engels.T)
    y_pred_engels = x[test_mask] @ w_engels.T + b_engels[None, :]
    r2_engels_cos = float(1.0 - np.sum((y[test_mask, 0] - y_pred_engels[:, 0]) ** 2) / np.sum((y[test_mask, 0] - y[test_mask, 0].mean()) ** 2))
    r2_engels_sin = float(1.0 - np.sum((y[test_mask, 1] - y_pred_engels[:, 1]) ** 2) / np.sum((y[test_mask, 1] - y[test_mask, 1].mean()) ** 2))

    ridge_mean_r2 = 0.5 * (r2_ridge_cos + r2_ridge_sin)
    engels_mean_r2 = 0.5 * (r2_engels_cos + r2_engels_sin)
    use_ridge = ridge_mean_r2 >= engels_mean_r2

    return {
        "weight": (ridge.coef_ if use_ridge else w_engels).astype(np.float32),
        "bias": (ridge.intercept_ if use_ridge else b_engels).astype(np.float32),
        "r2": {
            "cos": r2_ridge_cos if use_ridge else r2_engels_cos,
            "sin": r2_ridge_sin if use_ridge else r2_engels_sin,
        },
        "ridge_r2": {"cos": r2_ridge_cos, "sin": r2_ridge_sin, "mean": ridge_mean_r2},
        "engels_pca_r2": {"cos": r2_engels_cos, "sin": r2_engels_sin, "mean": engels_mean_r2},
        "engels_weight": w_engels.astype(np.float32),
        "engels_bias": b_engels.astype(np.float32),
        "probe_source": "neutral_calendar_ridge" if use_ridge else "neutral_calendar_engels_pca",
    }


# ---------------------------------------------------------------------------
# Frozen Plane Records & Falsification Controls (Random / Span / Shuffled)
# ---------------------------------------------------------------------------

def shuffled_class_rows(classes: np.ndarray, seed: int = SHUFFLE_SEED) -> np.ndarray:
    """Fixed deranged/permuted row mapping for the shuffled-targets falsification control."""
    vals = np.asarray(sorted(int(v) for v in classes), dtype=np.int64)
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(vals)
    # Guarantee it is not the identity permutation
    if len(vals) > 1 and np.array_equal(shuffled, vals):
        shuffled = np.roll(shuffled, 1)
    row_of = {int(v): idx for idx, v in enumerate(vals)}
    return np.asarray([row_of[int(t)] for t in shuffled], dtype=np.int64)


def build_plane_record(
    weight: np.ndarray,
    bias: np.ndarray,
    points: np.ndarray,
    values: np.ndarray,
    period: int,
    probe_source: str = "fit",
    shuffle_seed: int = SHUFFLE_SEED,
) -> dict[str, Any]:
    """Assemble one frozen plane record from base-model training activations (sums 2..24 ONLY)."""
    weight = np.asarray(weight, dtype=np.float32)
    bias = np.asarray(bias, dtype=np.float32)
    if weight.ndim != 2 or weight.shape[0] != 2 or bias.shape != (2,):
        raise ValueError(f"Expected weight [2, d] and bias [2], got {weight.shape}, {bias.shape}")
    if not (np.isfinite(weight).all() and np.isfinite(bias).all()):
        raise ValueError("Probe weights/biases must be finite")

    geom = class_geometry(points, values)
    classes_f = geom["classes"].astype(np.float64)
    angles = 2.0 * np.pi * (classes_f % period) / float(period)
    ideal = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    frame = common_procrustes_frame(geom["centroids"], ideal)

    return {
        "weight": torch.from_numpy(weight.copy()),
        "bias": torch.from_numpy(bias.copy()),
        "period": int(period),
        "classes": torch.from_numpy(geom["classes"].astype(np.int64)),
        "class_centroids": torch.from_numpy(geom["centroids"].astype(np.float32)),
        "base_centroid_radius": float(geom["centroid_radius"]),
        "base_within_rms": float(geom["within_rms"]),
        "base_center": torch.from_numpy(frame["center"].astype(np.float32)),
        "base_orientation": torch.from_numpy(frame["orientation"].astype(np.float32)),
        "orientation_determinant": float(frame["determinant"]),
        "shuffle_mapping": torch.from_numpy(shuffled_class_rows(geom["classes"], shuffle_seed)),
        "probe_source": probe_source,
    }


def build_control_planes(
    canonical_records: dict[str, dict[str, Any]],
    activations: np.ndarray,
    values_by_carrier: dict[str, np.ndarray],
    mode: str,
    seed: int = 42,
) -> dict[str, dict[str, Any]]:
    """Build norm-matched falsification control planes ('random' or 'span').

    Grounded in goodfire-ai/geometric-supervision/scripts/months/03_build_planes.py:
      - random: fresh orthonormal Gaussian pairs in full R^d, scaled to real probe norms.
      - span:   random orthonormal rotation inside the real planes' span (scrambled pairing).
    """
    if mode not in ("random", "span"):
        raise ValueError(f"mode must be 'random' or 'span', got {mode!r}")
    rng = np.random.default_rng(seed)
    hidden = activations.shape[1]
    keys = sorted(canonical_records.keys())

    if mode == "span":
        stacked = np.concatenate(
            [canonical_records[k]["weight"].numpy().astype(np.float64) for k in keys], axis=0
        )
        _, svals, vt = np.linalg.svd(stacked, full_matrices=False)
        rank = int((svals > svals[0] * 1e-6).sum())
        basis = vt[:rank]
        rot, _ = np.linalg.qr(rng.normal(size=(rank, rank)))
        rotated = rot.T @ basis
        # If rank < 2*len(keys) (e.g. T=2 sine degenerate), pad deterministically with cyclic wrap
        if rotated.shape[0] < 2 * len(keys):
            extra = rng.normal(size=(2 * len(keys) - rotated.shape[0], rank)) @ basis
            rotated = np.concatenate([rotated, extra], axis=0)

    out: dict[str, dict[str, Any]] = {}
    for idx, key in enumerate(keys):
        carrier, p_str = key.split("__p")
        period = int(p_str)
        real_w = canonical_records[key]["weight"].numpy().astype(np.float64)
        norms = np.linalg.norm(real_w, axis=1, keepdims=True).clip(min=1e-6)
        if mode == "random":
            q, _ = np.linalg.qr(rng.normal(size=(hidden, 2)))
            w = q.T
        else:
            w = rotated[2 * idx : 2 * idx + 2]
        w = (w / np.linalg.norm(w, axis=1, keepdims=True).clip(min=1e-8) * norms).astype(np.float32)
        b = np.zeros(2, dtype=np.float32)
        pts = activations.astype(np.float32) @ w.T + b[None, :]
        out[key] = build_plane_record(
            w, b, pts, values_by_carrier[carrier], period, probe_source=f"{mode}:seed{seed}"
        )
    return out


def save_plane_records(path: Path, records: dict[str, dict[str, Any]]) -> str:
    """Atomically save plane records with a .sha256 integrity sidecar."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(records, tmp)
    digest = hashlib.sha256(tmp.read_bytes()).hexdigest()
    tmp.replace(path)
    path.with_suffix(path.suffix + ".sha256").write_text(f"{digest}  {path.name}\n", encoding="utf-8")
    return digest


def load_plane_records(path: Path) -> dict[str, dict[str, Any]]:
    return torch.load(path, map_location="cpu", weights_only=False)
