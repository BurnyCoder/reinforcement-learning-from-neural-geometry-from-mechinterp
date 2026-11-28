"""Neural geometry metrics, differentiable losses, and RL geometry reward functions.

Directly grounded in:
- Todd et al. (2026, arXiv:2611.26832, Eqs. 1-5, 8-9, 12-13):
  https://github.com/goodfire-ai/geometric-supervision/blob/main/src/common/geometry.py
  https://github.com/goodfire-ai/geometric-supervision/blob/main/src/months/losses/geometry.py
- Engels et al. (2024, arXiv:2405.14860): period-12 circular month geometry.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
from torch import Tensor


# ---------------------------------------------------------------------------
# Base-model geometry fitting & Procrustes alignment (NumPy float64)
# ---------------------------------------------------------------------------

def class_geometry(points: np.ndarray, values: np.ndarray) -> dict[str, Any]:
    """Compute per-value centroids, their RMS radius r0, and pooled within-value RMS spread sigma0."""
    points = np.asarray(points, dtype=np.float64)
    values = np.asarray(values)
    if points.ndim != 2 or values.shape != (len(points),):
        raise ValueError(f"Expected points [N, k] and values [N], got {points.shape}, {values.shape}")
    classes = np.unique(values)
    if len(classes) < 2:
        raise ValueError("Need at least two unique class values")
    centroids = np.stack([points[values == v].mean(axis=0) for v in classes])
    center = centroids.mean(axis=0)
    centroid_radius = math.sqrt(float(np.mean(np.sum((centroids - center) ** 2, axis=1))))
    within_ss = sum(
        float(np.sum((points[values == v] - centroids[i]) ** 2))
        for i, v in enumerate(classes)
    )
    return {
        "classes": classes,
        "centroids": centroids,
        "center": center,
        "centroid_radius": max(centroid_radius, 1e-8),
        "within_rms": max(math.sqrt(within_ss / len(points)), 1e-8),
    }


def procrustes_frame(centroids: np.ndarray, ideal: np.ndarray) -> dict[str, Any]:
    """Orthogonal Procrustes (Schönemann, 1966): rotation/reflection Q minimizing ||(ideal-mean)@Q - (centroids-center)||_F."""
    centroids = np.asarray(centroids, dtype=np.float64)
    ideal = np.asarray(ideal, dtype=np.float64)
    center = centroids.mean(axis=0)
    ideal_c = ideal - ideal.mean(axis=0)
    obs_c = centroids - center
    u, _, vt = np.linalg.svd(ideal_c.T @ obs_c)
    orientation = u @ vt
    return {
        "center": center,
        "orientation": orientation,
        "determinant": float(np.linalg.det(orientation)),
    }


def procrustes_r2(points: np.ndarray, ideal: np.ndarray) -> float | None:
    """Fraction of observed variance explained by ideal shape after optimal similarity transform
    (orthogonal Q, uniform positive scale, translation). Scale/translation invariant.
    """
    obs = np.asarray(points, dtype=np.float64)
    obs = obs - obs.mean(axis=0)
    total = float((obs ** 2).sum())
    if total <= 1e-12:
        return None
    ide = np.asarray(ideal, dtype=np.float64)
    ide = ide - ide.mean(axis=0)
    ide_energy = float((ide ** 2).sum())
    if ide_energy <= 1e-12:
        return None
    u, svals, vt = np.linalg.svd(ide.T @ obs)
    scale = float(svals.sum()) / ide_energy
    fit = scale * (ide @ (u @ vt))
    return float(1.0 - ((obs - fit) ** 2).sum() / total)


def ring_r2(points: np.ndarray, values: np.ndarray, period: int) -> float | None:
    """Procrustes R^2 of projected points against the ideal period-T circular ring."""
    angles = 2.0 * np.pi * np.asarray(values, dtype=np.float64) / float(period)
    ideal = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    return procrustes_r2(points, ideal)


def class_separation(points: np.ndarray, values: np.ndarray, period: int) -> float | None:
    """Between-class over within-class variance ratio of (value mod period)."""
    labels = np.remainder(np.asarray(values, dtype=np.int64), period)
    classes = [lbl for lbl in np.unique(labels) if (labels == lbl).sum() >= 2]
    if len(classes) < 2:
        return None
    pts = np.asarray(points, dtype=np.float64)
    grand_mean = pts.mean(axis=0)
    between = within = 0.0
    for lbl in classes:
        sub = pts[labels == lbl]
        c = sub.mean(axis=0)
        between += len(sub) * float(((c - grand_mean) ** 2).sum())
        within += float(((sub - c) ** 2).sum())
    if within <= 1e-12:
        return None
    return float(between / within)


def circular_order_consistency(centroids: np.ndarray, period: int = 12) -> dict[str, float]:
    """Measure cyclic ordering and angular uniformity of period-T class centroids in 2D.

    Checks both clockwise and counterclockwise traversal and returns the better
    adjacent-step ordering accuracy and mean angular spacing error (in radians).
    """
    pts = np.asarray(centroids, dtype=np.float64)
    if len(pts) < 3 or pts.shape[1] != 2:
        return {"adjacent_order_acc": float("nan"), "mean_angle_err_rad": float("nan")}
    centered = pts - pts.mean(axis=0, keepdims=True)
    angles = np.arctan2(centered[:, 1], centered[:, 0])
    target_step = 2.0 * np.pi / float(period)
    best_acc = 0.0
    best_err = float("inf")
    for sign in (1.0, -1.0):
        diffs = np.mod(sign * (np.roll(angles, -1) - angles), 2.0 * np.pi)
        # Adjacent steps should be positive (< pi) and close to 2*pi/period
        ordered = float(np.mean((diffs > 0.0) & (diffs < np.pi)))
        err = float(np.mean(np.abs(diffs - target_step)))
        if ordered > best_acc or (ordered == best_acc and err < best_err):
            best_acc = ordered
            best_err = err
    return {"adjacent_order_acc": best_acc, "mean_angle_err_rad": best_err}


# ---------------------------------------------------------------------------
# Differentiable PyTorch Geometry Losses (Todd et al. 2026 Eqs. 2-5, 8-9, 12)
# ---------------------------------------------------------------------------

def ideal_ring(classes: Any, period: int, device=None, dtype: torch.dtype = torch.float64) -> Tensor:
    vals = torch.as_tensor(classes, device=device, dtype=torch.float64)
    angles = 2.0 * math.pi * torch.remainder(vals, period) / float(period)
    return torch.stack((torch.cos(angles), torch.sin(angles)), dim=1).to(dtype)


def unit_pattern(ideal: Tensor) -> Tensor:
    centered = ideal - ideal.mean(dim=0, keepdim=True)
    rms = torch.sqrt(centered.square().sum(dim=1).mean().clamp_min(1e-12))
    return centered / rms


def centered_unit_ring(classes: Any, period: int, device=None, dtype: torch.dtype = torch.float64) -> Tensor:
    return unit_pattern(ideal_ring(classes, period, device=device, dtype=dtype))


def frozen_targets(center: Tensor, orientation: Tensor, radius: Tensor, pattern: Tensor) -> Tensor:
    return center[None, :] + (radius * pattern) @ orientation


def _tensor_field(record: dict[str, Any], name: str, like: Tensor) -> Tensor:
    return torch.as_tensor(record[name], device=like.device, dtype=like.dtype)


def fixed_targets(record: dict[str, Any], classes: Any, period: int, radius: Tensor, like: Tensor) -> Tensor:
    center = _tensor_field(record, "base_center", like)
    orientation = _tensor_field(record, "base_orientation", like)
    pattern = centered_unit_ring(classes, period, device=like.device, dtype=like.dtype)
    return frozen_targets(center, orientation, radius, pattern)


def procrustes_targets(centroids: Tensor, classes: Any, period: int, radius: Tensor) -> tuple[Tensor, Tensor]:
    """Dynamic orthogonal Procrustes targets (detached, no scaling)."""
    with torch.no_grad():
        obs = centroids.detach().to(torch.float64)
        pattern = centered_unit_ring(classes, period, device=obs.device, dtype=torch.float64)
        obs_c = obs - obs.mean(dim=0, keepdim=True)
        u, _, vh = torch.linalg.svd(pattern.T @ obs_c)
        orientation = u @ vh
        targets = obs.mean(dim=0, keepdim=True) + radius.to(torch.float64) * (pattern @ orientation)
    return targets.to(centroids.dtype), orientation.to(centroids.dtype)


def class_centroids(points: Tensor, values: Any, classes: Any) -> tuple[Tensor, Tensor, Tensor]:
    """Differentiable per-class means for points [N, k]."""
    if points.ndim != 2:
        raise ValueError(f"points must have shape [N, k], got {points.shape}")
    labels = torch.as_tensor(values, device=points.device)
    class_values = torch.as_tensor(classes, device=points.device)
    matches = labels[:, None] == class_values[None, :]
    if not bool(matches.any(dim=1).all()):
        raise ValueError("Every point's value must be present in record['classes']")
    class_index = matches.to(torch.int64).argmax(dim=1)
    counts = points.new_zeros(len(class_values)).index_add_(
        0, class_index, points.new_ones(len(class_index))
    )
    if not bool((counts > 0).all()):
        # Handle mini-batches where only a subset of classes appear
        safe_counts = counts.clamp_min(1.0)
        sums = points.new_zeros((len(class_values), points.shape[1])).index_add_(0, class_index, points)
        return sums / safe_counts[:, None], class_index, counts
    sums = points.new_zeros((len(class_values), points.shape[1])).index_add_(0, class_index, points)
    return sums / counts[:, None], class_index, counts


def within_class_spread(points: Tensor, class_index: Tensor, centroids: Tensor) -> Tensor:
    residual = points - centroids[class_index]
    return torch.sqrt(residual.square().sum(dim=1).mean().clamp_min(1e-12))


def centroid_term(centroids: Tensor, targets: Tensor, r0: Tensor, mask: Tensor | None = None) -> Tensor:
    sq = (centroids - targets.detach()).square().sum(dim=1)
    if mask is not None:
        return sq[mask].mean() / r0.square()
    return sq.mean() / r0.square()


def spread_term(
    points: Tensor, class_index: Tensor, centroids: Tensor, sigma0: Tensor, tau: float
) -> tuple[Tensor, Tensor]:
    spread = within_class_spread(points, class_index, centroids)
    return (spread - sigma0 * tau).square() / sigma0.square(), spread


def _resolve_targets(
    record: dict[str, Any],
    centroids: Tensor,
    period: int,
    radius_scale: float,
    target_frame: str,
    shuffled_targets: bool,
) -> tuple[Tensor, Tensor, Tensor]:
    classes = record["classes"]
    base_radius = _tensor_field(record, "base_centroid_radius", centroids).reshape(())
    target_radius = base_radius * radius_scale
    if target_frame == "dynamic":
        targets, _ = procrustes_targets(centroids, classes, period, target_radius)
    elif target_frame == "fixed":
        targets = fixed_targets(record, classes, period, target_radius, centroids)
    else:
        raise ValueError(f"target_frame must be 'fixed' or 'dynamic', got {target_frame!r}")
    if shuffled_targets:
        perm = torch.as_tensor(record["shuffle_mapping"], device=centroids.device, dtype=torch.int64)
        targets = targets[perm]
    return targets, base_radius, target_radius


def geometry_loss(
    points: Tensor,
    values: Any,
    period: int,
    record: dict[str, Any],
    radius_scale: float = 1.45,
    spread_ratio: float = 1.25,
    spread_weight: float = 0.3,
    target_frame: str = "fixed",
    shuffled_targets: bool = False,
) -> tuple[Tensor, dict[str, float]]:
    """Per-value centroid matching + pooled spread loss (Todd et al. 2026 Eqs. 2-5)."""
    classes = record["classes"]
    centroids, class_index, counts = class_centroids(points, values, classes)
    present = counts > 0
    targets, base_radius, _ = _resolve_targets(
        record, centroids, period, radius_scale, target_frame, shuffled_targets
    )
    base_spread = _tensor_field(record, "base_within_rms", points).reshape(())
    m_term = centroid_term(centroids, targets, base_radius, mask=present)
    s_term, spread = spread_term(points, class_index, centroids, base_spread, spread_ratio)
    loss = m_term + spread_weight * s_term
    with torch.no_grad():
        c_pres = centroids[present]
        cur_radius = torch.sqrt((c_pres - c_pres.mean(dim=0, keepdim=True)).square().sum(dim=1).mean().clamp_min(1e-12))
    diag = {
        "mean_term": float(m_term.detach()),
        "spread_term": float(s_term.detach()),
        "centroid_radius_ratio": float(cur_radius / base_radius),
        "spread_ratio": float(spread.detach() / base_spread),
    }
    return loss, diag


def per_prompt_geometry_loss(
    points: Tensor,
    values: Any,
    period: int,
    record: dict[str, Any],
    radius_scale: float = 1.45,
    spread_ratio: float = 1.25,
    spread_weight: float = 0.3,
    shuffled_targets: bool = False,
) -> tuple[Tensor, dict[str, float]]:
    """Per-prompt point distance + spread preservation (Todd et al. 2026 Eq. 12-13)."""
    classes = record["classes"]
    centroids, class_index, counts = class_centroids(points, values, classes)
    targets, base_radius, _ = _resolve_targets(
        record, centroids, period, radius_scale, "fixed", shuffled_targets
    )
    base_spread = _tensor_field(record, "base_within_rms", points).reshape(())
    p_term = (points - targets.detach()[class_index]).square().sum(dim=1).mean() / base_radius.square()
    s_term, spread = spread_term(points, class_index, centroids, base_spread, spread_ratio)
    loss = p_term + spread_weight * s_term
    diag = {
        "point_term": float(p_term.detach()),
        "spread_term": float(s_term.detach()),
        "spread_ratio": float(spread.detach() / base_spread),
    }
    return loss, diag


# ---------------------------------------------------------------------------
# RL Scalar Reward Functions (No Gradients Through Geometry Evaluator!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def project_activations(activations: Tensor, record: dict[str, Any]) -> Tensor:
    """Project hidden states [N, d] onto a frozen 2D plane -> [N, 2] float32."""
    w = record["weight"].to(activations.device, torch.float32)
    b = record["bias"].to(activations.device, torch.float32)
    return activations.float() @ w.t() + b[None, :]


@torch.no_grad()
def per_rollout_geometry_reward(
    activations: Tensor,
    values_by_carrier: dict[str, np.ndarray],
    plane_records: dict[str, dict[str, Any]],
    carriers: list[str],
    periods: list[int],
    radius_scale: float = 1.45,
    spread_ratio: float = 1.25,
    spread_weight: float = 0.3,
    shuffled_targets: bool = False,
    clip_dist: float = 10.0,
    include_batch_spread: bool = True,
) -> tuple[Tensor, dict[str, float]]:
    """Compute scalar geometry reward [N] for each rollout without backprop through geometry.

    For each rollout i, computes the negative normalized squared distance from its
    projected activation p_i to the frozen idealized circular target mu_{v(x_i)},
    averaged across planes. Optionally adds the batch-level spread preservation bonus
    -lambda * (sigma/sigma0 - tau)^2 (Todd et al. Eq. 13 variance-collapse guard).
    """
    n = activations.shape[0]
    device = activations.device
    rewards = torch.zeros(n, device=device, dtype=torch.float32)
    n_planes = 0
    mean_dist_acc = 0.0
    spread_pen_acc = 0.0
    spread_ratio_acc = 0.0
    r2_vals: list[float] = []

    for carrier in carriers:
        vals = values_by_carrier[carrier]
        for period in periods:
            key = f"{carrier}__p{period}"
            if key not in plane_records:
                continue
            record = plane_records[key]
            pts = project_activations(activations, record)
            classes = record["classes"]
            centroids, class_index, _ = class_centroids(pts, vals, classes)
            targets, base_radius, _ = _resolve_targets(
                record, centroids, int(period), radius_scale, "fixed", shuffled_targets
            )
            sq_dist = (pts - targets[class_index]).square().sum(dim=1) / base_radius.square()
            sq_dist_clipped = sq_dist.clamp(0.0, clip_dist)
            plane_r = -sq_dist_clipped

            if include_batch_spread and spread_weight > 0.0:
                base_spread = _tensor_field(record, "base_within_rms", pts).reshape(())
                s_term, spread = spread_term(pts, class_index, centroids, base_spread, spread_ratio)
                plane_r = plane_r - spread_weight * s_term.clamp(0.0, clip_dist)
                spread_pen_acc += float(s_term)
                spread_ratio_acc += float(spread / base_spread)

            rewards += plane_r
            mean_dist_acc += float(sq_dist.mean())
            r2 = ring_r2(pts.cpu().numpy(), np.asarray(vals), int(period))
            if r2 is not None:
                r2_vals.append(r2)
            n_planes += 1

    if n_planes == 0:
        raise ValueError(f"No matching plane records for carriers={carriers}, periods={periods}")
    rewards = rewards / float(n_planes)
    info = {
        "mean_sq_dist": mean_dist_acc / n_planes,
        "mean_spread_penalty": spread_pen_acc / n_planes,
        "mean_spread_ratio": spread_ratio_acc / n_planes if include_batch_spread else float("nan"),
        "mean_ring_r2": float(np.mean(r2_vals)) if r2_vals else float("nan"),
        "mean_reward": float(rewards.mean()),
    }
    return rewards, info


@torch.no_grad()
def batch_geometry_reward(
    activations: Tensor,
    values_by_carrier: dict[str, np.ndarray],
    plane_records: dict[str, dict[str, Any]],
    carriers: list[str],
    periods: list[int],
    radius_scale: float = 1.45,
    spread_ratio: float = 1.25,
    spread_weight: float = 0.3,
    target_frame: str = "fixed",
    shuffled_targets: bool = False,
    reward_mode: str = "neg_geom_loss",
) -> tuple[float, dict[str, float]]:
    """Scalar batch-level geometry reward for Track B2 Antithetic ES / PGPE.

    reward_mode:
      - 'neg_geom_loss': exact negative Todd et al. L_geometry (-L_mean - lambda * L_spread)
      - 'procrustes_r2': non-differentiable global Procrustes R^2 - lambda * L_spread
                         (scale & rotation invariant; uniquely unlocked by backprop-free RL)
    """
    total_reward = 0.0
    n_planes = 0
    r2_vals: list[float] = []
    mean_terms: list[float] = []
    spread_ratios: list[float] = []

    for carrier in carriers:
        vals = values_by_carrier[carrier]
        for period in periods:
            key = f"{carrier}__p{period}"
            if key not in plane_records:
                continue
            record = plane_records[key]
            pts = project_activations(activations, record)
            if reward_mode == "neg_geom_loss":
                loss, diag = geometry_loss(
                    pts, vals, int(period), record,
                    radius_scale=radius_scale,
                    spread_ratio=spread_ratio,
                    spread_weight=spread_weight,
                    target_frame=target_frame,
                    shuffled_targets=shuffled_targets,
                )
                total_reward += -float(loss)
                mean_terms.append(diag["mean_term"])
                spread_ratios.append(diag["spread_ratio"])
                r2 = ring_r2(pts.cpu().numpy(), np.asarray(vals), int(period))
                if r2 is not None:
                    r2_vals.append(r2)
            elif reward_mode == "procrustes_r2":
                classes = record["classes"]
                centroids, class_index, counts = class_centroids(pts, vals, classes)
                present = (counts > 0).cpu().numpy()
                c_np = centroids.cpu().numpy()[present]
                cls_np = np.asarray(classes)[present]
                if shuffled_targets:
                    perm = np.asarray(record["shuffle_mapping"])
                    cls_np = cls_np[perm[present]]
                r2 = ring_r2(c_np, cls_np, int(period))
                r2_val = 0.0 if r2 is None else float(r2)
                base_spread = _tensor_field(record, "base_within_rms", pts).reshape(())
                s_term, spread = spread_term(pts, class_index, centroids, base_spread, spread_ratio)
                total_reward += r2_val - spread_weight * float(s_term)
                r2_vals.append(r2_val)
                spread_ratios.append(float(spread / base_spread))
            else:
                raise ValueError(f"Unknown reward_mode {reward_mode!r}")
            n_planes += 1

    if n_planes == 0:
        raise ValueError(f"No matching plane records for carriers={carriers}, periods={periods}")
    return total_reward / n_planes, {
        "reward": total_reward / n_planes,
        "mean_ring_r2": float(np.mean(r2_vals)) if r2_vals else float("nan"),
        "mean_term": float(np.mean(mean_terms)) if mean_terms else float("nan"),
        "mean_spread_ratio": float(np.mean(spread_ratios)) if spread_ratios else float("nan"),
    }
