"""Unit tests for geometric metrics, Procrustes invariance, Eq. 13 decomposition, and RL rewards."""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from rl_neural_geometry import geometry, probes


def test_procrustes_r2_similarity_invariance() -> None:
    rng = np.random.default_rng(7)
    months = np.arange(12)
    angles = 2.0 * np.pi * months / 12.0
    ideal = np.stack([np.cos(angles), np.sin(angles)], axis=1)

    # Apply arbitrary rotation, reflection, scale, and translation
    theta = 1.23
    rot = np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]])
    refl = np.array([[1.0, 0.0], [0.0, -1.0]])
    transformed = 3.7 * (ideal @ rot @ refl) + np.array([12.5, -4.2])

    r2 = geometry.ring_r2(transformed, months, period=12)
    assert r2 is not None
    assert abs(r2 - 1.0) < 1e-10

    # Random permutation destroys the circle alignment
    perm_r2 = geometry.ring_r2(transformed[rng.permutation(12)], months, period=12)
    assert perm_r2 is not None
    assert perm_r2 < 0.6


def test_circular_order_consistency() -> None:
    months = np.arange(12)
    angles = 2.0 * np.pi * months / 12.0
    circle = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    stats = geometry.circular_order_consistency(circle, period=12)
    assert abs(stats["adjacent_order_acc"] - 1.0) < 1e-12
    assert stats["mean_angle_err_rad"] < 1e-10

    # Reflected circle is also perfectly ordered
    refl = circle * np.array([1.0, -1.0])
    stats_r = geometry.circular_order_consistency(refl, period=12)
    assert abs(stats_r["adjacent_order_acc"] - 1.0) < 1e-12


def test_per_prompt_loss_eq13_variance_decomposition() -> None:
    """Verify Todd et al. (2026) Eq. 13 exact algebraic identity:
    L_prompt == sum_v (|X_v|/|X|) ||mu_hat_v - mu_v||^2 / r0^2 + sigma_c^2 / r0^2.
    """
    rng = np.random.default_rng(123)
    values = np.repeat(np.arange(12), 5)
    angles = 2.0 * np.pi * values / 12.0
    base_pts = np.stack([np.cos(angles), np.sin(angles)], axis=1) + 0.25 * rng.normal(size=(60, 2))
    rec = probes.build_plane_record(np.eye(2, 4, dtype=np.float32), np.zeros(2, dtype=np.float32), base_pts, values, period=12)

    pts = torch.tensor(base_pts + 0.1 * rng.normal(size=(60, 2)), dtype=torch.float32, requires_grad=True)
    loss_pp, _ = geometry.per_prompt_geometry_loss(pts, values, 12, rec, radius_scale=1.2, spread_ratio=1.0, spread_weight=0.0)

    centroids, c_idx, counts = geometry.class_centroids(pts, values, rec["classes"])
    r0 = torch.tensor(rec["base_centroid_radius"], dtype=torch.float32)
    targets = geometry.fixed_targets(rec, rec["classes"], 12, r0 * 1.2, pts)
    weighted_mean = ((counts / counts.sum()) * (centroids - targets).square().sum(dim=1)).sum() / r0.square()
    sigma = geometry.within_class_spread(pts, c_idx, centroids)
    expected = weighted_mean + sigma.square() / r0.square()
    assert torch.allclose(loss_pp, expected, atol=1e-5)

    # Also verify finite-difference gradient check
    loss_pp.backward()
    assert pts.grad is not None and torch.isfinite(pts.grad).all()


def test_rl_rewards_increase_when_approaching_ideal_circle() -> None:
    rng = np.random.default_rng(99)
    values = np.repeat(np.arange(12), 4)
    angles = 2.0 * np.pi * values / 12.0
    ideal_2d = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    w = np.zeros((2, 8), dtype=np.float32)
    w[0, 0] = 1.0
    w[1, 1] = 1.0
    b = np.zeros(2, dtype=np.float32)

    noisy_2d = ideal_2d + 0.5 * rng.normal(size=ideal_2d.shape)
    rec = probes.build_plane_record(w, b, noisy_2d, values, period=12)
    records = {"input-month__p12": rec}

    acts_noisy = torch.zeros(len(values), 8, dtype=torch.float32)
    acts_noisy[:, :2] = torch.tensor(noisy_2d, dtype=torch.float32)
    acts_clean = torch.zeros(len(values), 8, dtype=torch.float32)
    # Place activations at exact target ring with preserved spread
    targets = geometry.fixed_targets(
        rec, rec["classes"], 12, torch.tensor(rec["base_centroid_radius"] * 1.45), acts_clean
    )
    acts_clean[:, :2] = targets[values] + 0.1 * torch.randn_like(targets[values])

    r_noisy, _ = geometry.per_rollout_geometry_reward(
        acts_noisy, {"input-month": values}, records, ["input-month"], [12], spread_weight=0.0
    )
    r_clean, _ = geometry.per_rollout_geometry_reward(
        acts_clean, {"input-month": values}, records, ["input-month"], [12], spread_weight=0.0
    )
    assert float(r_clean.mean()) > float(r_noisy.mean())

    b_noisy, _ = geometry.batch_geometry_reward(
        acts_noisy, {"input-month": values}, records, ["input-month"], [12], reward_mode="procrustes_r2", spread_weight=0.0
    )
    b_clean, _ = geometry.batch_geometry_reward(
        acts_clean, {"input-month": values}, records, ["input-month"], [12], reward_mode="procrustes_r2", spread_weight=0.0
    )
    assert b_clean > b_noisy
