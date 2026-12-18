"""Publication-quality figures and interactive GitHub Pages explorer builder.

Adheres strictly to scientific visualization standards (no graph crimes):
- Clear axis labels, legends, units, and explicit 0-100% / baseline reference lines
- 95% bootstrap confidence intervals / multi-seed error bars
- Explicit idealized circular-loop ground-truth overlays alongside measured centroids
- Colorblind-safe Okabe-Ito palette
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .config import DOCS_DIR, RESULTS_DIR
from .data import MONTHS

MONTH_SHORT = [m[:3] for m in MONTHS]
PALETTE = {
    "base": "#6e7681",
    "b1": "#0072B2",       # Blue — Track B1 Latent-Action GRPO
    "b2": "#009E73",       # Green — Track B2 Antithetic ES
    "b2_r2": "#56B4E9",    # Sky — Track B2 Procrustes R^2 ES
    "a": "#E69F00",        # Orange — Track A Token RLFR
    "oracle": "#CC79A7",   # Purple — Differentiable Geometry Oracle
    "task_ce": "#D55E00",  # Vermilion — Task CE SFT
    "rlvr": "#F0E442",     # Yellow — Outcome RLVR
    "control": "#8b949e",  # Neutral gray — Controls
}


def _style_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, alpha=0.22, linestyle="--")


def plot_screening_layers(screening_json: Path, out_png: Path) -> None:
    """Plot layer-wise period-12 month circle R^2 across all screened models (grid, 4 per row)."""
    data = json.loads(Path(screening_json).read_text(encoding="utf-8"))
    models = list(data["models"].values())
    cols = min(4, len(models))
    rows = math.ceil(len(models) / cols)
    fig, axes_grid = plt.subplots(rows, cols, figsize=(5.0 * cols, 4.3 * rows), sharey=True, squeeze=False)
    axes = axes_grid.ravel()
    for ax in axes[len(models):]:
        ax.set_visible(False)

    for ax, m in zip(axes, models):
        prof = m["layer_circle_profile"]
        xs = [p["layer"] for p in prof]
        r2_cal = [p["neutral_ridge_r2"] for p in prof]
        r2_pca = [p["neutral_engels_pca_r2"] for p in prof]
        r2_task = [p["months_task_ring_r2"] if p["months_task_ring_r2"] is not None else np.nan for p in prof]

        # Highlight full_attention layers on hybrid Qwen3.5 models
        for p in prof:
            if p["block_type"] == "full_attention" and any(q["block_type"] == "linear_attention" for q in prof):
                ax.axvspan(p["layer"] - 0.35, p["layer"] + 0.35, color="#58a6ff", alpha=0.12)

        ax.plot(xs, r2_cal, marker="o", ms=4, lw=2, color="#0072B2", label="Neutral Calendar Ridge R²")
        ax.plot(xs, r2_pca, marker="s", ms=3.5, lw=1.6, ls="--", color="#56B4E9", label="Engels Top-5 PCA R²")
        ax.plot(xs, r2_task, marker="^", ms=4, lw=2, color="#E69F00", label="Months Task Transfer R²")
        ax.set_title(
            f"{m['model_name'].split('/')[-1]}\n"
            f"Direct 25–96: {100*m['direct_bands']['25-96']['accuracy']:.1f}% | "
            f"CoT 25–96: {100*m['cot_bands']['25-96']['accuracy']:.1f}%",
            fontsize=10.5, fontweight="bold",
        )
        ax.set_xlabel("Decoder Layer Index (blue bands = full_attention)")
        ax.set_ylim(-0.05, 1.05)
        _style_ax(ax)

    for ax in axes_grid[:, 0]:
        ax.set_ylabel("Period-12 Circular Alignment (R²)")
    # Legend goes into the first unused grid cell (or below the grid) so it never covers a curve.
    handles, labels = axes[0].get_legend_handles_labels()
    if len(axes) > len(models):
        spare = axes[len(models)]
        spare.set_visible(True)
        spare.axis("off")
        spare.legend(handles, labels, loc="center", fontsize=11, frameon=False)
    else:
        fig.legend(handles, labels, loc="lower center", ncol=len(labels), fontsize=10, frameon=False, bbox_to_anchor=(0.5, -0.03))
    fig.suptitle(
        f"Zero-Training Screening of {len(models)} Models: Period-12 Month Circle Geometry Across Layers\n"
        f"(CoT accuracy on a {models[0].get('cot_subset_n', '?')}-prompt subset; Direct on all prompts)",
        fontsize=12, fontweight="bold",
    )
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _draw_month_circle(ax: plt.Axes, panel: dict[str, Any], plane_key: str = "input-month__p12") -> bool:
    """Draw one run's measured class centroids vs. the dashed idealized loop on `ax`.

    Local: the ideal loop is base_center + radius_scale * r0 * (cos, sin) @ Q0 (the frozen plane frame of
    Todd et al. 2026, arXiv:2611.26832, Eqs. 2-5); red segments are per-class residuals to the ideal point.
    Global: shared by the static grid figure and the GIF flipbook so both render identical geometry.
    Returns False when the run has no centroids on this plane.
    """
    c2d = panel["centroids_2d"].get(plane_key)
    if c2d is None:
        ax.set_visible(False)
        return False
    pts = np.asarray(c2d["centroids"], dtype=np.float64)
    vals = np.asarray(c2d["values"], dtype=np.int64)
    center = np.asarray(c2d["base_center"], dtype=np.float64)
    orient = np.asarray(c2d["base_orientation"], dtype=np.float64)
    r0 = float(c2d["base_radius"])
    alpha_r = float(panel.get("radius_scale", 1.45))
    period = int(plane_key.split("__p")[1])
    cmap = plt.cm.hsv(np.linspace(0, 0.92, 12))

    # Idealized target loop
    theta_dense = np.linspace(0, 2 * np.pi, 200)
    ideal_curve = center[None, :] + (alpha_r * r0 * np.stack([np.cos(theta_dense), np.sin(theta_dense)], axis=1)) @ orient
    ax.plot(ideal_curve[:, 0], ideal_curve[:, 1], ls="--", lw=1.6, color="#8b949e", label="Ideal Target Loop", zorder=1)

    angles_v = 2.0 * np.pi * vals / float(period)
    ideal_v = center[None, :] + (alpha_r * r0 * np.stack([np.cos(angles_v), np.sin(angles_v)], axis=1)) @ orient
    ax.scatter(ideal_v[:, 0], ideal_v[:, 1], s=28, facecolors="none", edgecolors="#6e7681", lw=1.2, zorder=2)

    # Residual error segments from measured to idealized
    for i in range(len(pts)):
        ax.plot([pts[i, 0], ideal_v[i, 0]], [pts[i, 1], ideal_v[i, 1]], color="#d73a49", alpha=0.35, lw=1.0, zorder=2)

    # Measured cyclic polygon
    loop = np.vstack([pts, pts[0:1]])
    ax.plot(loop[:, 0], loop[:, 1], lw=2.0, color=panel.get("color", "#0072B2"), alpha=0.85, zorder=3)
    for i in range(len(pts)):
        col = cmap[int(vals[i]) % 12]
        ax.scatter(pts[i, 0], pts[i, 1], s=70, color=col, edgecolors="#111", lw=0.8, zorder=4)
        lbl = MONTH_SHORT[int(vals[i])] if period == 12 else str(int(vals[i]))
        ax.annotate(lbl, (pts[i, 0], pts[i, 1]), xytext=(4, 4), textcoords="offset points", fontsize=8, fontweight="bold")

    r2_ood = panel.get("r2_ood")
    acc_ood = panel.get("acc_ood")
    sub = f"OOD R²={r2_ood:.3f}" if r2_ood is not None else ""
    if acc_ood is not None:
        sub += f" | OOD Acc={100*acc_ood:.1f}%"
    ax.set_title(f"{panel['label']}\n{sub}", fontsize=10, fontweight="bold")
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("cos probe coord")
    ax.set_ylabel("sin probe coord")
    _style_ax(ax)
    return True


def plot_month_circles(
    panels: list[dict[str, Any]],
    out_png: Path,
    plane_key: str = "input-month__p12",
    title: str = "Measured vs. Idealized 12-Month Circular Loop",
) -> None:
    """Plot side-by-side 2D measured centroids vs. dashed idealized circular loop (one panel per run)."""
    n = len(panels)
    cols = min(3, n)
    rows = math.ceil(n / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(4.5 * cols, 4.3 * rows))
    axes_flat = np.atleast_1d(axes).ravel()
    for ax, panel in zip(axes_flat, panels):
        _draw_month_circle(ax, panel, plane_key)
    for ax in axes_flat[n:]:
        ax.set_visible(False)

    fig.suptitle(title, fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_accuracy_by_sum(series: list[dict[str, Any]], out_png: Path, title: str = "Accuracy Across Sum = Input + Offset (2–96)") -> None:
    """Plot per-sum rolling/exact accuracy across sums 2..96 with training range shaded."""
    fig, ax = plt.subplots(figsize=(10.5, 4.4))
    _draw_accuracy_by_sum(ax, series)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), fontsize=8.5, ncol=3, frameon=False)  # below the axes: never covers curves
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _draw_accuracy_by_sum(ax: plt.Axes, series: list[dict[str, Any]], fontsize: float = 10.0) -> None:
    """Draw the per-sum accuracy curves on `ax` (shared by the per-model figure and the poster); no legend or title."""
    ax.axvspan(2, 24, color="#f0e442", alpha=0.18, label="Training Range (sums 2–24)")
    for cycle in range(12, 97, 12):
        ax.axvline(cycle, color="#8b949e", ls=":", lw=0.9, alpha=0.6)
    ax.axhline(100.0 / 12.0, color="#d73a49", ls="--", lw=1.0, alpha=0.7, label="Chance (8.3%)")  # axis is in %, so chance = 100/12

    for s in series:
        per_sum = s["per_sum"]
        xs = np.array(sorted(int(k) for k in per_sum.keys()))
        ys = np.array([per_sum[str(x)]["correct"] / max(per_sum[str(x)]["n"], 1) for x in xs])
        # 5-point moving average for visual clarity + faint raw points
        kernel = np.ones(5) / 5.0
        ys_smooth = np.convolve(np.pad(ys, (2, 2), mode="edge"), kernel, mode="valid")
        ax.plot(xs, 100.0 * ys_smooth, lw=2.2, color=s["color"], ls=s.get("ls", "-"), label=s["label"])
        ax.scatter(xs, 100.0 * ys, s=9, color=s["color"], alpha=0.22)

    ax.set_xlim(2, 96)
    ax.set_ylim(0, 103)
    ax.set_xticks(list(range(12, 97, 12)))
    ax.set_xlabel("Sum = Input Month Index + Offset (multiples of 12 marked)", fontsize=fontsize)
    ax.set_ylabel("Accuracy (%)", fontsize=fontsize)
    _style_ax(ax)


def plot_method_bars(rows: list[dict[str, Any]], out_png: Path, title: str = "Held-Out OOD Accuracy (Sums 25–96) with 95% CIs") -> None:
    """Horizontal bar comparison with explicit 95% confidence intervals and output-free badges."""
    fig, ax = plt.subplots(figsize=(9.5, max(4.2, 0.48 * len(rows) + 1.2)))
    y_pos = np.arange(len(rows))
    means = [100.0 * r["acc_25_96"] for r in rows]
    err_lo = [100.0 * max(0.0, r["acc_25_96"] - r["ci_low"]) for r in rows]
    err_hi = [100.0 * max(0.0, r["ci_high"] - r["acc_25_96"]) for r in rows]
    colors = [r.get("color", "#0072B2") for r in rows]
    labels = [r["label"] for r in rows]

    bars = ax.barh(y_pos, means, xerr=[err_lo, err_hi], color=colors, alpha=0.9, capsize=4, edgecolor="#222", lw=0.7)
    ax.axvline(100.0 / 12.0, color="#d73a49", ls="--", lw=1.0, label="Chance (8.3%)")
    if rows:  # rows arrive in FAMILY_ORDER, so row 0 is an untrained base; name it explicitly
        ax.axvline(means[0], color="#6e7681", ls=":", lw=1.2, label=f"{labels[0].split(' ')[0]} ({means[0]:.1f}%)")

    for i, (m, r) in enumerate(zip(means, rows)):
        tag = " [output-free]" if not r.get("uses_output_labels", False) else " [output-sup]"
        ax.text(m + err_hi[i] + 1.0, i, f"{m:.1f}%{tag}", va="center", fontsize=8.5)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, min(115, max(means) + 22))
    ax.set_xlabel("Held-Out OOD Accuracy on Sums 25–96 (%) — Error bars: 95% Bootstrap CI")
    ax.set_title(title, fontsize=12, fontweight="bold")
    # Legend sits below the x-axis label so it never hides a bar or its value label.
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, fontsize=8.5, frameon=False)
    _style_ax(ax)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_training_curves(runs: list[dict[str, Any]], out_png: Path, title: str = "RL Training Dynamics") -> None:
    """Four-panel training curve figure: Reward, Ring R², Spread Ratio, KL Divergence."""
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.8))
    specs = [
        ("reward", "Scalar Geometric Reward"),
        ("mean_ring_r2", "Circular Geometry Procrustes R²"),
        ("mean_spread_ratio", "Within-Class Spread Ratio (σ / σ₀)"),
        ("kl", "KL Divergence from Base Policy"),
    ]
    for ax, (metric, ylabel) in zip(axes.ravel(), specs):
        for r in runs:
            hist = r["history"]
            xs = [h["step"] for h in hist if h.get(metric) is not None and math.isfinite(float(h[metric]))]
            ys = [float(h[metric]) for h in hist if h.get(metric) is not None and math.isfinite(float(h[metric]))]
            if xs:
                ax.plot(xs, ys, lw=2.0, ls=r.get("ls", "-"), marker=r.get("marker", "o"), ms=4, color=r["color"], label=r["label"])
        ax.set_xlabel("Training Step")
        ax.set_ylabel(ylabel)
        _style_ax(ax)
    axes[0, 0].legend(fontsize=8, frameon=True)
    fig.suptitle(title, fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _finite_or_none(obj: Any) -> Any:
    """Recursively replace NaN/±inf floats with None so the payload serialises as strict JSON."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _finite_or_none(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_finite_or_none(v) for v in obj]
    return obj


def build_github_pages_site(results_root: Path = RESULTS_DIR, docs_root: Path = DOCS_DIR) -> Path:
    """Aggregate all completed runs into `docs/data/explorer_data.json` and build `docs/index.html`."""
    results_root = Path(results_root)
    docs_root = Path(docs_root)
    (docs_root / "data").mkdir(parents=True, exist_ok=True)

    payload: dict[str, Any] = {"runs": [], "screening": None, "patching": {}}
    scr = results_root / "screening" / "model_screening.json"
    if scr.is_file():
        payload["screening"] = json.loads(scr.read_text(encoding="utf-8"))

    for res_path in sorted(results_root.rglob("result.json")):
        res = json.loads(res_path.read_text(encoding="utf-8"))
        geom_path = res_path.parent / "geometry.json"
        geom = json.loads(geom_path.read_text(encoding="utf-8")) if geom_path.is_file() else None
        cot_path = res_path.parent / "cot_samples.json"
        cot_samples = json.loads(cot_path.read_text(encoding="utf-8"))["samples"][:20] if cot_path.is_file() else None
        payload["runs"].append({
            "run_path": str(res_path.parent.relative_to(results_root)).replace("\\", "/"),
            "config_id": res["config_id"],
            "seed": res["seed"],
            "method": res["config"]["method"],
            "family": res["config"]["family"],
            "model_name": res["config"]["model_name"],
            "uses_output_labels": res["config"].get("uses_output_labels", False),
            "bands": res["bands"],
            "per_sum": res["per_sum"],
            "primary_ood_ci": res.get("primary_ood_ci"),
            "geometry_summary": res.get("geometry_summary"),
            "cot_format_rate": res.get("cot_format_rate"),
            "cot_diagnostics": res.get("cot_diagnostics"),
            "perplexity": res.get("perplexity"),
            "history": res.get("history", []),
            "centroids_2d": (
                geom["cot"]["centroids_2d"]
                if (res["config"]["method"] in ("base_cot", "token_rlfr") and geom and geom.get("cot"))
                else (geom["direct"]["centroids_2d"] if (geom and geom.get("direct")) else None)
            ),
            "cot_samples": cot_samples,
        })

    for p_file in sorted(results_root.rglob("patching_*.json")):
        key = str(p_file.relative_to(results_root)).replace("\\", "/")
        payload["patching"][key] = json.loads(p_file.read_text(encoding="utf-8"))

    # Browsers' JSON.parse rejects NaN/Infinity (Python's json emits them by default), so non-finite
    # floats become null and allow_nan=False guarantees strict JSON: https://www.rfc-editor.org/rfc/rfc8259#section-6
    # Atomic write via temp file avoids transient Windows file-lock errors during rebuilds.
    import os

    out_json = docs_root / "data" / "explorer_data.json"
    tmp_json = out_json.with_suffix(".json.tmp")
    tmp_json.write_text(json.dumps(_finite_or_none(payload), indent=1, allow_nan=False), encoding="utf-8")
    os.replace(tmp_json, out_json)

    html = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>RL from Neural Geometry — Interactive Explorer</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
  :root { --bg:#0d1117; --card:#161b22; --border:#30363d; --fg:#e6edf3; --muted:#8b949e; --accent:#58a6ff; }
  body { font-family: Inter, system-ui, sans-serif; background: var(--bg); color: var(--fg); margin: 0; padding: 24px; line-height: 1.5; }
  .wrap { max-width: 1320px; margin: 0 auto; }
  h1 { margin: 0 0 6px; color: var(--accent); font-size: 1.7rem; }
  .lead { color: var(--muted); margin-bottom: 20px; }
  .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(520px, 1fr)); gap: 18px; margin-bottom: 18px; }
  .card { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 16px; }
  select { background: #0d1117; color: var(--fg); border: 1px solid var(--border); border-radius: 6px; padding: 6px 10px; margin-right: 10px; }
  table { width: 100%; border-collapse: collapse; font-size: 0.85rem; }
  th, td { padding: 7px 10px; border-bottom: 1px solid #21262d; text-align: left; }
  th { color: var(--muted); }
  .pill { display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 0.74rem; font-weight: 600; }
  .pill-of { background: #1f6feb33; color: #58a6ff; border: 1px solid #1f6feb; }
  .pill-sup { background: #d2992233; color: #e3b341; border: 1px solid #d29922; }
  .sample { background: #0d1117; border: 1px solid #21262d; border-radius: 8px; padding: 10px; margin: 8px 0; font-family: ui-monospace, monospace; font-size: 0.82rem; white-space: pre-wrap; }
  .ok { border-left: 4px solid #2ea043; }
  .bad { border-left: 4px solid #f85149; }
</style>
</head>
<body>
<div class="wrap">
  <h1>Reinforcement Learning from Neural Geometry — Interactive Explorer</h1>
  <div class="lead">Author: Libor "Burny" Burian · Hypercurious Lab · Months-in-a-Year Circular Loop · Explore all 58 positive, negative, control, ablation &amp; multi-seed runs, emergent <code>sum__p10</code> circles, H6 causal patching, and CoT rollouts · <a href="https://github.com/BurnyCoder/reinforcement-learning-from-neural-geometry-from-mechinterp/blob/main/reports/paper.pdf" style="color:#58a6ff;">Paper PDF</a> · <a href="https://github.com/BurnyCoder/reinforcement-learning-from-neural-geometry-from-mechinterp" style="color:#58a6ff;">GitHub Repo</a></div>

  <div class="card" style="margin-bottom:18px;">
    <strong>Interactive 2D Circular Manifold Inspector</strong>
    <div style="margin: 10px 0;">
      Run: <select id="runSelect"></select>
      Plane: <select id="planeSelect"></select>
    </div>
    <div class="grid">
      <div id="circlePlot" style="height:400px;"></div>
      <div id="sumPlot" style="height:400px;"></div>
    </div>
  </div>

  <div class="grid">
    <div class="card"><div id="barPlot" style="height:420px;"></div></div>
    <div class="card"><div id="curvePlot" style="height:420px;"></div></div>
  </div>

  <div class="grid">
    <div class="card"><div id="emergentPlot" style="height:400px;"></div></div>
    <div class="card">
      <strong>Causal Subspace Activation Patching (H6 · Todd et al. Tables 6–7)</strong>
      <div style="margin:8px 0;">Donor: <select id="patchSelect"></select></div>
      <div id="patchPlot" style="height:355px;"></div>
    </div>
  </div>

  <div class="card" style="margin-bottom:18px;">
    <strong>All Experimental Runs (Positive, Negative, Controls, Baselines &amp; Ablations)</strong>
    <div style="overflow-x:auto; margin-top:10px;">
      <table id="summaryTable">
        <thead><tr>
          <th>Model</th><th>Config ID</th><th>Seed</th><th>Method</th><th>Labels</th>
          <th>2–24</th><th>25–48</th><th>49–96</th><th>25–96 (OOD)</th><th>2–96</th><th>WikiText PPL</th>
        </tr></thead>
        <tbody></tbody>
      </table>
    </div>
  </div>

  <div class="card">
    <strong>Track A CoT Rollout Examples (Positive &amp; Negative / Reward-Hacking Inspection)</strong>
    <div id="cotSamples" style="margin-top:10px;"></div>
  </div>
</div>
<script>
const MONTHS = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"];
let DATA = null;

function baseLayout(title, x, y) {
  return {
    title: { text: title, font: { color: '#e6edf3', size: 14 } },
    paper_bgcolor: '#161b22', plot_bgcolor: '#0d1117',
    font: { color: '#c9d1d9' }, margin: { t: 42, r: 16, b: 44, l: 54 },
    xaxis: { title: x, gridcolor: '#21262d' },
    yaxis: { title: y, gridcolor: '#21262d' },
  };
}

function renderSelected() {
  const idx = parseInt(document.getElementById('runSelect').value || '0', 10);
  const run = DATA.runs[idx];
  if (!run) return;
  const planeSel = document.getElementById('planeSelect');
  const planes = run.centroids_2d ? Object.keys(run.centroids_2d) : [];
  if (planeSel.options.length !== planes.length) {
    planeSel.innerHTML = planes.map(p => `<option value="${p}">${p}</option>`).join('');
    if (planes.includes('input-month__p12')) planeSel.value = 'input-month__p12';
  }
  const pKey = planeSel.value || planes[0];
  if (run.centroids_2d && pKey && run.centroids_2d[pKey]) {
    const c = run.centroids_2d[pKey];
    const pts = c.centroids;
    const vals = c.values;
    const period = parseInt(pKey.split('__p')[1], 10);
    const ctr = c.base_center, Q = c.base_orientation, r = c.base_radius * 1.45;
    const idealX = [], idealY = [];
    for (let i = 0; i <= 120; i++) {
      const a = 2 * Math.PI * i / 120;
      const u0 = Math.cos(a), u1 = Math.sin(a);
      idealX.push(ctr[0] + r * (u0 * Q[0][0] + u1 * Q[1][0]));
      idealY.push(ctr[1] + r * (u0 * Q[0][1] + u1 * Q[1][1]));
    }
    const measX = pts.map(p => p[0]).concat([pts[0][0]]);
    const measY = pts.map(p => p[1]).concat([pts[0][1]]);
    const textLbls = vals.map(v => period === 12 ? MONTHS[v % 12] : String(v));
    const r2 = run.geometry_summary?.[pKey]?.['25-96'];
    Plotly.react('circlePlot', [
      { x: idealX, y: idealY, mode: 'lines', line: { dash: 'dash', color: '#8b949e' }, name: 'Ideal Target Loop' },
      { x: measX, y: measY, mode: 'lines', line: { color: '#58a6ff', width: 2.5 }, name: 'Measured Loop' },
      { x: pts.map(p => p[0]), y: pts.map(p => p[1]), text: textLbls, mode: 'markers+text', textposition: 'top center',
        marker: { size: 11, color: vals, colorscale: 'HSV' }, name: 'Measured Centroids' }
    ], { ...baseLayout(`${run.config_id} (seed ${run.seed}) · ${pKey} · OOD R²=${r2 != null ? r2.toFixed(3) : 'n/a'}`, 'cos', 'sin'), yaxis: { scaleanchor: 'x', gridcolor: '#21262d' } });
  }

  // Per-sum accuracy
  const ps = run.per_sum || {};
  const xs = Object.keys(ps).map(Number).sort((a,b) => a - b);
  const ys = xs.map(x => 100 * ps[String(x)].correct / Math.max(ps[String(x)].n, 1));
  Plotly.react('sumPlot', [
    { x: xs, y: ys, mode: 'lines+markers', marker: { size: 4 }, line: { color: '#3fb950' }, name: run.config_id }
  ], { ...baseLayout(`Per-Sum Accuracy (2–96): ${run.config_id}`, 'Sum = Input + Offset', 'Accuracy (%)'), yaxis: { range: [0, 105], gridcolor: '#21262d' } });

  // Training curve
  const h = run.history || [];
  Plotly.react('curvePlot', [
    { x: h.map(d => d.step), y: h.map(d => d.reward), name: 'Reward', mode: 'lines+markers', line: { color: '#58a6ff' } },
    { x: h.map(d => d.step), y: h.map(d => d.mean_ring_r2), name: 'Ring R²', yaxis: 'y2', mode: 'lines+markers', line: { color: '#f0883e' } }
  ], {
    ...baseLayout(`Training Dynamics: ${run.config_id}`, 'Step', 'Reward'),
    yaxis2: { title: 'Ring R²', overlaying: 'y', side: 'right', range: [0, 1.05] }
  });

  // CoT samples
  const box = document.getElementById('cotSamples');
  if (run.cot_samples && run.cot_samples.length) {
    box.innerHTML = run.cot_samples.map(s =>
      `<div class="sample ${s.correct ? 'ok' : 'bad'}"><strong>Sum ${s.sum} (${s.offset} after ${s.input_month})</strong> · GT: ${s.ground_truth} | Pred: ${s.predicted} (${s.correct ? 'CORRECT' : 'WRONG'})\n${s.completion}</div>`
    ).join('');
  } else {
    box.innerHTML = '<div style="color:#8b949e;">Select a Track A CoT RLFR / RLVR / Base CoT run to inspect reasoning completions.</div>';
  }
}

async function init() {
  const res = await fetch('data/explorer_data.json');
  DATA = await res.json();
  const sel = document.getElementById('runSelect');
  const shortModel = m => (m || '').split('/').pop();
  sel.innerHTML = DATA.runs.map((r, i) => `<option value="${i}">[${shortModel(r.model_name)}] ${r.config_id} (seed ${r.seed}) — OOD ${(100*(r.bands?.['25-96']?.accuracy||0)).toFixed(1)}%</option>`).join('');
  sel.onchange = renderSelected;
  document.getElementById('planeSelect').onchange = renderSelected;

  const tbody = document.querySelector('#summaryTable tbody');
  const fmt = v => v != null ? (100 * v).toFixed(1) + '%' : '-';
  tbody.innerHTML = DATA.runs.map(r => `<tr>
    <td>${shortModel(r.model_name)}</td><td><strong>${r.config_id}</strong></td><td>${r.seed}</td><td>${r.method}</td>
    <td><span class="pill ${r.uses_output_labels ? 'pill-sup' : 'pill-of'}">${r.uses_output_labels ? 'output-sup' : 'output-free'}</span></td>
    <td>${fmt(r.bands?.['2-24']?.accuracy)}</td><td>${fmt(r.bands?.['25-48']?.accuracy)}</td>
    <td>${fmt(r.bands?.['49-96']?.accuracy)}</td><td><strong>${fmt(r.bands?.['25-96']?.accuracy)}</strong></td>
    <td>${fmt(r.bands?.['2-96']?.accuracy)}</td><td>${r.perplexity ? r.perplexity.perplexity.toFixed(2) : '-'}</td>
  </tr>`).join('');

  // Overview bar chart
  const labels = DATA.runs.map(r => `${shortModel(r.model_name)} · ${r.config_id} (s${r.seed})`);
  const ood = DATA.runs.map(r => 100 * (r.bands?.['25-96']?.accuracy || 0));
  const colors = DATA.runs.map(r => r.uses_output_labels ? '#d29922' : '#58a6ff');
  Plotly.react('barPlot', [{ x: ood, y: labels, type: 'bar', orientation: 'h', marker: { color: colors } }],
    { ...baseLayout('Held-Out OOD Accuracy (Sums 25–96)', 'Accuracy (%)', ''), margin: { t: 42, r: 20, b: 44, l: 190 }, yaxis: { autorange: 'reversed' } });

  // Emergent unsupervised sum__p10 R^2 vs Far-OOD (49-96) scatter
  const emRuns = DATA.runs.filter(r => r.geometry_summary?.['sum__p10']?.['25-96'] != null && !r.config_id.startsWith('sweep_'));
  Plotly.react('emergentPlot', [{
    x: emRuns.map(r => r.geometry_summary['sum__p10']['25-96']),
    y: emRuns.map(r => 100 * (r.bands?.['49-96']?.accuracy || 0)),
    text: emRuns.map(r => `${shortModel(r.model_name)} · ${r.config_id} (s${r.seed})`),
    mode: 'markers',
    marker: { size: 10, color: emRuns.map(r => r.uses_output_labels ? '#d29922' : (r.family === 'controls' ? '#f85149' : '#3fb950')) },
    hovertemplate: '%{text}<br>Unsup sum__p10 R²: %{x:.3f}<br>Far-OOD 49–96: %{y:.1f}%<extra></extra>'
  }], { ...baseLayout('Emergent Unsupervised sum__p10 R² vs. Far-OOD (49–96)', 'Held-Out sum__p10 R² (Never in Reward)', 'Far-OOD 49–96 (%)') });

  // Causal Subspace Patching (H6)
  const pKeys = Object.keys(DATA.patching || {});
  const pSel = document.getElementById('patchSelect');
  function renderPatch() {
    if (!pKeys.length) {
      Plotly.react('patchPlot', [], { ...baseLayout('Causal Patching (H6) — Pending Stage 4 Run', '', 'OOD 25–96 (%)') });
      return;
    }
    const pj = DATA.patching[pSel.value || pKeys[0]];
    const c = pj.conditions || {};
    const rands = ['base_from_donor_random_s101','base_from_donor_random_s102','base_from_donor_random_s103']
      .map(k => c[k]?.['25-96']).filter(v => v != null);
    const randMean = rands.length ? rands.reduce((a,b) => a+b, 0) / rands.length : null;
    const items = [
      ['Base', pj.base?.['25-96']],
      ['Sup Planes', c.base_from_donor_planes?.['25-96']],
      ['Sum Planes', c.base_from_donor_sum_planes?.['25-96']],
      ['Random Ctl', randMean],
      ['Diff k=4', c.base_from_donor_diff_k4?.['25-96']],
      ['Diff k=16', c.base_from_donor_diff_k16?.['25-96']],
      ['Diff k=32', c.base_from_donor_diff_k32?.['25-96']],
      ['Syn Sum k=16', c.synthetic_mean_sum_in_diff_k16?.['25-96']],
      ['Syn Off k=16', c.synthetic_mean_offset_in_diff_k16?.['25-96']],
      ['Syn Inp k=16', c.synthetic_mean_input_month_in_diff_k16?.['25-96']],
      ['Full L18', c.base_from_donor_full_state?.['25-96']],
      ['Donor', pj.donor?.['25-96']],
      ['Ablate Sup', c.donor_ablate_planes_to_base?.['25-96']],
    ].filter(x => x[1] != null);
    Plotly.react('patchPlot', [{
      x: items.map(x => x[0]), y: items.map(x => 100 * x[1]), type: 'bar',
      marker: { color: '#58a6ff' }
    }], { ...baseLayout(`L${pj.supervise_layer} Patching: ${pj.config_id}`, '', 'OOD 25–96 (%)') });
  }
  if (pKeys.length) {
    pSel.innerHTML = pKeys.map(k => `<option value="${k}">${DATA.patching[k].config_id || k}</option>`).join('');
    pSel.onchange = renderPatch;
  } else {
    pSel.innerHTML = '<option value="">None yet</option>';
  }
  renderPatch();

  renderSelected();
}
init();
</script>
</body>
</html>"""
    (docs_root / "index.html").write_text(html, encoding="utf-8")
    return docs_root / "index.html"
