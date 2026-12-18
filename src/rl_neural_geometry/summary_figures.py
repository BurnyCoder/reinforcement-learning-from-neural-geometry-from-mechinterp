"""Summary graphics for README.md, the X/Twitter post and the conference poster (CPU-only Matplotlib).

Global context: called by `scripts/build_reports.py` after the per-model figures are rebuilt. Every
number drawn here is read from results/ (scoreboards, result.json, geometry.json) through the same
`readme_blocks` context, so the images can never disagree with the README tables.
Outputs (results/figures/summary/):
- month_circle_flipbook_<slug>.gif : one frame per *measured* run (no interpolated frames)
- delta_vs_base.png                : every run's paired accuracy gain vs. its matched base, with 95% CIs
- overview_x_post.png              : 16:9 one-image summary for an X/Twitter post
- poster_neurips.png               : landscape conference-poster composite
- architecture.png                 : paper-style method diagram
"""
from __future__ import annotations

import re
import textwrap
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless backend: no display, no GPU
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import PillowWriter  # Pillow-based GIF writer: https://matplotlib.org/stable/api/_as_gen/matplotlib.animation.PillowWriter.html
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from . import viz
from .readme_blocks import ALPHA, Ctx, delta, deviations_block, hypotheses_block, pct, pp, run_label, short, slug, verdict
from .reporting import _color_for, _line_style, month_circle_panel, representative_runs

AUTHOR = 'Libor "Burny" Burian · Hypercurious Lab'
REPO_URL = "github.com/BurnyCoder/reinforcement-learning-from-neural-geometry-from-mechinterp"
TITLE = "Reinforcement Learning from Neural Geometry: rewarding a language model's internal month circle"


def _plain(md: str) -> str:
    """Strip Markdown emphasis/code/link syntax for drawing text inside Matplotlib figures."""
    md = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", md)
    return md.replace("**", "").replace("`", "").replace("*", "").replace("<br>", "; ")


# ---------------------------------------------------------------------------
# Month-circle flipbook GIF
# ---------------------------------------------------------------------------

def month_circle_flipbook(ctx: Ctx, model: str, out_gif: Path, seconds_per_frame: float = 1.6) -> Path | None:
    """GIF cycling through the measured input-month circles of every run of `model` on fixed axes."""
    panels = [p for r in representative_runs(ctx.results_root, model) if (p := month_circle_panel(r)) is not None]
    if not panels:
        return None
    # Shared axis limits over all frames (measured points and the ideal ring) so frames are comparable.
    pts = []
    for p in panels:
        c = p["centroids_2d"]["input-month__p12"]
        th = np.linspace(0, 2 * np.pi, 64)
        ring = np.asarray(c["base_center"]) + (p["radius_scale"] * c["base_radius"] * np.stack([np.cos(th), np.sin(th)], 1)) @ np.asarray(c["base_orientation"])
        pts += [np.asarray(c["centroids"]), ring]
    allp = np.vstack(pts)
    lo, hi = allp.min(0), allp.max(0)
    pad = 0.08 * (hi - lo).max()
    fig, ax = plt.subplots(figsize=(6.2, 6.4))
    out_gif.parent.mkdir(parents=True, exist_ok=True)
    writer = PillowWriter(fps=1.0 / seconds_per_frame)
    with writer.saving(fig, str(out_gif), dpi=90):
        for k, p in enumerate(panels, 1):
            ax.clear()
            viz._draw_month_circle(ax, p)
            ax.set_xlim(lo[0] - pad, hi[0] + pad)
            ax.set_ylim(lo[1] - pad, hi[1] + pad)
            ax.set_aspect("equal", adjustable="box")
            src = "CoT pre-answer token" if p.get("is_cot") else "direct prompt, last token"
            fig.suptitle(f"{short(model)}: measured month circle, frame {k}/{len(panels)}", fontsize=11, fontweight="bold")
            ax.text(0.5, -0.16, f"Class means of each finished run ({src}); dashed = ideal ring.\nFrames are separate runs, not training steps (no interpolation).",
                    transform=ax.transAxes, ha="center", va="top", fontsize=8, color="#444")
            fig.subplots_adjust(bottom=0.2, top=0.88)
            writer.grab_frame()
    plt.close(fig)
    return out_gif


# ---------------------------------------------------------------------------
# Delta-vs-base dot plot (all runs, all models)
# ---------------------------------------------------------------------------

def draw_delta_dotplot(ax: plt.Axes, ctx: Ctx, fontsize: float = 9.0) -> None:
    """Every non-base run: paired Δ accuracy on sums 25–96 vs. matched base with 95% CI; filled = Holm-significant."""
    y, ys, labels, seps = 0.0, [], [], []
    for m in ctx.models:
        rows = [r for r in ctx.boards[m] if r.get("mcnemar_vs_base")]
        if not rows:
            continue
        seps.append((y, ctx.title(m)))
        for r in rows:
            d, ci = 100 * delta(r), r.get("delta_vs_base_ci")
            col = _color_for(r["config_id"], r["method"])
            sig = verdict(r)[0] in "▲▼"
            if ci:
                ax.plot([100 * ci["ci_low"], 100 * ci["ci_high"]], [y, y], color=col, lw=2.2, alpha=0.8)
            ax.scatter([d], [y], s=70, marker="s" if r["uses_output_labels"] else "o", facecolors=col if sig else "white", edgecolors=col, lw=2, zorder=3)
            labels.append(
                f"{r['config_id']}{' (3s)' if int(r['n_seeds']) > 1 else ''}{' †' if r['uses_output_labels'] else ''}"
            )
            ys.append(y)
            y += 1
        y += 0.8  # gap between model groups
    ax.axvline(0, color="#333", lw=1)
    ax.set_yticks(ys)
    ax.set_yticklabels(labels, fontsize=fontsize)
    for y0, name in seps:
        ax.text(1.0, y0 - 0.55, name, transform=ax.get_yaxis_transform(), ha="right", va="bottom", fontsize=fontsize + 1, fontweight="bold", color="#222")
    ax.invert_yaxis()
    ax.set_xlabel("Mean Δ accuracy on held-out sums 25–96 vs. matched base (pp); bars = paired 95% prompt-bootstrap CI", fontsize=fontsize)
    n_trained_runs = sum(int(r["n_seeds"]) for m in ctx.models for r in ctx.boards[m] if r.get("mcnemar_vs_base"))
    ax.set_title(f"Gain over untrained base, all {len(labels)} trained configs ({n_trained_runs} runs)", fontsize=fontsize + 2, fontweight="bold", pad=3.2 * fontsize)
    handles = [
        Line2D([], [], marker="o", ls="", color="#555", markerfacecolor="#555", ms=8, label=f"significant (exact McNemar, Holm α = {ALPHA})"),
        Line2D([], [], marker="o", ls="", color="#555", markerfacecolor="white", ms=8, label="not significant"),
        Line2D([], [], marker="s", ls="", color="#555", markerfacecolor="white", ms=8, label="† uses answer labels"),
    ]
    # Legend sits above the plotting area (under the title) so it never hides a data point.
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=fontsize, frameon=False)
    viz._style_ax(ax)


def delta_figure(ctx: Ctx, out_png: Path) -> Path:
    n = sum(1 for rows in ctx.boards.values() for r in rows if r.get("mcnemar_vs_base"))
    fig, ax = plt.subplots(figsize=(12, 0.42 * n + 2.2))
    draw_delta_dotplot(ax, ctx)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=170, bbox_inches="tight")
    plt.close(fig)
    return out_png


# ---------------------------------------------------------------------------
# Architecture diagram
# ---------------------------------------------------------------------------

def _box(ax, x, y, w, h, text, fc, fs, ec="#333"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.008,rounding_size=0.012", fc=fc, ec=ec, lw=1.3))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, wrap=True)


def _arrow(ax, p, q, text="", fs=8, color="#333", rad=0.0, ls="-"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=14, color=color, lw=1.6, ls=ls, connectionstyle=f"arc3,rad={rad}"))
    if text:
        ax.text((p[0] + q[0]) / 2, (p[1] + q[1]) / 2 + 0.025, text, ha="center", va="bottom", fontsize=fs, color=color)


def draw_architecture(ax: plt.Axes, fs: float = 9.0) -> None:
    """Paper-style diagram of the forward path, the geometry reward and the four update rules."""
    ax.set_xlim(0, 1)
    ax.set_ylim(0.0, 0.82)
    ax.axis("off")
    frozen, train, probe, rew, ev = "#e8eef7", "#fde2c4", "#e3f2e1", "#f6d5e5", "#eeeeee"
    y, h, w = 0.62, 0.17, 0.112
    xs = [0.005, 0.13, 0.255, 0.38, 0.505, 0.63, 0.755, 0.88]
    texts = [
        ("Prompt, sums 2–24\n\"Q: What month\nis eighteen months\nafter August?\"", frozen),
        ("Frozen layers\n0 … edit layer", frozen),
        ("Trainable adapter\nat edit layer:\nLoRA (A, B2,\noracle, CE) or\nlatent action (B1)", train),
        ("Frozen layers\nedit … read layer", frozen),
        ("Hidden state h\nat read layer\n(last prompt token;\nCoT: pre-answer token)", frozen),
        ("Frozen linear probes\nG1: period-12 circle\nG2: Fourier rings\nT = 2, 5, 10, 20", probe),
        ("2-D class means\nvs. ideal ring\n(c0, r0, Q0 frozen\nfrom base, sums 2–24)", probe),
        ("Reward / loss\n−L_geom (Todd et al.)\nor Procrustes R²\nno answer labels", rew),
    ]
    for x, (t, c) in zip(xs, texts):
        _box(ax, x, y, w, h, t, c, fs)
    for a, b in zip(xs[:-1], xs[1:]):
        _arrow(ax, (a + w, y + h / 2), (b, y + h / 2))
    # Update routes from the reward back to the adapter.
    routes = [
        ("B1: GRPO on sampled latent actions (policy gradient + Gaussian KL)", "#0072B2", 0.50),
        ("B2: antithetic evolution strategies, forward passes only", "#009E73", 0.44),
        ("A: CISPO on sampled chain-of-thought tokens, reward read by frozen base model, k3 KL", "#E69F00", 0.38),
        ("Oracle: exact backprop through L_geom (Todd et al., 2026)", "#CC79A7", 0.32),
    ]
    for k, (text, col, yy) in enumerate(routes):
        dx = (k - 1.5) * 0.012  # offset each route's vertical segments so all four colours stay visible
        x_from, x_to = xs[7] + w / 2 + dx, xs[2] + w / 2 + dx
        ax.plot([x_from, x_from], [y, yy], color=col, lw=1.8)
        ax.plot([x_from, x_to], [yy, yy], color=col, lw=1.8)
        _arrow(ax, (x_to, yy), (x_to, y), color=col)
        ax.text(
            (xs[2] + xs[7]) / 2 + w / 2, yy + 0.008, text,
            ha="center", va="bottom", fontsize=fs - 0.5, color=col, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.92),
            zorder=5,
        )
    # Evaluation branch.
    _box(ax, xs[3], 0.04, 2 * w + 0.013, 0.17, "Evaluation: remaining layers → LM head\ndirect: argmax over 12 month tokens\nCoT: parse final \"Answer: <Month>\"", ev, fs)
    _box(ax, xs[5] + 0.01, 0.04, 2 * w + 0.11, 0.17, "Exact-month accuracy on held-out sums 25–96\npercentile bootstrap 95% CI, exact paired McNemar\nvs. matched base, Holm-Bonferroni", ev, fs)
    _arrow(ax, (xs[4] + w / 2, y), (xs[4] + w / 2, 0.21), ls="--")
    _arrow(ax, (xs[3] + 2 * w + 0.013, 0.125), (xs[5] + 0.01, 0.125))
    ax.text(0.005, 0.12, "Why two RL tracks: with causal masking, sampled\nanswer tokens cannot change prompt-end activations,\nso a prompt-only geometry reward gives every rollout\nthe same score (zero advantage). B1/B2 act inside the\nnetwork; A reads geometry on generated CoT tokens.",
            fontsize=fs - 0.8, va="center", color="#333", bbox=dict(boxstyle="round", fc="#fffbe6", ec="#c9b458"))


def architecture_figure(out_png: Path) -> Path:
    fig, ax = plt.subplots(figsize=(17, 6.4))
    draw_architecture(ax, fs=8.6)
    ax.set_title("Reinforcement Learning from Neural Geometry: forward path, geometry reward and update rules", fontsize=13, fontweight="bold")
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out_png


# ---------------------------------------------------------------------------
# Takeaways text (generated) shared by the X post and the poster
# ---------------------------------------------------------------------------

def takeaways(ctx: Ctx) -> list[str]:
    """One line per model: output-free RL best/worst and oracle best, with verdicts; then the evidence caveat."""
    lines = []
    for m in ctx.models:
        rows = [r for r in ctx.boards[m] if r.get("mcnemar_vs_base")]
        rl = [r for r in rows if r["family"].startswith("main")]
        orc = [r for r in rows if r["method"] == "diff_geometry"]
        parts = []
        if rl:
            b = max(rl, key=delta)
            parts.append(f"best label-free RL run {b['config_id']}: {pp(delta(b))} pp ({verdict(b)[2:] or verdict(b)})")
        if orc:
            o = max(orc, key=delta)
            parts.append(f"best oracle run {o['config_id']}: {pp(delta(o))} pp ({verdict(o)[2:]})")
        lines.append(f"{ctx.title(m)}: " + "; ".join(parts))
    max_seeds = max(r["n_seeds"] for rows in ctx.boards.values() for r in rows)
    ctls = [(m, r) for m in ctx.models for r in ctx.boards[m] if r["family"] == "controls" and r.get("mcnemar_vs_base")]
    if not ctls:
        ctl_note = "negative controls not yet run"
    else:
        b2_ctls = [r for _, r in ctls if r["config_id"].startswith("ctl_b2_")]
        b2_str = (
            f"; Llama B2 controls max Δ = {pp(max(delta(r) for r in b2_ctls))} pp"
            if b2_ctls
            else ""
        )
        ctl_note = f"{len(ctls)} negative controls evaluated{b2_str}"
    n_patch = len(list(ctx.results_root.rglob("patching*.json")))
    patch_note = f"; {n_patch} H6 causal patching suites" if n_patch else ""
    seed_note = f"{len(ctx.runs)} runs (up to {max_seeds} seed{'s' if max_seeds != 1 else ''}/config)"
    lines.append(f"Evidence: {seed_note}; {ctl_note}{patch_note}.")
    return lines


def accuracy_by_sum_panels(ctx: Ctx, axes, fontsize: float = 12.0) -> None:
    """One panel per model: the best label-free RL run, the best oracle run and the best label-using run
    (each by Δ on sums 25–96 vs. its matched base), plus those runs' matched bases. Rule stated in the title."""
    for ax, m in zip(axes, ctx.models):
        rows = [r for r in ctx.boards[m] if r.get("mcnemar_vs_base")]
        groups = ([r for r in rows if r["family"].startswith("main")], [r for r in rows if r["method"] == "diff_geometry"], [r for r in rows if r["uses_output_labels"]])
        best = [max(g, key=delta) for g in groups if g]
        cids = list(dict.fromkeys([b["base_ref"] for b in best] + [b["config_id"] for b in best]))  # bases first, no duplicates
        series = []
        for cid in cids:
            run = ctx.run(m, cid)
            series.append({"label": f"{cid} ({pct(run['bands']['25-96']['accuracy'])})", "per_sum": run["per_sum"],
                           "color": _color_for(cid, run["config"]["method"]), "ls": _line_style(cid)[0]})
        viz._draw_accuracy_by_sum(ax, series, fontsize=fontsize)
        ax.set_xlabel("Sum = month index + offset", fontsize=fontsize)  # short label: three panels share the row
        ax.set_title(short(m), fontsize=fontsize + 2, fontweight="bold")
        ax.tick_params(labelsize=fontsize - 1)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1, fontsize=fontsize - 1, frameon=False)
    caption = ("Accuracy by sum. Shown per model: matched base(s) and best label-free RL, oracle & label-using runs (by Δ on 25–96). "
               "Lines: 5-pt moving avg; dots: per-sum acc; shaded: training 2–24; red dashed: chance (8.3%).")
    axes[0].text(0.0, 1.18, textwrap.fill(caption, 92), transform=axes[0].transAxes, va="bottom", fontsize=fontsize - 1.5, color="#555")


def _circle_pair(ctx: Ctx, axes) -> None:
    """Base vs. the output-free RL run with the largest significant gain (on emergent sum__p10 if G2, else input-month__p12)."""
    rl_cands = [
        (m, r)
        for m in ctx.models
        for r in ctx.boards[m]
        if r["family"].startswith("main") and r.get("mcnemar_vs_base") and not r["uses_output_labels"] and verdict(r).startswith("▲")
    ]
    cands = rl_cands or [
        (m, r) for m in ctx.models for r in ctx.boards[m] if r.get("mcnemar_vs_base") and not r["uses_output_labels"] and verdict(r).startswith("▲")
    ]
    if not cands:
        for ax in axes:
            ax.axis("off")
        return
    # Prefer direct-prompt Track B RL when available so the 2D circle plane matches the exact forward-pass manifold.
    direct_rl = [t for t in cands if t[1]["family"] in ("main_b1", "main_b2")]
    m, best = max(direct_rl or cands, key=lambda t: delta(t[1]))
    plane_key = "sum__p10" if best["config_id"].endswith("_g2") else "input-month__p12"
    best_run = ctx.run(m, best["config_id"])
    if best_run and month_circle_panel(best_run, plane_key=plane_key) is None:
        plane_key = "input-month__p12"
    for ax, cid in zip(axes, (best["base_ref"], best["config_id"])):
        run = ctx.run(m, cid)
        row = ctx.row(m, cid)
        panel = month_circle_panel(run, plane_key=plane_key) if run else None
        if panel:
            viz._draw_month_circle(ax, panel, plane_key=plane_key)
            r2_str = f" · R²={panel['r2_ood']:.3f}" if panel.get("r2_ood") is not None else ""
            if row and int(row["n_seeds"]) > 1:
                acc_str = f"s42 {pct(panel['acc_ood'])} (3s {pct(row['acc_25_96']['mean'])})"
            else:
                acc_str = f"OOD {pct(panel['acc_ood'])}"
            ax.set_title(f"{short(m)} · {cid}\n{acc_str}{r2_str}", fontsize=9.0, fontweight="bold")
    plane_desc = "emergent unsupervised sum mod-10 circle (never in reward!)" if plane_key == "sum__p10" else "input-month period-12 circle"
    axes[0].text(0.0, -0.22, f"Shown: best label-free RL run vs. base on {plane_desc}.", transform=axes[0].transAxes, fontsize=8, color="#555")


def overview_x_post(ctx: Ctx, out_png: Path) -> Path:
    fig = plt.figure(figsize=(16, 9))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.0, 1.0, 2.1], height_ratios=[1, 1], wspace=0.55, hspace=0.45)
    fig.suptitle("Can a language model learn calendar arithmetic by rewarding the shape of its internal month circle?", fontsize=16, fontweight="bold", y=0.985)
    fig.text(0.5, 0.935, f"{AUTHOR} · train on sums 2–24, test on unseen sums 25–96 · no answer labels in the geometry methods", ha="center", fontsize=10.5, color="#444")
    _circle_pair(ctx, [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])])
    ax_t = fig.add_subplot(gs[1, 0:2])
    ax_t.axis("off")
    body = "\n".join("• " + textwrap.fill(_plain(t), 70, subsequent_indent="  ") for t in takeaways(ctx))
    ax_t.text(0, 1, "Key results (auto-generated)\n\n" + body, va="top", fontsize=10, family="DejaVu Sans")
    draw_delta_dotplot(fig.add_subplot(gs[:, 2]), ctx, fontsize=8)
    fig.text(0.99, 0.01, REPO_URL, ha="right", fontsize=9, color="#555")
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_png


def poster(ctx: Ctx, out_png: Path) -> Path:
    """Landscape poster: header, full-width method diagram, then motivation | results | hypotheses columns."""
    fig = plt.figure(figsize=(38, 29))
    gs = fig.add_gridspec(3, 1, height_ratios=[0.065, 0.30, 0.635], hspace=0.11)
    head = fig.add_subplot(gs[0])
    head.axis("off")
    head.text(0.5, 0.72, TITLE, ha="center", fontsize=36, fontweight="bold")
    head.text(0.5, 0.12, f"{AUTHOR} · {date.today().isoformat()} · {REPO_URL}", ha="center", fontsize=19, color="#444")
    draw_architecture(fig.add_subplot(gs[1]), fs=15.0)

    def text_panel(ax, title, lines, fs=14.5, width=54):
        ax.axis("off")
        body = "\n".join(textwrap.fill(_plain(x), width, subsequent_indent="   ") for x in lines)
        ax.text(0, 1.0, title, va="top", fontsize=fs + 6.5, fontweight="bold", color="#0b3d91", transform=ax.transAxes)
        ax.text(0, 0.89, body, va="top", fontsize=fs, linespacing=1.32, transform=ax.transAxes)

    cols = gs[2].subgridspec(1, 3, width_ratios=[0.96, 1.32, 1.08], wspace=0.42)
    left = cols[0].subgridspec(3, 1, height_ratios=[0.95, 0.85, 1.05], hspace=0.18)
    text_panel(fig.add_subplot(left[0]), "Motivation", [
        "• LLMs store months on a circle in activation space (Engels et al., 2024; Goodfire).",
        "• Pulling that circle toward an ideal ring with exact gradients fixes calendar errors without answer labels (Todd et al., 2026).",
        "• Interpretability features can serve as RL rewards (Prasad et al., 2026, RLFR).",
        "• Question: can RL alone, rewarded only by the circle's shape, teach arithmetic that transfers to unseen sums?",
    ], fs=14.5, width=52)
    text_panel(fig.add_subplot(left[1]), "Setup", [
        "• Task: \"Q: What month is <offset in words> months after <month>?\"; train on sums 2–24, test on sums 25–96.",
        "• Models: " + ", ".join(ctx.title(m) for m in ctx.models) + ".",
        "• Targets: G1 period-12 month circle, G2 base-10 Fourier rings, G1+G2; probes fit on prompts that never ask the task.",
    ], fs=14.5, width=52)
    pair = left[2].subgridspec(1, 2, wspace=0.32)
    _circle_pair(ctx, [fig.add_subplot(pair[0]), fig.add_subplot(pair[1])])
    mid = cols[1].subgridspec(2, 1, height_ratios=[1.72, 0.96], hspace=0.40)
    draw_delta_dotplot(fig.add_subplot(mid[0]), ctx, fontsize=10.5)
    acc = mid[1].subgridspec(1, len(ctx.models), wspace=0.42)
    accuracy_by_sum_panels(ctx, [fig.add_subplot(acc[i]) for i in range(len(ctx.models))], fontsize=11.5)
    right = cols[2].subgridspec(3, 1, height_ratios=[0.76, 1.28, 1.20], hspace=0.26)
    text_panel(fig.add_subplot(right[0]), "Key results (auto-generated)", ["• " + t for t in takeaways(ctx)], fs=13.0, width=66)
    hyp = []
    for line in hypotheses_block(ctx).splitlines()[2:]:
        cells = [c.strip() for c in line.strip("|").split("|")]
        if len(cells) == 4:
            hyp.append(f"• {_plain(cells[0]).split(' ')[0]} ({cells[1]}): {_plain(cells[3])}")
    text_panel(fig.add_subplot(right[1]), "Preregistered hypotheses (auto-checked)", hyp, fs=12.5, width=70)
    text_panel(fig.add_subplot(right[2]), "Limitations and deviations", [_plain(x) for x in deviations_block(ctx).splitlines()], fs=12.5, width=70)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=72, bbox_inches="tight")
    plt.close(fig)
    return out_png


def build_summary_figures(ctx: Ctx, out_dir: Path) -> list[Path]:
    """Render every summary graphic; returns the written paths."""
    out = [delta_figure(ctx, out_dir / "delta_vs_base.png"), architecture_figure(out_dir / "architecture.png")]
    for m in ctx.models:
        if (g := month_circle_flipbook(ctx, m, out_dir / f"month_circle_flipbook_{slug(m)}.gif")) is not None:
            out.append(g)
    out += [overview_x_post(ctx, out_dir / "overview_x_post.png"), poster(ctx, out_dir / "poster_neurips.png")]
    return out
