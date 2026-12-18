"""Statistical aggregation, hypothesis tests, and figure regeneration from results/."""
from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from . import data, evaluate, viz
from .config import DOCS_DIR, RESULTS_DIR

# Display order of run families everywhere (scoreboards, figures, README):
# base -> output-free main tracks -> oracle/supervised baselines -> controls -> ablations -> sweeps.
FAMILY_ORDER = {"base": 0, "main_b1": 1, "main_b2": 2, "main_a": 3, "baselines": 4, "controls": 5, "ablations": 6, "sweeps": 7}
# Within "baselines": the label-free differentiable oracle first, then label-using baselines.
METHOD_ORDER = {"base_direct": 0, "base_cot": 1, "diff_geometry": 2, "task_ce": 3, "token_rlfr": 4}


def run_sort_key(config_id: str, family: str, method: str) -> tuple[int, int, str]:
    """Deterministic family-then-method-then-id ordering so every run is shown, base first."""
    return (FAMILY_ORDER.get(family, 99), METHOD_ORDER.get(method, 50), config_id)


def load_all_results(results_root: Path = RESULTS_DIR) -> list[dict[str, Any]]:
    rows = []
    for p in sorted(Path(results_root).rglob("result.json")):
        obj = json.loads(p.read_text(encoding="utf-8"))
        obj["_run_dir"] = str(p.parent)
        rows.append(obj)
    return rows


def _load_ood_hits(run_dir: Path, is_cot: bool) -> np.ndarray | None:
    npz_path = run_dir / ("cot_predictions.npz" if is_cot else "predictions.npz")
    if not npz_path.is_file():
        return None
    d = np.load(npz_path)
    mask = d["sum"] >= 25
    return (d["predictions"][mask] == d["answers"][mask]).astype(bool)


def build_scoreboard(results_root: Path = RESULTS_DIR, model_filter: str | None = None) -> dict[str, Any]:
    """Aggregate runs by config_id across seeds, compute 95% CIs and paired McNemar tests vs base."""
    all_runs = load_all_results(results_root)
    if model_filter:
        all_runs = [r for r in all_runs if r["config"]["model_name"] == model_filter]

    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in all_runs:
        grouped[(r["config"]["model_name"], r["config_id"])].append(r)

    # Locate base direct & base CoT hits per model for matched paired McNemar
    base_direct_hits: dict[str, np.ndarray | None] = {}
    base_cot_hits: dict[str, np.ndarray | None] = {}
    for (mname, cid), runs in grouped.items():
        if cid == "base_direct":
            base_direct_hits[mname] = _load_ood_hits(Path(runs[0]["_run_dir"]), is_cot=False)
        elif cid == "base_cot":
            base_cot_hits[mname] = _load_ood_hits(Path(runs[0]["_run_dir"]), is_cot=True)

    summary_rows: list[dict[str, Any]] = []
    for (mname, cid), runs in sorted(grouped.items()):
        cfg = runs[0]["config"]
        method = cfg["method"]
        is_cot = method in ("base_cot", "token_rlfr")
        seeds = [int(r["seed"]) for r in runs]

        def band_stats(band: str) -> dict[str, float]:
            vals = [float(r["bands"][band]["accuracy"]) for r in runs if band in r["bands"]]
            return {
                "mean": float(np.mean(vals)) if vals else float("nan"),
                "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
            }

        ood_hits_list = [h for r in runs if (h := _load_ood_hits(Path(r["_run_dir"]), is_cot)) is not None]
        # Prompt-level seed-averaged accuracy avoids pseudo-replicating identical prompts across seeds (N=864 prompts).
        avg_hits = (
            np.mean(ood_hits_list, axis=0) if len(ood_hits_list) > 1 else (ood_hits_list[0] if ood_hits_list else None)
        )
        pooled_ci = (
            evaluate.bootstrap_accuracy_ci(avg_hits)
            if avg_hits is not None
            else runs[0].get("primary_ood_ci")
        )

        # Paired McNemar on canonical seed 42 (binary prompt hits) + paired bootstrap CI on seed-averaged prompt hits
        # so delta_vs_base_ci and mean_delta_25_96 match the multi-seed mean accuracy shown in tables and figures.
        mcnemar = None
        delta_ci = None
        mean_delta_25_96 = None
        ref_hits = base_cot_hits.get(mname) if is_cot else base_direct_hits.get(mname)
        if ref_hits is not None and ood_hits_list and len(ood_hits_list[0]) == len(ref_hits) and cid not in ("base_direct", "base_cot"):
            mcnemar = evaluate.paired_mcnemar_test(ood_hits_list[0], ref_hits)
            delta_ci = evaluate.paired_bootstrap_delta_ci(avg_hits, ref_hits)
            mean_delta_25_96 = float(delta_ci["delta"])

        ppls = [float(r["perplexity"]["perplexity"]) for r in runs if r.get("perplexity") and r["perplexity"].get("perplexity")]
        r2_p12 = []
        for r in runs:
            gs = r.get("cot_geometry_summary") if is_cot and r.get("cot_geometry_summary") else r.get("geometry_summary")
            if gs and "input-month__p12" in gs and gs["input-month__p12"].get("25-96") is not None:
                r2_p12.append(float(gs["input-month__p12"]["25-96"]))

        summary_rows.append({
            "config_id": cid,
            "family": cfg["family"],
            "method": method,
            "model_name": cfg["model_name"],
            "uses_output_labels": bool(cfg.get("uses_output_labels", False)),
            "n_seeds": len(runs),
            "seeds": seeds,
            "acc_2_24": band_stats("2-24"),
            "acc_25_48": band_stats("25-48"),
            "acc_49_96": band_stats("49-96"),
            "acc_25_96": band_stats("25-96"),
            "acc_37_96": band_stats("37-96"),
            "acc_2_96": band_stats("2-96"),
            "pooled_ood_ci": pooled_ci,
            "mcnemar_vs_base": mcnemar,
            "mean_delta_25_96": mean_delta_25_96,
            "base_ref": ("base_cot" if is_cot else "base_direct") if mcnemar else None,
            "delta_vs_base_ci": delta_ci,
            "r2_month_p12_ood": float(np.mean(r2_p12)) if r2_p12 else None,
            "ppl_mean": float(np.mean(ppls)) if ppls else None,
            "cot_format_rate": float(np.mean([r["cot_format_rate"] for r in runs if r.get("cot_format_rate") is not None])) if is_cot else None,
        })

    summary_rows.sort(key=lambda r: (r["model_name"], *run_sort_key(r["config_id"], r["family"], r["method"])))

    # Holm-Bonferroni correction across all rows that have a McNemar p-value
    p_indices = [i for i, r in enumerate(summary_rows) if r["mcnemar_vs_base"] is not None]
    if p_indices:
        raw_p = [summary_rows[i]["mcnemar_vs_base"]["p_value"] for i in p_indices]
        adj_p = evaluate.holm_bonferroni(raw_p)
        for i, ap in zip(p_indices, adj_p):
            summary_rows[i]["mcnemar_vs_base"]["p_holm"] = ap

    return {"model_filter": model_filter, "rows": summary_rows}


# Colour encodes the method family; line style + marker encode the geometry target, so runs of one method
# (same colour) stay distinguishable. Untrained references ("base_*") and controls are dashed.
TARGET_STYLE = {"g1": ("-", "o"), "g12": ("-.", "s"), "g2": (":", "^")}


def _line_style(cid: str) -> tuple[str, str]:
    """(matplotlib linestyle, marker) for a config id; the regex backtracks so `_g12` is not read as `_g1`."""
    if cid == "base_cot":  # both bases are grey, so the CoT base gets its own dash pattern (dash-dot-dot)
        return ((0, (3, 1, 1, 1, 1, 1)), "+")
    if cid.startswith(("base_", "ctl")):
        return ("--", "x")
    m = re.search(r"_(g1|g12|g2)(?:_|$)", cid)
    return TARGET_STYLE[m.group(1)] if m else ("-", "D")


def _color_for(cid: str, method: str) -> str:
    if cid.startswith("base_"):  # untrained references only; "baseline_*" (task CE) is a trained run
        return viz.PALETTE["base"]
    if cid.startswith("ctl"):
        return viz.PALETTE["control"]
    if method == "latent_action_grpo":
        return viz.PALETTE["b1"]
    if method == "es":
        return viz.PALETTE["b2_r2"] if "procrustes" in cid else viz.PALETTE["b2"]
    if method == "token_rlfr":
        return viz.PALETTE["rlvr"] if "rlvr" in cid else viz.PALETTE["a"]
    if method == "diff_geometry":
        return viz.PALETTE["oracle"]
    if method == "task_ce":
        return viz.PALETTE["task_ce"]
    return "#58a6ff"


def representative_runs(results_root: Path = RESULTS_DIR, model_filter: str | None = None) -> list[dict[str, Any]]:
    """All runs of a model at seed 42 (trained) or seed 0 (untrained base), in FAMILY_ORDER."""
    runs = [r for r in load_all_results(results_root) if int(r["seed"]) in (42, 0)]
    if model_filter:
        runs = [r for r in runs if r["config"]["model_name"] == model_filter]
    return sorted(runs, key=lambda r: run_sort_key(r["config_id"], r["config"]["family"], r["config"]["method"]))


def month_circle_panel(run: dict[str, Any], plane_key: str = "input-month__p12") -> dict[str, Any] | None:
    """Measured month-circle centroids for one run (CoT geometry for CoT methods), or None if absent."""
    gp = Path(run["_run_dir"]) / "geometry.json"
    if not gp.is_file():
        return None
    geom = json.loads(gp.read_text(encoding="utf-8"))
    is_cot = run["config"]["method"] in ("base_cot", "token_rlfr")
    g_sub = geom["cot"] if (is_cot and geom.get("cot")) else geom["direct"]
    if not g_sub or not g_sub.get("centroids_2d") or plane_key not in g_sub["centroids_2d"]:
        return None
    return {
        "label": run["config_id"],
        "centroids_2d": g_sub["centroids_2d"],
        "r2_ood": g_sub["planes"].get(plane_key, {}).get("25-96", {}).get("ring_r2"),
        "acc_ood": run["bands"]["25-96"]["accuracy"],
        "radius_scale": run["config"].get("radius_scale", 1.45),
        "color": _color_for(run["config_id"], run["config"]["method"]),
        "is_cot": is_cot,
    }


def regenerate_figures_and_site(
    results_root: Path = RESULTS_DIR,
    docs_root: Path = DOCS_DIR,
    model_filter: str | None = None,
) -> dict[str, Any]:
    """Rebuild scoreboard JSON, publication Matplotlib figures, and GitHub Pages site."""
    fig_dir = results_root / "figures"
    if model_filter:
        slug = model_filter.replace("/", "__")
        fig_dir = fig_dir / slug
    fig_dir.mkdir(parents=True, exist_ok=True)
    sb = build_scoreboard(results_root, model_filter=model_filter)
    sb_name = f"scoreboard_{model_filter.replace('/', '__')}.json" if model_filter else "scoreboard.json"
    (results_root / sb_name).write_text(json.dumps(sb, indent=2), encoding="utf-8")
    # Also refresh combined scoreboard across all models so no results are ever hidden
    if model_filter:
        sb_all = build_scoreboard(results_root, model_filter=None)
        (results_root / "scoreboard.json").write_text(json.dumps(sb_all, indent=2), encoding="utf-8")

    # 1. Method bar chart with 95% CIs
    bar_rows = []
    for r in sb["rows"]:
        ci = r["pooled_ood_ci"] or {"ci_low": r["acc_25_96"]["mean"], "ci_high": r["acc_25_96"]["mean"]}
        bar_rows.append({
            "label": f"{r['config_id']} (n={r['n_seeds']})",
            "acc_25_96": r["acc_25_96"]["mean"],
            "ci_low": ci["ci_low"],
            "ci_high": ci["ci_high"],
            "uses_output_labels": r["uses_output_labels"],
            "color": _color_for(r["config_id"], r["method"]),
        })
    if bar_rows:
        viz.plot_method_bars(bar_rows, fig_dir / "method_comparison_ood.png")

    # 2. Per-sum curves & 2D circles for EVERY seed-42/base run of this model (no hand-picked subset,
    #    so the best and the worst runs are both shown), in the shared family order.
    selected = representative_runs(results_root, model_filter)

    if selected:
        series = [
            {
                "label": f"{r['config_id']} ({100*r['bands']['25-96']['accuracy']:.1f}%)",
                "per_sum": r["per_sum"],
                "color": _color_for(r["config_id"], r["config"]["method"]),
                "ls": _line_style(r["config_id"])[0],
            }
            for r in selected
        ]
        viz.plot_accuracy_by_sum(series, fig_dir / "accuracy_by_sum.png")

        panels = [p for r in selected if (p := month_circle_panel(r)) is not None]
        if panels:
            viz.plot_month_circles(panels, fig_dir / "month_circles_p12.png", plane_key="input-month__p12")

        curve_runs = [
            {"label": r["config_id"], "history": r["history"], "color": _color_for(r["config_id"], r["config"]["method"]),
             "ls": _line_style(r["config_id"])[0], "marker": _line_style(r["config_id"])[1]}
            for r in selected
            if r.get("history")
        ]
        if curve_runs:
            viz.plot_training_curves(curve_runs, fig_dir / "training_curves.png")

    # 3. Rebuild interactive GitHub Pages site
    viz.build_github_pages_site(results_root=results_root, docs_root=docs_root)
    return sb
