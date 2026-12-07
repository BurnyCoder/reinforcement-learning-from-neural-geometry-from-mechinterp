"""Statistical aggregation, hypothesis tests, and figure regeneration from results/."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from . import data, evaluate, viz
from .config import DOCS_DIR, RESULTS_DIR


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
        pooled_ci = (
            evaluate.bootstrap_accuracy_ci(np.concatenate(ood_hits_list))
            if ood_hits_list
            else runs[0].get("primary_ood_ci")
        )

        # Paired McNemar on seed 42 (or first common seed) against matched base of the SAME model
        mcnemar = None
        ref_hits = base_cot_hits.get(mname) if is_cot else base_direct_hits.get(mname)
        if ref_hits is not None and ood_hits_list and len(ood_hits_list[0]) == len(ref_hits) and cid not in ("base_direct", "base_cot"):
            mcnemar = evaluate.paired_mcnemar_test(ood_hits_list[0], ref_hits)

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
            "r2_month_p12_ood": float(np.mean(r2_p12)) if r2_p12 else None,
            "ppl_mean": float(np.mean(ppls)) if ppls else None,
            "cot_format_rate": float(np.mean([r["cot_format_rate"] for r in runs if r.get("cot_format_rate") is not None])) if is_cot else None,
        })

    # Holm-Bonferroni correction across all rows that have a McNemar p-value
    p_indices = [i for i, r in enumerate(summary_rows) if r["mcnemar_vs_base"] is not None]
    if p_indices:
        raw_p = [summary_rows[i]["mcnemar_vs_base"]["p_value"] for i in p_indices]
        adj_p = evaluate.holm_bonferroni(raw_p)
        for i, ap in zip(p_indices, adj_p):
            summary_rows[i]["mcnemar_vs_base"]["p_holm"] = ap

    return {"model_filter": model_filter, "rows": summary_rows}


def _color_for(cid: str, method: str) -> str:
    if cid.startswith("base"):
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

    # 2. Per-sum curves & 2D circles for seed-42 headline runs
    all_runs = load_all_results(results_root)
    if model_filter:
        all_runs = [r for r in all_runs if r["config"]["model_name"] == model_filter]
    by_cid_s42 = {r["config_id"]: r for r in all_runs if int(r["seed"]) in (42, 0)}
    priority_order = [
        "base_direct", "rl_latent_grpo_g12", "rl_es_geom_g12", "rl_es_procrustes_r2",
        "rlfr_token_cispo_g12", "oracle_diff_geom_g12", "baseline_task_ce_r1", "ctl_b1_shuffled",
    ]
    selected = [by_cid_s42[c] for c in priority_order if c in by_cid_s42]
    if not selected:
        selected = list(by_cid_s42.values())[:6]

    if selected:
        series = [
            {
                "label": f"{r['config_id']} ({100*r['bands']['25-96']['accuracy']:.1f}%)",
                "per_sum": r["per_sum"],
                "color": _color_for(r["config_id"], r["config"]["method"]),
                "ls": "--" if r["config_id"].startswith(("base", "ctl")) else "-",
            }
            for r in selected
        ]
        viz.plot_accuracy_by_sum(series, fig_dir / "accuracy_by_sum.png")

        panels = []
        for r in selected[:6]:
            gp = Path(r["_run_dir"]) / "geometry.json"
            if not gp.is_file():
                continue
            geom = json.loads(gp.read_text(encoding="utf-8"))
            is_cot = r["config"]["method"] in ("base_cot", "token_rlfr")
            g_sub = geom["cot"] if (is_cot and geom.get("cot")) else geom["direct"]
            if not g_sub or not g_sub.get("centroids_2d"):
                continue
            r2_ood = g_sub["planes"].get("input-month__p12", {}).get("25-96", {}).get("ring_r2")
            panels.append({
                "label": r["config_id"],
                "centroids_2d": g_sub["centroids_2d"],
                "r2_ood": r2_ood,
                "acc_ood": r["bands"]["25-96"]["accuracy"],
                "radius_scale": r["config"].get("radius_scale", 1.45),
                "color": _color_for(r["config_id"], r["config"]["method"]),
            })
        if panels:
            viz.plot_month_circles(panels, fig_dir / "month_circles_p12.png", plane_key="input-month__p12")

        curve_runs = [
            {"label": r["config_id"], "history": r["history"], "color": _color_for(r["config_id"], r["config"]["method"])}
            for r in selected
            if r.get("history")
        ]
        if curve_runs:
            viz.plot_training_curves(curve_runs, fig_dir / "training_curves.png")

    # 3. Rebuild interactive GitHub Pages site
    viz.build_github_pages_site(results_root=results_root, docs_root=docs_root)
    return sb
