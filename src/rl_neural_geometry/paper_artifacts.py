"""Generate LaTeX macros, booktabs tables, and paper-specific figures directly from results/.

Global context:
Guarantees that every number in `reports/paper.tex` -> `reports/paper.pdf` is computed directly
from `results/` (scoreboards, `result.json`, `predictions.npz`, `cot_predictions.npz`,
`patching_L*.json`, and `results/screening/model_screening.json`) with zero hand-typed metrics.
Called automatically by `scripts/build_reports.py` (CPU-only, `CUDA_VISIBLE_DEVICES=-1`).
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # headless CPU rendering; never allocates GPU VRAM
import matplotlib.pyplot as plt
import numpy as np

from . import data, evaluate, viz
from .config import REPORTS_DIR, RESULTS_DIR
from .readme_blocks import Ctx, check_alignment, short
from .reporting import _load_ood_hits

# Explicit alphabetic LaTeX macro prefixes per (short_model, config_id) so every generated
# command satisfies TeX's letters-only csname rule (no digits or underscores in macro names).
MODEL_PREFIX = {
    "Qwen3.5-2B": "QwenTwo",
    "Qwen3-4B": "QwenFour",
    "Llama-3.1-8B": "Llama",
}

CONFIG_PREFIX = {
    "base_direct": "BaseDirect",
    "base_cot": "BaseCot",
    "rl_latent_grpo_g1": "LatentGone",
    "rl_latent_grpo_g2": "LatentGtwo",
    "rl_latent_grpo_g12": "LatentGonetwo",
    "rl_es_geom_g2": "EsGtwo",
    "rl_es_geom_g12": "EsGonetwo",
    "rl_es_procrustes_r2_g2": "EsProcGtwo",
    "rl_es_procrustes_r2": "EsProcGonetwo",
    "rlfr_token_cispo_g1": "RlfrGone",
    "rlfr_token_cispo_g12": "RlfrGonetwo",
    "oracle_diff_geom_g1": "OracleGone",
    "oracle_diff_geom_g2": "OracleGtwo",
    "oracle_diff_geom_g12": "OracleGonetwo",
    "baseline_task_ce_r1": "CeOne",
    "baseline_task_ce_r8": "CeEight",
    "baseline_rlvr_cot": "RlvrCot",
    "ctl_a_format_only": "CtlFormat",
    "ctl_a_shuffled": "CtlShufA",
    "ctl_b2_shuffled_g2": "CtlShufGtwo",
    "ctl_b2_randomplanes_g2": "CtlRandPlanesGtwo",
    "ctl_b2_spanplanes_g2": "CtlSpanPlanesGtwo",
    "ctl_b2_random_reward": "CtlRandReward",
    "abl_a_live_student_probe": "AblLiveStudent",
    "abl_a_answer_circle_g1": "AblAnsCircleA",
    "abl_b2_no_spread_g2": "AblNoSpreadGtwo",
    "abl_b2_dynamic_frame_g2": "AblDynFrameGtwo",
    "abl_answer_circle_b2": "AblAnsCircleBtwo",
    "sweep_b2_alpha_1p0_g2": "SweepAlphaOne",
    "sweep_b2_alpha_1p8_g2": "SweepAlphaOneEight",
    "sweep_b2_rank_2_g2": "SweepRankTwo",
    "sweep_b2_sigma_0p002_g2": "SweepSigmaLow",
    "sweep_b2_sigma_0p008_g2": "SweepSigmaHigh",
    "sweep_b2_steps_360_g2": "SweepStepsLong",
}


def _tex_escape(text: str) -> str:
    """Escape TeX special characters in prose/identifiers without mangling math."""
    rep = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(rep.get(ch, ch) for ch in str(text))


def _fmt_pct(val: float | None, decimals: int = 1) -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return "--"
    return f"{100.0 * val:.{decimals}f}\\%"


def _fmt_pct_sd(stat: dict[str, float] | None, n_seeds: int) -> str:
    """Render percentage as mean alone (1 seed) or mean +/- SD (multi-seed)."""
    if not stat or math.isnan(stat["mean"]):
        return "--"
    if n_seeds > 1:
        return f"\\ensuremath{{{100.0 * stat['mean']:.1f} \\pm {100.0 * stat['std']:.1f}}}\\%"
    return f"{100.0 * stat['mean']:.1f}\\%"


def _fmt_pp(val: float | None) -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return "--"
    sign = "+" if val >= 0 else ""
    return f"\\ensuremath{{{sign}{100.0 * val:.1f}}}~pp"


def _fmt_p_tex(p: float | None) -> str:
    """Render p-value in clean scientific notation safe in both text and math mode via \\ensuremath."""
    if p is None or (isinstance(p, float) and math.isnan(p)):
        return "--"
    if p < 1e-3:
        mant, exp = f"{p:.2e}".split("e")
        return f"\\ensuremath{{{mant}\\times 10^{{{int(exp)}}}}}"
    return f"\\ensuremath{{{p:.3f}}}"


def _fmt_f3(val: float | None) -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return "--"
    return f"{val:.3f}"


def _fmt_f2(val: float | None) -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return "--"
    return f"{val:.2f}"


def _mean_geom_plane(ctx: Ctx, model: str, cid: str, plane: str, band: str = "25-96") -> float | None:
    """Average OOD/in-range ring R^2 for `plane` across all available seeds of `(model, cid)`."""
    vals = []
    for r in ctx.runs:
        if r["config"]["model_name"] != model or r["config_id"] != cid:
            continue
        is_cot = r["config"]["method"] in ("base_cot", "token_rlfr")
        gs = r.get("cot_geometry_summary") if (is_cot and r.get("cot_geometry_summary")) else r.get("geometry_summary")
        if gs and plane in gs and gs[plane].get(band) is not None:
            v = float(gs[plane][band])
            if not math.isnan(v):
                vals.append(v)
    return float(np.mean(vals)) if vals else None


def _paired_test_band(
    ctx: Ctx, model: str, cid_a: str, cid_b: str, is_cot: bool = False, min_sum: int = 25, max_sum: int = 96
) -> dict[str, Any] | None:
    """Paired exact McNemar test on seed 42 (or 0 for base) over prompts with sum in [min_sum, max_sum]."""
    ra, rb = ctx.run(model, cid_a), ctx.run(model, cid_b)
    if not (ra and rb):
        return None
    fname = "cot_predictions.npz" if is_cot else "predictions.npz"
    pa, pb = Path(ra["_run_dir"]) / fname, Path(rb["_run_dir"]) / fname
    if not (pa.is_file() and pb.is_file()):
        return None
    da, db = np.load(pa), np.load(pb)
    ma = (da["sum"] >= min_sum) & (da["sum"] <= max_sum)
    mb = (db["sum"] >= min_sum) & (db["sum"] <= max_sum)
    ha = (da["predictions"][ma] == da["answers"][ma]).astype(bool)
    hb = (db["predictions"][mb] == db["answers"][mb]).astype(bool)
    if len(ha) != len(hb) or len(ha) == 0:
        return None
    return evaluate.paired_mcnemar_test(ha, hb)


def _macro(name: str, value: str) -> str:
    """Return a TeX \\newcommand line after verifying `name` is strictly alphabetic."""
    if not re.fullmatch(r"[A-Za-z]+", name):
        raise ValueError(f"Invalid LaTeX macro name (must be letters only): {name}")
    return f"\\newcommand{{\\{name}}}{{{value}}}"


def write_paper_macros(ctx: Ctx, out_tex: Path = REPORTS_DIR / "paper_generated_macros.tex") -> Path:
    """Emit `paper_generated_macros.tex` containing every empirical number cited in the paper."""
    lines = [
        "% AUTO-GENERATED by src/rl_neural_geometry/paper_artifacts.py from results/.",
        "% Do NOT hand-edit; run `uv run --no-sync python scripts/build_reports.py`.",
        "",
    ]
    emitted: set[str] = set()

    def add(name: str, val: str) -> None:
        if name not in emitted:
            lines.append(_macro(name, val))
            emitted.add(name)

    # Global dataset and count macros
    train_rows, _ = data.training_grid()
    eval_rows, _ = data.evaluation_grid()
    add("NumTrainPrompts", f"{len(train_rows):,}")
    add("NumEvalPrompts", f"{len(eval_rows):,}")
    add("NumOodPrompts", f"{sum(r['sum'] >= 25 for r in eval_rows):,}")
    add("NumLockedOodPrompts", f"{sum(r['sum'] >= 37 for r in eval_rows):,}")
    add("NumFarOodPrompts", f"{sum(r['sum'] >= 49 for r in eval_rows):,}")
    add("NumTotalEvaluatedRuns", str(len(ctx.runs)))
    add("NumUniqueConfigs", str(sum(len(v) for v in ctx.boards.values())))
    add("NumModelsEvaluated", str(len(ctx.models)))

    # Per-model, per-config macros
    for m in ctx.models:
        mp = MODEL_PREFIX.get(short(m))
        if not mp:
            continue
        for row in ctx.boards[m]:
            cp = CONFIG_PREFIX.get(row["config_id"])
            if not cp:
                continue
            pfx = f"{mp}{cp}"
            n_seeds = int(row["n_seeds"])
            add(f"{pfx}Seeds", str(n_seeds))
            add(f"{pfx}InRange", _fmt_pct(row["acc_2_24"]["mean"]))
            add(f"{pfx}InRangeSd", _fmt_pct_sd(row["acc_2_24"], n_seeds))
            add(f"{pfx}NearOOD", _fmt_pct(row["acc_25_48"]["mean"]))
            add(f"{pfx}NearOODSd", _fmt_pct_sd(row["acc_25_48"], n_seeds))
            add(f"{pfx}FarOOD", _fmt_pct(row["acc_49_96"]["mean"]))
            add(f"{pfx}FarOODSd", _fmt_pct_sd(row["acc_49_96"], n_seeds))
            add(f"{pfx}OOD", _fmt_pct(row["acc_25_96"]["mean"]))
            add(f"{pfx}OODSd", _fmt_pct_sd(row["acc_25_96"], n_seeds))
            add(f"{pfx}LockedOOD", _fmt_pct(row["acc_37_96"]["mean"]))
            add(f"{pfx}LockedOODSd", _fmt_pct_sd(row["acc_37_96"], n_seeds))
            add(f"{pfx}All", _fmt_pct(row["acc_2_96"]["mean"]))
            add(f"{pfx}AllSd", _fmt_pct_sd(row["acc_2_96"], n_seeds))
            base_ref = ctx.row(m, row["base_ref"]) if row.get("base_ref") else None
            if base_ref is not None:
                add(f"{pfx}MeanDelta", _fmt_pp(row["acc_25_96"]["mean"] - base_ref["acc_25_96"]["mean"]))
                add(f"{pfx}FarMeanDelta", _fmt_pp(row["acc_49_96"]["mean"] - base_ref["acc_49_96"]["mean"]))
            add(f"{pfx}PPL", _fmt_f2(row["ppl_mean"]))
            add(f"{pfx}FmtRate", _fmt_pct(row["cot_format_rate"]))
            add(f"{pfx}SumPten", _fmt_f3(_mean_geom_plane(ctx, m, row["config_id"], "sum__p10", "25-96")))
            add(f"{pfx}SumPtwo", _fmt_f3(_mean_geom_plane(ctx, m, row["config_id"], "sum__p2", "25-96")))
            add(f"{pfx}ImPtwelve", _fmt_f3(_mean_geom_plane(ctx, m, row["config_id"], "input-month__p12", "25-96")))
            add(f"{pfx}OffPten", _fmt_f3(_mean_geom_plane(ctx, m, row["config_id"], "offset__p10", "25-96")))
            ci = row.get("pooled_ood_ci")
            if ci:
                add(f"{pfx}OODCi", f"[{100.0*ci['ci_low']:.1f}\\%, {100.0*ci['ci_high']:.1f}\\%]")
            mc = row.get("mcnemar_vs_base")
            if mc:
                d_val = row.get("mean_delta_25_96")
                add(f"{pfx}Delta", _fmt_pp(d_val if d_val is not None else mc["delta"]))
                add(f"{pfx}Pval", _fmt_p_tex(mc["p_value"]))
                add(f"{pfx}Pholm", _fmt_p_tex(mc.get("p_holm")))
                add(f"{pfx}CohenH", f"{mc['cohen_h']:.3f}")
            dci = row.get("delta_vs_base_ci")
            if dci:
                add(f"{pfx}DeltaCi", f"\\ensuremath{{[{100.0*dci['ci_low']:+.1f}, {100.0*dci['ci_high']:+.1f}]}}~pp")

    # Key head-to-head paired tests (Llama B2 vs controls, vs Task CE on 49-96 & 37-96; Qwen3-4B vs controls)
    llama = "meta-llama/Llama-3.1-8B"
    qwen4 = "Qwen/Qwen3-4B"
    comparisons = [
        ("LlamaEsGtwoVsShuf", llama, "rl_es_geom_g2", "ctl_b2_shuffled_g2", False, 25, 96),
        ("LlamaEsGtwoVsRandPlanes", llama, "rl_es_geom_g2", "ctl_b2_randomplanes_g2", False, 25, 96),
        ("LlamaEsGtwoVsSpanPlanes", llama, "rl_es_geom_g2", "ctl_b2_spanplanes_g2", False, 25, 96),
        ("LlamaEsGtwoVsRandReward", llama, "rl_es_geom_g2", "ctl_b2_random_reward", False, 25, 96),
        ("LlamaProcGtwoVsShuf", llama, "rl_es_procrustes_r2_g2", "ctl_b2_shuffled_g2", False, 25, 96),
        ("LlamaProcGtwoVsRandPlanes", llama, "rl_es_procrustes_r2_g2", "ctl_b2_randomplanes_g2", False, 25, 96),
        ("LlamaProcGtwoVsSpanPlanes", llama, "rl_es_procrustes_r2_g2", "ctl_b2_spanplanes_g2", False, 25, 96),
        ("LlamaProcGtwoVsRandReward", llama, "rl_es_procrustes_r2_g2", "ctl_b2_random_reward", False, 25, 96),
        ("LlamaEsGtwoVsCeOneFar", llama, "rl_es_geom_g2", "baseline_task_ce_r1", False, 49, 96),
        ("LlamaEsGtwoVsCeEightFar", llama, "rl_es_geom_g2", "baseline_task_ce_r8", False, 49, 96),
        ("LlamaEsGtwoVsCeOneLocked", llama, "rl_es_geom_g2", "baseline_task_ce_r1", False, 37, 96),
        ("LlamaEsGtwoVsCeEightLocked", llama, "rl_es_geom_g2", "baseline_task_ce_r8", False, 37, 96),
        ("LlamaProcGtwoVsCeOneFar", llama, "rl_es_procrustes_r2_g2", "baseline_task_ce_r1", False, 49, 96),
        ("LlamaOracleGtwoVsGone", llama, "oracle_diff_geom_g2", "oracle_diff_geom_g1", False, 25, 96),
        ("LlamaEsGtwoVsNoSpread", llama, "rl_es_geom_g2", "abl_b2_no_spread_g2", False, 25, 96),
        ("LlamaEsGtwoVsDynFrame", llama, "rl_es_geom_g2", "abl_b2_dynamic_frame_g2", False, 25, 96),
        ("QwenFourRlfrGoneVsFmt", qwen4, "rlfr_token_cispo_g1", "ctl_a_format_only", True, 25, 96),
        ("QwenFourRlfrGoneVsShuf", qwen4, "rlfr_token_cispo_g1", "ctl_a_shuffled", True, 25, 96),
        ("QwenFourRlfrGoneVsShufInRange", qwen4, "rlfr_token_cispo_g1", "ctl_a_shuffled", True, 2, 24),
        ("QwenFourRlfrGoneVsShufNear", qwen4, "rlfr_token_cispo_g1", "ctl_a_shuffled", True, 25, 48),
        ("QwenFourRlfrGonetwoVsLive", qwen4, "rlfr_token_cispo_g12", "abl_a_live_student_probe", True, 25, 96),
    ]
    for name, m, ca, cb, is_cot, lo, hi in comparisons:
        t = _paired_test_band(ctx, m, ca, cb, is_cot=is_cot, min_sum=lo, max_sum=hi)
        if t:
            add(f"{name}Delta", _fmt_pp(t["delta"]))
            add(f"{name}Pval", _fmt_p_tex(t["p_value"]))
            add(f"{name}CohenH", f"{t['cohen_h']:.3f}")
        else:
            add(f"{name}Delta", "--")
            add(f"{name}Pval", "--")
            add(f"{name}CohenH", "--")

    # Oracle gain recovery fractions for Llama rl_es_geom_g2 and rl_es_procrustes_r2_g2 (3-seed means)
    r_es = ctx.row(llama, "rl_es_geom_g2")
    r_pr = ctx.row(llama, "rl_es_procrustes_r2_g2")
    r_or = ctx.row(llama, "oracle_diff_geom_g2")
    r_bs = ctx.row(llama, "base_direct")
    if r_es and r_or and r_bs:
        d_es_25 = r_es["acc_25_96"]["mean"] - r_bs["acc_25_96"]["mean"]
        d_or_25 = r_or["acc_25_96"]["mean"] - r_bs["acc_25_96"]["mean"]
        d_es_49 = r_es["acc_49_96"]["mean"] - r_bs["acc_49_96"]["mean"]
        d_or_49 = r_or["acc_49_96"]["mean"] - r_bs["acc_49_96"]["mean"]
        add("LlamaEsOracleRecOOD", _fmt_pct(d_es_25 / d_or_25 if abs(d_or_25) > 1e-9 else None))
        add("LlamaEsOracleRecFarOOD", _fmt_pct(d_es_49 / d_or_49 if abs(d_or_49) > 1e-9 else None))
    if r_pr and r_or and r_bs:
        d_pr_25 = r_pr["acc_25_96"]["mean"] - r_bs["acc_25_96"]["mean"]
        d_or_25 = r_or["acc_25_96"]["mean"] - r_bs["acc_25_96"]["mean"]
        d_pr_49 = r_pr["acc_49_96"]["mean"] - r_bs["acc_49_96"]["mean"]
        d_or_49 = r_or["acc_49_96"]["mean"] - r_bs["acc_49_96"]["mean"]
        add("LlamaProcOracleRecOOD", _fmt_pct(d_pr_25 / d_or_25 if abs(d_or_25) > 1e-9 else None))
        add("LlamaProcOracleRecFarOOD", _fmt_pct(d_pr_49 / d_or_49 if abs(d_or_49) > 1e-9 else None))

    # Mean OOD operand radial expansion ratio (r_meas / base_r0) across the 8 G2 operand planes
    g2_op_planes = (
        "input-month__p2", "input-month__p5", "input-month__p10", "input-month__p20",
        "offset__p2", "offset__p5", "offset__p10", "offset__p20",
    )
    for cid, mname in (
        ("base_direct", "LlamaBaseDirectRadRatio"),
        ("sweep_b2_alpha_1p0_g2", "LlamaSweepAlphaOneRadRatio"),
        ("rl_es_geom_g2", "LlamaEsGtwoRadRatio"),
        ("rl_es_procrustes_r2_g2", "LlamaEsProcGtwoRadRatio"),
        ("oracle_diff_geom_g2", "LlamaOracleGtwoRadRatio"),
        ("abl_b2_no_spread_g2", "LlamaAblNoSpreadRadRatio"),
        ("abl_b2_dynamic_frame_g2", "LlamaAblDynFrameRadRatio"),
    ):
        run_obj = ctx.run(llama, cid)
        if not run_obj:
            continue
        gp = Path(run_obj["_run_dir"]) / "geometry.json"
        if not gp.is_file():
            continue
        c2d = json.loads(gp.read_text(encoding="utf-8")).get("direct", {}).get("centroids_2d", {})
        ratios = []
        for pk in g2_op_planes:
            rec = c2d.get(pk)
            if not rec:
                continue
            pts = np.asarray(rec["centroids"], dtype=float)
            r_meas = float(np.sqrt(np.mean(np.sum((pts - pts.mean(0, keepdims=True)) ** 2, axis=1))))
            ratios.append(r_meas / float(rec["base_radius"]))
        if ratios:
            add(mname, f"\\ensuremath{{{float(np.mean(ratios)):.3f}\\times}}")

    # Spread ratio at final step for H4 no-spread ablation
    abl_ns = ctx.run(llama, "abl_b2_no_spread_g2")
    if abl_ns and abl_ns.get("history"):
        sr_val = abl_ns["history"][-1].get("mean_spread_ratio")
        if sr_val is not None and not math.isnan(float(sr_val)):
            add("LlamaAblNoSpreadRatio", f"{float(sr_val):.3f}")

    # Individual seed callout macros (eliminates every last hand-typed experimental number in paper.tex)
    def _seed_band(model_n: str, cid: str, seed: int, band: str) -> float | None:
        for r in ctx.runs:
            if r["config"]["model_name"] == model_n and r["config_id"] == cid and int(r["seed"]) == seed:
                return float(r["bands"][band]["accuracy"])
        return None

    add("LlamaProcGtwoSeedFortyThreeOOD", _fmt_pct(_seed_band(llama, "rl_es_procrustes_r2_g2", 43, "25-96")))
    add("LlamaOracleGtwoSeedFortyThreeOOD", _fmt_pct(_seed_band(llama, "oracle_diff_geom_g2", 43, "25-96")))
    add("LlamaCeOneSeedFortyFourFarOOD", _fmt_pct(_seed_band(llama, "baseline_task_ce_r1", 44, "49-96")))
    q4_shuf_seeds = [_seed_band(qwen4, "ctl_a_shuffled", s, "25-96") for s in (42, 43, 44)]
    if all(v is not None for v in q4_shuf_seeds):
        add("QwenFourCtlShufASeedListOOD", " / ".join(_fmt_pct(v) for v in q4_shuf_seeds))
    else:
        add("QwenFourCtlShufASeedListOOD", "--")

    # Emergent unsupervised sum__p10 R^2 vs far-OOD accuracy correlation across all non-sweep Llama runs
    if ctx.boards.get(llama):
        xs_r2, ys_far, ys_ood = [], [], []
        for r in ctx.boards[llama]:
            if r["family"] == "sweeps":
                continue
            val = _mean_geom_plane(ctx, llama, r["config_id"], "sum__p10", "25-96")
            if val is not None:
                xs_r2.append(val)
                ys_far.append(r["acc_49_96"]["mean"])
                ys_ood.append(r["acc_25_96"]["mean"])
        if len(xs_r2) >= 4:
            from scipy import stats
            pr, pp_val = stats.pearsonr(xs_r2, ys_far)
            sr, sp_val = stats.spearmanr(xs_r2, ys_far)
            add("LlamaSumRingCorrN", str(len(xs_r2)))
            add("LlamaSumRingPearsonR", f"{pr:.3f}")
            add("LlamaSumRingPearsonP", _fmt_p_tex(float(pp_val)))
            add("LlamaSumRingSpearmanRho", f"{sr:.3f}")
            add("LlamaSumRingSpearmanP", _fmt_p_tex(float(sp_val)))

    # Causal patching macros (H6) when patching_L*.json exists
    for pf in sorted(ctx.results_root.rglob("patching_L*.json")):
        pj = json.loads(pf.read_text(encoding="utf-8"))
        cid = pj.get("config_id", pf.parent.parent.name)
        cp = CONFIG_PREFIX.get(cid)
        if not cp:
            continue
        pfx = f"Patch{cp}"
        conds = pj.get("conditions", {})
        rec = pj.get("recovery_25_96", {})
        add(f"{pfx}SupAcc", _fmt_pct(conds.get("base_from_donor_planes", {}).get("25-96")))
        add(f"{pfx}SupRec", _fmt_pct(rec.get("base_from_donor_planes")))
        add(f"{pfx}SumAcc", _fmt_pct(conds.get("base_from_donor_sum_planes", {}).get("25-96")))
        add(f"{pfx}SumRec", _fmt_pct(rec.get("base_from_donor_sum_planes")))
        add(f"{pfx}DiffSixteenAcc", _fmt_pct(conds.get("base_from_donor_diff_k16", {}).get("25-96")))
        add(f"{pfx}DiffSixteenRec", _fmt_pct(rec.get("base_from_donor_diff_k16")))
        add(f"{pfx}FullAcc", _fmt_pct(conds.get("base_from_donor_full_state", {}).get("25-96")))
        add(f"{pfx}FullRec", _fmt_pct(rec.get("base_from_donor_full_state")))
        add(f"{pfx}SynSumAcc", _fmt_pct(conds.get("synthetic_mean_sum_in_diff_k16", {}).get("25-96")))
        add(f"{pfx}SynOffAcc", _fmt_pct(conds.get("synthetic_mean_offset_in_diff_k16", {}).get("25-96")))
        add(f"{pfx}SynImAcc", _fmt_pct(conds.get("synthetic_mean_input_month_in_diff_k16", {}).get("25-96")))
        add(f"{pfx}AblateAcc", _fmt_pct(conds.get("donor_ablate_planes_to_base", {}).get("25-96")))
        rands = [conds[k]["25-96"] for k in ("base_from_donor_random_s101", "base_from_donor_random_s102", "base_from_donor_random_s103") if k in conds]
        if rands:
            add(f"{pfx}RandAcc", _fmt_pct(float(np.mean(rands))))

    out_tex.parent.mkdir(parents=True, exist_ok=True)
    out_tex.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_tex


def _latex_model_table(ctx: Ctx, model: str, include_families: tuple[str, ...] | None = None, is_cot_table: bool = False) -> str:
    """Build a booktabs table body for `model` directly from `ctx.boards[model]`."""
    rows = ctx.boards.get(model, [])
    if include_families is not None:
        rows = [r for r in rows if r["family"] in include_families]
    out = []
    for r in rows:
        cid = r["config_id"]
        n_seeds = int(r["n_seeds"])
        lab = r"\textbf{Yes}" if r["uses_output_labels"] else "No"
        mc = r.get("mcnemar_vs_base")
        p_str = _fmt_p_tex(mc.get("p_holm")) if mc else "--"
        d_val = r.get("mean_delta_25_96")
        delta_str = _fmt_pp(d_val if d_val is not None else mc["delta"]) if mc else "ref."
        if is_cot_table:
            extra_col = _fmt_pct(r["cot_format_rate"])
        else:
            extra_col = _fmt_f3(_mean_geom_plane(ctx, model, cid, "sum__p10", "25-96"))
        ood_cell = f"\\textbf{{{_fmt_pct_sd(r['acc_25_96'], n_seeds)}}}"
        out.append(
            f"\\texttt{{{_tex_escape(cid)}}} & {lab} & {n_seeds} & "
            f"{_fmt_pct_sd(r['acc_2_24'], n_seeds)} & {_fmt_pct_sd(r['acc_25_48'], n_seeds)} & "
            f"{_fmt_pct_sd(r['acc_49_96'], n_seeds)} & {ood_cell} & "
            f"{_fmt_pct_sd(r['acc_37_96'], n_seeds)} & {delta_str} & {p_str} & "
            f"{extra_col} & {_fmt_f2(r['ppl_mean'])} \\\\"
        )
    return "\n".join(out)


def write_paper_tables(ctx: Ctx, out_tex: Path = REPORTS_DIR / "paper_generated_tables.tex") -> Path:
    """Emit `paper_generated_tables.tex` with complete NeurIPS booktabs tables."""
    parts = [
        "% AUTO-GENERATED by src/rl_neural_geometry/paper_artifacts.py from results/.",
        "% Do NOT hand-edit; run `uv run --no-sync python scripts/build_reports.py`.",
        "",
    ]

    # Table 1: Zero-training 7-model screening
    scr_path = ctx.results_root / "screening" / "model_screening.json"
    scr_rows = []
    if scr_path.is_file():
        scr = json.loads(scr_path.read_text(encoding="utf-8"))
        order = [
            "Qwen/Qwen3.5-0.8B",
            "Qwen/Qwen3-1.7B",
            "Qwen/Qwen3.5-2B",
            "Qwen/Qwen3-4B",
            "Qwen/Qwen2.5-7B-Instruct",
            "Qwen/Qwen3-8B",
            "meta-llama/Llama-3.1-8B",
        ]
        for m in order:
            if m not in scr["models"]:
                continue
            d = scr["models"][m]
            rt = d.get("runtime", {})
            q_str = "4-bit NF4" if rt.get("quantized_4bit") else "bf16"
            nl = rt.get("num_layers", "?")
            prof = d.get("layer_circle_profile") or []
            peak = max(prof, key=lambda x: x.get("months_task_ring_r2", -1.0)) if prof else None
            peak_str = f"L{peak['layer']} ({peak['months_task_ring_r2']:.3f})" if peak else "--"
            cot_25 = d.get("cot_bands", {}).get("25-96", {}).get("accuracy") if d.get("cot_bands") else None
            scr_rows.append(
                f"\\texttt{{{_tex_escape(short(m))}}} & {q_str} & {nl} & {d.get('vram_allocated_gb', 0.0):.2f} & "
                f"{_fmt_pct(d['direct_bands']['2-24']['accuracy'])} & {_fmt_pct(d['direct_bands']['25-96']['accuracy'])} & "
                f"{_fmt_pct(cot_25)} & {peak_str} & {_fmt_f2((d.get('perplexity') or {}).get('perplexity'))} \\\\"
            )
    parts.append(
        "\\newcommand{\\TableScreeningRows}{%\n" + "\n".join(scr_rows) + "\n}\n"
    )

    # Tables 2-4: Per-model main tables
    llama_main = _latex_model_table(
        ctx, "meta-llama/Llama-3.1-8B",
        include_families=("base", "main_b1", "main_b2", "controls", "baselines", "ablations"),
        is_cot_table=False,
    )
    parts.append("\\newcommand{\\TableLlamaMainRows}{%\n" + llama_main + "\n}\n")

    llama_sweeps = _latex_model_table(
        ctx, "meta-llama/Llama-3.1-8B", include_families=("sweeps",), is_cot_table=False
    )
    parts.append("\\newcommand{\\TableLlamaSweepRows}{%\n" + (llama_sweeps or "\\multicolumn{12}{c}{Sweeps pending.} \\\\") + "\n}\n")

    qwen4_rows = _latex_model_table(ctx, "Qwen/Qwen3-4B", is_cot_table=True)
    parts.append("\\newcommand{\\TableQwenFourRows}{%\n" + qwen4_rows + "\n}\n")

    qwen2_rows = _latex_model_table(ctx, "Qwen/Qwen3.5-2B", is_cot_table=False)
    parts.append("\\newcommand{\\TableQwenTwoRows}{%\n" + qwen2_rows + "\n}\n")

    # Table 5: Causal subspace patching (H6)
    patch_rows = []
    for pf in sorted(ctx.results_root.rglob("patching_L*.json")):
        pj = json.loads(pf.read_text(encoding="utf-8"))
        cid = pj.get("config_id", pf.parent.parent.name)
        c = pj["conditions"]
        rands = [c[k]["25-96"] for k in ("base_from_donor_random_s101", "base_from_donor_random_s102", "base_from_donor_random_s103") if k in c]
        rand_mean = float(np.mean(rands)) if rands else None
        patch_rows.append(
            f"\\texttt{{{_tex_escape(cid)}}} & "
            f"{_fmt_pct(pj['base']['25-96'])} & {_fmt_pct(pj['donor']['25-96'])} & "
            f"{_fmt_pct(c.get('base_from_donor_planes', {}).get('25-96'))} ({_fmt_pct(pj.get('recovery_25_96', {}).get('base_from_donor_planes'), 0)}) & "
            f"{_fmt_pct(c.get('base_from_donor_sum_planes', {}).get('25-96'))} & "
            f"{_fmt_pct(rand_mean)} & "
            f"{_fmt_pct(c.get('base_from_donor_diff_k16', {}).get('25-96'))} ({_fmt_pct(pj.get('recovery_25_96', {}).get('base_from_donor_diff_k16'), 0)}) & "
            f"{_fmt_pct(c.get('synthetic_mean_sum_in_diff_k16', {}).get('25-96'))} & "
            f"{_fmt_pct(c.get('donor_ablate_planes_to_base', {}).get('25-96'))} \\\\"
        )
    parts.append(
        "\\newcommand{\\TableCausalPatchingRows}{%\n"
        + ("\n".join(patch_rows) if patch_rows else "\\multicolumn{9}{c}{Causal patching pending.} \\\\")
        + "\n}\n"
    )

    # Table 6: Concrete Direct Output Examples (Llama-3.1-8B, deterministic RNG seed 0)
    ex_rows_tex = []
    llama = "meta-llama/Llama-3.1-8B"
    ex_cids = [c for c in ("base_direct", "rl_es_geom_g2", "rl_es_procrustes_r2_g2", "ctl_b2_shuffled_g2", "baseline_task_ce_r1", "oracle_diff_geom_g2") if ctx.run(llama, c)]
    if ex_cids:
        grid, _ = data.evaluation_grid(96)
        preds_map: dict[str, np.ndarray] = {}
        for cid in ex_cids:
            run = ctx.run(llama, cid)
            npz = np.load(Path(run["_run_dir"]) / "predictions.npz")
            check_alignment(grid, npz["sum"], npz["answers"])
            preds_map[cid] = npz["predictions"]
        # Fixed non-cherry-picked indices spanning near-OOD and far-OOD (rng seed 0)
        ood_idx = [i for i, r in enumerate(grid) if r["sum"] >= 49]
        rng = np.random.default_rng(0)
        chosen = sorted(rng.choice(ood_idx, size=min(8, len(ood_idx)), replace=False).tolist())
        for idx in chosen:
            row = grid[idx]
            gt = row["answer_month"]
            cells = []
            for cid in ex_cids:
                pm = data.MONTHS[int(preds_map[cid][idx])]
                mark = r"\ensuremath{\checkmark}" if pm == gt else r"\ensuremath{\times}"
                cells.append(f"{pm[:3]} ({mark})")
            ex_rows_tex.append(
                f"{row['offset']} after {row['input_month'][:3]} & {row['sum']} & \\textbf{{{gt[:3]}}} & " + " & ".join(cells) + " \\\\"
            )
    parts.append("\\newcommand{\\TableLlamaExamplesRows}{%\n" + "\n".join(ex_rows_tex) + "\n}\n")

    out_tex.parent.mkdir(parents=True, exist_ok=True)
    out_tex.write_text("\n".join(parts) + "\n", encoding="utf-8")
    return out_tex


def build_paper_figures(ctx: Ctx, out_dir: Path = RESULTS_DIR / "figures" / "paper") -> list[Path]:
    """Generate dedicated high-DPI paper figures (double dissociation, emergent sum rings, patching, sweeps)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    llama = "meta-llama/Llama-3.1-8B"
    qwen4 = "Qwen/Qwen3-4B"

    # 1. Paradigm Double Dissociation: Track A (Qwen3-4B CoT) vs Track B2 (Llama-3.1-8B Direct)
    if ctx.boards.get(llama) and ctx.boards.get(qwen4):
        fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(12.2, 4.6), sharey=False)
        specs_a = [
            ("base_cot", "Base CoT", "#7f7f7f"),
            ("ctl_a_format_only", "Format-Only Ctl", "#a0a0a0"),
            ("ctl_a_shuffled", "Shuffled-Angle Ctl", "#d73a49"),
            ("abl_a_live_student_probe", "Live Student Probe", "#e69f00"),
            ("rlfr_token_cispo_g12", "RLFR-Base (G1+G2)", "#56b4e9"),
            ("rlfr_token_cispo_g1", "RLFR-Base (G1)", "#0072b2"),
            ("baseline_rlvr_cot", "RLVR (Labels†)", "#cc79a7"),
        ]
        specs_b = [
            ("base_direct", "Base Direct", "#7f7f7f"),
            ("ctl_b2_shuffled_g2", "Shuffled-Angle Ctl", "#d73a49"),
            ("ctl_b2_randomplanes_g2", "Random-Planes Ctl", "#999999"),
            ("ctl_b2_spanplanes_g2", "Span-Scrambled Ctl", "#b0b0b0"),
            ("ctl_b2_random_reward", "Random-Reward Ctl", "#c0c0c0"),
            ("rl_es_procrustes_r2_g2", "ES Procrustes R² (G2)", "#56b4e9"),
            ("rl_es_geom_g2", "ES −L_geom (G2)", "#009e73"),
            ("baseline_task_ce_r1", "Task CE r=1 (Labels†)", "#d55e00"),
            ("oracle_diff_geom_g2", "Diff Oracle (G2)", "#cc79a7"),
        ]
        for ax, m, specs, title in (
            (ax_a, qwen4, specs_a, "Track A: Token-Space CoT RLFR (Qwen3-4B)\nShuffled Control Spurious Gain vs. In-Range Drop"),
            (ax_b, llama, specs_b, "Track B2: Parameter-Space Direct ES (Llama-3.1-8B)\nAll Controls Collapse; Label-Free ES Beats CE on Far-OOD"),
        ):
            items = [(cid, lbl, col, ctx.row(m, cid)) for cid, lbl, col in specs if ctx.row(m, cid) is not None]
            x = np.arange(len(items))
            w = 0.27
            v24 = [100.0 * r["acc_2_24"]["mean"] for _, _, _, r in items]
            v25 = [100.0 * r["acc_25_96"]["mean"] for _, _, _, r in items]
            v49 = [100.0 * r["acc_49_96"]["mean"] for _, _, _, r in items]
            ax.bar(x - w, v24, width=w, label="In-Range (2–24)", color="#a6cee3", edgecolor="#222", lw=0.6)
            ax.bar(x, v25, width=w, label="Primary OOD (25–96)", color="#1f78b4", edgecolor="#222", lw=0.6)
            ax.bar(x + w, v49, width=w, label="Far-OOD (49–96)", color="#33a02c", edgecolor="#222", lw=0.6)
            ax.axhline(100.0 / 12.0, color="#d73a49", ls="--", lw=1.0, alpha=0.75, label="Chance (8.3%)")
            ax.set_xticks(x)
            ax.set_xticklabels([lbl for _, lbl, _, _ in items], rotation=28, ha="right", fontsize=8.3)
            ax.set_ylabel("Accuracy (%)")
            ax.set_ylim(0, 108)
            ax.set_title(title, fontsize=10, fontweight="bold")
            viz._style_ax(ax)
        ax_a.legend(loc="upper left", fontsize=7.8, frameon=True)
        fig.tight_layout()
        p1 = out_dir / "double_dissociation.png"
        fig.savefig(p1, dpi=200, bbox_inches="tight")
        plt.close(fig)
        written.append(p1)

    # 2. Emergent Unsupervised Sum-Ring Amplification vs Far-OOD Accuracy (Llama-3.1-8B)
    if ctx.boards.get(llama):
        from scipy import stats
        from matplotlib.lines import Line2D

        fig, ax = plt.subplots(figsize=(8.6, 5.6))
        pts = []
        for r in ctx.boards[llama]:
            if r["family"] == "sweeps":
                continue
            r2_s10 = _mean_geom_plane(ctx, llama, r["config_id"], "sum__p10", "25-96")
            if r2_s10 is None:
                continue
            pts.append((r["config_id"], r["family"], r["uses_output_labels"], r2_s10, 100.0 * r["acc_49_96"]["mean"], 100.0 * r["acc_25_96"]["mean"]))
        fam_colors = {"base": "#666666", "main_b1": "#0072B2", "main_b2": "#009E73", "controls": "#d73a49", "baselines": "#CC79A7", "ablations": "#E69F00"}
        # Hand-tuned text offsets per config_id to prevent any overlapping point labels on the scatter plot
        offsets = {
            "base_direct": (-68, 4),
            "baseline_task_ce_r1": (-108, 8),
            "baseline_task_ce_r8": (-45, -14),
            "oracle_diff_geom_g1": (7, 5),
            "oracle_diff_geom_g12": (7, 2),
            "oracle_diff_geom_g2": (-105, -2),
            "rl_es_geom_g2": (-86, -8),
            "rl_es_geom_g12": (7, 4),
            "rl_es_procrustes_r2_g2": (8, 5),
            "rl_es_procrustes_r2": (7, -8),
            "abl_b2_no_spread_g2": (-118, 5),
            "abl_b2_dynamic_frame_g2": (8, -9),
            "abl_answer_circle_b2": (7, 3),
            "rl_latent_grpo_g2": (7, -2),
            "rl_latent_grpo_g1": (7, -11),
            "rl_latent_grpo_g12": (7, -11),
            "ctl_b2_randomplanes_g2": (-118, 4),
            "ctl_b2_spanplanes_g2": (-110, -11),
            "ctl_b2_shuffled_g2": (8, 4),
            "ctl_b2_random_reward": (-112, -12),
        }
        for cid, fam, uses_lab, x_r2, y_49, _ in pts:
            col = "#D55E00" if uses_lab else fam_colors.get(fam, "#333333")
            mk = "s" if uses_lab else ("X" if fam == "controls" else "o")
            ax.scatter([x_r2], [y_49], s=92, color=col, marker=mk, edgecolors="#111", lw=0.85, zorder=4)
            dx, dy = offsets.get(cid, (6, 3))
            ax.annotate(cid, (x_r2, y_49), xytext=(dx, dy), textcoords="offset points", fontsize=7.6, color="#222")
        if len(pts) >= 4:
            xs_v = np.array([p[3] for p in pts])
            ys_v = np.array([p[4] for p in pts])
            pr, pp_v = stats.pearsonr(xs_v, ys_v)
            sr, sp_v = stats.spearmanr(xs_v, ys_v)
            ax.text(
                0.03, 0.96,
                f"Across all {len(pts)} Llama-3.1-8B runs:\nPearson r = {pr:.3f} (p = {pp_v:.1e})\nSpearman ρ = {sr:.3f} (p = {sp_v:.1e})",
                transform=ax.transAxes, va="top", ha="left", fontsize=8.5,
                bbox=dict(boxstyle="round,pad=0.35", fc="#f8f9fa", ec="#999", alpha=0.95),
            )
        ax.axhline(100.0 / 12.0, color="#d73a49", ls="--", lw=1.0, alpha=0.6)
        handles = [
            Line2D([], [], marker="o", ls="", color="#009E73", ms=8, markeredgecolor="#111", label="Track B2 ES RL (label-free)"),
            Line2D([], [], marker="o", ls="", color="#CC79A7", ms=8, markeredgecolor="#111", label="Diff Oracle (label-free)"),
            Line2D([], [], marker="o", ls="", color="#0072B2", ms=8, markeredgecolor="#111", label="Track B1 Latent GRPO (label-free)"),
            Line2D([], [], marker="o", ls="", color="#E69F00", ms=8, markeredgecolor="#111", label="Ablations (label-free)"),
            Line2D([], [], marker="s", ls="", color="#D55E00", ms=8, markeredgecolor="#111", label="Task CE / Ans-Circle (labels†)"),
            Line2D([], [], marker="X", ls="", color="#d73a49", ms=8, markeredgecolor="#111", label="Negative Controls"),
            Line2D([], [], marker="o", ls="", color="#666666", ms=8, markeredgecolor="#111", label="Untrained Base"),
            Line2D([], [], ls="--", color="#d73a49", lw=1.0, label="Chance (8.3%)"),
        ]
        ax.legend(handles=handles, loc="lower right", fontsize=7.8, frameon=True)
        ax.set_xlim(-0.04, 1.03)
        ax.set_xlabel("Emergent Unsupervised Sum-Mod-10 Ring R² on Held-Out Sums 25–96 (Never in Reward)", fontsize=9.5)
        ax.set_ylabel("Far-OOD Accuracy on Sums 49–96 (%)", fontsize=9.5)
        ax.set_title("Llama-3.1-8B: Emergent Unsupervised Sum Geometry Strongly Predicts Far-OOD Accuracy", fontsize=10.5, fontweight="bold")
        viz._style_ax(ax)
        fig.tight_layout()
        p2 = out_dir / "emergent_sum_rings.png"
        fig.savefig(p2, dpi=200, bbox_inches="tight")
        plt.close(fig)
        written.append(p2)

    # 3. Causal Subspace Activation Patching (H6) when patching_L*.json exists
    patch_files = sorted(ctx.results_root.rglob("patching_L*.json"))
    if patch_files:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.8))
        colors = ["#D55E00", "#d73a49", "#CC79A7", "#009E73", "#56B4E9", "#0072B2"]
        ks = [1, 2, 4, 8, 16, 32]
        bar_labels = [
            "base", "sup\nplanes\n(r=16)", "sum\nplanes\n(r=8)", "random\n(r=16)",
            "diff\nk=16", "syn\nsum\n(k=16)", "syn\noffset\n(k=16)", "syn\nmonth\n(k=16)",
            "full\nL18", "donor",
        ]
        # Left panel: top-k SVD recovery curve
        base_line_drawn = False
        for idx, pf in enumerate(patch_files):
            pj = json.loads(pf.read_text(encoding="utf-8"))
            cid = pj.get("config_id", pf.parent.parent.name)
            col = colors[idx % len(colors)]
            if not base_line_drawn:
                ax1.axhline(100.0 * pj["base"]["25-96"], color="#555555", ls="--", lw=1.1, alpha=0.8, label=f"base_direct ({100*pj['base']['25-96']:.1f}%)")
                base_line_drawn = True
            ys = [100.0 * pj["conditions"][f"base_from_donor_diff_k{k}"]["25-96"] for k in ks if f"base_from_donor_diff_k{k}" in pj["conditions"]]
            if ys:
                ax1.plot(ks[: len(ys)], ys, marker="o", lw=2.2, color=col, label=f"{cid} (donor {100*pj['donor']['25-96']:.1f}%)")
            sup_y = pj["conditions"].get("base_from_donor_planes", {}).get("25-96")
            if sup_y is not None:
                ax1.scatter([pj.get("supervised_planes_rank", 16)], [100.0 * sup_y], marker="*", s=165, color=col, edgecolors="#111", zorder=5)
        ax1.set_xscale("log", base=2)
        ax1.set_xticks(ks)
        ax1.set_xticklabels([str(k) for k in ks])
        ax1.set_xlabel("Subspace Rank k (Top-k SVD of Donor − Base at L18)")
        ax1.set_ylabel("Patched Base OOD Accuracy 25–96 (%)")
        ax1.set_title("H6: Top-k SVD Subspace Recovery vs. Supervised Planes (★)", fontsize=10, fontweight="bold")
        ax1.legend(fontsize=7.6, frameon=True, loc="upper left")
        viz._style_ax(ax1)

        # Right panel: condition comparison for primary ES winner (including synthetic offset/month contrasts!)
        primary_pf = next((pf for pf in patch_files if "rl_es_geom_g2" in str(pf)), patch_files[0])
        pj = json.loads(primary_pf.read_text(encoding="utf-8"))
        c = pj["conditions"]
        rands = [c[k]["25-96"] for k in ("base_from_donor_random_s101", "base_from_donor_random_s102", "base_from_donor_random_s103") if k in c]
        vals = [
            100.0 * pj["base"]["25-96"],
            100.0 * c.get("base_from_donor_planes", {}).get("25-96", 0.0),
            100.0 * c.get("base_from_donor_sum_planes", {}).get("25-96", 0.0),
            100.0 * (float(np.mean(rands)) if rands else 0.0),
            100.0 * c.get("base_from_donor_diff_k16", {}).get("25-96", 0.0),
            100.0 * c.get("synthetic_mean_sum_in_diff_k16", {}).get("25-96", 0.0),
            100.0 * c.get("synthetic_mean_offset_in_diff_k16", {}).get("25-96", 0.0),
            100.0 * c.get("synthetic_mean_input_month_in_diff_k16", {}).get("25-96", 0.0),
            100.0 * c.get("base_from_donor_full_state", {}).get("25-96", 0.0),
            100.0 * pj["donor"]["25-96"],
        ]
        bar_cols = ["#7f7f7f", "#E69F00", "#56B4E9", "#bbbbbb", "#009E73", "#0072B2", "#d73a49", "#b2182b", "#CC79A7", "#222222"]
        ax2.bar(np.arange(len(vals)), vals, color=bar_cols, edgecolor="#111", lw=0.7)
        ax2.axhline(100.0 * pj["base"]["25-96"], color="#555555", ls="--", lw=1.0, alpha=0.7)
        for i, v in enumerate(vals):
            ax2.text(i, v + 0.7, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
        ax2.set_xticks(np.arange(len(vals)))
        ax2.set_xticklabels(bar_labels, fontsize=7.6)
        ax2.set_ylabel("OOD Accuracy 25–96 (%)")
        ax2.set_ylim(0, max(vals) + 6)
        ax2.set_title(f"Causal Subspace Breakdown: {pj.get('config_id')} (Sum Carrier Proved)", fontsize=10, fontweight="bold")
        viz._style_ax(ax2)
        fig.tight_layout()
        p3 = out_dir / "causal_patching_h6.png"
        fig.savefig(p3, dpi=200, bbox_inches="tight")
        plt.close(fig)
        written.append(p3)

    # 4. 3-Seed Replication Mean +/- SD + Individual Seed Dots (Llama-3.1-8B & Qwen3-4B)
    llama_3s = [
        ("ctl_b2_shuffled_g2", "Shuffled\nControl"),
        ("rl_es_geom_g2", "ES −L_geom\n(Label-Free)"),
        ("rl_es_procrustes_r2_g2", "ES Procrustes R²\n(Coord-Free)"),
        ("baseline_task_ce_r1", "Task CE r=1\n(Labels†)"),
        ("oracle_diff_geom_g2", "Diff Oracle\n(Upper Bound)"),
    ]
    qwen4_3s = [
        ("ctl_a_format_only", "Format-Only\nControl"),
        ("ctl_a_shuffled", "Shuffled-Angle\nControl"),
        ("rlfr_token_cispo_g1", "RLFR-Base G1\n(Label-Free)"),
        ("baseline_rlvr_cot", "RLVR CoT\n(Labels†)"),
    ]
    has_l3 = all((ctx.row(llama, cid) or {}).get("n_seeds", 0) >= 3 for cid, _ in llama_3s)
    has_q3 = all((ctx.row(qwen4, cid) or {}).get("n_seeds", 0) >= 3 for cid, _ in qwen4_3s)
    if has_l3 and has_q3:
        fig, (ax_l, ax_q) = plt.subplots(1, 2, figsize=(13.2, 4.9))
        # Left: Llama-3.1-8B 3-seed OOD (25-96) and Far-OOD (49-96) with individual seed dots
        xl = np.arange(len(llama_3s))
        w = 0.34
        for offset_x, band, lbl, col in ((-w / 2, "25-96", "Primary OOD (25–96)", "#1f78b4"), (w / 2, "49-96", "Far-OOD (49–96)", "#33a02c")):
            means, sds = [], []
            for idx_c, (cid, _) in enumerate(llama_3s):
                vals = [100.0 * r["bands"][band]["accuracy"] for r in ctx.runs if r["config"]["model_name"] == llama and r["config_id"] == cid]
                means.append(float(np.mean(vals)))
                sds.append(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0)
                jitter = np.linspace(-0.07, 0.07, len(vals))
                ax_l.scatter(idx_c + offset_x + jitter, vals, color="#111", s=26, zorder=5, alpha=0.85)
            ax_l.bar(xl + offset_x, means, yerr=sds, width=w, color=col, edgecolor="#111", lw=0.7, capsize=4, alpha=0.88, label=lbl, zorder=3)
        base_l = ctx.row(llama, "base_direct")
        if base_l:
            ax_l.axhline(100.0 * base_l["acc_25_96"]["mean"], color="#555", ls="--", lw=1.1, label=f"Base 25–96 ({100*base_l['acc_25_96']['mean']:.1f}%)")
            ax_l.axhline(100.0 * base_l["acc_49_96"]["mean"], color="#2b8cbe", ls=":", lw=1.1, label=f"Base 49–96 ({100*base_l['acc_49_96']['mean']:.1f}%)")
        ax_l.axhline(100.0 / 12.0, color="#d73a49", ls="-.", lw=1.0, alpha=0.7, label="Chance (8.3%)")
        ax_l.set_xticks(xl)
        ax_l.set_xticklabels([l for _, l in llama_3s], fontsize=8.4)
        ax_l.set_ylabel("Accuracy (%, 3-Seed Mean ± SD + Individual Seeds)")
        ax_l.set_ylim(0, 62)
        ax_l.set_title("Llama-3.1-8B (Direct Track B2, Seeds 42/43/44)\nLabel-Free ES Beats CE on Far-OOD; Shuffled = Chance", fontsize=9.8, fontweight="bold")
        ax_l.legend(fontsize=7.4, frameon=True, loc="upper left")
        viz._style_ax(ax_l)

        # Right: Qwen3-4B 3-seed In-Range (2-24) and Primary OOD (25-96) with individual seed dots
        xq = np.arange(len(qwen4_3s))
        for offset_x, band, lbl, col in ((-w / 2, "2-24", "In-Range (2–24)", "#a6cee3"), (w / 2, "25-96", "Primary OOD (25–96)", "#e69f00")):
            means, sds = [], []
            for idx_c, (cid, _) in enumerate(qwen4_3s):
                vals = [100.0 * r["bands"][band]["accuracy"] for r in ctx.runs if r["config"]["model_name"] == qwen4 and r["config_id"] == cid]
                means.append(float(np.mean(vals)))
                sds.append(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0)
                jitter = np.linspace(-0.07, 0.07, len(vals))
                ax_q.scatter(idx_c + offset_x + jitter, vals, color="#111", s=26, zorder=5, alpha=0.85)
            ax_q.bar(xq + offset_x, means, yerr=sds, width=w, color=col, edgecolor="#111", lw=0.7, capsize=4, alpha=0.9, label=lbl, zorder=3)
        base_q = ctx.row(qwen4, "base_cot")
        if base_q:
            ax_q.axhline(100.0 * base_q["acc_25_96"]["mean"], color="#555", ls="--", lw=1.1, label=f"Base CoT 25–96 ({100*base_q['acc_25_96']['mean']:.1f}%)")
            ax_q.axhline(100.0 * base_q["acc_2_24"]["mean"], color="#1f78b4", ls=":", lw=1.1, label=f"Base CoT 2–24 ({100*base_q['acc_2_24']['mean']:.1f}%)")
        ax_q.set_xticks(xq)
        ax_q.set_xticklabels([l for _, l in qwen4_3s], fontsize=8.4)
        ax_q.set_ylabel("Accuracy (%, 3-Seed Mean ± SD + Individual Seeds)")
        ax_q.set_ylim(0, 108)
        ax_q.set_title("Qwen3-4B (CoT Track A, Seeds 42/43/44)\nG1 RLFR Is Stable; Shuffled Control Is Noisy & Hurts 2–24", fontsize=9.8, fontweight="bold")
        ax_q.legend(fontsize=7.4, frameon=True, loc="upper left")
        viz._style_ax(ax_q)

        fig.tight_layout()
        p4 = out_dir / "multiseed_comparison.png"
        fig.savefig(p4, dpi=200, bbox_inches="tight")
        plt.close(fig)
        written.append(p4)

    return written
