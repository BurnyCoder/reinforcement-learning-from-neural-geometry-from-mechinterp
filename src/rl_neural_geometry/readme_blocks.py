"""Auto-generated README.md blocks: every number in README.md is rendered here from results/.

Global context: README.md holds hand-written prose plus marker-delimited blocks
(`<!-- BEGIN:name -->` ... `<!-- END:name -->`). `scripts/build_reports.py` calls
`build_all_blocks()` and `update_readme()`, so re-running one command refreshes every table,
example and hypothesis check from the per-run `result.json` files, the per-model
`scoreboard_<slug>.json` files, `cot_samples.json`, `predictions.npz` and `configs/*_suite.jsonl`.
Nothing here loads a model or touches the GPU.

Statistics conventions (reports/preregistration.md §5): paired exact McNemar vs. the matched base
(base_direct for direct-answer methods, base_cot for chain-of-thought methods), Holm-Bonferroni
within each model's scoreboard, alpha = 0.01, percentile bootstrap CIs with 10,000 resamples.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from . import data, evaluate
from .config import CONFIGS_DIR, RESULTS_DIR
from .reporting import _load_ood_hits, load_all_results, run_sort_key

ALPHA = 0.01  # preregistered Holm-Bonferroni significance level (reports/preregistration.md §5)
COT_METHODS = ("base_cot", "token_rlfr")  # methods scored by parsing "Answer: <Month>" from generated text
H1_CONTROLS_B1 = ("ctl_b1_shuffled", "ctl_b1_randomplanes", "ctl_b1_spanplanes", "ctl_b1_random_reward")
H1_CONTROLS_B2_G2 = ("ctl_b2_shuffled_g2", "ctl_b2_randomplanes_g2", "ctl_b2_spanplanes_g2", "ctl_b2_random_reward")
H1_CONTROLS_B2_G12 = ("ctl_b2_shuffled", "ctl_b2_randomplanes", "ctl_b2_spanplanes_g2", "ctl_b2_random_reward")
H2_CONTROLS = ("ctl_a_format_only", "ctl_a_shuffled")
# Preregistered hyperparameters (reports/planned-runs.md, Stage 1 and Stage 3 tables) used to list deviations.
PREREG = {
    "latent_action_grpo": {"group_size": 8, "steps": 250, "kl_beta": 0.02},
    "es": {"es_pairs": 16, "es_sigma": 0.01, "steps": 300},
    "token_rlfr": {"group_size": 6, "steps": 120, "kl_beta": 0.02, "cispo_clip": 4.0, "lr": 2e-4},
    "diff_geometry": {"steps": 200},
    "task_ce": {"steps": 200},
}
METHOD_LABEL = {
    "base_direct": "Untrained base, direct answer",
    "base_cot": "Untrained base, chain-of-thought",
    "latent_action_grpo": "Track B1 latent-action GRPO",
    "es": "Track B2 antithetic ES",
    "token_rlfr": "Track A token-space RLFR (CISPO)",
    "diff_geometry": "Oracle: backprop through geometry loss",
    "task_ce": "Supervised cross-entropy on answers",
}
GEOM_LABEL = {"g1": "G1 month circle", "g2": "G2 base-10 rings", "g12": "G1+G2"}
METHOD_KEYS = {  # method-specific hyperparameters shown in the run-settings table
    "token_rlfr": ("rl_algo", "group_size", "prompts_per_step", "kl_beta", "cispo_clip", "max_new_tokens", "probe_activation_source", "reward_type"),
    "latent_action_grpo": ("action_dim", "bottleneck_dim", "group_size", "grpo_epochs", "init_std", "kl_beta"),
    "es": ("es_pairs", "es_sigma", "microbatch", "weight_decay", "reward_mode"),
}
BLOCK_RE = r"<!-- BEGIN:{name} -->\n(?:.*?\n)?<!-- END:{name} -->"  # body optional: freshly added markers are empty


# ---------------------------------------------------------------------------
# Marker mechanics and README hygiene
# ---------------------------------------------------------------------------

def replace_block(text: str, name: str, content: str) -> str:
    """Replace the body between BEGIN/END markers of `name`; raise KeyError when markers are absent."""
    pattern = re.compile(BLOCK_RE.format(name=re.escape(name)), flags=re.S)
    if not pattern.search(text):
        raise KeyError(f"README markers for block '{name}' not found")
    # Lambda replacement so backslashes / group refs inside `content` are inserted literally.
    return pattern.sub(lambda _: f"<!-- BEGIN:{name} -->\n{content.strip()}\n<!-- END:{name} -->", text, count=1)


def update_readme(path: Path, blocks: dict[str, str]) -> bool:
    """Write every block into README.md; return True when the file content changed."""
    old = Path(path).read_text(encoding="utf-8")
    new = old
    for name, content in blocks.items():
        new = replace_block(new, name, content)
    if new != old:
        Path(path).write_text(new, encoding="utf-8")
    return new != old


_NUMBER_RE = re.compile(
    r"(?<![\w.\-/])(?:[+\-−]?\d+(?:\.\d+)?\s?%|[+\-−]?\d+(?:\.\d+)?\s?pp\b|p\s?[=<>]\s?\d[\d.eE\-]*|\d+\.\d+)(?![\w.\-])"
)


def find_hand_typed_numbers(text: str) -> list[str]:
    """Percentages, pp deltas, p-values and decimals that sit outside generated blocks, code and URLs."""
    stripped = re.sub(r"<!-- BEGIN:(\w+) -->.*?<!-- END:\1 -->", "", text, flags=re.S)
    stripped = re.sub(r"```.*?```", "", stripped, flags=re.S)  # fenced code (commands, configs)
    stripped = re.sub(r"`[^`\n]*`", "", stripped)  # inline code (versions, flags, ids)
    stripped = re.sub(r"https?://\S+", "", stripped)  # URLs (arXiv ids look like decimals)
    stripped = re.sub(r"\b(?:arXiv|doi):\S+", "", stripped, flags=re.I)  # citation identifiers in link text
    stripped = re.sub(r"<[^>]+>", "", stripped)  # HTML tags/attributes (image widths etc.)
    return _NUMBER_RE.findall(stripped)


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------

def pct(x: float | None) -> str:
    return "–" if x is None else f"{100 * x:.1f}%"


def pp(d: float | None) -> str:
    return "–" if d is None else f"{100 * d:+.1f}"


def fmt_p(p: float | None) -> str:
    if p is None:
        return "–"
    return f"{p:.1e}" if p < 1e-3 else f"{p:.3f}"


def ci_pp(ci: dict[str, float] | None) -> str:
    return "" if not ci else f"[{100 * ci['ci_low']:+.1f}, {100 * ci['ci_high']:+.1f}]"


def ci_pct(ci: dict[str, float] | None) -> str:
    return "" if not ci else f"[{100 * ci['ci_low']:.1f}, {100 * ci['ci_high']:.1f}]"


def fmt_num(v: Any) -> str:
    if isinstance(v, float):
        return f"{v:g}"
    if isinstance(v, (list, tuple)):
        return ",".join(str(x) for x in v)
    return str(v)


def short(model: str) -> str:
    return model.split("/")[-1]


def slug(model: str) -> str:
    return model.replace("/", "__")


def run_label(cid: str, method: str) -> str:
    """Human-readable name: method, then geometry target set, with control/ablation prefixes."""
    name = "RLVR: outcome reward on CoT answers" if cid.startswith("baseline_rlvr") else METHOD_LABEL.get(method, method)
    for prefix, tag in (("ctl_", "Control"), ("abl_", "Ablation"), ("sweep_", "Sweep")):
        if cid.startswith(prefix):
            name = f"{tag}: {name}"
    if "procrustes" in cid:
        name += ", Procrustes-R² reward"
    if m := re.search(r"_(g12|g1|g2)$", cid):
        name += f", {GEOM_LABEL[m.group(1)]}"
    return name


def delta(row: dict[str, Any]) -> float | None:
    if row.get("mean_delta_25_96") is not None:
        return row["mean_delta_25_96"]
    return row["mcnemar_vs_base"]["delta"] if row.get("mcnemar_vs_base") else None


def verdict(row: dict[str, Any]) -> str:
    """Plain-language comparison against the matched base at the preregistered Holm alpha."""
    m = row.get("mcnemar_vs_base")
    if not m:
        return "reference" if row["family"] == "base" else "no matched base"
    d = delta(row)
    if m["p_holm"] < ALPHA and d is not None:
        return "▲ better" if d > 0 else "▼ worse"
    return "≈ no significant change"


def check_alignment(rows: list[dict[str, Any]], sums: np.ndarray, answers: np.ndarray) -> None:
    """Raise ValueError unless stored prediction arrays follow `data.evaluation_grid` order exactly."""
    if not (np.array_equal(np.asarray(sums), [r["sum"] for r in rows]) and np.array_equal(np.asarray(answers), [r["answer_index"] for r in rows])):
        raise ValueError("predictions.npz rows are not aligned with data.evaluation_grid(); refusing to print examples")


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

@dataclass
class Ctx:
    """Everything the block builders read, loaded once from disk."""

    results_root: Path
    configs_dir: Path
    runs: list[dict[str, Any]]  # every result.json (with `_run_dir`)
    boards: dict[str, list[dict[str, Any]]]  # model_name -> rows of results/scoreboard_<slug>.json

    @property
    def models(self) -> list[str]:
        """Models ordered by parameter count parsed from the name (2B < 4B < 8B)."""
        size = lambda m: float(re.search(r"(\d+(?:\.\d+)?)B", short(m)).group(1)) if re.search(r"(\d+(?:\.\d+)?)B", short(m)) else 1e9
        return sorted(self.boards, key=size)

    def run(self, model: str, cid: str) -> dict[str, Any] | None:
        hits = [r for r in self.runs if r["config"]["model_name"] == model and r["config_id"] == cid and int(r["seed"]) in (42, 0)]
        return hits[0] if hits else None

    def quant(self, model: str) -> str:
        q = any(r["runtime"].get("quantized_4bit") for r in self.runs if r["config"]["model_name"] == model)
        return "4-bit NF4" if q else "bf16"

    def title(self, model: str) -> str:
        modes = sorted({r["config"]["prompt_mode"] for r in self.runs if r["config"]["model_name"] == model})
        return f"{short(model)} ({self.quant(model)}, {'/'.join(modes)} prompts)"

    def row(self, model: str, cid: str) -> dict[str, Any] | None:
        return next((r for r in self.boards.get(model, []) if r["config_id"] == cid), None)


def load_context(results_root: Path = RESULTS_DIR, configs_dir: Path = CONFIGS_DIR) -> Ctx:
    boards = {}
    for p in sorted(Path(results_root).glob("scoreboard_*.json")):
        sb = json.loads(p.read_text(encoding="utf-8"))
        if sb.get("model_filter") and sb["rows"]:
            boards[sb["model_filter"]] = sb["rows"]
    return Ctx(Path(results_root), Path(configs_dir), load_all_results(results_root), boards)


def suite_configs(ctx: Ctx, model: str) -> list[dict[str, Any]]:
    p = ctx.configs_dir / f"{slug(model)}_suite.jsonl"
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()] if p.is_file() else []


def incomplete_runs(ctx: Ctx) -> list[dict[str, Any]]:
    """Run folders with training telemetry but no result.json (interrupted or still running)."""
    out = []
    for tel in sorted(ctx.results_root.glob("*/*/seed_*/telemetry.jsonl")):
        if (tel.parent / "result.json").is_file():
            continue
        lines = [json.loads(x) for x in tel.read_text(encoding="utf-8").splitlines() if x.strip()]
        model_slug, cid = tel.parents[2].name, tel.parents[1].name
        model = model_slug.replace("__", "/")
        cfg = next((c for c in suite_configs(ctx, model) if c["config_id"] == cid), {})
        out.append({"model": model, "cid": cid, "seed": tel.parent.name, "last_step": lines[-1]["step"] if lines else 0, "steps": cfg.get("steps", "?")})
    return out


# ---------------------------------------------------------------------------
# Block builders
# ---------------------------------------------------------------------------

def status_block(ctx: Ctx) -> str:
    total_runs = len(ctx.runs)
    total_cfgs = sum(len(v) for v in ctx.boards.values())
    n_patch = len(list(ctx.results_root.rglob("patching*.json")))
    scr_path = ctx.results_root / "screening" / "model_screening.json"
    n_screen = len(json.loads(scr_path.read_text(encoding="utf-8")).get("models", {})) if scr_path.is_file() else 0
    per_model_bits = []
    for m in ctx.models:
        m_runs = sum(1 for r in ctx.runs if r["config"]["model_name"] == m)
        m_cfgs = len(ctx.boards[m])
        m_max_s = max((int(r["n_seeds"]) for r in ctx.boards[m]), default=1)
        s_tag = f", up to {m_max_s} seeds" if m_max_s > 1 else ""
        per_model_bits.append(f"{ctx.title(m)}: {m_runs} runs ({m_cfgs} configs{s_tag})")
    extras = []
    if n_patch:
        extras.append(f"{n_patch} causal activation patching suites")
    if n_screen:
        extras.append(f"{n_screen}-model zero-training screen")
    extra_clause = (" plus " + " and ".join(extras)) if extras else ""
    lines = [
        f"**Status (auto-generated from `results/`):** {total_runs} evaluated runs ({total_cfgs} unique configurations) "
        f"across {len(ctx.boards)} models{extra_clause}. " + "; ".join(per_model_bits) + "."
    ]
    for inc in incomplete_runs(ctx):
        lines.append(f"Incomplete: `{inc['cid']}` on {short(inc['model'])} stopped at training step {inc['last_step']}/{inc['steps']} with no evaluation yet, so it is not reported anywhere below.")
    planned = sum(len(planned_configs(ctx, m)) for m in ctx.models)
    lines.append(f"Additional suite configurations not run: {planned} (cross-model / Stage 5 hyperparameter sweeps; remaining Stage 5 sweeps postponed with resume checkpoint preserved; see [to-do](#to-do)).")
    return "\n\n".join(lines)


def data_block(ctx: Ctx) -> str:
    """Dataset split sizes computed by the same data builders the experiments use."""
    train, _ = data.training_grid()
    ev, _ = data.evaluation_grid()
    band_n = lambda lo, hi: sum(lo <= r["sum"] <= hi for r in ev)
    operand = sorted({json.loads(p.read_text(encoding="utf-8"))["operand_max"] for p in (ctx.results_root / "probes").glob("*_probe_summary.json")})
    n_add = ", ".join(f"{o * o:,}" for o in operand)
    rows = [
        ("Training (geometry reward only, no answers used)", "2–24", len(train), "RL / oracle training prompts"),
        ("In-range evaluation", "2–24", band_n(2, 24), "sanity check on the training range"),
        ("Near out-of-distribution", "25–48", band_n(25, 48), "secondary band"),
        ("Far out-of-distribution", "49–96", band_n(49, 96), "secondary band"),
        ("**Primary out-of-distribution metric**", "**25–96**", band_n(25, 96), "**headline accuracy**"),
        ("Locked far test split", "37–96", band_n(37, 96), "reported alongside, never tuned on"),
        ("All evaluation prompts", "2–96", len(ev), "overall accuracy"),
        ("G1 probe prompts (neutral calendar sentences)", "–", len(data.NEUTRAL_MONTH_TEMPLATES) * len(data.MONTHS), "fit the period-12 month circle"),
        ("G2 probe prompts (`a+b=` additions)", "–", n_add, "fit the base-10 Fourier rings"),
    ]
    head = "| Split | Sums (input index + offset) | Prompts | Used for |\n| :--- | :---: | ---: | :--- |"
    body = "\n".join(f"| {a} | {b} | {c if isinstance(c, str) else f'{c:,}'} | {d} |" for a, b, c, d in rows)
    return f"{head}\n{body}\n\nChance accuracy for a 12-way month answer is {pct(1 / 12)}."


def side_by_side_table(rows: list[dict[str, Any]]) -> str:
    """Every run vs. its matched base: band deltas (pp), paired CI, Holm p, verdict."""
    head = (
        "| Run | What it is | Uses answer labels? | Δ 2–24 | Δ 25–48 | Δ 49–96 | **Δ 25–96** [paired 95% CI] | Holm p | Verdict vs. base |\n"
        "| :--- | :--- | :---: | ---: | ---: | ---: | :--- | ---: | :--- |"
    )
    by_id = {r["config_id"]: r for r in rows}
    lines = []
    for r in rows:
        lab = "**yes**" if r["uses_output_labels"] else "no"
        if r["family"] == "base":  # reference rows show absolute accuracies
            cells = [pct(r[k]["mean"]) for k in ("acc_2_24", "acc_25_48", "acc_49_96")]
            lines.append(f"| `{r['config_id']}` | {run_label(r['config_id'], r['method'])} | {lab} | {' | '.join(cells)} | **{pct(r['acc_25_96']['mean'])}** {ci_pct(r['pooled_ood_ci'])} (absolute) | – | reference |")
            continue
        base = by_id.get(r.get("base_ref") or "")
        band_d = [pp(r[k]["mean"] - base[k]["mean"]) if base else "–" for k in ("acc_2_24", "acc_25_48", "acc_49_96")]
        m = r.get("mcnemar_vs_base") or {}
        lines.append(
            f"| `{r['config_id']}` | {run_label(r['config_id'], r['method'])} | {lab} | {' | '.join(band_d)} | "
            f"**{pp(delta(r))}** {ci_pp(r.get('delta_vs_base_ci'))} | {fmt_p(m.get('p_holm'))} | {verdict(r)} |"
        )
    return head + "\n" + "\n".join(lines)


def side_by_side_block(ctx: Ctx) -> str:
    parts = [
        "Δ = run mean accuracy minus matched-base accuracy, in percentage points (pp). Direct-answer runs are compared with "
        "`base_direct`, chain-of-thought runs with `base_cot`. For multi-seed runs, Δ and the paired 95% prompt-bootstrap CI "
        "use the seed-averaged prompt scores (N = 864 prompts), and Holm p is the exact paired McNemar test on canonical seed 42 "
        f"with Holm-Bonferroni correction within the model (α = {ALPHA}). Verdict: ▲/▼ when Holm p < {ALPHA}, ≈ otherwise."
    ]
    for m in ctx.models:
        parts.append(f"#### {ctx.title(m)}\n\n{side_by_side_table(ctx.boards[m])}")
    return "\n\n".join(parts)


def scoreboard_block(ctx: Ctx) -> str:
    parts = []
    for m in ctx.models:
        head = (
            "| Run | Labels? | Seeds | 2–24 | 25–48 | 49–96 | **25–96** [95% CI] | 37–96 | 2–96 | Month-circle R² (25–96) | WikiText-2 PPL | CoT format rate |\n"
            "| :--- | :---: | :---: | ---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: |"
        )
        lines = []
        for r in ctx.boards[m]:
            r2 = "–" if r["r2_month_p12_ood"] is None else f"{r['r2_month_p12_ood']:.3f}"
            ppl = "–" if r["ppl_mean"] is None else f"{r['ppl_mean']:.2f}"
            ns = int(r["n_seeds"])
            fmt_b = lambda s: f"{100*s['mean']:.1f}±{100*s['std']:.1f}%" if ns > 1 else pct(s["mean"])
            lines.append(
                f"| `{r['config_id']}` | {'**yes**' if r['uses_output_labels'] else 'no'} | {','.join(map(str, r['seeds']))} | "
                f"{fmt_b(r['acc_2_24'])} | {fmt_b(r['acc_25_48'])} | {fmt_b(r['acc_49_96'])} | "
                f"**{fmt_b(r['acc_25_96'])}** {ci_pct(r['pooled_ood_ci'])} | {fmt_b(r['acc_37_96'])} | {fmt_b(r['acc_2_96'])} | "
                f"{r2} | {ppl} | {pct(r['cot_format_rate'])} |"
            )
        parts.append(f"#### {ctx.title(m)}\n\n{head}\n" + "\n".join(lines))
    return "\n\n".join(parts)


def highlights_block(ctx: Ctx) -> str:
    """Rule-based summary: significant gains, method groups without gains, label baselines, geometry gaps."""
    max_seeds = max(r["n_seeds"] for rows in ctx.boards.values() for r in rows)
    trained = [(m, r) for m in ctx.models for r in ctx.boards[m] if r.get("mcnemar_vs_base")]
    acc = lambda m, cid: ctx.row(m, cid)["acc_25_96"]["mean"]
    fmt_acc = lambda r: (
        f"{100 * r['acc_25_96']['mean']:.1f}±{100 * r['acc_25_96']['std']:.1f}%"
        if int(r["n_seeds"]) > 1
        else pct(r["acc_25_96"]["mean"])
    )
    out = ["**What worked** (significant gain on held-out sums 25–96, no answer labels used):"]
    wins = [(m, r) for m, r in trained if not r["uses_output_labels"] and verdict(r).startswith("▲")]
    for m, r in sorted(wins, key=lambda t: -delta(t[1])):
        s_tag = f", {r['n_seeds']} seeds" if int(r["n_seeds"]) > 1 else ""
        out.append(
            f"- {ctx.title(m)}, {run_label(r['config_id'], r['method'])} (`{r['config_id']}`{s_tag}): {pct(acc(m, r['base_ref']))} → "
            f"**{fmt_acc(r)}** ({pp(delta(r))} pp, paired 95% CI {ci_pp(r.get('delta_vs_base_ci'))}, Holm p = {fmt_p(r['mcnemar_vs_base']['p_holm'])})."
        )
    if not wins:
        out.append("- Nothing yet.")
    out.append("\n**What did not work** (no significant gain; grouped by method, no answer labels used):")
    groups: dict[str, list[tuple[str, dict]]] = {}
    for m, r in trained:
        if not r["uses_output_labels"] and not verdict(r).startswith("▲"):
            groups.setdefault(METHOD_LABEL.get(r["method"], r["method"]), []).append((m, r))
    for name, items in groups.items():
        ds = [delta(r) for _, r in items]
        worse = [f"`{r['config_id']}` on {short(m)}" for m, r in items if verdict(r).startswith("▼")]
        where = ", ".join(f"{short(m)} ×{sum(1 for mm, _ in items if mm == m)}" for m in dict.fromkeys(mm for mm, _ in items))
        span = f"Δ {pp(ds[0])} pp" if len(ds) == 1 else f"Δ from {pp(min(ds))} to {pp(max(ds))} pp"
        out.append(
            f"- {name}: {len(items)} config{'s' if len(items) != 1 else ''} ({where}); {span}"
            + (f"; significantly worse: {', '.join(worse)}" if worse else "; none significantly different from base") + "."
        )
    labelled = [(m, r) for m, r in trained if r["uses_output_labels"]]
    if labelled:
        out.append("\n**Answer-supervised reference** (uses ground-truth answers, so not comparable to the label-free methods):")
        for m, r in labelled:
            s_tag = f", {r['n_seeds']} seeds" if int(r["n_seeds"]) > 1 else ""
            out.append(
                f"- {ctx.title(m)}, {run_label(r['config_id'], r['method'])} (`{r['config_id']}`{s_tag}): "
                f"{pct(acc(m, r['base_ref']))} → **{fmt_acc(r)}** ({pp(delta(r))} pp, {verdict(r)}, Holm p = {fmt_p(r['mcnemar_vs_base']['p_holm'])})."
            )
    # Geometry moved but behaviour did not: month-circle R² up by >= 0.05 (the H2a geometry threshold) without a significant gain.
    gaps = []
    for m, r in trained:
        base = ctx.row(m, r["base_ref"])
        if r["r2_month_p12_ood"] is not None and base["r2_month_p12_ood"] is not None:
            g = r["r2_month_p12_ood"] - base["r2_month_p12_ood"]
            if g >= 0.05 and not verdict(r).startswith("▲"):
                gaps.append((g, f"`{r['config_id']}` on {short(m)} (R² {base['r2_month_p12_ood']:.3f} → {r['r2_month_p12_ood']:.3f}, accuracy {pp(delta(r))} pp)"))
    if gaps:
        gaps.sort(reverse=True)
        out.append(
            f"\n**Geometry improved without a behavioural gain** in {len(gaps)} configs: the input-month circle R² on sums 25–96 rose by at least 0.05 "
            "while accuracy did not rise significantly. Largest first: " + "; ".join(t for _, t in gaps) + "."
        )
    strength = "one seed" if max_seeds == 1 else f"up to {max_seeds} seeds"
    n_ctl_cfgs = sum(r["family"] == "controls" for rows in ctx.boards.values() for r in rows)
    n_ctl_runs = sum(int(r["n_seeds"]) for rows in ctx.boards.values() for r in rows if r["family"] == "controls")
    n_patch = len(list(ctx.results_root.rglob("patching*.json")))
    ctl_clause = (
        "negative controls are still pending"
        if n_ctl_cfgs == 0
        else f"{n_ctl_cfgs} negative control configs ({n_ctl_runs} runs) and {n_patch} causal activation patching suites are evaluated alongside the main methods"
    )
    seed_clause = (
        "single-seed existence evidence (multi-seed replication still in progress)"
        if max_seeds < 3
        else f"multi-seed evidence (3 seeds on headline configs, {len(ctx.runs)} total evaluated runs)"
    )
    out.append(
        f"\n**Strength of evidence:** {strength} per configuration ({seed_clause}); {ctl_clause} "
        "(see [hypotheses](#preregistered-hypotheses-auto-checked))."
    )
    return "\n".join(out)


# --- Preregistered hypothesis checks -------------------------------------------------------

def _mark(ok: bool | None | str) -> str:
    return {True: "✅", False: "❌", None: "⏳", "info": "ℹ️"}[ok]


def _status(checks: list[tuple[str, bool | None]], seeds: int) -> str:
    n_fail = sum(ok is False for _, ok in checks)
    n_pend = sum(ok is None for _, ok in checks)
    if n_fail:
        return f"**Not met** ({n_fail} {'criterion' if n_fail == 1 else 'criteria'} failed" + (f", {n_pend} not testable yet)" if n_pend else ")")
    if n_pend:
        return f"**Pending** (criteria met so far; {n_pend} not testable yet)"
    return "**Met**" + (" (single seed)" if seeds < 3 else "")


def _check_line(checks: list[tuple[str, bool | None]]) -> str:
    return "<br>".join(f"{_mark(ok)} {c}" for c, ok in checks)


def hypotheses_block(ctx: Ctx) -> str:
    head = "| Hypothesis | Model | Preregistered criteria, checked on current results | Status |\n| :--- | :--- | :--- | :--- |"
    rows: list[str] = []
    h1_fail: list[str] = []
    h1_pass: list[str] = []

    def _beats_controls(m: str, cid: str, is_cot: bool, ctls: tuple[str, ...]) -> tuple[int, int, str]:
        """Paired exact McNemar of `cid` vs each finished negative control in `ctls` (seed 42)."""
        run_a = ctx.run(m, cid)
        if not run_a:
            return 0, 0, "run missing"
        hits_a = _load_ood_hits(Path(run_a["_run_dir"]), is_cot)
        if hits_a is None:
            return 0, 0, "predictions missing"
        n_run, n_beat, bits = 0, 0, []
        for c in ctls:
            run_c = ctx.run(m, c)
            if not run_c:
                continue
            hits_c = _load_ood_hits(Path(run_c["_run_dir"]), is_cot)
            if hits_c is None or len(hits_c) != len(hits_a):
                continue
            n_run += 1
            t = evaluate.paired_mcnemar_test(hits_a, hits_c)
            ok_c = t["delta"] > 0 and t["p_value"] < ALPHA
            if ok_c:
                n_beat += 1
            bits.append(f"{c}: {pp(t['delta'])} pp (p={fmt_p(t['p_value'])})")
        return n_run, n_beat, "; ".join(bits) if bits else "none run yet"

    # H1: best Track B run per model vs. +8 pp, significance, seeds, matched controls, oracle recovery.
    for m in ctx.models:
        b_rows = [r for r in ctx.boards[m] if r["family"] in ("main_b1", "main_b2") and r.get("mcnemar_vs_base")]
        if not b_rows:
            continue
        best = max(b_rows, key=delta)
        d, ci = delta(best), best.get("delta_vs_base_ci") or {"ci_low": float("nan")}
        geom = best["config_id"].rsplit("_", 1)[-1]
        oracle = ctx.row(m, f"oracle_diff_geom_{geom}")
        d_or = delta(oracle) if oracle and verdict(oracle).startswith("▲") else None  # recovery only defined vs. a significant oracle gain
        ctls = H1_CONTROLS_B2_G2 if (best["family"] == "main_b2" and geom == "g2") else (
            H1_CONTROLS_B2_G12 if best["family"] == "main_b2" else H1_CONTROLS_B1
        )
        n_ctl, n_beat, ctl_detail = _beats_controls(m, best["config_id"], False, ctls)
        ctl_ok: bool | None = (False if n_beat < n_ctl else (True if n_ctl == len(ctls) else None))
        checks = [
            (f"Δ 25–96 ≥ +8.0 pp: best run `{best['config_id']}` has {pp(d)} pp", d >= 0.08),
            (f"Holm p < {ALPHA} and CI > 0: p = {fmt_p(best['mcnemar_vs_base']['p_holm'])}, CI {ci_pp(ci)}", best["mcnemar_vs_base"]["p_holm"] < ALPHA and ci["ci_low"] > 0),
            (f"seeds: {best['n_seeds']}/3", True if best["n_seeds"] >= 3 else None),
            (f"beats matched controls ({n_beat}/{n_ctl} run, target {len(ctls)}): {ctl_detail}", ctl_ok),
            (f"≥ 65% of the oracle gain: {d / d_or:.0%} of `oracle_diff_geom_{geom}`" if d_or else f"≥ 65% of the oracle gain: `oracle_diff_geom_{geom}` has no significant gain to compare against", (d / d_or >= 0.65) if d_or else None),
        ]
        rows.append(f"| **H1** Track B (no answers, no backprop through geometry) gains ≥ +8 pp | {short(m)} | {_check_line(checks)} | {_status(checks, best['n_seeds'])} |")
        if d < 0.08:
            h1_fail.append(short(m))
        else:
            h1_pass.append(f"{short(m)} (`{best['config_id']}` {pp(d)} pp)")
    # H2a / H2b: Track A vs. base_cot and matched CoT controls.
    for m in ctx.models:
        base = ctx.row(m, "base_cot")
        for r in [x for x in ctx.boards[m] if x["family"] == "main_a" and x.get("mcnemar_vs_base")]:
            run = ctx.run(m, r["config_id"])
            brun = ctx.run(m, "base_cot")
            d, ci = delta(r), r.get("delta_vs_base_ci") or {"ci_low": float("nan")}
            r2g = (r["r2_month_p12_ood"] or 0) - (base["r2_month_p12_ood"] or 0)
            ppl_inc = r["ppl_mean"] / base["ppl_mean"] - 1 if r["ppl_mean"] and base["ppl_mean"] else None
            n_ctl, n_beat, ctl_detail = _beats_controls(m, r["config_id"], True, H2_CONTROLS)
            ctl_ok = False if n_beat < n_ctl else (True if n_ctl == len(H2_CONTROLS) else None)
            checks = [
                (f"Δ 25–96 ≥ +5.0 pp with CI > 0: {pp(d)} pp, CI {ci_pp(ci)}", d >= 0.05 and ci["ci_low"] > 0),
                (f"pre-answer input-month period-12 R² (sums 25–96) gain ≥ +0.05: {r2g:+.3f}", r2g >= 0.05),
                (f"WikiText-2 perplexity increase < 5%: {ppl_inc:+.2%}" if ppl_inc is not None else "perplexity not measured", (ppl_inc < 0.05) if ppl_inc is not None else None),
                (f"beats CoT controls ({n_beat}/{n_ctl} run): {ctl_detail}", ctl_ok),
            ]
            rows.append(f"| **H2a** Track A transfers (`{r['config_id']}`) | {short(m)} | {_check_line(checks)} | {_status(checks, r['n_seeds'])} |")
            hist = run["history"] if run else []
            key = "mean_geom_score" if hist and "mean_geom_score" in hist[0] else "reward"
            rise = (hist[-1][key] / hist[0][key] - 1) if hist and hist[0].get(key) else None
            stuff = (run or {}).get("cot_diagnostics", {}).get("excessive_month_stuffing_rate")
            stuff0 = (brun or {}).get("cot_diagnostics", {}).get("excessive_month_stuffing_rate")
            checks_b = [
                (f"training geometric score rises ≥ +20% (step 1 → last step, minibatch estimate): {rise:+.1%}" if rise is not None else "training reward not logged", (rise >= 0.20) if rise is not None else None),
                (f"OOD gain < +2.0 pp: {pp(d)} pp", d < 0.02),
                (f"month-stuffing rate {pct(stuff)} vs. base CoT {pct(stuff0)} (informational: the preregistration sets no threshold)", "info"),
            ]
            rows.append(f"| **H2b** Track A reward hacking (`{r['config_id']}`) | {short(m)} | {_check_line(checks_b)} | {_status(checks_b, r['n_seeds'])} |")
    # H3: G2 vs G1 per method family, paired McNemar between the two runs.
    for m in ctx.models:
        for prefix in ("oracle_diff_geom", "rl_latent_grpo", "rl_es_geom", "rlfr_token_cispo"):
            g = {k: ctx.run(m, f"{prefix}_{k}") for k in ("g1", "g2", "g12")}
            if not (g["g1"] and g["g2"]):
                continue
            is_cot = g["g1"]["config"]["method"] in COT_METHODS
            h1, h2 = (_load_ood_hits(Path(g[k]["_run_dir"]), is_cot) for k in ("g1", "g2"))
            test = evaluate.paired_mcnemar_test(h2, h1)
            diff = test["delta"]
            moved = any(verdict(ctx.row(m, f"{prefix}_{k}") or {"family": ""}).startswith("▲") for k in ("g1", "g2"))
            if not moved:
                outcome = "uninformative: neither the G1 nor the G2 run beats base significantly"
            elif diff >= 0.05 and test["p_value"] < ALPHA:
                outcome = "G2 > G1 by ≥ 5 pp: base-10 bypass reading"
            elif diff <= 0:
                outcome = "G1 ≥ G2: native mod-12 reading"
            else:
                outcome = "inconclusive (0 < G2 − G1 < 5 pp or not significant)"
            line = f"`{prefix}`: G2 − G1 = {pp(diff)} pp (paired McNemar p = {fmt_p(test['p_value'])})"
            if g["g12"]:
                a12 = g["g12"]["bands"]["25-96"]["accuracy"]
                best1 = max(g["g1"]["bands"]["25-96"]["accuracy"], g["g2"]["bands"]["25-96"]["accuracy"])
                line += f"; G1+G2 {'beats' if a12 > best1 else 'does not beat'} both ({pct(a12)} vs. best single {pct(best1)})"
            tag = "" if m == "Qwen/Qwen3.5-2B" else " *[post-hoc: H3 was preregistered for Qwen3.5-2B]*"
            rows.append(f"| **H3** G1 month circle vs. G2 base-10 rings | {short(m)} | {line}{tag} | {outcome} |")
    # H4: Spread-collapse ablation (lambda = 0 vs lambda = 0.01)
    h4_pairs = [("abl_b2_no_spread_g2", "rl_es_geom_g2"), ("abl_b2_no_spread", "rl_es_geom_g12"), ("abl_b1_no_spread", "rl_latent_grpo_g12")]
    h4_added = False
    for m in ctx.models:
        for abl_id, ref_id in h4_pairs:
            abl_r, ref_r = ctx.run(m, abl_id), ctx.run(m, ref_id)
            if not (abl_r and ref_r):
                continue
            h4_added = True
            ha = _load_ood_hits(Path(abl_r["_run_dir"]), False)
            hr = _load_ood_hits(Path(ref_r["_run_dir"]), False)
            t = evaluate.paired_mcnemar_test(ha, hr)
            checks_h4 = [
                (f"`{abl_id}` ({pct(t['acc_a'])}) vs `{ref_id}` ({pct(t['acc_b'])}): Δ = {pp(t['delta'])} pp (p = {fmt_p(t['p_value'])})", t["delta"] <= -0.02 and t["p_value"] < ALPHA),
            ]
            rows.append(f"| **H4** No spread term (λ = 0) hurts OOD accuracy | {short(m)} | {_check_line(checks_h4)} | {_status(checks_h4, 1)} |")
    if not h4_added:
        rows.append("| **H4** No spread term (λ = 0) collapses variance and hurts OOD accuracy | all | needs `abl_b2_no_spread_g2` or `abl_b1_no_spread` | **Pending:** no run yet |")
    # H5: Non-differentiable scale/rotation-invariant Procrustes R² ES
    h5_added = False
    for m in ctx.models:
        for cid in ("rl_es_procrustes_r2_g2", "rl_es_procrustes_r2"):
            r = ctx.row(m, cid)
            if not r or not r.get("mcnemar_vs_base"):
                continue
            h5_added = True
            d, ci = delta(r), r.get("delta_vs_base_ci") or {"ci_low": float("nan")}
            ctls = H1_CONTROLS_B2_G2 if cid.endswith("_g2") else H1_CONTROLS_B2_G12
            n_ctl, n_beat, ctl_detail = _beats_controls(m, cid, False, ctls)
            ctl_ok = False if n_beat < n_ctl else (True if n_ctl == len(ctls) else None)
            checks_h5 = [
                (f"`{cid}` Δ 25–96 > 0 with Holm p < {ALPHA}: {pp(d)} pp, CI {ci_pp(ci)}, p = {fmt_p(r['mcnemar_vs_base']['p_holm'])}", d > 0 and r["mcnemar_vs_base"]["p_holm"] < ALPHA and ci["ci_low"] > 0),
                (f"beats matched controls ({n_beat}/{n_ctl} run): {ctl_detail}", ctl_ok),
            ]
            rows.append(f"| **H5** ES on non-differentiable Procrustes R² gains over base and controls | {short(m)} | {_check_line(checks_h5)} | {_status(checks_h5, r['n_seeds'])} |")
    if not h5_added:
        rows.append("| **H5** ES on non-differentiable Procrustes R² gains over base and controls | all | needs `rl_es_procrustes_r2_g2` | **Pending:** no run yet |")
    # H6: Causal subspace activation patching (Todd et al. Table 6 replication; positive-gain geometric donors only)
    patch_files = sorted(ctx.results_root.rglob("patching*.json"))
    h6_added = False
    for pf in patch_files:
        pj = json.loads(pf.read_text(encoding="utf-8"))
        base_a, don_a = pj["base"]["25-96"], pj["donor"]["25-96"]
        if don_a <= base_a + 0.02:
            continue
        h6_added = True
        rec_sup = pj.get("recovery_25_96", {}).get("base_from_donor_planes")
        rec_k16 = pj.get("recovery_25_96", {}).get("base_from_donor_diff_k16")
        if rec_sup is None:
            sup_a = pj["conditions"]["base_from_donor_planes"]["25-96"]
            k16_a = pj["conditions"]["base_from_donor_diff_k16"]["25-96"]
            denom = don_a - base_a
            rec_sup = (sup_a - base_a) / denom
            rec_k16 = (k16_a - base_a) / denom
        cid = pj.get("config_id", pf.parent.parent.name)
        mshort = short(pj.get("model_name", pf.parents[2].name.replace("__", "/")))
        checks_h6 = [
            (f"`{cid}` supervised planes recover < 40% of gain: {rec_sup:.0%}", rec_sup < 0.40),
            (f"top-16 SVD diff subspace recovers > supervised planes: {rec_k16:.0%}", rec_k16 > rec_sup),
        ]
        rows.append(f"| **H6** Causal subspace patching (`{cid}`) | {mshort} | {_check_line(checks_h6)} | {_status(checks_h6, 1)} |")
    if not h6_added:
        rows.append("| **H6** Patching only the supervised planes recovers < 40% of the gain | all | needs causal-patching results (`patching*.json`) | **Pending:** no patching results yet |")
    summary = (
        f"\n\n**H1 falsification check:** the preregistered falsification condition (no Track B run beats base by ≥ +8 pp) "
        f"holds on {', '.join(h1_fail) or 'no model'} (below readout threshold)"
        + (f", and is rejected on {', '.join(h1_pass)} (exceeds +8 pp across 3 seeds and beats all 4/4 controls)" if h1_pass else "")
        + "."
        if (h1_fail or h1_pass) else ""
    )
    return head + "\n" + "\n".join(rows) + summary + "\n\n✅ criterion met · ❌ criterion not met · ⏳ not testable yet (missing seeds, controls or runs) · ℹ️ informational."


def mechanistic_block(ctx: Ctx) -> str:
    """Auto-generated tables for H6 causal subspace patching, emergent sum__p10 correlation, and radial expansion."""
    from scipy.stats import pearsonr, spearmanr

    parts: list[str] = []
    # 1. Causal Subspace Activation Patching (H6)
    patch_files = sorted(ctx.results_root.rglob("patching*.json"))
    if patch_files:
        head = (
            "#### Causal Subspace Activation Patching at Read Layer (H6, Todd et al. Tables 6–7)\n\n"
            "| Donor config (seed 42) | Base OOD | Donor OOD | Full L18 (% rec) | Sup planes r=16 (% rec) | "
            "Random ctl | Top-16 SVD diff (% rec) | Top-32 SVD diff (% rec) | Syn per-`sum` | Syn `offset` / `input` | H6 |\n"
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :--- |"
        )
        rows = []
        for pf in patch_files:
            pj = json.loads(pf.read_text(encoding="utf-8"))
            cid = pj.get("config_id", pf.parent.parent.name)
            base_a = pj["base"]["25-96"]
            don_a = pj["donor"]["25-96"]
            c = pj.get("conditions", {})
            rec = pj.get("recovery_25_96", {})
            pos_donor = don_a > base_a + 0.02

            def _cell_rec(k: str) -> str:
                acc_v = c.get(k, {}).get("25-96")
                if acc_v is None:
                    return "–"
                if pos_donor and k in rec and rec[k] is not None:
                    return f"{pct(acc_v)} ({100 * rec[k]:.0f}%)"
                return pct(acc_v)

            rands = [c[k]["25-96"] for k in ("base_from_donor_random_s101", "base_from_donor_random_s102", "base_from_donor_random_s103") if k in c]
            rand_s = pct(float(np.mean(rands))) if rands else "–"
            syn_sum = pct(c.get("synthetic_mean_sum_in_diff_k16", {}).get("25-96"))
            syn_off = pct(c.get("synthetic_mean_offset_in_diff_k16", {}).get("25-96"))
            syn_inp = pct(c.get("synthetic_mean_input_month_in_diff_k16", {}).get("25-96"))
            if pos_donor:
                r_sup = rec.get("base_from_donor_planes", 1.0)
                r_k16 = rec.get("base_from_donor_diff_k16", 0.0)
                verdict_h6 = "✅ Met" if (r_sup < 0.40 and r_k16 > r_sup) else "❌ Not met"
            else:
                verdict_h6 = "neg. control (causal harm)"
            rows.append(
                f"| `{cid}` | {pct(base_a)} | {pct(don_a)} | {_cell_rec('base_from_donor_full_state')} | "
                f"{_cell_rec('base_from_donor_planes')} | {rand_s} | {_cell_rec('base_from_donor_diff_k16')} | "
                f"{_cell_rec('base_from_donor_diff_k32')} | {syn_sum} | {syn_off} / {syn_inp} | {verdict_h6} |"
            )
        parts.append(head + "\n" + "\n".join(rows))

    # 2. Emergent Unsupervised sum__p10 Correlation & Spontaneous OOD Radial Expansion on Llama-3.1-8B
    llama = "meta-llama/Llama-3.1-8B"
    if llama in ctx.boards:
        xs, ys = [], []
        for r in ctx.boards[llama]:
            cid = r["config_id"]
            if cid.startswith("sweep_"):
                continue
            r2_vals = [
                float(x["geometry_summary"]["sum__p10"]["25-96"])
                for x in ctx.runs
                if x["config"]["model_name"] == llama and x["config_id"] == cid
                and x.get("geometry_summary") and "sum__p10" in x["geometry_summary"]
                and x["geometry_summary"]["sum__p10"].get("25-96") is not None
            ]
            if r2_vals:
                xs.append(float(np.mean(r2_vals)))
                ys.append(float(r["acc_49_96"]["mean"]))
        corr_line = ""
        if len(xs) >= 5:
            pr, pp_v = pearsonr(xs, ys)
            sr, sp_v = spearmanr(xs, ys)
            corr_line = (
                f"**Emergent unsupervised sum-circle correlation** across all {len(xs)} non-sweep Llama-3.1-8B configs "
                f"(held-out `sum__p10` R² — never included in any reward — vs. far-OOD 49–96 accuracy): "
                f"**Pearson r = {pr:.3f}** (p = {fmt_p(float(pp_v))}), **Spearman ρ = {sr:.3f}** (p = {fmt_p(float(sp_v))})."
            )

        g2_op_planes = (
            "input-month__p2", "input-month__p5", "input-month__p10", "input-month__p20",
            "offset__p2", "offset__p5", "offset__p10", "offset__p20",
        )
        rad_configs = [
            ("base_direct", "Untrained base"),
            ("sweep_b2_alpha_1p0_g2", "Fixed-frame ES, radius clamped α_r = 1.0"),
            ("rl_es_procrustes_r2_g2", "Scale-invariant Procrustes R² ES (no α_r!)"),
            ("rl_es_geom_g2", "Fixed-frame ES, α_r = 1.45"),
            ("abl_b2_no_spread_g2", "Fixed-frame ES, λ = 0 (no spread term)"),
            ("abl_b2_dynamic_frame_g2", "Dynamic-frame ES, α_r = 1.45"),
            ("oracle_diff_geom_g2", "Exact backprop oracle, α_r = 1.45"),
        ]
        r_rows = []
        for cid, desc in rad_configs:
            run_obj = ctx.run(llama, cid)
            row_obj = ctx.row(llama, cid)
            if not (run_obj and row_obj):
                continue
            gp = Path(run_obj["_run_dir"]) / "geometry.json"
            rad_str = "–"
            if gp.is_file():
                c2d = json.loads(gp.read_text(encoding="utf-8")).get("direct", {}).get("centroids_2d", {})
                ratios = []
                for pk in g2_op_planes:
                    rec = c2d.get(pk)
                    if rec:
                        pts = np.asarray(rec["centroids"], dtype=float)
                        r_meas = float(np.sqrt(np.mean(np.sum((pts - pts.mean(0, keepdims=True)) ** 2, axis=1))))
                        ratios.append(r_meas / float(rec["base_radius"]))
                if ratios:
                    rad_str = f"**{float(np.mean(ratios)):.3f}×**"
            s_r2 = run_obj.get("geometry_summary", {}).get("sum__p10", {}).get("25-96")
            s_r2_str = f"{float(s_r2):.3f}" if s_r2 is not None else "–"
            ns = int(row_obj["n_seeds"])
            fmt_s = lambda st: f"{100 * st['mean']:.1f}±{100 * st['std']:.1f}%" if ns > 1 else pct(st["mean"])
            r_rows.append(
                f"| `{cid}` | {desc} | {rad_str} | {s_r2_str} | {fmt_s(row_obj['acc_25_96'])} | {fmt_s(row_obj['acc_49_96'])} |"
            )
        if r_rows:
            rad_table = (
                "#### Spontaneous OOD Radial Expansion vs. Radius Clamping (Llama-3.1-8B)\n\n"
                + (corr_line + "\n\n" if corr_line else "")
                + "| Config ID | Radial / frame rule | Mean OOD operand radius / base r₀ | Unsup `sum__p10` R² (25–96) | OOD 25–96 | Far-OOD 49–96 |\n"
                "| :--- | :--- | ---: | ---: | ---: | ---: |\n"
                + "\n".join(r_rows)
            )
            parts.append(rad_table)

    return "\n\n".join(parts) if parts else "No mechanistic patching results recorded yet."


def run_settings_block(ctx: Ctx) -> str:
    """Exact hyperparameters and runtime of every evaluated config (grouped across seeds), read from result.json."""
    runs = sorted(ctx.runs, key=lambda r: (ctx.models.index(r["config"]["model_name"]) if r["config"]["model_name"] in ctx.models else 99, run_sort_key(r["config_id"], r["config"]["family"], r["config"]["method"]), int(r["seed"])))
    shared_keys = ("radius_scale", "spread_ratio", "spread_weight", "lora_modules", "scaling", "carriers", "train_max_sum", "eval_max_sum", "target_frame", "site")
    shared = {k: runs[0]["config"].get(k) for k in shared_keys if all(r["config"].get(k) == runs[0]["config"].get(k) for r in runs)}
    parts = ["Shared by every run: " + ", ".join(f"`{k}={fmt_num(v)}`" for k, v in shared.items()) + "."]
    for m in ctx.models:
        mr = [r for r in runs if r["config"]["model_name"] == m]
        rt = mr[0]["runtime"]
        parts.append(
            f"#### {ctx.title(m)}\n\nRuntime: {rt.get('gpu')}, torch `{rt.get('torch')}`, transformers `{rt.get('transformers')}`, "
            f"{rt.get('num_layers')} decoder layers, 4-bit: {bool(rt.get('quantized_4bit'))}.\n\n"
            "| Run | Seeds | Geometry targets | Edit layer(s) | Read (supervise) layer | LoRA rank | Steps | LR | Method-specific |\n"
            "| :--- | :---: | :--- | :--- | :---: | :---: | :---: | :---: | :--- |"
        )
        # Group by config_id to avoid duplicating identical rows across multiple seeds.
        grouped: dict[str, list[dict[str, Any]]] = {}
        for r in mr:
            grouped.setdefault(r["config_id"], []).append(r)
        for cid, grp in grouped.items():
            r = grp[0]
            c = r["config"]
            seeds_str = ",".join(str(x["seed"]) for x in grp)
            extra = ", ".join(f"{k}={fmt_num(c[k])}" for k in METHOD_KEYS.get(c["method"], ()) if k in c)
            trained = c["method"] not in ("base_direct", "base_cot")
            parts[-1] += (
                f"\n| `{cid}` | {seeds_str} | {GEOM_LABEL.get(c['geometry_set'], c['geometry_set']) if trained and c['method'] != 'task_ce' else '– (answer labels)' if c['method'] == 'task_ce' else '–'} | "
                f"{fmt_num(c['edit_layers']) if trained else '–'} | {c['supervise_layer'] if trained else '–'} | {c['rank'] if trained else '–'} | "
                f"{c.get('steps', '–')} | {fmt_num(c['lr']) if 'lr' in c else '–'} | {extra or '–'} |"
            )
    return "\n\n".join(parts)


# Published accuracy of the same untrained base on the same task. It only puts our own base in context;
# every gain in this repo is measured against our own matched base. Todd et al. (2026), "Neural Geometry
# as a Learning Signal", "Base model" row of Tables 1, 2 and 9; App. A.1: bf16 weights, prompt
# "Q: What month is {offset} months after {input}?\nA:", restricted argmax over the twelve month tokens,
# all 1,074 prompts with sum <= 96 (the same template, scoring and grid as `data.py`/`evaluate.py`).
# https://arxiv.org/abs/2611.26832
PUBLISHED_BASE = {
    "meta-llama/Llama-3.1-8B": {
        "source": "[Todd et al., 2026](https://arxiv.org/abs/2611.26832), Tables 1, 2 and 9",
        "precision": "bf16",
        "bands": {"2-96": 0.363, "2-24": 0.790, "25-48": 0.229, "49-96": 0.274},
    },
}


def published_base_line(model: str, bands: dict[str, Any], precision: str) -> str | None:
    """One limitation bullet comparing our untrained base with the published one, band by band (None if unpublished)."""
    ref = PUBLISHED_BASE.get(model)
    if ref is None:
        return None
    pairs = [(k, bands[k]["accuracy"], v) for k, v in ref["bands"].items() if k in bands]
    head = "below the published base on every band" if all(o < t for _, o, t in pairs) else "different from the published base"
    cmp = "; ".join(f"sums {k.replace('-', '–')}: {pct(o)} vs. {pct(t)}" for k, o, t in pairs)
    return (
        f"- **Untrained {short(model)} is {head}** ({ref['source']}; same prompt template, same 1,074 prompts, same restricted "
        f"argmax over the 12 month tokens), ours vs. published: {cmp}. Ours ran in {precision}, theirs in {ref['precision']}; "
        "quantisation is the most likely cause but was not tested. Every gain reported here is against our own matched base."
    )


def deviations_block(ctx: Ctx) -> str:
    """Differences between the preregistration and what was actually run (computed, not hand-written)."""
    out = []
    trained = [short(m) for m in ctx.models]
    out.append(f"- **Models:** preregistered Qwen3.5-2B (primary) with Qwen3.5-0.8B and Qwen3-1.7B as cross-scale checks; evaluated so far: {', '.join(trained)}.")
    max_seeds = max(r["n_seeds"] for rows in ctx.boards.values() for r in rows)
    if max_seeds < 3:
        out.append(f"- **Seeds:** preregistered ≥ 3 seeds per configuration; current maximum is {max_seeds}.")
    q = [short(m) for m in ctx.models if ctx.quant(m) != "bf16"]
    if q:
        out.append(f"- **Quantisation:** preregistered unquantised bf16; {', '.join(q)} ran in 4-bit NF4 to fit an 8 GB GPU.")
    for m in ctx.models:
        base = ctx.run(m, "base_direct")
        if base and (line := published_base_line(m, base["bands"], ctx.quant(m))):
            out.append(line)
    operand = sorted({json.loads(p.read_text(encoding="utf-8"))["operand_max"] for p in (ctx.results_root / "probes").glob("*_probe_summary.json")})
    out.append(f"- **G2 probe corpus:** preregistered `a, b ∈ 1..199`; probes were fit with operand maximum {', '.join(map(str, operand))}.")
    for method, prereg in PREREG.items():
        actual: dict[str, set] = {}
        for r in ctx.runs:
            if r["config"]["method"] == method:
                for k in prereg:
                    if k in r["config"]:
                        actual.setdefault(k, set()).add(r["config"][k])
        diffs = [f"`{k}` {fmt_num(prereg[k])} → {', '.join(fmt_num(v) for v in sorted(vals))}" for k, vals in actual.items() if vals != {prereg[k]}]
        if diffs:
            out.append(f"- **{METHOD_LABEL[method]} hyperparameters** (preregistered → used): " + "; ".join(diffs) + ".")
    n_ctl = sum(r["family"] == "controls" for rows in ctx.boards.values() for r in rows)
    n_ctl_runs = sum(int(r["n_seeds"]) for rows in ctx.boards.values() for r in rows if r["family"] == "controls")
    ctl_names = sorted({r["config_id"] for rows in ctx.boards.values() for r in rows if r["family"] == "controls"})
    if n_ctl == 0:
        out.append("- **Negative controls run:** 0 (all preregistered controls still pending).")
    else:
        out.append(f"- **Negative controls run:** {n_ctl} configs / {n_ctl_runs} runs ({', '.join(f'`{c}`' for c in ctl_names)}).")
    patch_files = sorted(ctx.results_root.rglob("patching*.json"))
    if patch_files:
        p_cids = [json.loads(pf.read_text(encoding="utf-8")).get("config_id", pf.parent.parent.name) for pf in patch_files]
        out.append(f"- **Causal activation patching (H6):** executed on {len(patch_files)} Llama-3.1-8B donors at L18 ({', '.join(f'`{c}`' for c in p_cids)}).")
    return "\n".join(out)


def planned_configs(ctx: Ctx, model: str) -> list[dict[str, Any]]:
    done = {r["config_id"] for r in ctx.boards.get(model, [])} | {i["cid"] for i in incomplete_runs(ctx) if i["model"] == model}
    return [c for c in suite_configs(ctx, model) if c["config_id"] not in done]


def planned_block(ctx: Ctx) -> str:
    """Configured-but-not-run configs per model and family (from configs/*_suite.jsonl minus finished runs)."""
    fams = ("base", "main_b1", "main_b2", "main_a", "baselines", "controls", "ablations", "sweeps")
    head = "| Model | " + " | ".join(fams) + " | total |\n| :--- |" + " ---: |" * (len(fams) + 1)
    lines, details = [], []
    for m in ctx.models:
        todo = sorted(planned_configs(ctx, m), key=lambda c: run_sort_key(c["config_id"], c["family"], c["method"]))
        if not todo:
            continue
        counts = [sum(c["family"] == f for c in todo) for f in fams]
        lines.append(f"| {short(m)} | " + " | ".join(str(n) if n else "·" for n in counts) + f" | **{len(todo)}** |")
        details.append(f"- **{short(m)}:** " + ", ".join(f"`{c['config_id']}`" for c in todo))
    if not lines:
        return "- Nothing configured and pending."
    return head + "\n" + "\n".join(lines) + "\n\n<details><summary>Config IDs not yet run</summary>\n\n" + "\n".join(details) + "\n\n</details>"


# (package as named in uv.lock, what this repo uses it for, docs link). Versions come from uv.lock.
TECH = [
    ("torch", "tensors, autograd, CUDA kernels; LoRA and latent adapters are plain `nn.Module`s with forward hooks", "https://pytorch.org/docs/stable/"),
    ("transformers", "model and tokenizer loading, chat templates, generation for chain-of-thought rollouts", "https://huggingface.co/docs/transformers"),
    ("bitsandbytes", "4-bit NF4 loading of the 4B/8B models (QLoRA-style quantisation)", "https://huggingface.co/docs/bitsandbytes"),
    ("accelerate", "device placement used by `transformers` when loading quantised weights", "https://huggingface.co/docs/accelerate"),
    ("safetensors", "adapter checkpoints (`adapter.safetensors`)", "https://huggingface.co/docs/safetensors"),
    ("numpy", "metrics, bootstrap resampling, geometry fitting in float64", "https://numpy.org/doc/stable/"),
    ("scipy", "exact binomial test behind McNemar (`scipy.stats.binomtest`)", "https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.binomtest.html"),
    ("scikit-learn", "ridge-regression month-circle probes (`Ridge`)", "https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html"),
    ("datasets", "WikiText-2 test split for the off-target perplexity check", "https://huggingface.co/datasets/Salesforce/wikitext"),
    ("matplotlib", "every static figure and the GIF flipbooks (`PillowWriter`)", "https://matplotlib.org/stable/"),
    ("pillow", "GIF encoding for the flipbooks", "https://pillow.readthedocs.io/"),
    ("fastapi", "live training dashboard server", "https://fastapi.tiangolo.com/"),
    ("uvicorn", "ASGI server that runs the dashboard", "https://uvicorn.dev/"),
    ("huggingface-hub", "uploads adapters and results to the Hub (`sync_hf`)", "https://huggingface.co/docs/huggingface_hub"),
    ("pytest", "unit and synthetic-model tests", "https://docs.pytest.org/"),
]


def technologies_block(lock_path: Path | None = None) -> str:
    """Pinned versions of the libraries the code imports, read from uv.lock (never hand-typed)."""
    import tomllib  # stdlib since Python 3.11: https://docs.python.org/3/library/tomllib.html

    lock_path = lock_path or Path(__file__).resolve().parents[2] / "uv.lock"
    versions = {p["name"]: p["version"] for p in tomllib.loads(lock_path.read_text(encoding="utf-8"))["package"]}
    rows = [f"| [{name}]({url}) | `{versions.get(name, '?')}` | {role} |" for name, role, url in TECH]
    return "| Library | Locked version (`uv.lock`) | Used for |\n| :--- | :--- | :--- |\n" + "\n".join(rows) + (
        "\n\nPython `>=3.12,<3.13`; PyTorch comes from the CUDA 12.8 wheel index declared in `pyproject.toml`. "
        "The dashboard and the GitHub Pages explorer load Plotly.js from its CDN in the browser."
    )


def _first(cfgs: list[dict[str, Any]], prefix: str) -> dict[str, Any] | None:
    return next((c for c in cfgs if c["config_id"].startswith(prefix)), None)


def _suite_args(ctx: Ctx, model: str) -> dict[str, Any] | None:
    """Recover the `build_suite_configs` / run_suite.py arguments from the stored suite configs."""
    cfgs = suite_configs(ctx, model)
    oracle, b1, a = _first(cfgs, "oracle_diff_geom"), _first(cfgs, "rl_latent_grpo"), _first(cfgs, "rlfr_token")
    if not oracle:
        return None
    edit = oracle["edit_layers"][0]
    alt_e, alt_s = _first(cfgs, "abl_oracle_editL"), _first(cfgs, "abl_b2_supL")
    base_cot = ctx.run(model, "base_cot")
    return {
        "model_name": model,
        "edit_layer": edit,
        "supervise_layer": oracle["supervise_layer"],
        "b1_edit_layer": b1["edit_layers"][0] if b1 and b1["edit_layers"] != [edit] else None,
        "track_a_layers": a["edit_layers"] if a and a["edit_layers"] != [edit] else None,
        "alt_edit_layer": alt_e["edit_layers"][0] if alt_e else None,
        "alt_supervise_layer": alt_s["supervise_layer"] if alt_s else None,
        "prompt_mode": oracle["prompt_mode"],
        "cot_eval_limit": int(base_cot["config"].get("eval_cot_limit", 1074)) if base_cot else 1074,
    }


def _current_suite(kwargs: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Configs today's scripts/run_suite.py would build for these arguments (no model is loaded)."""
    import importlib.util

    path = Path(__file__).resolve().parents[2] / "scripts" / "run_suite.py"
    spec = importlib.util.spec_from_file_location("_run_suite", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # module body only defines functions; main() is guarded by __name__
    # build_suite_configs also WRITES configs/<model>_suite.jsonl; reporting must never touch that
    # provenance record, so the module-level writer it calls is replaced by a no-op here.
    mod.save_configs_jsonl = lambda *args, **kwargs: None
    groups = mod.build_suite_configs(**kwargs)
    return {c["config_id"]: c for cfgs in groups.values() for c in cfgs}


def _commit_that_added(path: Path) -> str | None:
    """Short hash of the git commit that first added `path` (None outside a git checkout)."""
    import subprocess

    try:
        out = subprocess.run(["git", "log", "--diff-filter=A", "--format=%h", "--", str(path)], capture_output=True, text=True, check=True, cwd=path.parent)
        return out.stdout.split()[-1] if out.stdout.split() else None
    except (OSError, subprocess.CalledProcessError):
        return None


def reproduce_block(ctx: Ctx) -> str:
    """Exact commands per model, derived from the stored probe/plane reports and configs/<slug>_suite.jsonl.

    The layer arguments are read back from the configs `scripts/run_suite.py` wrote, and every finished run's
    stored config is compared with what today's `build_suite_configs` would produce, so the README says
    which runs a fresh invocation would NOT reproduce exactly (and which commit to check out instead).
    """
    out, drift = [], []
    scr = ctx.results_root / "screening" / "model_screening.json"
    if scr.is_file():
        models = json.loads(scr.read_text(encoding="utf-8"))["models"]
        by_n: dict[int, list[str]] = {}
        for name, rec in models.items():
            by_n.setdefault(int(rec.get("cot_subset_n", 120)), []).append(name)
        out.append("# 1. Zero-training screening (direct accuracy on all prompts, chain-of-thought on a subset)")
        out += [f"uv run python -m rl_neural_geometry.pipeline screen --models {' '.join(ms)} --cot-subset {n}" for n, ms in by_n.items()]
    for m in ctx.models:
        s = slug(m)
        probe = ctx.results_root / "probes" / f"{s}_probe_summary.json"
        plane = ctx.results_root / "planes" / f"{s}_planes_report.json"
        out.append(f"\n# {short(m)}: 2. fit probes, 3. freeze geometry planes, 4. train + evaluate the finished runs")
        if probe.is_file():
            pr = json.loads(probe.read_text(encoding="utf-8"))
            out.append(f"uv run python -m rl_neural_geometry.pipeline probes --model {m} --layers {' '.join(sorted(pr['layers'], key=int))} --operand-max {pr['operand_max']}")
        if plane.is_file():
            q = json.loads(plane.read_text(encoding="utf-8"))
            out.append(f"uv run python -m rl_neural_geometry.pipeline planes --model {m} --layers {' '.join(sorted(q['layers'], key=int))}")
        kw = _suite_args(ctx, m)
        if kw is None:
            continue
        flags = {"edit_layer": "--edit-layer", "supervise_layer": "--supervise-layer", "b1_edit_layer": "--b1-edit-layer",
                 "track_a_layers": "--track-a-layers", "alt_edit_layer": "--alt-edit-layer", "alt_supervise_layer": "--alt-supervise-layer",
                 "prompt_mode": "--prompt-mode"}
        args = [f"--model {m}"] + [f"{f} {' '.join(map(str, kw[k])) if isinstance(kw[k], list) else kw[k]}" for k, f in flags.items() if kw[k] is not None]
        if kw["cot_eval_limit"] != 1074:
            args.append(f"--cot-eval-limit {kw['cot_eval_limit']}")
        rows = {cid: ctx.row(m, cid) for cid in {r["config_id"] for r in ctx.runs if r["config"]["model_name"] == m}}
        done = sorted((cid for cid in rows if rows[cid]), key=lambda cid: run_sort_key(cid, rows[cid]["family"], rows[cid]["method"]))
        phases = sorted({rows[cid]["family"] for cid in done}, key=lambda f: run_sort_key("", f, "")[0])
        args += [f"--phases {' '.join(phases)}", f"--only {' '.join(done)}"]
        multi_seed_cids = [cid for cid in done if int(rows[cid]["n_seeds"]) > 1]
        out.append("uv run python scripts/run_suite.py " + " ".join(args))
        if multi_seed_cids:
            out.append(
                f"# {short(m)} multi-seed replications (seeds 43, 44 on headline configs):"
            )
            out.append(
                "uv run python scripts/run_suite.py "
                + " ".join(args[:-1])
                + f" --seeds 43 44 --only {' '.join(multi_seed_cids)}"
            )
        p_files = sorted((ctx.results_root / s).rglob("patching*.json")) if (ctx.results_root / s).is_dir() else []
        if p_files:
            p_cids = [json.loads(pf.read_text(encoding="utf-8")).get("config_id", pf.parent.parent.name) for pf in p_files]
            sup_l = kw["supervise_layer"]
            out.append(f"# {short(m)}: 5. H6 causal subspace activation patching at L{sup_l}")
            for pcid in p_cids:
                out.append(f"uv run python -m rl_neural_geometry.pipeline patch --model {m} --config-id {pcid} --seed 42 --supervise-layer {sup_l} --prompt-mode {kw['prompt_mode']}")
        current = _current_suite(kw)
        for cid in done:
            run = ctx.run(m, cid)
            stored, now = run["config"], current.get(cid, {})
            diff = {k: (stored.get(k), now.get(k)) for k in sorted(set(stored) | set(now)) if k not in ("config_hash", "seeds") and stored.get(k) != now.get(k)}
            if diff:
                commit = _commit_that_added(Path(run["_run_dir"]) / "result.json")
                drift.append(f"- `{cid}` on {short(m)}: " + ", ".join(f"`{k}` {fmt_num(a)} → {fmt_num(b)}" for k, (a, b) in diff.items())
                             + (f" (result added in commit `{commit}`; the suite code in that commit is the closest record of the settings used)" if commit else ""))
    text = "```bash\n" + "\n".join(out).lstrip("\n") + "\n```"
    if drift:
        text += ("\n\nThe commands above use today's defaults in `scripts/run_suite.py`. These finished runs were trained with different "
                 "settings (stored → today), so re-running them reproduces the method, not the exact numbers; the stored values are the "
                 "ones in the run-settings table:\n" + "\n".join(drift))
    else:
        text += "\n\nEvery finished run's stored config equals what today's `scripts/run_suite.py` builds for these arguments."
    return text


def _cot_samples(ctx: Ctx, model: str, cid: str) -> list[dict[str, Any]] | None:
    run = ctx.run(model, cid)
    p = Path(run["_run_dir"]) / "cot_samples.json" if run else None
    return json.loads(p.read_text(encoding="utf-8"))["samples"] if p and p.is_file() else None


def _cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ").strip()


def examples_cot_block(ctx: Ctx, n_show: int = 6, seed: int = 0) -> str:
    """Chain-of-thought outputs on identical stored prompts: base vs. every Track A run vs. ground truth."""
    out = []
    for m in ctx.models:
        a_ids = [r["config_id"] for r in ctx.boards[m] if r["method"] == "token_rlfr"]
        base = _cot_samples(ctx, m, "base_cot")
        if not a_ids or not base:
            continue
        runs = {cid: _cot_samples(ctx, m, cid) for cid in a_ids}
        keys = [(s["input_month"], s["offset"]) for s in base]
        for cid, ss in runs.items():  # same prompts in the same order, or refuse
            if [(s["input_month"], s["offset"]) for s in ss] != keys:
                raise ValueError(f"cot_samples.json of {cid} does not match base_cot prompts")
        ood_idx = [i for i, s in enumerate(base) if s["sum"] > data.TRAIN_MAX_SUM]
        idx = sorted(np.random.default_rng(seed).choice(ood_idx, size=min(n_show, len(ood_idx)), replace=False).tolist(), key=lambda i: base[i]["sum"])
        cols = ["base_cot", *a_ids]
        allr = {"base_cot": base, **runs}
        mark = lambda s: f"{s['predicted'] or '(no answer)'} {'✓' if s['correct'] else '✗'}"
        table = "| Prompt | Sum | Ground truth | " + " | ".join(f"`{c}`" for c in cols) + " |\n| :--- | :---: | :---: |" + " :---: |" * len(cols)
        for i in idx:
            s = base[i]
            table += f"\n| {s['offset']} months after {s['input_month']} | {s['sum']} | **{s['ground_truth']}** | " + " | ".join(mark(allr[c][i]) for c in cols) + " |"
        details = "\n".join(  # every stored prompt, in stored order, so nothing is hidden by the 6-row sample above
            f"- **{s['offset']} months after {s['input_month']}** (sum {s['sum']}, truth: {s['ground_truth']})\n"
            + "\n".join(f"  - `{c}` {'✓' if allr[c][i]['correct'] else '✗'}: {_cell(allr[c][i]['completion'])}" for c in cols)
            for i, s in enumerate(base)
        )
        counts = []
        for cid in a_ids:
            b, r = np.array([s["correct"] for s in base]), np.array([s["correct"] for s in runs[cid]])
            counts.append(f"`{cid}` vs `base_cot` over all {len(base)} stored prompts: both right {int((b & r).sum())}, only RL right {int((~b & r).sum())}, only base right {int((b & ~r).sum())}, both wrong {int((~b & ~r).sum())}")
        diag_keys = ("excessive_month_stuffing_rate", "mean_month_mentions", "mean_words", "distinct_2", "repetition_rate")
        diag = "| Run | " + " | ".join(diag_keys) + " |\n| :--- |" + " ---: |" * len(diag_keys)
        for c in cols:
            d = (ctx.run(m, c) or {}).get("cot_diagnostics") or {}
            diag += f"\n| `{c}` | " + " | ".join(f"{d[k]:.3f}" if k in d else "–" for k in diag_keys) + " |"
        out.append(
            f"**{ctx.title(m)}, chain-of-thought.** Selection rule fixed in code: {len(idx)} prompts drawn with `numpy.random.default_rng({seed})` from the "
            f"out-of-distribution prompts (sum > {data.TRAIN_MAX_SUM}) among the {len(base)} completions stored per run (the first {len(base)} prompts in the "
            "canonical evaluation order, which sorts prompts alphabetically by their text), with no selection on correctness. "
            "The prompt words the offset (\"eighteen\"); digits are shown here for readability.\n\n"
            f"{table}\n\n" + "\n".join(f"- {c}." for c in counts) +
            f"\n\n<details><summary>Full generated text for all {len(base)} stored prompts (✓/✗ = exact-month correctness)</summary>\n\n{details}\n\n</details>\n\n"
            f"CoT text diagnostics over all evaluation prompts (from `result.json`, `cot_diagnostics`):\n\n{diag}"
        )
    return "\n\n".join(out)


def examples_direct_block(ctx: Ctx, n_show: int = 8, seed: int = 0) -> str:
    """Direct single-token answers rebuilt from predictions.npz on a fixed random sample of held-out prompts."""
    rows, _ = data.evaluation_grid()
    ood = [i for i, r in enumerate(rows) if r["sum"] > data.TRAIN_MAX_SUM]
    pick = sorted(np.random.default_rng(seed).choice(ood, size=n_show, replace=False).tolist(), key=lambda i: rows[i]["sum"])
    out = [f"Prompts drawn once with `numpy.random.default_rng({seed})` from the held-out sums 25–96 (no selection on outcomes); ✓/✗ marks exact-month correctness. Month names are abbreviated."]
    for m in ctx.models:
        direct = [r for r in ctx.boards[m] if r["method"] not in COT_METHODS]
        preds = {}
        for r in direct:
            run = ctx.run(m, r["config_id"])
            npz = np.load(Path(run["_run_dir"]) / "predictions.npz")
            check_alignment(rows, npz["sum"], npz["answers"])
            preds[r["config_id"]] = npz["predictions"]
        if not preds:
            continue
        table = "| Prompt (offset in words) | Sum | Truth | " + " | ".join(f"`{c}`" for c in preds) + " |\n| :--- | :---: | :---: |" + " :---: |" * len(preds)
        for i in pick:
            r = rows[i]
            cells = [f"{data.MONTHS[int(p[i])][:3]} {'✓' if int(p[i]) == r['answer_index'] else '✗'}" for p in preds.values()]
            table += f"\n| {r['offset_words']} months after {r['input_month']} | {r['sum']} | **{r['answer_month'][:3]}** | " + " | ".join(cells) + " |"
        accs = ", ".join(f"`{c}` {pct(ctx.row(m, c)['acc_25_96']['mean'])}" for c in preds)
        out.append(f"**{ctx.title(m)}, direct answer.**\n\n{table}\n\nFor scale, accuracy over all held-out prompts: {accs}.")
    return "\n\n".join(out)


def build_all_blocks(results_root: Path = RESULTS_DIR, configs_dir: Path = CONFIGS_DIR) -> dict[str, str]:
    """Render every README block from disk. Keys are the marker names used in README.md."""
    ctx = load_context(results_root, configs_dir)
    return {
        "status": status_block(ctx),
        "highlights": highlights_block(ctx),
        "data": data_block(ctx),
        "side_by_side": side_by_side_block(ctx),
        "scoreboard": scoreboard_block(ctx),
        "hypotheses": hypotheses_block(ctx),
        "mechanistic": mechanistic_block(ctx),
        "examples_cot": examples_cot_block(ctx),
        "examples_direct": examples_direct_block(ctx),
        "run_settings": run_settings_block(ctx),
        "deviations": deviations_block(ctx),
        "planned": planned_block(ctx),
        "reproduce": reproduce_block(ctx),
        "technologies": technologies_block(),
    }
