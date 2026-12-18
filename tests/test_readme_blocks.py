"""Tests for the auto-generated README blocks (no GPU, no model loading).

Global context: every number in README.md must come from results/ via
`scripts/build_reports.py`; these tests pin the marker mechanics, the table
arithmetic, the example-alignment guard, the paired-bootstrap CI and the README
hygiene rules (no hand-typed numbers outside generated blocks, no broken links).
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest

from rl_neural_geometry import evaluate
from rl_neural_geometry import readme_blocks as rb

README = Path(__file__).resolve().parents[1] / "README.md"


def _row(cid: str, acc: float, delta: float | None = None, p_holm: float | None = None, family: str = "main_b1") -> dict:
    """Minimal synthetic scoreboard row with the fields the block builders read."""
    bands = {k: {"mean": acc, "std": 0.0} for k in ("acc_2_24", "acc_25_48", "acc_49_96", "acc_25_96", "acc_37_96", "acc_2_96")}
    row = {
        "config_id": cid, "family": family, "method": "base_direct" if family == "base" else "latent_action_grpo",
        "model_name": "org/Toy-1B", "uses_output_labels": False, "n_seeds": 1, "seeds": [42],
        "pooled_ood_ci": {"mean": acc, "ci_low": acc - 0.02, "ci_high": acc + 0.02, "n": 864},
        "mcnemar_vs_base": None, "delta_vs_base_ci": None, "base_ref": None,
        "r2_month_p12_ood": 0.5, "ppl_mean": 10.0, "cot_format_rate": None, **bands,
    }
    if delta is not None:
        row["mcnemar_vs_base"] = {"delta": delta, "p_value": p_holm, "p_holm": p_holm}
        row["delta_vs_base_ci"] = {"delta": delta, "ci_low": delta - 0.03, "ci_high": delta + 0.03, "n": 864}
        row["base_ref"] = "base_direct"
    return row


def test_replace_block_is_idempotent_and_preserves_outside_text():
    text = "intro\n<!-- BEGIN:x -->\nold\n<!-- END:x -->\noutro"
    once = rb.replace_block(text, "x", "new content")
    assert once == rb.replace_block(once, "x", "new content")
    assert once.startswith("intro\n<!-- BEGIN:x -->") and once.endswith("<!-- END:x -->\noutro")
    assert "old" not in once and "new content" in once


def test_replace_block_fills_freshly_added_empty_markers():
    text = "a\n<!-- BEGIN:x -->\n<!-- END:x -->\nb"
    assert rb.replace_block(text, "x", "filled") == "a\n<!-- BEGIN:x -->\nfilled\n<!-- END:x -->\nb"


def test_building_blocks_never_rewrites_suite_configs():
    """Regression: the reproduce block calls run_suite.build_suite_configs, which writes configs/ files."""
    configs = sorted((Path(__file__).resolve().parents[1] / "configs").glob("*_suite.jsonl"))
    if not configs:
        pytest.skip("no suite configs in this checkout")
    before = {p: p.read_bytes() for p in configs}
    rb.build_all_blocks()
    assert {p: p.read_bytes() for p in configs} == before


def test_explorer_json_is_strict_json_without_nan(tmp_path):
    """Browsers' JSON.parse rejects NaN/Infinity, which broke the GitHub Pages explorer."""
    import json

    from rl_neural_geometry import viz

    run_dir = tmp_path / "results" / "m" / "c" / "seed_0"
    run_dir.mkdir(parents=True)
    (run_dir / "result.json").write_text(
        '{"config_id": "c", "seed": 0, "config": {"method": "base_direct", "family": "base", "model_name": "m"},'
        ' "bands": {"spread_ratio": NaN}, "per_sum": [Infinity, 1.0]}',
        encoding="utf-8",
    )
    viz.build_github_pages_site(tmp_path / "results", tmp_path / "docs")
    text = (tmp_path / "docs" / "data" / "explorer_data.json").read_text(encoding="utf-8")
    json.loads(text, parse_constant=lambda c: pytest.fail(f"non-standard JSON constant {c}"))


def test_replace_block_missing_marker_raises():
    with pytest.raises(KeyError):
        rb.replace_block("no markers here", "x", "content")


def test_find_hand_typed_numbers_ignores_blocks_code_and_model_names():
    text = (
        "Qwen3.5-2B gets 12.5% and +3.0 pp (p = 0.01) here.\n"
        "<!-- BEGIN:x -->\n99.9% inside block\n<!-- END:x -->\n"
        "`uv sync --python 3.12` and https://arxiv.org/abs/2611.26832 are fine.\n"
        "```\nprint(0.25)\n```\n"
        "[arXiv:2611.26832](x) and [doi:10.1007/BF02289451](y) are citation identifiers.\n"
    )
    assert rb.find_hand_typed_numbers(text) == ["12.5%", "+3.0 pp", "p = 0.01"]


def test_verdict_uses_holm_alpha_and_sign():
    assert rb.verdict(_row("a", 0.3, delta=0.10, p_holm=0.001)).startswith("▲")
    assert rb.verdict(_row("b", 0.1, delta=-0.10, p_holm=0.001)).startswith("▼")
    assert rb.verdict(_row("c", 0.2, delta=0.10, p_holm=0.02)).startswith("≈")
    assert rb.verdict(_row("base_direct", 0.2, family="base")) == "reference"


def test_side_by_side_cells_match_scoreboard_values():
    base = _row("base_direct", 0.20, family="base")
    run = _row("rl_latent_grpo_g12", 0.32, delta=0.12, p_holm=1e-6)
    md = rb.side_by_side_table([base, run])
    assert "+12.0" in md  # 25-96 delta in percentage points
    assert "[+9.0, +15.0]" in md  # paired CI from delta_vs_base_ci
    assert "1.0e-06" in md and "▲" in md


def test_direct_example_alignment_guard_detects_mismatch():
    rows = [{"sum": 30, "answer_index": 5}, {"sum": 31, "answer_index": 6}]
    rb.check_alignment(rows, np.array([30, 31]), np.array([5, 6]))  # aligned: no error
    with pytest.raises(ValueError):
        rb.check_alignment(rows, np.array([31, 30]), np.array([6, 5]))


def test_paired_bootstrap_delta_ci_brackets_true_difference():
    rng = np.random.default_rng(0)
    a = rng.random(864) < 0.40
    b = rng.random(864) < 0.20
    ci = evaluate.paired_bootstrap_delta_ci(a, b)
    assert ci["ci_low"] < ci["delta"] < ci["ci_high"]
    assert ci["ci_low"] < 0.20 < ci["ci_high"]  # true difference of the generating rates


def test_published_base_line_compares_every_band_and_names_precision():
    ours = {k: {"accuracy": a} for k, a in {"2-96": 0.263, "2-24": 0.590, "25-48": 0.083, "49-96": 0.233}.items()}
    line = rb.published_base_line("meta-llama/Llama-3.1-8B", ours, "4-bit NF4")
    assert "below the published base on every band" in line
    assert "59.0% vs. 79.0%" in line and "8.3% vs. 22.9%" in line  # ours vs. Todd et al. Table 1
    assert "4-bit NF4" in line and "bf16" in line and "arxiv.org/abs/2611.26832" in line
    assert rb.published_base_line("org/Toy-1B", ours, "bf16") is None  # no published reference: no line


def test_task_ce_baseline_is_not_coloured_as_untrained_base():
    """'baseline_task_ce_*' starts with 'base' but is a trained, label-using run; it must get its own colour."""
    from rl_neural_geometry import reporting, viz

    assert reporting._color_for("base_direct", "base_direct") == viz.PALETTE["base"]
    assert reporting._color_for("baseline_task_ce_r1", "task_ce") == viz.PALETTE["task_ce"]


def test_runs_of_one_method_get_distinct_line_styles_per_geometry_target():
    """Same-method runs share a colour, so the geometry target must set the line style (and marker)."""
    from rl_neural_geometry import reporting

    styles = {cid: reporting._line_style(cid) for cid in ("rl_latent_grpo_g1", "rl_latent_grpo_g12", "rl_latent_grpo_g2", "base_direct", "base_cot")}
    assert len(set(styles.values())) == 5  # all five distinguishable
    assert styles["base_direct"][0] == "--"  # untrained references stay dashed


def test_readme_has_no_hand_typed_numbers_outside_generated_blocks():
    assert README.is_file()
    assert rb.find_hand_typed_numbers(README.read_text(encoding="utf-8")) == []


def test_readme_relative_links_point_to_existing_files():
    text = README.read_text(encoding="utf-8")
    targets = re.findall(r"\]\((?!https?://|#|mailto:)([^)\s]+)\)", text) + re.findall(r'src="(?!https?://)([^"]+)"', text)
    missing = [t for t in targets if not (README.parent / t.split("#")[0]).exists()]
    assert missing == []


def test_multiseed_delta_matches_mean_accuracy_and_run_settings_deduplicated():
    """Guard against seed-42 delta diverging from 3-seed mean accuracy or duplicate rows in run_settings."""
    ctx = rb.load_context()
    for m, rows in ctx.boards.items():
        by_id = {r["config_id"]: r for r in rows}
        for r in rows:
            if r.get("base_ref") and r.get("mean_delta_25_96") is not None:
                base = by_id[r["base_ref"]]
                expected = r["acc_25_96"]["mean"] - base["acc_25_96"]["mean"]
                assert abs(r["mean_delta_25_96"] - expected) < 1e-9, (m, r["config_id"])
                assert abs(rb.delta(r) - expected) < 1e-9
    rs = rb.run_settings_block(ctx)
    # Within each model table, every config_id appears at most once (seeds are grouped into one column).
    for section in rs.split("#### ")[1:]:
        cids = re.findall(r"^\| `([^`]+)` \|", section, flags=re.M)
        assert len(cids) == len(set(cids)), f"duplicate config rows in run_settings: {cids}"


def test_readme_never_mentions_antigravity():
    assert "antigravity" not in README.read_text(encoding="utf-8").lower()
