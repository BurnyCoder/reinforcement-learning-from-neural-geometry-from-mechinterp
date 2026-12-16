"""Unit tests for script-generated LaTeX macros, booktabs tables, and paper figures (CPU-only).

Global context: ensures `src/rl_neural_geometry/paper_artifacts.py` emits valid TeX command
names (strictly alphabetic), zero NaN/Infinity tokens, and numbers that match `results/`.
"""
from __future__ import annotations

import re
from pathlib import Path

from rl_neural_geometry import paper_artifacts as pa
from rl_neural_geometry import readme_blocks as rb


def test_macro_names_strictly_alphabetic_and_no_nan(tmp_path: Path):
    ctx = rb.load_context()
    m_path = pa.write_paper_macros(ctx, tmp_path / "macros.tex")
    t_path = pa.write_paper_tables(ctx, tmp_path / "tables.tex")
    m_text = m_path.read_text(encoding="utf-8")
    t_text = t_path.read_text(encoding="utf-8")

    # Every \newcommand name must consist strictly of ASCII letters (valid TeX csname)
    names = re.findall(r"\\newcommand\{\\([^}]+)\}", m_text)
    assert len(names) > 40
    assert all(re.fullmatch(r"[A-Za-z]+", n) for n in names)
    assert len(names) == len(set(names)), "duplicate LaTeX macro emitted"

    # Zero raw NaN or inf strings in generated TeX
    for label, txt in (("macros", m_text), ("tables", t_text)):
        assert not re.search(r"\bnan\b|\binf\b", txt, flags=re.I), f"NaN/inf leaked into {label}.tex"

    # Spot-check that Llama primary winner macro matches scoreboard exactly
    llama_row = ctx.row("meta-llama/Llama-3.1-8B", "rl_es_geom_g2")
    if llama_row is not None:
        expected = f"{100.0 * llama_row['acc_25_96']['mean']:.1f}\\%"
        assert f"\\newcommand{{\\LlamaEsGtwoOOD}}{{{expected}}}" in m_text


def test_paper_figures_render_cleanly(tmp_path: Path):
    ctx = rb.load_context()
    paths = pa.build_paper_figures(ctx, tmp_path)
    assert len(paths) >= 2
    for p in paths:
        assert p.is_file() and p.stat().st_size > 10_000
