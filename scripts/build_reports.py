"""One command that regenerates every table and figure from results/ (CPU only).

Usage:
    uv run python scripts/build_reports.py            # rebuild scoreboards, figures, site, README blocks
    uv run python scripts/build_reports.py --check    # exit 1 if README.md would change (CI-style check)

Global context: training (`scripts/run_suite.py`) writes per-run `result.json` files; this script
turns them into (1) per-model scoreboards and figures plus the GitHub Pages explorer data via
`reporting.regenerate_figures_and_site`, (2) the screening figure, (3) the summary graphics
(GIF flipbooks, X/Twitter overview, poster, architecture, Δ-vs-base plot) and (4) every
auto-generated block inside README.md. No model is loaded and the GPU is hidden from torch.
"""
from __future__ import annotations

import os

# Hide all CUDA devices BEFORE importing torch (imported transitively by the package), so this
# reporting step can never allocate GPU memory. "-1" is an invalid device index, so no device is
# visible; an empty string does not work on Windows, where it unsets the variable.
# https://docs.nvidia.com/cuda/cuda-c-programming-guide/#env-vars
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import argparse  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

from rl_neural_geometry import paper_artifacts, readme_blocks, reporting, summary_figures, viz  # noqa: E402
from rl_neural_geometry.config import REPO_ROOT, RESULTS_DIR  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="only report whether README.md is up to date")
    args = ap.parse_args()
    readme = REPO_ROOT / "README.md"

    if args.check:
        blocks = readme_blocks.build_all_blocks()
        old = readme.read_text(encoding="utf-8")
        new = old
        for name, content in blocks.items():
            new = readme_blocks.replace_block(new, name, content)
        print("README.md is up to date" if new == old else "README.md is STALE: run scripts/build_reports.py")
        return int(new != old)

    models = sorted({r["config"]["model_name"] for r in reporting.load_all_results()})
    for m in models:  # 1. per-model scoreboards, figures, explorer site
        reporting.regenerate_figures_and_site(model_filter=m)
        print(f"[build_reports] scoreboard + figures: {m}", flush=True)
    screening = RESULTS_DIR / "screening" / "model_screening.json"
    if screening.is_file():  # 2. zero-training screening figure
        viz.plot_screening_layers(screening, RESULTS_DIR / "figures" / "screening_layers.png")
    ctx = readme_blocks.load_context()  # reload: scoreboards were just rewritten
    for p in summary_figures.build_summary_figures(ctx, RESULTS_DIR / "figures" / "summary"):  # 3. summary graphics
        print(f"[build_reports] wrote {p.relative_to(REPO_ROOT)}", flush=True)
    for p in paper_artifacts.build_paper_figures(ctx):  # 3b. dedicated NeurIPS paper figures
        print(f"[build_reports] wrote {p.relative_to(REPO_ROOT)}", flush=True)
    m_tex = paper_artifacts.write_paper_macros(ctx)  # 3c. LaTeX macros from results/
    t_tex = paper_artifacts.write_paper_tables(ctx)  # 3d. LaTeX booktabs tables from results/
    print(f"[build_reports] wrote {m_tex.relative_to(REPO_ROOT)} & {t_tex.relative_to(REPO_ROOT)}", flush=True)
    changed = readme_blocks.update_readme(readme, readme_blocks.build_all_blocks())  # 4. README blocks
    print(f"[build_reports] README.md {'updated' if changed else 'already up to date'}", flush=True)
    loose = readme_blocks.find_hand_typed_numbers(readme.read_text(encoding="utf-8"))
    if loose:
        print(f"[build_reports] WARNING: numbers outside generated blocks: {loose}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
