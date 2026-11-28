"""Real-time local training metrics dashboard (FastAPI + live Plotly telemetry).

Launch via:
    uv run python -m rl_neural_geometry.dashboard --port 8765
Monitors all `results/**/telemetry.jsonl` and `results/**/result.json` streams live
during training, rendering reward, KL divergence, Procrustes R^2, spread ratio, and
measured vs. idealized 12-month circular geometry.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.responses import HTMLResponse

from .config import RESULTS_DIR


def create_app(results_root: Path = RESULTS_DIR) -> FastAPI:
    app = FastAPI(title="RL Neural Geometry — Live Training Monitor")
    root = Path(results_root)

    @app.get("/api/runs")
    def list_runs() -> dict[str, Any]:
        runs = []
        if not root.exists():
            return {"runs": runs}
        for tel in sorted(root.rglob("telemetry.jsonl")):
            rel = str(tel.parent.relative_to(root)).replace("\\", "/")
            rows = []
            for line in tel.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    try:
                        rows.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
            res_file = tel.parent / "result.json"
            result_summary = None
            if res_file.is_file():
                try:
                    data = json.loads(res_file.read_text(encoding="utf-8"))
                    result_summary = {
                        "bands": data.get("bands"),
                        "config_id": data.get("config_id"),
                        "seed": data.get("seed"),
                    }
                except json.JSONDecodeError:
                    pass
            runs.append(
                {
                    "run_id": rel,
                    "n_points": len(rows),
                    "latest": rows[-1] if rows else None,
                    "history": rows,
                    "result": result_summary,
                }
            )
        return {"runs": runs}

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>RL from Neural Geometry — Live Monitor</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
  body { font-family: Inter, system-ui, sans-serif; background: #0d1117; color: #e6edf3; margin: 0; padding: 20px; }
  h1 { margin: 0 0 8px 0; font-size: 1.4rem; color: #58a6ff; }
  .sub { color: #8b949e; margin-bottom: 18px; font-size: 0.9rem; }
  .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr)); gap: 16px; }
  .card { background: #161b22; border: 1px solid #30363d; border-radius: 10px; padding: 14px; }
  table { width: 100%; border-collapse: collapse; font-size: 0.85rem; margin-top: 12px; }
  th, td { padding: 6px 10px; border-bottom: 1px solid #21262d; text-align: left; }
  th { color: #8b949e; }
  .badge { background: #238636; color: #fff; border-radius: 999px; padding: 2px 8px; font-size: 0.75rem; }
</style>
</head>
<body>
  <h1>RL from Neural Geometry — Real-Time Training Dashboard</h1>
  <div class="sub">Auto-refreshes every 2.5s from <code>results/**/telemetry.jsonl</code> · Months-in-a-Year Circular Loop</div>
  <div class="grid">
    <div class="card"><div id="rewardChart" style="height:320px;"></div></div>
    <div class="card"><div id="r2Chart" style="height:320px;"></div></div>
    <div class="card"><div id="klChart" style="height:300px;"></div></div>
    <div class="card"><div id="spreadChart" style="height:300px;"></div></div>
  </div>
  <div class="card" style="margin-top:16px;">
    <strong>Active &amp; Completed Runs</strong>
    <table id="runsTable"><thead><tr>
      <th>Run</th><th>Step</th><th>Reward</th><th>Ring R²</th><th>Spread</th><th>KL</th><th>OOD 25–96 Acc</th>
    </tr></thead><tbody></tbody></table>
  </div>
<script>
const layoutBase = (title, ytitle) => ({
  title: { text: title, font: { color: '#e6edf3', size: 14 } },
  paper_bgcolor: '#161b22', plot_bgcolor: '#0d1117',
  font: { color: '#c9d1d9' }, margin: { t: 40, r: 16, b: 40, l: 52 },
  xaxis: { title: 'Step', gridcolor: '#21262d' },
  yaxis: { title: ytitle, gridcolor: '#21262d' },
  legend: { orientation: 'h', y: -0.22 }
});

async function refresh() {
  const res = await fetch('/api/runs');
  const data = await res.json();
  const rewardTraces = [], r2Traces = [], klTraces = [], spreadTraces = [];
  const tbody = document.querySelector('#runsTable tbody');
  tbody.innerHTML = '';
  for (const run of data.runs) {
    const steps = run.history.map(h => h.step);
    rewardTraces.push({ x: steps, y: run.history.map(h => h.reward), name: run.run_id, mode: 'lines+markers' });
    r2Traces.push({ x: steps, y: run.history.map(h => h.mean_ring_r2), name: run.run_id, mode: 'lines+markers' });
    klTraces.push({ x: steps, y: run.history.map(h => h.kl ?? null), name: run.run_id, mode: 'lines+markers' });
    spreadTraces.push({ x: steps, y: run.history.map(h => h.mean_spread_ratio ?? null), name: run.run_id, mode: 'lines+markers' });
    const l = run.latest || {};
    const ood = run.result?.bands?.['25-96']?.accuracy;
    const tr = document.createElement('tr');
    tr.innerHTML = `<td>${run.run_id}</td><td>${l.step ?? '-'}</td>` +
      `<td>${l.reward != null ? l.reward.toFixed(4) : '-'}</td>` +
      `<td>${l.mean_ring_r2 != null ? l.mean_ring_r2.toFixed(3) : '-'}</td>` +
      `<td>${l.mean_spread_ratio != null ? l.mean_spread_ratio.toFixed(3) : '-'}</td>` +
      `<td>${l.kl != null ? l.kl.toFixed(4) : '-'}</td>` +
      `<td>${ood != null ? '<span class="badge">' + (100*ood).toFixed(1) + '%</span>' : 'running'}</td>`;
    tbody.appendChild(tr);
  }
  Plotly.react('rewardChart', rewardTraces, layoutBase('Scalar Geometric Reward', 'Reward'));
  Plotly.react('r2Chart', r2Traces, layoutBase('Circular Geometry Procrustes R²', 'Mean Ring R²'));
  Plotly.react('klChart', klTraces, layoutBase('KL Divergence from Base Policy', 'KL'));
  Plotly.react('spreadChart', spreadTraces, layoutBase('Within-Class Spread Ratio (σ / σ₀)', 'σ / σ₀'));
}
refresh();
setInterval(refresh, 2500);
</script>
</body>
</html>"""

    return app


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--results", default=str(RESULTS_DIR))
    args = parser.parse_args()
    import uvicorn

    uvicorn.run(create_app(Path(args.results)), host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
