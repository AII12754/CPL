"""Web dashboard for monitoring the CPL inference cluster.

Provides a self-contained FastAPI application with an embedded HTML/JS
dashboard that displays:

* Real-time metrics (throughput, latency, token counts)
* Worker health status
* Pipeline stage visualization
* Request queue status
* Thinking chain viewer
"""

from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse

if TYPE_CHECKING:
    from cpl.config import CPLConfig

logger = logging.getLogger(__name__)


def create_dashboard_app(
    config: "CPLConfig",
    get_metrics: Callable[[], dict],
    get_worker_health: Optional[Callable[[], List[dict]]] = None,
    get_batch_stats: Optional[Callable[[], dict]] = None,
    get_prefix_cache_stats: Optional[Callable[[], dict]] = None,
) -> FastAPI:
    """Create a FastAPI app for the monitoring dashboard.

    Parameters
    ----------
    config : CPLConfig
    get_metrics : callable
        Returns a metrics snapshot dict.
    get_worker_health : callable, optional
        Returns a list of worker health dicts.
    get_batch_stats : callable, optional
        Returns continuous batching stats.
    get_prefix_cache_stats : callable, optional
        Returns prefix cache stats.
    """
    app = FastAPI(title="CPL Dashboard", version="0.1.0")

    @app.get("/", response_class=HTMLResponse)
    async def dashboard_page():
        return _DASHBOARD_HTML

    @app.get("/api/metrics")
    async def api_metrics():
        return JSONResponse(get_metrics())

    @app.get("/api/workers")
    async def api_workers():
        if get_worker_health:
            return JSONResponse(get_worker_health())
        return JSONResponse([])

    @app.get("/api/batch")
    async def api_batch():
        if get_batch_stats:
            return JSONResponse(get_batch_stats())
        return JSONResponse({})

    @app.get("/api/cache")
    async def api_cache():
        if get_prefix_cache_stats:
            return JSONResponse(get_prefix_cache_stats())
        return JSONResponse({})

    @app.get("/api/config")
    async def api_config():
        return JSONResponse({
            "model": config.model.model_name_or_path,
            "num_stages": config.pipeline.num_stages,
            "speculative_enabled": config.speculative.enabled,
            "kv_cache_quantize": config.kv_cache.quantize,
            "prefix_cache_enabled": config.prefix_cache.enabled,
            "p2p_enabled": config.p2p.enabled,
        })

    return app


def run_dashboard(
    config: "CPLConfig",
    get_metrics: Callable[[], dict],
    **kwargs,
) -> None:
    """Start the dashboard on ``config.serving.monitor_port`` in a thread."""
    import threading

    import uvicorn

    app = create_dashboard_app(config, get_metrics, **kwargs)
    port = config.serving.monitor_port

    def _run():
        uvicorn.run(app, host="0.0.0.0", port=port, log_level="warning")

    t = threading.Thread(target=_run, daemon=True, name="cpl-dashboard")
    t.start()
    logger.info("Dashboard started at http://0.0.0.0:%d", port)


# ── Embedded HTML Dashboard ─────────────────────────────────────────────────

_DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>CPL Dashboard</title>
<style>
  :root {
    --bg: #0f172a; --surface: #1e293b; --border: #334155;
    --text: #e2e8f0; --text2: #94a3b8; --accent: #38bdf8;
    --green: #4ade80; --red: #f87171; --yellow: #fbbf24;
  }
  * { margin: 0; padding: 0; box-sizing: border-box; }
  body {
    font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, monospace;
    background: var(--bg); color: var(--text);
    padding: 20px; min-height: 100vh;
  }
  h1 { font-size: 1.5rem; margin-bottom: 4px; }
  .subtitle { color: var(--text2); font-size: 0.85rem; margin-bottom: 20px; }
  .grid {
    display: grid; gap: 16px;
    grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
  }
  .card {
    background: var(--surface); border: 1px solid var(--border);
    border-radius: 12px; padding: 20px;
  }
  .card h2 {
    font-size: 0.9rem; color: var(--text2); text-transform: uppercase;
    letter-spacing: 0.05em; margin-bottom: 12px;
  }
  .metric { font-size: 2rem; font-weight: 700; color: var(--accent); }
  .metric-label { color: var(--text2); font-size: 0.8rem; margin-top: 2px; }
  .metric-row {
    display: flex; justify-content: space-between; align-items: baseline;
    padding: 6px 0; border-bottom: 1px solid var(--border);
  }
  .metric-row:last-child { border-bottom: none; }
  .status-dot {
    display: inline-block; width: 8px; height: 8px; border-radius: 50%;
    margin-right: 6px;
  }
  .status-ok { background: var(--green); }
  .status-warn { background: var(--yellow); }
  .status-err { background: var(--red); }
  .worker-card {
    background: var(--bg); border: 1px solid var(--border);
    border-radius: 8px; padding: 12px; margin-bottom: 8px;
  }
  .pipeline-bar {
    display: flex; gap: 4px; margin-top: 8px;
  }
  .stage-block {
    flex: 1; height: 32px; border-radius: 6px; display: flex;
    align-items: center; justify-content: center; font-size: 0.75rem;
    font-weight: 600;
  }
  .tag {
    display: inline-block; padding: 2px 8px; border-radius: 4px;
    font-size: 0.7rem; font-weight: 500;
  }
  .tag-on { background: #065f46; color: var(--green); }
  .tag-off { background: #451a03; color: var(--yellow); }
  footer {
    text-align: center; color: var(--text2); font-size: 0.75rem;
    margin-top: 30px; padding-top: 16px; border-top: 1px solid var(--border);
  }
</style>
</head>
<body>

<h1>CPL Inference Dashboard</h1>
<p class="subtitle">CPU Pipeline-parallel LLM Inference — <span id="model-name">loading…</span></p>

<div class="grid">
  <!-- Throughput -->
  <div class="card">
    <h2>Throughput</h2>
    <div class="metric" id="decode-tps">—</div>
    <div class="metric-label">decode tokens/sec (avg)</div>
    <div style="margin-top:12px">
      <div class="metric" id="prefill-tps" style="font-size:1.4rem">—</div>
      <div class="metric-label">prefill tokens/sec (avg)</div>
    </div>
  </div>

  <!-- Request Stats -->
  <div class="card">
    <h2>Requests</h2>
    <div class="metric-row">
      <span>Total</span><span id="total-req">0</span>
    </div>
    <div class="metric-row">
      <span>Prompt Tokens</span><span id="prompt-tok">0</span>
    </div>
    <div class="metric-row">
      <span>Generated Tokens</span><span id="gen-tok">0</span>
    </div>
    <div class="metric-row">
      <span>Uptime</span><span id="uptime">0s</span>
    </div>
  </div>

  <!-- Pipeline -->
  <div class="card">
    <h2>Pipeline</h2>
    <div class="metric-row">
      <span>Stages</span><span id="num-stages">—</span>
    </div>
    <div id="pipeline-viz" class="pipeline-bar"></div>
    <div style="margin-top:12px">
      <span class="tag" id="tag-spec">Speculative: —</span>
      <span class="tag" id="tag-kv">KV Quant: —</span>
      <span class="tag" id="tag-prefix">Prefix Cache: —</span>
    </div>
  </div>

  <!-- Batch Stats -->
  <div class="card">
    <h2>Continuous Batching</h2>
    <div class="metric-row">
      <span>Waiting</span><span id="batch-waiting">—</span>
    </div>
    <div class="metric-row">
      <span>Running</span><span id="batch-running">—</span>
    </div>
    <div class="metric-row">
      <span>Max Batch</span><span id="batch-max">—</span>
    </div>
  </div>

  <!-- Prefix Cache -->
  <div class="card">
    <h2>Prefix Cache</h2>
    <div class="metric-row">
      <span>Entries</span><span id="cache-entries">—</span>
    </div>
    <div class="metric-row">
      <span>Hit Rate</span><span id="cache-hitrate">—</span>
    </div>
    <div class="metric-row">
      <span>Hits / Misses</span><span id="cache-hm">—</span>
    </div>
  </div>

  <!-- Workers -->
  <div class="card" style="grid-column: 1 / -1">
    <h2>Workers</h2>
    <div id="workers-list"><em style="color:var(--text2)">Loading…</em></div>
  </div>
</div>

<footer>CPL Dashboard — auto-refreshes every 3 seconds</footer>

<script>
const $ = id => document.getElementById(id);
const COLORS = ['#38bdf8','#818cf8','#a78bfa','#f472b6','#fb923c','#4ade80'];

async function fetchJSON(url) {
  try { const r = await fetch(url); return await r.json(); }
  catch { return null; }
}

function fmtUptime(s) {
  if (s < 60) return s.toFixed(0) + 's';
  if (s < 3600) return (s/60).toFixed(1) + 'm';
  return (s/3600).toFixed(1) + 'h';
}

async function refresh() {
  const [metrics, workers, batch, cache, config] = await Promise.all([
    fetchJSON('/api/metrics'),
    fetchJSON('/api/workers'),
    fetchJSON('/api/batch'),
    fetchJSON('/api/cache'),
    fetchJSON('/api/config'),
  ]);

  if (config) {
    $('model-name').textContent = config.model || '—';
    $('num-stages').textContent = config.num_stages || '—';
    setTag('tag-spec', 'Speculative', config.speculative_enabled);
    setTag('tag-kv', 'KV Quant', config.kv_cache_quantize);
    setTag('tag-prefix', 'Prefix Cache', config.prefix_cache_enabled);

    // Pipeline visualization
    const viz = $('pipeline-viz');
    viz.innerHTML = '';
    for (let i = 0; i < (config.num_stages || 0); i++) {
      const el = document.createElement('div');
      el.className = 'stage-block';
      el.style.background = COLORS[i % COLORS.length] + '33';
      el.style.color = COLORS[i % COLORS.length];
      el.style.border = '1px solid ' + COLORS[i % COLORS.length] + '55';
      el.textContent = 'Stage ' + i;
      viz.appendChild(el);
    }
  }

  if (metrics) {
    $('decode-tps').textContent = metrics.avg_decode_tok_per_s || '0';
    $('prefill-tps').textContent = metrics.avg_prefill_tok_per_s || '0';
    $('total-req').textContent = metrics.total_requests || 0;
    $('prompt-tok').textContent = (metrics.total_prompt_tokens || 0).toLocaleString();
    $('gen-tok').textContent = (metrics.total_generated_tokens || 0).toLocaleString();
    $('uptime').textContent = fmtUptime(metrics.uptime_s || 0);
  }

  if (batch) {
    $('batch-waiting').textContent = batch.waiting ?? '—';
    $('batch-running').textContent = batch.running ?? '—';
    $('batch-max').textContent = batch.max_batch_size ?? '—';
  }

  if (cache) {
    $('cache-entries').textContent = (cache.entries ?? '—') + ' / ' + (cache.max_entries ?? '—');
    $('cache-hitrate').textContent = cache.hit_rate != null ? (cache.hit_rate * 100).toFixed(1) + '%' : '—';
    $('cache-hm').textContent = (cache.hits ?? '—') + ' / ' + (cache.misses ?? '—');
  }

  // Workers
  const wl = $('workers-list');
  if (workers && workers.length > 0) {
    wl.innerHTML = workers.map(w => `
      <div class="worker-card">
        <span class="status-dot ${w.ready ? 'status-ok' : 'status-err'}"></span>
        <strong>Stage ${w.stage_id}</strong> — ${w.address || '—'}
        <span style="float:right;color:var(--text2)">
          ${w.memory_used_gb ? w.memory_used_gb.toFixed(1) + ' GB' : '—'}
          · ${w.active_requests ?? 0} active
        </span>
      </div>
    `).join('');
  } else {
    wl.innerHTML = '<em style="color:var(--text2)">No remote workers (standalone mode)</em>';
  }
}

function setTag(id, label, val) {
  const el = $(id);
  el.textContent = label + ': ' + (val ? 'ON' : 'OFF');
  el.className = 'tag ' + (val ? 'tag-on' : 'tag-off');
}

refresh();
setInterval(refresh, 3000);
</script>
</body>
</html>"""
