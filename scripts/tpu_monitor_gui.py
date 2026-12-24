#!/usr/bin/env python3
"""
CerebroSpheroid V5: Live TPU Training Monitor GUI (Local Web App)
=================================================================
Zero-dependency local web dashboard that tracks:
  1. `bioflo.in` live manifest, token budget progress, and loss history
  2. Optional live Cloud TPU VM state & SSH training log tail (`gcloud`)

Usage:
    python3 scripts/tpu_monitor_gui.py
    python3 scripts/tpu_monitor_gui.py --model v5_small_midtrain_phase2 --tpu-name cerebro-v5e4-p2 --zone europe-west4-b --port 8765
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import threading
import time
import urllib.parse
import urllib.request
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, Optional

BIOFLO_URL = "https://bioflo.in/api/cerebro/sync.php"

STATE_LOCK = threading.Lock()
CACHE: Dict[str, Any] = {
    "bioflo": None,
    "bioflo_updated": 0.0,
    "tpu": {"state": "unknown", "health": "", "accel": "", "log": "", "parsed": {}, "error": "", "updated": 0.0},
}

STEP_RE = re.compile(
    r"\[Step\s+(?P<step>\d+)/(?P<total>\d+)\].*?RealTok:\s*(?P<real_tok>[\d.]+[A-Za-z]?)/(?P<target_tok>[\d.]+[A-Za-z]?)\s*\(\s*(?P<pct>[\d.]+)%\).*?"
    r"ETA:\s*(?P<eta>[^\s|]+).*?Loss:\s*(?P<loss>[\d.]+).*?Tok/s:\s*(?P<tok_s>[\d,]+).*?"
    r"Host RSS:\s*(?P<rss>[\d.]+\s*GB).*?HBM:\s*(?P<hbm>[\d.]+/[\d.]+\s*GB).*?LR:\s*(?P<lr>[\deE.+\-]+)"
)
OPT_RE = re.compile(
    r"GradNorm:\s*(?P<grad>[\d.]+)\s*\(Clip:\s*(?P<clip>[\d.]+%)\).*?Skips:\s*(?P<skips>\d+)"
)
UPLOAD_RE = re.compile(
    r"Uploading:\s*(?P<done>[\d.]+)\s*/\s*(?P<total>[\d.]+)\s*MB\s*\((?P<pct>[\d.]+)%\)\s*\|\s*(?P<speed>[\d.]+\s*MB/s)"
)


def _fetch_json(url: str, timeout: int = 15) -> Dict[str, Any]:
    req = urllib.request.Request(url, headers={"User-Agent": "cerebro-monitor/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def fetch_bioflo_data(model: str) -> Dict[str, Any]:
    status_url = f"{BIOFLO_URL}?action=status&model={urllib.parse.quote(model)}"
    hist_url = f"{BIOFLO_URL}?action=loss_history&model={urllib.parse.quote(model)}"
    status_data = _fetch_json(status_url)
    hist_data = _fetch_json(hist_url)
    manifest = status_data.get("manifest", {}) or {}
    latest = manifest.get(f"{model}_latest") or {}
    best = manifest.get(f"{model}_best") or {}
    tracker = manifest.get(f"token_tracker_{model}") or {}
    records = hist_data.get("records", []) or []
    records.sort(key=lambda r: (int(r.get("step") or 0), str(r.get("timestamp") or "")))
    return {
        "model": model,
        "server_time": status_data.get("server_time"),
        "latest": latest,
        "best": best,
        "tracker": tracker,
        "records": records,
        "available_models": sorted(
            {
                k.replace("token_tracker_", "")
                for k in manifest.keys()
                if k.startswith("token_tracker_") and "_run_" not in k and not k.endswith("_default")
            }
            | {model}
        ),
    }


def parse_log_metrics(log_text: str) -> Dict[str, Any]:
    parsed: Dict[str, Any] = {}
    lines = log_text.splitlines()
    for line in lines:
        m = STEP_RE.search(line)
        if m:
            parsed.update(m.groupdict())
            parsed["tok_s_num"] = int(m.group("tok_s").replace(",", ""))
        mo = OPT_RE.search(line)
        if mo:
            parsed.update(mo.groupdict())
        mu = UPLOAD_RE.search(line)
        if mu:
            parsed["upload"] = mu.groupdict()
    return parsed


def fetch_tpu_data(tpu_name: str, zone: str, log_path: str) -> Dict[str, Any]:
    if not tpu_name or not zone:
        return {"state": "disabled", "health": "", "accel": "", "log": "", "parsed": {}, "error": "", "updated": time.time()}
    info: Dict[str, Any] = {
        "tpu_name": tpu_name,
        "zone": zone,
        "state": "unknown",
        "health": "",
        "accel": "",
        "log": "",
        "parsed": {},
        "error": "",
        "updated": time.time(),
    }
    try:
        desc = subprocess.run(
            [
                "gcloud", "compute", "tpus", "tpu-vm", "describe", tpu_name,
                f"--zone={zone}", "--format=value(state,health,acceleratorType)",
            ],
            capture_output=True, text=True, timeout=25,
        )
        if desc.returncode == 0 and desc.stdout.strip():
            parts = desc.stdout.strip().split("\t")
            info["state"] = parts[0] if len(parts) > 0 else "unknown"
            info["health"] = parts[1] if len(parts) > 1 else ""
            info["accel"] = parts[2] if len(parts) > 2 else ""
        else:
            info["error"] = (desc.stderr or "describe failed").strip().splitlines()[-1]
            return info

        if info["state"] == "READY":
            ssh_cmd = (
                f"ps -eo pid,etime,%cpu,%mem,cmd | grep '[p]ython3.*train_v5_tpu_jax' || echo 'NO_TRAIN_PROC'; "
                f"echo '===LOG==='; tail -n 80 {log_path} | tr '\\r' '\\n' | tail -n 45"
            )
            ssh = subprocess.run(
                [
                    "gcloud", "compute", "tpus", "tpu-vm", "ssh", tpu_name,
                    f"--zone={zone}", f"--command={ssh_cmd}",
                ],
                capture_output=True, text=True, timeout=40,
            )
            if ssh.returncode == 0:
                raw = ssh.stdout
                if "===LOG===" in raw:
                    proc_part, log_part = raw.split("===LOG===", 1)
                    info["proc_alive"] = "NO_TRAIN_PROC" not in proc_part
                    info["log"] = log_part.strip()
                    info["parsed"] = parse_log_metrics(info["log"])
                else:
                    info["log"] = raw.strip()
            else:
                info["error"] = (ssh.stderr or "ssh failed").strip().splitlines()[-1]
    except Exception as exc:
        info["error"] = str(exc)
    return info


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>CerebroSpheroid V5 — Live TPU Training Monitor</title>
<style>
  :root {
    --bg: #0b0e14;
    --panel: #131822;
    --panel-2: #19202e;
    --border: #252f42;
    --text: #e6edf7;
    --muted: #8b9bb4;
    --accent: #4f9cf9;
    --green: #38d399;
    --amber: #f5b942;
    --red: #f87171;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    background: var(--bg); color: var(--text); padding: 20px;
  }
  .wrap { max-width: 1280px; margin: 0 auto; display: flex; flex-direction: column; gap: 16px; }
  header {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 12px; background: var(--panel); border: 1px solid var(--border);
    border-radius: 12px; padding: 14px 18px;
  }
  .title { display: flex; align-items: center; gap: 10px; font-weight: 700; font-size: 17px; }
  .dot { width: 10px; height: 10px; border-radius: 50%; background: var(--muted); display: inline-block; }
  .dot.ok { background: var(--green); box-shadow: 0 0 10px rgba(56,211,153,.7); }
  .dot.warn { background: var(--amber); }
  .dot.err { background: var(--red); }
  .controls { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }
  select, button, label.chk {
    background: var(--panel-2); color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 6px 10px; font-size: 13px; cursor: pointer;
  }
  button:hover { border-color: var(--accent); }
  label.chk { display: flex; align-items: center; gap: 6px; color: var(--muted); }
  .badge { font-size: 12px; color: var(--muted); }

  .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 12px; }
  .card {
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px;
    padding: 14px 16px; display: flex; flex-direction: column; gap: 6px;
  }
  .card .k { font-size: 11px; text-transform: uppercase; letter-spacing: .06em; color: var(--muted); }
  .card .v { font-size: 24px; font-weight: 700; font-variant-numeric: tabular-nums; }
  .card .sub { font-size: 12px; color: var(--muted); font-variant-numeric: tabular-nums; }

  .progress-wrap { background: var(--panel-2); border-radius: 999px; height: 8px; overflow: hidden; margin-top: 4px; }
  .progress-bar { height: 100%; background: linear-gradient(90deg, var(--accent), var(--green)); width: 0%; transition: width .4s ease; }

  .row2 { display: grid; grid-template-columns: 1.4fr 1fr; gap: 16px; }
  @media (max-width: 960px) { .row2 { grid-template-columns: 1fr; } }

  .panel {
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px;
    padding: 16px; display: flex; flex-direction: column; gap: 10px;
  }
  .panel h2 { margin: 0; font-size: 14px; font-weight: 600; color: var(--text); display: flex; justify-content: space-between; align-items: center; }
  .chart-box { position: relative; width: 100%; height: 300px; }
  svg { width: 100%; height: 100%; display: block; }
  .tooltip {
    position: absolute; pointer-events: none; background: rgba(15,20,30,.95);
    border: 1px solid var(--border); border-radius: 8px; padding: 8px 10px;
    font-size: 12px; display: none; white-space: nowrap; font-variant-numeric: tabular-nums;
  }
  pre.log {
    margin: 0; background: #070a0f; border: 1px solid var(--border); border-radius: 8px;
    padding: 12px; font-size: 11.5px; line-height: 1.45; color: #c7d4ea;
    overflow: auto; max-height: 300px; white-space: pre-wrap; word-break: break-word;
  }
  table { width: 100%; border-collapse: collapse; font-size: 12.5px; font-variant-numeric: tabular-nums; }
  th, td { text-align: left; padding: 7px 10px; border-bottom: 1px solid var(--border); }
  th { color: var(--muted); font-weight: 600; font-size: 11.5px; text-transform: uppercase; letter-spacing: .04em; }
  tr:hover td { background: rgba(79,156,249,.05); }
  .scroll-tbl { max-height: 260px; overflow: auto; }
  .up-bar { display: flex; align-items: center; gap: 10px; font-size: 12px; color: var(--amber); }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div class="title">
      <span id="vmDot" class="dot"></span>
      <span>CerebroSpheroid V5 — Live Training Monitor</span>
    </div>
    <div class="controls">
      <select id="modelSel" onchange="changeModel()"></select>
      <label class="chk"><input type="checkbox" id="sshAuto" checked /> Auto SSH (30s)</label>
      <button onclick="refreshAll(true)">↻ Refresh Now</button>
      <span id="lastUpd" class="badge">Connecting…</span>
    </div>
  </header>

  <div class="grid">
    <div class="card">
      <div class="k">Current Step</div>
      <div id="kStep" class="v">—</div>
      <div id="kStepSub" class="sub">—</div>
    </div>
    <div class="card">
      <div class="k">Token Budget</div>
      <div id="kTok" class="v">—</div>
      <div class="progress-wrap"><div id="kTokBar" class="progress-bar"></div></div>
      <div id="kTokSub" class="sub">—</div>
    </div>
    <div class="card">
      <div class="k">Latest Loss</div>
      <div id="kLoss" class="v">—</div>
      <div id="kLossSub" class="sub">—</div>
    </div>
    <div class="card">
      <div class="k">Throughput / ETA</div>
      <div id="kTps" class="v">—</div>
      <div id="kTpsSub" class="sub">—</div>
    </div>
    <div class="card">
      <div class="k">Memory &amp; Gradients</div>
      <div id="kMem" class="v">—</div>
      <div id="kMemSub" class="sub">—</div>
    </div>
    <div class="card">
      <div class="k">Cloud TPU VM</div>
      <div id="kVm" class="v">—</div>
      <div id="kVmSub" class="sub">—</div>
    </div>
  </div>

  <div id="uploadBanner" class="panel" style="display:none; padding:10px 16px;">
    <div class="up-bar">
      <span id="uploadText">Uploading checkpoint…</span>
      <div class="progress-wrap" style="flex:1; margin:0;"><div id="uploadBar" class="progress-bar" style="background:var(--amber);"></div></div>
    </div>
  </div>

  <div class="row2">
    <div class="panel">
      <h2>
        <span>Loss Curve (<span id="curveCount">0</span> points)</span>
        <span id="curveRange" class="badge">—</span>
      </h2>
      <div class="chart-box" id="chartBox">
        <svg id="chartSvg" viewBox="0 0 760 280" preserveAspectRatio="none"></svg>
        <div id="tooltip" class="tooltip"></div>
      </div>
    </div>

    <div class="panel">
      <h2>
        <span>Live Remote Log</span>
        <span id="logStatus" class="badge">SSH idle</span>
      </h2>
      <pre id="rawLog" class="log">Waiting for TPU log…</pre>
    </div>
  </div>

  <div class="panel">
    <h2><span>Recent Loss History (bioflo.in)</span><span id="histNote" class="badge">—</span></h2>
    <div class="scroll-tbl">
      <table>
        <thead>
          <tr><th>Step</th><th>Train Loss</th><th>Eval Loss</th><th>Status</th><th>Source</th><th>Timestamp (UTC)</th></tr>
        </thead>
        <tbody id="histBody"></tbody>
      </table>
    </div>
  </div>
</div>

<script>
let currentModel = new URLSearchParams(location.search).get('model') || '';
let chartPoints = [];
let lastSsh = 0;

function fmtB(n) {
  if (!n && n !== 0) return '—';
  if (n >= 1e9) return (n / 1e9).toFixed(3) + 'B';
  if (n >= 1e6) return (n / 1e6).toFixed(1) + 'M';
  return Number(n).toLocaleString();
}

function changeModel() {
  currentModel = document.getElementById('modelSel').value;
  refreshAll(false);
}

function renderChart(records) {
  const svg = document.getElementById('chartSvg');
  const box = document.getElementById('chartBox');
  const tt = document.getElementById('tooltip');
  chartPoints = records.filter(r => r && Number.isFinite(Number(r.loss)));
  document.getElementById('curveCount').textContent = chartPoints.length;
  if (chartPoints.length === 0) {
    svg.innerHTML = '<text x="380" y="140" fill="#8b9bb4" text-anchor="middle" font-size="14">No loss history yet</text>';
    document.getElementById('curveRange').textContent = '—';
    return;
  }
  const W = 760, H = 280, pl = 52, pr = 16, pt = 16, pb = 30;
  const xs = chartPoints.map(r => Number(r.step));
  const ys = chartPoints.map(r => Number(r.loss));
  const xmin = Math.min(...xs), xmax = Math.max(...xs) === xmin ? xmin + 1 : Math.max(...xs);
  const yminRaw = Math.min(...ys), ymaxRaw = Math.max(...ys);
  const pad = Math.max((ymaxRaw - yminRaw) * 0.08, 0.2);
  const ymin = Math.max(0, yminRaw - pad), ymax = ymaxRaw + pad;

  const sx = x => pl + ((x - xmin) / (xmax - xmin)) * (W - pl - pr);
  const sy = y => H - pb - ((y - ymin) / (ymax - ymin)) * (H - pt - pb);

  let html = '';
  for (let i = 0; i <= 4; i++) {
    const val = ymin + (ymax - ymin) * (i / 4);
    const y = sy(val);
    html += `<line x1="${pl}" y1="${y}" x2="${W-pr}" y2="${y}" stroke="#20293b" stroke-width="1"/>`;
    html += `<text x="${pl-8}" y="${y+4}" fill="#8b9bb4" font-size="11" text-anchor="end">${val.toFixed(2)}</text>`;
  }
  for (let i = 0; i <= 4; i++) {
    const val = Math.round(xmin + (xmax - xmin) * (i / 4));
    const x = sx(val);
    html += `<text x="${x}" y="${H-8}" fill="#8b9bb4" font-size="11" text-anchor="middle">${val.toLocaleString()}</text>`;
  }
  const d = chartPoints.map((r, i) => `${i===0?'M':'L'}${sx(Number(r.step)).toFixed(1)},${sy(Number(r.loss)).toFixed(1)}`).join(' ');
  const area = d + ` L${sx(xs[xs.length-1]).toFixed(1)},${H-pb} L${sx(xs[0]).toFixed(1)},${H-pb} Z`;
  html += `<defs><linearGradient id="g" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="#4f9cf9" stop-opacity="0.35"/><stop offset="100%" stop-color="#4f9cf9" stop-opacity="0.02"/></linearGradient></defs>`;
  html += `<path d="${area}" fill="url(#g)"/>`;
  html += `<path d="${d}" fill="none" stroke="#4f9cf9" stroke-width="2.4" stroke-linejoin="round"/>`;
  chartPoints.forEach(r => {
    html += `<circle cx="${sx(Number(r.step)).toFixed(1)}" cy="${sy(Number(r.loss)).toFixed(1)}" r="3.2" fill="#38d399"/>`;
  });
  html += `<line id="chLine" x1="0" y1="${pt}" x2="0" y2="${H-pb}" stroke="#38d399" stroke-dasharray="3,3" stroke-width="1" style="display:none"/>`;
  svg.innerHTML = html;
  document.getElementById('curveRange').textContent = `Step ${xmin.toLocaleString()}–${xmax.toLocaleString()} | Loss ${yminRaw.toFixed(2)}–${ymaxRaw.toFixed(2)}`;

  svg.onmousemove = ev => {
    const rect = svg.getBoundingClientRect();
    const mx = ((ev.clientX - rect.left) / rect.width) * W;
    let best = chartPoints[0], bd = Infinity;
    for (const r of chartPoints) {
      const dist = Math.abs(sx(Number(r.step)) - mx);
      if (dist < bd) { bd = dist; best = r; }
    }
    const bx = sx(Number(best.step));
    const line = document.getElementById('chLine');
    if (line) { line.setAttribute('x1', bx); line.setAttribute('x2', bx); line.style.display = 'block'; }
    tt.style.display = 'block';
    tt.innerHTML = `<b>Step ${Number(best.step).toLocaleString()}</b><br>Loss: <b>${Number(best.loss).toFixed(4)}</b>` +
      (best.eval_loss != null ? `<br>Eval: ${Number(best.eval_loss).toFixed(4)}` : '') +
      `<br><span style="color:#8b9bb4">${best.timestamp || ''}</span>`;
    const left = Math.min(rect.width - 170, Math.max(8, ev.clientX - rect.left + 12));
    tt.style.left = left + 'px';
    tt.style.top = Math.max(8, ev.clientY - rect.top - 58) + 'px';
  };
  svg.onmouseleave = () => {
    tt.style.display = 'none';
    const line = document.getElementById('chLine');
    if (line) line.style.display = 'none';
  };
}

function updateUI(data) {
  const b = data.bioflo || {};
  const t = data.tpu || {};
  const p = t.parsed || {};
  const tr = b.tracker || {};
  const lt = b.latest || {};
  const recs = b.records || [];

  // Populate model selector
  const sel = document.getElementById('modelSel');
  const models = b.available_models || [];
  if (sel.options.length !== models.length && models.length > 0) {
    sel.innerHTML = models.map(m => `<option value="${m}" ${m===b.model?'selected':''}>${m}</option>`).join('');
  }
  if (!currentModel && b.model) currentModel = b.model;

  // Step card
  const stepLive = p.step ? Number(p.step) : null;
  const stepBio = Number(tr.step || lt.step || 0);
  const stepShow = stepLive != null ? Math.max(stepLive, stepBio) : stepBio;
  document.getElementById('kStep').textContent = stepShow ? stepShow.toLocaleString() : '—';
  document.getElementById('kStepSub').textContent = p.total
    ? `of ${Number(p.total).toLocaleString()} | ckpt: ${lt.step || '—'}`
    : `Latest ckpt: step ${lt.step || '—'} (bs=${tr.effective_batch_size || '—'})`;

  // Token card
  const cum = Number(tr.cumulative_tokens || 0);
  const tgt = Number(tr.target_tokens || 4e9);
  const pct = p.pct ? Number(p.pct) : (tgt > 0 ? (cum / tgt) * 100 : 0);
  document.getElementById('kTok').textContent = p.real_tok ? `${p.real_tok} / ${p.target_tok}` : `${fmtB(cum)} / ${fmtB(tgt)}`;
  document.getElementById('kTokBar').style.width = `${Math.min(100, Math.max(0, pct)).toFixed(1)}%`;
  document.getElementById('kTokSub').textContent = `${pct.toFixed(2)}% complete`;

  // Loss card
  const liveLoss = p.loss ? Number(p.loss) : null;
  const lastRecLoss = recs.length ? Number(recs[recs.length-1].loss) : null;
  const showLoss = liveLoss != null ? liveLoss : (lastRecLoss != null ? lastRecLoss : (lt.loss != null ? Number(lt.loss) : null));
  document.getElementById('kLoss').textContent = showLoss != null ? showLoss.toFixed(4) : '—';
  document.getElementById('kLossSub').textContent = p.lr
    ? `LR: ${p.lr} | ckpt loss: ${lt.loss != null ? Number(lt.loss).toFixed(4) : '—'}`
    : `Latest ckpt loss: ${lt.loss != null ? Number(lt.loss).toFixed(4) : '—'}`;

  // Throughput / ETA card
  document.getElementById('kTps').textContent = p.tok_s ? `${p.tok_s} tok/s` : '—';
  document.getElementById('kTpsSub').textContent = p.eta ? `ETA: ${p.eta}` : 'Enable SSH for live tok/s';

  // Memory / Grads card
  document.getElementById('kMem').textContent = p.hbm ? `HBM ${p.hbm}` : '—';
  document.getElementById('kMemSub').textContent = p.grad
    ? `RSS: ${p.rss || '—'} | Grad: ${p.grad} (${p.clip || '—'})`
    : `RSS: ${p.rss || '—'}`;

  // VM card
  const vmState = t.state || 'unknown';
  document.getElementById('kVm').textContent = vmState === 'disabled' ? 'OFF' : vmState;
  document.getElementById('kVmSub').textContent = [t.accel, t.health, t.proc_alive === false ? 'NO PROC' : (t.proc_alive ? 'RUNNING' : '')].filter(Boolean).join(' · ') || (t.error || '—');
  const dot = document.getElementById('vmDot');
  dot.className = 'dot ' + (vmState === 'READY' ? 'ok' : (vmState === 'unknown' || vmState === 'disabled' ? 'warn' : 'err'));

  // Upload banner
  const up = p.upload;
  const ub = document.getElementById('uploadBanner');
  if (up && Number(up.pct) < 100) {
    ub.style.display = 'block';
    document.getElementById('uploadText').textContent = `Uploading checkpoint: ${up.done} / ${up.total} MB (${up.pct}%) · ${up.speed}`;
    document.getElementById('uploadBar').style.width = `${up.pct}%`;
  } else {
    ub.style.display = 'none';
  }

  // Raw log
  if (t.log) {
    const pre = document.getElementById('rawLog');
    const atBottom = pre.scrollTop + pre.clientHeight >= pre.scrollHeight - 40;
    pre.textContent = t.log;
    if (atBottom) pre.scrollTop = pre.scrollHeight;
  } else if (t.error) {
    document.getElementById('rawLog').textContent = `SSH error: ${t.error}`;
  }
  document.getElementById('logStatus').textContent = t.updated ? `updated ${new Date(t.updated * 1000).toLocaleTimeString()}` : 'idle';

  // Chart & Table
  renderChart(recs);
  const body = document.getElementById('histBody');
  const tail = recs.slice().reverse().slice(0, 30);
  body.innerHTML = tail.map(r => `<tr>
    <td><b>${Number(r.step || 0).toLocaleString()}</b></td>
    <td>${r.loss != null ? Number(r.loss).toFixed(4) : '—'}</td>
    <td>${r.eval_loss != null ? Number(r.eval_loss).toFixed(4) : '—'}</td>
    <td>${r.status || '—'}</td>
    <td>${r.source || '—'}</td>
    <td style="color:#8b9bb4">${r.timestamp || '—'}</td>
  </tr>`).join('');
  document.getElementById('histNote').textContent = `${recs.length} total records`;
  document.getElementById('lastUpd').textContent = `Synced ${new Date().toLocaleTimeString()}`;
}

async function refreshAll(forceSsh) {
  const now = Date.now();
  const doSsh = forceSsh || (document.getElementById('sshAuto').checked && (now - lastSsh > 28000));
  if (doSsh) lastSsh = now;
  const qs = new URLSearchParams();
  if (currentModel) qs.set('model', currentModel);
  qs.set('ssh', doSsh ? '1' : '0');
  try {
    const res = await fetch('/api/state?' + qs.toString());
    const data = await res.json();
    updateUI(data);
  } catch (e) {
    document.getElementById('lastUpd').textContent = 'Fetch error';
  }
}

refreshAll(true);
setInterval(() => refreshAll(false), 12000);
</script>
</body>
</html>
"""


def make_handler(default_model: str, tpu_name: str, zone: str, log_path: str):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return  # Keep terminal quiet

        def do_GET(self):
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path in ("/", "/index.html"):
                body = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if parsed.path == "/api/state":
                qs = urllib.parse.parse_qs(parsed.query)
                model = (qs.get("model") or [default_model])[0] or default_model
                want_ssh = (qs.get("ssh") or ["0"])[0] == "1"

                now = time.time()
                with STATE_LOCK:
                    bioflo = CACHE.get("bioflo")
                    bioflo_age = now - float(CACHE.get("bioflo_updated") or 0.0)
                    bioflo_model = bioflo.get("model") if isinstance(bioflo, dict) else None
                if bioflo is None or bioflo_model != model or bioflo_age > 8.0:
                    try:
                        bioflo = fetch_bioflo_data(model)
                        with STATE_LOCK:
                            CACHE["bioflo"] = bioflo
                            CACHE["bioflo_updated"] = time.time()
                    except Exception as exc:
                        bioflo = bioflo or {"model": model, "error": str(exc), "records": [], "latest": {}, "tracker": {}}

                with STATE_LOCK:
                    tpu = CACHE.get("tpu")
                    tpu_age = now - float((tpu or {}).get("updated") or 0.0)
                if want_ssh and tpu_age > 15.0:
                    tpu = fetch_tpu_data(tpu_name, zone, log_path)
                    with STATE_LOCK:
                        CACHE["tpu"] = tpu

                payload = json.dumps({"bioflo": bioflo, "tpu": tpu}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return

            self.send_response(404)
            self.end_headers()

    return Handler


def main() -> int:
    parser = argparse.ArgumentParser(description="Live GUI monitor for CerebroSpheroid V5 TPU training")
    parser.add_argument("--model", default="v5_small_midtrain_phase2", help="bioflo.in model slot")
    parser.add_argument("--tpu-name", default="cerebro-v5e4-p2", help="Cloud TPU VM name (empty to disable SSH)")
    parser.add_argument("--zone", default="europe-west4-b", help="Cloud TPU VM zone")
    parser.add_argument("--log-path", default="~/train_v5_small.log", help="Remote log path on TPU VM")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")
    parser.add_argument("--open-browser", action="store_true", help="Open default browser automatically")
    args = parser.parse_args()

    handler = make_handler(args.model, args.tpu_name, args.zone, args.log_path)
    server = ThreadingHTTPServer((args.host, args.port), handler)
    url = f"http://{args.host}:{args.port}/"
    print(f"🚀 CerebroSpheroid V5 Training Monitor running at {url}")
    print(f"   Model: {args.model} | TPU: {args.tpu_name or 'disabled'} ({args.zone})")
    if args.open_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
