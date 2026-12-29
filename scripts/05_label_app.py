"""Local interactive web studio for fast visual interpretation of the 200 Sentinel-2 sample points.

Features:
- Dual-scale T1 (2023-11-20) vs T2 (2026-01-08) RGB crops (250m zoom + 810m wide context)
- Press [Space] to flicker-blink T1 <-> T2 in place (spots real construction vs shadow/turbidity instantly!)
- Keyboard shortcuts: [1] Changed, [0] Unchanged, [2] Uncertain, [Left/Right] Prev/Next
- Blind labeling by default (spectral numbers hidden unless you click 'Reveal indices', preventing bias)
- Auto-saves every click directly to data/labels/qianhai_200pts_labels.csv

Usage:
    python scripts/05_label_app.py --port 5055
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from flask import Flask, jsonify, render_template_string, request, send_from_directory

ROOT = Path(__file__).resolve().parents[1]
LABELS_DIR = ROOT / "data" / "labels"
CROPS_DIR = LABELS_DIR / "crops"
LABELS_CSV = LABELS_DIR / "qianhai_200pts_labels.csv"
SAMPLING_META_JSON = LABELS_DIR / "sampling_metadata.json"

app = Flask(__name__)

HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>前海 Sentinel-2 200 点目视判读标注台</title>
<style>
  :root {
    --bg: #0f172a; --card: #1e293b; --border: #334155;
    --text: #f1f5f9; --muted: #94a3b8;
    --green: #10b981; --red: #ef4444; --amber: #f59e0b; --blue: #3b82f6;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Microsoft YaHei", sans-serif; background: var(--bg); color: var(--text); }
  .topbar { display: flex; align-items: center; justify-content: space-between; padding: 12px 20px; background: #111827; border-bottom: 1px solid var(--border); gap: 16px; flex-wrap: wrap; }
  .title { font-size: 17px; font-weight: 700; }
  .stats { display: flex; gap: 14px; font-size: 13px; align-items: center; flex-wrap: wrap; }
  .pill { padding: 4px 10px; border-radius: 999px; background: var(--card); border: 1px solid var(--border); }
  .pill.changed { border-color: var(--red); color: #fca5a5; }
  .pill.unchanged { border-color: var(--green); color: #6ee7b7; }
  .pill.uncertain { border-color: var(--amber); color: #fcd34d; }
  .progress-wrap { width: 180px; height: 8px; background: #334155; border-radius: 4px; overflow: hidden; }
  .progress-bar { height: 100%; background: linear-gradient(90deg, var(--blue), var(--green)); width: 0%; transition: width .2s; }

  .main { display: grid; grid-template-columns: 1fr 330px; gap: 16px; padding: 16px 20px; max-width: 1460px; margin: 0 auto; }
  @media (max-width: 1050px) { .main { grid-template-columns: 1fr; } }

  .panel { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 16px; }
  .crop-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }
  .crop-box { text-align: center; background: #0b1220; padding: 10px; border-radius: 10px; border: 1px solid var(--border); }
  .crop-box h4 { margin: 0 0 8px 0; font-size: 13px; color: var(--muted); font-weight: 600; display: flex; justify-content: space-between; }
  .crop-box img { width: 100%; max-width: 340px; height: auto; border-radius: 6px; image-rendering: pixelated; border: 1px solid #475569; display: block; margin: 0 auto; }
  .flicker-bar { margin-top: 12px; display: flex; align-items: center; justify-content: space-between; background: #0b1220; border: 1px solid var(--border); border-radius: 10px; padding: 10px 14px; gap: 10px; flex-wrap: wrap; }

  .actions { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 10px; margin-top: 14px; }
  .btn { cursor: pointer; border: none; border-radius: 10px; padding: 14px 12px; font-size: 15px; font-weight: 700; color: white; transition: transform .08s, opacity .15s; display: flex; align-items: center; justify-content: center; gap: 8px; }
  .btn:hover { opacity: 0.92; }
  .btn:active { transform: scale(0.98); }
  .btn-changed { background: #dc2626; }
  .btn-unchanged { background: #059669; }
  .btn-uncertain { background: #d97706; }
  .btn-sec { background: #334155; padding: 8px 12px; font-size: 13px; font-weight: 600; border-radius: 8px; color: var(--text); border: 1px solid #475569; cursor: pointer; }
  .btn-sec:hover { background: #475569; }
  .btn-sec.active { background: var(--blue); border-color: var(--blue); }
  .kbd { background: rgba(0,0,0,0.3); padding: 2px 6px; border-radius: 4px; font-size: 12px; font-family: monospace; }

  .subtags { display: flex; gap: 6px; flex-wrap: wrap; margin-top: 10px; }
  .tag-btn { font-size: 12px; padding: 5px 10px; border-radius: 999px; background: #0f172a; border: 1px solid var(--border); color: var(--muted); cursor: pointer; }
  .tag-btn.active { background: var(--blue); color: white; border-color: var(--blue); }

  .minimap-wrap { position: relative; width: 100%; border-radius: 8px; overflow: hidden; border: 1px solid var(--border); }
  .minimap-wrap img { width: 100%; display: block; }
  .minimap-dot { position: absolute; width: 12px; height: 12px; background: #fde047; border: 2px solid #dc2626; border-radius: 50%; transform: translate(-50%, -50%); pointer-events: none; box-shadow: 0 0 8px #000; }

  .meta-list { font-size: 13px; line-height: 1.75; color: var(--muted); margin-top: 10px; }
  .meta-list b { color: var(--text); }
  .guide { font-size: 12px; line-height: 1.65; color: #cbd5e1; background: #0b1220; border: 1px solid var(--border); border-radius: 8px; padding: 10px 12px; margin-top: 12px; }
  .nav-row { display: flex; gap: 8px; align-items: center; justify-content: space-between; margin-top: 12px; }
  .status-badge { display: inline-block; padding: 3px 9px; border-radius: 6px; font-size: 12px; font-weight: 700; }
  .st-1 { background: rgba(239,68,68,.2); color: #fca5a5; border: 1px solid #ef4444; }
  .st-0 { background: rgba(16,185,129,.2); color: #6ee7b7; border: 1px solid #10b981; }
  .st--1 { background: rgba(245,158,11,.2); color: #fcd34d; border: 1px solid #f59e0b; }
  .st-none { background: rgba(148,163,184,.15); color: #cbd5e1; border: 1px solid #475569; }
  .toast { position: fixed; bottom: 18px; right: 20px; background: #10b981; color: #052e16; font-weight: 700; padding: 8px 14px; border-radius: 8px; opacity: 0; transition: opacity .2s; pointer-events: none; font-size: 13px; }
  .toast.show { opacity: 1; }
</style>
</head>
<body>
<div class="topbar">
  <div class="title">🛰️ 深圳前海 Sentinel-2 地表变化 200 点目视判读台</div>
  <div class="stats">
    <span id="stat-progress" class="pill">进度: 0 / 200</span>
    <div class="progress-wrap"><div id="progress-bar" class="progress-bar"></div></div>
    <span id="stat-changed" class="pill changed">变化: 0</span>
    <span id="stat-unchanged" class="pill unchanged">未变化: 0</span>
    <span id="stat-uncertain" class="pill uncertain">待定: 0</span>
    <button class="btn-sec" onclick="jumpNextUnlabeled()">跳到下一个未标</button>
  </div>
</div>

<div class="main">
  <div class="panel">
    <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:10px; flex-wrap:wrap; gap:8px;">
      <div style="display:flex; align-items:center; gap:10px;">
        <span id="pt-title" style="font-size:18px; font-weight:800;">P001</span>
        <span id="pt-badge" class="status-badge st-none">未标注</span>
        <span id="pt-coords" style="font-size:13px; color:var(--muted);"></span>
      </div>
      <div style="display:flex; gap:8px; align-items:center;">
        <button id="btn-flicker" class="btn-sec" onclick="toggleFlicker()">⚡ 闪烁对比 T1/T2 <span class="kbd">Space</span></button>
        <button class="btn-sec" onclick="toggleIndices()">👁️ 显示光谱参考</button>
      </div>
    </div>

    <div class="crop-grid">
      <div class="crop-box">
        <h4><span>近景 250m × 250m — <strong style="color:#93c5fd;">T1 ({{ t1_date }})</strong></span><span>黄框为中心像元</span></h4>
        <img id="img-t1-zoom" src="" alt="T1 zoom" />
      </div>
      <div class="crop-box">
        <h4><span>近景 250m × 250m — <strong style="color:#6ee7b7;">T2 ({{ t2_date }})</strong></span><span id="flicker-indicator"></span></h4>
        <img id="img-t2-zoom" src="" alt="T2 zoom" />
      </div>
      <div class="crop-box">
        <h4><span>大视野 810m × 810m — T1 ({{ t1_date }})</span><span>判别周边地标</span></h4>
        <img id="img-t1-wide" src="" alt="T1 wide" />
      </div>
      <div class="crop-box">
        <h4><span>大视野 810m × 810m — T2 ({{ t2_date }})</span><span>判别阴影/水体</span></h4>
        <img id="img-t2-wide" src="" alt="T2 wide" />
      </div>
    </div>

    <div class="actions">
      <button class="btn btn-changed" onclick="submitLabel(1)">✅ 真实地表变化 <span class="kbd">1</span></button>
      <button class="btn btn-unchanged" onclick="submitLabel(0)">⬜ 未变化 / 假变化 <span class="kbd">0</span></button>
      <button class="btn btn-uncertain" onclick="submitLabel(-1)">❓ 不确定 / 稍后复核 <span class="kbd">2</span></button>
    </div>

    <div class="subtags" id="subtags">
      <span style="font-size:12px; color:var(--muted); align-self:center; margin-right:4px;">可选细类标签（不选也可）：</span>
      <button class="tag-btn" data-tag="construction" onclick="setTag('construction')">🏗️ 施工/建楼</button>
      <button class="tag-btn" data-tag="clearing" onclick="setTag('clearing')">🚜 毁绿/清表</button>
      <button class="tag-btn" data-tag="greening" onclick="setTag('greening')">🌳 竣工绿化/公园</button>
      <button class="tag-btn" data-tag="water_fp" onclick="setTag('water_fp')">🌊 水体泥沙/船只(未变)</button>
      <button class="tag-btn" data-tag="shadow_fp" onclick="setTag('shadow_fp')">🏢 建筑/山体阴影(未变)</button>
      <button class="tag-btn" data-tag="seasonal_fp" onclick="setTag('seasonal_fp')">🍂 季节植被波动(未变)</button>
      <button class="tag-btn" data-tag="stable" onclick="setTag('stable')">📌 稳定地物(未变)</button>
    </div>

    <div class="nav-row">
      <button class="btn-sec" onclick="go(-1)">← 上一点 <span class="kbd">←</span></button>
      <div style="display:flex; gap:6px; align-items:center; font-size:13px; color:var(--muted);">
        跳至第 <input id="jump-input" type="number" min="1" max="200" style="width:64px; background:#0f172a; color:white; border:1px solid #475569; border-radius:6px; padding:4px 6px;" /> 点
        <button class="btn-sec" onclick="jumpToIndex()">跳转</button>
      </div>
      <button class="btn-sec" onclick="go(1)">下一点 → <span class="kbd">→</span></button>
    </div>
  </div>

  <div class="panel">
    <div style="font-size:14px; font-weight:700; margin-bottom:8px;">📍 在前海 10×10 km 中的位置</div>
    <div class="minimap-wrap">
      <img src="/static_label/minimap_t2.jpg" alt="Qianhai minimap" />
      <div id="minimap-dot" class="minimap-dot"></div>
    </div>

    <div id="indices-box" class="meta-list" style="display:none; background:#0b1220; padding:10px; border-radius:8px; border:1px solid var(--border);"></div>

    <div class="guide">
      <div style="font-weight:700; color:#f8fafc; margin-bottom:4px;">🧭 判读口径（只看黄色中心框内！）</div>
      • <b>标 1（真实变化）</b>：绿地→裸土/工地、裸土→建起楼房/道路/蓝白屋顶、工地→建成公园绿地、填海/拆迁。<br/>
      • <b>标 0（未变化）</b>：海面颜色深浅/泥沙/过往船只、高楼或山体阴影变长变黑、草木轻微深浅季节波动、集装箱堆场日常挪箱。<br/>
      • <b>提速秘诀</b>：按 <code>Space</code> 让右图原地闪烁 T1↔T2，真施工和阴影/水波 0.5 秒就能看穿！每按 <code>1</code> 或 <code>0</code> 自动保存并跳到下一个点。
    </div>

    <div class="meta-list">
      保存文件：<code>data/labels/qianhai_200pts_labels.csv</code><br/>
      说明：所有 200 点已<b>盲序随机打乱</b>，避免抽样分层带来的主观偏误。
    </div>
  </div>
</div>

<div id="toast" class="toast">已自动保存</div>

<script>
let points = [];
let idx = 0;
let flickerTimer = null;
let flickerState = false;
let showIndices = false;
let currentTag = "";

async function init() {
  const res = await fetch('/api/points');
  points = await res.json();
  // Start at first unlabeled point
  const firstUnlabeled = points.findIndex(p => p.label === "");
  idx = firstUnlabeled >= 0 ? firstUnlabeled : 0;
  render();
}

function showToast(msg) {
  const el = document.getElementById('toast');
  el.textContent = msg;
  el.classList.add('show');
  setTimeout(() => el.classList.remove('show'), 900);
}

function updateStats() {
  let done = 0, c1 = 0, c0 = 0, cu = 0;
  for (const p of points) {
    if (p.label === "1") { done++; c1++; }
    else if (p.label === "0") { done++; c0++; }
    else if (p.label === "-1") { done++; cu++; }
  }
  document.getElementById('stat-progress').textContent = `进度: ${done} / ${points.length}`;
  document.getElementById('progress-bar').style.width = `${(done / Math.max(points.length,1) * 100).toFixed(1)}%`;
  document.getElementById('stat-changed').textContent = `变化: ${c1}`;
  document.getElementById('stat-unchanged').textContent = `未变化: ${c0}`;
  document.getElementById('stat-uncertain').textContent = `待定: ${cu}`;
}

function stopFlicker() {
  if (flickerTimer) { clearInterval(flickerTimer); flickerTimer = null; }
  flickerState = false;
  document.getElementById('btn-flicker').classList.remove('active');
  document.getElementById('flicker-indicator').textContent = '';
}

function toggleFlicker() {
  const p = points[idx];
  if (!p) return;
  if (flickerTimer) {
    stopFlicker();
    document.getElementById('img-t2-zoom').src = `/crops/${p.point_id}_t2_zoom.png`;
    return;
  }
  document.getElementById('btn-flicker').classList.add('active');
  flickerTimer = setInterval(() => {
    flickerState = !flickerState;
    document.getElementById('img-t2-zoom').src = flickerState
      ? `/crops/${p.point_id}_t1_zoom.png`
      : `/crops/${p.point_id}_t2_zoom.png`;
    document.getElementById('flicker-indicator').textContent = flickerState ? '⚡ 当前显示: T1' : '⚡ 当前显示: T2';
  }, 550);
}

function toggleIndices() {
  showIndices = !showIndices;
  document.getElementById('indices-box').style.display = showIndices ? 'block' : 'none';
}

function setTag(tag) {
  currentTag = (currentTag === tag) ? "" : tag;
  document.querySelectorAll('.tag-btn').forEach(b => {
    b.classList.toggle('active', b.dataset.tag === currentTag);
  });
}

function render() {
  stopFlicker();
  updateStats();
  const p = points[idx];
  if (!p) return;

  document.getElementById('pt-title').textContent = `${p.point_id} (${idx + 1} / ${points.length})`;
  document.getElementById('pt-coords').textContent = `${p.lat.toFixed(5)}°N, ${p.lon.toFixed(5)}°E`;
  document.getElementById('jump-input').value = idx + 1;

  const badge = document.getElementById('pt-badge');
  if (p.label === "1") { badge.textContent = "已标: 变化 (1)"; badge.className = "status-badge st-1"; }
  else if (p.label === "0") { badge.textContent = "已标: 未变化 (0)"; badge.className = "status-badge st-0"; }
  else if (p.label === "-1") { badge.textContent = "已标: 待定 (-1)"; badge.className = "status-badge st--1"; }
  else { badge.textContent = "未标注"; badge.className = "status-badge st-none"; }

  currentTag = p.change_type || "";
  document.querySelectorAll('.tag-btn').forEach(b => {
    b.classList.toggle('active', b.dataset.tag === currentTag);
  });

  document.getElementById('img-t1-zoom').src = `/crops/${p.point_id}_t1_zoom.png`;
  document.getElementById('img-t2-zoom').src = `/crops/${p.point_id}_t2_zoom.png`;
  document.getElementById('img-t1-wide').src = `/crops/${p.point_id}_t1_wide.png`;
  document.getElementById('img-t2-wide').src = `/crops/${p.point_id}_t2_wide.png`;

  // Minimap dot (image shape is 1018 rows x 1050 cols)
  const dot = document.getElementById('minimap-dot');
  dot.style.left = `${(p.col / 1050 * 100).toFixed(2)}%`;
  dot.style.top = `${(p.row / 1018 * 100).toFixed(2)}%`;

  document.getElementById('indices-box').innerHTML =
    `<b>光谱参考（盲标默认隐藏）</b><br/>` +
    `NDVI: ${p.ndvi_t1} → ${p.ndvi_t2} (<b>Δ=${p.dndvi}</b>)<br/>` +
    `NDBI: ${p.ndbi_t1} → ${p.ndbi_t2} (<b>Δ=${p.dndbi}</b>)<br/>` +
    `NDWI: ${p.ndwi_t1} → ${p.ndwi_t2} (<b>Δ=${p.dndwi}</b>)<br/>` +
    `Bright: ${p.bright_t1} → ${p.bright_t2} (<b>Δ=${p.dbright}</b>)<br/>` +
    `CVA 变化模长: <b>${p.cva_mag}</b> | SCL: ${p.scl_t1} → ${p.scl_t2}`;
}

async function submitLabel(val) {
  const p = points[idx];
  const res = await fetch('/api/label', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ point_id: p.point_id, label: String(val), change_type: currentTag })
  });
  if (res.ok) {
    p.label = String(val);
    p.change_type = currentTag;
    showToast(`已保存 ${p.point_id} → ${val === 1 ? '变化' : (val === 0 ? '未变化' : '待定')}`);
    if (idx < points.length - 1) {
      idx++;
    }
    render();
  }
}

function go(delta) {
  idx = Math.max(0, Math.min(points.length - 1, idx + delta));
  render();
}

function jumpToIndex() {
  const v = parseInt(document.getElementById('jump-input').value, 10);
  if (!isNaN(v) && v >= 1 && v <= points.length) {
    idx = v - 1;
    render();
  }
}

function jumpNextUnlabeled() {
  const next = points.findIndex((p, i) => i > idx && p.label === "");
  const fallback = points.findIndex(p => p.label === "");
  if (next >= 0) idx = next;
  else if (fallback >= 0) idx = fallback;
  else showToast("🎉 全部 200 点已标注完成！");
  render();
}

document.addEventListener('keydown', (e) => {
  if (e.target.tagName === 'INPUT') return;
  if (e.key === '1') submitLabel(1);
  else if (e.key === '0') submitLabel(0);
  else if (e.key === '2') submitLabel(-1);
  else if (e.key === 'ArrowRight') go(1);
  else if (e.key === 'ArrowLeft') go(-1);
  else if (e.code === 'Space') { e.preventDefault(); toggleFlicker(); }
});

init();
</script>
</body>
</html>
"""


def load_rows() -> tuple[list[str], list[dict[str, Any]]]:
    with open(LABELS_CSV, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)
    for r in rows:
        for k in ("row", "col", "scl_t1", "scl_t2"):
            r[k] = int(r[k])
        for k in ("lon", "lat", "ndvi_t1", "ndvi_t2", "dndvi", "ndbi_t1", "ndbi_t2", "dndbi",
                  "ndwi_t1", "ndwi_t2", "dndwi", "bright_t1", "bright_t2", "dbright", "cva_mag"):
            r[k] = float(r[k])
    return fieldnames, rows


def save_rows(fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    tmp = LABELS_CSV.with_suffix(".csv.tmp")
    with open(tmp, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(LABELS_CSV)


@app.route("/")
def index() -> str:
    meta = json.loads(SAMPLING_META_JSON.read_text(encoding="utf-8"))
    return render_template_string(HTML_TEMPLATE, t1_date=meta["t1_date"], t2_date=meta["t2_date"])


@app.route("/api/points")
def api_points():
    _, rows = load_rows()
    return jsonify(rows)


@app.route("/api/label", methods=["POST"])
def api_label():
    payload = request.get_json(force=True)
    pid = str(payload["point_id"])
    lbl = str(payload["label"])
    ctype = str(payload.get("change_type", ""))
    fieldnames, rows = load_rows()
    updated = False
    for r in rows:
        if r["point_id"] == pid:
            r["label"] = lbl
            r["change_type"] = ctype
            updated = True
            break
    if not updated:
        return jsonify({"error": f"Unknown point_id {pid}"}), 404
    save_rows(fieldnames, rows)
    return jsonify({"status": "ok", "point_id": pid, "label": lbl})


@app.route("/crops/<path:filename>")
def serve_crop(filename: str):
    return send_from_directory(CROPS_DIR, filename)


@app.route("/static_label/<path:filename>")
def serve_static_label(filename: str):
    return send_from_directory(LABELS_DIR, filename)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run local visual interpretation labeling app.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5055)
    args = parser.parse_args()
    print(f"Labeling Studio running at http://{args.host}:{args.port}")
    print(f"Auto-saving to: {LABELS_CSV}")
    app.run(host=args.host, port=args.port, debug=False, use_reloader=False)


if __name__ == "__main__":
    main()
