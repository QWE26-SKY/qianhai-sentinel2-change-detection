"""Week 4: Build an interactive zoomable web map (Leaflet / Folium-compatible standalone HTML)
overlaying T1/T2 true-color Sentinel-2 imagery, Week 3 Random Forest change mask & probability heatmap,
Week 2 baseline comparison, Top-15 change hotspots with low-altitude inspection priority popups,
and the 199 human-labeled validation points.

Performs exact vectorized EPSG:32649 (UTM 49N) -> EPSG:3857 (Web Mercator) warping in NumPy so
every coastline, bridge, and building snaps pixel-accurately onto online Leaflet basemaps.

Usage:
    python scripts/07_build_interactive_map.py
"""

from __future__ import annotations

import base64
import csv
import io
import json
import math
import sys
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import geotiff_lite as gt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "data" / "manifests" / "selected_pair.json"
LABELS_CSV = ROOT / "data" / "labels" / "qianhai_200pts_labels.csv"
ML_METRICS_PATH = ROOT / "outputs" / "metrics" / "03_ml_evaluation_summary.json"
OUT_HTML = ROOT / "outputs" / "maps" / "qianhai_change_map.html"


def wgs84_to_utm49_vec(lon_deg: np.ndarray, lat_deg: np.ndarray, zone: int = 49) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized exact WGS84 (lon, lat) -> UTM (easting, northing) in meters."""
    a = 6378137.0
    f = 1.0 / 298.257223563
    e2 = f * (2.0 - f)
    ep2 = e2 / (1.0 - e2)
    k0 = 0.9996

    lat = np.radians(lat_deg)
    lon = np.radians(lon_deg)
    lon0 = math.radians((zone - 1) * 6 - 180 + 3)

    sin_lat = np.sin(lat)
    cos_lat = np.cos(lat)
    tan_lat = np.tan(lat)

    N = a / np.sqrt(1.0 - e2 * sin_lat * sin_lat)
    T = tan_lat * tan_lat
    C = ep2 * cos_lat * cos_lat
    A = cos_lat * (lon - lon0)

    M = a * (
        (1.0 - e2 / 4.0 - 3.0 * e2**2 / 64.0 - 5.0 * e2**3 / 256.0) * lat
        - (3.0 * e2 / 8.0 + 3.0 * e2**2 / 32.0 + 45.0 * e2**3 / 1024.0) * np.sin(2.0 * lat)
        + (15.0 * e2**2 / 256.0 + 45.0 * e2**3 / 1024.0) * np.sin(4.0 * lat)
        - (35.0 * e2**3 / 3072.0) * np.sin(6.0 * lat)
    )

    easting = 500000.0 + k0 * N * (
        A
        + (1.0 - T + C) * A**3 / 6.0
        + (5.0 - 18.0 * T + T * T + 72.0 * C - 58.0 * ep2) * A**5 / 120.0
    )
    northing = k0 * (
        M
        + N * tan_lat * (
            A**2 / 2.0
            + (5.0 - T + 9.0 * C + 4.0 * C * C) * A**4 / 24.0
            + (61.0 - 58.0 * T + T * T + 600.0 * C - 330.0 * ep2) * A**6 / 720.0
        )
    )
    return easting, northing


def lat_to_merc_y(lat_deg: float) -> float:
    return math.log(math.tan(math.pi / 4.0 + math.radians(lat_deg) / 2.0))


def merc_y_to_lat_vec(my: np.ndarray) -> np.ndarray:
    return np.degrees(2.0 * np.arctan(np.exp(my)) - math.pi / 2.0)


def compute_utm_to_merc_lut(
    origin_x: float,
    origin_y: float,
    res: float,
    src_h: int,
    src_w: int,
    zone: int = 49,
    out_size: int = 900,
) -> tuple[list[list[float]], np.ndarray, np.ndarray, np.ndarray]:
    """Build an exact inverse-mapping LUT from a Web-Mercator target raster to UTM source pixel (row, col)."""
    left, top = origin_x, origin_y
    right, bottom = origin_x + src_w * res, origin_y - src_h * res
    corners = [
        gt.utm_to_wgs84(left, bottom, zone),
        gt.utm_to_wgs84(right, bottom, zone),
        gt.utm_to_wgs84(left, top, zone),
        gt.utm_to_wgs84(right, top, zone),
    ]
    west = min(c[0] for c in corners)
    east = max(c[0] for c in corners)
    south = min(c[1] for c in corners)
    north = max(c[1] for c in corners)

    my_s, my_n = lat_to_merc_y(south), lat_to_merc_y(north)
    aspect = (my_n - my_s) / math.radians(east - west)
    out_w = out_size
    out_h = int(round(out_w * aspect))

    lons = np.linspace(west, east, out_w, dtype=np.float64)
    mys = np.linspace(my_n, my_s, out_h, dtype=np.float64)
    lats = merc_y_to_lat_vec(mys)
    lon_grid, lat_grid = np.meshgrid(lons, lats)

    east_g, north_g = wgs84_to_utm49_vec(lon_grid, lat_grid, zone=zone)
    src_col = np.rint((east_g - origin_x) / res - 0.5).astype(np.int32)
    src_row = np.rint((origin_y - north_g) / res - 0.5).astype(np.int32)
    in_bounds = (src_row >= 0) & (src_row < src_h) & (src_col >= 0) & (src_col < src_w)

    bounds_wgs84 = [[round(south, 6), round(west, 6)], [round(north, 6), round(east, 6)]]
    return bounds_wgs84, src_row, src_col, in_bounds


def warp_rgba(src_rgba: np.ndarray, src_row: np.ndarray, src_col: np.ndarray, in_bounds: np.ndarray) -> np.ndarray:
    h, w = in_bounds.shape
    out = np.zeros((h, w, 4), dtype=np.uint8)
    rr = np.where(in_bounds, src_row, 0)
    cc = np.where(in_bounds, src_col, 0)
    out[in_bounds] = src_rgba[rr[in_bounds], cc[in_bounds]]
    return out


def encode_png_data_uri(rgba: np.ndarray, jpeg_quality: int | None = None) -> str:
    buf = io.BytesIO()
    if jpeg_quality is not None:
        # Use PNG with transparency if corners are transparent, or clean PNG
        Image.fromarray(rgba, mode="RGBA").save(buf, format="PNG", optimize=True)
        mime = "image/png"
    else:
        Image.fromarray(rgba, mode="RGBA").save(buf, format="PNG", optimize=True)
        mime = "image/png"
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def load_rgb_rgba(scene_dir: Path, lo: float = 0.015, hi: float = 0.28) -> np.ndarray:
    chans = []
    for b in ("B04", "B03", "B02"):
        info = gt.read_geotiff_info(scene_dir / f"{b}.tif")
        l, bnd, r, t = info.bounds
        raw, _ = gt.read_geotiff_bounds(scene_dir / f"{b}.tif", l, bnd, r, t)
        refl = raw.astype(np.float32) * (info.scale or 1.0) + (info.offset or 0.0)
        chans.append(refl)
    rgb = np.stack(chans, axis=-1)
    s = np.clip((rgb - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    u8 = np.clip(np.power(np.nan_to_num(s, nan=0.0), 1.0 / 1.2) * 255.0, 0, 255).astype(np.uint8)
    alpha = np.full(u8.shape[:2], 255, dtype=np.uint8)
    return np.dstack([u8, alpha])


def extract_top_hotspots(
    mask: np.ndarray,
    prob_map: np.ndarray,
    dndvi: np.ndarray,
    origin_x: float,
    origin_y: float,
    res: float,
    zone: int = 49,
    min_pixels: int = 25,
    top_n: int = 15,
) -> list[dict[str, Any]]:
    h, w = mask.shape
    ys, xs = np.nonzero(mask)
    visited = np.zeros((h, w), dtype=bool)
    neighbors = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))
    patches: list[dict[str, Any]] = []

    for sy, sx in zip(ys.tolist(), xs.tolist()):
        if visited[sy, sx]:
            continue
        q = deque([(sy, sx)])
        visited[sy, sx] = True
        pts = []
        while q:
            r, c = q.popleft()
            pts.append((r, c))
            for dr, dc in neighbors:
                nr, nc = r + dr, c + dc
                if 0 <= nr < h and 0 <= nc < w and mask[nr, nc] and not visited[nr, nc]:
                    visited[nr, nc] = True
                    q.append((nr, nc))
        if len(pts) >= min_pixels:
            pr = np.array([p[0] for p in pts], dtype=np.int32)
            pc = np.array([p[1] for p in pts], dtype=np.int32)
            cr, cc = float(pr.mean()), float(pc.mean())
            lon, lat = gt.utm_to_wgs84(origin_x + (cc + 0.5) * res, origin_y - (cr + 0.5) * res, zone)
            mean_d = float(np.nanmean(dndvi[pr, pc]))
            mean_p = float(np.nanmean(prob_map[pr, pc]))
            area_ha = round(len(pts) * 0.01, 2)

            if mean_d <= -0.15:
                ctype = "毁绿/清表施工 (Veg Loss)"
                color = "#ef4444"
                uav_note = "高优先级：疑似大规模清表/土建动工，建议低空无人机航拍核查边界与施工进度。"
            elif mean_d >= 0.15:
                ctype = "竣工绿化/公园 (Greening)"
                color = "#10b981"
                uav_note = "中优先级：裸土转为绿化或滨海公园竣工，建议无人机巡检生态修复覆盖度。"
            else:
                ctype = "裸土→建筑/硬化 (Built-up)"
                color = "#f97316"
                uav_note = "高优先级：非植被区主体建设（单指标 ΔNDVI 易漏检），建议低空倾斜摄影三维建图复核。"

            patches.append({
                "rank": 0,
                "area_ha": area_ha,
                "pixel_count": len(pts),
                "lat": round(lat, 5),
                "lon": round(lon, 5),
                "mean_dndvi": round(mean_d, 3),
                "mean_prob": round(mean_p, 3),
                "change_type": ctype,
                "color": color,
                "uav_dispatch": uav_note,
            })

    patches.sort(key=lambda d: d["pixel_count"], reverse=True)
    top = patches[:top_n]
    for i, p in enumerate(top, start=1):
        p["rank"] = i
    return top


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>深圳前海 Sentinel-2 地表变化检测交互地图 (2023-11-20 → 2026-01-08)</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" />
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>
  html, body, #map { height: 100%; width: 100%; margin: 0; padding: 0; background: #0f172a; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Microsoft YaHei", sans-serif; }
  .hud-card {
    position: absolute; top: 14px; left: 54px; z-index: 1000;
    background: rgba(15, 23, 42, 0.90); color: #f1f5f9;
    border: 1px solid #334155; border-radius: 12px; padding: 14px 16px;
    max-width: 375px; box-shadow: 0 10px 28px rgba(0,0,0,0.45);
    backdrop-filter: blur(8px);
  }
  .hud-card h2 { margin: 0 0 4px 0; font-size: 15px; font-weight: 800; color: #f8fafc; }
  .hud-sub { font-size: 12px; color: #94a3b8; margin-bottom: 10px; }
  .kpi-grid { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 6px; margin-bottom: 10px; }
  .kpi { background: #1e293b; border: 1px solid #334155; border-radius: 8px; padding: 6px 8px; text-align: center; }
  .kpi .val { font-size: 15px; font-weight: 800; color: #34d399; }
  .kpi .lbl { font-size: 11px; color: #94a3b8; }
  .ctrl-row { display: flex; align-items: center; justify-content: space-between; gap: 8px; margin-top: 8px; font-size: 12px; }
  .ctrl-row input[type=range] { flex: 1; accent-color: #3b82f6; }
  .btn-row { display: flex; gap: 6px; margin-top: 9px; flex-wrap: wrap; }
  .hud-btn {
    cursor: pointer; background: #1e293b; color: #e2e8f0; border: 1px solid #475569;
    border-radius: 7px; padding: 5px 9px; font-size: 12px; font-weight: 600;
  }
  .hud-btn:hover { background: #334155; }
  .hud-btn.active { background: #2563eb; border-color: #3b82f6; color: white; }
  .legend {
    position: absolute; bottom: 22px; left: 14px; z-index: 1000;
    background: rgba(15, 23, 42, 0.90); color: #e2e8f0;
    border: 1px solid #334155; border-radius: 10px; padding: 10px 14px;
    font-size: 12px; line-height: 1.8; box-shadow: 0 8px 20px rgba(0,0,0,0.4);
  }
  .sw { display: inline-block; width: 12px; height: 12px; border-radius: 3px; margin-right: 6px; vertical-align: middle; }
  .leaflet-popup-content-wrapper { background: #0f172a; color: #f1f5f9; border: 1px solid #334155; border-radius: 10px; }
  .leaflet-popup-tip { background: #0f172a; }
  .pop-title { font-weight: 800; font-size: 13px; margin-bottom: 4px; }
  .pop-meta { font-size: 12px; color: #cbd5e1; line-height: 1.55; }
  .pop-uav { margin-top: 6px; padding: 6px 8px; background: #1e293b; border-left: 3px solid #38bdf8; border-radius: 4px; font-size: 11px; color: #bae6fd; }
  .hud-toggle { position: absolute; top: 8px; right: 10px; background: transparent; border: none; color: #94a3b8; cursor: pointer; font-size: 14px; }
</style>
</head>
<body>
<div id="map"></div>

<div class="hud-card" id="hud">
  <button class="hud-toggle" onclick="toggleHud()" title="折叠/展开">✕</button>
  <h2>🛰️ 深圳前海地表变化检测交互地图</h2>
  <div class="hud-sub">Sentinel-2 L2A (10m) · __T1_DATE__ → __T2_DATE__ · 卫星普查 + 低空巡检协同</div>
  <div class="kpi-grid">
    <div class="kpi"><div class="val">__RF_AREA__ km²</div><div class="lbl">RF 检出变化 (4.4%)</div></div>
    <div class="kpi"><div class="val">__RF_F1__</div><div class="lbl">5-Fold CV F1</div></div>
    <div class="kpi"><div class="val">__RF_AUC__</div><div class="lbl">ROC-AUC (PR __RF_PR__)</div></div>
  </div>
  <div class="ctrl-row">
    <span>变化图层透明度</span>
    <input id="op-slider" type="range" min="0" max="100" value="85" oninput="setChangeOpacity(this.value)" />
    <span id="op-val">85%</span>
  </div>
  <div class="ctrl-row">
    <span>T1 ↔ T2 真彩色淡入</span>
    <input id="t2-slider" type="range" min="0" max="100" value="100" oninput="setT2Opacity(this.value)" />
    <span id="t2-val">T2</span>
  </div>
  <div class="btn-row">
    <button class="hud-btn active" id="btn-w3" onclick="switchMode('w3')">Week 3 随机森林</button>
    <button class="hud-btn" id="btn-prob" onclick="switchMode('prob')">变化概率热力</button>
    <button class="hud-btn" id="btn-w2" onclick="switchMode('w2')">Week 2 基线对比</button>
    <button class="hud-btn" id="btn-blink" onclick="toggleBlink()">⚡ T1/T2 闪烁</button>
  </div>
  <div class="btn-row">
    <button class="hud-btn" onclick="flyToSpot(22.538, 113.862, 15)">📍 腾讯企鹅岛</button>
    <button class="hud-btn" onclick="flyToSpot(22.535, 113.888, 15)">📍 前海桂湾水岸</button>
    <button class="hud-btn" onclick="flyToSpot(22.548, 113.873, 15)">📍 欢乐港湾北岸</button>
    <button class="hud-btn" onclick="flyToSpot(22.525, 113.890, 13)">🗺️ 全览</button>
  </div>
</div>

<div class="legend">
  <div style="font-weight:700; margin-bottom:2px;">图例（Week 3 随机森林，≥ 0.25 ha）</div>
  <div><span class="sw" style="background:#ef4444;"></span>毁绿 / 清表施工（__VEG_LOSS__ km²）</div>
  <div><span class="sw" style="background:#10b981;"></span>竣工绿化 / 滨海公园（__GREENING__ km²）</div>
  <div><span class="sw" style="background:#f97316;"></span>裸土 → 建筑/硬化（__BUILTUP__ km²，单指标易漏检）</div>
  <div><span class="sw" style="background:#facc15;"></span>Week 2 基线水体假变化（3.94 km² → 已清零 93%）</div>
  <div style="color:#94a3b8; font-size:11px; margin-top:4px;">Olofsson 分层无偏面积估计：__OLOF_EST__ ± __OLOF_CI__ km² (95% CI)</div>
</div>

<script>
const BOUNDS = __BOUNDS_JSON__;
const IMG_T1 = "__IMG_T1__";
const IMG_T2 = "__IMG_T2__";
const IMG_W3 = "__IMG_W3__";
const IMG_PROB = "__IMG_PROB__";
const IMG_W2 = "__IMG_W2__";
const HOTSPOTS = __HOTSPOTS_JSON__;
const SAMPLES = __SAMPLES_JSON__;

const map = L.map('map', {
  center: [22.525, 113.890],
  zoom: 13,
  minZoom: 11,
  maxZoom: 18,
  preferCanvas: true
});

// Online basemaps (including domestic Gaode + CartoDB + Esri so it works smoothly in China & globally)
const baseGaodeDark = L.tileLayer('https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png', {
  attribution: '&copy; CARTO &copy; OpenStreetMap', maxZoom: 19
});
const baseGaodeRoad = L.tileLayer('https://webrd0{s}.is.autonavi.com/appmaptile?lang=zh_cn&size=1&scale=1&style=8&x={x}&y={y}&z={z}', {
  subdomains: ['1', '2', '3', '4'], attribution: '&copy; 高德地图', maxZoom: 18
});
const baseEsriSat = L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}', {
  attribution: '&copy; Esri World Imagery', maxZoom: 18
});
baseGaodeDark.addTo(map);

// Pixel-aligned Web Mercator Sentinel-2 overlays
const lyrT1 = L.imageOverlay(IMG_T1, BOUNDS, { opacity: 1.0, interactive: false }).addTo(map);
const lyrT2 = L.imageOverlay(IMG_T2, BOUNDS, { opacity: 1.0, interactive: false }).addTo(map);
const lyrW3 = L.imageOverlay(IMG_W3, BOUNDS, { opacity: 0.85, interactive: false }).addTo(map);
const lyrProb = L.imageOverlay(IMG_PROB, BOUNDS, { opacity: 0.80, interactive: false });
const lyrW2 = L.imageOverlay(IMG_W2, BOUNDS, { opacity: 0.85, interactive: false });

// ROI bounding rectangle
const roiRect = L.rectangle(BOUNDS, { color: '#38bdf8', weight: 1.5, fill: false, dashArray: '6,5' }).addTo(map);

// Top-15 Change Hotspots (Low-Altitude Drone Dispatch Markers)
const hotspotGroup = L.layerGroup();
HOTSPOTS.forEach(h => {
  const m = L.circleMarker([h.lat, h.lon], {
    radius: Math.max(6, Math.min(13, 5 + Math.sqrt(h.area_ha))),
    color: '#ffffff',
    weight: 2,
    fillColor: h.color,
    fillOpacity: 0.92
  });
  m.bindPopup(
    `<div class="pop-title">#${h.rank} 变化热点 · ${h.change_type}</div>` +
    `<div class="pop-meta">` +
    `<b>面积</b>：${h.area_ha} ha (${(h.area_ha * 0.01).toFixed(3)} km²)<br/>` +
    `<b>坐标</b>：${h.lat.toFixed(5)}°N, ${h.lon.toFixed(5)}°E<br/>` +
    `<b>平均 ΔNDVI</b>：${h.mean_dndvi >= 0 ? '+' : ''}${h.mean_dndvi} | <b>RF 置信度</b>：${(h.mean_prob * 100).toFixed(1)}%` +
    `</div>` +
    `<div class="pop-uav">🚁 <b>低空巡检协同建议</b>：${h.uav_dispatch}</div>`
  );
  m.addTo(hotspotGroup);
});
hotspotGroup.addTo(map);

// 199 Human-Labeled Validation Points Layer (toggleable in layer control)
const sampleGroup = L.layerGroup();
SAMPLES.forEach(s => {
  const col = s.label === 1 ? '#ef4444' : '#38bdf8';
  const m = L.circleMarker([s.lat, s.lon], {
    radius: 4.5,
    color: '#0f172a',
    weight: 1.2,
    fillColor: col,
    fillOpacity: 0.88
  });
  m.bindPopup(
    `<div class="pop-title">${s.point_id} · 人工判读: ${s.label === 1 ? '真实变化 (1)' : '未变化 (0)'}</div>` +
    `<div class="pop-meta">` +
    `坐标: ${s.lat.toFixed(5)}°N, ${s.lon.toFixed(5)}°E<br/>` +
    `分层: ${s.stratum}<br/>` +
    `ΔNDVI=${s.dndvi}, ΔBright=${s.dbright}, CVA=${s.cva_mag}` +
    `</div>`
  );
  m.addTo(sampleGroup);
});

L.control.layers(
  {
    "暗色底图 (CartoDB Dark)": baseGaodeDark,
    "高德中文路网": baseGaodeRoad,
    "Esri 高清卫星底图": baseEsriSat
  },
  {
    "Sentinel-2 T1 (2023-11-20)": lyrT1,
    "Sentinel-2 T2 (2026-01-08)": lyrT2,
    "Week 3 随机森林变化图": lyrW3,
    "Week 3 变化概率热力图": lyrProb,
    "Week 2 朴素 ΔNDVI 基线对比": lyrW2,
    "Top-15 变化热点 (低空巡检建议)": hotspotGroup,
    "199 个人工目视验证点": sampleGroup,
    "研究区边界 (10.5×10.2 km)": roiRect
  },
  { collapsed: true }
).addTo(map);

let currentMode = 'w3';
let blinkTimer = null;
let blinkOn = false;

function setChangeOpacity(val) {
  const op = Number(val) / 100.0;
  document.getElementById('op-val').textContent = val + '%';
  lyrW3.setOpacity(op);
  lyrProb.setOpacity(op);
  lyrW2.setOpacity(op);
}

function setT2Opacity(val) {
  const op = Number(val) / 100.0;
  lyrT2.setOpacity(op);
  document.getElementById('t2-val').textContent = val == 0 ? 'T1' : (val == 100 ? 'T2' : val + '%');
}

function switchMode(mode) {
  currentMode = mode;
  [lyrW3, lyrProb, lyrW2].forEach(l => map.removeLayer(l));
  ['btn-w3', 'btn-prob', 'btn-w2'].forEach(id => document.getElementById(id).classList.remove('active'));
  if (mode === 'w3') { lyrW3.addTo(map); document.getElementById('btn-w3').classList.add('active'); }
  else if (mode === 'prob') { lyrProb.addTo(map); document.getElementById('btn-prob').classList.add('active'); }
  else { lyrW2.addTo(map); document.getElementById('btn-w2').classList.add('active'); }
}

function toggleBlink() {
  const btn = document.getElementById('btn-blink');
  if (blinkTimer) {
    clearInterval(blinkTimer); blinkTimer = null;
    btn.classList.remove('active');
    setT2Opacity(100);
    document.getElementById('t2-slider').value = 100;
    return;
  }
  btn.classList.add('active');
  blinkTimer = setInterval(() => {
    blinkOn = !blinkOn;
    const v = blinkOn ? 0 : 100;
    setT2Opacity(v);
    document.getElementById('t2-slider').value = v;
  }, 850);
}

function flyToSpot(lat, lon, z) {
  map.flyTo([lat, lon], z, { duration: 0.8 });
}

function toggleHud() {
  const hud = document.getElementById('hud');
  hud.style.display = 'none';
}

map.fitBounds(BOUNDS, { padding: [24, 24] });
</script>
</body>
</html>
"""


def make_prob_rgba(prob: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Transparent-to-hot heatmap for P(change) >= 0.25."""
    h, w = prob.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    show = valid & (prob >= 0.25)
    v = np.clip((prob - 0.25) / 0.70, 0.0, 1.0)
    stops = np.array([0.0, 0.35, 0.70, 1.0])
    cols = np.array([
        [56, 189, 248],   # sky cyan
        [250, 204, 21],   # amber yellow
        [249, 115, 22],   # vivid orange
        [239, 68, 68],    # hot red
    ], dtype=np.float32)
    for ch in range(3):
        rgba[..., ch] = np.clip(np.interp(v, stops, cols[:, ch]), 0, 255).astype(np.uint8)
    alpha = np.clip(v * 230.0 + 45.0, 0, 245).astype(np.uint8)
    rgba[..., 3] = np.where(show, alpha, 0)
    return rgba


def main() -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    ml_summary = json.loads(ML_METRICS_PATH.read_text(encoding="utf-8"))
    roi = manifest["roi"]
    t1_info = manifest["scenes"]["t1"]
    t2_info = manifest["scenes"]["t2"]

    ml_dir = ROOT / "data" / "processed" / roi / "ml"
    base_dir = ROOT / "data" / "processed" / roi / "baseline"

    mask_info = gt.read_geotiff_info(ml_dir / "change_mask_best.tif")
    l, b, r, t = mask_info.bounds
    ml_mask_u8, _ = gt.read_geotiff_bounds(ml_dir / "change_mask_best.tif", l, b, r, t)
    rf_prob, _ = gt.read_geotiff_bounds(ml_dir / "change_prob_rf.tif", l, b, r, t)
    dndvi, _ = gt.read_geotiff_bounds(base_dir / "delta_ndvi.tif", l, b, r, t)
    base_raw_u8, _ = gt.read_geotiff_bounds(base_dir / "change_mask_raw.tif", l, b, r, t)

    scl1_20, _ = gt.read_geotiff_bounds(ROOT / t1_info["dir"] / "SCL.tif", l, b, r, t)
    scl2_20, _ = gt.read_geotiff_bounds(ROOT / t2_info["dir"] / "SCL.tif", l, b, r, t)
    scl1 = np.repeat(np.repeat(scl1_20, 2, axis=0), 2, axis=1)
    scl2 = np.repeat(np.repeat(scl2_20, 2, axis=0), 2, axis=1)
    water_both = (scl1 == 6) & (scl2 == 6)
    valid = rf_prob >= 0.0

    H, W = ml_mask_u8.shape
    zone = (mask_info.epsg - 32600) if mask_info.epsg else 49
    print("Computing exact EPSG:32649 -> Web Mercator (EPSG:3857) lookup table...")
    bounds_wgs84, sr, sc, in_b = compute_utm_to_merc_lut(mask_info.origin_x, mask_info.origin_y, mask_info.res_x, H, W, zone=zone, out_size=900)

    # Prepare RGBA overlays in UTM space, then warp to Web Mercator
    t1_rgba = load_rgb_rgba(ROOT / t1_info["dir"])
    t2_rgba = load_rgb_rgba(ROOT / t2_info["dir"])

    w3_rgba = np.zeros((H, W, 4), dtype=np.uint8)
    ml_bool = ml_mask_u8 > 0
    w3_rgba[ml_bool & (dndvi <= -0.15)] = (239, 68, 68, 225)     # Red: veg loss
    w3_rgba[ml_bool & (dndvi >= 0.15)] = (16, 185, 129, 225)     # Green: greening
    w3_rgba[ml_bool & (np.abs(dndvi) < 0.15)] = (249, 115, 22, 230)  # Orange: bare->building

    w2_rgba = np.zeros((H, W, 4), dtype=np.uint8)
    b_bool = base_raw_u8 > 0
    w2_rgba[b_bool & (~water_both) & (dndvi < 0)] = (239, 68, 68, 215)
    w2_rgba[b_bool & (~water_both) & (dndvi >= 0)] = (16, 185, 129, 215)
    w2_rgba[b_bool & water_both] = (250, 204, 21, 225)  # Yellow water FP

    prob_rgba = make_prob_rgba(rf_prob, valid)

    print("Warping and encoding 5 interactive overlays...")
    uri_t1 = encode_png_data_uri(warp_rgba(t1_rgba, sr, sc, in_b))
    uri_t2 = encode_png_data_uri(warp_rgba(t2_rgba, sr, sc, in_b))
    uri_w3 = encode_png_data_uri(warp_rgba(w3_rgba, sr, sc, in_b))
    uri_prob = encode_png_data_uri(warp_rgba(prob_rgba, sr, sc, in_b))
    uri_w2 = encode_png_data_uri(warp_rgba(w2_rgba, sr, sc, in_b))

    hotspots = extract_top_hotspots(ml_bool, rf_prob, dndvi, mask_info.origin_x, mask_info.origin_y, mask_info.res_x, zone=zone)

    samples = []
    with open(LABELS_CSV, "r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if row["label"] in ("0", "1"):
                samples.append({
                    "point_id": row["point_id"],
                    "lat": float(row["lat"]),
                    "lon": float(row["lon"]),
                    "label": int(row["label"]),
                    "stratum": row["stratum"],
                    "dndvi": row["dndvi"],
                    "dbright": row["dbright"],
                    "cva_mag": row["cva_mag"],
                })

    rf_m = ml_summary["models_5fold_cv"][ml_summary["best_model_key"]]
    area = ml_summary["area_statistics"]
    olof = ml_summary["olofsson_unbiased_area"]

    html = (
        HTML_TEMPLATE
        .replace("__T1_DATE__", t1_info["date"])
        .replace("__T2_DATE__", t2_info["date"])
        .replace("__RF_AREA__", f"{area['ml_filtered_km2']:.2f}")
        .replace("__RF_F1__", f"{rf_m['f1']:.3f}")
        .replace("__RF_AUC__", f"{rf_m['roc_auc']:.3f}")
        .replace("__RF_PR__", f"{rf_m['pr_auc']:.3f}")
        .replace("__VEG_LOSS__", f"{area['ml_veg_loss_km2']:.2f}")
        .replace("__GREENING__", f"{area['ml_greening_km2']:.2f}")
        .replace("__BUILTUP__", f"{area['ml_builtup_km2']:.2f}")
        .replace("__OLOF_EST__", f"{olof['estimated_true_change_km2']:.2f}")
        .replace("__OLOF_CI__", f"{olof['ci95_halfwidth_km2']:.2f}")
        .replace("__BOUNDS_JSON__", json.dumps(bounds_wgs84))
        .replace("__IMG_T1__", uri_t1)
        .replace("__IMG_T2__", uri_t2)
        .replace("__IMG_W3__", uri_w3)
        .replace("__IMG_PROB__", uri_prob)
        .replace("__IMG_W2__", uri_w2)
        .replace("__HOTSPOTS_JSON__", json.dumps(hotspots, ensure_ascii=False))
        .replace("__SAMPLES_JSON__", json.dumps(samples, ensure_ascii=False))
    )

    OUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    OUT_HTML.write_text(html, encoding="utf-8")
    print(f"Saved interactive zoomable map -> {OUT_HTML} ({OUT_HTML.stat().st_size / 1e6:.2f} MB)")
    print(f"WGS84 aligned bounds: {bounds_wgs84} | Hotspots: {len(hotspots)} | Validation pts: {len(samples)}")
    for h in hotspots[:5]:
        print(f"  Hotspot #{h['rank']}: {h['area_ha']:5.2f} ha | ({h['lat']:.4f}N, {h['lon']:.4f}E) | {h['change_type']} | dNDVI={h['mean_dndvi']:+.3f}")


if __name__ == "__main__":
    main()
