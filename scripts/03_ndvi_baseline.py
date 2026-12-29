"""Week 2 Minimal Baseline: Two-date calibrated NDVI differencing, thresholding, connected-component filtering,
and structured false-change error diagnosis.

Usage:
    python scripts/03_ndvi_baseline.py
    python scripts/03_ndvi_baseline.py --threshold 0.20 --min-pixels 25
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
import geotiff_lite as gt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "data" / "manifests" / "selected_pair.json"
OUT_FIG_MAIN = ROOT / "outputs" / "figures" / "02_ndvi_baseline_overview.png"
OUT_FIG_CROPS = ROOT / "outputs" / "figures" / "02_error_analysis_crops.png"
OUT_METRICS = ROOT / "outputs" / "metrics" / "02_ndvi_baseline_summary.json"

SCL_NAMES = {
    0: "NoData",
    1: "Saturated",
    2: "Dark/Shadow",
    3: "CloudShadow",
    4: "Vegetation",
    5: "Urban/Bare",
    6: "Water",
    7: "Unclassified",
    8: "CloudMed",
    9: "CloudHigh",
    10: "Cirrus",
    11: "Snow/Ice",
}
SCL_INVALID_OR_CLOUD = [0, 1, 3, 8, 9, 10]


def load_band(path: Path) -> tuple[np.ndarray, gt.GeoTIFFInfo]:
    info = gt.read_geotiff_info(path)
    l, b, r, t = info.bounds
    arr, _ = gt.read_geotiff_bounds(path, l, b, r, t)
    return arr, info


def to_reflectance(raw: np.ndarray, info: gt.GeoTIFFInfo) -> np.ndarray:
    scale = info.scale if info.scale is not None else 1.0
    offset = info.offset if info.offset is not None else 0.0
    refl = raw.astype(np.float32) * scale + offset
    if info.nodata is not None:
        refl[raw == info.nodata] = np.nan
    return refl


def compute_ndvi(scene_dir: Path) -> tuple[np.ndarray, np.ndarray, gt.GeoTIFFInfo]:
    b04_raw, info4 = load_band(scene_dir / "B04.tif")
    b08_raw, info8 = load_band(scene_dir / "B08.tif")
    scl_20m, _ = load_band(scene_dir / "SCL.tif")
    scl_10m = np.repeat(np.repeat(scl_20m, 2, axis=0), 2, axis=1)

    red = to_reflectance(b04_raw, info4)
    nir = to_reflectance(b08_raw, info8)
    denom = nir + red
    ndvi = np.where(np.isfinite(denom) & (np.abs(denom) > 1e-5), (nir - red) / denom, np.nan).astype(np.float32)
    # Clip extreme noise outliers over dark water where red+nir ~ 0
    ndvi = np.clip(ndvi, -1.0, 1.0)
    return ndvi, scl_10m, info4


def load_rgb_u8(scene_dir: Path, lo: float = 0.015, hi: float = 0.28) -> np.ndarray:
    chans = []
    for b in ("B04", "B03", "B02"):
        raw, info = load_band(scene_dir / f"{b}.tif")
        chans.append(to_reflectance(raw, info))
    rgb = np.stack(chans, axis=-1)
    stretched = np.clip((rgb - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    stretched = np.power(np.nan_to_num(stretched, nan=0.0), 1.0 / 1.2)
    return np.clip(stretched * 255.0, 0, 255).astype(np.uint8)


def connected_components_8(mask: np.ndarray, min_pixels: int) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Exact 8-connected component labeling & minimum-area filtering (pure Python + NumPy)."""
    h, w = mask.shape
    labels = np.zeros((h, w), dtype=np.int32)
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return labels, []

    visited = np.zeros((h, w), dtype=bool)
    kept_patches: list[dict[str, Any]] = []
    next_id = 1
    neighbors = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))

    for sy, sx in zip(ys.tolist(), xs.tolist()):
        if visited[sy, sx]:
            continue
        q = deque([(sy, sx)])
        visited[sy, sx] = True
        pixels: list[tuple[int, int]] = []
        rmin = rmax = sy
        cmin = cmax = sx

        while q:
            r, c = q.popleft()
            pixels.append((r, c))
            if r < rmin: rmin = r
            if r > rmax: rmax = r
            if c < cmin: cmin = c
            if c > cmax: cmax = c
            for dr, dc in neighbors:
                nr, nc = r + dr, c + dc
                if 0 <= nr < h and 0 <= nc < w and mask[nr, nc] and not visited[nr, nc]:
                    visited[nr, nc] = True
                    q.append((nr, nc))

        if len(pixels) >= min_pixels:
            pr = np.array([p[0] for p in pixels], dtype=np.int32)
            pc = np.array([p[1] for p in pixels], dtype=np.int32)
            labels[pr, pc] = next_id
            kept_patches.append({
                "patch_id": next_id,
                "pixel_count": len(pixels),
                "area_m2": len(pixels) * 100,
                "area_ha": round(len(pixels) * 0.01, 2),
                "bbox_rc": [rmin, cmin, rmax, cmax],
                "centroid_rc": [round(float(pr.mean()), 1), round(float(pc.mean()), 1)],
            })
            next_id += 1

    kept_patches.sort(key=lambda d: d["pixel_count"], reverse=True)
    return labels, kept_patches


def enrich_patches(
    patches: list[dict[str, Any]],
    labels: np.ndarray,
    delta_ndvi: np.ndarray,
    ndvi1: np.ndarray,
    ndvi2: np.ndarray,
    scl1: np.ndarray,
    scl2: np.ndarray,
    grid_info: gt.GeoTIFFInfo,
) -> list[dict[str, Any]]:
    zone = (grid_info.epsg - 32600) if grid_info.epsg and 32601 <= grid_info.epsg <= 32660 else 49
    for p in patches:
        m = labels == p["patch_id"]
        cr, cc = p["centroid_rc"]
        easting = grid_info.origin_x + (cc + 0.5) * grid_info.res_x
        northing = grid_info.origin_y - (cr + 0.5) * grid_info.res_y
        lon, lat = gt.utm_to_wgs84(easting, northing, zone=zone)

        dvals = delta_ndvi[m]
        mean_d = float(np.nanmean(dvals))
        s1_vals, s1_cnts = np.unique(scl1[m], return_counts=True)
        s2_vals, s2_cnts = np.unique(scl2[m], return_counts=True)
        dom_s1 = int(s1_vals[np.argmax(s1_cnts)])
        dom_s2 = int(s2_vals[np.argmax(s2_cnts)])

        water_both_frac = float(((scl1[m] == 6) & (scl2[m] == 6)).mean())
        veg_both_frac = float(((scl1[m] == 4) & (scl2[m] == 4)).mean())
        dark_any_frac = float(((scl1[m] == 2) | (scl2[m] == 2)).mean())

        if water_both_frac >= 0.65:
            diag = "false_water_fluctuation"
        elif dark_any_frac >= 0.40:
            diag = "suspect_shadow_or_dark"
        elif veg_both_frac >= 0.70 and abs(mean_d) < 0.30:
            diag = "suspect_seasonal_veg"
        elif mean_d < 0:
            diag = "candidate_veg_loss_or_construction"
        else:
            diag = "candidate_greening_or_reclamation"

        p.update({
            "lon": round(lon, 5),
            "lat": round(lat, 5),
            "mean_delta_ndvi": round(mean_d, 4),
            "mean_ndvi_t1": round(float(np.nanmean(ndvi1[m])), 4),
            "mean_ndvi_t2": round(float(np.nanmean(ndvi2[m])), 4),
            "direction": "decrease" if mean_d < 0 else "increase",
            "dominant_scl_t1": SCL_NAMES.get(dom_s1, str(dom_s1)),
            "dominant_scl_t2": SCL_NAMES.get(dom_s2, str(dom_s2)),
            "water_both_frac": round(water_both_frac, 3),
            "veg_both_frac": round(veg_both_frac, 3),
            "dark_any_frac": round(dark_any_frac, 3),
            "auto_category": diag,
        })
    return patches


def render_delta_ndvi_u8(delta_ndvi: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Diverging palette: -0.45 deep red -> 0 neutral light gray -> +0.45 deep emerald green."""
    v = np.clip(np.nan_to_num(delta_ndvi, nan=0.0), -0.45, 0.45)
    stops = np.array([-0.45, -0.20, 0.0, 0.20, 0.45])
    colors = np.array([
        [180, 20, 30],
        [240, 125, 95],
        [245, 245, 245],
        [110, 200, 130],
        [15, 110, 55],
    ], dtype=np.float32)
    out = np.zeros((*v.shape, 3), dtype=np.uint8)
    for ch in range(3):
        out[..., ch] = np.clip(np.interp(v, stops, colors[:, ch]), 0, 255).astype(np.uint8)
    out[~valid] = (50, 50, 55)
    return out


def render_binary_overlay_u8(
    rgb2: np.ndarray,
    change_raw: np.ndarray,
    water_both: np.ndarray,
    delta_ndvi: np.ndarray,
) -> np.ndarray:
    """Overlay binary change mask onto dimmed grayscale T2 background, distinguishing land vs water-false-positive."""
    gray = (0.299 * rgb2[..., 0] + 0.587 * rgb2[..., 1] + 0.114 * rgb2[..., 2]).astype(np.float32)
    base = np.stack([gray * 0.55, gray * 0.55, gray * 0.58], axis=-1).astype(np.uint8)

    # Color coding:
    # Red = Land NDVI decrease (e.g. clearing / construction)
    # Bright Cyan-Green = Land NDVI increase (e.g. greening / reclamation-to-land)
    # Amber/Yellow = Persistent-water flagged by naive ΔNDVI (false positive!)
    land_loss = change_raw & (~water_both) & (delta_ndvi < 0)
    land_gain = change_raw & (~water_both) & (delta_ndvi >= 0)
    water_fp = change_raw & water_both

    base[land_loss] = (235, 50, 45)
    base[land_gain] = (30, 215, 135)
    base[water_fp] = (255, 195, 25)
    return base


def get_fonts() -> tuple[Any, Any, Any]:
    try:
        return (
            ImageFont.truetype("arialbd.ttf", 22),
            ImageFont.truetype("arialbd.ttf", 15),
            ImageFont.truetype("arial.ttf", 13),
        )
    except Exception:
        d = ImageFont.load_default()
        return d, d, d


def save_overview_figure(
    rgb1: np.ndarray,
    rgb2: np.ndarray,
    delta_img: np.ndarray,
    overlay_img: np.ndarray,
    t1_date: str,
    t2_date: str,
    stats: dict[str, Any],
    out_path: Path,
) -> None:
    font_title, font_sub, font_small = get_fonts()
    h, w = rgb1.shape[:2]
    pw, ph = 840, int(round(h * 840.0 / w))
    pad = 22
    header_h = 74
    label_h = 30
    footer_h = 44

    cw = 2 * pw + 3 * pad
    ch = header_h + 2 * (ph + label_h + pad) + footer_h
    canvas = Image.new("RGB", (cw, ch), (249, 250, 252))
    draw = ImageDraw.Draw(canvas)

    draw.text(
        (pad, 14),
        f"Week 2 Minimal Baseline: Calibrated dNDVI Change Detection - Shenzhen Qianhai ({t1_date} -> {t2_date})",
        fill=(18, 24, 38),
        font=font_title,
    )
    draw.text(
        (pad, 44),
        f"Rule: |dNDVI| >= {stats['threshold']:.2f} & 8-connected area >= {stats['min_area_ha']:.2f} ha | "
        f"Raw flagged: {stats['raw_total_km2']:.2f} km2 ({stats['raw_total_pct']:.2f}% of ROI) | "
        f"Water-FP portion: {stats['water_fp_km2']:.2f} km2 ({stats['water_fp_share_pct']:.1f}% of flagged) | "
        f"Land-only change: {stats['land_only_km2']:.2f} km2",
        fill=(70, 80, 95),
        font=font_small,
    )

    panels = [
        (rgb1, f"A. T1 True Color ({t1_date})"),
        (rgb2, f"B. T2 True Color ({t2_date})"),
        (delta_img, "C. Continuous dNDVI = NDVI(T2) - NDVI(T1)  [Red: loss | White: stable | Green: gain]"),
        (overlay_img, "D. Filtered Change Map  [Red: Land NDVI drop | Green: Land NDVI gain | Yellow: Water FP]"),
    ]
    for idx, (arr, lbl) in enumerate(panels):
        r, c = divmod(idx, 2)
        x0 = pad + c * (pw + pad)
        y0 = header_h + r * (ph + label_h + pad)
        draw.text((x0, y0 + 4), lbl, fill=(25, 32, 48), font=font_sub)
        im = Image.fromarray(arr).resize((pw, ph), Image.Resampling.BILINEAR)
        canvas.paste(im, (x0, y0 + label_h))

    # Compact legend strip at bottom
    fy = ch - footer_h + 10
    legend_items = [
        ((235, 50, 45), f"Land NDVI Decrease ({stats['land_loss_km2']:.2f} km2)"),
        ((30, 215, 135), f"Land NDVI Increase ({stats['land_gain_km2']:.2f} km2)"),
        ((255, 195, 25), f"Persistent-Water False Positive ({stats['water_fp_km2']:.2f} km2)"),
        ((50, 50, 55), "SCL Cloud/Shadow Masked"),
    ]
    lx = pad
    for col, txt in legend_items:
        draw.rectangle([lx, fy + 2, lx + 18, fy + 18], fill=col, outline=(80, 80, 80))
        draw.text((lx + 24, fy + 2), txt, fill=(35, 42, 55), font=font_small)
        lx += 390

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, optimize=True)


def pick_diagnostic_patches(patches: list[dict[str, Any]]) -> list[tuple[str, dict[str, Any]]]:
    """Select 6 diverse high-impact patches (true-change candidates + false-change types) for visual audit."""
    selected: list[tuple[str, dict[str, Any]]] = []
    used_ids: set[int] = set()

    def add_first(tag: str, pred) -> None:
        for p in patches:
            if p["patch_id"] not in used_ids and pred(p):
                selected.append((tag, p))
                used_ids.add(p["patch_id"])
                return

    # 1. Largest persistent-water false positive (e.g., Qianhai Bay turbidity / bridge glint)
    add_first("FALSE CHANGE (Water Turbidity/Glint)", lambda p: p["auto_category"] == "false_water_fluctuation")
    # 2. Largest land NDVI decrease (construction / clearing / earthwork)
    add_first("LAND NDVI DROP #1 (Construction/Clearing)", lambda p: p["auto_category"] == "candidate_veg_loss_or_construction")
    # 3. Second largest land NDVI decrease (distinct location > 100 px away)
    def far_from_selected(p: dict[str, Any], min_dist: float = 120.0) -> bool:
        r, c = p["centroid_rc"]
        for _, sp in selected:
            sr, sc = sp["centroid_rc"]
            if ((r - sr) ** 2 + (c - sc) ** 2) ** 0.5 < min_dist:
                return False
        return True

    add_first("LAND NDVI DROP #2 (Urban/Construction)", lambda p: p["auto_category"] == "candidate_veg_loss_or_construction" and far_from_selected(p))
    # 4. Largest land NDVI increase (greening / park / Penguin Island landscaping)
    add_first("LAND NDVI GAIN #1 (Greening/Park)", lambda p: p["auto_category"] == "candidate_greening_or_reclamation" and far_from_selected(p, 80.0))
    # 5. Second largest land NDVI increase
    add_first("LAND NDVI GAIN #2 (Greening/Rehab)", lambda p: p["auto_category"] == "candidate_greening_or_reclamation" and far_from_selected(p, 100.0))
    # 6. Suspect seasonal vegetation or urban shadow false positive
    add_first("SUSPECT SEASONAL VEG / SHADOW", lambda p: p["auto_category"] in ("suspect_seasonal_veg", "suspect_shadow_or_dark") and far_from_selected(p, 60.0))
    # Fallback if < 6
    while len(selected) < 6:
        before = len(selected)
        add_first("OTHER LARGE PATCH", lambda p: far_from_selected(p, 80.0))
        if len(selected) == before:
            break
    return selected


def save_error_analysis_crops(
    rgb1: np.ndarray,
    rgb2: np.ndarray,
    overlay_img: np.ndarray,
    labels: np.ndarray,
    selected_patches: list[tuple[str, dict[str, Any]]],
    t1_date: str,
    t2_date: str,
    out_path: Path,
) -> None:
    font_title, font_sub, font_small = get_fonts()
    h, w = rgb1.shape[:2]
    tile_sz = 260
    pad = 16
    row_hdr = 26
    header_h = 62
    nrows = len(selected_patches)

    # 3 columns per row: T1 RGB, T2 RGB, Overlay + Target Patch Highlighted
    cw = 3 * tile_sz + 4 * pad + 280
    ch = header_h + nrows * (tile_sz + row_hdr + pad) + pad
    canvas = Image.new("RGB", (cw, ch), (249, 250, 252))
    draw = ImageDraw.Draw(canvas)

    draw.text((pad, 12), "Week 2 Visual Error Analysis: Zoomed Inspection of Top Detected Patches", fill=(18, 24, 38), font=font_title)
    draw.text((pad, 40), f"Columns: [1] T1 RGB ({t1_date})   [2] T2 RGB ({t2_date})   [3] Change Overlay (target patch outline in white)   [4] Patch Diagnostics", fill=(70, 80, 95), font=font_small)

    for row_idx, (tag, p) in enumerate(selected_patches):
        rmin, cmin, rmax, cmax = p["bbox_rc"]
        cr, cc = int(round(p["centroid_rc"][0])), int(round(p["centroid_rc"][1]))
        half = max(65, int(max(rmax - rmin, cmax - cmin) * 0.72))
        half = min(half, 180)
        y0 = max(0, min(h - 2 * half, cr - half))
        x0 = max(0, min(w - 2 * half, cc - half))
        y1 = min(h, y0 + 2 * half)
        x1 = min(w, x0 + 2 * half)

        c1 = rgb1[y0:y1, x0:x1]
        c2 = rgb2[y0:y1, x0:x1]
        c3 = overlay_img[y0:y1, x0:x1].copy()

        # Draw crisp white 1-px outline around the specific target patch
        pm = labels[y0:y1, x0:x1] == p["patch_id"]
        edge = pm & (~(
            np.roll(pm, 1, axis=0) & np.roll(pm, -1, axis=0) &
            np.roll(pm, 1, axis=1) & np.roll(pm, -1, axis=1)
        ))
        c3[edge] = (255, 255, 255)

        ry = header_h + row_idx * (tile_sz + row_hdr + pad)
        draw.text(
            (pad, ry + 3),
            f"Case {row_idx + 1}: {tag}  |  Patch #{p['patch_id']} ({p['area_ha']:.2f} ha) at ({p['lat']:.4f}N, {p['lon']:.4f}E)",
            fill=(20, 30, 50),
            font=font_sub,
        )
        for col_idx, crop in enumerate((c1, c2, c3)):
            im = Image.fromarray(crop).resize((tile_sz, tile_sz), Image.Resampling.NEAREST)
            canvas.paste(im, (pad + col_idx * (tile_sz + pad), ry + row_hdr))

        # Diagnostics text box on the right
        tx = pad + 3 * (tile_sz + pad) + 4
        ty = ry + row_hdr + 8
        lines = [
            f"Area: {p['area_ha']:.2f} ha ({p['pixel_count']} px)",
            f"Center: {p['lat']:.4f}N, {p['lon']:.4f}E",
            f"Crop window: {(x1-x0)*10}m x {(y1-y0)*10}m",
            f"NDVI(T1): {p['mean_ndvi_t1']:+.3f}",
            f"NDVI(T2): {p['mean_ndvi_t2']:+.3f}",
            f"dNDVI:    {p['mean_delta_ndvi']:+.3f} ({p['direction']})",
            f"SCL T1 -> T2:",
            f"  {p['dominant_scl_t1']} -> {p['dominant_scl_t2']}",
            f"Water-both frac: {p['water_both_frac']*100:.1f}%",
            f"Veg-both frac:   {p['veg_both_frac']*100:.1f}%",
            f"Dark/Shadow any: {p['dark_any_frac']*100:.1f}%",
        ]
        for li, line in enumerate(lines):
            draw.text((tx, ty + li * 21), line, fill=(35, 42, 55), font=font_small)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, optimize=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Week 2 NDVI differencing baseline and error analysis.")
    parser.add_argument("--threshold", type=float, default=0.20, help="Absolute dNDVI threshold (default 0.20)")
    parser.add_argument("--min-pixels", type=int, default=25, help="Min connected component size in 10m pixels (25 = 0.25 ha)")
    args = parser.parse_args()

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    roi = manifest["roi"]
    t1_info = manifest["scenes"]["t1"]
    t2_info = manifest["scenes"]["t2"]
    t1_dir = ROOT / t1_info["dir"]
    t2_dir = ROOT / t2_info["dir"]

    ndvi1, scl1, grid_info = compute_ndvi(t1_dir)
    ndvi2, scl2, _ = compute_ndvi(t2_dir)
    delta_ndvi = (ndvi2 - ndvi1).astype(np.float32)

    valid = (
        np.isfinite(ndvi1)
        & np.isfinite(ndvi2)
        & (~np.isin(scl1, SCL_INVALID_OR_CLOUD))
        & (~np.isin(scl2, SCL_INVALID_OR_CLOUD))
    )
    water_both = valid & (scl1 == 6) & (scl2 == 6)
    roi_valid_px = int(valid.sum())
    roi_area_km2 = roi_valid_px * 100.0 / 1e6

    # Threshold sensitivity table
    sensitivity: list[dict[str, Any]] = []
    for tau in (0.15, 0.20, 0.25, 0.30):
        raw_m = valid & (np.abs(delta_ndvi) >= tau)
        lbl_tmp, patches_tmp = connected_components_8(raw_m, args.min_pixels)
        filt_m = lbl_tmp > 0
        wfp_m = filt_m & water_both
        land_m = filt_m & (~water_both)
        sensitivity.append({
            "threshold": tau,
            "unfiltered_km2": round(int(raw_m.sum()) * 1e-4, 3),
            "filtered_total_km2": round(int(filt_m.sum()) * 1e-4, 3),
            "filtered_pct_roi": round(100.0 * int(filt_m.sum()) / max(roi_valid_px, 1), 2),
            "water_fp_km2": round(int(wfp_m.sum()) * 1e-4, 3),
            "water_fp_share_pct": round(100.0 * int(wfp_m.sum()) / max(int(filt_m.sum()), 1), 1),
            "land_only_km2": round(int(land_m.sum()) * 1e-4, 3),
            "num_patches": len(patches_tmp),
        })

    # Main baseline at selected threshold
    raw_change = valid & (np.abs(delta_ndvi) >= args.threshold)
    labels_raw, patches_raw = connected_components_8(raw_change, args.min_pixels)
    change_filtered = labels_raw > 0
    patches_raw = enrich_patches(patches_raw, labels_raw, delta_ndvi, ndvi1, ndvi2, scl1, scl2, grid_info)

    # Land-only filtered mask (excluding persistent water before connected components)
    labels_land, patches_land = connected_components_8(raw_change & (~water_both), args.min_pixels)
    change_land_only = labels_land > 0

    # SCL transition breakdown of raw filtered change pixels (quantifies error sources!)
    trans_counts: dict[str, int] = {}
    s1_ch = scl1[change_filtered]
    s2_ch = scl2[change_filtered]
    pairs = s1_ch.astype(np.int32) * 100 + s2_ch.astype(np.int32)
    u_pairs, u_cnts = np.unique(pairs, return_counts=True)
    for code, cnt in sorted(zip(u_pairs.tolist(), u_cnts.tolist()), key=lambda x: -x[1]):
        c1, c2 = divmod(code, 100)
        key = f"{SCL_NAMES.get(c1, c1)} -> {SCL_NAMES.get(c2, c2)}"
        trans_counts[key] = cnt

    total_flagged_px = int(change_filtered.sum())
    water_fp_px = int((change_filtered & water_both).sum())
    land_loss_px = int((change_filtered & (~water_both) & (delta_ndvi < 0)).sum())
    land_gain_px = int((change_filtered & (~water_both) & (delta_ndvi >= 0)).sum())
    veg_veg_px = int((change_filtered & (scl1 == 4) & (scl2 == 4)).sum())
    dark_any_px = int((change_filtered & (~water_both) & ((scl1 == 2) | (scl2 == 2))).sum())

    stats = {
        "roi": roi,
        "t1_date": t1_info["date"],
        "t2_date": t2_info["date"],
        "threshold": args.threshold,
        "min_pixels": args.min_pixels,
        "min_area_ha": round(args.min_pixels * 0.01, 2),
        "roi_valid_area_km2": round(roi_area_km2, 3),
        "raw_unfiltered_km2": round(int(raw_change.sum()) * 1e-4, 3),
        "raw_total_km2": round(total_flagged_px * 1e-4, 3),
        "raw_total_pct": round(100.0 * total_flagged_px / max(roi_valid_px, 1), 2),
        "water_fp_km2": round(water_fp_px * 1e-4, 3),
        "water_fp_share_pct": round(100.0 * water_fp_px / max(total_flagged_px, 1), 1),
        "land_only_km2": round(int(change_land_only.sum()) * 1e-4, 3),
        "land_loss_km2": round(land_loss_px * 1e-4, 3),
        "land_gain_km2": round(land_gain_px * 1e-4, 3),
        "veg_to_veg_seasonal_km2": round(veg_veg_px * 1e-4, 3),
        "dark_shadow_involved_km2": round(dark_any_px * 1e-4, 3),
        "num_patches_raw": len(patches_raw),
        "num_patches_land_only": len(patches_land),
        "scl_transition_area_ha": {k: round(v * 0.01, 2) for k, v in list(trans_counts.items())[:12]},
        "threshold_sensitivity": sensitivity,
        "top_15_patches": patches_raw[:15],
    }

    # Save GeoTIFF outputs
    base_dir = ROOT / "data" / "processed" / roi / "baseline"
    base_dir.mkdir(parents=True, exist_ok=True)
    l, b, r, t = grid_info.bounds
    gt.write_geotiff(base_dir / "delta_ndvi.tif", delta_ndvi, l, t, 10, 10, epsg=grid_info.epsg or 32649, nodata=-9999)

    # Encode signed class: 0=unchanged, 1=NDVI drop, 2=NDVI gain
    cls_raw = np.zeros(delta_ndvi.shape, dtype=np.uint8)
    cls_raw[change_filtered & (delta_ndvi < 0)] = 1
    cls_raw[change_filtered & (delta_ndvi >= 0)] = 2
    gt.write_geotiff(base_dir / "change_mask_raw.tif", cls_raw, l, t, 10, 10, epsg=grid_info.epsg or 32649, nodata=0)

    cls_land = np.zeros(delta_ndvi.shape, dtype=np.uint8)
    cls_land[change_land_only & (delta_ndvi < 0)] = 1
    cls_land[change_land_only & (delta_ndvi >= 0)] = 2
    gt.write_geotiff(base_dir / "change_mask_land_only.tif", cls_land, l, t, 10, 10, epsg=grid_info.epsg or 32649, nodata=0)

    # Save figures
    rgb1 = load_rgb_u8(t1_dir)
    rgb2 = load_rgb_u8(t2_dir)
    delta_img = render_delta_ndvi_u8(delta_ndvi, valid)
    overlay_img = render_binary_overlay_u8(rgb2, change_filtered, water_both, delta_ndvi)

    save_overview_figure(rgb1, rgb2, delta_img, overlay_img, t1_info["date"], t2_info["date"], stats, OUT_FIG_MAIN)

    diag_patches = pick_diagnostic_patches(patches_raw)
    stats["diagnostic_cases"] = [{"case": i + 1, "label": tag, **p} for i, (tag, p) in enumerate(diag_patches)]
    save_error_analysis_crops(rgb1, rgb2, overlay_img, labels_raw, diag_patches, t1_info["date"], t2_info["date"], OUT_FIG_CROPS)

    OUT_METRICS.parent.mkdir(parents=True, exist_ok=True)
    OUT_METRICS.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    # Console summary
    print("=== Week 2 NDVI Baseline Summary ===")
    print(f"ROI Valid Area: {stats['roi_valid_area_km2']:.2f} km2 ({t1_info['date']} -> {t2_info['date']})")
    print(f"Unfiltered |dNDVI|>={args.threshold:.2f}: {stats['raw_unfiltered_km2']:.2f} km2")
    print(f"After >= {stats['min_area_ha']:.2f} ha connected-component filter: {stats['raw_total_km2']:.2f} km2 ({stats['raw_total_pct']:.2f}% of ROI, {stats['num_patches_raw']} patches)")
    print(f"  -> Persistent-Water False Positives: {stats['water_fp_km2']:.2f} km2 ({stats['water_fp_share_pct']:.1f}% of flagged!)")
    print(f"  -> Land NDVI Decrease (clearing/construction): {stats['land_loss_km2']:.2f} km2")
    print(f"  -> Land NDVI Increase (greening/rehab):        {stats['land_gain_km2']:.2f} km2")
    print(f"  -> Veg->Veg seasonal drift inside flagged:     {stats['veg_to_veg_seasonal_km2']:.2f} km2")
    print(f"  -> Dark/Shadow involved inside land flagged:   {stats['dark_shadow_involved_km2']:.2f} km2")
    print("\nThreshold sensitivity:")
    for row in sensitivity:
        print(f"  tau={row['threshold']:.2f} | total={row['filtered_total_km2']:5.2f} km2 | water_fp={row['water_fp_km2']:5.2f} km2 ({row['water_fp_share_pct']:4.1f}%) | land={row['land_only_km2']:5.2f} km2 | patches={row['num_patches']}")
    print("\nTop SCL transitions inside flagged change (ha):")
    for k, v in list(stats["scl_transition_area_ha"].items())[:8]:
        print(f"  {k:28s}: {v:6.2f} ha")
    print("\nDiagnostic Cases selected for visual audit:")
    for c in stats["diagnostic_cases"]:
        print(f"  Case {c['case']} [{c['label']}] Patch #{c['patch_id']} | {c['area_ha']:.2f} ha | ({c['lat']:.4f}N, {c['lon']:.4f}E) | dNDVI={c['mean_delta_ndvi']:+.3f} | {c['dominant_scl_t1']}->{c['dominant_scl_t2']}")
    print(f"\nSaved: {OUT_FIG_MAIN}")
    print(f"Saved: {OUT_FIG_CROPS}")
    print(f"Saved: {OUT_METRICS}")


if __name__ == "__main__":
    main()
