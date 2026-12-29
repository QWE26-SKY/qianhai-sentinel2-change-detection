"""Week 3 (Part 1): Build 10m multi-index spectral feature stack (NDVI, NDBI, NDWI, Brightness, CVA)
and generate 200 spatially spaced, stratified-random sample points + T1/T2 visual-interpretation crops.

Usage:
    python scripts/04_build_features_and_samples.py
    python scripts/04_build_features_and_samples.py --seed 42 --min-spacing-px 12
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
import geotiff_lite as gt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "data" / "manifests" / "selected_pair.json"
LABELS_DIR = ROOT / "data" / "labels"
CROPS_DIR = LABELS_DIR / "crops"
LABELS_CSV = LABELS_DIR / "qianhai_200pts_labels.csv"
SAMPLING_META_JSON = LABELS_DIR / "sampling_metadata.json"
OUT_SAMPLE_FIG = ROOT / "outputs" / "figures" / "03_sample_points_distribution.png"

SCL_INVALID_OR_CLOUD = [0, 1, 3, 8, 9, 10]
FEATURE_NAMES = [
    "ndvi_t1", "ndvi_t2", "dndvi", "abs_dndvi",
    "ndbi_t1", "ndbi_t2", "dndbi", "abs_dndbi",
    "ndwi_t1", "ndwi_t2", "dndwi", "abs_dndwi",
    "bright_t1", "bright_t2", "dbright", "abs_dbright",
    "cva_mag",
]


def load_reflectance(path: Path) -> tuple[np.ndarray, gt.GeoTIFFInfo]:
    info = gt.read_geotiff_info(path)
    l, b, r, t = info.bounds
    raw, _ = gt.read_geotiff_bounds(path, l, b, r, t)
    scale = info.scale if info.scale is not None else 1.0
    offset = info.offset if info.offset is not None else 0.0
    refl = raw.astype(np.float32) * scale + offset
    if info.nodata is not None:
        refl[raw == info.nodata] = np.nan
    return refl, info


def load_scl_10m(path: Path) -> np.ndarray:
    info = gt.read_geotiff_info(path)
    l, b, r, t = info.bounds
    scl_20m, _ = gt.read_geotiff_bounds(path, l, b, r, t)
    return np.repeat(np.repeat(scl_20m, 2, axis=0), 2, axis=1)


def upsample_2x_bilinear(arr_20m: np.ndarray) -> np.ndarray:
    """Smooth exact 2x bilinear upsampling (20m -> 10m) preserving half-pixel alignment."""
    h, w = arr_20m.shape
    # Pad edges by repeating border values
    p = np.pad(arr_20m, ((1, 1), (1, 1)), mode="edge")
    # For each 20m pixel (r, c), its 4 10m subpixels sit at offsets (-0.25, +0.25) relative to center
    # Weights along each axis: 0.75 * center + 0.25 * neighbor
    top = 0.75 * p[1:-1, :] + 0.25 * p[:-2, :]
    bot = 0.75 * p[1:-1, :] + 0.25 * p[2:, :]

    tl = 0.75 * top[:, 1:-1] + 0.25 * top[:, :-2]
    tr = 0.75 * top[:, 1:-1] + 0.25 * top[:, 2:]
    bl = 0.75 * bot[:, 1:-1] + 0.25 * bot[:, :-2]
    br = 0.75 * bot[:, 1:-1] + 0.25 * bot[:, 2:]

    out = np.empty((h * 2, w * 2), dtype=np.float32)
    out[0::2, 0::2] = tl
    out[0::2, 1::2] = tr
    out[1::2, 0::2] = bl
    out[1::2, 1::2] = br
    return out


def safe_norm_diff(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    denom = a + b
    out = np.where(np.isfinite(denom) & (np.abs(denom) > 1e-4), (a - b) / denom, np.nan)
    return np.clip(out, -1.0, 1.0).astype(np.float32)


def load_scene_bands_10m(scene_dir: Path) -> tuple[dict[str, np.ndarray], np.ndarray, gt.GeoTIFFInfo]:
    bands: dict[str, np.ndarray] = {}
    grid_info = None
    for b in ("B02", "B03", "B04", "B08"):
        arr, info = load_reflectance(scene_dir / f"{b}.tif")
        bands[b] = arr
        if b == "B04":
            grid_info = info
    for b in ("B11", "B12"):
        arr20, _ = load_reflectance(scene_dir / f"{b}.tif")
        bands[b] = upsample_2x_bilinear(arr20)
    scl = load_scl_10m(scene_dir / "SCL.tif")
    assert grid_info is not None
    return bands, scl, grid_info


def make_rgb_u8(bands: dict[str, np.ndarray], lo: float = 0.015, hi: float = 0.28) -> np.ndarray:
    rgb = np.stack([bands["B04"], bands["B03"], bands["B02"]], axis=-1)
    stretched = np.clip((rgb - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    stretched = np.power(np.nan_to_num(stretched, nan=0.0), 1.0 / 1.2)
    return np.clip(stretched * 255.0, 0, 255).astype(np.uint8)


def sample_with_spacing(
    mask: np.ndarray,
    n_target: int,
    min_spacing_px: int,
    occupied: list[tuple[int, int]],
    rng: np.random.Generator,
    margin_px: int = 42,
) -> list[tuple[int, int]]:
    """Randomly sample up to n_target pixels from mask enforcing >= min_spacing_px from all existing points."""
    h, w = mask.shape
    m = mask.copy()
    m[:margin_px, :] = False
    m[-margin_px:, :] = False
    m[:, :margin_px] = False
    m[:, -margin_px:] = False

    ys, xs = np.nonzero(m)
    if len(ys) == 0:
        return []
    order = rng.permutation(len(ys))
    min_d2 = float(min_spacing_px ** 2)
    picked: list[tuple[int, int]] = []

    for idx in order:
        r = int(ys[idx])
        c = int(xs[idx])
        too_close = False
        for orow, ocol in occupied:
            if (r - orow) ** 2 + (c - ocol) ** 2 < min_d2:
                too_close = True
                break
        if not too_close:
            picked.append((r, c))
            occupied.append((r, c))
            if len(picked) >= n_target:
                break
    return picked


def draw_crosshair_crop(
    rgb: np.ndarray,
    row: int,
    col: int,
    half_px: int,
    out_size: int,
    box_half_px: int = 1,
) -> Image.Image:
    """Extract square RGB crop centered at (row, col) and draw a clean target reticle around the center pixel."""
    h, w = rgb.shape[:2]
    # Pad safely in case near border
    r0, r1 = row - half_px, row + half_px + 1
    c0, c1 = col - half_px, col + half_px + 1
    patch = np.zeros((2 * half_px + 1, 2 * half_px + 1, 3), dtype=np.uint8)
    sr0, sr1 = max(0, r0), min(h, r1)
    sc0, sc1 = max(0, c0), min(w, c1)
    patch[sr0 - r0 : sr1 - r0, sc0 - c0 : sc1 - c0] = rgb[sr0:sr1, sc0:sc1]

    im = Image.fromarray(patch).resize((out_size, out_size), Image.Resampling.NEAREST)
    draw = ImageDraw.Draw(im)
    px_scale = out_size / float(2 * half_px + 1)
    cx = (half_px + 0.5) * px_scale
    cy = (half_px + 0.5) * px_scale
    bh = max(5.0, (box_half_px + 0.5) * px_scale)

    # Subtle outer dark outline + bright cyan-yellow inner reticle so visible on both bright roofs and dark water
    for delta, color, width in ((1.5, (10, 10, 10), 3), (0.0, (255, 230, 30), 2)):
        draw.rectangle([cx - bh - delta, cy - bh - delta, cx + bh + delta, cy + bh + delta], outline=color, width=width)

    # Short crosshair ticks pointing toward center box without covering center pixels
    tick_in = bh + 6
    tick_out = bh + 18
    for dx0, dy0, dx1, dy1 in (
        (-tick_out, 0, -tick_in, 0),
        (tick_in, 0, tick_out, 0),
        (0, -tick_out, 0, -tick_in),
        (0, tick_in, 0, tick_out),
    ):
        draw.line([cx + dx0, cy + dy0, cx + dx1, cy + dy1], fill=(10, 10, 10), width=3)
        draw.line([cx + dx0, cy + dy0, cx + dx1, cy + dy1], fill=(255, 230, 30), width=1)
    return im


def save_sample_distribution_map(
    rgb2: np.ndarray,
    points: list[dict[str, Any]],
    t1_date: str,
    t2_date: str,
    out_path: Path,
) -> None:
    h, w = rgb2.shape[:2]
    im = Image.fromarray(rgb2).copy()
    draw = ImageDraw.Draw(im)

    colors = {
        "S1_high_land_change": (255, 65, 54),
        "S2_moderate_land_change": (255, 185, 20),
        "S3_water_hard_fp": (0, 210, 255),
        "S4_stable_land": (60, 230, 110),
    }
    for pt in points:
        r, c = pt["row"], pt["col"]
        col = colors.get(pt["stratum"], (255, 255, 255))
        draw.ellipse([c - 6, r - 6, c + 6, r + 6], fill=col, outline=(15, 15, 20), width=2)

    # Wrap with header & legend
    pad = 22
    header_h = 62
    footer_h = 44
    canvas = Image.new("RGB", (w + 2 * pad, h + header_h + footer_h + pad), (249, 250, 252))
    canvas.paste(im, (pad, header_h))
    cdraw = ImageDraw.Draw(canvas)
    try:
        ft = ImageFont.truetype("arialbd.ttf", 20)
        fs = ImageFont.truetype("arial.ttf", 14)
    except Exception:
        ft = fs = ImageFont.load_default()

    cdraw.text((pad, 14), f"Week 3 Stratified Random Sampling: 200 Points across Shenzhen Qianhai ({t1_date} -> {t2_date})", fill=(20, 25, 38), font=ft)
    cdraw.text((pad, 40), "Minimum spacing >= 120 m (12 px) to prevent spatial autocorrelation; blind-shuffled order for unbiased visual labeling.", fill=(75, 85, 100), font=fs)

    counts: dict[str, int] = {}
    for pt in points:
        counts[pt["stratum"]] = counts.get(pt["stratum"], 0) + 1

    legend = [
        ("S1_high_land_change", "High Land Signal"),
        ("S2_moderate_land_change", "Moderate/Borderline Land"),
        ("S3_water_hard_fp", "Water & Water-FP"),
        ("S4_stable_land", "Stable Land"),
    ]
    lx = pad
    ly = header_h + h + 14
    for key, lbl in legend:
        cdraw.ellipse([lx, ly + 2, lx + 14, ly + 16], fill=colors[key], outline=(15, 15, 20), width=2)
        cdraw.text((lx + 20, ly), f"{lbl} ({counts.get(key, 0)})", fill=(30, 38, 52), font=fs)
        lx += 260

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, optimize=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Week 3 multi-index feature stack and 200 stratified sample points.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-spacing-px", type=int, default=12, help="Min distance between points in 10m pixels (12 = 120m)")
    parser.add_argument("--overwrite-labels", action="store_true", help="Overwrite existing labels CSV if present")
    args = parser.parse_args()

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    roi = manifest["roi"]
    t1_info = manifest["scenes"]["t1"]
    t2_info = manifest["scenes"]["t2"]
    t1_dir = ROOT / t1_info["dir"]
    t2_dir = ROOT / t2_info["dir"]

    print("Loading calibrated T1 & T2 bands (upsampling 20m SWIR1/SWIR2 -> 10m bilinear)...")
    b1, scl1, grid_info = load_scene_bands_10m(t1_dir)
    b2, scl2, _ = load_scene_bands_10m(t2_dir)

    # Core spectral indices
    ndvi1 = safe_norm_diff(b1["B08"], b1["B04"])
    ndvi2 = safe_norm_diff(b2["B08"], b2["B04"])
    ndbi1 = safe_norm_diff(b1["B11"], b1["B08"])
    ndbi2 = safe_norm_diff(b2["B11"], b2["B08"])
    ndwi1 = safe_norm_diff(b1["B03"], b1["B08"])
    ndwi2 = safe_norm_diff(b2["B03"], b2["B08"])

    bright1 = ((b1["B02"] + b1["B03"] + b1["B04"] + b1["B08"] + b1["B11"] + b1["B12"]) / 6.0).astype(np.float32)
    bright2 = ((b2["B02"] + b2["B03"] + b2["B04"] + b2["B08"] + b2["B11"] + b2["B12"]) / 6.0).astype(np.float32)

    dndvi = (ndvi2 - ndvi1).astype(np.float32)
    dndbi = (ndbi2 - ndbi1).astype(np.float32)
    dndwi = (ndwi2 - ndwi1).astype(np.float32)
    dbright = (bright2 - bright1).astype(np.float32)

    # 6-band Change Vector Analysis magnitude (captures bare-soil -> building/roof even when dNDVI ~ 0)
    sq_sum = np.zeros_like(ndvi1, dtype=np.float32)
    for bname in ("B02", "B03", "B04", "B08", "B11", "B12"):
        diff = b2[bname] - b1[bname]
        sq_sum += diff * diff
    cva_mag = np.sqrt(sq_sum).astype(np.float32)

    valid = (
        np.isfinite(ndvi1) & np.isfinite(ndvi2) & np.isfinite(ndbi1) & np.isfinite(ndbi2)
        & np.isfinite(ndwi1) & np.isfinite(ndwi2) & np.isfinite(cva_mag)
        & (~np.isin(scl1, SCL_INVALID_OR_CLOUD))
        & (~np.isin(scl2, SCL_INVALID_OR_CLOUD))
    )

    feature_arrays = [
        ndvi1, ndvi2, dndvi, np.abs(dndvi),
        ndbi1, ndbi2, dndbi, np.abs(dndbi),
        ndwi1, ndwi2, dndwi, np.abs(dndwi),
        bright1, bright2, dbright, np.abs(dbright),
        cva_mag,
    ]
    feature_stack = np.stack(feature_arrays, axis=0).astype(np.float32)  # (17, H, W)

    feat_dir = ROOT / "data" / "processed" / roi / "features"
    feat_dir.mkdir(parents=True, exist_ok=True)
    feat_npz = feat_dir / "feature_stack_10m.npz"
    np.savez_compressed(
        feat_npz,
        features=feature_stack,
        feature_names=np.array(FEATURE_NAMES),
        valid_mask=valid,
        scl_t1=scl1,
        scl_t2=scl2,
        origin_x=grid_info.origin_x,
        origin_y=grid_info.origin_y,
        res=grid_info.res_x,
        epsg=grid_info.epsg or 32649,
    )
    print(f"Saved 17-feature stack {feature_stack.shape} -> {feat_npz} ({feat_npz.stat().st_size / 1e6:.1f} MB)")

    # Stratified random sampling (4 mutually exclusive strata, exact pixel populations saved for unbiased area estimation)
    water_both = valid & (scl1 == 6) & (scl2 == 6)
    land_valid = valid & (~water_both)

    s1_mask = land_valid & ((np.abs(dndvi) >= 0.20) | (np.abs(dndbi) >= 0.14) | (cva_mag >= 0.16))
    s2_mask = land_valid & (~s1_mask) & ((np.abs(dndvi) >= 0.10) | (np.abs(dndbi) >= 0.08) | (cva_mag >= 0.09))
    s3_water_fp = water_both & (np.abs(dndvi) >= 0.18)
    s3_water_calm = water_both & (~s3_water_fp)
    s4_mask = land_valid & (~s1_mask) & (~s2_mask)

    total_valid = int(valid.sum())
    strata_populations = {
        "S1_high_land_change": int(s1_mask.sum()),
        "S2_moderate_land_change": int(s2_mask.sum()),
        "S3_water_hard_fp": int(water_both.sum()),
        "S4_stable_land": int(s4_mask.sum()),
    }

    if LABELS_CSV.exists() and not args.overwrite_labels:
        print(f"Labels CSV already exists ({LABELS_CSV}); pass --overwrite-labels to regenerate samples.")
        return

    rng = np.random.default_rng(args.seed)
    occupied: list[tuple[int, int]] = []
    raw_samples: list[tuple[str, int, int]] = []

    for name, m, target in (
        ("S1_high_land_change", s1_mask, 65),
        ("S2_moderate_land_change", s2_mask, 45),
        ("S3_water_hard_fp", s3_water_fp, 18),
        ("S3_water_hard_fp", s3_water_calm, 12),
        ("S4_stable_land", s4_mask, 60),
    ):
        pts = sample_with_spacing(m, target, args.min_spacing_px, occupied, rng)
        for r, c in pts:
            raw_samples.append((name, r, c))

    # Blind-shuffle sample order so visual annotator has zero stratum bias!
    perm = rng.permutation(len(raw_samples))
    raw_samples = [raw_samples[i] for i in perm]

    rgb1 = make_rgb_u8(b1)
    rgb2 = make_rgb_u8(b2)
    # Also save a small overview basemap (525x509) for the labeling web UI locator minimap
    CROPS_DIR.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb2).resize((525, 509), Image.Resampling.BILINEAR).save(LABELS_DIR / "minimap_t2.jpg", quality=88)

    zone = (grid_info.epsg - 32600) if grid_info.epsg and 32601 <= grid_info.epsg <= 32660 else 49
    records: list[dict[str, Any]] = []

    print(f"Generating close-up (250m) & wide-context (810m) T1/T2 crops for {len(raw_samples)} sample points...")
    for idx, (stratum, r, c) in enumerate(raw_samples, start=1):
        pid = f"P{idx:03d}"
        easting = grid_info.origin_x + (c + 0.5) * grid_info.res_x
        northing = grid_info.origin_y - (r + 0.5) * grid_info.res_y
        lon, lat = gt.utm_to_wgs84(easting, northing, zone=zone)

        # Save close-up (25x25 px = 250m x 250m -> 300x300 px) and context (81x81 px = 810m x 810m -> 300x300 px)
        draw_crosshair_crop(rgb1, r, c, half_px=12, out_size=300, box_half_px=1).save(CROPS_DIR / f"{pid}_t1_zoom.png")
        draw_crosshair_crop(rgb2, r, c, half_px=12, out_size=300, box_half_px=1).save(CROPS_DIR / f"{pid}_t2_zoom.png")
        draw_crosshair_crop(rgb1, r, c, half_px=40, out_size=300, box_half_px=3).save(CROPS_DIR / f"{pid}_t1_wide.png")
        draw_crosshair_crop(rgb2, r, c, half_px=40, out_size=300, box_half_px=3).save(CROPS_DIR / f"{pid}_t2_wide.png")

        rec = {
            "point_id": pid,
            "row": r,
            "col": c,
            "lon": round(lon, 6),
            "lat": round(lat, 6),
            "stratum": stratum,
            "label": "",          # 1=Changed, 0=Unchanged, -1=Uncertain
            "change_type": "",    # optional fine tag (construction / greening / clearing / water_fp / shadow_fp / stable)
            "note": "",
            "ndvi_t1": round(float(ndvi1[r, c]), 4),
            "ndvi_t2": round(float(ndvi2[r, c]), 4),
            "dndvi": round(float(dndvi[r, c]), 4),
            "ndbi_t1": round(float(ndbi1[r, c]), 4),
            "ndbi_t2": round(float(ndbi2[r, c]), 4),
            "dndbi": round(float(dndbi[r, c]), 4),
            "ndwi_t1": round(float(ndwi1[r, c]), 4),
            "ndwi_t2": round(float(ndwi2[r, c]), 4),
            "dndwi": round(float(dndwi[r, c]), 4),
            "bright_t1": round(float(bright1[r, c]), 4),
            "bright_t2": round(float(bright2[r, c]), 4),
            "dbright": round(float(dbright[r, c]), 4),
            "cva_mag": round(float(cva_mag[r, c]), 4),
            "scl_t1": int(scl1[r, c]),
            "scl_t2": int(scl2[r, c]),
        }
        records.append(rec)

    LABELS_DIR.mkdir(parents=True, exist_ok=True)
    fieldnames = list(records[0].keys())
    with open(LABELS_CSV, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)

    meta = {
        "roi": roi,
        "t1_date": t1_info["date"],
        "t2_date": t2_info["date"],
        "seed": args.seed,
        "min_spacing_px": args.min_spacing_px,
        "min_spacing_m": args.min_spacing_px * 10,
        "total_valid_pixels": total_valid,
        "total_samples": len(records),
        "feature_names": FEATURE_NAMES,
        "strata_populations_px": strata_populations,
        "strata_weights": {k: round(v / max(total_valid, 1), 6) for k, v in strata_populations.items()},
        "strata_sample_counts": {
            k: sum(1 for r in records if r["stratum"] == k) for k in strata_populations
        },
    }
    SAMPLING_META_JSON.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    save_sample_distribution_map(rgb2, records, t1_info["date"], t2_info["date"], OUT_SAMPLE_FIG)

    print("\n=== Week 3 Feature Stack & Sampling Summary ===")
    print(f"Total valid 10m pixels: {total_valid:,} ({total_valid * 1e-4:.2f} km2)")
    for k, pop in strata_populations.items():
        cnt = meta["strata_sample_counts"][k]
        print(f"  {k:25s}: {pop:7d} px ({pop*100.0/total_valid:5.2f}% of ROI) -> {cnt:3d} sampled pts")
    print(f"Saved labels template CSV: {LABELS_CSV}")
    print(f"Saved sampling metadata:   {SAMPLING_META_JSON}")
    print(f"Saved sample map figure:   {OUT_SAMPLE_FIG}")


if __name__ == "__main__":
    main()
