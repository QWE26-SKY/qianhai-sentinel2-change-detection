"""Ingest manually downloaded Sentinel-2 L2A scenes (malagis COG .tif or gscloud/ESA .SAFE/.jp2).

Clips and aligns both T1 and T2 to a shared 20m-snapped 10x10 km UTM grid defined in configs/roi.json,
auto-detects & verifies the PB>=04.00 BOA_ADD_OFFSET (-1000) radiometric calibration, and writes a
standardized manifest compatible with scripts/02_quicklook_preview.py and downstream stages.

Supports rasterio/pyproj when installed, and automatically falls back to scripts/geotiff_lite.py
(pure stdlib + NumPy) for same-CRS GeoTIFF COGs.

Usage:
    python scripts/01_ingest_local.py --roi qianhai --t1-dir data/raw/t1 --t2-dir data/raw/t2
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import geotiff_lite as gt  # noqa: E402

try:
    import rasterio
    from pyproj import Transformer
    from rasterio.enums import Resampling
    from rasterio.transform import from_origin
    from rasterio.warp import reproject
    from rasterio.windows import from_bounds

    HAS_RASTERIO = True
except ImportError:
    HAS_RASTERIO = False

ROOT = Path(__file__).resolve().parents[1]
ROI_CONFIG_PATH = ROOT / "configs" / "roi.json"
PROCESSED_DIR = ROOT / "data" / "processed"
MANIFEST_DIR = ROOT / "data" / "manifests"

# Canonical band name -> (target_res_m, regex patterns ordered by priority)
BAND_RULES: list[tuple[str, int, list[str]]] = [
    ("B02", 10, [r"(?:^|[_\-/])B02(?:_10m|\s*\(\d+\))?\.(?:tif|tiff|jp2)$", r"(?:^|[_\-/])blue.*\.(?:tif|tiff|jp2)$", r"B02.*\.(?:tif|tiff|jp2)$"]),
    ("B03", 10, [r"(?:^|[_\-/])B03(?:_10m|\s*\(\d+\))?\.(?:tif|tiff|jp2)$", r"(?:^|[_\-/])green.*\.(?:tif|tiff|jp2)$", r"B03.*\.(?:tif|tiff|jp2)$"]),
    ("B04", 10, [r"(?:^|[_\-/])B04(?:_10m|\s*\(\d+\))?\.(?:tif|tiff|jp2)$", r"(?:^|[_\-/])red.*\.(?:tif|tiff|jp2)$", r"B04.*\.(?:tif|tiff|jp2)$"]),
    ("B08", 10, [r"(?:^|[_\-/])B08(?:_10m|\s*\(\d+\))?\.(?:tif|tiff|jp2)$", r"(?:^|[_\-/])nir.*\.(?:tif|tiff|jp2)$", r"B08(?:[^A].*)?\.(?:tif|tiff|jp2)$"]),
    ("B11", 20, [r"(?:^|[_\-/])B11(?:_20m|\s*\(\d+\))?\.(?:tif|tiff|jp2)$", r"(?:^|[_\-/])swir16.*\.(?:tif|tiff|jp2)$", r"B11.*\.(?:tif|tiff|jp2)$"]),
    ("B12", 20, [r"(?:^|[_\-/])B12(?:_20m|\s*\(\d+\))?\.(?:tif|tiff|jp2)$", r"(?:^|[_\-/])swir22.*\.(?:tif|tiff|jp2)$", r"B12.*\.(?:tif|tiff|jp2)$"]),
    ("SCL", 20, [r"(?:^|[_\-/])SCL(?:_20m|\s*\(\d+\))?\.(?:tif|tiff|jp2)$", r"(?:^|[_\-/])scl.*\.(?:tif|tiff|jp2)$", r"SCL.*\.(?:tif|tiff|jp2)$"]),
]


def discover_bands(scene_dir: Path) -> dict[str, Path]:
    if not scene_dir.exists():
        raise FileNotFoundError(f"Scene directory does not exist: {scene_dir}")
    rasters = sorted(
        p for p in scene_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in {".tif", ".tiff", ".jp2"}
    )
    if not rasters:
        raise FileNotFoundError(f"No .tif/.tiff/.jp2 files found under {scene_dir}.")

    found: dict[str, Path] = {}
    for band_name, target_res, patterns in BAND_RULES:
        candidates: list[tuple[int, int, Path]] = []
        for p in rasters:
            rel = p.relative_to(scene_dir).as_posix()
            if band_name == "B08" and re.search(r"B8A", rel, re.IGNORECASE):
                continue
            for prio, pat in enumerate(patterns):
                if re.search(pat, rel, re.IGNORECASE):
                    res_bonus = 0 if f"R{target_res}m" in rel or f"_{target_res}m" in rel else 1
                    candidates.append((res_bonus, prio, p))
                    break
        if not candidates:
            raise FileNotFoundError(
                f"Could not find band {band_name} in {scene_dir}. "
                f"Detected rasters: {[p.name for p in rasters[:20]]}"
            )
        candidates.sort(key=lambda x: (x[0], x[1], len(str(x[2]))))
        found[band_name] = candidates[0][2]
    return found


def infer_date_from_paths(scene_dir: Path, band_paths: dict[str, Path]) -> str:
    texts = [scene_dir.name] + [str(p.relative_to(scene_dir)) for p in band_paths.values()]
    for t in texts:
        m = re.search(r"(20[12]\d)-([01]\d)-([0-3]\d)", t)
        if m:
            return f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
        m = re.search(r"(20[12]\d)([01]\d)([0-3]\d)T\d{6}", t)
        if m:
            return f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
    return "unknown-date"


def parse_safe_xml_calibration(scene_dir: Path) -> dict[str, Any]:
    xml_files = list(scene_dir.rglob("MTD_MSIL2A.xml"))
    if not xml_files:
        return {}
    try:
        root = ET.parse(xml_files[0]).getroot()
        pb, quant, boa_offsets = None, None, []
        for elem in root.iter():
            tag = elem.tag.split("}")[-1]
            if tag == "PROCESSING_BASELINE" and elem.text:
                pb = elem.text.strip()
            elif tag == "BOA_QUANTIFICATION_VALUE" and elem.text:
                quant = float(elem.text.strip())
            elif tag == "BOA_ADD_OFFSET" and elem.text:
                boa_offsets.append(int(elem.text.strip()))
        return {
            "xml_file": str(xml_files[0].relative_to(scene_dir)),
            "processing_baseline": pb,
            "boa_quantification_value": quant,
            "boa_add_offset": boa_offsets[0] if boa_offsets else None,
        }
    except Exception as exc:
        return {"xml_error": str(exc)}


def compute_snapped_utm_grid(bbox_wgs84: list[float], target_epsg: int, snap_m: int = 20) -> dict[str, Any]:
    target_crs = f"EPSG:{target_epsg}"
    if HAS_RASTERIO:
        transformer = Transformer.from_crs("EPSG:4326", target_crs, always_xy=True)
        xs, ys = transformer.transform(
            [bbox_wgs84[0], bbox_wgs84[2], bbox_wgs84[0], bbox_wgs84[2]],
            [bbox_wgs84[1], bbox_wgs84[1], bbox_wgs84[3], bbox_wgs84[3]],
        )
    else:
        if not (32601 <= target_epsg <= 32660):
            raise ValueError(f"Fallback projection only supports UTM North EPSG:32601..32660, got {target_epsg}")
        zone = target_epsg - 32600
        pts = [
            gt.wgs84_to_utm(lon, lat, zone)
            for lon in (bbox_wgs84[0], bbox_wgs84[2])
            for lat in (bbox_wgs84[1], bbox_wgs84[3])
        ]
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]

    left = math.floor(min(xs) / snap_m) * snap_m
    bottom = math.floor(min(ys) / snap_m) * snap_m
    right = math.ceil(max(xs) / snap_m) * snap_m
    top = math.ceil(max(ys) / snap_m) * snap_m
    return {
        "crs": target_crs,
        "epsg": target_epsg,
        "bounds": [left, bottom, right, top],
        "width_m": right - left,
        "height_m": top - bottom,
    }


def determine_calibration(
    band_name: str,
    g_scale: float | None,
    g_offset: float | None,
    safe_meta: dict[str, Any],
    data: np.ndarray,
    force_offset: float | None,
) -> dict[str, Any]:
    if band_name == "SCL":
        return {"scale": 1.0, "offset": 0.0, "source": "categorical_mask"}
    if force_offset is not None:
        return {"scale": 0.0001, "offset": float(force_offset), "source": "cli_override"}
    if g_scale is not None and g_offset is not None and (g_scale != 1.0 or g_offset != 0.0):
        return {
            "scale": float(g_scale),
            "offset": float(g_offset),
            "source": "geotiff_gdal_metadata",
            "gdal_scale": g_scale,
            "gdal_offset": g_offset,
        }
    if np.issubdtype(data.dtype, np.floating):
        valid = data[np.isfinite(data)]
        if valid.size > 0 and float(np.percentile(valid, 95)) <= 2.0:
            return {"scale": 1.0, "offset": 0.0, "source": "already_float_reflectance"}
    if safe_meta.get("boa_add_offset") is not None:
        quant = float(safe_meta.get("boa_quantification_value") or 10000.0)
        boa = float(safe_meta["boa_add_offset"])
        return {
            "scale": 1.0 / quant,
            "offset": boa / quant,
            "source": "safe_mtd_xml",
            "processing_baseline": safe_meta.get("processing_baseline"),
        }
    pos = data[data > 0]
    p01 = float(np.percentile(pos, 1)) if pos.size > 0 else 0.0
    if p01 >= 950.0:
        return {
            "scale": 0.0001,
            "offset": -0.1,
            "source": f"dn_distribution_heuristic_p01={p01:.1f}",
        }
    return {
        "scale": 0.0001,
        "offset": 0.0,
        "source": f"dn_distribution_heuristic_p01={p01:.1f}",
    }


def read_and_write_band(
    src_path: Path,
    out_path: Path,
    band_name: str,
    res_m: int,
    grid: dict[str, Any],
    safe_meta: dict[str, Any],
    force_offset: float | None,
) -> tuple[np.ndarray, dict[str, Any]]:
    left, bottom, right, top = grid["bounds"]
    target_crs = grid["crs"]
    target_epsg = grid["epsg"]
    width = int(round((right - left) / res_m))
    height = int(round((top - bottom) / res_m))

    if HAS_RASTERIO:
        dst_transform = from_origin(left, top, res_m, res_m)
        with rasterio.open(src_path) as src:
            src_nodata = src.nodata if src.nodata is not None else 0
            g_scale = src.scales[0] if src.scales else None
            g_offset = src.offsets[0] if src.offsets else None
            same_crs = str(src.crs) == str(target_crs)
            same_res = abs(src.res[0] - res_m) < 1e-6 and abs(src.res[1] - res_m) < 1e-6

            if same_crs and same_res:
                win = from_bounds(left, bottom, right, top, transform=src.transform).round_offsets().round_lengths()
                data = src.read(1, window=win, boundless=True, fill_value=src_nodata)
                if data.shape != (height, width):
                    dst = np.full((height, width), src_nodata, dtype=src.dtypes[0])
                    reproject(
                        source=data,
                        destination=dst,
                        src_transform=src.window_transform(win),
                        src_crs=src.crs,
                        dst_transform=dst_transform,
                        dst_crs=target_crs,
                        src_nodata=src_nodata,
                        dst_nodata=src_nodata,
                        resampling=Resampling.nearest,
                    )
                    data = dst
            else:
                transformer = Transformer.from_crs(target_crs, src.crs, always_xy=True)
                xs, ys = transformer.transform([left, right, left, right], [bottom, bottom, top, top])
                pad = res_m * 4
                win = from_bounds(min(xs) - pad, min(ys) - pad, max(xs) + pad, max(ys) + pad, transform=src.transform)
                win = win.round_offsets().round_lengths()
                src_data = src.read(1, window=win, boundless=True, fill_value=src_nodata)
                dst = np.full((height, width), src_nodata, dtype=src.dtypes[0])
                reproject(
                    source=src_data,
                    destination=dst,
                    src_transform=src.window_transform(win),
                    src_crs=src.crs,
                    dst_transform=dst_transform,
                    dst_crs=target_crs,
                    src_nodata=src_nodata,
                    dst_nodata=src_nodata,
                    resampling=Resampling.nearest if band_name == "SCL" else Resampling.bilinear,
                )
                data = dst
            cal = determine_calibration(band_name, g_scale, g_offset, safe_meta, data, force_offset)

        profile = {
            "driver": "GTiff",
            "height": height,
            "width": width,
            "count": 1,
            "dtype": str(data.dtype),
            "crs": target_crs,
            "transform": dst_transform,
            "nodata": src_nodata,
            "compress": "deflate",
            "predictor": 2 if np.issubdtype(data.dtype, np.integer) else 1,
            "tiled": True,
        }
        with rasterio.open(out_path, "w", **profile) as dst:
            dst.write(data, 1)
            if band_name != "SCL":
                dst.scales = (cal["scale"],)
                dst.offsets = (cal["offset"],)
            dst.update_tags(BAND=band_name, SOURCE_FILE=src_path.name, CALIBRATION_SOURCE=cal["source"])
    else:
        data, info = gt.read_geotiff_bounds(src_path, left, bottom, right, top, fill_value=0)
        if info.epsg != target_epsg:
            raise RuntimeError(f"CRS mismatch ({info.epsg} != {target_epsg}); install rasterio for reprojection.")
        if abs(info.res_x - res_m) > 1e-6 or data.shape != (height, width):
            raise RuntimeError(f"Unexpected resolution/shape for {src_path.name}: {info.res_x}m, {data.shape}")
        src_nodata = int(info.nodata) if info.nodata is not None else 0
        cal = determine_calibration(band_name, info.scale, info.offset, safe_meta, data, force_offset)
        gt.write_geotiff(
            out_path,
            data,
            origin_x=left,
            origin_y=top,
            res_x=res_m,
            res_y=res_m,
            epsg=target_epsg,
            scale=None if band_name == "SCL" else cal["scale"],
            offset=None if band_name == "SCL" else cal["offset"],
            nodata=src_nodata,
            extra_tags={"BAND": band_name, "SOURCE_FILE": src_path.name, "CALIBRATION_SOURCE": cal["source"]},
        )

    meta = {
        "file": out_path.name,
        "source_file": str(src_path.relative_to(ROOT)).replace("\\", "/") if src_path.is_relative_to(ROOT) else str(src_path),
        "resolution_m": res_m,
        "shape": [height, width],
        "dtype": str(data.dtype),
        "nodata": src_nodata,
        "calibration": cal,
        "raw_min": int(data.min()),
        "raw_max": int(data.max()),
        "raw_p01": float(np.percentile(data, 1)),
        "raw_p50": float(np.percentile(data, 50)),
        "raw_p95": float(np.percentile(data, 95)),
    }
    return data, meta


def ingest_scene(
    scene_dir: Path,
    grid: dict[str, Any],
    out_dir: Path,
    date_override: str | None,
    force_offset: float | None,
) -> dict[str, Any]:
    band_paths = discover_bands(scene_dir)
    safe_meta = parse_safe_xml_calibration(scene_dir)
    date_str = date_override or infer_date_from_paths(scene_dir, band_paths)

    out_dir.mkdir(parents=True, exist_ok=True)
    bands_meta: dict[str, Any] = {}
    cached: dict[str, np.ndarray] = {}

    for band_name, res_m, _ in BAND_RULES:
        src_path = band_paths[band_name]
        out_path = out_dir / f"{band_name}.tif"
        data, bmeta = read_and_write_band(src_path, out_path, band_name, res_m, grid, safe_meta, force_offset)
        bands_meta[band_name] = bmeta
        cached[band_name] = data
        cal = bmeta["calibration"]
        print(
            f"  Aligned {band_name:3s} ({src_path.name:12s}) -> {out_path.name} | "
            f"shape={bmeta['shape'][0]}x{bmeta['shape'][1]} | scale={cal['scale']} offset={cal['offset']} ({cal['source']})"
        )

    # SCL & radiometric NDVI sanity check
    scl = cached["SCL"]
    valid_scl = ~np.isin(scl, [0, 1])
    cloud_shadow = np.isin(scl, [3, 8, 9, 10])
    clear_scl = np.isin(scl, [4, 5, 6, 7])
    coverage_pct = 100.0 * float(valid_scl.sum()) / max(int(scl.size), 1)
    cloud_pct = 100.0 * float(cloud_shadow.sum()) / max(int(valid_scl.sum()), 1)
    clear_pct = 100.0 * float(clear_scl.sum()) / max(int(valid_scl.sum()), 1)

    unique, counts = np.unique(scl, return_counts=True)
    scl_hist = {int(k): int(v) for k, v in zip(unique, counts)}

    scl_10m = np.repeat(np.repeat(scl, 2, axis=0), 2, axis=1)
    red_raw = cached["B04"].astype(np.float32)
    nir_raw = cached["B08"].astype(np.float32)
    red_cal = bands_meta["B04"]["calibration"]
    nir_cal = bands_meta["B08"]["calibration"]
    red_refl = red_raw * red_cal["scale"] + red_cal["offset"]
    nir_refl = nir_raw * nir_cal["scale"] + nir_cal["offset"]

    valid = (cached["B04"] > 0) & (cached["B08"] > 0) & np.isin(scl_10m, [4, 5, 6, 7])
    veg = valid & (scl_10m == 4)
    water = valid & (scl_10m == 6)
    bare_urban = valid & (scl_10m == 5)

    def calc_ndvi(nir: np.ndarray, red: np.ndarray, mask: np.ndarray) -> dict[str, float] | None:
        if not mask.any():
            return None
        n, r = nir[mask], red[mask]
        denom = n + r
        ok = np.abs(denom) > 1e-6
        vals = (n[ok] - r[ok]) / denom[ok]
        return {
            "count": int(ok.sum()),
            "p10": round(float(np.percentile(vals, 10)), 4),
            "p50": round(float(np.percentile(vals, 50)), 4),
            "p90": round(float(np.percentile(vals, 90)), 4),
        }

    sanity = {
        "roi_coverage_pct": round(coverage_pct, 2),
        "roi_cloud_shadow_pct": round(cloud_pct, 2),
        "roi_clear_pct": round(clear_pct, 2),
        "scl_histogram": scl_hist,
        "calibrated_red_p50_water": round(float(np.median(red_refl[water])), 4) if water.any() else None,
        "calibrated_nir_p50_water": round(float(np.median(nir_refl[water])), 4) if water.any() else None,
        "calibrated_ndvi_veg": calc_ndvi(nir_refl, red_refl, veg),
        "calibrated_ndvi_urban_bare": calc_ndvi(nir_refl, red_refl, bare_urban),
        "calibrated_ndvi_water": calc_ndvi(nir_refl, red_refl, water),
        "uncalibrated_raw_ndvi_veg": calc_ndvi(nir_raw, red_raw, veg),
        "uncalibrated_raw_ndvi_water": calc_ndvi(nir_raw, red_raw, water),
    }

    meta = {
        "date": date_str,
        "source_dir": str(scene_dir.relative_to(ROOT)).replace("\\", "/") if scene_dir.is_relative_to(ROOT) else str(scene_dir),
        "safe_xml": safe_meta,
        "grid": grid,
        "bands": bands_meta,
        "radiometric_sanity_check": sanity,
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest and align manually downloaded local Sentinel-2 L2A bands.")
    parser.add_argument("--roi", required=True, help="ROI key in configs/roi.json (qianhai or guangming)")
    parser.add_argument("--t1-dir", type=Path, default=ROOT / "data" / "raw" / "t1")
    parser.add_argument("--t2-dir", type=Path, default=ROOT / "data" / "raw" / "t2")
    parser.add_argument("--t1-date", default=None, help="Optional YYYY-MM-DD override for T1")
    parser.add_argument("--t2-date", default=None, help="Optional YYYY-MM-DD override for T2")
    parser.add_argument("--force-offset", type=float, default=None, help="Optional reflectance offset override (e.g. -0.1 or 0.0)")
    args = parser.parse_args()

    roi_configs = json.loads(ROI_CONFIG_PATH.read_text(encoding="utf-8"))
    if args.roi not in roi_configs:
        raise SystemExit(f"Unknown ROI '{args.roi}'. Valid: {list(roi_configs.keys())}")
    roi_cfg = roi_configs[args.roi]

    t1_bands = discover_bands(args.t1_dir)
    if HAS_RASTERIO:
        with rasterio.open(t1_bands["B04"]) as src:
            target_epsg = src.crs.to_epsg()
    else:
        target_epsg = gt.read_geotiff_info(t1_bands["B04"]).epsg
    if not target_epsg:
        raise RuntimeError(f"Could not determine EPSG code from {t1_bands['B04']}")

    grid = compute_snapped_utm_grid(roi_cfg["bbox"], target_epsg=target_epsg, snap_m=20)
    backend = "rasterio" if HAS_RASTERIO else "geotiff_lite"
    print(f"Backend: {backend}")
    print(f"ROI: {args.roi} ({roi_cfg['name']})")
    print(f"Target Grid: {grid['crs']} bounds={grid['bounds']} ({grid['width_m']}m x {grid['height_m']}m)")

    manifest: dict[str, Any] = {
        "ingested_at": datetime.now().isoformat(timespec="seconds"),
        "source_mode": "local_manual_download",
        "backend": backend,
        "roi": args.roi,
        "roi_config": roi_cfg,
        "grid": grid,
        "scenes": {},
    }

    for label, sdir, d_override in (("t1", args.t1_dir, args.t1_date), ("t2", args.t2_dir, args.t2_date)):
        out_dir = PROCESSED_DIR / args.roi / label
        print(f"\nIngesting {label.upper()} from {sdir} -> {out_dir}")
        meta = ingest_scene(sdir, grid, out_dir, d_override, args.force_offset)
        manifest["scenes"][label] = {
            "dir": str(out_dir.relative_to(ROOT)).replace("\\", "/"),
            "item_id": f"local_{label}_{meta['date']}",
            "date": meta["date"],
            "metadata": meta,
        }
        sc = meta["radiometric_sanity_check"]
        print(
            f"  Sanity ({label.upper()} {meta['date']}): cov={sc['roi_coverage_pct']:.2f}%, "
            f"roi_cloud={sc['roi_cloud_shadow_pct']:.2f}%, clear={sc['roi_clear_pct']:.2f}% | "
            f"Calibrated NDVI veg={sc['calibrated_ndvi_veg']['p50'] if sc['calibrated_ndvi_veg'] else None}, "
            f"urban={sc['calibrated_ndvi_urban_bare']['p50'] if sc['calibrated_ndvi_urban_bare'] else None}, "
            f"water={sc['calibrated_ndvi_water']['p50'] if sc['calibrated_ndvi_water'] else None} | "
            f"Uncalibrated raw NDVI veg={sc['uncalibrated_raw_ndvi_veg']['p50'] if sc['uncalibrated_raw_ndvi_veg'] else None}, "
            f"water={sc['uncalibrated_raw_ndvi_water']['p50'] if sc['uncalibrated_raw_ndvi_water'] else None}"
        )

    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    out_manifest = MANIFEST_DIR / "selected_pair.json"
    out_manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved manifest to: {out_manifest}")


if __name__ == "__main__":
    main()
