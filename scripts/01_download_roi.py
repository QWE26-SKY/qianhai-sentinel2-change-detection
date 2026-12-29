"""Download aligned Sentinel-2 L2A ROI bands (B02/B03/B04/B08/B11/B12 + SCL) and verify radiometric calibration.

Usage:
    python scripts/01_download_roi.py --roi qianhai --item-t1 <ID1> --item-t2 <ID2>
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from pyproj import Transformer
from pystac_client import Client
from pystac_client.stac_api_io import StacApiIO
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.warp import reproject
from rasterio.windows import from_bounds
from urllib3 import Retry

ROOT = Path(__file__).resolve().parents[1]
ROI_CONFIG_PATH = ROOT / "configs" / "roi.json"
RAW_DIR = ROOT / "data" / "raw"
MANIFEST_DIR = ROOT / "data" / "manifests"

CATALOG_URLS = {
    "earth-search": "https://earth-search.aws.element84.com/v1",
    "planetary-computer": "https://planetarycomputer.microsoft.com/api/stac/v1",
}

# Canonical band names -> possible STAC asset keys and native resolution (meters)
BAND_SPEC: list[tuple[str, tuple[str, ...], int]] = [
    ("B02", ("blue", "B02"), 10),
    ("B03", ("green", "B03"), 10),
    ("B04", ("red", "B04"), 10),
    ("B08", ("nir", "B08"), 10),
    ("B11", ("swir16", "B11"), 20),
    ("B12", ("swir22", "B12"), 20),
    ("SCL", ("scl", "SCL"), 20),
]

GDAL_ENV = {
    "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
    "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif,.tiff,.jp2",
    "GDAL_HTTP_MAX_RETRY": "5",
    "GDAL_HTTP_RETRY_DELAY": "2",
    "GDAL_HTTP_TIMEOUT": "120",
}


def sign_href_if_needed(catalog_name: str, href: str) -> str:
    if catalog_name != "planetary-computer":
        return href
    import requests

    r = requests.get("https://planetarycomputer.microsoft.com/api/sas/v1/token/sentinel-2-l2a", timeout=20)
    r.raise_for_status()
    token = r.json()["token"]
    sep = "&" if "?" in href else "?"
    return f"{href}{sep}{token}"


def resolve_asset(item: Any, aliases: tuple[str, ...]) -> tuple[str, Any]:
    for key in aliases:
        if key in item.assets:
            return key, item.assets[key]
    raise KeyError(f"None of {aliases} found in item {item.id}. Available: {list(item.assets.keys())}")


def compute_snapped_utm_grid(bbox_wgs84: list[float], target_crs: str, snap_m: int = 20) -> dict[str, Any]:
    """Snap ROI bounds in target UTM CRS to multiples of 20 m so 10 m and 20 m grids align cleanly."""
    transformer = Transformer.from_crs("EPSG:4326", target_crs, always_xy=True)
    xs, ys = transformer.transform(
        [bbox_wgs84[0], bbox_wgs84[2], bbox_wgs84[0], bbox_wgs84[2]],
        [bbox_wgs84[1], bbox_wgs84[1], bbox_wgs84[3], bbox_wgs84[3]],
    )
    left = math.floor(min(xs) / snap_m) * snap_m
    bottom = math.floor(min(ys) / snap_m) * snap_m
    right = math.ceil(max(xs) / snap_m) * snap_m
    top = math.ceil(max(ys) / snap_m) * snap_m
    return {
        "crs": target_crs,
        "bounds": [left, bottom, right, top],
        "width_m": right - left,
        "height_m": top - bottom,
    }


def extract_scale_offset(
    band_name: str,
    stac_asset: Any,
    gdal_scales: tuple[float, ...],
    gdal_offsets: tuple[float, ...],
    item_props: dict[str, Any],
) -> dict[str, Any]:
    """Determine authoritative scale & offset for reflectance calibration."""
    if band_name == "SCL":
        return {"scale": 1.0, "offset": 0.0, "source": "categorical_mask"}

    stac_rb = stac_asset.extra_fields.get("raster:bands") or []
    stac_scale = stac_rb[0].get("scale") if stac_rb else None
    stac_offset = stac_rb[0].get("offset") if stac_rb else None

    g_scale = gdal_scales[0] if gdal_scales else None
    g_offset = gdal_offsets[0] if gdal_offsets else None

    # Prefer explicit non-default GDAL GeoTIFF metadata if present; cross-check with STAC raster:bands
    if g_scale is not None and g_offset is not None and (g_scale != 1.0 or g_offset != 0.0):
        scale, offset, source = float(g_scale), float(g_offset), "geotiff_gdal_metadata"
    elif stac_scale is not None or stac_offset is not None:
        scale = float(stac_scale if stac_scale is not None else 0.0001)
        offset = float(stac_offset if stac_offset is not None else 0.0)
        source = "stac_raster_bands"
    else:
        # Fallback to ESA processing baseline rule
        pb_str = str(item_props.get("s2:processing_baseline") or "0")
        boa_applied = bool(item_props.get("earthsearch:boa_offset_applied", False))
        try:
            pb_val = float(pb_str)
        except ValueError:
            pb_val = 0.0
        scale = 0.0001
        offset = -0.1 if (pb_val >= 4.0 and not boa_applied) else 0.0
        source = "processing_baseline_rule"

    return {
        "scale": scale,
        "offset": offset,
        "source": source,
        "gdal_scale": g_scale,
        "gdal_offset": g_offset,
        "stac_scale": stac_scale,
        "stac_offset": stac_offset,
    }


def download_item_roi(
    item: Any,
    catalog_name: str,
    grid: dict[str, Any],
    out_dir: Path,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    target_crs = grid["crs"]
    left, bottom, right, top = grid["bounds"]

    bands_meta: dict[str, Any] = {}
    cached_arrays: dict[str, np.ndarray] = {}

    with rasterio.Env(**GDAL_ENV):
        for band_name, aliases, res_m in BAND_SPEC:
            asset_key, asset = resolve_asset(item, aliases)
            href = sign_href_if_needed(catalog_name, asset.href)
            width = int(round((right - left) / res_m))
            height = int(round((top - bottom) / res_m))
            dst_transform = from_origin(left, top, res_m, res_m)

            with rasterio.open(href) as src:
                cal = extract_scale_offset(band_name, asset, src.scales, src.offsets, item.properties)
                src_nodata = src.nodata if src.nodata is not None else 0
                same_crs = str(src.crs) == str(target_crs)
                same_res = abs(src.res[0] - res_m) < 1e-6 and abs(src.res[1] - res_m) < 1e-6

                if same_crs and same_res:
                    win = from_bounds(left, bottom, right, top, transform=src.transform)
                    win = win.round_offsets().round_lengths()
                    data = src.read(1, window=win, boundless=True, fill_value=src_nodata)
                    # Ensure exact shape match in case of subpixel rounding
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
                    # Read padded source window and reproject cleanly into target UTM grid
                    transformer = Transformer.from_crs(target_crs, src.crs, always_xy=True)
                    xs, ys = transformer.transform([left, right, left, right], [bottom, bottom, top, top])
                    pad = res_m * 4
                    win = from_bounds(
                        min(xs) - pad, min(ys) - pad, max(xs) + pad, max(ys) + pad, transform=src.transform
                    )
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

                out_path = out_dir / f"{band_name}.tif"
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
                    "predictor": 2,
                    "tiled": True,
                }
                with rasterio.open(out_path, "w", **profile) as dst:
                    dst.write(data, 1)
                    if band_name != "SCL":
                        dst.scales = (cal["scale"],)
                        dst.offsets = (cal["offset"],)
                    dst.update_tags(
                        ITEM_ID=item.id,
                        BAND=band_name,
                        SCALE=str(cal["scale"]),
                        OFFSET=str(cal["offset"]),
                        CALIBRATION_SOURCE=cal["source"],
                        PROCESSING_BASELINE=str(item.properties.get("s2:processing_baseline")),
                    )

                bands_meta[band_name] = {
                    "file": out_path.name,
                    "asset_key": asset_key,
                    "resolution_m": res_m,
                    "shape": [height, width],
                    "dtype": str(data.dtype),
                    "nodata": src_nodata,
                    "calibration": cal,
                    "raw_min": int(data.min()),
                    "raw_max": int(data.max()),
                    "raw_p05": float(np.percentile(data, 5)),
                    "raw_p50": float(np.percentile(data, 50)),
                    "raw_p95": float(np.percentile(data, 95)),
                }
                cached_arrays[band_name] = data
                print(
                    f"  Saved {out_path.name:7s} | shape={height}x{width} | dtype={data.dtype} | "
                    f"scale={cal['scale']} offset={cal['offset']} ({cal['source']}) | "
                    f"raw[p05..p95]=[{bands_meta[band_name]['raw_p05']:.0f}, {bands_meta[band_name]['raw_p95']:.0f}]"
                )

    # Radiometric & NDVI sanity check on clear land/water pixels
    scl_20m = cached_arrays["SCL"]
    scl_10m = np.repeat(np.repeat(scl_20m, 2, axis=0), 2, axis=1)
    red_raw = cached_arrays["B04"].astype(np.float32)
    nir_raw = cached_arrays["B08"].astype(np.float32)

    red_cal = bands_meta["B04"]["calibration"]
    nir_cal = bands_meta["B08"]["calibration"]
    red_refl = red_raw * red_cal["scale"] + red_cal["offset"]
    nir_refl = nir_raw * nir_cal["scale"] + nir_cal["offset"]

    valid = (cached_arrays["B04"] > 0) & (cached_arrays["B08"] > 0) & np.isin(scl_10m, [4, 5, 6, 7])
    veg = valid & (scl_10m == 4)
    water = valid & (scl_10m == 6)

    def calc_ndvi(nir: np.ndarray, red: np.ndarray, mask: np.ndarray) -> dict[str, float] | None:
        if int(mask.sum()) == 0:
            return None
        n = nir[mask]
        r = red[mask]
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
        "valid_10m_pixels": int(valid.sum()),
        "calibrated_red_p50_water": round(float(np.median(red_refl[water])), 4) if water.any() else None,
        "calibrated_nir_p50_water": round(float(np.median(nir_refl[water])), 4) if water.any() else None,
        "calibrated_ndvi_veg": calc_ndvi(nir_refl, red_refl, veg),
        "calibrated_ndvi_water": calc_ndvi(nir_refl, red_refl, water),
        "uncalibrated_raw_ndvi_veg": calc_ndvi(nir_raw, red_raw, veg),
        "uncalibrated_raw_ndvi_water": calc_ndvi(nir_raw, red_raw, water),
    }

    metadata = {
        "item_id": item.id,
        "datetime": item.properties.get("datetime"),
        "platform": item.properties.get("platform"),
        "scene_cloud_pct": item.properties.get("eo:cloud_cover"),
        "processing_baseline": item.properties.get("s2:processing_baseline"),
        "boa_offset_applied": item.properties.get("earthsearch:boa_offset_applied"),
        "grid": grid,
        "bands": bands_meta,
        "radiometric_sanity_check": sanity,
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Download aligned two-date Sentinel-2 L2A bands for an ROI.")
    parser.add_argument("--roi", required=True, help="ROI key in configs/roi.json (qianhai or guangming)")
    parser.add_argument("--item-t1", required=True, help="STAC item ID for earlier date (T1)")
    parser.add_argument("--item-t2", required=True, help="STAC item ID for later date (T2)")
    parser.add_argument("--catalog", choices=list(CATALOG_URLS.keys()), default="earth-search")
    parser.add_argument("--collection", default="sentinel-2-c1-l2a")
    args = parser.parse_args()

    roi_configs = json.loads(ROI_CONFIG_PATH.read_text(encoding="utf-8"))
    if args.roi not in roi_configs:
        raise SystemExit(f"Unknown ROI '{args.roi}'. Valid: {list(roi_configs.keys())}")
    roi_cfg = roi_configs[args.roi]

    retry = Retry(total=4, backoff_factor=1.5, status_forcelist=[429, 500, 502, 503, 504])
    stac_io = StacApiIO(max_retries=retry, timeout=60)
    client = Client.open(CATALOG_URLS[args.catalog], stac_io=stac_io)
    search = client.search(collections=[args.collection], ids=[args.item_t1, args.item_t2])
    items_by_id = {it.id: it for it in search.items()}
    for req_id in (args.item_t1, args.item_t2):
        if req_id not in items_by_id:
            raise SystemExit(f"Item ID not found in {args.catalog}/{args.collection}: {req_id}")

    item_t1 = items_by_id[args.item_t1]
    item_t2 = items_by_id[args.item_t2]

    # Determine shared UTM CRS from T1 red band
    _, red_asset = resolve_asset(item_t1, ("red", "B04"))
    with rasterio.Env(**GDAL_ENV):
        with rasterio.open(sign_href_if_needed(args.catalog, red_asset.href)) as src:
            target_crs = str(src.crs)

    grid = compute_snapped_utm_grid(roi_cfg["bbox"], target_crs=target_crs, snap_m=20)
    print(f"ROI: {args.roi} ({roi_cfg['name']})")
    print(f"Shared UTM Grid: {grid['crs']} bounds={grid['bounds']} ({grid['width_m']}m x {grid['height_m']}m)")

    manifest: dict[str, Any] = {
        "downloaded_at": datetime.now().isoformat(timespec="seconds"),
        "roi": args.roi,
        "roi_config": roi_cfg,
        "catalog": args.catalog,
        "collection": args.collection,
        "grid": grid,
        "scenes": {},
    }

    for label, item in (("t1", item_t1), ("t2", item_t2)):
        date_str = (item.properties.get("datetime") or "unknown")[:10]
        out_dir = RAW_DIR / args.roi / f"{label}_{date_str}_{item.id}"
        print(f"\nDownloading {label.upper()}: {date_str} ({item.id}) -> {out_dir}")
        meta = download_item_roi(item, args.catalog, grid, out_dir)
        manifest["scenes"][label] = {
            "dir": str(out_dir.relative_to(ROOT)).replace("\\", "/"),
            "item_id": item.id,
            "date": date_str,
            "metadata": meta,
        }
        sc = meta["radiometric_sanity_check"]
        print(
            f"  Sanity Check ({label.upper()}): "
            f"Calibrated NDVI veg(p50)={sc['calibrated_ndvi_veg']['p50'] if sc['calibrated_ndvi_veg'] else None}, "
            f"water(p50)={sc['calibrated_ndvi_water']['p50'] if sc['calibrated_ndvi_water'] else None} | "
            f"Uncalibrated raw NDVI veg(p50)={sc['uncalibrated_raw_ndvi_veg']['p50'] if sc['uncalibrated_raw_ndvi_veg'] else None}, "
            f"water(p50)={sc['uncalibrated_raw_ndvi_water']['p50'] if sc['uncalibrated_raw_ndvi_water'] else None}"
        )

    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path = MANIFEST_DIR / "selected_pair.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved download manifest to: {manifest_path}")


if __name__ == "__main__":
    main()
