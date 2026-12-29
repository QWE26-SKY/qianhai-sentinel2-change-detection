"""Search Sentinel-2 L2A scenes for candidate ROIs and evaluate exact ROI-level cloud cover via SCL.

Usage:
    python scripts/00_search_scenes.py
    python scripts/00_search_scenes.py --rois qianhai guangming --max-scene-cloud 25 --top-per-season 5
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from pyproj import Transformer
from pystac_client import Client
from pystac_client.stac_api_io import StacApiIO
from rasterio.windows import from_bounds
from urllib3 import Retry

ROOT = Path(__file__).resolve().parents[1]
ROI_CONFIG_PATH = ROOT / "configs" / "roi.json"
MANIFEST_DIR = ROOT / "data" / "manifests"

CATALOG_URLS = {
    "earth-search": "https://earth-search.aws.element84.com/v1",
    "planetary-computer": "https://planetarycomputer.microsoft.com/api/stac/v1",
}

DEFAULT_SEASONS = [
    ("2022_winter", "2022-11-01/2023-02-28"),
    ("2023_winter", "2023-11-01/2024-02-28"),
    ("2024_winter", "2024-11-01/2025-02-28"),
    ("2025_winter", "2025-11-01/2026-03-31"),
]

# Sentinel-2 L2A SCL codes
SCL_NODATA = {0, 1}
SCL_CLOUD_SHADOW = {3, 8, 9, 10}  # cloud shadows, medium/high prob cloud, thin cirrus
SCL_CLEAR = {4, 5, 6, 7}  # vegetation, non-vegetated, water, unclassified
SCL_DARK = {2}  # cast shadows / dark features (common in dense urban areas)


def resolve_scl_asset(item: Any) -> tuple[str, Any]:
    for key in ("scl", "SCL"):
        if key in item.assets:
            return key, item.assets[key]
    raise KeyError(f"No SCL asset found in item {item.id}. Available: {list(item.assets.keys())}")


def get_mgrs_tile(item: Any) -> str:
    props = item.properties
    if "grid:code" in props:
        return str(props["grid:code"])
    if all(k in props for k in ("mgrs:utm_zone", "mgrs:latitude_band", "mgrs:grid_square")):
        return f"MGRS-{props['mgrs:utm_zone']}{props['mgrs:latitude_band']}{props['mgrs:grid_square']}"
    if "s2:mgrs_tile" in props:
        return f"MGRS-{props['s2:mgrs_tile']}"
    return "unknown"


def inspect_roi_scl(href: str, bbox_wgs84: list[float]) -> dict[str, Any]:
    """Read only the ROI window of the SCL COG over HTTP range requests."""
    gdal_env = {
        "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
        "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif,.tiff,.jp2",
        "GDAL_HTTP_MAX_RETRY": "4",
        "GDAL_HTTP_RETRY_DELAY": "2",
        "GDAL_HTTP_TIMEOUT": "90",
    }
    with rasterio.Env(**gdal_env):
        with rasterio.open(href) as src:
            transformer = Transformer.from_crs("EPSG:4326", src.crs, always_xy=True)
            minx, miny = transformer.transform(bbox_wgs84[0], bbox_wgs84[1])
            maxx, maxy = transformer.transform(bbox_wgs84[2], bbox_wgs84[3])
            # Transform all 4 corners to be safe against rotation/distortion
            xs, ys = transformer.transform(
                [bbox_wgs84[0], bbox_wgs84[2], bbox_wgs84[0], bbox_wgs84[2]],
                [bbox_wgs84[1], bbox_wgs84[1], bbox_wgs84[3], bbox_wgs84[3]],
            )
            left, right = min(xs), max(xs)
            bottom, top = min(ys), max(ys)

            window = from_bounds(left, bottom, right, top, transform=src.transform)
            window = window.round_offsets().round_lengths()
            # boundless=True ensures missing swath edges appear as 0 (NO_DATA)
            scl = src.read(1, window=window, boundless=True, fill_value=0)
            total = int(scl.size)
            if total == 0:
                return {"error": "Empty ROI window", "crs": str(src.crs)}

            nodata_mask = np.isin(scl, list(SCL_NODATA))
            cloud_mask = np.isin(scl, list(SCL_CLOUD_SHADOW))
            clear_mask = np.isin(scl, list(SCL_CLEAR))
            dark_mask = np.isin(scl, list(SCL_DARK))

            valid_total = total - int(nodata_mask.sum())
            coverage_pct = 100.0 * valid_total / total
            if valid_total > 0:
                cloud_pct = 100.0 * int(cloud_mask.sum()) / valid_total
                clear_pct = 100.0 * int(clear_mask.sum()) / valid_total
                dark_pct = 100.0 * int(dark_mask.sum()) / valid_total
            else:
                cloud_pct = 100.0
                clear_pct = 0.0
                dark_pct = 0.0

            unique, counts = np.unique(scl, return_counts=True)
            hist = {int(k): int(v) for k, v in zip(unique, counts)}

            return {
                "crs": str(src.crs),
                "scl_shape": [int(scl.shape[0]), int(scl.shape[1])],
                "roi_coverage_pct": round(coverage_pct, 2),
                "roi_cloud_shadow_pct": round(cloud_pct, 2),
                "roi_clear_pct": round(clear_pct, 2),
                "roi_dark_pct": round(dark_pct, 2),
                "scl_histogram": hist,
            }


def sign_href_if_needed(catalog_name: str, href: str) -> str:
    if catalog_name != "planetary-computer":
        return href
    import requests

    token_url = "https://planetarycomputer.microsoft.com/api/sas/v1/token/sentinel-2-l2a"
    r = requests.get(token_url, timeout=20)
    r.raise_for_status()
    token = r.json()["token"]
    sep = "&" if "?" in href else "?"
    return f"{href}{sep}{token}"


def pick_collection(client: Client, catalog_name: str, preferred: str | None) -> str:
    if preferred:
        return preferred
    available = {c.id for c in client.get_collections()}
    if catalog_name == "earth-search":
        if "sentinel-2-c1-l2a" in available:
            return "sentinel-2-c1-l2a"
        if "sentinel-2-l2a" in available:
            return "sentinel-2-l2a"
    if "sentinel-2-l2a" in available:
        return "sentinel-2-l2a"
    raise RuntimeError(f"No Sentinel-2 L2A collection found. Available: {sorted(available)}")


def search_roi(
    client: Client,
    catalog_name: str,
    collection: str,
    roi_key: str,
    roi_cfg: dict[str, Any],
    max_scene_cloud: float,
    top_per_season: int,
) -> dict[str, Any]:
    bbox = roi_cfg["bbox"]
    seasons_result: dict[str, list[dict[str, Any]]] = {}

    for season_name, date_range in DEFAULT_SEASONS:
        search = client.search(
            collections=[collection],
            bbox=bbox,
            datetime=date_range,
            query={"eo:cloud_cover": {"lt": max_scene_cloud}},
            max_items=100,
        )
        items = list(search.items())
        # Sort by scene cloud cover ascending
        items.sort(key=lambda it: float(it.properties.get("eo:cloud_cover", 100.0)))

        # Prefer distinct dates/tiles, inspect top N via SCL COG windowed read
        candidates: list[dict[str, Any]] = []
        seen_keys: set[tuple[str, str]] = set()
        for it in items:
            dt_str = (it.properties.get("datetime") or "")[:10]
            mgrs = get_mgrs_tile(it)
            dedup_key = (dt_str, mgrs)
            if dedup_key in seen_keys:
                continue
            seen_keys.add(dedup_key)

            _, scl_asset = resolve_scl_asset(it)
            href = sign_href_if_needed(catalog_name, scl_asset.href)
            try:
                scl_stats = inspect_roi_scl(href, bbox)
            except Exception as exc:
                scl_stats = {"error": f"{type(exc).__name__}: {exc}"}

            # Also inspect red band raster metadata for scale/offset awareness
            red_key = "red" if "red" in it.assets else ("B04" if "B04" in it.assets else None)
            raster_meta = None
            if red_key:
                raster_meta = it.assets[red_key].extra_fields.get("raster:bands")

            candidates.append(
                {
                    "id": it.id,
                    "datetime": it.properties.get("datetime"),
                    "date": dt_str,
                    "mgrs_tile": mgrs,
                    "platform": it.properties.get("platform"),
                    "scene_cloud_pct": round(float(it.properties.get("eo:cloud_cover", -1.0)), 2),
                    "processing_baseline": it.properties.get("s2:processing_baseline"),
                    "boa_offset_applied": it.properties.get("earthsearch:boa_offset_applied"),
                    "red_raster_bands": raster_meta,
                    "scl_stats": scl_stats,
                }
            )
            if len(candidates) >= top_per_season:
                break

        # Sort inspected candidates: full coverage (>=99.5%) first, then lowest ROI cloud/shadow
        def sort_key(rec: dict[str, Any]) -> tuple[int, float, float]:
            st = rec.get("scl_stats", {})
            if "error" in st:
                return (2, 100.0, 100.0)
            full_cov = 0 if st.get("roi_coverage_pct", 0.0) >= 99.5 else 1
            return (full_cov, st.get("roi_cloud_shadow_pct", 100.0), rec["scene_cloud_pct"])

        candidates.sort(key=sort_key)
        seasons_result[season_name] = candidates

    return {
        "roi_key": roi_key,
        "name": roi_cfg["name"],
        "bbox": bbox,
        "collection": collection,
        "seasons": seasons_result,
    }


def print_summary(results: dict[str, Any]) -> None:
    print(f"\n=== STAC Catalog: {results['catalog']} | Collection: {results['collection']} ===")
    for roi_key, roi_data in results["rois"].items():
        print(f"\n--- ROI: {roi_key} ({roi_data['name']}) bbox={roi_data['bbox']} ---")
        for season_name, items in roi_data["seasons"].items():
            print(f"  [{season_name}] ({len(items)} checked)")
            if not items:
                print("    (no scenes matched filter)")
                continue
            for rec in items:
                st = rec["scl_stats"]
                if "error" in st:
                    print(f"    {rec['date']} | {rec['mgrs_tile']} | scene_cloud={rec['scene_cloud_pct']:5.2f}% | ERR: {st['error']} | id={rec['id']}")
                else:
                    print(
                        f"    {rec['date']} | {rec['mgrs_tile']:<10} | {st['crs']:<10} | "
                        f"cov={st['roi_coverage_pct']:6.2f}% | roi_cloud={st['roi_cloud_shadow_pct']:5.2f}% | "
                        f"clear={st['roi_clear_pct']:6.2f}% | scene_cloud={rec['scene_cloud_pct']:5.2f}% | "
                        f"PB={rec['processing_baseline']} | id={rec['id']}"
                    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Search Sentinel-2 L2A scenes for candidate ROIs.")
    parser.add_argument("--catalog", choices=list(CATALOG_URLS.keys()), default="earth-search")
    parser.add_argument("--collection", default=None, help="STAC collection override (e.g. sentinel-2-c1-l2a)")
    parser.add_argument("--rois", nargs="+", default=None, help="ROI keys from configs/roi.json")
    parser.add_argument("--max-scene-cloud", type=float, default=20.0)
    parser.add_argument("--top-per-season", type=int, default=5)
    parser.add_argument(
        "--output",
        type=Path,
        default=MANIFEST_DIR / "scene_search_results.json",
    )
    args = parser.parse_args()

    roi_configs = json.loads(ROI_CONFIG_PATH.read_text(encoding="utf-8"))
    selected_rois = args.rois or list(roi_configs.keys())

    catalog_url = CATALOG_URLS[args.catalog]
    retry = Retry(total=4, backoff_factor=1.5, status_forcelist=[429, 500, 502, 503, 504])
    stac_io = StacApiIO(max_retries=retry, timeout=60)
    client = Client.open(catalog_url, stac_io=stac_io)
    collection = pick_collection(client, args.catalog, args.collection)

    all_results: dict[str, Any] = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "catalog": args.catalog,
        "catalog_url": catalog_url,
        "collection": collection,
        "max_scene_cloud": args.max_scene_cloud,
        "rois": {},
    }

    for roi_key in selected_rois:
        if roi_key not in roi_configs:
            raise SystemExit(f"Unknown ROI key '{roi_key}'. Valid: {list(roi_configs.keys())}")
        all_results["rois"][roi_key] = search_roi(
            client=client,
            catalog_name=args.catalog,
            collection=collection,
            roi_key=roi_key,
            roi_cfg=roi_configs[roi_key],
            max_scene_cloud=args.max_scene_cloud,
            top_per_season=args.top_per_season,
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(all_results, ensure_ascii=False, indent=2), encoding="utf-8")
    print_summary(all_results)
    print(f"\nSaved search manifest to: {args.output}")


if __name__ == "__main__":
    main()
