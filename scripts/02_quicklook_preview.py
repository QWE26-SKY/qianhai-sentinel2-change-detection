"""Generate a side-by-side True-Color RGB + SCL Cloud Mask verification figure for aligned T1/T2 ROI bands.

Works with matplotlib/rasterio when installed, and automatically falls back to PIL + scripts/geotiff_lite.py.

Usage:
    python scripts/02_quicklook_preview.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import geotiff_lite as gt  # noqa: E402

try:
    import rasterio
    HAS_RASTERIO = True
except ImportError:
    HAS_RASTERIO = False

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    HAS_MPL = False
    from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "data" / "manifests" / "selected_pair.json"
OUT_FIG = ROOT / "outputs" / "figures" / "01_quicklook_t1_t2_rgb_scl.png"
OUT_RGB_ONLY = ROOT / "outputs" / "figures" / "01_t1_t2_true_color_comparison.png"

SCL_PALETTE = {
    0: (0, 0, 0),         # No data
    1: (255, 0, 0),       # Saturated / defective
    2: (64, 64, 64),      # Dark / cast shadow
    3: (139, 69, 19),     # Cloud shadow
    4: (34, 139, 34),     # Vegetation
    5: (218, 165, 32),    # Bare soil / urban
    6: (30, 144, 255),    # Water
    7: (169, 169, 169),   # Unclassified
    8: (220, 220, 220),   # Cloud medium prob
    9: (255, 255, 255),   # Cloud high prob
    10: (173, 216, 230),  # Thin cirrus
    11: (255, 182, 193),  # Snow / ice
}


def load_calibrated_band(band_path: Path) -> np.ndarray:
    if HAS_RASTERIO:
        with rasterio.open(band_path) as src:
            raw = src.read(1).astype(np.float32)
            scale = src.scales[0] if src.scales else 1.0
            offset = src.offsets[0] if src.offsets else 0.0
            nodata = src.nodata
    else:
        info = gt.read_geotiff_info(band_path)
        l, b, r, t = info.bounds
        raw_arr, _ = gt.read_geotiff_bounds(band_path, l, b, r, t)
        raw = raw_arr.astype(np.float32)
        scale = info.scale if info.scale is not None else 1.0
        offset = info.offset if info.offset is not None else 0.0
        nodata = info.nodata

    refl = raw * scale + offset
    if nodata is not None:
        refl[raw == nodata] = np.nan
    return refl


def load_scl_raw(band_path: Path) -> np.ndarray:
    if HAS_RASTERIO:
        with rasterio.open(band_path) as src:
            return src.read(1)
    info = gt.read_geotiff_info(band_path)
    l, b, r, t = info.bounds
    arr, _ = gt.read_geotiff_bounds(band_path, l, b, r, t)
    return arr


def make_true_color_u8(scene_dir: Path, lo: float = 0.015, hi: float = 0.28) -> np.ndarray:
    """Use identical physical reflectance stretch across T1 & T2 for fair visual comparison."""
    r = load_calibrated_band(scene_dir / "B04.tif")
    g = load_calibrated_band(scene_dir / "B03.tif")
    b = load_calibrated_band(scene_dir / "B02.tif")
    rgb = np.stack([r, g, b], axis=-1)
    stretched = np.clip((rgb - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    stretched = np.power(np.nan_to_num(stretched, nan=0.0), 1.0 / 1.2)
    return np.clip(stretched * 255.0, 0, 255).astype(np.uint8)


def make_scl_u8(scene_dir: Path) -> tuple[np.ndarray, float]:
    scl = load_scl_raw(scene_dir / "SCL.tif")
    rgb = np.zeros((*scl.shape, 3), dtype=np.uint8)
    for code, color in SCL_PALETTE.items():
        rgb[scl == code] = color
    valid = ~np.isin(scl, [0, 1])
    cloud_shadow = np.isin(scl, [3, 8, 9, 10])
    cloud_pct = 100.0 * float(cloud_shadow.sum()) / max(int(valid.sum()), 1)
    # Upsample 2x to match 10m RGB panel dimensions
    rgb_10m = np.repeat(np.repeat(rgb, 2, axis=0), 2, axis=1)
    return rgb_10m, cloud_pct


def make_ndvi_u8(scene_dir: Path) -> np.ndarray:
    """False-color NDVI visualization (blue=water <0, tan=urban 0..0.2, green=veg >0.2)."""
    red = load_calibrated_band(scene_dir / "B04.tif")
    nir = load_calibrated_band(scene_dir / "B08.tif")
    denom = nir + red
    ndvi = np.where(np.abs(denom) > 1e-6, (nir - red) / denom, np.nan)
    # Piecewise linear colormap: -0.3 (deep blue) -> 0.0 (light gray-tan) -> 0.2 (sand) -> 0.7 (deep green)
    v = np.clip(np.nan_to_num(ndvi, nan=0.0), -0.3, 0.75)
    stops = np.array([-0.3, -0.02, 0.15, 0.40, 0.75])
    colors = np.array([
        [20, 70, 160],
        [150, 190, 220],
        [215, 200, 165],
        [110, 185, 85],
        [15, 95, 30],
    ], dtype=np.float32)
    out = np.zeros((*v.shape, 3), dtype=np.uint8)
    for ch in range(3):
        out[..., ch] = np.clip(np.interp(v, stops, colors[:, ch]), 0, 255).astype(np.uint8)
    return out


def save_with_pil(panels: dict[str, tuple[np.ndarray, str]], title: str, out_path: Path, grid_shape: tuple[int, int]) -> None:
    rows, cols = grid_shape
    sample_img = next(iter(panels.values()))[0]
    h, w = sample_img.shape[:2]
    # Resize each panel cleanly to ~900px wide for crisp report output
    scale = min(1.0, 900.0 / max(w, 1))
    pw, ph = int(round(w * scale)), int(round(h * scale))
    pad = 24
    header_h = 56
    label_h = 34

    canvas_w = cols * pw + (cols + 1) * pad
    canvas_h = header_h + rows * (ph + label_h + pad) + pad
    canvas = Image.new("RGB", (canvas_w, canvas_h), (250, 250, 252))
    draw = ImageDraw.Draw(canvas)

    try:
        font_title = ImageFont.truetype("arialbd.ttf", 22)
        font_sub = ImageFont.truetype("arial.ttf", 15)
    except Exception:
        font_title = ImageFont.load_default()
        font_sub = ImageFont.load_default()

    draw.text((pad, 16), title, fill=(20, 25, 35), font=font_title)

    ordered = list(panels.values())
    for idx, (arr, subtitle) in enumerate(ordered):
        r, c = divmod(idx, cols)
        x0 = pad + c * (pw + pad)
        y0 = header_h + r * (ph + label_h + pad)
        draw.text((x0, y0 + 6), subtitle, fill=(40, 45, 55), font=font_sub)
        im = Image.fromarray(arr).resize((pw, ph), Image.Resampling.BILINEAR)
        canvas.paste(im, (x0, y0 + label_h))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, optimize=True)


def main() -> None:
    if not MANIFEST_PATH.exists():
        raise SystemExit(f"Manifest not found: {MANIFEST_PATH}. Run scripts/01_ingest_local.py first.")

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    roi_name = manifest["roi_config"].get("name_en", manifest["roi"])

    t1_info = manifest["scenes"]["t1"]
    t2_info = manifest["scenes"]["t2"]
    t1_dir = ROOT / t1_info["dir"]
    t2_dir = ROOT / t2_info["dir"]

    rgb1 = make_true_color_u8(t1_dir)
    rgb2 = make_true_color_u8(t2_dir)
    scl1, cld1 = make_scl_u8(t1_dir)
    scl2, cld2 = make_scl_u8(t2_dir)
    ndvi1 = make_ndvi_u8(t1_dir)
    ndvi2 = make_ndvi_u8(t2_dir)

    title = f"Sentinel-2 L2A Alignment & Radiometric Verification - {roi_name} (10m, EPSG:32649)"

    if HAS_MPL:
        fig, axes = plt.subplots(3, 2, figsize=(13, 17), dpi=150)
        rows_data = [
            (rgb1, f"T1 True Color ({t1_info['date']})", rgb2, f"T2 True Color ({t2_info['date']})"),
            (scl1, f"T1 SCL Mask (ROI cloud/shadow={cld1:.2f}%)", scl2, f"T2 SCL Mask (ROI cloud/shadow={cld2:.2f}%)"),
            (ndvi1, f"T1 Calibrated NDVI (scale=1e-4, offset=-0.1)", ndvi2, f"T2 Calibrated NDVI (scale=1e-4, offset=-0.1)"),
        ]
        for r_idx, (a1, l1, a2, l2) in enumerate(rows_data):
            axes[r_idx, 0].imshow(a1)
            axes[r_idx, 0].set_title(l1, fontsize=10)
            axes[r_idx, 0].axis("off")
            axes[r_idx, 1].imshow(a2)
            axes[r_idx, 1].set_title(l2, fontsize=10)
            axes[r_idx, 1].axis("off")
        fig.suptitle(title, fontsize=13, fontweight="bold")
        fig.tight_layout()
        OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(OUT_FIG, bbox_inches="tight")
        plt.close(fig)

        fig2, ax2 = plt.subplots(1, 2, figsize=(13, 6.5), dpi=180)
        ax2[0].imshow(rgb1); ax2[0].set_title(f"T1 True Color ({t1_info['date']})", fontsize=11); ax2[0].axis("off")
        ax2[1].imshow(rgb2); ax2[1].set_title(f"T2 True Color ({t2_info['date']})", fontsize=11); ax2[1].axis("off")
        fig2.suptitle(f"Shenzhen Qianhai Sentinel-2 L2A True-Color Comparison (10x10 km)", fontsize=13, fontweight="bold")
        fig2.tight_layout()
        fig2.savefig(OUT_RGB_ONLY, bbox_inches="tight")
        plt.close(fig2)
    else:
        panels_6 = {
            "rgb1": (rgb1, f"T1 True Color ({t1_info['date']}) - stretch [0.015, 0.28]"),
            "rgb2": (rgb2, f"T2 True Color ({t2_info['date']}) - stretch [0.015, 0.28]"),
            "scl1": (scl1, f"T1 SCL Mask (ROI cloud/shadow = {cld1:.2f}%)"),
            "scl2": (scl2, f"T2 SCL Mask (ROI cloud/shadow = {cld2:.2f}%)"),
            "ndvi1": (ndvi1, "T1 Calibrated NDVI (blue=water, sand=urban, green=veg)"),
            "ndvi2": (ndvi2, "T2 Calibrated NDVI (blue=water, sand=urban, green=veg)"),
        }
        save_with_pil(panels_6, title, OUT_FIG, (3, 2))
        panels_2 = {
            "rgb1": (rgb1, f"T1 True Color ({t1_info['date']})"),
            "rgb2": (rgb2, f"T2 True Color ({t2_info['date']})"),
        }
        save_with_pil(panels_2, f"Sentinel-2 L2A True-Color Side-by-Side - {roi_name}", OUT_RGB_ONLY, (1, 2))

    print(f"Saved 6-panel verification figure: {OUT_FIG}")
    print(f"Saved report-ready RGB comparison: {OUT_RGB_ONLY}")


if __name__ == "__main__":
    main()
