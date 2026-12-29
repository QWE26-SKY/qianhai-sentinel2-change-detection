# AGENTS.md — AI Coding Assistant Specification

This file defines the non-negotiable scientific, engineering, and verification rules for any AI coding assistant (Antigravity, Cursor, Claude Code, Copilot, etc.) helping a user adapt this repository to a new city/ROI.

## 1. Project Goal & Narrative
- **Core Task**: Bi-temporal Sentinel-2 L2A land-cover change detection (10 m resolution) over a ~10×10 km urban/coastal/suburban ROI.
- **Application Story**: Wide-area satellite screening (`Sentinel-2`) + high-precision low-altitude UAV dispatch ("卫星广域预警 → 低空定点详查").
- **Three Hard Acceptance Criteria**:
  1. **One-Command Reproducibility**: `python run_all.py` reproduces all figures, metrics, and the interactive map from aligned inputs without manual edits.
  2. **Real Quantitative Metrics**: Metrics must be evaluated on a **human blind-labeled** stratified random sample (~200 points) via 5-fold stratified CV + Olofsson (2014) unbiased area estimation.
  3. **Clear Problem & Error Attribution**: Explicitly state the problem boundary and physically diagnose where the baseline fails (water turbidity/glint, moving vessels, solar-angle shadows, bare-soil-to-building blind spots).

## 2. Non-Negotiable Scientific & Engineering Guardrails

1. **Radiometric Calibration (PB ≥ 04.00 `-1000` Offset Rule)**:
   - Sentinel-2 L2A Collection 1 / PB ≥ 04.00 products embed `SCALE = 0.0001` and `OFFSET = -0.1` (`BOA_ADD_OFFSET = -1000`).
   - **Never** compute NDVI/NDBI/NDWI/Brightness directly on raw integer DN values. Always inspect GeoTIFF `GDALMetadata` / STAC `raster:bands` / SAFE XML, convert to surface reflectance (`DN * scale + offset`), and log calibrated vs. uncalibrated NDVI sanity checks on vegetation (`SCL == 4`) and water (`SCL == 6`).
2. **ROI-Level Cloud Verification**:
   - Do **not** trust scene-level `eo:cloud_cover` alone; always compute valid coverage and cloud/shadow percentage inside the exact ROI bounding box using `SCL` (`{3, 8, 9, 10}` = cloud/shadow, `{4, 5, 6, 7}` = clear). Target `>= 99%` coverage and `< 2%` ROI cloud/shadow.
3. **Shared UTM Grid Alignment**:
   - Snap ROI bounds to multiples of `20 m` in the target UTM CRS so `10 m` (`B02/B03/B04/B08`) and `20 m` (`B11/B12/SCL`) bands align cleanly. Upsample 20 m SWIR bands to 10 m using bilinear interpolation (`SCL` uses nearest-neighbor).
4. **Zero-Leakage Sampling & Evaluation**:
   - Enforce minimum spatial spacing `>= 120 m` (`12 px`) between sample points to mitigate spatial autocorrelation.
   - Blind-shuffle sample order and hide spectral indices by default in `scripts/05_label_app.py` to avoid confirmation bias.
   - **Human-in-the-loop requirement**: Never fabricate or auto-generate the 200 ground-truth labels with heuristics or an LLM. Launch `scripts/05_label_app.py` and wait for the human user to complete visual interpretation.
   - Use 5-fold stratified CV with a fixed balanced decision threshold (`p = 0.50`) — do not tune thresholds on validation folds when positive counts are small (~15–30).
5. **Exact Web-Mercator Alignment for Leaflet Maps**:
   - Do **not** overlay raw UTM rasters onto Leaflet without reprojection (grid convergence angle causes visible coastline/road drift). Always warp overlays to `EPSG:3857` (see `scripts/07_build_interactive_map.py`).
6. **Zero-Heavy-Dependency Fallback**:
   - Keep `scripts/geotiff_lite.py` and pure-NumPy model fallbacks intact so the pipeline works even when `rasterio`/`GDAL` or `scikit-learn` fail to install.

## 3. Repository Conventions
- Put new ROIs in `configs/roi.json` (WGS84 `[west, south, east, north]`, ~10×10 km).
- Keep large binaries (`*.tif`, `*.npz`, `data/raw/`, `data/processed/`, `data/labels/crops/`) out of git via `.gitignore`.
- Always commit lightweight reproducibility artifacts: `configs/roi.json`, `data/manifests/selected_pair.json`, `data/labels/*_labels.csv`, `data/labels/sampling_metadata.json`, `outputs/metrics/*.json`, `outputs/figures/*.png`, `outputs/maps/*.html`, and `reports/`.
- Visually inspect every generated figure before reporting completion.
