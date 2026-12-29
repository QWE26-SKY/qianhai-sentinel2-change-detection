"""One-command end-to-end reproduction pipeline for the Shenzhen Qianhai Sentinel-2 change detection project.

Usage:
    python run_all.py                 # Full run (auto-runs 01_ingest_local if raw t1/t2 present, else uses processed)
    python run_all.py --skip-ingest   # Re-run from aligned data/processed/qianhai -> all figures, metrics, & interactive map
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SCRIPTS = ROOT / "scripts"


def run_step(title: str, cmd: list[str]) -> float:
    print(f"\n{'=' * 72}\n[STEP] {title}\n[CMD]  {' '.join(cmd)}\n{'=' * 72}")
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=ROOT)
    dt = time.perf_counter() - t0
    if proc.returncode != 0:
        raise SystemExit(f"Step failed ({proc.returncode}): {title}")
    print(f"[OK] {title} finished in {dt:.1f}s")
    return dt


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce all figures, quantitative metrics, and interactive HTML map in one command.")
    parser.add_argument("--roi", default="qianhai")
    parser.add_argument("--t1-date", default="2023-11-20")
    parser.add_argument("--t2-date", default="2026-01-08")
    parser.add_argument("--skip-ingest", action="store_true", help="Skip raw GeoTIFF cropping if data/processed/<roi> already exists")
    args = parser.parse_args()

    py = sys.executable
    t_start = time.perf_counter()
    timings: list[tuple[str, float]] = []

    raw_t1 = ROOT / "data" / "raw" / "t1"
    raw_t2 = ROOT / "data" / "raw" / "t2"
    processed_manifest = ROOT / "data" / "manifests" / "selected_pair.json"

    if not args.skip_ingest and raw_t1.exists() and raw_t2.exists() and any(raw_t1.glob("*.tif")) and any(raw_t2.glob("*.tif")):
        timings.append((
            "Week 1: Align & Radiometric Calibration",
            run_step(
                "Week 1 — Ingest, Clip, Align & Verify -1000 Radiometric Offset",
                [py, str(SCRIPTS / "01_ingest_local.py"), "--roi", args.roi, "--t1-date", args.t1_date, "--t2-date", args.t2_date],
            ),
        ))
    elif not processed_manifest.exists():
        raise SystemExit(
            "Neither raw data (data/raw/t1 & t2) nor aligned data (data/manifests/selected_pair.json) found.\n"
            "Download two-date Sentinel-2 L2A bands first via scripts/01_download_roi.py or place them in data/raw/t1 & t2."
        )
    else:
        print("[INFO] Using existing aligned ROI bands from data/processed/qianhai/")

    timings.append((
        "Week 1: RGB & SCL Quicklook",
        run_step("Week 1 — Generate True-Color & SCL Quicklook Figures", [py, str(SCRIPTS / "02_quicklook_preview.py")]),
    ))
    timings.append((
        "Week 2: dNDVI Baseline & Error Crops",
        run_step("Week 2 — Run Calibrated dNDVI Baseline & Visual Error Crops", [py, str(SCRIPTS / "03_ndvi_baseline.py")]),
    ))
    timings.append((
        "Week 3a: 17-Feature Stack",
        run_step("Week 3a — Build 10m Multi-Index Feature Stack (preserving human labels)", [py, str(SCRIPTS / "04_build_features_and_samples.py")]),
    ))
    timings.append((
        "Week 3b: ML 5-Fold CV & Full-Scene Inference",
        run_step("Week 3b — Train LR & RF (5-Fold Stratified CV) & Generate Maps", [py, str(SCRIPTS / "06_train_and_eval.py")]),
    ))
    timings.append((
        "Week 4: Interactive Map HTML",
        run_step("Week 4 — Build Web-Mercator-Aligned Interactive Zoomable Map", [py, str(SCRIPTS / "07_build_interactive_map.py")]),
    ))

    total_s = time.perf_counter() - t_start
    print(f"\n{'=' * 72}\nALL PIPELINE STAGES REPRODUCED SUCCESSFULLY in {total_s:.1f}s!\n{'=' * 72}")
    for name, sec in timings:
        print(f"  - {name:42s}: {sec:5.1f}s")
    print("\nKey Deliverables:")
    print("  - Figures:         outputs/figures/")
    print("  - Metrics JSON:    outputs/metrics/")
    print("  - Interactive Map: outputs/maps/qianhai_change_map.html")
    print("  - 1-Page Report:   reports/technical_report_v1.md (and .html for PDF export)")


if __name__ == "__main__":
    main()
