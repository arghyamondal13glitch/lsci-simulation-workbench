"""Intensity profiling and multi-format export utilities for LSCI simulation."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any
import numpy as np
from PIL import Image
from docx import Document

try:
    import scipy.io  # type: ignore
except ImportError:
    scipy = None
else:
    scipy = scipy


def extract_line_profile(
    image: np.ndarray,
    start_xy: tuple[float, float],
    end_xy: tuple[float, float],
    num_samples: int = 200,
    pixels_per_mm: float = 40.0,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Sample intensity values along a line segment via nearest-pixel indexing."""
    if image.ndim != 2:
        raise ValueError("image must be 2D.")
    h, w = image.shape
    xs = np.clip(np.rint(np.linspace(start_xy[0], end_xy[0], num_samples)).astype(int), 0, w - 1)
    ys = np.clip(np.rint(np.linspace(start_xy[1], end_xy[1], num_samples)).astype(int), 0, h - 1)
    values = image[ys, xs].astype(np.float64)
    total_px = float(np.hypot(end_xy[0] - start_xy[0], end_xy[1] - start_xy[1]))
    distances_mm = np.linspace(0.0, total_px / max(pixels_per_mm, 1e-6), num_samples)
    stats = {
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
    }
    return distances_mm, values, stats


def save_png_16bit(array: np.ndarray, path: Path) -> Path:
    """Save a 2D numeric array scaled cleanly to 16-bit grayscale PNG."""
    arr = np.asarray(array, dtype=np.float64)
    max_val = float(np.max(arr)) if arr.size else 1.0
    scaled = np.clip((arr / max(max_val, 1e-9)) * 65535.0, 0, 65535).astype(np.uint16)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(scaled).save(path)
    return path


def save_png_8bit(array: np.ndarray, path: Path) -> Path:
    """Save a 2D numeric array normalized to 8-bit grayscale PNG preview."""
    arr = np.asarray(array, dtype=np.float64)
    lo, hi = float(np.min(arr)), float(np.max(arr))
    norm = (arr - lo) / max(hi - lo, 1e-9)
    scaled = np.clip(norm * 255.0, 0, 255).astype(np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(scaled).save(path)
    return path


def save_array_bundle(payload: dict[str, Any], path_stem: Path) -> Path:
    """Save capture arrays as MATLAB .mat when SciPy is installed, else .npz."""
    path_stem.parent.mkdir(parents=True, exist_ok=True)
    if scipy is not None:
        out_path = path_stem.with_suffix(".mat")
        scipy.io.savemat(out_path, payload)
        return out_path
    out_path = path_stem.with_suffix(".npz")
    np.savez_compressed(out_path, **payload)
    return out_path


def save_metrics_csv(rows: list[dict[str, Any]], path: Path) -> Path:
    """Write a list of uniform dicts to CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return path
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return path


def save_docx_report(
    title: str,
    summary_rows: list[dict[str, Any]],
    calibration_metrics: dict[str, float],
    profile_stats: dict[str, float],
    output_path: Path,
) -> Path:
    """Generate a clean .docx simulation & verification report."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc = Document()
    doc.add_heading(title, level=1)
    doc.add_paragraph(
        "Hardware-free synthetic LSCI simulation report generated automatically by "
        "lsci-simulation-workbench. No proprietary lab code or animal data is included."
    )

    doc.add_heading("1. Simulated Flow-State Summary", level=2)
    if summary_rows:
        headers = list(summary_rows[0].keys())
        table = doc.add_table(rows=1, cols=len(headers))
        table.style = "Light List Accent 1"
        for idx, h in enumerate(headers):
            table.rows[0].cells[idx].text = str(h)
        for row in summary_rows:
            cells = table.add_row().cells
            for idx, h in enumerate(headers):
                val = row[h]
                cells[idx].text = f"{val:.4f}" if isinstance(val, float) else str(val)

    doc.add_heading("2. Synthetic Calibration Regression Metrics", level=2)
    for k, v in calibration_metrics.items():
        doc.add_paragraph(f"{k}: {v:.5f}" if isinstance(v, float) else f"{k}: {v}", style="List Bullet")

    doc.add_heading("3. Vessel Line-Profile Statistics (1/K^2)", level=2)
    for k, v in profile_stats.items():
        doc.add_paragraph(f"{k}: {v:.4f}", style="List Bullet")

    doc.save(output_path)
    return output_path
