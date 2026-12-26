"""Automated V&V test suite traceable to docs/VERIFICATION_TEST_PLAN.md."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from calibration import BeamSteeringCalibrationModel, ROIConfig, generate_synthetic_grid
from lsci_core import (
    SimulationConfig,
    compute_perfusion_index,
    compute_spatial_contrast,
    compute_temporal_contrast,
    generate_synthetic_stack,
)
from reporting import (
    extract_line_profile,
    save_array_bundle,
    save_docx_report,
    save_metrics_csv,
    save_png_8bit,
    save_png_16bit,
)


def run_all_tests() -> int:
    results: list[tuple[str, bool, str]] = []

    def check(test_id: str, passed: bool, detail: str) -> None:
        results.append((test_id, passed, detail))
        status = "PASS" if passed else "FAIL"
        print(f"[{status}] {test_id}: {detail}")

    # VT-01: Shape & 12-bit dynamic range
    cfg = SimulationConfig(flow_state="baseline", num_frames=30, seed=1)
    stack, mask = generate_synthetic_stack(cfg)
    check(
        "VT-01",
        stack.shape == (30, 192, 256)
        and stack.dtype == np.uint16
        and int(stack.min()) >= 0
        and int(stack.max()) <= 4095,
        f"shape={stack.shape}, dtype={stack.dtype}, range=[{stack.min()}, {stack.max()}]",
    )

    # VT-02: Known contrast formula accuracy
    rng = np.random.default_rng(123)
    mu, sigma = 1000.0, 150.0
    known_stack = mu + rng.normal(0.0, sigma, size=(400, 32, 32))
    k_est = float(np.mean(compute_temporal_contrast(known_stack)))
    k_theory = sigma / mu
    check(
        "VT-02",
        abs(k_est - k_theory) <= 0.02,
        f"estimated K={k_est:.4f}, theoretical K={k_theory:.4f}",
    )

    # VT-03: Monotonic perfusion sensitivity with increasing flow
    perfs = {}
    for st in ("low", "baseline", "stimulated"):
        s, m = generate_synthetic_stack(SimulationConfig(flow_state=st, num_frames=40, seed=5))
        p = compute_perfusion_index(compute_temporal_contrast(s))
        perfs[st] = float(np.mean(p[m > 0.5]))
    check(
        "VT-03",
        perfs["low"] < perfs["baseline"] < perfs["stimulated"],
        f"low={perfs['low']:.2f} < baseline={perfs['baseline']:.2f} < stimulated={perfs['stimulated']:.2f}",
    )

    # VT-04: Spatial contrast validity
    k_sp = compute_spatial_contrast(stack[0], window=5)
    check(
        "VT-04",
        k_sp.shape == stack[0].shape and np.all(np.isfinite(k_sp)) and float(np.min(k_sp)) >= 0.0,
        f"shape={k_sp.shape}, mean={np.mean(k_sp):.4f}",
    )

    # VT-05: ROI round-trip coordinate mapping
    roi = ROIConfig(x1=40, y1=20, x2=200, y2=160, pixels_per_mm=40.0)
    xf, yf = roi.roi_to_full_px(12.5, 30.0)
    xm, ym = roi.full_px_to_mm(xf, yf)
    xr2, yr2 = roi.mm_to_roi_px(xm, ym)
    err = max(abs(xr2 - 12.5), abs(yr2 - 30.0))
    check("VT-05", err <= 1e-9, f"ROI round-trip error={err:.2e} px")

    # VT-06: Calibration linear regression accuracy
    pts, angles = generate_synthetic_grid(angle_jitter_deg=0.05)
    model = BeamSteeringCalibrationModel()
    metrics = model.fit(pts, angles)
    check(
        "VT-06",
        metrics["rmse_deg"] < 0.5 and metrics["r2"] > 0.99,
        f"backend={model.backend_}, RMSE={metrics['rmse_deg']:.4f} deg, R2={metrics['r2']:.5f}",
    )

    # VT-07: Line intensity profile
    perf_base = compute_perfusion_index(compute_temporal_contrast(stack))
    dist_mm, vals, pstats = extract_line_profile(perf_base, (128, 25), (128, 170), num_samples=120)
    check(
        "VT-07",
        len(dist_mm) == len(vals) == 120 and np.all(np.isfinite(vals)) and pstats["max"] > pstats["min"],
        f"samples={len(vals)}, min={pstats['min']:.2f}, max={pstats['max']:.2f}",
    )

    # VT-08: Export integrity
    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        p16 = save_png_16bit(stack[0], td / "raw16.png")
        p8 = save_png_8bit(stack[0], td / "raw8.png")
        bundle = save_array_bundle({"speckle_contrast": k_sp, "perfusion_index": perf_base}, td / "cap")
        csv_p = save_metrics_csv([{"state": "baseline", "mean_K": float(np.mean(k_sp))}], td / "sum.csv")
        docx_p = save_docx_report("Test Report", [{"state": "baseline", "mean_K": 0.2}], metrics, pstats, td / "rep.docx")
        all_ok = all(p.exists() and p.stat().st_size > 0 for p in (p16, p8, bundle, csv_p, docx_p))
        check("VT-08", all_ok, f"exported {bundle.suffix}, PNG(8/16), CSV, DOCX successfully")

    passed = sum(1 for _, ok, _ in results if ok)
    print(f"\nSummary: {passed}/{len(results)} verification tests passed.")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(run_all_tests())
