# Verification & Validation (V&V) Test Plan

**Project:** `lsci-simulation-workbench`  
**Version:** 1.0 (Hardware-Free Portfolio Release)  
**Test Script:** `tests/verify_simulator.py`

This document applies a structured instrumentation V&V approach—requirement traceability, acceptance criteria, and automated evidence generation—to the simulated LSCI software modules.

---

## 1. Test Scope

- Mathematical correctness of temporal and spatial speckle contrast calculations.
- Inverse-square perfusion sensitivity (`1 / K²` increases monotonically as simulated flow increases).
- ROI cropping and display-to-original coordinate round-trip mapping.
- 2D linear-regression calibration accuracy on synthetic grid data (no hardware attached).
- Output file integrity (16-bit PNG, 8-bit preview, `.mat` struct keys, `.csv`, and `.docx` report creation).

---

## 2. Verification Test Matrix

| Test ID | Requirement | Test Procedure | Acceptance Criteria | Verification Method |
|---|---|---|---|---|
| **VT-01** | Output shape & dynamic range | Generate 30 synthetic frames (`192 × 256`) at baseline flow | Shape equals `(30, 192, 256)`, dtype `uint16`, values within `[0, 4095]` | Automated (`verify_simulator.py`) |
| **VT-02** | Contrast formula accuracy | Compute temporal `K` on a known constant + Gaussian-noise stack | Measured `K` matches theoretical `σ / μ` within `±0.02` | Automated (`verify_simulator.py`) |
| **VT-03** | Flow sensitivity trend | Compare mean `1 / K²` inside the simulated vessel across *Low*, *Baseline*, and *Stimulated* flow states | `Perfusion(Low) < Perfusion(Baseline) < Perfusion(Stimulated)` | Automated (`verify_simulator.py`) |
| **VT-04** | Spatial contrast validity | Run 5×5 spatial speckle contrast on one synthetic frame | Finite positive output, matching input `(H, W)` shape, zero `NaN`/`Inf` | Automated (`verify_simulator.py`) |
| **VT-05** | ROI coordinate mapping | Map cropped ROI pixel `(x, y)` back to full-frame and `mm` coordinates | Exact round-trip error `≤ 1e-9` mm | Automated (`verify_simulator.py`) |
| **VT-06** | Calibration regression accuracy | Fit `LinearRegression` on synthetic 3×3 grid with small measurement jitter | Holdout/fit `RMSE < 0.5°` and `R² > 0.99` | Automated (`verify_simulator.py`) |
| **VT-07** | Line profile extraction | Extract horizontal profile across the simulated vessel centerline | Returned distance and intensity arrays have identical non-zero length and finite values | Automated (`verify_simulator.py`) |
| **VT-08** | Export integrity | Write `.png` (8-bit & 16-bit), `.mat`, `.csv`, and `.docx` report to a temp directory | All files exist, are non-empty, and `.mat` contains `speckle_contrast` and `perfusion_index` keys | Automated (`verify_simulator.py`) |

---

## 3. Running Verification

```bash
python tests/verify_simulator.py
```

The script prints a `PASS` / `FAIL` summary table and exits with code `0` when all verification tests pass.
