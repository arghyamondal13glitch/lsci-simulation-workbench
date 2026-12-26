# LSCI Simulation & Calibration Workbench

**Hardware-Free Python Simulator for Laser Speckle Contrast Imaging (LSCI), Beam-Steering Calibration Regression, Architecture Documentation & V&V Verification**

> **Confidentiality Notice:** This repository is a **100% original, hardware-free software simulation** built for portfolio and educational demonstration. It contains **no** proprietary laboratory code, vendor SDK files, hardware register maps, or experimental animal data.

---

## Overview

Laser Speckle Contrast Imaging (LSCI) measures relative blood flow by quantifying how rapidly a coherent laser interference pattern blurs over an exposure window:

$$K = \frac{\sigma}{\langle I \rangle}, \qquad \text{Perfusion Index} \propto \frac{1}{K^2}$$

Faster scatterer motion (e.g., increased blood flow in a vessel) blurs the speckle pattern more strongly, reducing local contrast $K$ and increasing $1 / K^2$.

This workbench reproduces the core **algorithmic, calibration, GUI, and verification workflows** of a modular multi-process LSCI platform entirely on synthetic data:

- **Synthetic 12-bit speckle stack generator** modeling static tissue background plus a branching blood vessel with configurable flow states (*Dark*, *Low*, *Baseline*, *Stimulated*).
- **Temporal and spatial speckle contrast** computation (`K = σ / ⟨I⟩` and `1 / K²` perfusion map with `viridis` colormap and C-axis scaling).
- **ROI-aware coordinate mapping** (`px ↔ mm`) and **2D Linear Regression calibration** mapping synthetic image coordinates to synthetic beam-steering mirror angles (MAE, RMSE, $R^2$).
- **Dual-panel desktop GUI** (`Tkinter` + `Matplotlib`) with live raw preview, false-color speckle contrast view, C-axis slider, ROI controls, and line-profile plotting.
- **Automated reporting** — exports 16-bit & 8-bit PNGs, `.csv` summary, `.npz` (or `.mat` when SciPy is installed), timing metrics, and a formatted `.docx` verification report.
- **V&V test suite** (`tests/verify_simulator.py`) traceable to [`docs/VERIFICATION_TEST_PLAN.md`](docs/VERIFICATION_TEST_PLAN.md).

---

## Quick Start

```bash
pip install -r requirements.txt
```

### 1. Run the automated demo (headless)
```bash
python run_demo.py
```
Generates synthetic Dark / Baseline / Stimulated captures, fits a synthetic 3×3 calibration grid, prints metrics, and saves plots and reports to `outputs/`.

### 2. Launch the interactive desktop GUI
```bash
python lsci_gui.py
```

### 3. Run the V&V verification suite
```bash
python tests/verify_simulator.py
```

---

## Repository Structure

```text
lsci-simulation-workbench/
├── lsci_core.py                    # Synthetic speckle engine & contrast algorithms
├── calibration.py                  # ROI px/mm mapping & 2D linear regression calibration
├── reporting.py                    # Line profile & PNG/CSV/MAT/NPZ/DOCX export helpers
├── run_demo.py                     # End-to-end headless simulation sweep
├── lsci_gui.py                     # Hardware-free Tkinter + Matplotlib desktop GUI
├── tests/
│   └── verify_simulator.py         # Automated V&V checks (VT-01 through VT-08)
├── docs/
│   ├── ARCHITECTURE.md             # Generic decoupled multi-process architecture (Mermaid)
│   └── VERIFICATION_TEST_PLAN.md   # V&V requirements & acceptance criteria matrix
├── requirements.txt
├── .gitignore
└── LICENSE                         # MIT License (original simulation code)
```

---

## Documentation

- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — Modular multi-process architecture and data-flow sequence diagram.
- [`docs/VERIFICATION_TEST_PLAN.md`](docs/VERIFICATION_TEST_PLAN.md) — Structured V&V test matrix mapped directly to `tests/verify_simulator.py`.

---

## Dependencies

Core runtime requires only `numpy`, `matplotlib`, `Pillow`, and `python-docx` (plus stdlib `tkinter`). Optional packages `scikit-learn` and `scipy` are used automatically when installed (for `LinearRegression` and MATLAB `.mat` export, with identical NumPy least-squares and `.npz` fallbacks built in).

---

## Author

**Arghya Mondal** — Electrical & Laser Technology Engineer  
[LinkedIn](https://www.linkedin.com/in/arghyamonelecengg) · arghyamondal13@gmail.com
