# Architecture Overview — Simulated LSCI Workbench

This document illustrates the software architecture of a **modular, decoupled, multi-process optical imaging control and analysis platform**, paired with how this hardware-free simulation workbench maps each subsystem to a runnable software module.

> **Confidentiality notice:** This diagram and codebase are completely original, generic, and hardware-free. No proprietary laboratory code, vendor SDK files, or hardware register maps are included.

---

## 1. Reference Platform Architecture (Generic Conceptual View)

In a physical biomedical optical instrumentation setup, keeping camera acquisition isolated from the user interface prevents frame drops during heavy I/O, plotting, or serial communication.

```mermaid
flowchart LR
    subgraph UI["Main Process (Desktop GUI & Coordinator)"]
        A["Live Preview &<br/>Speckle Contrast View"]
        B["ROI & Scale<br/>Coordinate Mapper"]
        C["Calibration Manager<br/>(Linear Regression Fit)"]
        D["Multi-Exposure Sweep<br/>& Timing Logger"]
        E["Intensity Profile &<br/>Report Exporter"]
    end

    subgraph IPC["Inter-Process Queues"]
        Q1["Command Queue"]
        Q2["Frame / Data Queue"]
    end

    subgraph ACQ["Worker Process (Acquisition Isolation)"]
        W["Camera / Simulator Loop<br/>(Exposure & Frame Stack)"]
    end

    subgraph HW["Simulated or Hardware Interfaces (Abstracted)"]
        H1["Beam Steering Stage<br/>(X/Y Angle Interface)"]
        H2["Sample Positioning<br/>& Focus Interface"]
        H3["Power / Peripheral<br/>& Sync Trigger Interface"]
    end

    UI --> Q1 --> W
    W --> Q2 --> UI
    C --> H1
    D --> H2
    D --> H3
```

---

## 2. How This Repository Implements Each Module

| Module | File | Responsibility |
|---|---|---|
| **Synthetic Speckle Engine** | `lsci_core.py` | Generates 12-bit-range synthetic moving-scatterer stacks with configurable vessel flow regions; computes temporal contrast $K = \sigma / \langle I \rangle$, spatial window contrast, and perfusion index $1 / K^2$. |
| **Calibration & Coordinate Mapper** | `calibration.py` | Converts display/ROI pixel coordinates back to full-frame physical coordinates (`px/mm`) and fits a 2D ordinary least-squares `LinearRegression` model mapping image points to synthetic beam-steering angles, reporting MAE, RMSE, and $R^2$. |
| **Intensity Profiler & Exporter** | `reporting.py` | Extracts line intensity profiles across raw or contrast maps, exports 16-bit/8-bit PNG images, MATLAB-compatible `.mat` files, CSV summaries, timing tables, and formatted `.docx` session reports. |
| **Interactive Desktop GUI** | `lsci_gui.py` | Tkinter + Matplotlib desktop preview with live/speckle dual views, ROI toggle, C-axis contrast slider, vessel flow slider, line-profile plot, and one-click verification report export. |
| **Headless Demo Runner** | `run_demo.py` | Runs an end-to-end simulated acquisition sweep (dark / baseline / stimulated flow states), fits a synthetic 3×3 calibration grid, and saves plots, `.mat`, `.csv`, and `.docx` artifacts to `outputs/`. |
| **Verification Suite** | `tests/verify_simulator.py` | Automated checks covering mathematical contrast invariants, ROI offset accuracy, calibration residual limits, and output file integrity. |

---

## 3. Data Flow (Single Simulated Sweep)

```mermaid
sequenceDiagram
    participant User as Operator / run_demo.py
    participant Engine as SyntheticSpeckleGenerator
    participant Proc as Contrast Processor
    participant Cal as GalvoCalibrationModel
    participant Rep as ReportExporter

    User->>Engine: Request N frames (exposure, flow state, noise)
    Engine-->>Proc: 3D stack (N × H × W, float/uint16)
    Proc->>Proc: Compute temporal K = σ / (⟨I⟩ + ε) and 1/K² map
    User->>Cal: Fit synthetic 3×3 image-to-angle pairs
    Cal-->>User: Predicted angles + MAE / RMSE / R²
    User->>Rep: Save PNG (8-bit & 16-bit), MAT, CSV, DOCX
    Rep-->>User: Timestamped output directory + timing metrics
```
