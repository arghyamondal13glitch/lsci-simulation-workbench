"""Interactive hardware-free desktop GUI for the LSCI Simulation Workbench.

Uses Tkinter and Matplotlib to demonstrate dual-panel live/speckle viewing,
C-axis scaling, ROI cropping, flow-state selection, linear-regression
calibration readout, and one-click report export without any hardware attached.
"""

from __future__ import annotations

from pathlib import Path
import tkinter as tk
from tkinter import messagebox, ttk
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import numpy as np

from calibration import BeamSteeringCalibrationModel, ROIConfig, generate_synthetic_grid
from lsci_core import (
    SimulationConfig,
    compute_perfusion_index,
    compute_temporal_contrast,
    generate_synthetic_stack,
)
from reporting import extract_line_profile, save_docx_report


class SimulatedLSCIGUI:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("LSCI Simulation & Calibration Workbench (Hardware-Free)")
        self.root.geometry("1120x660")

        self.flow_var = tk.StringVar(value="baseline")
        self.frames_var = tk.IntVar(value=25)
        self.caxis_var = tk.DoubleVar(value=1.0)
        self.roi_var = tk.BooleanVar(value=False)
        self.status_var = tk.StringVar(value="Ready — synthetic mode (no hardware required)")

        self.raw_frame: np.ndarray | None = None
        self.contrast_map: np.ndarray | None = None

        self._build_ui()
        self.run_simulation()

    def _build_ui(self) -> None:
        controls = ttk.LabelFrame(self.root, text="Simulation Controls", padding=10)
        controls.pack(side=tk.LEFT, fill=tk.Y, padx=8, pady=8)

        ttk.Label(controls, text="Flow State:").pack(anchor=tk.W, pady=(2, 0))
        ttk.Combobox(
            controls,
            textvariable=self.flow_var,
            values=["dark", "low", "baseline", "stimulated"],
            state="readonly",
            width=18,
        ).pack(fill=tk.X, pady=4)

        ttk.Label(controls, text="Frames per Stack:").pack(anchor=tk.W, pady=(8, 0))
        ttk.Spinbox(controls, from_=5, to=80, textvariable=self.frames_var, width=16).pack(
            fill=tk.X, pady=4
        )

        ttk.Label(controls, text="C-Axis Scale (1/K²):").pack(anchor=tk.W, pady=(8, 0))
        ttk.Scale(
            controls,
            from_=0.2,
            to=2.0,
            variable=self.caxis_var,
            command=lambda _v: self._refresh_plots(),
        ).pack(fill=tk.X, pady=4)

        ttk.Checkbutton(
            controls,
            text="Apply Center ROI (64..192, 48..144)",
            variable=self.roi_var,
            command=self._refresh_plots,
        ).pack(anchor=tk.W, pady=8)

        ttk.Button(controls, text="Generate Synthetic Stack", command=self.run_simulation).pack(
            fill=tk.X, pady=4
        )
        ttk.Button(controls, text="Run 3x3 Calibration Fit", command=self.run_calibration).pack(
            fill=tk.X, pady=4
        )
        ttk.Button(controls, text="Export DOCX Report", command=self.export_report).pack(
            fill=tk.X, pady=4
        )

        self.cal_label = ttk.Label(controls, text="Calibration: not run", wraplength=210)
        self.cal_label.pack(anchor=tk.W, pady=(14, 4))

        # Plot area
        self.fig = Figure(figsize=(8.2, 5.6), dpi=100)
        self.ax_raw = self.fig.add_subplot(121)
        self.ax_perf = self.fig.add_subplot(122)
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.root)
        self.canvas.get_tk_widget().pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=8, pady=8)

        status = ttk.Label(self.root, textvariable=self.status_var, relief=tk.SUNKEN, anchor=tk.W)
        status.pack(side=tk.BOTTOM, fill=tk.X)

    def run_simulation(self) -> None:
        cfg = SimulationConfig(
            flow_state=self.flow_var.get(),
            num_frames=int(self.frames_var.get()),
            seed=42,
        )
        stack, _ = generate_synthetic_stack(cfg)
        self.raw_frame = stack[0]
        self.contrast_map = compute_temporal_contrast(stack)
        self._refresh_plots()
        self.status_var.set(
            f"Simulated {cfg.num_frames} frames | state={cfg.flow_state} | mean K={np.mean(self.contrast_map):.4f}"
        )

    def _refresh_plots(self) -> None:
        if self.raw_frame is None or self.contrast_map is None:
            return
        raw = self.raw_frame
        perf = compute_perfusion_index(self.contrast_map, c_axis_scale=self.caxis_var.get())
        if self.roi_var.get():
            roi = ROIConfig(64, 48, 192, 144)
            raw = roi.crop(raw)
            perf = roi.crop(perf)

        self.ax_raw.clear()
        self.ax_raw.imshow(raw, cmap="gray")
        self.ax_raw.set_title("Live Raw Preview (12-bit synthetic)")
        self.ax_raw.axis("off")

        self.ax_perf.clear()
        self.ax_perf.imshow(perf, cmap="viridis")
        self.ax_perf.set_title(f"Speckle Perfusion (1/K² × {self.caxis_var.get():.2f})")
        self.ax_perf.axis("off")

        self.fig.tight_layout()
        self.canvas.draw_idle()

    def run_calibration(self) -> dict[str, float]:
        pts, angles = generate_synthetic_grid()
        model = BeamSteeringCalibrationModel()
        metrics = model.fit(pts, angles)
        self.cal_label.config(
            text=(
                f"Calibration ({model.backend_}):\n"
                f"MAE: {metrics['mae_deg']:.4f}°\n"
                f"RMSE: {metrics['rmse_deg']:.4f}°\n"
                f"R²: {metrics['r2']:.5f}"
            )
        )
        return metrics

    def export_report(self) -> None:
        if self.contrast_map is None:
            return
        perf = compute_perfusion_index(self.contrast_map, c_axis_scale=self.caxis_var.get())
        cal_metrics = self.run_calibration()
        _, _, profile_stats = extract_line_profile(perf, (128, 25), (128, 170))
        out_path = Path(__file__).resolve().parent / "outputs" / "gui_session_report.docx"
        save_docx_report(
            title="Simulated LSCI GUI Session Report",
            summary_rows=[
                {
                    "flow_state": self.flow_var.get(),
                    "frames": int(self.frames_var.get()),
                    "mean_K": float(np.mean(self.contrast_map)),
                    "mean_1_over_K2": float(np.mean(perf)),
                }
            ],
            calibration_metrics=cal_metrics,
            profile_stats=profile_stats,
            output_path=out_path,
        )
        messagebox.showinfo("Report Exported", f"Saved report to:\n{out_path}")


if __name__ == "__main__":
    app_root = tk.Tk()
    SimulatedLSCIGUI(app_root)
    app_root.mainloop()
