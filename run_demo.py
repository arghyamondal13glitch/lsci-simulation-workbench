"""Headless end-to-end demo for the hardware-free LSCI Simulation Workbench.

Runs Dark / Low / Baseline / Stimulated synthetic captures, fits a synthetic
3x3 linear-regression beam-steering model, builds comparison figures, and
exports PNG, CSV, MAT/NPZ, and DOCX artifacts into outputs/.
"""

from __future__ import annotations

from pathlib import Path
import time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from calibration import BeamSteeringCalibrationModel, generate_synthetic_grid
from lsci_core import (
    SimulationConfig,
    compute_perfusion_index,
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


def run_demo(output_dir: Path | None = None) -> Path:
    out = output_dir or (Path(__file__).resolve().parent / "outputs")
    out.mkdir(parents=True, exist_ok=True)

    states = ["dark", "low", "baseline", "stimulated"]
    summary_rows: list[dict[str, object]] = []
    perfusion_maps: dict[str, np.ndarray] = {}
    baseline_raw: np.ndarray | None = None
    baseline_k: np.ndarray | None = None
    vessel_mask: np.ndarray | None = None

    for idx, state in enumerate(states):
        t0 = time.perf_counter()
        cfg = SimulationConfig(flow_state=state, seed=100 + idx)
        stack, mask = generate_synthetic_stack(cfg)
        k_map = compute_temporal_contrast(stack)
        perf_map = compute_perfusion_index(k_map)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        vessel_px = mask > 0.5
        bg_px = mask < 0.1
        summary_rows.append(
            {
                "flow_state": state,
                "frames": cfg.num_frames,
                "mean_vessel_K": float(np.mean(k_map[vessel_px])),
                "mean_bg_K": float(np.mean(k_map[bg_px])),
                "mean_vessel_1_over_K2": float(np.mean(perf_map[vessel_px])),
                "runtime_ms": elapsed_ms,
            }
        )
        perfusion_maps[state] = perf_map
        if state == "baseline":
            baseline_raw = stack[0]
            baseline_k = k_map
            vessel_mask = mask

    # Synthetic 3x3 calibration regression
    img_pts, target_angles = generate_synthetic_grid()
    cal_model = BeamSteeringCalibrationModel()
    cal_metrics = cal_model.fit(img_pts, target_angles)

    # Line profile across center of baseline perfusion map
    assert baseline_raw is not None and baseline_k is not None and vessel_mask is not None
    perf_base = perfusion_maps["baseline"]
    dist_mm, profile_vals, profile_stats = extract_line_profile(
        perf_base, start_xy=(128, 25), end_xy=(128, 170), num_samples=160
    )

    # Save raw & contrast imagery + bundle + CSV + DOCX
    save_png_16bit(baseline_raw, out / "baseline_raw_16bit.png")
    save_png_8bit(baseline_raw, out / "baseline_raw_8bit.png")
    save_png_16bit(perf_base, out / "baseline_perfusion_16bit.png")
    bundle_path = save_array_bundle(
        {
            "speckle_contrast": baseline_k,
            "perfusion_index": perf_base,
            "vessel_mask": vessel_mask,
        },
        out / "baseline_capture",
    )
    save_metrics_csv(summary_rows, out / "flow_state_summary.csv")
    save_docx_report(
        title="LSCI Simulation Workbench — Demo & Verification Summary",
        summary_rows=summary_rows,
        calibration_metrics=cal_metrics,
        profile_stats=profile_stats,
        output_path=out / "lsci_demo_report.docx",
    )

    # Visual figure: Raw + Low + Baseline + Stimulated perfusion comparison
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2), constrained_layout=True)
    axes[0, 0].imshow(baseline_raw, cmap="gray")
    axes[0, 0].set_title("Synthetic 12-bit Raw Frame (Baseline)")
    vmax = float(np.percentile(perfusion_maps["stimulated"], 99))
    for ax, st, title in [
        (axes[0, 1], "low", "Perfusion 1/K² — Low Flow"),
        (axes[1, 0], "baseline", "Perfusion 1/K² — Baseline Flow"),
        (axes[1, 1], "stimulated", "Perfusion 1/K² — Stimulated Flow"),
    ]:
        im = ax.imshow(perfusion_maps[st], cmap="viridis", vmin=0, vmax=vmax)
        ax.set_title(title)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    for ax in axes.ravel():
        ax.axis("off")
    fig.savefig(out / "lsci_flow_comparison.png", dpi=150)
    plt.close(fig)

    # Line profile figure
    fig2, ax2 = plt.subplots(figsize=(7.5, 3.6), constrained_layout=True)
    ax2.plot(dist_mm, profile_vals, color="#1f77b4", linewidth=1.8)
    ax2.set_title("Simulated Perfusion (1/K²) Line Profile Across Vessel (x = 128 px)")
    ax2.set_xlabel("Distance (mm)")
    ax2.set_ylabel("Perfusion Index (1/K²)")
    ax2.grid(True, alpha=0.3)
    fig2.savefig(out / "vessel_line_profile.png", dpi=150)
    plt.close(fig2)

    print("LSCI Simulation Demo Complete")
    print(f"Outputs saved to: {out}")
    print(f"Array bundle: {bundle_path.name}")
    print(f"Calibration backend: {cal_model.backend_} | metrics: {cal_metrics}")
    for row in summary_rows:
        print(row)
    return out


if __name__ == "__main__":
    run_demo()
