"""Hardware-free synthetic Laser Speckle Contrast Imaging (LSCI) core module.

Generates 12-bit-range synthetic frame stacks representing static tissue and a
branching vessel network with tunable relative flow speed, then computes
temporal and spatial speckle contrast (K = std / mean) and perfusion index
(1 / K^2). No vendor SDKs or hardware are required.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


MAX_12BIT = 4095.0


@dataclass(frozen=True)
class SimulationConfig:
    """Parameters governing a synthetic LSCI frame stack."""

    height: int = 192
    width: int = 256
    num_frames: int = 30
    mean_intensity: float = 2200.0
    dark_offset: float = 120.0
    read_noise_std: float = 18.0
    exposure_scale: float = 1.0
    flow_state: str = "baseline"  # "dark", "low", "baseline", "stimulated"
    seed: int = 42


def build_vessel_mask(height: int, width: int) -> np.ndarray:
    """Create a smooth synthetic vessel-network mask in [0, 1].

    Includes a main diagonal trunk and two secondary branches to emulate a
    simplified microvascular field of view.
    """
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float64)
    ny = yy / max(height - 1, 1)
    nx = xx / max(width - 1, 1)

    # Main vessel trunk (curved sigmoid-like path)
    trunk_center = 0.48 + 0.14 * np.sin(2.0 * np.pi * nx - 0.6)
    trunk_dist = np.abs(ny - trunk_center)
    trunk = np.exp(-0.5 * (trunk_dist / 0.045) ** 2)

    # Upper branch
    b1_center = trunk_center - 0.28 * np.clip(nx - 0.32, 0.0, 1.0)
    b1_active = (nx >= 0.32).astype(np.float64)
    b1 = b1_active * np.exp(-0.5 * ((ny - b1_center) / 0.025) ** 2)

    # Lower branch
    b2_center = trunk_center + 0.32 * np.clip(nx - 0.50, 0.0, 1.0)
    b2_active = (nx >= 0.50).astype(np.float64)
    b2 = b2_active * np.exp(-0.5 * ((ny - b2_center) / 0.022) ** 2)

    return np.clip(np.maximum.reduce([trunk, 0.85 * b1, 0.8 * b2]), 0.0, 1.0)


def _flow_multiplier(flow_state: str) -> float:
    """Return temporal speckle-blurring factor for a named physiological state."""
    state_map = {
        "dark": 0.0,
        "low": 0.45,
        "baseline": 1.0,
        "stimulated": 1.85,
    }
    if flow_state not in state_map:
        raise ValueError(
            f"Unsupported flow_state '{flow_state}'. Choose from {sorted(state_map)}."
        )
    return state_map[flow_state]


def generate_synthetic_stack(config: SimulationConfig) -> tuple[np.ndarray, np.ndarray]:
    """Generate a synthetic 12-bit uint16 LSCI image stack and vessel mask.

    Physics intuition modeled:
    - Background tissue exhibits mostly static speckle (higher temporal K).
    - Vessel pixels exhibit stronger frame-to-frame decorrelation (lower K,
      higher 1/K^2) as flow_state increases from low -> baseline -> stimulated.
    - Dark state produces dark offset plus Gaussian sensor read noise only.
    """
    rng = np.random.default_rng(config.seed)
    mask = build_vessel_mask(config.height, config.width)

    if config.flow_state == "dark":
        dark_stack = config.dark_offset + rng.normal(
            0.0, config.read_noise_std, size=(config.num_frames, config.height, config.width)
        )
        return np.clip(np.rint(dark_stack), 0, MAX_12BIT).astype(np.uint16), mask

    flow_factor = _flow_multiplier(config.flow_state)

    # Static speckle pattern representing non-moving scatterers
    static_speckle = rng.normal(0.0, 0.30, size=(config.height, config.width))
    # Dynamic temporal modulation stronger inside vessels and at higher flow
    base_mean = np.clip(config.mean_intensity * config.exposure_scale, 200.0, 3600.0)
    # Effective temporal contrast fraction (smaller = faster flow = more blurring)
    vessel_k = np.clip(0.24 / (1.0 + 0.9 * flow_factor), 0.04, 0.35)
    tissue_k = np.clip(0.26 / (1.0 + 0.12 * flow_factor), 0.12, 0.35)
    target_k = tissue_k * (1.0 - mask) + vessel_k * mask

    # Slight vascular absorption so raw intensity subtly outlines vessels
    intensity_map = base_mean * (1.0 - 0.12 * mask) + config.dark_offset

    # Generate correlated static + frame-varying speckle fluctuations
    dynamic_noise = rng.normal(0.0, 1.0, size=(config.num_frames, config.height, config.width))
    # Small fraction of shared static texture so spatial views show speckle grain
    raw = (
        intensity_map[None, :, :] * (1.0 + 0.08 * static_speckle[None, :, :] + target_k[None, :, :] * dynamic_noise)
        + rng.normal(0.0, config.read_noise_std, size=(config.num_frames, config.height, config.width))
    )
    stack = np.clip(np.rint(raw), 0, MAX_12BIT).astype(np.uint16)
    return stack, mask


def compute_temporal_contrast(stack: np.ndarray, epsilon: float = 1e-6) -> np.ndarray:
    """Compute temporal speckle contrast K = std / (mean + epsilon) across axis 0."""
    if stack.ndim != 3 or stack.shape[0] < 2:
        raise ValueError("stack must be a 3D array with at least 2 frames along axis 0.")
    data = stack.astype(np.float64)
    mean = np.mean(data, axis=0)
    std = np.std(data, axis=0, ddof=0)
    return std / (mean + epsilon)


def compute_perfusion_index(
    contrast_map: np.ndarray, c_axis_scale: float = 1.0, epsilon: float = 1e-6
) -> np.ndarray:
    """Compute relative perfusion index (1 / K^2) * c_axis_scale."""
    return (1.0 / np.square(np.maximum(contrast_map.astype(np.float64), epsilon))) * float(
        c_axis_scale
    )


def _uniform_box_mean(arr: np.ndarray, window: int) -> np.ndarray:
    """Fast pure-NumPy 2D box mean using integral images with edge padding."""
    pad = window // 2
    padded = np.pad(arr.astype(np.float64), pad_width=pad, mode="edge")
    cs = np.pad(padded, ((1, 0), (1, 0)), mode="constant", constant_values=0.0)
    cs = cs.cumsum(axis=0).cumsum(axis=1)
    h, w = arr.shape
    total = (
        cs[window : window + h, window : window + w]
        - cs[0:h, window : window + w]
        - cs[window : window + h, 0:w]
        + cs[0:h, 0:w]
    )
    return total / float(window * window)


def compute_spatial_contrast(frame: np.ndarray, window: int = 5, epsilon: float = 1e-6) -> np.ndarray:
    """Compute local spatial speckle contrast K = std / mean using an odd box window."""
    if frame.ndim != 2:
        raise ValueError("frame must be a 2D array.")
    if window < 3 or window % 2 == 0:
        raise ValueError("window must be an odd integer >= 3.")
    arr = frame.astype(np.float64)
    mean = _uniform_box_mean(arr, window)
    mean_sq = _uniform_box_mean(np.square(arr), window)
    variance = np.maximum(mean_sq - np.square(mean), 0.0)
    return np.sqrt(variance) / (mean + epsilon)
