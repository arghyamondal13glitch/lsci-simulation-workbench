"""ROI coordinate mapping and synthetic 2D linear-regression calibration.

Demonstrates pixel-to-millimeter scaling with ROI offsets and ordinary
least-squares mapping from image pixel coordinates to synthetic beam-steering
mirror angles. Uses scikit-learn's LinearRegression when installed and falls
back cleanly to NumPy's identical least-squares solver otherwise.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

try:
    from sklearn.linear_model import LinearRegression  # type: ignore
except ImportError:
    LinearRegression = None


@dataclass(frozen=True)
class ROIConfig:
    """Axis-aligned Region of Interest in full-frame pixel coordinates."""

    x1: int
    y1: int
    x2: int
    y2: int
    pixels_per_mm: float = 40.0

    def validate(self, width: int, height: int) -> None:
        if not (0 <= self.x1 < self.x2 <= width and 0 <= self.y1 < self.y2 <= height):
            raise ValueError(
                f"Invalid ROI ({self.x1}, {self.y1}, {self.x2}, {self.y2}) "
                f"for frame size ({width}, {height})."
            )
        if self.pixels_per_mm <= 0:
            raise ValueError("pixels_per_mm must be positive.")

    def crop(self, image: np.ndarray) -> np.ndarray:
        h, w = image.shape[:2]
        self.validate(w, h)
        return image[self.y1 : self.y2, self.x1 : self.x2]

    def roi_to_full_px(self, x_roi: float, y_roi: float) -> tuple[float, float]:
        return x_roi + self.x1, y_roi + self.y1

    def full_px_to_mm(self, x_full: float, y_full: float) -> tuple[float, float]:
        return x_full / self.pixels_per_mm, y_full / self.pixels_per_mm

    def mm_to_roi_px(self, x_mm: float, y_mm: float) -> tuple[float, float]:
        return x_mm * self.pixels_per_mm - self.x1, y_mm * self.pixels_per_mm - self.y1


class BeamSteeringCalibrationModel:
    """2D linear regression mapping image (x, y) pixels to synthetic (angle_x, angle_y)."""

    def __init__(self) -> None:
        self.coef_: np.ndarray | None = None  # shape (2, 2)
        self.intercept_: np.ndarray | None = None  # shape (2,)
        self.backend_: str = "unfitted"

    def fit(self, image_points: np.ndarray, target_angles: np.ndarray) -> dict[str, float]:
        """Fit linear mapping and return MAE, RMSE, and R^2 fit metrics."""
        pts = np.asarray(image_points, dtype=np.float64)
        ang = np.asarray(target_angles, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[1] != 2 or ang.shape != pts.shape:
            raise ValueError("image_points and target_angles must both have shape (N, 2).")
        if pts.shape[0] < 3:
            raise ValueError("At least 3 calibration points are required.")

        if LinearRegression is not None:
            model = LinearRegression()
            model.fit(pts, ang)
            self.coef_ = np.asarray(model.coef_, dtype=np.float64)
            self.intercept_ = np.asarray(model.intercept_, dtype=np.float64)
            self.backend_ = "scikit-learn"
        else:
            design = np.column_stack([pts, np.ones(pts.shape[0])])
            sol, _, _, _ = np.linalg.lstsq(design, ang, rcond=None)
            self.coef_ = sol[:2, :].T
            self.intercept_ = sol[2, :]
            self.backend_ = "numpy-lstsq"

        preds = self.predict(pts)
        err = preds - ang
        mae = float(np.mean(np.abs(err)))
        rmse = float(np.sqrt(np.mean(np.square(err))))
        ss_res = float(np.sum(np.square(err)))
        ss_tot = float(np.sum(np.square(ang - np.mean(ang, axis=0))))
        r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 1.0
        return {"mae_deg": mae, "rmse_deg": rmse, "r2": r2}

    def predict(self, image_points: np.ndarray) -> np.ndarray:
        if self.coef_ is None or self.intercept_ is None:
            raise RuntimeError("Calibration model must be fitted before calling predict().")
        pts = np.asarray(image_points, dtype=np.float64)
        return pts @ self.coef_.T + self.intercept_


def generate_synthetic_grid(
    width: int = 256,
    height: int = 192,
    rows: int = 3,
    cols: int = 3,
    angle_jitter_deg: float = 0.08,
    seed: int = 7,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate synthetic calibration grid points and corresponding mirror angles."""
    rng = np.random.default_rng(seed)
    xs = np.linspace(width * 0.2, width * 0.8, cols)
    ys = np.linspace(height * 0.2, height * 0.8, rows)
    gx, gy = np.meshgrid(xs, ys)
    img_pts = np.column_stack([gx.ravel(), gy.ravel()])

    # Ideal affine optical steering relationship plus small measurement jitter
    angle_x = -8.0 + 0.062 * img_pts[:, 0] + 0.004 * img_pts[:, 1]
    angle_y = -6.0 - 0.003 * img_pts[:, 0] + 0.064 * img_pts[:, 1]
    target_angles = np.column_stack([angle_x, angle_y]) + rng.normal(
        0.0, angle_jitter_deg, size=img_pts.shape
    )
    return img_pts, target_angles
