"""Pure spatial helpers (no ML, no hardware) so they are easy to unit test."""
import math
from typing import Optional, Sequence, Tuple

import numpy as np

from . import config


def focal_from_hfov(width_px: float, hfov_deg: float) -> float:
    """Focal length in pixels from image width and horizontal field of view."""
    if not 0 < hfov_deg < 180:
        raise ValueError("hfov_deg must be between 0 and 180")
    return (width_px / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)


def bearing_deg(cx: float, fx: float, tx: float) -> float:
    """Horizontal angle from the camera axis. Negative = left, positive = right."""
    return math.degrees(math.atan2(cx - tx, fx))


def direction_word(angle: float) -> str:
    if angle < -50:
        return "far left"
    if angle < -15:
        return "on your left"
    if angle <= 15:
        return "ahead"
    if angle <= 50:
        return "on your right"
    return "far right"


def box_depth(depth_map: np.ndarray, box_xyxy: Sequence[float], rgb_shape: Tuple[int, ...]) -> Optional[float]:
    """Median depth (m) in the central 50% of a box.

    The depth map is lower resolution than the RGB image, so box coordinates are rescaled.
    Returns None when there is no valid depth (NaN, zero or too close to be real).
    """
    x1, y1, x2, y2 = box_xyxy
    sx = depth_map.shape[1] / rgb_shape[1]
    sy = depth_map.shape[0] / rgb_shape[0]
    w, h = x2 - x1, y2 - y1
    cx1, cx2 = int((x1 + 0.25 * w) * sx), int((x2 - 0.25 * w) * sx)
    cy1, cy2 = int((y1 + 0.25 * h) * sy), int((y2 - 0.25 * h) * sy)
    patch = depth_map[max(cy1, 0):max(cy2, cy1 + 1), max(cx1, 0):max(cx2, cx1 + 1)]
    patch = patch[np.isfinite(patch) & (patch > 0.1)]
    return float(np.median(patch)) if patch.size else None


def closing_speed(history: Sequence[Tuple[float, float]]) -> Optional[float]:
    """Closing speed in m/s from [(time_s, distance_m), ...]; positive = getting closer.

    Returns None until there are enough samples spanning enough time to be trustworthy.
    """
    if len(history) < config.MIN_HISTORY_SAMPLES:
        return None
    t0, d0 = history[0]
    t1, d1 = history[-1]
    dt = t1 - t0
    if dt <= config.MIN_HISTORY_SECONDS:
        return None
    return (d0 - d1) / dt
