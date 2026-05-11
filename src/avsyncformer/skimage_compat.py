from __future__ import annotations

import numpy as np


def structural_similarity(image_a: np.ndarray, image_b: np.ndarray, channel_axis: int | None = None, data_range: float = 1.0) -> float:
    left = np.asarray(image_a, dtype=np.float32)
    right = np.asarray(image_b, dtype=np.float32)
    if channel_axis is not None and channel_axis != left.ndim - 1:
        left = np.moveaxis(left, channel_axis, -1)
        right = np.moveaxis(right, channel_axis, -1)
    mu_x = left.mean()
    mu_y = right.mean()
    sigma_x = ((left - mu_x) ** 2).mean()
    sigma_y = ((right - mu_y) ** 2).mean()
    sigma_xy = ((left - mu_x) * (right - mu_y)).mean()
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    numerator = (2.0 * mu_x * mu_y + c1) * (2.0 * sigma_xy + c2)
    denominator = (mu_x ** 2 + mu_y ** 2 + c1) * (sigma_x + sigma_y + c2)
    return float(numerator / max(denominator, 1e-8))

