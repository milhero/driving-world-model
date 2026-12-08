"""Image metrics of the test bench."""

from __future__ import annotations

import numpy as np

PSNR_CAP = 100.0  # value for identical images, and the upper limit otherwise


def psnr_per_image(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Peak signal-to-noise ratio in decibels for every image of two stacks.

    ``a`` and ``b`` are uint8 arrays of the same shape ``(..., height, width,
    channels)``. The result has the leading axes. The peak is 255. Identical
    images give ``PSNR_CAP``, and no value exceeds it.
    """
    a, b = np.asarray(a), np.asarray(b)
    if a.dtype != np.uint8 or b.dtype != np.uint8:
        raise ValueError(f"psnr expects uint8 images, got {a.dtype} and {b.dtype}")
    if a.shape != b.shape or a.ndim < 3:
        raise ValueError(f"psnr expects two image stacks of one shape, got {a.shape}, {b.shape}")
    diff = a.astype(np.int32) - b.astype(np.int32)
    mse = (diff * diff).mean(axis=(-3, -2, -1), dtype=np.float64)
    differs = mse > 0.0
    value = 10.0 * np.log10(255.0**2 / np.where(differs, mse, 1.0))
    return np.where(differs, np.minimum(value, PSNR_CAP), PSNR_CAP)


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    """Peak signal-to-noise ratio of two uint8 images, see ``psnr_per_image``."""
    return float(psnr_per_image(a, b))
