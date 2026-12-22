"""Low-rank image reconstruction adapted from an SVD exercise.

The returned array is floating point. The factor count is theoretical and
does not represent an encoded file size or account for element dtype.
"""

import numpy as np


def reconstruct_image(image, rank):
    array = np.asarray(image)
    if array.ndim != 3 or array.shape[2] != 3 or min(array.shape[:2]) == 0:
        raise ValueError("image must have non-empty height, width, and three channels")
    if type(rank) is not int or not 1 <= rank <= min(array.shape[:2]):
        raise ValueError("rank must be an integer between 1 and min(height, width)")
    if not np.issubdtype(array.dtype, np.number) or not np.isfinite(array).all():
        raise ValueError("image must contain finite numeric values")
    result = []
    for channel in range(3):
        u, s, vt = np.linalg.svd(array[:, :, channel], full_matrices=False)
        result.append((u[:, :rank] * s[:rank]) @ vt[:rank, :])
    return np.stack(result, axis=2)


def factor_element_ratio(height, width, rank):
    """Count SVD factor elements relative to RGB pixel elements, not bytes."""
    if any(type(x) is not int for x in (height, width, rank)):
        raise ValueError("dimensions and rank must be integers")
    if height < 1 or width < 1 or not 1 <= rank <= min(height, width):
        raise ValueError("dimensions and rank must be positive and rank in range")
    return rank * (height + width + 1) / (height * width)
