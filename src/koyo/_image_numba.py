"""Numba-jitted helpers used by `koyo.image`.

They live in a separate module so that `import koyo.image` doesn't have to import numba. `koyo.image` imports this
module lazily inside the functions that need it.
"""

from __future__ import annotations

import numba as nb
import numpy as np

__all__ = ["prepare_colocalization_images"]


@nb.njit(cache=True, inline="always")
def _median9(a: float, b: float, c: float, d: float, e: float, f: float, g: float, h: float, i: float) -> float:
    """Return the median of nine values using a fixed comparison network."""
    b, c = min(b, c), max(b, c)
    e, f = min(e, f), max(e, f)
    h, i = min(h, i), max(h, i)
    a, b = min(a, b), max(a, b)
    d, e = min(d, e), max(d, e)
    g, h = min(g, h), max(g, h)
    b, c = min(b, c), max(b, c)
    e, f = min(e, f), max(e, f)
    h, i = min(h, i), max(h, i)
    a, d = min(a, d), max(a, d)
    f, i = min(f, i), max(f, i)
    e, h = min(e, h), max(e, h)
    d, g = min(d, g), max(d, g)
    b, e = min(b, e), max(b, e)
    c, f = min(c, f), max(c, f)
    e, h = min(e, h), max(e, h)
    e, c = min(e, c), max(e, c)
    g, e = min(g, e), max(g, e)
    return min(e, c)


@nb.njit(cache=True, nogil=True)
def prepare_colocalization_images(images: np.ndarray) -> np.ndarray:
    """Apply the ColocML preprocessing to a stack of images and return unit-normalized flat vectors.

    Each image has its non-finite pixels set to zero, pixels below its median set to zero, a 3x3 median filter
    applied (edge pixels repeated, same as `scipy.ndimage.median_filter(mode="reflect")`) and is finally scaled to
    unit L2 norm. All-zero images stay zero.

    Parameters
    ----------
    images : np.ndarray
        C-contiguous float64 array with shape (n_images, height, width).

    Returns
    -------
    np.ndarray
        float64 array with shape (n_images, height * width).
    """
    count, height, width = images.shape
    out = np.empty((count, height, width), dtype=np.float64)
    image = np.empty((height, width), dtype=np.float64)
    for index in range(count):
        for y in range(height):
            for x in range(width):
                value = images[index, y, x]
                image[y, x] = value if np.isfinite(value) else 0.0
        threshold = np.median(image)
        for y in range(height):
            for x in range(width):
                if image[y, x] < threshold:
                    image[y, x] = 0.0
        for y in range(height):
            top, bottom = max(0, y - 1), min(height - 1, y + 1)
            for x in range(width):
                left, right = max(0, x - 1), min(width - 1, x + 1)
                out[index, y, x] = _median9(
                    image[top, left],
                    image[top, x],
                    image[top, right],
                    image[y, left],
                    image[y, x],
                    image[y, right],
                    image[bottom, left],
                    image[bottom, x],
                    image[bottom, right],
                )
        # scale by the maximum first so that squaring very large intensities cannot overflow
        scale = np.max(np.abs(out[index]))
        if scale > 0:
            squared_norm = 0.0
            for y in range(height):
                for x in range(width):
                    value = out[index, y, x] / scale
                    out[index, y, x] = value
                    squared_norm += value * value
            norm = np.sqrt(squared_norm)
            for y in range(height):
                for x in range(width):
                    out[index, y, x] /= norm
    return out.reshape((count, height * width))
