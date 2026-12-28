"""Fine-grid FFT convolution shared by the FPA engine (M4).

Peak kernels are built on a uniform local 2theta grid (``uniform_grid``), each
area-normalised, then convolved together with :func:`convolve`. Convolution on a
uniform grid is the discrete sum scaled by the step, which preserves unit area.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.signal import fftconvolve


def uniform_grid(half_width: float, step: float) -> np.ndarray:
    """Symmetric grid ``[-half_width, +half_width]`` with spacing ~``step`` (odd length)."""
    n = int(math.ceil(half_width / step))
    return np.arange(-n, n + 1) * step


def area(y: np.ndarray, step: float) -> float:
    """Discrete integral of ``y`` on a uniform grid of spacing ``step``."""
    return float(np.sum(y) * step)


def normalize_area(y: np.ndarray, step: float) -> np.ndarray:
    """Scale ``y`` to unit area on a uniform grid; a zero signal is returned as-is."""
    a = area(y, step)
    if a <= 0:
        return y
    return y / a


def convolve(y1: np.ndarray, y2: np.ndarray, step: float) -> np.ndarray:
    """Area-preserving convolution of two profiles on the same uniform grid.

    Returns a result of the same length as ``y1`` (centre-aligned), scaled by
    ``step`` so that convolving two unit-area inputs yields a unit-area output.
    """
    full = fftconvolve(y1, y2, mode="full") * step
    # keep the central len(y1) samples so the output stays on y1's grid
    n1 = y1.size
    start = (y2.size - 1) // 2
    return full[start : start + n1]
