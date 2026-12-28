"""Background model: Chebyshev polynomial + optional 1/x term + amorphous humps (M5).

The Chebyshev polynomial is evaluated on 2theta mapped to [-1, 1] over the fitted
range (the standard numerically-stable basis). The optional 1/(2theta) term
captures the low-angle rise (air scatter / beam stop); amorphous humps are broad
Gaussians for glassy content.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.polynomial import chebyshev as _cheb

from ..refine.parameters import Parameter


@dataclass(slots=True)
class Hump:
    """A broad amorphous background hump (Gaussian in 2theta)."""

    height: Parameter
    center: Parameter
    fwhm: Parameter

    def parameters(self, prefix: str):
        yield f"{prefix}.height", self.height
        yield f"{prefix}.center", self.center
        yield f"{prefix}.fwhm", self.fwhm


@dataclass(slots=True)
class Background:
    """Chebyshev background with optional 1/x term and amorphous humps."""

    coeffs: list[Parameter] = field(default_factory=list)
    one_over_x: Parameter | None = None
    humps: list[Hump] = field(default_factory=list)
    _range: tuple[float, float] | None = None

    @classmethod
    def chebyshev(cls, order: int, *, value: float = 0.0) -> Background:
        """A Chebyshev background of the given order, all coefficients refinable."""
        coeffs = [Parameter(value=value if i else max(value, 1.0), vary=True)
                  for i in range(order + 1)]
        return cls(coeffs=coeffs)

    def set_range(self, lo: float, hi: float) -> None:
        """Fix the 2theta mapping window (called by the pattern model)."""
        self._range = (lo, hi)

    def _xmap(self, two_theta: np.ndarray) -> np.ndarray:
        lo, hi = self._range if self._range else (float(two_theta[0]), float(two_theta[-1]))
        if hi <= lo:
            return np.zeros_like(two_theta)
        return 2.0 * (two_theta - lo) / (hi - lo) - 1.0

    def evaluate(self, two_theta: np.ndarray) -> np.ndarray:
        two_theta = np.asarray(two_theta, dtype=float)
        y = np.zeros_like(two_theta)
        if self.coeffs:
            y = _cheb.chebval(self._xmap(two_theta), [c.value for c in self.coeffs])
        if self.one_over_x is not None:
            y = y + self.one_over_x.value / np.maximum(two_theta, 1e-6)
        for h in self.humps:
            y = y + _gaussian_hump(two_theta, h)
        return y

    def parameters(self, prefix: str = "background"):
        for i, c in enumerate(self.coeffs):
            yield f"{prefix}.cheb.{i}", c
        if self.one_over_x is not None:
            yield f"{prefix}.one_over_x", self.one_over_x
        for j, h in enumerate(self.humps):
            yield from h.parameters(f"{prefix}.hump.{j}")


def _gaussian_hump(two_theta: np.ndarray, h: Hump) -> np.ndarray:
    fwhm = max(h.fwhm.value, 1e-6)
    sigma = fwhm / 2.354820045
    return h.height.value * np.exp(-0.5 * ((two_theta - h.center.value) / sigma) ** 2)
