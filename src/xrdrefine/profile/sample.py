"""Sample broadening: crystallite size and microstrain (M4).

Isotropic size broadening is Lorentzian with FWHM following the Scherrer law
(width proportional to 1/cos(theta)); microstrain broadening is Gaussian with
FWHM proportional to tan(theta). Both are returned in **degrees 2theta** and
feed either the pseudo-Voigt (as Caglioti Y and strain terms) or the FPA
convolution (as an explicit Voigt kernel).

References (docs/THEORY.md): Scherrer (1918); Stokes & Wilson (1944) for strain.
"""

from __future__ import annotations

import math

import numpy as np

_RAD2DEG = 180.0 / math.pi


def size_fwhm_deg(
    two_theta_deg, size_nm: float, wavelength_a: float, *, shape_factor: float = 0.9
) -> np.ndarray:
    """Lorentzian size-broadening FWHM (deg 2theta) from the Scherrer law.

    FWHM(2theta) = (180/pi) * K * lambda / (L cos(theta)), with crystallite size
    ``L`` in nm (converted to Angstrom) and ``lambda`` in Angstrom.
    """
    if size_nm <= 0:
        raise ValueError("size_nm must be positive")
    size_a = size_nm * 10.0
    theta = np.radians(np.asarray(two_theta_deg, dtype=float) / 2.0)
    return _RAD2DEG * shape_factor * wavelength_a / (size_a * np.cos(theta))


def strain_fwhm_deg(two_theta_deg, strain: float, *, coefficient: float = 4.0) -> np.ndarray:
    """Gaussian microstrain-broadening FWHM (deg 2theta).

    FWHM(2theta) = (180/pi) * coefficient * strain * tan(theta), where ``strain``
    is the dimensionless root-mean-square strain and the default coefficient 4
    is the common Stokes-Wilson convention (FWHM basis).
    """
    if strain < 0:
        raise ValueError("strain must be non-negative")
    theta = np.radians(np.asarray(two_theta_deg, dtype=float) / 2.0)
    return _RAD2DEG * coefficient * strain * np.tan(theta)


def size_strain_voigt_fwhm(
    two_theta_deg,
    *,
    size_nm: float | None,
    strain: float | None,
    wavelength_a: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(gaussian_fwhm, lorentzian_fwhm)`` for the sample contribution.

    Size -> Lorentzian, strain -> Gaussian; either may be ``None`` (absent).
    """
    tt = np.asarray(two_theta_deg, dtype=float)
    fl = size_fwhm_deg(tt, size_nm, wavelength_a) if size_nm else np.zeros_like(tt)
    fg = strain_fwhm_deg(tt, strain) if strain else np.zeros_like(tt)
    return fg, fl
