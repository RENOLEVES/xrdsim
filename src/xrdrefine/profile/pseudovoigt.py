"""TCH pseudo-Voigt profile with Caglioti widths (M4).

The Thompson-Cox-Hastings (TCH) pseudo-Voigt approximates a Voigt by mixing a
Gaussian and a Lorentzian of a *common* FWHM, with the mixing fraction eta fixed
by the Gaussian/Lorentzian width ratio. Angular dependence of the widths follows
the Caglioti relations.

All widths and positions are in **degrees 2theta**; profiles are area-normalised
to unit integral on the 2theta axis.

Reference (docs/THEORY.md): Thompson, Cox & Hastings (1987) J. Appl. Cryst. 20, 79.
"""

from __future__ import annotations

import math

import numpy as np

# sqrt(4 ln 2): FWHM = _FWHM_G_C * sigma for a Gaussian written with sigma.
_FOUR_LN2 = 4.0 * math.log(2.0)
_SQRT_4LN2_OVER_PI = math.sqrt(_FOUR_LN2 / math.pi)


def gaussian_fwhm(two_theta_deg, u: float, v: float, w: float, ig: float = 0.0) -> np.ndarray:
    """Caglioti Gaussian FWHM (deg 2theta).

    H_G^2 = U tan^2(theta) + V tan(theta) + W + IG / cos^2(theta)

    The ``IG`` term is an isotropic Gaussian size contribution (0 by default).
    """
    theta = np.radians(np.asarray(two_theta_deg, dtype=float) / 2.0)
    tan_t = np.tan(theta)
    cos_t = np.cos(theta)
    h2 = u * tan_t**2 + v * tan_t + w + ig / np.maximum(cos_t**2, 1e-12)
    return np.sqrt(np.maximum(h2, 0.0))


def lorentzian_fwhm(two_theta_deg, x: float, y: float) -> np.ndarray:
    """Caglioti/TCH Lorentzian FWHM (deg 2theta): H_L = X tan(theta) + Y / cos(theta).

    ``X`` is the strain (tan theta) term and ``Y`` the size (1/cos theta) term.
    """
    theta = np.radians(np.asarray(two_theta_deg, dtype=float) / 2.0)
    return x * np.tan(theta) + y / np.maximum(np.cos(theta), 1e-12)


def tch_fwhm_eta(fwhm_g, fwhm_l):
    """Combine Gaussian and Lorentzian FWHM into (total FWHM, eta) per TCH.

    Returns the common pseudo-Voigt FWHM and the Lorentzian mixing fraction eta.
    """
    fg = np.asarray(fwhm_g, dtype=float)
    fl = np.asarray(fwhm_l, dtype=float)
    f = (
        fg**5
        + 2.69269 * fg**4 * fl
        + 2.42843 * fg**3 * fl**2
        + 4.47163 * fg**2 * fl**3
        + 0.07842 * fg * fl**4
        + fl**5
    ) ** 0.2
    q = np.divide(fl, f, out=np.zeros_like(f), where=f > 0)
    eta = 1.36603 * q - 0.47719 * q**2 + 0.11116 * q**3
    return f, np.clip(eta, 0.0, 1.0)


def gaussian(two_theta, center: float, fwhm: float) -> np.ndarray:
    """Area-normalised Gaussian on a 2theta grid."""
    x = np.asarray(two_theta, dtype=float) - center
    return (_SQRT_4LN2_OVER_PI / fwhm) * np.exp(-_FOUR_LN2 * (x / fwhm) ** 2)


def lorentzian(two_theta, center: float, fwhm: float) -> np.ndarray:
    """Area-normalised Lorentzian on a 2theta grid."""
    x = np.asarray(two_theta, dtype=float) - center
    return (2.0 / (math.pi * fwhm)) / (1.0 + 4.0 * (x / fwhm) ** 2)


def pseudo_voigt(two_theta, center: float, fwhm: float, eta: float) -> np.ndarray:
    """Area-normalised TCH pseudo-Voigt = eta*L + (1-eta)*G, common FWHM."""
    return eta * lorentzian(two_theta, center, fwhm) + (1.0 - eta) * gaussian(
        two_theta, center, fwhm
    )


def peak_profile(
    two_theta,
    center: float,
    *,
    u: float = 0.0,
    v: float = 0.0,
    w: float = 0.01,
    x: float = 0.0,
    y: float = 0.0,
    ig: float = 0.0,
) -> np.ndarray:
    """Pseudo-Voigt for a reflection at ``center`` with Caglioti+TCH widths.

    Convenience wrapper: evaluates the angle-dependent FWHMs at ``center`` and
    returns the area-normalised profile on the ``two_theta`` grid.
    """
    fg = float(gaussian_fwhm(center, u, v, w, ig))
    fl = float(lorentzian_fwhm(center, x, y))
    f, eta = tch_fwhm_eta(fg, fl)
    return pseudo_voigt(two_theta, center, float(f), float(eta))
