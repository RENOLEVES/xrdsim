"""Intensity and position corrections (M5).

* Lorentz-polarisation for a Bragg-Brentano powder diffractometer, with an
  optional diffracted-beam monochromator angle.
* Peak-position corrections: zero shift and specimen displacement.
* Preferred orientation: March-Dollase (orbit-averaged over equivalent hkl).

References (docs/THEORY.md): International Tables Vol. C (Lp); Dollase (1986)
J. Appl. Cryst. 19, 267 (March-Dollase).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..refine.parameters import Parameter

_RAD2DEG = 180.0 / math.pi


def lorentz_polarization(two_theta_deg, monochromator_two_theta_deg: float | None = None):
    """Combined Lorentz-polarisation factor for a powder pattern.

    L = 1 / (sin^2(theta) cos(theta)); P depends on the monochromator:
    unpolarised P = (1 + cos^2 2theta)/2; with a diffracted-beam monochromator
    at 2theta_m, P = (1 + cos^2(2theta_m) cos^2(2theta)) / (1 + cos^2(2theta_m)).
    """
    tt = np.radians(np.asarray(two_theta_deg, dtype=float))
    theta = tt / 2.0
    lorentz = 1.0 / (np.sin(theta) ** 2 * np.cos(theta))
    if monochromator_two_theta_deg is None:
        pol = (1.0 + np.cos(tt) ** 2) / 2.0
    else:
        c2m = math.cos(math.radians(monochromator_two_theta_deg)) ** 2
        pol = (1.0 + c2m * np.cos(tt) ** 2) / (1.0 + c2m)
    return lorentz * pol


def polarization(two_theta_deg, monochromator_two_theta_deg: float | None = None):
    """Polarisation factor P alone (no Lorentz term).

    Diffuse scattering (Compton, thermal) is polarised like any scattered beam
    but, having no sharp Bragg condition, carries no Lorentz 1/(sin^2 cos)
    factor -- so it needs P, not Lp.
    """
    tt = np.radians(np.asarray(two_theta_deg, dtype=float))
    if monochromator_two_theta_deg is None:
        return (1.0 + np.cos(tt) ** 2) / 2.0
    c2m = math.cos(math.radians(monochromator_two_theta_deg)) ** 2
    return (1.0 + c2m * np.cos(tt) ** 2) / (1.0 + c2m)


def displacement_shift_deg(two_theta_deg, displacement_mm: float, radius_mm: float):
    """Specimen-displacement 2theta shift (deg): Delta(2theta) = -2 s cos(theta) / R."""
    theta = np.radians(np.asarray(two_theta_deg, dtype=float) / 2.0)
    return -2.0 * displacement_mm * np.cos(theta) / radius_mm * _RAD2DEG


def reciprocal_metric(cell) -> np.ndarray:
    """Reciprocal metric tensor G* (A^-2) from a gemmi UnitCell."""
    r = cell.reciprocal()
    ar, br, cr = r.a, r.b, r.c
    al, be, ga = math.radians(r.alpha), math.radians(r.beta), math.radians(r.gamma)
    return np.array(
        [
            [ar * ar, ar * br * math.cos(ga), ar * cr * math.cos(be)],
            [ar * br * math.cos(ga), br * br, br * cr * math.cos(al)],
            [ar * cr * math.cos(be), br * cr * math.cos(al), cr * cr],
        ]
    )


def _angle_between(h1, h2, gstar) -> float:
    h1 = np.asarray(h1, dtype=float)
    h2 = np.asarray(h2, dtype=float)
    n1 = h1 @ gstar @ h1
    n2 = h2 @ gstar @ h2
    if n1 <= 0 or n2 <= 0:
        return math.pi / 2.0
    c = (h1 @ gstar @ h2) / math.sqrt(n1 * n2)
    return math.acos(max(-1.0, min(1.0, c)))


@dataclass(slots=True)
class MarchDollase:
    """March-Dollase preferred orientation about a reciprocal-lattice axis.

    ``r`` = 1 means no texture; r < 1 is plate-like along the axis, r > 1 needle-like.
    """

    axis: tuple[int, int, int]
    r: Parameter

    def factor(self, hkl, gstar, orbit) -> float:
        """Orbit-averaged March-Dollase correction for one powder reflection."""
        rv = self.r.value
        if rv <= 0:
            return 1.0
        vals = []
        for h in orbit:
            alpha = _angle_between(self.axis, h, gstar)
            vals.append((rv * rv * math.cos(alpha) ** 2 + math.sin(alpha) ** 2 / rv) ** -1.5)
        return float(np.mean(vals)) if vals else 1.0

    def parameters(self, prefix: str = "preferred_orientation"):
        yield f"{prefix}.march_r", self.r


@dataclass(slots=True)
class SphericalHarmonics:
    """Spherical-harmonics preferred orientation for a cylindrically symmetric sample.

    For the common flat-plate Bragg-Brentano geometry the sample has cylindrical
    (fibre) symmetry about its normal, which coincides with the diffraction
    vector. Under that sample symmetry the general spherical-harmonics texture
    expansion collapses to an even-order **Legendre** series in the angle alpha
    between a reflection and the texture axis:

        A(hkl) = < 1 + sum_{l=2,4,...} c_l * P_l(cos alpha) >_orbit

    averaged over the Laue-equivalent reflections (the powder orbit). The
    coefficients ``c_l`` are refinable; all-zero means no texture (A = 1), so the
    model reduces to the no-preferred-orientation case and generalises
    March-Dollase (which is one particular closed-form pole-density function) to
    an arbitrary even order. Pole densities are clamped to be non-negative.

    Reference (docs/THEORY.md): Jarvinen (1993) J. Appl. Cryst. 26, 525;
    Bunge, Texture Analysis in Materials Science (1982).

    Notes
    -----
    This implements the *cylindrical sample symmetry* case only; a reflection's
    crystal-symmetry multiplicity is handled by the orbit average, but full
    crystal-symmetry-adapted (symmetrised) harmonics are not. A warning is not
    raised because the default (no coefficients) is exact; the restriction is
    documented so results are never silently over-interpreted.
    """

    axis: tuple[int, int, int]
    coeffs: list  # [c_2, c_4, ...] -> even orders l = 2, 4, 6, ...

    @classmethod
    def order(cls, axis, lmax: int = 4) -> SphericalHarmonics:
        """Build a model with refinable coefficients up to even order ``lmax``."""
        if lmax < 2 or lmax % 2:
            raise ValueError("lmax must be an even integer >= 2")
        coeffs = [Parameter(value=0.0) for _ in range(2, lmax + 1, 2)]
        return cls(axis=tuple(int(v) for v in axis), coeffs=coeffs)

    def _orders(self):
        return range(2, 2 * len(self.coeffs) + 1, 2)

    def factor(self, hkl, gstar, orbit) -> float:
        """Orbit-averaged pole-density correction for one powder reflection."""
        if not self.coeffs:
            return 1.0
        cvals = [c.value for c in self.coeffs]
        orders = list(self._orders())
        vals = []
        for h in orbit:
            alpha = _angle_between(self.axis, h, gstar)
            x = math.cos(alpha)
            pole = 1.0 + sum(c * _legendre(ell, x)
                             for c, ell in zip(cvals, orders, strict=True))
            vals.append(max(pole, 1e-6))  # pole density must stay positive
        return float(np.mean(vals)) if vals else 1.0

    def parameters(self, prefix: str = "preferred_orientation"):
        for c, ell in zip(self.coeffs, self._orders(), strict=True):
            yield f"{prefix}.sph_c{ell}", c


def _legendre(n: int, x: float) -> float:
    """Legendre polynomial P_n(x) by the stable three-term recurrence."""
    if n == 0:
        return 1.0
    if n == 1:
        return x
    p0, p1 = 1.0, x
    for k in range(2, n + 1):
        p0, p1 = p1, ((2 * k - 1) * x * p1 - (k - 1) * p0) / k
    return p1
