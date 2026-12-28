"""Reflection generation: hkl list, d-spacings, multiplicities, absences (M1).

Enumerates reflections within a 2theta window, drops systematic absences, and
collapses symmetry-equivalent reflections into one powder line each carrying its
multiplicity. Distinct orbits at the same d-spacing (e.g. 333/511 in a cubic
cell) are kept separate -- they are different reflections in the profile sum.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import gemmi

from . import symmetry


@dataclass(slots=True)
class Reflection:
    """One symmetry-unique powder reflection."""

    hkl: tuple[int, int, int]  # canonical Laue representative
    d: float                   # d-spacing, Angstrom
    two_theta: float           # degrees 2theta at the generating wavelength
    multiplicity: int
    stol2: float               # (sin(theta)/lambda)^2, A^-2


def two_theta_to_d(two_theta_deg: float, wavelength: float) -> float:
    """Bragg d-spacing (A) for a 2theta (deg) and wavelength (A)."""
    theta = math.radians(two_theta_deg) / 2.0
    return wavelength / (2.0 * math.sin(theta))


def d_to_two_theta(d: float, wavelength: float) -> float | None:
    """2theta (deg) for a d-spacing; ``None`` if beyond the Ewald limit."""
    s = wavelength / (2.0 * d)
    if abs(s) > 1.0:
        return None
    return math.degrees(2.0 * math.asin(s))


def generate_reflections(
    structure,
    wavelength: float,
    *,
    two_theta_min: float = 1.0,
    two_theta_max: float = 120.0,
) -> list[Reflection]:
    """Generate the symmetry-unique reflections in a 2theta window.

    Parameters
    ----------
    structure:
        A :class:`~xrdrefine.crystal.structure.Structure`.
    wavelength:
        Wavelength in Angstrom used to place reflections on the 2theta axis.
    two_theta_min, two_theta_max:
        Inclusive 2theta window in degrees.
    """
    cell = structure.gemmi_cell()
    sg = symmetry.space_group(structure)

    d_max = two_theta_to_d(two_theta_min, wavelength) if two_theta_min > 0 else math.inf
    d_min = two_theta_to_d(two_theta_max, wavelength)
    inv_d2_max = 1.0 / (d_min * d_min)

    # Bounding hkl range: |h_i| <= (1/d_min) / a*_i, since 1/d(h_i only) = h_i * a*_i.
    inv_d_min = 1.0 / d_min
    hmax = int(math.ceil(inv_d_min / _recip_spacing(cell, 0))) + 1
    kmax = int(math.ceil(inv_d_min / _recip_spacing(cell, 1))) + 1
    lmax = int(math.ceil(inv_d_min / _recip_spacing(cell, 2))) + 1

    by_rep: dict[tuple[int, int, int], Reflection] = {}
    for h in range(-hmax, hmax + 1):
        for k in range(-kmax, kmax + 1):
            for ll in range(-lmax, lmax + 1):
                if h == 0 and k == 0 and ll == 0:
                    continue
                hkl = (h, k, ll)
                inv_d2 = cell.calculate_1_d2(list(hkl))
                if inv_d2 <= 0 or inv_d2 > inv_d2_max:
                    continue
                d = 1.0 / math.sqrt(inv_d2)
                if d > d_max:
                    continue
                if symmetry.is_absent(hkl, sg):
                    continue
                rep = symmetry.laue_representative(hkl, sg)
                if rep in by_rep:
                    continue
                tt = d_to_two_theta(d, wavelength)
                if tt is None or tt < two_theta_min or tt > two_theta_max:
                    continue
                by_rep[rep] = Reflection(
                    hkl=rep,
                    d=d,
                    two_theta=tt,
                    multiplicity=symmetry.reflection_multiplicity(rep, sg),
                    stol2=0.25 * inv_d2,
                )
    return sorted(by_rep.values(), key=lambda r: r.two_theta)


def _recip_spacing(cell: gemmi.UnitCell, axis: int) -> float:
    """Reciprocal-axis length a*_i (A^-1) for bounding the hkl search."""
    unit = [0, 0, 0]
    unit[axis] = 1
    return math.sqrt(cell.calculate_1_d2(unit))
