"""Diffuse scattering: thermal diffuse (TDS) + incoherent Compton (M8).

Beyond the sharp Bragg peaks a measured powder pattern carries a smooth,
angle-rising diffuse background from two physical sources:

* **Compton (incoherent) scattering.** Inelastic scattering off loosely bound
  electrons. Per atom it rises from 0 at ``s = 0`` to the electron count ``Z`` at
  large ``s``. We use the closed-form interpolation with the correct limits

      I_inc(s) = Z - f0(s)^2 / Z

  summed (occupancy-weighted) over every atom in the unit cell. This is the
  standard asymptotically-correct approximation; for high-accuracy work the
  tabulated incoherent scattering functions (Hubbell et al. 1975) are better,
  but this captures the shape with no extra tables.

* **Thermal diffuse scattering (TDS).** Intensity that the Debye-Waller factor
  removes from the Bragg peaks reappears as a diffuse background (energy
  conservation, Warren). First-order TDS is modelled as

      I_TDS(s) = sum_j occ_j * f0_j(s)^2 * (1 - exp(-2 B_j s^2))

  which is 0 at ``s = 0`` and grows with angle as the peaks lose intensity.

Both terms are multiplied by the polarisation factor (diffuse scattering is
polarised but, lacking a Bragg condition, carries no Lorentz factor) and by an
independent refinable scale (``compton``, ``tds``), both defaulting to 0 so the
component is inert until switched on. ``s = sin(theta)/lambda`` depends only on
2theta and wavelength -- never on the cell -- so the expensive form-factor terms
are computed once and cached across refinement iterations.

References (docs/THEORY.md): Warren, X-ray Diffraction (1969/1990) ch. 11 (TDS);
Hubbell, J. H. et al. (1975) J. Phys. Chem. Ref. Data 4, 471 (incoherent
scattering functions / Compton).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..refine.parameters import Parameter


@dataclass(slots=True)
class DiffuseScattering:
    """Additive TDS + Compton diffuse background for one phase.

    Attributes
    ----------
    compton, tds:
        Refinable non-negative scale factors for the incoherent and thermal
        diffuse terms. Both default to 0 (component off).
    """

    compton: Parameter = field(default_factory=lambda: Parameter(value=0.0, lower=0.0))
    tds: Parameter = field(default_factory=lambda: Parameter(value=0.0, lower=0.0))
    _cache: dict = field(default_factory=dict)

    @classmethod
    def enabled(cls, *, compton: float = 0.0, tds: float = 0.0,
                vary: bool = True) -> DiffuseScattering:
        """Build a model with both terms present (and refinable by default)."""
        return cls(
            compton=Parameter(value=compton, lower=0.0, vary=vary),
            tds=Parameter(value=tds, lower=0.0, vary=vary),
        )

    def _basis(self, two_theta_deg: np.ndarray, structure, wavelength: float):
        """Angle-only basis (Compton profile + per-site f0^2 and B), cached.

        s = sin(theta)/lambda depends only on 2theta and wavelength, so the basis
        is constant during refinement; only the ``B_j`` that scale the TDS term
        may change (ADP stage), and those are read live from the structure.
        """
        import gemmi

        from ..crystal.scattering import f0, parse_species
        from ..crystal.symmetry import expand_unit_cell

        key = (id(two_theta_deg), len(two_theta_deg), round(wavelength, 8),
               len(structure.atoms))
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        tt = np.asarray(two_theta_deg, dtype=float)
        stol = np.sin(np.radians(tt) / 2.0) / wavelength
        s2 = stol**2
        sites = expand_unit_cell(structure)
        compton = np.zeros_like(tt)
        tds_terms = []  # (weight * f0^2 array, atom index for live B)
        for i, site in enumerate(sites):
            n = site.positions.shape[0]
            weight = site.occupancy * n
            f = f0(site.symbol, s2)
            element, _ = parse_species(site.symbol)
            z = gemmi.Element(element).atomic_number
            if z > 0:
                compton += weight * (z - f**2 / z)
            tds_terms.append((weight * f**2, i))
        basis = {"s2": s2, "compton": compton, "tds_terms": tds_terms}
        self._cache[key] = basis
        return basis

    def evaluate(self, two_theta_deg, structure, wavelength: float,
                 *, polarization=None) -> np.ndarray:
        """Diffuse intensity on the 2theta grid for this phase's composition."""
        basis = self._basis(two_theta_deg, structure, wavelength)
        s2 = basis["s2"]
        y = self.compton.value * basis["compton"]
        if self.tds.value:
            tds = np.zeros_like(s2)
            for f2w, i in basis["tds_terms"]:
                b = _equivalent_b(structure.atoms[i])  # live B (ADP stage may vary it)
                tds += f2w * (1.0 - np.exp(-2.0 * b * s2))
            y = y + self.tds.value * tds
        if polarization is not None:
            y = y * polarization
        return y

    def parameters(self, prefix: str = "diffuse"):
        yield f"{prefix}.compton", self.compton
        yield f"{prefix}.tds", self.tds


_EIGHT_PI2 = 8.0 * np.pi**2


def _equivalent_b(atom) -> float:
    """Live isotropic B (A^2); for an anisotropic site, B_eq = 8 pi^2 trace(U)/3."""
    if getattr(atom, "u_aniso", None) is not None:
        u_eq = sum(p.value for p in atom.u_aniso[:3]) / 3.0
        return _EIGHT_PI2 * u_eq
    return atom.b_iso.value
