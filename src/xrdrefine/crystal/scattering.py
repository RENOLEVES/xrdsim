"""X-ray scattering: form factors, anomalous dispersion, and |F_hkl|^2 (M1).

Form factors f0(sin(theta)/lambda) come from the International Tables (1992)
four-Gaussian parameterisation via gemmi (``Element.it92`` / ``IT92_get_exact``),
equivalent in accuracy to Waasmaier-Kirfel over the lab-XRD range. Anomalous
dispersion f', f'' is computed by gemmi's Cromer-Liberman implementation.

The structure factor summed over the full unit cell is

    F_hkl = sum_j occ_j * f_j(s) * exp(-B_j s^2) * exp(2*pi*i * h.r_j)

with s = sin(theta)/lambda, the sum running over every symmetry-equivalent
atom position in the cell (built in :mod:`xrdrefine.crystal.symmetry`).

References (docs/THEORY.md): International Tables Vol. C (form factors,
anomalous dispersion); Waasmaier & Kirfel (1995) Acta Cryst. A51, 416.
"""

from __future__ import annotations

import re

import gemmi
import numpy as np

# eV-Angstrom product: E[eV] = _HC_EV_A / lambda[A]. (CODATA hc = 12398.419... eV*A)
_HC_EV_A = 12398.419843320026

_SPECIES_RE = re.compile(r"^\s*([A-Za-z]{1,2})\s*(\d*)\s*([+-]?)\s*$")


def parse_species(symbol: str) -> tuple[str, int]:
    """Split a scattering species label into ``(element, charge)``.

    Accepts ``"Na"``, ``"Na1+"``, ``"Na+"``, ``"O2-"``, ``"Fe3+"``. A label with
    a sign but no digit means unit charge. Unknown decoration raises ``ValueError``.
    """
    m = _SPECIES_RE.match(symbol)
    if not m:
        # try the "Na+1" ordering as a fallback
        m2 = re.match(r"^\s*([A-Za-z]{1,2})\s*([+-])\s*(\d*)\s*$", symbol)
        if not m2:
            raise ValueError(f"cannot parse scattering species {symbol!r}")
        element, sign, mag = m2.group(1), m2.group(2), m2.group(3)
    else:
        element, mag, sign = m.group(1), m.group(2), m.group(3)
    element = element[0].upper() + element[1:].lower()
    if not sign:
        charge = 0
    else:
        magnitude = int(mag) if mag else 1
        charge = magnitude if sign == "+" else -magnitude
    return element, charge


def form_factor_coef(symbol: str, *, warnings: list[str] | None = None) -> gemmi.IT92Coef:
    """Return the IT92 four-Gaussian coefficients for a species.

    Uses the exact ion when tabulated; otherwise falls back to the neutral atom
    and records a warning (spec rule 6 -- never fail silently).
    """
    element, charge = parse_species(symbol)
    el = gemmi.Element(element)
    if charge != 0:
        coef = gemmi.IT92_get_exact(el, charge)
        if coef is not None:
            return coef
        if warnings is not None:
            warnings.append(
                f"no tabulated ionic form factor for {symbol!r}; "
                f"using neutral {element} (IT92)"
            )
    return el.it92


def f0(symbol: str, stol2: np.ndarray, *, warnings: list[str] | None = None) -> np.ndarray:
    """Angle-dependent form factor f0 at ``stol2`` = (sin(theta)/lambda)^2 [A^-2]."""
    coef = form_factor_coef(symbol, warnings=warnings)
    stol2 = np.asarray(stol2, dtype=float)
    return np.array([coef.calculate_sf(float(s)) for s in np.atleast_1d(stol2)]).reshape(
        stol2.shape
    )


def anomalous(symbol: str, wavelength_a: float) -> tuple[float, float]:
    """Anomalous dispersion ``(f', f'')`` at a wavelength, via Cromer-Liberman.

    Charge-independent (uses the element Z), the standard approximation.
    """
    element, _ = parse_species(symbol)
    z = gemmi.Element(element).atomic_number
    energy_ev = _HC_EV_A / wavelength_a
    fp, fpp = gemmi.cromer_liberman(z=z, energy=energy_ev)
    return float(fp), float(fpp)


def structure_factors(
    structure,
    hkls,
    *,
    wavelength: float | None = None,
    warnings: list[str] | None = None,
) -> np.ndarray:
    """Complex structure factors F_hkl summed over the full unit cell.

    Parameters
    ----------
    structure:
        A :class:`~xrdrefine.crystal.structure.Structure`.
    hkls:
        Iterable of (h, k, l) integer triples.
    wavelength:
        If given (Angstrom), add anomalous dispersion f' + i f''. If ``None``,
        f0 only (matches a no-dispersion reference calculation).

    Returns
    -------
    numpy.ndarray
        Complex array of F_hkl, one per input reflection.
    """
    from .symmetry import expand_unit_cell

    hkls = np.asarray(list(hkls), dtype=float)
    cell = structure.gemmi_cell()
    # (sin(theta)/lambda)^2 for each reflection
    stol2 = np.array([0.25 * cell.calculate_1_d2([int(a) for a in hkl]) for hkl in hkls])
    recip = cell.reciprocal()
    a_star = np.array([recip.a, recip.b, recip.c], dtype=float)  # A^-1

    sites = expand_unit_cell(structure)
    f_hkl = np.zeros(len(hkls), dtype=complex)
    for site in sites:
        f_ang = f0(site.symbol, stol2, warnings=warnings)
        if wavelength is not None:
            fp, fpp = anomalous(site.symbol, wavelength)
            f_ang = f_ang + fp + 1j * fpp
        if site.u_aniso is not None:
            # Anisotropic Debye-Waller: T(h) = exp(-h^T beta h) with the base-atom
            # beta = 2*pi^2 * A U A (A = diag(a*,b*,c*)), transformed per image by
            # its fractional rotation R: beta_R = R beta R^T. Each image therefore
            # carries its own DW, so sum (phase * DW) over images rather than
            # factoring a single DW out of the geometric sum.
            geom = _aniso_geometric_sum(hkls, site, a_star)
        else:
            dw = np.exp(-site.b_iso * stol2)  # isotropic Debye-Waller, B in A^2
            # phase_matrix[r, p] = exp(2*pi*i * h_r . pos_p)
            phase = np.exp(2j * np.pi * (hkls @ site.positions.T))  # (n_hkl, n_pos)
            geom = dw * phase.sum(axis=1)
        f_hkl += site.occupancy * f_ang * geom
    return f_hkl


def _u_tensor(u6: np.ndarray) -> np.ndarray:
    """Symmetric 3x3 U tensor from (U11,U22,U33,U12,U13,U23)."""
    u11, u22, u33, u12, u13, u23 = (float(v) for v in u6)
    return np.array([[u11, u12, u13], [u12, u22, u23], [u13, u23, u33]], dtype=float)


def _aniso_geometric_sum(hkls: np.ndarray, site, a_star: np.ndarray) -> np.ndarray:
    """Sum_{images} exp(2*pi*i h.r_p) * exp(-h^T beta_p h) for an anisotropic site."""
    amat = np.diag(a_star)
    beta = 2.0 * np.pi**2 * amat @ _u_tensor(site.u_aniso) @ amat  # base-atom beta
    geom = np.zeros(hkls.shape[0], dtype=complex)
    for p in range(site.positions.shape[0]):
        rot = site.rotations[p]
        beta_p = rot @ beta @ rot.T
        quad = np.einsum("ni,ij,nj->n", hkls, beta_p, hkls)
        dw = np.exp(-quad)
        phase = np.exp(2j * np.pi * (hkls @ site.positions[p]))
        geom += dw * phase
    return geom
