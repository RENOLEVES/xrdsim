"""Quantitative phase analysis (M6).

Weight fractions by the Hill-Howard ZMV method: the weight of phase p in the
mixture is proportional to S_p * (Z M V)_p, where S_p is the refined scale,
(Z M) is the total mass in the unit cell (sum over all symmetry-equivalent atoms
of occupancy x atomic mass), and V is the unit-cell volume. Amorphous content is
obtained from a spiked internal standard of known weight fraction.

References (docs/THEORY.md): Hill & Howard (1987) J. Appl. Cryst. 20, 467;
Madsen et al. (2001) J. Appl. Cryst. 34, 409.
"""

from __future__ import annotations

import gemmi

from ..crystal.scattering import parse_species
from ..crystal.symmetry import expand_unit_cell


def cell_mass(structure) -> float:
    """Total mass in the unit cell (amu): sum occ * atomic_weight over all atoms."""
    total = 0.0
    for site in expand_unit_cell(structure):
        element, _ = parse_species(site.symbol)
        weight = gemmi.Element(element).weight
        total += site.occupancy * site.positions.shape[0] * weight
    return total


def zmv(phase) -> float:
    """The Hill-Howard constant (Z M V) for a phase: cell mass times cell volume."""
    return cell_mass(phase.structure) * phase.structure.gemmi_cell().volume


def weight_fractions(phases) -> dict[str, float]:
    """Crystalline weight fractions (summing to 1) by Hill-Howard S*ZMV."""
    contrib = {}
    for i, ph in enumerate(phases):
        name = ph.name or f"phase_{i}"
        contrib[name] = max(ph.scale.value, 0.0) * zmv(ph)
    total = sum(contrib.values())
    if total <= 0:
        return {k: float("nan") for k in contrib}
    return {k: v / total for k, v in contrib.items()}


def amorphous_content(
    phases, standard_name: str, standard_known_wt: float
) -> dict[str, float]:
    """Weight fractions including amorphous, from a spiked internal standard.

    Given the known weight fraction ``standard_known_wt`` of a crystalline
    standard actually added to the sample, the amorphous (+ unaccounted) content
    is ``1 - w_std_known / w_std_measured``, and every crystalline phase is
    rescaled by ``w_std_known / w_std_measured``.
    """
    crystalline = weight_fractions(phases)
    w_meas = crystalline.get(standard_name)
    if w_meas is None:
        raise ValueError(f"standard {standard_name!r} not among phases {list(crystalline)}")
    if w_meas <= 0:
        raise ValueError("measured standard fraction is non-positive")
    scale = standard_known_wt / w_meas
    out = {k: v * scale for k, v in crystalline.items()}
    out["amorphous"] = max(0.0, 1.0 - scale)
    return out
