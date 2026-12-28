"""Space-group symmetry via gemmi: operator expansion, multiplicities, absences (M1).

All crystallographic symmetry is delegated to gemmi's space-group tables; this
module wraps them into the forms the forward model needs: the full set of
symmetry-equivalent atom positions in one unit cell (for structure factors),
powder reflection multiplicities, and systematic-absence tests.
"""

from __future__ import annotations

from dataclasses import dataclass

import gemmi
import numpy as np


@dataclass(slots=True)
class ExpandedSite:
    """One asymmetric-unit atom expanded to all its positions in the cell."""

    symbol: str          # scattering species, e.g. "Ca2+"
    occupancy: float
    b_iso: float         # isotropic displacement B in A^2
    positions: np.ndarray  # (n_equiv, 3) fractional, wrapped to [0, 1)
    label: str = ""
    # Anisotropic displacement, when the atom carries one:
    u_aniso: np.ndarray | None = None   # (6,) = (U11,U22,U33,U12,U13,U23), A^2
    rotations: np.ndarray | None = None  # (n_equiv, 3, 3) fractional rotation per image


def space_group(structure) -> gemmi.SpaceGroup:
    """Resolve the gemmi space group for a structure (H-M symbol, then setting)."""
    sg = gemmi.SpaceGroup(structure.space_group)
    if sg is None:  # pragma: no cover - gemmi raises rather than returning None
        raise ValueError(f"unknown space group {structure.space_group!r}")
    return sg


def expand_unit_cell(structure, *, tol: float = 1e-4) -> list[ExpandedSite]:
    """Expand every asymmetric-unit atom to its symmetry images in one cell.

    Positions coinciding within ``tol`` (atoms on special positions) are merged,
    so each physical atom is counted once -- the canonical per-unit-cell
    structure factor, not an operation-count-weighted sum.
    """
    ops = space_group(structure).operations()
    sites: list[ExpandedSite] = []
    for atom in structure.atoms:
        base = np.array([atom.x.value, atom.y.value, atom.z.value], dtype=float)
        aniso = getattr(atom, "u_aniso", None)
        want_rot = aniso is not None
        seen: list[np.ndarray] = []
        rots: list[np.ndarray] = []
        for op in ops:
            p = np.array(op.apply_to_xyz(list(base)), dtype=float) % 1.0
            if not _already_seen(p, seen, tol):
                seen.append(p)
                if want_rot:
                    rots.append(np.array(op.rot, dtype=float) / op.DEN)
        u_vec = (
            np.array([pp.value for pp in aniso], dtype=float) if want_rot else None
        )
        sites.append(
            ExpandedSite(
                symbol=atom.element,
                occupancy=atom.occupancy.value,
                b_iso=atom.b_iso.value,
                positions=np.array(seen),
                label=atom.label,
                u_aniso=u_vec,
                rotations=np.array(rots) if want_rot else None,
            )
        )
    return sites


def _already_seen(p: np.ndarray, seen: list[np.ndarray], tol: float) -> bool:
    for q in seen:
        d = np.abs(p - q)
        d = np.minimum(d, 1.0 - d)  # periodic distance in fractional coords
        if np.all(d < tol):
            return True
    return False


def is_absent(hkl, sg: gemmi.SpaceGroup) -> bool:
    """True if ``hkl`` is systematically absent for the space group."""
    return sg.operations().is_systematically_absent([int(v) for v in hkl])


def reflection_multiplicity(hkl, sg: gemmi.SpaceGroup) -> int:
    """Powder multiplicity of ``hkl``: size of its orbit under the Laue group.

    The Laue group is the point group plus a centre of symmetry (Friedel's law),
    which is what matters for a powder pattern.
    """
    orbit = _laue_orbit(hkl, sg)
    return len(orbit)


def _laue_orbit(hkl, sg: gemmi.SpaceGroup) -> set[tuple[int, int, int]]:
    h0 = tuple(int(v) for v in hkl)
    orbit: set[tuple[int, int, int]] = set()
    for op in sg.operations():
        h = tuple(int(v) for v in op.apply_to_hkl(list(h0)))
        orbit.add(h)
        orbit.add((-h[0], -h[1], -h[2]))  # Friedel mate
    return orbit


def apply_cell_symmetry(cell, space_group: str) -> None:
    """Set a :class:`~xrdrefine.crystal.structure.Cell`'s symmetry constraints.

    Dependent lengths/angles (e.g. b=a) and fixed angles (90/120) are marked with
    ``constraint="symmetry"`` so the refinement never frees them; their values are
    kept in sync by ``Cell.enforce()``. Determines the crystal system from gemmi.
    """
    try:
        sg = gemmi.SpaceGroup(space_group)
        system = sg.crystal_system().name
        hexagonal_axes = sg.ext != "R"
    except Exception:
        return  # unknown group -> leave the cell unconstrained (triclinic-like)

    equal: list[tuple[str, str]] = []
    fixed: dict[str, float] = {}
    if system == "Cubic":
        equal = [("b", "a"), ("c", "a")]
        fixed = {"alpha": 90.0, "beta": 90.0, "gamma": 90.0}
    elif system == "Tetragonal":
        equal = [("b", "a")]
        fixed = {"alpha": 90.0, "beta": 90.0, "gamma": 90.0}
    elif system == "Orthorhombic":
        fixed = {"alpha": 90.0, "beta": 90.0, "gamma": 90.0}
    elif system == "Hexagonal" or (system == "Trigonal" and hexagonal_axes):
        equal = [("b", "a")]
        fixed = {"alpha": 90.0, "beta": 90.0, "gamma": 120.0}
    elif system == "Trigonal":  # rhombohedral axes: a=b=c, alpha=beta=gamma
        equal = [("b", "a"), ("c", "a"), ("beta", "alpha"), ("gamma", "alpha")]
    elif system == "Monoclinic":  # unique axis b (the common setting)
        fixed = {"alpha": 90.0, "gamma": 90.0}
    # Triclinic: nothing constrained.

    cell.sym_equal = equal
    cell.sym_fixed = fixed
    for dep, _src in equal:
        p = getattr(cell, dep)
        p.vary = False
        p.constraint = "symmetry"
    for attr, value in fixed.items():
        p = getattr(cell, attr)
        p.value = value
        p.vary = False
        p.constraint = "symmetry"
    cell.enforce()


def laue_representative(hkl, sg: gemmi.SpaceGroup) -> tuple[int, int, int]:
    """Canonical (max-tuple) member of the Laue orbit of ``hkl``.

    Used to collapse symmetry-equivalent reflections into one powder line.
    """
    return max(_laue_orbit(hkl, sg))
