"""Crystal structure and phase model (M1).

A :class:`Structure` is the crystallographic content (cell, space group,
asymmetric-unit atoms). A :class:`Phase` wraps a structure together with the
refinable microstructure (size, strain), preferred orientation, scale, and the
phase-level parameters the refinement turns on. ``Phase`` is the object a user
hands to :class:`~xrdrefine.refine.refinement.Refinement`.

Both expose ``from_cif`` (gemmi) and ``from_str`` (BGMN, M2). Internal units are
Angstrom and A^2; the ``.str`` reader converts from nm at the boundary.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field

import gemmi

from ..refine.parameters import Parameter

# Debye-Waller conversion: B = 8 * pi^2 * U (both in A^2).
_EIGHT_PI2 = 8.0 * math.pi * math.pi


def _b_from_u(u_iso: float) -> float:
    """Convert an isotropic U (A^2) to B (A^2)."""
    return _EIGHT_PI2 * u_iso


@dataclass(slots=True)
class Cell:
    """Unit-cell parameters in Angstrom and degrees; each one refinable.

    Symmetry-fixed relations (e.g. ``b = a`` in a tetragonal cell) are applied
    by the space group when the structure is built, via ``Parameter.constraint``.
    """

    a: Parameter
    b: Parameter
    c: Parameter
    alpha: Parameter
    beta: Parameter
    gamma: Parameter
    # symmetry constraints (filled by apply_cell_symmetry):
    sym_equal: list = field(default_factory=list)   # [(dependent_attr, source_attr)]
    sym_fixed: dict = field(default_factory=dict)    # {attr: fixed_value}

    def enforce(self) -> None:
        """Apply space-group cell constraints: copy equal params and fix angles."""
        for attr, value in self.sym_fixed.items():
            getattr(self, attr).value = value
        for dep, src in self.sym_equal:
            getattr(self, dep).value = getattr(self, src).value


@dataclass(slots=True)
class Atom:
    """One asymmetric-unit site.

    Attributes
    ----------
    label:
        Site label (e.g. ``"Ca1"``).
    element:
        Scattering species, including ion charge for form factors (e.g. ``"Ca2+"``).
    x, y, z:
        Fractional coordinates (refinable).
    occupancy:
        Site occupancy (refinable).
    b_iso:
        Isotropic displacement parameter B in A^2 (refinable). Ignored when
        ``u_aniso`` is set.
    u_aniso:
        Optional anisotropic displacement tensor as six refinable Parameters
        ``(U11, U22, U33, U12, U13, U23)`` in A^2 (CIF ``aniso_U`` convention).
        ``None`` means the site is isotropic (use ``b_iso``). When present it
        supersedes ``b_iso`` in both the structure factor and the refinement.
    wyckoff:
        Optional Wyckoff letter, when known from the input.
    """

    label: str
    element: str
    x: Parameter
    y: Parameter
    z: Parameter
    occupancy: Parameter
    b_iso: Parameter
    u_aniso: list[Parameter] | None = None
    wyckoff: str | None = None


@dataclass(slots=True)
class Structure:
    """Crystallographic structure: cell, space group, asymmetric-unit atoms."""

    cell: Cell
    space_group: str
    atoms: list[Atom] = field(default_factory=list)
    setting: str | None = None
    name: str | None = None

    @classmethod
    def from_cif(
        cls, path: str | os.PathLike[str], *, block: str | None = None
    ) -> Structure:
        """Read a structure from a CIF file via gemmi (M1).

        ``block`` selects a named data block; by default the first block with a
        cell is used. Occupancies default to 1 and displacement to B = 0 when a
        site omits them. Isotropic U in the CIF is converted to B (= 8 pi^2 U).
        """
        doc = gemmi.cif.read(os.fspath(path))
        blk = doc[block] if block is not None else doc.sole_block()
        small = gemmi.make_small_structure_from_block(blk)
        return cls.from_gemmi_small_structure(small, name=small.name or blk.name)

    @classmethod
    def from_gemmi_small_structure(cls, small, *, name: str | None = None) -> Structure:
        """Build a :class:`Structure` from a gemmi ``SmallStructure``."""
        c = small.cell
        cell = Cell(
            a=Parameter(value=c.a, unit="A"),
            b=Parameter(value=c.b, unit="A"),
            c=Parameter(value=c.c, unit="A"),
            alpha=Parameter(value=c.alpha, unit="deg"),
            beta=Parameter(value=c.beta, unit="deg"),
            gamma=Parameter(value=c.gamma, unit="deg"),
        )
        atoms: list[Atom] = []
        for s in small.sites:
            u_aniso = None
            aniso = getattr(s, "aniso", None)
            if aniso is not None and aniso.nonzero():
                # CIF aniso_U convention (A^2); becomes b_iso's replacement.
                u_aniso = [
                    Parameter(value=float(v), unit="A^2")
                    for v in (aniso.u11, aniso.u22, aniso.u33,
                              aniso.u12, aniso.u13, aniso.u23)
                ]
            atoms.append(
                Atom(
                    label=s.label,
                    element=s.type_symbol or s.element.name,
                    x=Parameter(value=s.fract.x),
                    y=Parameter(value=s.fract.y),
                    z=Parameter(value=s.fract.z),
                    occupancy=Parameter(value=s.occ, lower=0.0, unit="frac"),
                    b_iso=Parameter(value=_b_from_u(s.u_iso), lower=0.0, unit="A^2"),
                    u_aniso=u_aniso,
                    wyckoff=None,
                )
            )
        hm = small.spacegroup_hm or "P 1"
        from . import symmetry
        symmetry.apply_cell_symmetry(cell, hm)
        return cls(cell=cell, space_group=hm, atoms=atoms, name=name)

    def gemmi_cell(self) -> gemmi.UnitCell:
        """The unit cell as a gemmi object (metric tensor, d-spacings)."""
        c = self.cell
        return gemmi.UnitCell(
            c.a.value, c.b.value, c.c.value, c.alpha.value, c.beta.value, c.gamma.value
        )

    def structure_factors(self, hkls, *, wavelength: float | None = None, warnings=None):
        """Complex F_hkl for the given reflections (see ``crystal.scattering``)."""
        from .scattering import structure_factors

        return structure_factors(self, hkls, wavelength=wavelength, warnings=warnings)


@dataclass(slots=True)
class Phase:
    """A structure plus the refinable quantities that make it a Rietveld phase.

    Attributes
    ----------
    structure:
        The crystallographic :class:`Structure`.
    scale:
        Phase scale factor S_p (refinable). Drives QPA via Hill-Howard ZMV.
    size_nm:
        Isotropic crystallite size in nm (Lorentzian broadening, 1/cos(theta)).
    strain:
        Isotropic microstrain (Gaussian/Voigt broadening, tan(theta)).
    preferred_orientation:
        Optional March-Dollase / spherical-harmonics texture model.
    diffuse:
        Optional :class:`~xrdrefine.model.diffuse.DiffuseScattering` (thermal +
        Compton) additive background for this phase.
    name:
        Phase name used in reports, GOAL output, and tick marks.
    """

    structure: Structure
    scale: Parameter
    size_nm: Parameter | None = None
    strain: Parameter | None = None
    preferred_orientation: object | None = None
    diffuse: object | None = None
    name: str | None = None
    metadata: dict = field(default_factory=dict)

    @classmethod
    def from_cif(
        cls, path: str | os.PathLike[str], *, block: str | None = None, name: str | None = None
    ) -> Phase:
        """Build a phase from a CIF file (M1).

        Wraps :meth:`Structure.from_cif` with a refinable scale factor seeded to 1.
        """
        structure = Structure.from_cif(path, block=block)
        return cls(
            structure=structure,
            scale=Parameter(value=1.0, lower=0.0),
            name=name or structure.name,
        )

    @classmethod
    def from_str(cls, path: str | os.PathLike[str], *, warnings: list[str] | None = None) -> Phase:
        """Build a phase from a BGMN ``.str`` file (M2).

        Converts lengths from nm to Angstrom and TDS (nm^2) to B (A^2). The
        ``.str`` peak-model / broadening controls (``RP``, ``k1``/``k2``/``B1``)
        and GOAL lines are captured in ``Phase.metadata``; their mapping onto the
        profile model is finalised in M4 (see ``docs/STR_FORMAT.md``).
        """
        from ..io.bgmn_str import parse_str_file, str_model_to_phase

        model = parse_str_file(path, warnings=warnings)
        return str_model_to_phase(model, warnings=warnings)
