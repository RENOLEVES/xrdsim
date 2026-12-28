"""CIF reading/writing via gemmi (M1, M7). Internal units are Angstrom and A^2.

Reading lives on :meth:`xrdrefine.crystal.structure.Structure.from_cif`. This
module adds a minimal, deterministic CIF *writer* used by the output stage and
by ``.str`` <-> CIF conversion. It writes ``_atom_site_U_iso_or_equiv`` (U =
B / 8 pi^2) so a write/read round trip preserves B exactly.
"""

from __future__ import annotations

import math
import os

_EIGHT_PI2 = 8.0 * math.pi * math.pi


def write_cif(structure, path: str | os.PathLike[str], *, data_name: str | None = None) -> None:
    """Write a :class:`~xrdrefine.crystal.structure.Structure` to a CIF file."""
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(write_cif_text(structure, data_name=data_name))


def write_cif_text(structure, *, data_name: str | None = None) -> str:
    c = structure.cell
    name = data_name or structure.name or "structure"
    name = "".join(ch if (ch.isalnum() or ch in "_-") else "_" for ch in name)
    lines = [
        f"data_{name}",
        f"_cell_length_a      {c.a.value:.6f}",
        f"_cell_length_b      {c.b.value:.6f}",
        f"_cell_length_c      {c.c.value:.6f}",
        f"_cell_angle_alpha   {c.alpha.value:.6f}",
        f"_cell_angle_beta    {c.beta.value:.6f}",
        f"_cell_angle_gamma   {c.gamma.value:.6f}",
        f"_symmetry_space_group_name_H-M   '{structure.space_group}'",
        "loop_",
        "_atom_site_label",
        "_atom_site_type_symbol",
        "_atom_site_fract_x",
        "_atom_site_fract_y",
        "_atom_site_fract_z",
        "_atom_site_occupancy",
        "_atom_site_U_iso_or_equiv",
    ]
    for a in structure.atoms:
        # For an anisotropic site, U_iso_or_equiv = (U11+U22+U33)/3 (trace/3).
        if getattr(a, "u_aniso", None) is not None:
            u11, u22, u33 = (p.value for p in a.u_aniso[:3])
            u_equiv = (u11 + u22 + u33) / 3.0
        else:
            u_equiv = a.b_iso.value / _EIGHT_PI2
        lines.append(
            f"{a.label} {a.element} {a.x.value:.6f} {a.y.value:.6f} {a.z.value:.6f} "
            f"{a.occupancy.value:.4f} {u_equiv:.6f}"
        )
    aniso_atoms = [a for a in structure.atoms if getattr(a, "u_aniso", None) is not None]
    if aniso_atoms:
        lines += [
            "loop_",
            "_atom_site_aniso_label",
            "_atom_site_aniso_U_11",
            "_atom_site_aniso_U_22",
            "_atom_site_aniso_U_33",
            "_atom_site_aniso_U_12",
            "_atom_site_aniso_U_13",
            "_atom_site_aniso_U_23",
        ]
        for a in aniso_atoms:
            u11, u22, u33, u12, u13, u23 = (p.value for p in a.u_aniso)
            lines.append(
                f"{a.label} {u11:.6f} {u22:.6f} {u33:.6f} "
                f"{u12:.6f} {u13:.6f} {u23:.6f}"
            )
    return "\n".join(lines) + "\n"
