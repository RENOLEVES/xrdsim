"""Output writers and CIF <-> BGMN .str conversion (M2; refined outputs in M7)."""

from __future__ import annotations

import os

from .bgmn_str import parse_str_file, str_model_to_phase, structure_to_str_model, write_str_text
from .cif import write_cif_text


def cif_to_str_text(cif_path: str | os.PathLike[str]) -> str:
    """Convert a CIF file to BGMN ``.str`` text (Angstrom -> nm, B -> TDS)."""
    from ..crystal.structure import Structure

    structure = Structure.from_cif(cif_path)
    model = structure_to_str_model(structure)
    return write_str_text(model)


def str_to_cif_text(
    str_path: str | os.PathLike[str], *, warnings: list[str] | None = None
) -> str:
    """Convert a BGMN ``.str`` file to CIF text (nm -> Angstrom, TDS -> B)."""
    model = parse_str_file(str_path, warnings=warnings)
    phase = str_model_to_phase(model, warnings=warnings)
    return write_cif_text(phase.structure)


def convert_file(
    in_path: str | os.PathLike[str], to: str, out_path: str | os.PathLike[str]
) -> None:
    """Convert ``in_path`` to ``to`` (``"cif"`` or ``"str"``), writing ``out_path``."""
    if to == "str":
        text = cif_to_str_text(in_path)
    elif to == "cif":
        text = str_to_cif_text(in_path)
    else:
        raise ValueError(f"unknown target format {to!r}; use 'cif' or 'str'")
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(text)
