"""M2 tests: BGMN .str parsing, writing, round-trip, and CIF <-> str conversion.

The ``.str`` fixtures in ``tests/data/`` are authored by us from the documented
format (see docs/STR_FORMAT.md), not copied from the copyrighted BGMN manual.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from xrdrefine.crystal import reflections
from xrdrefine.crystal.scattering import structure_factors
from xrdrefine.crystal.structure import Phase, Structure
from xrdrefine.io import writers
from xrdrefine.io.bgmn_str import (
    parse_str_file,
    parse_str_text,
    parse_value_spec,
    str_model_to_phase,
    write_str_text,
)

DATA = Path(__file__).parent / "data"
STR_FIXTURES = ["quartz", "corundum", "plagioclase_mixed"]
CIF_NAMES = ["nacl", "si", "caf2", "quartz"]
CU_KA = 1.5405980
_EIGHT_PI2 = 8.0 * math.pi * math.pi


# --------------------------------------------------------------------------- #
# value_min^max spec parsing
# --------------------------------------------------------------------------- #

def test_parse_value_spec_fixed():
    assert parse_value_spec("0.85") == (0.85, None, None)


def test_parse_value_spec_bounds_both_orders():
    assert parse_value_spec("0.85_0.8^0.9") == (0.85, 0.8, 0.9)
    assert parse_value_spec("0_0") == (0.0, 0.0, None)
    assert parse_value_spec("0_0^1") == (0.0, 0.0, 1.0)
    # the manual shows value^upper_lower ordering too (PARAM=g=1^2_0.5)
    assert parse_value_spec("1^2_0.5") == (1.0, 0.5, 2.0)


def test_parse_value_spec_fractions():
    v, lo, hi = parse_value_spec("1/2_1/3^2/3")
    assert v == pytest.approx(0.5)
    assert lo == pytest.approx(1 / 3)
    assert hi == pytest.approx(2 / 3)


# --------------------------------------------------------------------------- #
# Parsing specifics
# --------------------------------------------------------------------------- #

def test_parse_quartz_fixture():
    m = parse_str_file(DATA / "quartz.str")
    assert m.phase == "Quartz"
    assert m.spacegroup_no == 154
    assert m.unit == "NM"
    a = m.lattice["A"]
    assert a.vary and a.value == pytest.approx(0.49134) and a.lower == pytest.approx(0.489)
    assert m.lattice["GAMMA"].value == pytest.approx(120.0) and not m.lattice["GAMMA"].vary
    assert set(m.broadening) == {"B1", "k1", "k2"}
    assert m.broadening["k1"].upper == pytest.approx(1.0)
    assert m.gewicht is not None and m.gewicht.vary and m.gewicht.lower == 0.0
    assert m.goals == ["GOAL:Quartz=GEWICHT"]
    assert len(m.atoms) == 2
    si = m.atoms[0]
    assert si.species[0].element == "Si" and si.species[0].charge == 4
    assert si.wyckoff == "a"
    # O x is refinable
    assert m.atoms[1].x.vary


def test_isotope_and_charge_parsing():
    m = parse_str_text("E=C12+4 Wyckoff=a x=0 y=0 z=0")
    sp = m.atoms[0].species[0]
    assert (sp.element, sp.isotope, sp.charge) == ("C", 12, 4)


def test_mixed_occupancy_and_named_param():
    m = parse_str_file(DATA / "plagioclase_mixed.str")
    site = m.atoms[0]
    assert [s.element for s in site.species] == ["Si", "Al"]
    assert [s.occupancy_expr for s in site.species] == ["1-p", "p"]
    assert "p" in m.named_params and m.named_params["p"].vary
    assert site.tds_aniso is True


def test_numeric_named_param_captured_silently():
    # A plain identifier with a numeric value is a valid BGMN named parameter.
    warnings: list[str] = []
    m = parse_str_text("PHASE=X SpacegroupNo=1 myConstr=0.42", warnings=warnings)
    assert m.named_params["myConstr"].value == pytest.approx(0.42)
    assert warnings == []


def test_unknown_keyword_warns_not_crashes():
    # A non-numeric, unmodelled construct is preserved with a warning, never a crash.
    warnings: list[str] = []
    m = parse_str_text("PHASE=X SpacegroupNo=1 FROBNICATE=deadbeef", warnings=warnings)
    assert m.phase == "X"
    assert any("FROBNICATE" in w for w in warnings)
    assert any("FROBNICATE" in u for u in m.unknown)


def test_texture_and_aniso_warn():
    warnings: list[str] = []
    parse_str_file(DATA / "plagioclase_mixed.str", warnings=warnings)
    assert any("SPHAR" in w for w in warnings)
    assert any("ANISO" in w for w in warnings)


# --------------------------------------------------------------------------- #
# Round-trip
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("name", STR_FIXTURES)
def test_round_trip_parse_write_parse(name):
    text = (DATA / f"{name}.str").read_text()
    m1 = parse_str_text(text)
    t2 = write_str_text(m1)
    m2 = parse_str_text(t2)
    assert m1 == m2                       # parse -> write -> parse is identical
    assert write_str_text(m2) == t2       # and the serialisation is idempotent


# --------------------------------------------------------------------------- #
# Unit conversion into a physical Phase
# --------------------------------------------------------------------------- #

def test_nm_lengths_converted_to_angstrom():
    ph = Phase.from_str(DATA / "quartz.str")
    # A = 0.49134 nm -> 4.9134 A
    assert ph.structure.cell.a.value == pytest.approx(4.9134)
    # TDS 0.00507 nm^2 -> B = 0.507 A^2
    assert ph.structure.atoms[0].b_iso.value == pytest.approx(0.507, rel=1e-6)


def test_angstrom_unit_not_rescaled():
    ph = Phase.from_str(DATA / "corundum.str")  # UNIT=ANGSTROEM
    assert ph.structure.cell.a.value == pytest.approx(4.7592)
    # TDS 0.3 in ANGSTROEM mode is already B in A^2
    assert ph.structure.atoms[0].b_iso.value == pytest.approx(0.3)


def test_mixed_site_expands_to_two_atoms_with_resolved_occupancy():
    ph = Phase.from_str(DATA / "plagioclase_mixed.str")
    # first site (Si/Al mixed, p=0.25) -> two atoms, occ 0.75 and 0.25
    si, al = ph.structure.atoms[0], ph.structure.atoms[1]
    assert si.element == "Si4+" and si.occupancy.value == pytest.approx(0.75)
    assert al.element == "Al3+" and al.occupancy.value == pytest.approx(0.25)
    # same position for both components of the mixed site
    assert (si.x.value, si.y.value, si.z.value) == (al.x.value, al.y.value, al.z.value)


def test_phase_from_str_metadata():
    ph = Phase.from_str(DATA / "corundum.str")
    assert ph.metadata["formula"] == "Al2O3"
    assert set(ph.metadata["broadening"]) == {"B1", "k1", "k2"}
    assert ph.metadata["goals"] == ["GOAL:Corundum=GEWICHT"]
    assert ph.name == "Corundum"


# --------------------------------------------------------------------------- #
# CIF <-> str conversion (spec 1.9: same reflections and |F|^2)
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("name", CIF_NAMES)
def test_cif_to_str_preserves_structure_factors(name):
    st0 = Structure.from_cif(DATA / f"{name}.cif")
    str_text = writers.cif_to_str_text(DATA / f"{name}.cif")
    ph = str_model_to_phase(parse_str_text(str_text))
    st1 = ph.structure
    refs = reflections.generate_reflections(st0, CU_KA, two_theta_min=5, two_theta_max=90)
    assert refs
    fmax = max(abs(structure_factors(st0, [r.hkl])[0]) for r in refs)
    for r in refs:
        f0 = abs(structure_factors(st0, [r.hkl])[0])
        f1 = abs(structure_factors(st1, [r.hkl])[0])
        assert abs(f0 - f1) <= 1e-3 * fmax  # within 0.1 % of the strongest line


def test_str_to_cif_round_trips_through_gemmi(tmp_path):
    # str -> cif text -> Structure.from_cif must reload with matching cell/atoms
    cif_text = writers.str_to_cif_text(DATA / "quartz.str")
    p = tmp_path / "q.cif"
    p.write_text(cif_text)
    st = Structure.from_cif(p)
    assert st.cell.a.value == pytest.approx(4.9134, rel=1e-5)
    assert st.cell.gamma.value == pytest.approx(120.0)
    assert len(st.atoms) == 2


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def test_cli_convert_and_inspect(tmp_path, capsys):
    from xrdrefine import cli

    out = tmp_path / "caf2.str"
    rc = cli.main(["convert", str(DATA / "caf2.cif"), "--to", "str", "-o", str(out)])
    assert rc == 0 and out.exists()
    assert "SpacegroupNo=225" in out.read_text()

    rc = cli.main(["inspect", str(out)])
    assert rc == 0
    assert "CaF2" in capsys.readouterr().out
