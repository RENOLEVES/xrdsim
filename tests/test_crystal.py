"""M1 crystal-core tests: CIF reading, symmetry, reflections, scattering, |F|^2.

The headline check is ``test_structure_factors_match_gemmi_p1``: each test
structure is expanded to P1 and its |F| compared against gemmi's *independent*
structure-factor calculator (which equals the canonical per-cell value in P1),
satisfying spec 1.9's "within 0.1 %" criterion. NaCl is additionally checked
against the textbook closed form.
"""

from __future__ import annotations

import math
from pathlib import Path

import gemmi
import numpy as np
import pytest

from xrdrefine.crystal import reflections, symmetry
from xrdrefine.crystal.scattering import anomalous, f0, parse_species, structure_factors
from xrdrefine.crystal.structure import Structure

DATA = Path(__file__).parent / "data"
CU_KA = 1.5405980
_EIGHT_PI2 = 8.0 * math.pi * math.pi

STRUCTURES = ["nacl", "si", "caf2", "quartz"]


def _load(name: str) -> Structure:
    return Structure.from_cif(DATA / f"{name}.cif")


def _p1_reference(st: Structure) -> gemmi.SmallStructure:
    """Build a P1 gemmi small structure from the expanded cell (independent SF)."""
    small = gemmi.SmallStructure()
    small.cell = st.gemmi_cell()
    small.spacegroup_hm = "P 1"
    for site in symmetry.expand_unit_cell(st):
        element, _ = parse_species(site.symbol)
        for p in site.positions:
            s = gemmi.SmallStructure.Site()
            s.label = site.label
            s.element = gemmi.Element(element)
            s.type_symbol = element
            s.fract = gemmi.Fractional(*(float(v) for v in p))
            s.occ = site.occupancy
            s.u_iso = site.b_iso / _EIGHT_PI2
            small.add_site(s)
    return small


# --------------------------------------------------------------------------- #
# Form factors and anomalous dispersion
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("element,z", [("H", 1), ("O", 8), ("Si", 14), ("Ca", 20), ("Cl", 17)])
def test_form_factor_at_zero_angle_is_z(element, z):
    # f0(sin(theta)/lambda = 0) equals the electron count Z for a neutral atom.
    assert f0(element, np.array([0.0]))[0] == pytest.approx(z, abs=5e-3)


def test_form_factor_decreases_with_angle():
    s2 = np.array([0.0, 0.05, 0.2, 0.5])
    vals = f0("Si", s2)
    assert np.all(np.diff(vals) < 0)


def test_parse_species():
    assert parse_species("Na1+") == ("Na", 1)
    assert parse_species("Cl1-") == ("Cl", -1)
    assert parse_species("O2-") == ("O", -2)
    assert parse_species("Fe3+") == ("Fe", 3)
    assert parse_species("Si") == ("Si", 0)
    assert parse_species("Ca2+") == ("Ca", 2)


def test_ionic_fallback_warns():
    warnings: list[str] = []
    f0("Ca2+", np.array([0.1]), warnings=warnings)
    assert any("Ca2+" in w for w in warnings)  # not tabulated -> neutral + warning


def test_anomalous_iron_fluoresces_under_cu():
    # Fe K-edge sits just above Cu K-alpha energy: large f'' is the classic
    # fluorescence problem. f'' should be several electrons.
    fp, fpp = anomalous("Fe", CU_KA)
    assert fpp > 2.5
    # A light element far from any edge has small anomalous terms.
    fp_o, fpp_o = anomalous("O", CU_KA)
    assert abs(fp_o) < 0.2 and fpp_o < 0.2


# --------------------------------------------------------------------------- #
# Structure factors
# --------------------------------------------------------------------------- #

def test_nacl_structure_factor_closed_form():
    st = _load("nacl")
    cell = st.gemmi_cell()
    for hkl, sign in [((2, 0, 0), +1), ((2, 2, 0), +1), ((1, 1, 1), -1)]:
        stol2 = 0.25 * cell.calculate_1_d2(list(hkl))
        f_na = f0("Na", np.array([stol2]))[0]
        f_cl = f0("Cl", np.array([stol2]))[0]
        expected = 4.0 * (f_na + sign * f_cl)  # 4 formula units, F-centred
        got = structure_factors(st, [hkl])[0]
        assert abs(got) == pytest.approx(abs(expected), rel=1e-6)


@pytest.mark.parametrize("name", STRUCTURES)
def test_structure_factors_match_gemmi_p1(name):
    st = _load(name)
    small = _p1_reference(st)
    calc = gemmi.StructureFactorCalculatorX(small.cell)
    refs = reflections.generate_reflections(st, CU_KA, two_theta_min=5, two_theta_max=90)
    assert refs, "expected some reflections"
    fmax = max(abs(structure_factors(st, [r.hkl])[0]) for r in refs)
    for r in refs:
        f_mine = abs(structure_factors(st, [r.hkl])[0])
        f_ref = abs(complex(calc.calculate_sf_from_small_structure(small, list(r.hkl))))
        # 0.1 % of the strongest reflection -- spec 1.9 tolerance
        assert abs(f_mine - f_ref) <= 1e-3 * fmax


# --------------------------------------------------------------------------- #
# d-spacings (analytic, independent of gemmi's metric)
# --------------------------------------------------------------------------- #

def test_cubic_d_spacing_closed_form():
    st = _load("nacl")
    a = st.cell.a.value
    cell = st.gemmi_cell()
    for h, k, ll in [(2, 0, 0), (1, 1, 1), (3, 1, 1), (4, 2, 0)]:
        d_analytic = a / math.sqrt(h * h + k * k + ll * ll)
        d_got = 1.0 / math.sqrt(cell.calculate_1_d2([h, k, ll]))
        assert d_got == pytest.approx(d_analytic, rel=1e-9)


def test_hexagonal_d_spacing_closed_form():
    st = _load("quartz")  # a = b, gamma = 120, hexagonal Laue metric
    a = st.cell.a.value
    c = st.cell.c.value
    cell = st.gemmi_cell()
    for h, k, ll in [(1, 0, 0), (1, 0, 1), (1, 1, 0), (2, 0, 1)]:
        inv_d2 = 4.0 / 3.0 * (h * h + h * k + k * k) / (a * a) + ll * ll / (c * c)
        d_got = 1.0 / math.sqrt(cell.calculate_1_d2([h, k, ll]))
        assert d_got == pytest.approx(1.0 / math.sqrt(inv_d2), rel=1e-9)


# --------------------------------------------------------------------------- #
# Multiplicities and systematic absences
# --------------------------------------------------------------------------- #

def test_cubic_m3m_multiplicities():
    sg = symmetry.space_group(_load("nacl"))
    expected = {(2, 0, 0): 6, (1, 1, 1): 8, (2, 2, 0): 12, (3, 1, 1): 24,
                (2, 2, 2): 8, (4, 0, 0): 6, (3, 3, 1): 24}
    for hkl, m in expected.items():
        assert symmetry.reflection_multiplicity(hkl, sg) == m


def test_f_centering_absences():
    sg = symmetry.space_group(_load("nacl"))
    for absent in [(1, 0, 0), (1, 1, 0), (2, 1, 0), (2, 1, 1)]:
        assert symmetry.is_absent(absent, sg)
    for present in [(1, 1, 1), (2, 0, 0), (2, 2, 0)]:
        assert not symmetry.is_absent(present, sg)


def test_generated_reflections_obey_f_centering_and_window():
    st = _load("nacl")
    refs = reflections.generate_reflections(st, CU_KA, two_theta_min=10, two_theta_max=80)
    assert refs
    for r in refs:
        assert 10 <= r.two_theta <= 80
        h = r.hkl
        all_even = all(v % 2 == 0 for v in h)
        all_odd = all(v % 2 == 1 for v in h)
        assert all_even or all_odd  # F-centring reflection condition
    # reflections are returned sorted by 2theta
    assert refs == sorted(refs, key=lambda r: r.two_theta)


# --------------------------------------------------------------------------- #
# CIF reading
# --------------------------------------------------------------------------- #

def test_cif_reading_populates_model():
    st = _load("nacl")
    assert st.cell.a.value == pytest.approx(5.64056)
    assert st.cell.gamma.value == pytest.approx(90.0)
    assert st.space_group == "F m -3 m"
    labels = {a.label for a in st.atoms}
    assert labels == {"Na1", "Cl1"}
    assert {a.element for a in st.atoms} == {"Na1+", "Cl1-"}


def test_u_to_b_conversion():
    st = _load("si")  # U_iso = 0.0046 in the CIF
    b = st.atoms[0].b_iso.value
    assert b == pytest.approx(_EIGHT_PI2 * 0.0046, rel=1e-9)
    assert st.atoms[0].b_iso.unit == "A^2"
