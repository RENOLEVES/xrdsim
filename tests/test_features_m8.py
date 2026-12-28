"""M8 feature tests: anisotropic ADPs, spherical-harmonics PO, diffuse scattering.

These three capabilities extend the forward model beyond the isotropic /
March-Dollase / Bragg-only core. Each test pins the new physics against an
independent hand calculation or an exact limit in which the new model must
reduce to the old one (spec rule 3: physics first, tested against known numbers).
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from xrdrefine.crystal.scattering import structure_factors
from xrdrefine.crystal.structure import Phase, Structure
from xrdrefine.io.cif import write_cif_text
from xrdrefine.model.corrections import SphericalHarmonics, reciprocal_metric
from xrdrefine.model.diffuse import DiffuseScattering
from xrdrefine.refine.parameters import Parameter

DATA = Path(__file__).parent / "data"
CU_KA = 1.5405980
_EIGHT_PI2 = 8.0 * math.pi * math.pi


def _si() -> Structure:
    return Structure.from_cif(DATA / "si.cif")


def _set_aniso(st: Structure, u6) -> None:
    for a in st.atoms:
        a.u_aniso = [Parameter(value=float(v)) for v in u6]


# --------------------------------------------------------------------------- #
# 1. Anisotropic ADPs
# --------------------------------------------------------------------------- #

def test_aniso_reduces_to_isotropic():
    """U = (B/8pi^2) * I must give exactly the isotropic Debye-Waller |F|."""
    st = _si()
    b = st.atoms[0].b_iso.value
    refs = [(1, 1, 1), (2, 2, 0), (3, 1, 1), (4, 0, 0), (3, 3, 1)]
    f_iso = np.abs(structure_factors(st, refs))
    u = b / _EIGHT_PI2
    _set_aniso(st, (u, u, u, 0.0, 0.0, 0.0))
    f_aniso = np.abs(structure_factors(st, refs))
    assert np.allclose(f_iso, f_aniso, atol=1e-9)


def test_aniso_direction_damps_matching_axis():
    """A U tensor elongated along a* damps (h00) more than (00l) in a cubic cell.

    The symmetry transform beta -> R beta R^T is what routes the large U11 onto
    the h00 class and the small U33 onto 00l; getting it wrong would make the two
    equal (as in the isotropic case).
    """
    st = _si()
    _set_aniso(st, (0.03, 0.004, 0.004, 0.0, 0.0, 0.0))  # big along a*, small b*,c*
    f_h00 = abs(structure_factors(st, [(4, 0, 0)])[0])
    f_00l = abs(structure_factors(st, [(0, 0, 4)])[0])
    assert f_h00 < f_00l  # stronger damping where U is larger


def test_cif_aniso_round_trip():
    """write_cif emits an aniso_U loop that gemmi reads back to the same tensor."""
    import gemmi

    st = _si()
    u6 = (0.012, 0.008, 0.010, 0.001, -0.002, 0.003)
    _set_aniso(st, u6)
    text = write_cif_text(st)
    assert "_atom_site_aniso_U_11" in text
    block = gemmi.cif.read_string(text).sole_block()
    back = Structure.from_gemmi_small_structure(
        gemmi.make_small_structure_from_block(block)
    )
    assert back.atoms[0].u_aniso is not None
    got = [p.value for p in back.atoms[0].u_aniso]
    assert np.allclose(got, u6, atol=1e-6)


# --------------------------------------------------------------------------- #
# 2. Spherical-harmonics preferred orientation
# --------------------------------------------------------------------------- #

def test_spherical_harmonics_no_texture_is_unity():
    st = _si()
    gstar = reciprocal_metric(st.gemmi_cell())
    sh = SphericalHarmonics.order((0, 0, 1), lmax=6)
    assert sh.factor((1, 1, 1), gstar, [(1, 1, 1), (1, -1, 1)]) == pytest.approx(1.0)


def test_spherical_harmonics_matches_legendre_by_hand():
    """A pure c_2 term equals the orbit-averaged 1 + c2 P2(cos alpha)."""
    st = _si()
    gstar = reciprocal_metric(st.gemmi_cell())
    sh = SphericalHarmonics.order((0, 0, 1), lmax=2)
    sh.coeffs[0].value = 0.25
    orbit = [(1, 0, 0), (0, 0, 1)]
    got = sh.factor((1, 0, 0), gstar, orbit)

    # P2(cos alpha) with alpha = angle to (0,0,1): 90 deg for (100), 0 deg for (001)
    def p2(x):
        return 0.5 * (3 * x * x - 1)

    expect = np.mean([1 + 0.25 * p2(0.0), 1 + 0.25 * p2(1.0)])
    assert got == pytest.approx(expect, rel=1e-6)


def test_spherical_harmonics_parameters_named_and_in_model():
    pattern = _toy_pattern()
    st = _si()
    ph = Phase(structure=st, scale=Parameter(value=1.0, lower=0.0),
               preferred_orientation=SphericalHarmonics.order((0, 0, 1), lmax=4))
    from xrdrefine.model.background import Background
    from xrdrefine.model.instrument import Instrument
    from xrdrefine.model.pattern_model import PatternModel

    model = PatternModel(pattern, [ph], Instrument.bragg_brentano(anode="Cu"),
                         Background.chebyshev(2))
    names = [n for n, _ in model.parameters()]
    assert any(n.endswith(".po.sph_c2") for n in names)
    assert any(n.endswith(".po.sph_c4") for n in names)
    assert np.all(np.isfinite(model.evaluate()))


# --------------------------------------------------------------------------- #
# 3. Diffuse scattering (TDS + Compton)
# --------------------------------------------------------------------------- #

def test_compton_limits():
    """I_inc -> 0 at s=0 and climbs towards sum(Z) (= 8*14 for Si) at high s."""
    st = _si()
    d = DiffuseScattering.enabled(compton=1.0, tds=0.0)
    lo = d.evaluate(np.array([0.2]), st, CU_KA)[0]
    hi = d.evaluate(np.array([160.0]), st, CU_KA)[0]
    assert lo < 0.05
    assert 0.6 * 8 * 14 < hi < 8 * 14


def test_compton_monotonic():
    st = _si()
    d = DiffuseScattering.enabled(compton=1.0, tds=0.0)
    tt = np.linspace(2, 150, 300)
    y = d.evaluate(tt, st, CU_KA)
    assert np.all(np.diff(y) > -1e-9)
    assert np.all(y >= 0)


def test_tds_vanishes_at_zero_angle():
    st = _si()
    d = DiffuseScattering.enabled(compton=0.0, tds=1.0)
    lo = d.evaluate(np.array([0.1]), st, CU_KA)[0]
    hi = d.evaluate(np.array([120.0]), st, CU_KA)[0]
    assert lo >= 0.0
    assert lo < 1e-4 * hi  # negligible at s -> 0, grows strongly with angle
    assert hi > 0.0


def test_diffuse_off_by_default_is_back_compatible():
    """A default DiffuseScattering (scales 0) adds nothing to y_calc."""
    pattern = _toy_pattern()
    from xrdrefine.model.background import Background
    from xrdrefine.model.instrument import Instrument
    from xrdrefine.model.pattern_model import PatternModel

    st = _si()
    inst = Instrument.bragg_brentano(anode="Cu")
    bkg = Background.chebyshev(2)
    base = PatternModel(pattern, [Phase(st, Parameter(value=1.0, lower=0.0))],
                        inst, bkg).evaluate()
    st2 = _si()
    withd = PatternModel(
        pattern,
        [Phase(st2, Parameter(value=1.0, lower=0.0), diffuse=DiffuseScattering())],
        inst, Background.chebyshev(2),
    ).evaluate()
    assert np.allclose(base, withd)


def test_diffuse_adds_positive_background_and_exposes_params():
    pattern = _toy_pattern()
    from xrdrefine.model.background import Background
    from xrdrefine.model.instrument import Instrument
    from xrdrefine.model.pattern_model import PatternModel

    inst = Instrument.bragg_brentano(anode="Cu")
    st = _si()
    base = PatternModel(pattern, [Phase(st, Parameter(value=1.0, lower=0.0))],
                        inst, Background.chebyshev(2)).evaluate()
    st2 = _si()
    ph = Phase(st2, Parameter(value=1.0, lower=0.0),
               diffuse=DiffuseScattering.enabled(compton=1e-3, tds=1e-3))
    model = PatternModel(pattern, [ph], inst, Background.chebyshev(2))
    y = model.evaluate()
    assert np.all(y - base >= -1e-9)
    assert (y - base).sum() > 0
    names = [n for n, _ in model.parameters()]
    assert any(n.endswith(".diffuse.compton") for n in names)
    assert any(n.endswith(".diffuse.tds") for n in names)


def test_auto_plan_has_optional_diffuse_stage():
    from xrdrefine.refine.plans import auto_plan

    stages = {s.name: s for s in auto_plan().stages}
    assert "diffuse" in stages
    assert stages["diffuse"].optional


def _toy_pattern():
    from xrdrefine.io.patterns import PatternData

    tt = np.arange(10.0, 90.0, 0.1)
    y = np.full_like(tt, 50.0)
    return PatternData(two_theta=tt, intensity=y, sigma=np.sqrt(y))
