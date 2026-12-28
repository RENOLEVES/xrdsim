"""M6 tests: staged refinement plans (with rollback) and quantitative phase analysis."""

from __future__ import annotations

import numpy as np
import pytest

from xrdrefine.crystal.structure import Phase
from xrdrefine.io.patterns import PatternData
from xrdrefine.model.background import Background
from xrdrefine.model.corrections import MarchDollase
from xrdrefine.model.instrument import Instrument
from xrdrefine.model.pattern_model import PatternModel
from xrdrefine.refine import plans
from xrdrefine.refine.parameters import Parameter
from xrdrefine.refine.qpa import amorphous_content, cell_mass, weight_fractions
from xrdrefine.refine.refinement import Refinement


def _pv_instrument():
    inst = Instrument.bragg_brentano(anode="Cu", profile_mode="pseudovoigt")
    inst.caglioti.w = Parameter(value=0.02, lower=0.0)
    return inst


def _nacl(a=5.64056, scale=1.0, vary_a=False):
    ph = Phase.from_cif("tests/data/nacl.cif")
    ph.scale = Parameter(value=scale, lower=0.0)
    ph.structure.cell.a = Parameter(value=a, vary=vary_a, lower=5.5, upper=5.8)
    ph.name = "NaCl"
    return ph


def _simulate(seed=0, bkg=30.0):
    inst = _pv_instrument()
    ph = _nacl()
    tt = np.linspace(25, 75, 2600)
    bg = Background.chebyshev(1)
    bg.coeffs = [Parameter(value=bkg, vary=False), Parameter(value=0.0, vary=False)]
    y = PatternModel(PatternData(tt, np.zeros_like(tt), np.ones_like(tt)),
                     [ph], inst, bg, mode="rietveld").evaluate()
    yobs = np.random.default_rng(seed).poisson(np.maximum(y, 0)).astype(float)
    return PatternData(tt, yobs, np.sqrt(np.maximum(yobs, 1.0))), inst


# --------------------------------------------------------------------------- #
# Plan structure
# --------------------------------------------------------------------------- #

def test_auto_plan_order():
    plan = plans.auto_plan()
    names = [s.name for s in plan.stages]
    assert names[:5] == ["background_scale", "lattice", "size", "strain",
                         "preferred_orientation"]
    assert "adp" in names
    assert plans.auto_plan(refine_occupancy=True).stages[-1].name == "occupancy"


# --------------------------------------------------------------------------- #
# Staged refinement
# --------------------------------------------------------------------------- #

def test_auto_plan_recovers_and_logs_stages():
    pat, inst = _simulate(seed=5)
    ph = _nacl(a=5.6385, scale=0.6)
    ph.structure.cell.a = Parameter(value=5.6385, lower=5.6, upper=5.68)
    res = Refinement(pat, ph, inst, background=Background.chebyshev(2)).run(plan="auto")
    assert res.status == "converged"
    assert ph.structure.cell.a.value == pytest.approx(5.64056, abs=1e-3)
    assert 0.7 < res.agreement.gof < 1.4
    # the stage log is present and background_scale came first and was accepted
    assert res.stages[0]["name"] == "background_scale"
    assert res.stages[0]["status"] == "accepted"
    # the big improvement happens early (background+scale drops Rwp a lot)
    assert res.stages[0]["rwp_after"] < res.stages[0]["rwp_before"]


def test_preferred_orientation_rolled_back_when_not_warranted():
    # data has NO texture; freeing March-Dollase r must not survive the F-test
    pat, inst = _simulate(seed=7)
    ph = _nacl()
    ph.structure.cell.a = Parameter(value=5.64056, lower=5.6, upper=5.68)
    ph.preferred_orientation = MarchDollase((0, 0, 1), Parameter(value=1.0, lower=0.1, upper=3.0))
    res = Refinement(pat, ph, inst, background=Background.chebyshev(2)).run(plan="auto")
    po_stage = next(s for s in res.stages if s["name"] == "preferred_orientation")
    assert po_stage["status"] == "rolled_back"
    assert ph.preferred_orientation.r.value == pytest.approx(1.0)  # restored
    assert any("preferred_orientation" in w for w in res.warnings)


def test_user_defined_plan():
    pat, inst = _simulate(seed=8)
    ph = _nacl(scale=0.7)
    custom = [plans.Stage("bkg_scale", ("background.", ".scale"))]
    res = Refinement(pat, ph, inst, background=Background.chebyshev(2)).run(plan=custom)
    assert res.status == "converged"
    assert [s["name"] for s in res.stages] == ["bkg_scale"]
    assert ph.scale.value == pytest.approx(1.0, rel=0.1)


def test_stage_skipped_when_no_match():
    pat, inst = _simulate(seed=9)
    ph = _nacl()
    custom = [plans.Stage("nonexistent", (".does_not_exist",))]
    res = Refinement(pat, ph, inst, background=Background.chebyshev(1)).run(plan=custom)
    assert res.stages[0]["status"] == "skipped"


# --------------------------------------------------------------------------- #
# QPA
# --------------------------------------------------------------------------- #

def test_cell_mass():
    assert cell_mass(_nacl().structure) == pytest.approx(4 * (22.99 + 35.45), rel=1e-3)
    caf2 = Phase.from_cif("tests/data/caf2.cif")
    assert cell_mass(caf2.structure) == pytest.approx(4 * 40.078 + 8 * 18.998, rel=1e-3)


def test_weight_fractions_sum_to_one_and_match_zmv():
    nacl = _nacl()
    caf2 = Phase.from_cif("tests/data/caf2.cif")
    caf2.scale = Parameter(value=1.0)
    caf2.name = "CaF2"
    wf = weight_fractions([nacl, caf2])
    assert sum(wf.values()) == pytest.approx(1.0)
    from xrdrefine.refine.qpa import zmv
    expect_nacl = zmv(nacl) / (zmv(nacl) + zmv(caf2))
    assert wf["NaCl"] == pytest.approx(expect_nacl)


def test_single_phase_is_hundred_percent():
    wf = weight_fractions([_nacl()])
    assert wf["NaCl"] == pytest.approx(1.0)


def test_amorphous_from_internal_standard():
    nacl = _nacl()
    caf2 = Phase.from_cif("tests/data/caf2.cif")
    caf2.scale = Parameter(value=1.0)
    caf2.name = "CaF2"
    wf = weight_fractions([nacl, caf2])
    out = amorphous_content([nacl, caf2], "CaF2", 0.2)
    # amorphous = 1 - known/measured
    assert out["amorphous"] == pytest.approx(1.0 - 0.2 / wf["CaF2"])
    assert out["CaF2"] == pytest.approx(0.2)


def test_amorphous_unknown_standard_raises():
    with pytest.raises(ValueError, match="standard"):
        amorphous_content([_nacl()], "Quartz", 0.2)
