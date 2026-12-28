"""M5 tests: forward model, corrections, background, optimiser, agreement indices.

Refinement tests follow the spec's recipe: simulate a pattern from a known model,
add Poisson noise, refine from a perturbed start, and check parameter recovery
and a goodness-of-fit near 1. Pseudo-Voigt mode is used for speed.
"""

from __future__ import annotations

import numpy as np
import pytest

from xrdrefine.crystal.structure import Phase
from xrdrefine.io.patterns import PatternData
from xrdrefine.model import corrections
from xrdrefine.model.background import Background, Hump
from xrdrefine.model.instrument import Instrument
from xrdrefine.model.pattern_model import PatternModel
from xrdrefine.refine.parameters import Parameter
from xrdrefine.refine.refinement import Refinement
from xrdrefine.refine.statistics import agreement_indices

DATA_NACL = "tests/data/nacl.cif"


def _pv_instrument(w=0.02):
    inst = Instrument.bragg_brentano(anode="Cu", profile_mode="pseudovoigt")
    inst.caglioti.w = Parameter(value=w, lower=0.0)
    return inst


def _nacl_phase(a=5.64056, scale=1.0):
    ph = Phase.from_cif(DATA_NACL)
    ph.scale = Parameter(value=scale, lower=0.0)
    ph.structure.cell.a = Parameter(value=a, vary=False, lower=5.5, upper=5.8)
    return ph


def _simulate(seed=0, bkg_level=20.0, two_theta=(25, 75, 2600)):
    inst = _pv_instrument()
    ph = _nacl_phase()
    tt = np.linspace(*two_theta)
    bg = Background.chebyshev(1)
    bg.coeffs = [Parameter(value=bkg_level, vary=False), Parameter(value=0.0, vary=False)]
    model = PatternModel(PatternData(tt, np.zeros_like(tt), np.ones_like(tt)),
                         [ph], inst, bg, mode="rietveld")
    y = model.evaluate()
    rng = np.random.default_rng(seed)
    yobs = rng.poisson(np.maximum(y, 0)).astype(float)
    return PatternData(tt, yobs, np.sqrt(np.maximum(yobs, 1.0))), inst, y


# --------------------------------------------------------------------------- #
# Background
# --------------------------------------------------------------------------- #

def test_chebyshev_background_constant_is_flat():
    bg = Background.chebyshev(3)
    bg.coeffs = [Parameter(value=5.0)] + [Parameter(value=0.0)] * 3
    bg.set_range(10, 80)
    y = bg.evaluate(np.linspace(10, 80, 50))
    np.testing.assert_allclose(y, 5.0)


def test_background_params_count_and_hump():
    bg = Background.chebyshev(2)
    bg.humps = [Hump(Parameter(value=10.0), Parameter(value=25.0), Parameter(value=8.0))]
    bg.one_over_x = Parameter(value=100.0)
    names = [n for n, _ in bg.parameters()]
    assert any("cheb.0" in n for n in names)
    assert any("one_over_x" in n for n in names)
    assert any("hump.0.height" in n for n in names)
    # hump adds a bump near its centre
    y = bg.evaluate(np.array([25.0, 60.0]))
    assert y[0] > y[1]


# --------------------------------------------------------------------------- #
# Corrections
# --------------------------------------------------------------------------- #

def test_lorentz_polarization_positive_and_monochromator_differs():
    tt = np.array([20.0, 60.0, 120.0])
    lp = corrections.lorentz_polarization(tt)
    assert np.all(lp > 0)
    lp_mono = corrections.lorentz_polarization(tt, monochromator_two_theta_deg=26.6)
    assert not np.allclose(lp, lp_mono)


def test_displacement_shift_sign():
    # positive displacement -> negative 2theta shift below 90 deg
    s = corrections.displacement_shift_deg(30.0, 0.1, 240.0)
    assert s < 0


def test_march_dollase_identity_and_texture():
    ph = _nacl_phase()
    gstar = corrections.reciprocal_metric(ph.structure.gemmi_cell())
    from xrdrefine.crystal import symmetry
    sg = symmetry.space_group(ph.structure)
    orbit_200 = np.array(sorted(symmetry._laue_orbit((2, 0, 0), sg)), dtype=float)
    orbit_111 = np.array(sorted(symmetry._laue_orbit((1, 1, 1), sg)), dtype=float)
    md1 = corrections.MarchDollase((0, 0, 1), Parameter(value=1.0))
    assert md1.factor((2, 0, 0), gstar, orbit_200) == pytest.approx(1.0, abs=1e-9)
    md = corrections.MarchDollase((0, 0, 1), Parameter(value=0.6))
    # (200) and (111) lie in different Laue orbits -> different orbit-averaged MD.
    # (In cubic, (200) and (002) ARE in the same orbit, so they must match.)
    f200 = md.factor((2, 0, 0), gstar, orbit_200)
    f111 = md.factor((1, 1, 1), gstar, orbit_111)
    assert f200 != pytest.approx(1.0)
    assert f200 != pytest.approx(f111)  # texture is anisotropic across orbits


# --------------------------------------------------------------------------- #
# Agreement indices
# --------------------------------------------------------------------------- #

def test_agreement_perfect_fit():
    y = np.array([100.0, 200.0, 150.0])
    s = agreement_indices(y, y, np.sqrt(y), n_params=1)
    assert s["rwp"] == pytest.approx(0.0)
    assert s["gof"] == pytest.approx(0.0)


def test_agreement_gof_scales_with_misfit():
    yo = np.array([100.0, 200.0, 150.0])
    yc = yo + np.array([5.0, -5.0, 5.0])
    s = agreement_indices(yo, yc, np.sqrt(yo), n_params=1)
    assert s["rwp"] > 0 and s["gof"] > 0


# --------------------------------------------------------------------------- #
# Forward model
# --------------------------------------------------------------------------- #

def test_forward_model_peak_positions():
    _, inst, _ = _simulate()
    ph = _nacl_phase()
    tt = np.linspace(25, 75, 2600)
    bg = Background.chebyshev(0)
    bg.coeffs = [Parameter(value=0.0, vary=False)]
    y = PatternModel(PatternData(tt, np.zeros_like(tt), np.ones_like(tt)),
                     [ph], inst, bg, mode="rietveld").evaluate()
    # NaCl (200) sits near 31.7 deg with Cu Ka
    peak_region = (tt > 31.0) & (tt < 32.3)
    assert y[peak_region].max() > 100 * y[~peak_region].mean()


# --------------------------------------------------------------------------- #
# Refinement: recovery
# --------------------------------------------------------------------------- #

def test_rietveld_recovers_lattice_scale_background():
    pat, inst, _ = _simulate(seed=1)
    ph = _nacl_phase(a=5.6385, scale=0.75)
    ph.scale.vary = True
    ph.structure.cell.a = Parameter(value=5.6385, vary=True, lower=5.6, upper=5.68)
    bg = Background.chebyshev(2)
    bg.coeffs = [Parameter(value=12.0, vary=True), Parameter(value=0.0, vary=True),
                 Parameter(value=0.0, vary=True)]
    res = Refinement(pat, ph, inst, background=bg).fit(mode="rietveld")
    assert res.status == "converged"
    assert ph.structure.cell.a.value == pytest.approx(5.64056, abs=1e-3)
    assert ph.scale.value == pytest.approx(1.0, rel=0.1)
    assert 0.7 < res.agreement.gof < 1.4
    assert ph.structure.cell.a.esd is not None and ph.structure.cell.a.esd > 0


def test_analytic_jacobian_columns_match_finite_difference():
    """The analytic (linear-parameter) Jacobian columns must equal finite diffs.

    Background Chebyshev coefficients, the amorphous-hump height, and the Rietveld
    scale enter y_calc linearly; lm._analytic_columns builds their d y/d p columns
    in closed form. Each must reproduce a central finite difference to high
    precision, while a nonlinear parameter (cell a) is correctly left out.
    """
    from xrdrefine.refine import lm

    pat, inst, _ = _simulate(seed=1)
    ph = _nacl_phase(a=5.6400, scale=0.9)
    ph.scale.vary = True
    ph.structure.cell.a = Parameter(value=5.6400, vary=True, lower=5.6, upper=5.68)
    bg = Background.chebyshev(2)
    bg.coeffs = [Parameter(value=15.0, vary=True), Parameter(value=1.0, vary=True),
                 Parameter(value=0.0, vary=False)]
    bg.humps = [Hump(Parameter(value=5.0, vary=True), Parameter(value=45.0),
                     Parameter(value=8.0))]
    model = PatternModel(pat, [ph], inst, bg, mode="rietveld")

    named = model.parameters()
    free = [(n, p) for n, p in named if p.vary and p.constraint is None]
    mask = model._mask
    _, braggs, _ = model.evaluate_parts()
    cols = lm._analytic_columns(model, free, mask, braggs)

    linear = {"phase.0.scale", "background.cheb.0", "background.cheb.1",
              "background.hump.0.height"}
    for j, (name, p) in enumerate(free):
        if name == "phase.0.cell.a":
            assert j not in cols          # nonlinear -> finite-differenced
            continue
        assert name in linear and j in cols
        old = p.value
        # These parameters are exactly linear, so a *large* step is safe and
        # avoids catastrophic cancellation against the (unchanging) sharp peaks,
        # which dominate y and would otherwise swamp the tiny background change.
        dp = (abs(old) + 1.0) * 1e-3
        p.value = old + dp
        yp = model.evaluate()[mask]
        p.value = old - dp
        ym = model.evaluate()[mask]
        p.value = old
        fd = (yp - ym) / (2.0 * dp)        # d y_calc / d p
        analytic = cols[j]                 # _analytic_columns returns raw d y/d p
        denom = np.abs(fd).max() + 1e-9
        assert np.abs(analytic - fd).max() / denom < 1e-5


def test_zero_shift_recovered():
    pat, inst, _ = _simulate(seed=3)
    # introduce a known zero offset into the data by shifting the grid
    pat = PatternData(pat.two_theta + 0.05, pat.intensity, pat.sigma)
    ph = _nacl_phase()
    bg = Background.chebyshev(1)
    bg.coeffs = [Parameter(value=20.0, vary=True), Parameter(value=0.0, vary=True)]
    zero = Parameter(value=0.0, vary=True, lower=-0.3, upper=0.3)
    res = Refinement(pat, ph, inst, background=bg, zero=zero).fit()
    assert zero.value == pytest.approx(0.05, abs=0.01)
    assert res.status == "converged"


def test_lebail_fits_well():
    pat, inst, _ = _simulate(seed=2)
    ph = _nacl_phase()
    ph.structure.cell.a = Parameter(value=5.6402, vary=True, lower=5.6, upper=5.68)
    bg = Background.chebyshev(1)
    bg.coeffs = [Parameter(value=18.0, vary=True), Parameter(value=0.0, vary=True)]
    res = Refinement(pat, ph, inst, background=bg).fit(mode="lebail")
    assert res.agreement.gof < 1.5
    assert ph.structure.cell.a.value == pytest.approx(5.64056, abs=2e-3)


def test_pawley_fits_well():
    pat, inst, _ = _simulate(seed=2)
    ph = _nacl_phase()
    bg = Background.chebyshev(1)
    bg.coeffs = [Parameter(value=18.0, vary=True), Parameter(value=0.0, vary=True)]
    res = Refinement(pat, ph, inst, background=bg).fit(mode="pawley")
    assert res.agreement.gof < 1.5


def test_at_bound_warning():
    pat, inst, _ = _simulate(seed=4)
    ph = _nacl_phase(scale=1.0)
    ph.scale.vary = True
    bg = Background.chebyshev(1)
    # force a coefficient to a tight bound it will want to cross
    c0 = Parameter(value=5.0, vary=True, lower=5.0, upper=5.2)
    bg.coeffs = [c0, Parameter(value=0.0, vary=True)]
    res = Refinement(pat, ph, inst, background=bg).fit()
    assert any("bound" in w for w in res.warnings)
