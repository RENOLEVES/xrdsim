"""M4 tests: pseudo-Voigt, sample broadening, and the FPA convolution engine.

FPA peak shapes are validated against *analytic references and physical limits*
(emission-line positions and intensity ratio, Scherrer size law, the
Finger-Cox-Jephcoat asymmetry sign vs 2theta, area conservation, and the
Caglioti-like FWHM minimum). A quantitative cross-check against GSAS-II / the
NIST FPA benchmark is pending that reference data (see docs/VALIDATION.md).
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from xrdrefine.model.instrument import Instrument
from xrdrefine.profile import convolution as conv
from xrdrefine.profile import fpa, sample
from xrdrefine.profile import pseudovoigt as pv


def _fwhm(x, y):
    half = y.max() / 2.0
    idx = np.where(y >= half)[0]
    return x[idx[-1]] - x[idx[0]]


def _area(x, y):
    return float(np.trapezoid(y, x))


# --------------------------------------------------------------------------- #
# Pseudo-Voigt
# --------------------------------------------------------------------------- #

def test_gaussian_normalised_with_correct_fwhm():
    x = np.linspace(-10, 10, 400001)
    g = pv.gaussian(x, 0.0, 1.3)
    assert _area(x, g) == pytest.approx(1.0, abs=1e-4)
    assert _fwhm(x, g) == pytest.approx(1.3, abs=2e-3)


def test_lorentzian_fwhm_correct():
    x = np.linspace(-200, 200, 4000001)  # wide: Lorentzian has heavy tails
    ll = pv.lorentzian(x, 0.0, 0.8)
    assert _area(x, ll) == pytest.approx(1.0, abs=2e-3)
    assert _fwhm(x, ll) == pytest.approx(0.8, abs=2e-3)


def test_tch_limits():
    f, eta = pv.tch_fwhm_eta(1.0, 0.0)
    assert eta == pytest.approx(0.0) and f == pytest.approx(1.0)  # pure Gaussian
    f, eta = pv.tch_fwhm_eta(0.0, 1.0)
    assert eta == pytest.approx(1.0) and f == pytest.approx(1.0)  # pure Lorentzian


def test_caglioti_widths_increase_with_angle():
    tt = np.array([20.0, 60.0, 100.0])
    fg = pv.gaussian_fwhm(tt, u=0.02, v=0.0, w=0.002)
    assert np.all(np.diff(fg) > 0)  # U tan^2 term grows
    fl = pv.lorentzian_fwhm(tt, x=0.0, y=0.05)  # size term ~1/cos
    assert np.all(np.diff(fl) > 0)


def test_pseudo_voigt_profile_normalised():
    # wide window: the eta=0.5 Lorentzian component has heavy tails
    x = np.linspace(-120, 120, 1200001)
    p = pv.pseudo_voigt(x, 0.0, 1.0, 0.5)
    assert _area(x, p) == pytest.approx(1.0, abs=3e-3)


# --------------------------------------------------------------------------- #
# Sample broadening
# --------------------------------------------------------------------------- #

def test_scherrer_size_matches_hand_calc():
    got = float(sample.size_fwhm_deg(30.0, 100.0, 1.5406))
    hand = 180 / math.pi * 0.9 * 1.5406 / (1000.0 * math.cos(math.radians(15.0)))
    assert got == pytest.approx(hand, rel=1e-9)


def test_size_broadening_scales_inverse_cos():
    f20 = float(sample.size_fwhm_deg(20.0, 50.0, 1.5406))
    f100 = float(sample.size_fwhm_deg(100.0, 50.0, 1.5406))
    assert f100 > f20  # 1/cos(theta) grows with angle


def test_strain_broadening_scales_tan():
    f20 = float(sample.strain_fwhm_deg(20.0, 0.002))
    f100 = float(sample.strain_fwhm_deg(100.0, 0.002))
    assert f100 > f20
    assert float(sample.strain_fwhm_deg(0.0, 0.002)) == pytest.approx(0.0)


def test_size_requires_positive():
    with pytest.raises(ValueError):
        sample.size_fwhm_deg(30.0, 0.0, 1.5406)


# --------------------------------------------------------------------------- #
# FPA engine
# --------------------------------------------------------------------------- #

def test_emission_lines_normalised_and_cu_has_four():
    lines = fpa.emission_lines("Cu")
    assert len(lines) == 4
    assert sum(i for _, i, _ in lines) == pytest.approx(1.0)
    # Ka2 group is roughly half the Ka1 group
    ka1 = lines[0][1] + lines[1][1]
    ka2 = lines[2][1] + lines[3][1]
    assert 0.3 < ka2 / ka1 < 0.6


def test_emission_doublet_splitting_grows_with_angle():
    grid = conv.uniform_grid(2.5, 0.002)
    sep = []
    for tt in (30.0, 120.0):
        e = fpa.emission_kernel(grid, tt, "Cu")
        peaks = grid[e > e.max() * 0.2]
        sep.append(peaks.max() - peaks.min())
    assert sep[1] > sep[0] * 3  # splitting ~ tan(theta)


def test_axial_divergence_asymmetry_sign():
    grid = conv.uniform_grid(2.5, 0.002)
    step = grid[1] - grid[0]
    c_low = float(np.sum(grid * fpa.axial_divergence_kernel(grid, 30.0, 2.5, 2.5)) * step)
    c_90 = float(np.sum(grid * fpa.axial_divergence_kernel(grid, 90.0, 2.5, 2.5)) * step)
    c_high = float(np.sum(grid * fpa.axial_divergence_kernel(grid, 140.0, 2.5, 2.5)) * step)
    assert c_low < -1e-3      # low-angle tail below 90 deg
    assert abs(c_90) < 1e-4   # symmetric at 90 deg
    assert c_high > 1e-3      # high-angle tail above 90 deg


def test_source_kernel_is_area_normalised_box():
    grid = conv.uniform_grid(2.5, 0.002)
    step = grid[1] - grid[0]
    k = fpa.source_kernel(grid, 0.08)
    assert conv.area(k, step) == pytest.approx(1.0, abs=1e-6)
    # a wider source broadens the convolved peak more
    base = fpa.fpa_profile(np.linspace(58.5, 61.5, 6000), 60.0, anode="Cu",
                           receiving_slit_deg=0.05)
    wide = fpa.fpa_profile(np.linspace(58.5, 61.5, 6000), 60.0, anode="Cu",
                           receiving_slit_deg=0.05, source_width_deg=0.12)
    out = np.linspace(58.5, 61.5, 6000)
    assert _fwhm(out, wide) > _fwhm(out, base)


def test_transparency_tail_is_low_angle_and_grows_toward_90():
    grid = conv.uniform_grid(2.5, 0.002)
    step = grid[1] - grid[0]
    k = fpa.transparency_kernel(grid, 45.0, mu_r=200.0)
    assert conv.area(k, step) == pytest.approx(1.0, abs=1e-6)
    centroid = float(np.sum(grid * k) * step)
    assert centroid < -1e-3                       # tail toward low 2theta
    # width ~ sin(2theta)/(2 mu R): larger near 90 deg than near 30 deg
    w30 = -float(np.sum(grid * fpa.transparency_kernel(grid, 30.0, 200.0)) * step)
    w80 = -float(np.sum(grid * fpa.transparency_kernel(grid, 80.0, 200.0)) * step)
    assert w80 > w30
    # a strong absorber (large mu_r) is negligible -> essentially a delta
    sharp = fpa.transparency_kernel(grid, 45.0, mu_r=1e5)
    assert abs(float(np.sum(grid * sharp) * step)) < 1e-4


def test_instrument_fpa_source_and_absorption_broaden():
    from xrdrefine.model.instrument import Instrument

    def fwhm(inst, c):
        g = np.linspace(c - 1.2, c + 1.2, 7000)
        p = inst.peak_profile(g, c, size_nm=5000.0, strain=0.0)
        above = g[p >= p.max() / 2]
        return above[-1] - above[0]

    sharp = Instrument.bragg_brentano(anode="Cu", receiving_slit_deg=0.05)
    broad = Instrument.bragg_brentano(anode="Cu", receiving_slit_deg=0.05,
                                      source_width_mm=0.3, absorption_1_cm=40.0)
    assert fwhm(broad, 40.0) > fwhm(sharp, 40.0)


def test_component_kernels_area_normalised():
    grid = conv.uniform_grid(2.5, 0.002)
    step = grid[1] - grid[0]
    for k in (
        fpa.emission_kernel(grid, 60.0, "Cu"),
        fpa.axial_divergence_kernel(grid, 60.0, 2.5, 2.5),
        fpa.box_kernel(grid, 0.1),
    ):
        assert conv.area(k, step) == pytest.approx(1.0, abs=1e-6)


def test_fpa_profile_area_and_size_broadening():
    out = np.linspace(57.5, 62.5, 8000)
    p0 = fpa.fpa_profile(out, 60.0, anode="Cu", receiving_slit_deg=0.05)
    p1 = fpa.fpa_profile(out, 60.0, anode="Cu", receiving_slit_deg=0.05, size_nm=20)
    assert _area(out, p0) == pytest.approx(1.0, abs=5e-3)
    assert _fwhm(out, p1) > _fwhm(out, p0)  # smaller crystallites broaden


def test_fpa_fwhm_has_midangle_minimum():
    widths = {}
    for tt in (20.0, 60.0, 130.0):
        out = np.linspace(tt - 1.5, tt + 1.5, 6000)
        widths[tt] = _fwhm(out, fpa.fpa_profile(out, tt, anode="Cu", soller1_deg=2.5,
                                                soller2_deg=2.5, receiving_slit_deg=0.05))
    assert widths[60.0] < widths[20.0]
    assert widths[60.0] < widths[130.0]


def test_instrument_kernel_is_cached():
    a = fpa.instrument_kernel(60.0, anode="Cu", soller1_deg=2.5, soller2_deg=2.5,
                              receiving_slit_deg=0.05)
    b = fpa.instrument_kernel(60.0, anode="Cu", soller1_deg=2.5, soller2_deg=2.5,
                              receiving_slit_deg=0.05)
    assert a is b  # lru_cache hit


# --------------------------------------------------------------------------- #
# Convolution helpers
# --------------------------------------------------------------------------- #

def test_convolution_preserves_area():
    grid = conv.uniform_grid(5.0, 0.002)
    step = grid[1] - grid[0]
    g1 = pv.gaussian(grid, 0.0, 0.3)
    g2 = pv.gaussian(grid, 0.0, 0.4)
    c = conv.convolve(g1, g2, step)
    assert conv.area(c, step) == pytest.approx(1.0, abs=1e-4)
    # two Gaussians convolve to a Gaussian of quadrature-summed FWHM
    assert _fwhm(grid, c) == pytest.approx(math.hypot(0.3, 0.4), abs=3e-3)


# --------------------------------------------------------------------------- #
# Instrument
# --------------------------------------------------------------------------- #

def test_bragg_brentano_builds():
    inst = Instrument.bragg_brentano(anode="Cu", radius_mm=240, divergence_slit_deg=0.5)
    assert inst.wavelength == pytest.approx(1.540598)
    assert inst.profile_mode == "fpa"


def test_unknown_anode_raises():
    with pytest.raises(ValueError, match="anode"):
        Instrument.bragg_brentano(anode="Xx")


def test_instrument_peak_profile_both_modes():
    # wide window: pseudo-Voigt + size (Lorentzian) broadening is tail-heavy
    out = np.linspace(22.0, 35.0, 13000)
    fpa_inst = Instrument.bragg_brentano(anode="Cu")
    pv_inst = Instrument.bragg_brentano(anode="Cu", profile_mode="pseudovoigt")
    pf = fpa_inst.peak_profile(out, 28.44)
    pp = pv_inst.peak_profile(out, 28.44, size_nm=80, strain=0.0005)
    assert _area(out, pf) == pytest.approx(1.0, abs=1e-2)
    assert _area(out, pp) == pytest.approx(1.0, abs=2e-2)


def test_instrument_yaml_round_trip(tmp_path):
    inst = Instrument.from_yaml("instruments/bruker_d8_lynxeye.yaml")
    assert inst.anode == "Cu"
    assert inst.geometry.goniometer_radius_mm == pytest.approx(280.0)
    assert inst.geometry.soller_primary_deg == pytest.approx(2.5)
    p = tmp_path / "rt.yaml"
    inst.to_yaml(p)
    inst2 = Instrument.from_yaml(p)
    assert inst2.geometry.goniometer_radius_mm == pytest.approx(280.0)
    assert inst2.geometry.receiving_slit_deg == pytest.approx(inst.geometry.receiving_slit_deg)
