#!/usr/bin/env python
"""Benchmark: xrdrefine against BGMN, on the same models and instrument.

Two complementary tests, both producing numbers (not just a plot):

1. **Forward-model agreement.** Compute the same multi-phase pattern with the
   bundled BGMN FPA engine and with xrdrefine's FPA forward model (resolution
   matched from the BGMN device, per ``synthetic_pattern.py``), then report a
   weighted profile R-factor between the two normalised patterns. This isolates
   how closely the two *physics* engines agree once the instrument is matched.

2. **Self-consistency (simulate -> Poisson -> refine -> recover).** Use
   xrdrefine to simulate a noise-free single-phase pattern, add Poisson counting
   noise, then run the staged ``plan="auto"`` refinement from a deliberately
   perturbed start model and check that it recovers the lattice parameter and
   lands at GOF ~ 1. This is the refinement engine's accuracy test.

Run from the repo root::

    python examples/benchmark_vs_bgmn.py
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO / "src"))

import synthetic_pattern as sp  # noqa: E402  (shares the BGMN plumbing)


# --------------------------------------------------------------------------- #
def weighted_r(y_ref: np.ndarray, y_test: np.ndarray) -> float:
    """Weighted profile R-factor (%) between two patterns, each max-normalised."""
    a = y_ref / (np.nanmax(y_ref) or 1.0)
    b = y_test / (np.nanmax(y_test) or 1.0)
    num = np.sum((a - b) ** 2)
    den = np.sum(a**2) or 1.0
    return 100.0 * math.sqrt(num / den)


def test_forward_model_agreement():
    print("=" * 70)
    print("1. FORWARD-MODEL AGREEMENT  (xrdrefine FPA vs BGMN FPA)")
    print("=" * 70)
    t0 = time.perf_counter()
    bgmn = sp.generate_by_bgmn(sp.PHASES)
    t_bgmn = time.perf_counter() - t0

    _, ger = sp._pick_device(sp._bgmn_dir())
    caglioti = sp.fit_caglioti(bgmn[0], bgmn[1])
    target = None
    if caglioti:
        u, v, w = caglioti
        th = math.radians(45.0 / 2.0)
        target = math.sqrt(max(u * math.tan(th) ** 2 + v * math.tan(th) + w, 1e-6))
    instrument = sp.fpa_instrument_for_device(ger, target)

    t0 = time.perf_counter()
    xrd = sp.generate_by_xrdsim(sp.PHASES, instrument=instrument)
    t_xrd = time.perf_counter() - t0

    # Interpolate xrdrefine onto the BGMN grid, compare the summed patterns.
    tt_b, tot_b = bgmn[0], bgmn[1]
    tt_x, tot_x = xrd[0], xrd[1]
    tot_x_on_b = np.interp(tt_b, tt_x, tot_x)
    r = weighted_r(tot_b, tot_x_on_b)

    print(f"  phases                 : {', '.join(bgmn[3])}")
    print(f"  2theta window / step   : {sp.TWO_THETA_RANGE} / {sp.STEP} deg")
    print(f"  matched FWHM(45 deg)    : {target:.3f} deg" if target else "  (no match)")
    print(f"  source width (fitted)  : {instrument.geometry.source_width_mm:.3f} mm")
    print(f"  weighted profile R     : {r:.2f} %  (normalised patterns)")
    print(f"  BGMN forward time      : {t_bgmn:.2f} s")
    print(f"  xrdrefine forward time : {t_xrd:.2f} s")
    return r


def test_self_consistency():
    print()
    print("=" * 70)
    print("2. SELF-CONSISTENCY  (simulate -> Poisson -> refine -> recover)")
    print("=" * 70)
    from xrdrefine.crystal.structure import Phase
    from xrdrefine.io.patterns import PatternData
    from xrdrefine.model.background import Background
    from xrdrefine.model.instrument import Instrument
    from xrdrefine.model.pattern_model import PatternModel
    from xrdrefine.refine.parameters import Parameter
    from xrdrefine.refine.refinement import Refinement

    rng = np.random.default_rng(0)
    cif = str(_REPO / "tests" / "data" / "1011097.cif")  # quartz
    inst = Instrument.bragg_brentano(anode="Cu", profile_mode="fpa")
    tt = np.arange(15.0, 90.0, 0.02)

    # ---- simulate truth ----
    truth = Phase.from_cif(cif)
    truth.name = "quartz"
    truth.scale = Parameter(value=1000.0, lower=0.0)
    a_true = truth.structure.cell.a.value
    bg = Background.chebyshev(1)
    bg.coeffs = [Parameter(value=50.0, vary=False), Parameter(value=0.0, vary=False)]
    pat0 = PatternData(tt, np.zeros_like(tt), np.ones_like(tt))
    y_true = PatternModel(pat0, [truth], inst, bg, mode="rietveld").evaluate()
    y_obs = rng.poisson(np.clip(y_true, 0, None)).astype(float)
    sigma = np.sqrt(np.clip(y_obs, 1, None))
    pattern = PatternData(tt, y_obs, sigma)

    # ---- perturbed start model ----
    start = Phase.from_cif(cif)
    start.name = "quartz"
    start.scale = Parameter(value=500.0, lower=0.0)          # 2x off
    start.structure.cell.a.value = a_true * 1.01             # +1% off
    start.structure.cell.c.value = start.structure.cell.c.value * 1.01
    bg2 = Background.chebyshev(3)

    t0 = time.perf_counter()
    result = Refinement(pattern, [start], inst, background=bg2).run(plan="auto")
    dt = time.perf_counter() - t0

    a_ref = start.structure.cell.a
    print(f"  data points            : {tt.size}")
    print(f"  true a / start a       : {a_true:.5f} / {a_true * 1.01:.5f} A")
    print(f"  refined a              : {a_ref.value:.5f} +/- {a_ref.esd:.5f} A")
    print(f"  |refined - true|       : {abs(a_ref.value - a_true) * 1e3:.3f} mA "
          f"({abs(a_ref.value - a_true) / a_true * 1e6:.1f} ppm)")
    print(f"  Rwp / Rexp / GOF       : {result.agreement.rwp:.4f} / "
          f"{result.agreement.rexp:.4f} / {result.agreement.gof:.3f}")
    print(f"  status                 : {result.status}")
    print(f"  refinement wall time   : {dt:.2f} s")
    if result.warnings:
        for w in result.warnings:
            print(f"  warning: {w}")
    print()
    print("  stage log:")
    for s in result.stages:
        print(f"    {s['name']:<22} {s['status']:<11} "
              f"Rwp {s['rwp_before']:.4f} -> {s['rwp_after']:.4f}")
    return result, a_true


if __name__ == "__main__":
    try:
        r = test_forward_model_agreement()
    except Exception as exc:  # BGMN may be absent on some boxes
        print(f"  forward-model test skipped: {exc}")
    test_self_consistency()
