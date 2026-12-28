"""M7 tests: refined CIF/.str writers, JSON report, text summary, plot, fit CLI,
and instrument calibration from a standard.

The refinement itself is covered by M5/M6; here we exercise the *output* surface
(what a user gets back) on a small synthetic NaCl pattern.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from xrdrefine.crystal.structure import Phase, Structure
from xrdrefine.io.patterns import PatternData
from xrdrefine.model.background import Background
from xrdrefine.model.instrument import Instrument
from xrdrefine.model.pattern_model import PatternModel
from xrdrefine.refine.calibration import calibrate_instrument
from xrdrefine.refine.parameters import Parameter
from xrdrefine.refine.refinement import Refinement


def _pv_instrument():
    inst = Instrument.bragg_brentano(anode="Cu", profile_mode="pseudovoigt")
    inst.caglioti.w = Parameter(value=0.02, lower=0.0)
    return inst


def _nacl(a=5.64056, scale=1.0):
    ph = Phase.from_cif("tests/data/nacl.cif")
    ph.scale = Parameter(value=scale, lower=0.0)
    ph.structure.cell.a = Parameter(value=a, vary=False, lower=5.5, upper=5.8)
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


def _refined_result(seed=1):
    pat, inst = _simulate(seed=seed)
    ph = _nacl(scale=0.7)
    ph.structure.cell.a = Parameter(value=5.6385, lower=5.6, upper=5.68)
    return Refinement(pat, ph, inst, background=Background.chebyshev(2)).run(plan="auto")


# --------------------------------------------------------------------------- #
# Text summary
# --------------------------------------------------------------------------- #

def test_summary_is_text_with_key_numbers():
    res = _refined_result()
    text = res.summary()
    assert isinstance(text, str)
    assert "Rwp" in text and "GOF" in text
    assert "NaCl" in text
    assert "QPA weight fraction" in text  # single phase -> 100 wt%


# --------------------------------------------------------------------------- #
# Machine-readable report
# --------------------------------------------------------------------------- #

def test_report_json_round_trips_and_carries_esds():
    res = _refined_result()
    report = res.report()
    text = report.to_json()
    data = json.loads(text)

    assert data["status"] == "converged"
    assert data["agreement"]["rwp"] == pytest.approx(res.agreement.rwp)
    assert data["n_points"] == res.two_theta.size
    (phase,) = data["phases"]
    assert phase["name"] == "NaCl"
    # refined lattice a carries a value, an esd, and the refined flag
    a = phase["cell"]["a"]
    assert a["refined"] is True
    assert a["esd"] is not None and a["esd"] > 0
    assert phase["weight_fraction"] == pytest.approx(1.0)


def test_report_to_json_writes_file(tmp_path):
    res = _refined_result()
    path = tmp_path / "report.json"
    res.report().to_json(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["phases"][0]["name"] == "NaCl"


# --------------------------------------------------------------------------- #
# save(): refined .cif + .str + report.json + summary.txt + fit.png
# --------------------------------------------------------------------------- #

def test_save_writes_all_outputs(tmp_path):
    res = _refined_result()
    res.save(tmp_path)

    assert (tmp_path / "NaCl.cif").exists()
    assert (tmp_path / "NaCl.str").exists()
    assert (tmp_path / "report.json").exists()
    assert (tmp_path / "summary.txt").exists()
    assert (tmp_path / "fit.png").exists()
    assert (tmp_path / "fit.png").stat().st_size > 0

    # the refined cell reloads from the written CIF
    st = Structure.from_cif(str(tmp_path / "NaCl.cif"))
    assert st.cell.a.value == pytest.approx(res.phases[0].structure.cell.a.value, abs=1e-4)
    assert "plot failed" not in "\n".join(res.warnings)


# --------------------------------------------------------------------------- #
# Plot
# --------------------------------------------------------------------------- #

def test_plot_returns_figure_with_ticks(tmp_path):
    res = _refined_result()
    fig = res.plot()
    ax = fig.axes[0]
    labels = [ln.get_label() for ln in ax.get_lines()]
    assert "observed" in labels and "calculated" in labels
    assert any("NaCl" in lb for lb in labels)  # per-phase tick row

    out = tmp_path / "fit.png"
    res.plot(out)
    assert out.exists() and out.stat().st_size > 0


# --------------------------------------------------------------------------- #
# fit CLI
# --------------------------------------------------------------------------- #

def test_cli_fit_end_to_end(tmp_path, capsys):
    from xrdrefine import cli

    pat, _ = _simulate(seed=3)
    xy = tmp_path / "pattern.xy"
    xy.write_text(
        "\n".join(f"{t:.5f} {y:.5f}"
                  for t, y in zip(pat.two_theta, pat.intensity, strict=True)),
        encoding="utf-8",
    )
    outdir = tmp_path / "out"
    rc = cli.main(["fit", str(xy), "tests/data/nacl.cif", "-o", str(outdir)])
    assert rc == 0
    assert (outdir / "report.json").exists()
    assert "Rwp" in capsys.readouterr().out


# --------------------------------------------------------------------------- #
# Instrument calibration
# --------------------------------------------------------------------------- #

def test_calibration_recovers_profile_width():
    # Simulate a standard with a known Caglioti W, then calibrate from a wrong start.
    inst_true = _pv_instrument()
    inst_true.caglioti.w = Parameter(value=0.03, lower=0.0)
    ph = _nacl()
    tt = np.linspace(25, 75, 2600)
    bg = Background.chebyshev(1)
    bg.coeffs = [Parameter(value=20.0, vary=False), Parameter(value=0.0, vary=False)]
    y = PatternModel(PatternData(tt, np.zeros_like(tt), np.ones_like(tt)),
                     [ph], inst_true, bg, mode="rietveld").evaluate()
    yobs = np.random.default_rng(0).poisson(np.maximum(y, 0)).astype(float)
    pat = PatternData(tt, yobs, np.sqrt(np.maximum(yobs, 1.0)))

    inst = _pv_instrument()  # starts at w=0.02
    inst.caglioti.w = Parameter(value=0.02, vary=False, lower=0.0)
    standard = _nacl()
    result, zero = calibrate_instrument(pat, standard, inst)

    assert inst.caglioti.w.value == pytest.approx(0.03, abs=3e-3)
    assert inst.caglioti.w.vary  # calibration frees U/V/W
    assert abs(inst.zero_shift_deg) < 0.02
    assert result.agreement.gof < 1.5


def test_calibration_persists_via_yaml(tmp_path):
    pat, _ = _simulate(seed=2)
    inst = _pv_instrument()
    inst.caglioti.w = Parameter(value=0.02, vary=False, lower=0.0)
    calibrate_instrument(pat, _nacl(), inst)

    path = tmp_path / "calibrated.yaml"
    inst.to_yaml(path)
    reloaded = Instrument.from_yaml(path)
    assert reloaded.caglioti.w.value == pytest.approx(inst.caglioti.w.value, rel=1e-6)
