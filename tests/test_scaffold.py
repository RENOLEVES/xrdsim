"""Milestone-0 smoke tests: the package imports and the API surface exists.

These lock in the agreed public names. Physics tests arrive with their
milestones (M1+). A stub raising ``NotImplementedError`` is the expected state
here, so we assert the names resolve and that the few fully-implemented pieces
(``Parameter``, the CLI skeleton) behave.
"""

from __future__ import annotations

import math

import pytest

import xrdrefine as xr


def test_version_is_a_string():
    assert isinstance(xr.__version__, str)
    assert xr.__version__


def test_public_api_surface_present():
    for name in (
        "read_pattern",
        "Phase",
        "Structure",
        "Instrument",
        "Refinement",
        "RefinementResult",
        "FitReport",
        "Parameter",
    ):
        assert hasattr(xr, name), f"missing public name: {name}"


def test_parameter_basics():
    p = xr.Parameter(value=5.4311, vary=True, lower=5.40, upper=5.46, unit="A")
    assert p.refinable
    assert not p.at_bound
    assert "refined" in str(p)


def test_parameter_rejects_out_of_bounds():
    with pytest.raises(ValueError):
        xr.Parameter(value=1.0, lower=2.0, upper=3.0)
    with pytest.raises(ValueError):
        xr.Parameter(value=1.0, lower=3.0, upper=2.0)


def test_parameter_at_bound_detection():
    p = xr.Parameter(value=0.0, lower=0.0, upper=1.0, vary=True)
    assert p.at_bound
    assert p.refinable  # free, no constraint
    tied = xr.Parameter(value=1.0, vary=True, constraint="a")
    assert not tied.refinable


def test_parameter_default_bounds_are_the_real_line():
    p = xr.Parameter(value=0.0)
    assert p.lower == -math.inf and p.upper == math.inf


def test_cli_version(capsys):
    from xrdrefine import cli

    rc = cli.main(["--version"])
    assert rc == 0
    out = capsys.readouterr().out.strip()
    assert out == xr.__version__


def test_cli_help_runs(capsys):
    from xrdrefine import cli

    rc = cli.main([])
    assert rc == 0
    assert "xrdrefine" in capsys.readouterr().out


def test_result_summary_is_text():
    # Output helpers (summary/report/plot/save) landed in M7; the full round-trip
    # is covered by tests/test_outputs.py. Here we just lock in that summary() of
    # a bare result is non-empty text and never raises.
    import numpy as np

    from xrdrefine.refine.report import Agreement, RefinementResult

    res = RefinementResult(
        status="converged",
        agreement=Agreement(rwp=0.1, rp=0.08, rexp=0.05, gof=2.0),
        two_theta=np.array([1.0, 2.0]), y_obs=np.array([1.0, 2.0]),
        y_calc=np.array([1.0, 2.0]), y_bkg=np.array([0.0, 0.0]),
    )
    text = res.summary()
    assert "Rwp" in text and "GOF" in text
