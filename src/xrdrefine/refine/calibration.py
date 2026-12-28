"""Instrument calibration from a standard (LaB6 SRM 660 / Si SRM 640) (M7).

Refines the *empirical* profile (Caglioti U/V/W), zero shift, scale, and
background against a standard whose structure and certified lattice are held
fixed, then leaves the refined profile on the instrument. Calibration uses the
pseudo-Voigt profile mode -- the FPA description is "fundamental" and is not
fitted by design.
"""

from __future__ import annotations

from ..model.background import Background
from ..model.instrument import Instrument
from .parameters import Parameter


def calibrate_instrument(
    pattern,
    standard,
    instrument: Instrument,
    *,
    two_theta_limits: tuple[float, float] | None = None,
    background_order: int = 5,
    max_nfev: int | None = None,
):
    """Calibrate ``instrument`` against a ``standard`` phase (structure fixed).

    Returns ``(result, zero)`` and updates ``instrument.caglioti`` in place; call
    ``instrument.to_yaml(path)`` to persist. The standard's cell and atoms stay
    fixed (certified values).
    """
    from .refinement import Refinement

    instrument.profile_mode = "pseudovoigt"
    for name in ("u", "v", "w"):
        getattr(instrument.caglioti, name).vary = True

    # certified standard: hold the structure, free only scale
    standard.scale = Parameter(value=standard.scale.value, vary=True, lower=0.0)
    for name in ("a", "b", "c", "alpha", "beta", "gamma"):
        getattr(standard.structure.cell, name).vary = False

    zero = Parameter(value=0.0, vary=True, lower=-0.5, upper=0.5)
    background = Background.chebyshev(background_order)
    ref = Refinement(pattern, standard, instrument, background=background, zero=zero,
                     two_theta_limits=two_theta_limits)
    result = ref.fit(mode="rietveld", max_nfev=max_nfev)
    instrument.zero_shift_deg = zero.value
    return result, zero
