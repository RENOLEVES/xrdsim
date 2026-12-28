"""Levenberg-Marquardt least-squares driver (M5).

Minimises sum_i w_i (y_obs - y_calc)^2 with w_i = 1/sigma_i^2, honouring parameter
bounds (via SciPy's trust-region-reflective algorithm). Derivatives are
finite-difference by default. Esds come from the GOF-scaled covariance matrix; a
non-positive-definite covariance produces a warning, not a crash (spec rule 6).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from numpy.polynomial import chebyshev as _cheb
from scipy.optimize import least_squares

# Relative finite-difference step for the (nonlinear) Jacobian columns. Larger
# than the textbook sqrt(eps) ~1.5e-8 on purpose: the forward model carries ~1e-3
# relative noise (FFT, interpolation, the 0.1 deg kernel bucket), and some
# parameters are weakly/ill-conditioned (size broadening scales as 1/size, so a
# sqrt(eps) step gives a pure-noise gradient and the optimiser flails). 1e-6
# puts the finite-difference signal cleanly above that noise floor while staying
# small enough for an accurate derivative (validated on cell + size recovery).
_FD_REL = 1e-6

# Least-squares convergence tolerances. 1e-6 (vs SciPy's 1e-8 default) stops the
# optimiser once further steps change the fit negligibly -- a Rietveld stage that
# would improve Rwp by <1e-6 is not worth the extra evaluations, and the recovered
# parameters are unchanged (validated on cell + size recovery). This mainly tames
# weakly-conditioned stages (e.g. size on a near-broadening-free pattern) that
# otherwise inch along a flat direction for dozens of iterations.
_LS_TOL = 1e-6


@dataclass(slots=True)
class FitOutcome:
    status: str
    message: str
    n_free: int
    n_data: int
    warnings: list = field(default_factory=list)


def _free_parameters(named_params):
    """Parameters that are varied and not driven by a constraint expression."""
    return [(name, p) for name, p in named_params if p.vary and p.constraint is None]


def _apply_constraints(named_params):
    """Evaluate constraint expressions against current values (dotted + leaf names)."""
    env = {}
    for name, p in named_params:
        env[name.replace(".", "_")] = p.value
        env[name.rsplit(".", 1)[-1]] = p.value  # leaf name (last-wins)
    for _name, p in named_params:
        if p.constraint is not None:
            try:
                p.value = float(eval(p.constraint, {"__builtins__": {}}, env))  # noqa: S307
            except Exception:
                pass


def fit(
    model,
    *,
    max_nfev: int | None = None,
    warnings: list | None = None,
) -> FitOutcome:
    """Refine ``model`` in place. ``model`` must provide ``parameters()``,
    ``evaluate()``, ``pattern`` and ``_mask``."""
    warn = warnings if warnings is not None else []
    named = model.parameters()
    free = _free_parameters(named)
    mask = model._mask
    yo = model.pattern.intensity[mask]
    sig = model.pattern.sigma[mask]

    if not free:
        return FitOutcome("no_free_params", "nothing to refine", 0, int(yo.size), warn)

    x0 = np.array([p.value for _, p in free], dtype=float)
    lo = np.array([p.lower for _, p in free], dtype=float)
    hi = np.array([p.upper for _, p in free], dtype=float)
    # trust-region-reflective needs strictly-finite-or-inf bounds and x0 inside
    x0 = np.clip(x0, lo, hi)

    def _set(x):
        for (_, p), v in zip(free, x, strict=True):
            p.value = float(v)
        _apply_constraints(named)

    def residual(x):
        _set(x)
        yc = model.evaluate()[mask]
        return (yo - yc) / sig

    def jacobian(x):
        """J[i, j] = -(1/sigma_i) d y_calc_i / d p_j.

        Columns for parameters that enter y_calc *linearly* (background terms and
        per-phase Rietveld scales) are analytic and cost nothing; the remaining
        (nonlinear) columns are forward finite differences, so a stage dominated
        by linear parameters needs far fewer full model evaluations.
        """
        _set(x)
        bkg, braggs, diffuses = model.evaluate_parts()
        yc_full = bkg.copy()
        for part in (*braggs, *diffuses):
            yc_full = yc_full + part
        base = yc_full[mask]
        n = len(free)
        jac = np.empty((base.size, n), dtype=float)
        analytic = _analytic_columns(model, free, mask, braggs)
        nonlinear = []
        for j in range(n):
            col = analytic.get(j)
            if col is None:
                nonlinear.append(j)
            else:
                jac[:, j] = -col / sig
        for j in nonlinear:
            _, p = free[j]
            old = p.value
            dp = (abs(old) + 1.0) * _FD_REL
            if old + dp > hi[j]:       # step inward near an upper bound
                dp = -dp
            p.value = old + dp
            _apply_constraints(named)
            yc_plus = model.evaluate()[mask]
            p.value = old
            _apply_constraints(named)
            jac[:, j] = -(yc_plus - base) / (sig * dp)
        return jac

    try:
        result = least_squares(
            residual, x0, jac=jacobian, bounds=(lo, hi), method="trf",
            max_nfev=max_nfev, x_scale="jac", ftol=_LS_TOL, gtol=_LS_TOL, xtol=_LS_TOL,
        )
    except Exception as exc:  # pragma: no cover - defensive
        warn.append(f"optimiser raised {type(exc).__name__}: {exc}")
        return FitOutcome("error", str(exc), len(free), int(yo.size), warn)

    # write back the solution and final constraint values
    for (_, p), v in zip(free, result.x, strict=True):
        p.value = float(v)
    _apply_constraints(named)

    _set_esds(result, free, yo.size, warn)
    status = "converged" if result.success else "max_iter"
    if _any_at_bound(free):
        warn.append("one or more parameters refined to a bound")
    return FitOutcome(status, result.message, len(free), int(yo.size), warn)


def _analytic_columns(model, free, mask, braggs) -> dict:
    """Analytic d y_calc / d p columns (on the masked grid) for the linear params.

    Handles the background Chebyshev coefficients, the 1/x term, amorphous-hump
    heights, and per-phase Rietveld scale factors. Any parameter not recognised
    (cell, zero, size, strain, positions, PO, diffuse, hump centre/width, Pawley
    intensities, ...) is left out and finite-differenced by the caller. A column
    that cannot be formed safely is omitted rather than guessed.
    """
    cols: dict = {}
    bg = model.background
    tt_full = np.asarray(model.pattern.two_theta, dtype=float)
    xmap = None
    vander = None
    for j, (name, p) in enumerate(free):
        if ".cheb." in name:
            try:
                k = int(name.rsplit(".", 1)[-1])
            except ValueError:
                continue
            if vander is None:
                xmap = bg._xmap(tt_full)
                vander = _cheb.chebvander(xmap, len(bg.coeffs) - 1)
            if 0 <= k < vander.shape[1]:
                cols[j] = vander[mask, k]
        elif name.endswith(".one_over_x"):
            cols[j] = (1.0 / np.maximum(tt_full, 1e-6))[mask]
        elif name.endswith(".height") and ".hump." in name:
            try:
                hj = int(name.split(".hump.")[1].split(".")[0])
                hump = bg.humps[hj]
            except (ValueError, IndexError):
                continue
            sigma = max(hump.fwhm.value, 1e-6) / 2.354820045
            shape = np.exp(-0.5 * ((tt_full - hump.center.value) / sigma) ** 2)
            cols[j] = shape[mask]
        elif model.mode == "rietveld" and name.startswith("phase.") and name.endswith(".scale"):
            try:
                pidx = int(name.split(".")[1])
            except (ValueError, IndexError):
                continue
            # Bragg contribution is linear in scale: d/d(scale) = bragg / scale.
            if 0 <= pidx < len(braggs) and abs(p.value) > 1e-12:
                cols[j] = braggs[pidx][mask] / p.value
    return cols


def _set_esds(result, free, n_data, warn):
    """Esds from the GOF-scaled covariance (J^T J)^-1 * chi2/(m-n)."""
    jac = result.jac
    n = len(free)
    dof = max(n_data - n, 1)
    chi2 = 2.0 * result.cost  # cost = 0.5 * sum residual^2
    s2 = chi2 / dof
    try:
        jtj = jac.T @ jac
        cov = np.linalg.inv(jtj) * s2
        diag = np.diag(cov)
    except np.linalg.LinAlgError:
        warn.append("covariance matrix is singular; esds unavailable")
        return
    if np.any(diag < 0):
        warn.append("non-positive-definite covariance; some esds unavailable")
    for (_, p), d in zip(free, diag, strict=True):
        p.esd = float(math.sqrt(d)) if d >= 0 else None


def _any_at_bound(free) -> bool:
    return any(p.at_bound for _, p in free)
