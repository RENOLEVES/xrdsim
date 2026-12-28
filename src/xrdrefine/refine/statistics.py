"""Profile agreement indices (M5): Rwp, Rp, Rexp, GOF, and R-Bragg."""

from __future__ import annotations

import numpy as np


def agreement_indices(y_obs, y_calc, sigma, n_params: int) -> dict[str, float]:
    """Weighted/unweighted profile residuals.

    Rwp = sqrt( sum w (yo-yc)^2 / sum w yo^2 ),  w = 1/sigma^2
    Rp  = sum|yo-yc| / sum|yo|
    Rexp = sqrt( (m - n) / sum w yo^2 )
    GOF = Rwp / Rexp = sqrt(chi^2 / (m - n))
    """
    yo = np.asarray(y_obs, dtype=float)
    yc = np.asarray(y_calc, dtype=float)
    w = 1.0 / np.asarray(sigma, dtype=float) ** 2
    m = yo.size
    denom_w = float(np.sum(w * yo**2))
    chi2 = float(np.sum(w * (yo - yc) ** 2))
    rwp = float(np.sqrt(chi2 / denom_w)) if denom_w > 0 else float("nan")
    rp = float(np.sum(np.abs(yo - yc)) / np.sum(np.abs(yo))) if np.sum(np.abs(yo)) else float("nan")
    dof = max(m - n_params, 1)
    rexp = float(np.sqrt(dof / denom_w)) if denom_w > 0 else float("nan")
    gof = rwp / rexp if rexp > 0 else float("nan")
    return {"rwp": rwp, "rp": rp, "rexp": rexp, "gof": gof, "chi2": chi2 / dof, "dof": dof}


def r_bragg(obs_integrated, calc_integrated) -> float:
    """R-Bragg = sum|I_obs - I_calc| / sum I_obs over a phase's reflections."""
    io = np.asarray(obs_integrated, dtype=float)
    ic = np.asarray(calc_integrated, dtype=float)
    s = np.sum(io)
    return float(np.sum(np.abs(io - ic)) / s) if s > 0 else float("nan")
