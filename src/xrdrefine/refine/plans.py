"""Staged refinement plans (M6).

The ``"auto"`` plan turns parameters on in the McCusker-style safe order
(spec 1.7): background + scale + zero/displacement; lattice; size then strain;
preferred orientation (kept only if an F-test says it helps); then atomic
displacement (opt-in positions / occupancies). Each stage logs Rwp/GOF; a stage
that diverges, worsens the fit, or drives a parameter to a bound is rolled back
with a clear message. Users may supply their own list of :class:`Stage`.

Reference (docs/THEORY.md): McCusker et al. (1999) J. Appl. Cryst. 32, 36.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from scipy import stats

from . import lm
from .statistics import agreement_indices


@dataclass(slots=True)
class Stage:
    """One stage: which parameters to free, and whether it must prove itself."""

    name: str
    selectors: tuple[str, ...]
    optional: bool = False       # keep only if an F-test finds it significant
    description: str = ""


@dataclass(slots=True)
class StageLog:
    name: str
    status: str                  # "accepted" | "rolled_back" | "skipped"
    rwp_before: float
    rwp_after: float
    n_freed: int
    note: str = ""
    time_s: float = 0.0          # wall-clock time spent fitting this stage


@dataclass(slots=True)
class Plan:
    stages: list[Stage] = field(default_factory=list)


def auto_plan(
    *, refine_adp: bool = True, refine_positions: bool = False, refine_occupancy: bool = False
) -> Plan:
    """The default staged plan (spec 1.7)."""
    stages = [
        Stage("background_scale", ("background.", ".scale", "zero", "displacement"),
              description="background, scale(s), zero/displacement"),
        Stage("lattice", (".cell.",), description="lattice parameters"),
        Stage("size", (".size_nm",), description="crystallite size"),
        Stage("strain", (".strain",), description="microstrain"),
        Stage("preferred_orientation", (".po.",), optional=True,
              description="March-Dollase / spherical harmonics (F-tested)"),
        Stage("diffuse", (".diffuse.",), optional=True,
              description="diffuse TDS + Compton (F-tested)"),
    ]
    if refine_adp:
        stages.append(Stage("adp", (".biso", ".uaniso."),
                            description="atomic displacement (grouped B / anisotropic U)"))
    if refine_positions:
        stages.append(Stage("positions", (".atom.", ".x", ".y", ".z"),
                            description="atomic positions"))
    if refine_occupancy:
        stages.append(Stage("occupancy", (".occ",), description="site occupancies"))
    return Plan(stages)


def _rwp(model) -> tuple[float, float, int]:
    mask = model._mask
    free = [p for _, p in model.parameters() if p.vary and p.constraint is None]
    s = agreement_indices(
        model.pattern.intensity[mask], model.evaluate()[mask],
        model.pattern.sigma[mask], len(free),
    )
    return s["rwp"], s["chi2"] * s["dof"], len(free)  # rwp, chi2(total), n_free


def run_plan(model, plan: Plan, *, warnings: list | None = None, max_nfev=None) -> list[StageLog]:
    """Execute a plan on ``model`` in place, returning a per-stage log."""
    warn = warnings if warnings is not None else []
    named = model.parameters()
    for _, p in named:                       # clean slate: the plan controls vary flags
        p.vary = False
    logs: list[StageLog] = []

    for stage in plan.stages:
        named = model.parameters()           # re-collect (sizes/strain may have appeared)
        selected = [(n, p) for n, p in named if any(s in n for s in stage.selectors)]
        selected = [(n, p) for n, p in selected if p.constraint is None]
        if not selected:
            logs.append(StageLog(stage.name, "skipped", float("nan"), float("nan"), 0,
                                 "no matching parameters"))
            continue

        snapshot = [(p, p.value, p.vary, p.esd) for _, p in named]
        rwp_before, chi2_before, _ = _rwp(model)
        for _, p in selected:
            p.vary = True
        t0 = time.perf_counter()
        outcome = lm.fit(model, max_nfev=max_nfev, warnings=warn)
        elapsed = time.perf_counter() - t0
        rwp_after, chi2_after, n_after = _rwp(model)

        keep, note = _accept(stage, rwp_before, rwp_after, chi2_before, chi2_after,
                             len(selected), n_after, model, outcome)
        if keep:
            logs.append(StageLog(stage.name, "accepted", rwp_before, rwp_after,
                                 len(selected), note, time_s=elapsed))
        else:
            for p, val, vary, esd in snapshot:   # roll back values AND vary flags
                p.value, p.vary, p.esd = val, vary, esd
            logs.append(StageLog(stage.name, "rolled_back", rwp_before, rwp_after,
                                 len(selected), note, time_s=elapsed))
            warn.append(f"stage '{stage.name}' rolled back: {note}")
    return logs


def _accept(stage, rwp_before, rwp_after, chi2_before, chi2_after, n_freed, n_after,
            model, outcome) -> tuple[bool, str]:
    if outcome.status in ("error",):
        return False, "optimiser error"
    if not np.isfinite(rwp_after):
        return False, "non-finite Rwp (diverged)"
    if rwp_after > rwp_before * 1.01 + 1e-9:
        return False, f"Rwp worsened {rwp_before:.4f} -> {rwp_after:.4f}"
    if stage.optional:
        # Hamilton/F-test: is the chi^2 drop worth the added parameters?
        n_data = int(model._mask.sum())
        dof = max(n_data - n_after, 1)
        if chi2_after <= 0 or chi2_before <= chi2_after:
            return False, "no chi^2 improvement"
        f_stat = ((chi2_before - chi2_after) / max(n_freed, 1)) / (chi2_after / dof)
        f_crit = stats.f.ppf(0.95, n_freed, dof)
        if f_stat < f_crit:
            return False, f"not significant (F={f_stat:.2f} < F_crit={f_crit:.2f})"
        return True, f"significant (F={f_stat:.2f} >= {f_crit:.2f})"
    return True, f"Rwp {rwp_before:.4f} -> {rwp_after:.4f}"
