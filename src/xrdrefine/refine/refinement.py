"""The top-level :class:`Refinement` driver (M5-M6).

Binds a measured pattern, one or more phases, and an instrument into a single
least-squares problem, then runs it -- either a whole staged plan (``run``, M6)
or a single pass (``fit``) for Rietveld, Le Bail, or Pawley.
"""

from __future__ import annotations

from typing import Literal

from ..crystal.structure import Phase
from ..io.patterns import PatternData
from ..model.background import Background
from ..model.instrument import Instrument
from ..model.pattern_model import PatternModel
from . import lm
from .parameters import Parameter
from .report import Agreement, RefinementResult
from .statistics import agreement_indices

Mode = Literal["rietveld", "lebail", "pawley"]


class Refinement:
    """A refinement problem: pattern + phases + instrument.

    Example
    -------
    >>> ref = Refinement(pattern, phases, instrument)      # doctest: +SKIP
    >>> result = ref.fit(mode="rietveld")                  # doctest: +SKIP
    """

    def __init__(
        self,
        pattern: PatternData,
        phases: Phase | list[Phase],
        instrument: Instrument,
        *,
        background: Background | None = None,
        two_theta_limits: tuple[float, float] | None = None,
        zero: Parameter | None = None,
        displacement: Parameter | None = None,
    ) -> None:
        self.pattern = pattern
        self.phases = [phases] if isinstance(phases, Phase) else list(phases)
        self.instrument = instrument
        self.background = background if background is not None else Background.chebyshev(5)
        self.two_theta_limits = two_theta_limits
        self.zero = zero if zero is not None else Parameter(value=0.0)
        self.displacement = displacement

    def run(
        self,
        *,
        plan="auto",
        mode: Mode = "rietveld",
        refine_adp: bool = True,
        refine_positions: bool = False,
        refine_occupancy: bool = False,
        max_nfev: int | None = None,
    ) -> RefinementResult:
        """Run a staged refinement (spec 1.7) and quantitative phase analysis.

        ``plan="auto"`` applies the default staged turn-on order with rollback;
        alternatively pass a :class:`~xrdrefine.refine.plans.Plan` or a list of
        :class:`~xrdrefine.refine.plans.Stage`. Returns a result whose ``stages``
        records each stage's Rwp and accept/rollback decision and whose ``qpa``
        holds Hill-Howard weight fractions.
        """
        from ..refine import plans as _plans
        from ..refine.qpa import weight_fractions

        warnings: list[str] = []
        self._ensure_microstructure()
        model = PatternModel(
            pattern=self.pattern, phases=self.phases, instrument=self.instrument,
            background=self.background, mode=mode, zero=self.zero,
            displacement=self.displacement, two_theta_limits=self.two_theta_limits,
        )
        if plan == "auto":
            plan_obj = _plans.auto_plan(refine_adp=refine_adp,
                                        refine_positions=refine_positions,
                                        refine_occupancy=refine_occupancy)
        elif isinstance(plan, _plans.Plan):
            plan_obj = plan
        else:
            plan_obj = _plans.Plan(list(plan))
        logs = _plans.run_plan(model, plan_obj, warnings=warnings, max_nfev=max_nfev)
        accepted = [log for log in logs if log.status == "accepted"]
        status = "converged" if accepted else "no_free_params"
        import dataclasses

        result = self._result(model, status, warnings)
        result.stages = [dataclasses.asdict(s) for s in logs]
        if mode == "rietveld":
            result.qpa = weight_fractions(self.phases)
        return result

    def _ensure_microstructure(self) -> None:
        """Give each phase size/strain parameters (fixed) so the plan can free them.

        The defaults are deliberately negligible -- a very large crystallite and
        zero strain -- so they do not perturb the pattern until a stage frees them.
        """
        for ph in self.phases:
            if ph.size_nm is None:
                ph.size_nm = Parameter(value=5000.0, vary=False, lower=1.0, unit="nm")
            if ph.strain is None:
                ph.strain = Parameter(value=0.0, vary=False, lower=0.0)

    def fit(
        self,
        *,
        mode: Mode = "rietveld",
        two_theta_limits: tuple[float, float] | None = None,
        max_nfev: int | None = None,
    ) -> RefinementResult:
        """Run a single least-squares refinement of the currently-varied parameters."""
        warnings: list[str] = []
        model = PatternModel(
            pattern=self.pattern,
            phases=self.phases,
            instrument=self.instrument,
            background=self.background,
            mode=mode,
            zero=self.zero,
            displacement=self.displacement,
            two_theta_limits=two_theta_limits or self.two_theta_limits,
        )
        outcome = lm.fit(model, max_nfev=max_nfev, warnings=warnings)
        return self._result(model, outcome.status, warnings)

    # ------------------------------------------------------------------ result
    def _result(self, model, status: str, warnings) -> RefinementResult:
        import numpy as np

        tt = self.pattern.two_theta
        y_bkg = self.background.evaluate(tt)
        y_calc = model.evaluate()
        mask = model._mask
        n_free = sum(1 for _, p in model.parameters() if p.vary and p.constraint is None)
        stats = agreement_indices(
            self.pattern.intensity[mask], y_calc[mask], self.pattern.sigma[mask], n_free
        )
        agreement = Agreement(
            rwp=stats["rwp"], rp=stats["rp"], rexp=stats["rexp"], gof=stats["gof"]
        )
        return RefinementResult(
            status=status,
            agreement=agreement,
            two_theta=np.asarray(tt),
            y_obs=np.asarray(self.pattern.intensity),
            y_calc=y_calc,
            y_bkg=y_bkg,
            phases=self.phases,
            instrument=self.instrument,
            warnings=warnings,
        )
