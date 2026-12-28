"""The central refinable-parameter object and registry (spec rule 5).

Every refinable quantity in the model is a :class:`Parameter` with a value,
a ``vary`` flag, inclusive ``lower``/``upper`` bounds, an estimated standard
deviation (``esd``, filled in by the refinement from the covariance matrix),
and an optional ``constraint`` expression string.

Units are always the internal units documented per field (Angstrom, degrees
2theta, B in A^2); conversion happens at the I/O boundary, never here.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass(slots=True)
class Parameter:
    """A single refinable scalar.

    Parameters
    ----------
    value:
        Current value in this parameter's internal unit.
    vary:
        Whether the parameter is free in the least-squares problem.
    lower, upper:
        Inclusive bounds handed to the bounded minimiser. Default to the real
        line. Required for BGMN ``.str`` ``value_min^max`` limits.
    esd:
        Estimated standard deviation from the scaled covariance matrix; ``None``
        until a refinement fills it in.
    constraint:
        Optional expression (e.g. ``"b"`` or ``"2*a"``) tying this parameter to
        others by name. ``None`` means independent. Evaluated by the parameter
        registry, not stored as executable code here.
    name:
        Dotted registry path (e.g. ``"phases.0.cell.a"``). Assigned when the
        parameter is registered; empty for a free-standing one.
    unit:
        Human-readable unit string for reports and round-trip I/O.
    """

    value: float
    vary: bool = False
    lower: float = -math.inf
    upper: float = math.inf
    esd: float | None = None
    constraint: str | None = None
    name: str = ""
    unit: str | None = None

    def __post_init__(self) -> None:
        if self.lower > self.upper:
            raise ValueError(
                f"lower bound ({self.lower}) must not exceed upper bound ({self.upper})"
            )
        if not (self.lower <= self.value <= self.upper):
            raise ValueError(
                f"value {self.value} lies outside bounds [{self.lower}, {self.upper}]"
            )

    @property
    def refinable(self) -> bool:
        """True if this parameter is free and not driven by a constraint."""
        return self.vary and self.constraint is None

    @property
    def at_bound(self) -> bool:
        """True if a finite bound is being touched (reported as a warning)."""
        tol = 1e-9 * (1.0 + abs(self.value))
        return (math.isfinite(self.lower) and abs(self.value - self.lower) <= tol) or (
            math.isfinite(self.upper) and abs(self.value - self.upper) <= tol
        )

    def __str__(self) -> str:
        s = f"{self.value:g}"
        if self.esd is not None:
            s += f" +/- {self.esd:g}"
        if self.unit:
            s += f" {self.unit}"
        if self.vary:
            s += " (refined)"
        return s


@dataclass(slots=True)
class ParameterRegistry:
    """One central registry of every :class:`Parameter` in a model.

    Holds parameters by dotted path, exposes the free subset to the optimiser
    as a flat vector, and resolves ``constraint`` expressions. Implemented in
    milestone M5 alongside the Levenberg-Marquardt driver.
    """

    _params: dict[str, Parameter] = field(default_factory=dict)

    def register(self, path: str, param: Parameter) -> Parameter:
        raise NotImplementedError("ParameterRegistry lands in M5")

    def free_vector(self) -> list[float]:
        raise NotImplementedError("ParameterRegistry lands in M5")
