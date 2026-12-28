"""Per-phase forward contribution: sum over hkl of the Rietveld intensity (M5).

Computes S_p * sum_hkl m * Lp * P * A * |F|^2 * profile for one phase. The
:class:`~xrdrefine.crystal.structure.Phase` data object lives in ``crystal``;
this module is its forward-model evaluation.
"""

from __future__ import annotations
