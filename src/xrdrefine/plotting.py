"""Matplotlib plots: observed/calculated/difference with per-phase tick marks (M7).

Uses the non-interactive Agg backend so plots render headless (CI, servers).
"""

from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .crystal import reflections  # noqa: E402

_TICK_COLORS = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#8c564b"]


def plot_fit(result, path: str | os.PathLike[str] | None = None, *, dpi: int = 150):
    """Plot a :class:`~xrdrefine.refine.report.RefinementResult`.

    Observed (points), calculated (line), difference (below), and a row of tick
    marks per phase at the reflection positions. Returns the Matplotlib figure;
    writes a PNG if ``path`` is given.
    """
    tt = np.asarray(result.two_theta)
    yo = np.asarray(result.y_obs)
    yc = np.asarray(result.y_calc)
    diff = yo - yc

    fig, (ax, axd) = plt.subplots(
        2, 1, sharex=True, figsize=(9, 6),
        gridspec_kw={"height_ratios": [3, 1], "hspace": 0.05},
    )
    ax.plot(tt, yo, ".", ms=2, color="0.25", label="observed")
    ax.plot(tt, yc, "-", lw=1.0, color="#d62728", label="calculated")
    ax.set_ylabel("intensity")
    ax.legend(loc="upper right", fontsize=8)

    # per-phase tick marks between the two panels
    lo, hi = float(tt[0]), float(tt[-1])
    ymin = ax.get_ylim()[0]
    span = ax.get_ylim()[1] - ymin
    inst = result.instrument
    for p, ph in enumerate(result.phases):
        if inst is None:
            break
        try:
            refs = reflections.generate_reflections(
                ph.structure, inst.wavelength, two_theta_min=max(0.5, lo), two_theta_max=hi
            )
        except Exception:
            continue
        xs = [r.two_theta for r in refs]
        y = ymin + span * (0.02 + 0.03 * p)
        color = _TICK_COLORS[p % len(_TICK_COLORS)]
        ax.plot(xs, [y] * len(xs), "|", ms=8, color=color,
                label=f"{getattr(ph, 'name', None) or f'phase {p}'} ticks")

    axd.plot(tt, diff, "-", lw=0.8, color="0.4")
    axd.axhline(0.0, lw=0.6, color="0.7")
    axd.set_ylabel("obs - calc")
    axd.set_xlabel(r"2$\theta$ (deg)")
    axd.set_xlim(lo, hi)

    if path is not None:
        fig.savefig(os.fspath(path), dpi=dpi, bbox_inches="tight")
        plt.close(fig)
    return fig
