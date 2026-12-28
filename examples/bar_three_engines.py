#!/usr/bin/env python
"""Bar chart: quartz refinement of 1p/3p/5p/9p by xrdrefine, BGMN, rietx.

Run it directly::

    RIETX_COMPILED=0 python examples/bar_three_engines.py

For each synthesised pattern ``{1,3,5,9}p.xy`` (made by ``multiphase_benchmark.py``;
regenerated here if missing) it refines quartz (``tests/data/quartz.cif``) with the
three engines and draws a grouped bar chart of R_wp and wall-clock time versus the
number of phases in the pattern.

As the pattern gains phases, quartz is a smaller fraction and the unmodelled
phases become residual, so R_wp rises for every engine. xrdrefine and rietx fit
BGMN-synthesised peak shapes with their own profiles, so they carry a fixed
cross-engine offset in absolute R_wp (see compare_engines_1p.py) -- the *trend*
and the *timing* are the comparable signals.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO / "src"))
sys.path.insert(0, str(_REPO / "examples"))
sys.path.insert(0, str(_REPO / "_reference" / "rietx" / "src"))
os.environ.setdefault("RIETX_COMPILED", "0")

import compare_engines_1p as ce  # noqa: E402  (run_xrdrefine / run_bgmn)
import multiphase_benchmark as mb  # noqa: E402

PHASE_COUNTS = [1, 3, 5, 9]
OUTPUT_PNG = str(_REPO / "examples" / "bar_three_engines.png")
_COLORS = {"xrdrefine": "#c0392b", "BGMN": "#1f4e79", "rietx": "#1f8a4c"}


def _load(n):
    path = _REPO / "examples" / f"{n}p.xy"
    if not path.exists():
        mb.synthesise(n, path)
    d = np.loadtxt(path)
    return d[:, 0], d[:, 1]


def run_rietx(n):
    """rietx quartz refinement of {n}p.xy; return {'rwp','time'}."""
    import rietx as rx

    data = rx.read_pattern(str(_REPO / "examples" / f"{n}p.xy"))
    st = rx.Structure.from_cif(ce.QUARTZ)
    inst = rx.Instrument.bragg_brentano(radiation="CuKa", goniometer_radius_mm=220.0, ka2_ratio=0.5)
    t0 = time.perf_counter()
    res = rx.Refinement(st, inst, history=False).fit(data, plan="mccusker_default")
    return {"rwp": res.statistics.rwp * 100.0, "time": time.perf_counter() - t0}


def run_xrdrefine_cold(tt, obs):
    """xrdrefine with a cold kernel cache so each file's timing is comparable."""
    from xrdrefine.profile import fpa
    fpa._full_kernel_cached.cache_clear()
    fpa._instrument_kernel_cached.cache_clear()
    return ce.run_xrdrefine(tt, obs)


def collect():
    rows = {"xrdrefine": {"rwp": [], "time": []},
            "BGMN": {"rwp": [], "time": []},
            "rietx": {"rwp": [], "time": []}}
    print(f"\n{'phases':>7} | {'engine':<10}{'Rwp %':>9}{'time s':>9}")
    for n in PHASE_COUNTS:
        tt, obs = _load(n)
        results = {"xrdrefine": run_xrdrefine_cold(tt, obs),
                   "BGMN": ce.run_bgmn(tt, obs),
                   "rietx": run_rietx(n)}
        for eng, r in results.items():
            rows[eng]["rwp"].append(r["rwp"])
            rows[eng]["time"].append(r["time"])
            print(f"{n:>7} | {eng:<10}{r['rwp']:>9.2f}{r['time']:>9.2f}")
    return rows


def plot(rows, path=OUTPUT_PNG):
    engines = ["xrdrefine", "BGMN", "rietx"]
    x = np.arange(len(PHASE_COUNTS))
    width = 0.26
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), constrained_layout=True)

    def bars(ax, key, ylabel):
        for i, eng in enumerate(engines):
            vals = rows[eng][key]
            b = ax.bar(x + (i - 1) * width, vals, width, color=_COLORS[eng], label=eng)
            ax.bar_label(b, fmt="%.1f", fontsize=7, padding=1)
        ax.set_ylabel(ylabel)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{n} phase{'s' if n > 1 else ''}" for n in PHASE_COUNTS])
        ax.legend(frameon=False, ncol=3)
        ax.grid(True, axis="y", alpha=0.25)

    bars(ax1, "rwp", "R_wp (%)")
    bars(ax2, "time", "wall time (s)")
    ax1.set_title("Quartz refinement of 1p/3p/5p/9p — xrdrefine vs BGMN vs rietx")
    ax2.set_xlabel("number of phases in the synthesised pattern")
    fig.savefig(path, dpi=200)
    print(f"\nsaved plot -> {path}")
    return fig


def main():
    rows = collect()
    plot(rows)
    plt.show()


if __name__ == "__main__":
    main()
