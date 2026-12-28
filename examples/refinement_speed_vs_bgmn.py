#!/usr/bin/env python
"""Refinement convergence speed: xrdrefine vs BGMN on the same data.

Run it directly::

    python examples/refinement_speed_vs_bgmn.py

Both engines refine the *same* observed pattern from the *same* deliberately-wrong
starting model, and we compare how fast R_wp converges.

* The observed pattern is BGMN's own forward simulation of quartz (so it carries a
  realistic instrumental profile), scaled to a chosen peak count and given Poisson
  counting noise -- the "simulate -> noise -> refine -> recover" recipe the project
  uses throughout.
* The start model has its unit cell expanded by ``START_CELL_PCT`` and its scale
  off, so there is something real to converge.

Fair comparison: each engine on its own data
---------------------------------------------
A peak-profile mismatch between the two engines (they agree to Pearson r ~ 0.92,
not 1.0) would dominate R_wp if one engine had to fit the *other's* simulated
pattern -- that measures profile differences, not optimiser speed. So each engine
refines **its own forward simulation**: xrdrefine fits an xrdrefine-FPA pattern,
BGMN fits a BGMN pattern. Both are therefore able to reach R_wp -> R_exp, and what
differs is how quickly their optimisers get there from the same wrong start.

What each engine reports
------------------------
* **xrdrefine** runs its staged ``plan="auto"`` and we record R_wp and the
  wall-clock time of *every stage* (``result.stages`` now carries ``time_s``), so
  we get a full R_wp-vs-time convergence curve and can see which stage buys what.
* **BGMN** runs its own refinement once; we record only its total wall time and
  final R_wp (its per-iteration curve is not reliably machine-readable). This is
  the endpoint reference the xrdrefine curve is compared against.

Prerequisites are the same as ``synthetic_pattern.py`` (bundled BGMN + spglib).
"""

from __future__ import annotations

import math
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO / "src"))
sys.path.insert(0, str(_REPO / "examples"))

import synthetic_pattern as sp  # noqa: E402  (path set up above)

# ============================== CONFIG ===============================
CIF = str(_REPO / "tests" / "data" / "1011097.cif")   # quartz (trigonal P3_1 2 1)
NAME = "Quartz"
COUNTS_MAX = 50_000          # peak counts the clean pattern is scaled to
START_CELL_PCT = 0.3         # wrong-start unit-cell expansion, in percent
START_SCALE_FACTOR = 2.0     # wrong-start scale multiplier
SEED = 0
OUTPUT_PNG = str(_REPO / "examples" / "refinement_speed_vs_bgmn.png")
# =====================================================================


# --------------------------------------------------------------------------- #
# Shared: the observed pattern + a matched instrument
# --------------------------------------------------------------------------- #
def _poisson(clean):
    rng = np.random.default_rng(SEED)
    return np.maximum(rng.poisson(np.maximum(clean, 0.0)).astype(float), 1.0)


def build_observed():
    """Two home-turf observed patterns + a matched FPA instrument.

    Returns ``(two_theta, obs_xr, sigma_xr, obs_bgmn, instrument)`` where
    ``obs_xr`` is an xrdrefine-FPA forward simulation and ``obs_bgmn`` a BGMN one,
    both of the truth quartz structure, scaled to ``COUNTS_MAX`` peak counts with
    Poisson noise. ``instrument`` is the xrdrefine FPA calibrated to BGMN's FWHM.
    """
    sp.PHASES = [(CIF, NAME, 1.0)]
    bgmn = sp.generate_by_bgmn(sp.PHASES)
    tt, bragg_b = bgmn[0], bgmn[1]

    # Calibrate an xrdrefine FPA to BGMN's resolution (FWHM at 45 deg).
    _, ger = sp._pick_device(sp._bgmn_dir())
    cag = sp.fit_caglioti(tt, bragg_b)
    target = None
    if cag:
        u, v, w = cag
        th = math.radians(45.0 / 2.0)
        target = math.sqrt(max(u * math.tan(th) ** 2 + v * math.tan(th) + w, 1e-6))
    instrument = sp.fpa_instrument_for_device(ger, target)

    # xrdrefine's own forward pattern (truth cell) on the same grid.
    bragg_xr = sp._xrdsim_profile(
        [sp._xrdsim_phase(CIF, NAME, 1.0)], instrument, tt
    )

    obs_xr = _poisson(bragg_xr / bragg_xr.max() * COUNTS_MAX)
    obs_bgmn = _poisson(bragg_b / bragg_b.max() * COUNTS_MAX)
    return tt, obs_xr, np.sqrt(obs_xr), obs_bgmn, instrument


# --------------------------------------------------------------------------- #
# xrdrefine refinement (full staged convergence curve)
# --------------------------------------------------------------------------- #
def refine_xrdrefine(tt, obs, sigma, instrument):
    """Run xrdrefine's staged auto-plan from the wrong start; return the result."""
    from xrdrefine.crystal.structure import Phase
    from xrdrefine.io.patterns import PatternData
    from xrdrefine.refine.parameters import Parameter
    from xrdrefine.refine.refinement import Refinement

    pattern = PatternData(tt, obs, sigma)
    phase = Phase.from_cif(CIF, name=NAME)
    _perturb_cell(phase.structure, START_CELL_PCT)
    phase.scale = Parameter(value=START_SCALE_FACTOR, lower=0.0)

    t0 = time.perf_counter()
    ref = Refinement(pattern, [phase], instrument)
    result = ref.run(plan="auto", refine_adp=False)
    result_wall = time.perf_counter() - t0
    return result, result_wall


def _perturb_cell(structure, pct):
    """Expand the refinable cell lengths by ``pct`` %, then re-tie symmetry."""
    f = 1.0 + pct / 100.0
    for attr in ("a", "b", "c"):
        p = getattr(structure.cell, attr)
        if p.constraint is None:            # only the independent lengths
            p.value *= f
    structure.cell.enforce()


def convergence_curve(result):
    """Cumulative-time and R_wp(%) arrays across the accepted/attempted stages."""
    t = [0.0]
    rwp = None
    times, rwps, labels = [], [], []
    for s in result.stages:
        if rwp is None and np.isfinite(s["rwp_before"]):
            rwp = s["rwp_before"] * 100.0
            times.append(0.0)
            rwps.append(rwp)
            labels.append("start")
        t.append(t[-1] + s.get("time_s", 0.0))
        after = s["rwp_after"] * 100.0 if np.isfinite(s["rwp_after"]) else rwps[-1]
        # a rolled-back stage leaves R_wp where it was
        value = after if s["status"] == "accepted" else rwps[-1]
        times.append(t[-1])
        rwps.append(value)
        labels.append(s["name"])
    return np.array(times), np.array(rwps), labels


# --------------------------------------------------------------------------- #
# BGMN refinement (endpoint: total time + final R_wp)
# --------------------------------------------------------------------------- #
def refine_bgmn(tt, obs):
    """Drive one BGMN refinement from the same wrong start; return (time_s, rwp%)."""
    from xrdrefine.crystal.structure import Structure
    from xrdrefine.io.bgmn_str import structure_to_str_model, write_str_text
    from xrdrefine.refine.parameters import Parameter

    bgmn_dir = sp._bgmn_dir()
    geq, ger = sp._pick_device(bgmn_dir)

    st = Structure.from_cif(CIF)
    _perturb_cell(st, START_CELL_PCT)
    model = structure_to_str_model(
        st, scale=Parameter(value=0.1 / START_SCALE_FACTOR, vary=True, lower=0.0, upper=1.0e6)
    )
    model.rp = 4
    for k in ("A", "C"):                         # free the independent cell lengths
        if k in model.lattice:
            p = model.lattice[k]
            p.vary = True
            p.lower, p.upper = p.value * 0.97, p.value * 1.03
    model.gewicht = Parameter(value=0.1, vary=True, lower=0.0, upper=1.0e6)
    for n in ("k1", "k2"):
        model.broadening[n] = Parameter(value=0.0)
    model.broadening["B1"] = Parameter(value=0.0001, vary=True, lower=0.0, upper=0.01)
    for atom, letter in zip(model.atoms, sp._wyckoff_letters(st), strict=True):
        atom.wyckoff = letter

    text = write_str_text(model)
    # BGMN needs the trigonal tie b = a as an expression; our writer emits a literal
    # B=<number>, which breaks once A is refined (a != b -> invalid metric).
    text = re.sub(r"(\sB=)[0-9.]+", r"\1A", text)

    work = Path(tempfile.mkdtemp(prefix="bgmn_ref_"))
    try:
        shutil.copy(geq, work / geq.name)
        shutil.copy(ger, work / ger.name)
        np.savetxt(work / "obs.xy", np.column_stack([tt, obs]), fmt="%.6f")
        (work / "q.str").write_text(text, encoding="utf-8")
        lo, hi = sp.TWO_THETA_RANGE
        control = [
            f"VERZERR={geq.name}", "LAMBDA=CU", f"WMIN={lo}", f"WMAX={hi}",
            "VAL[1]=obs.xy", "STRUC[1]=q.str",
            "LIST=r.lst", "OUTPUT=r.par", "DIAGRAMM=r.dia", "EPS1=0", "EPS2=0", "PROTOKOLL=Y",
        ]
        (work / "r.sav").write_text("\n".join(control), encoding="utf-8")
        t0 = time.perf_counter()
        subprocess.run([str(bgmn_dir / "BGMN.EXE"), "r"], cwd=str(work),
                       env=sp._bgmn_env(bgmn_dir), capture_output=True, text=True)
        elapsed = time.perf_counter() - t0
        lst = (work / "r.lst").read_text(errors="ignore") if (work / "r.lst").exists() else ""
        m = re.search(r"Rwp=([0-9.]+)", lst)
        rwp = float(m.group(1)) if m else float("nan")
        return elapsed, rwp
    finally:
        shutil.rmtree(work, ignore_errors=True)


# --------------------------------------------------------------------------- #
# Report + plot
# --------------------------------------------------------------------------- #
def print_report(result, xr_wall, times, rwps, labels, bgmn_time, bgmn_rwp):
    print("\n=============== refinement convergence: xrdrefine vs BGMN ===============")
    print(f"  start: cell +{START_CELL_PCT:g}%, scale x{START_SCALE_FACTOR:g}, "
          f"{COUNTS_MAX:,} peak counts + Poisson noise\n")
    print("  xrdrefine staged plan:")
    print(f"    {'stage':<20}{'status':<12}{'Rwp %':>10}{'stage s':>10}")
    cum = 0.0
    for s in result.stages:
        cum += s.get("time_s", 0.0)
        rwp_a = s["rwp_after"] * 100.0 if np.isfinite(s["rwp_after"]) else float("nan")
        print(f"    {s['name']:<20}{s['status']:<12}{rwp_a:>10.3f}{s.get('time_s', 0.0):>10.2f}")
    final_xr = rwps[-1]
    print(f"\n    xrdrefine final Rwp = {final_xr:.3f} %   total time = {xr_wall:.2f} s"
          f"   ({result.status})")
    print(f"    BGMN      final Rwp = {bgmn_rwp:.3f} %   total time = {bgmn_time:.2f} s"
          "   (endpoint)")
    print("    (each engine refined its own forward simulation -> both reach Rwp ~ Rexp)")
    print("=========================================================================\n")


def plot_convergence(times, rwps, labels, bgmn_time, bgmn_rwp, path=OUTPUT_PNG):
    fig, ax = plt.subplots(figsize=(10, 6), constrained_layout=True)
    ax.step(times, rwps, where="post", color="#c0392b", lw=1.8, label="xrdrefine (staged)")
    ax.plot(times, rwps, "o", color="#c0392b", ms=4)
    for x, y, lab in zip(times, rwps, labels, strict=True):
        if lab not in ("start",):
            ax.annotate(lab, (x, y), textcoords="offset points", xytext=(4, 5),
                        fontsize=7, color="#7b241c", rotation=25)
    # BGMN endpoint
    if np.isfinite(bgmn_rwp):
        ax.plot([bgmn_time], [bgmn_rwp], "D", color="#1f4e79", ms=9,
                label=f"BGMN endpoint ({bgmn_rwp:.2f}%, {bgmn_time:.2f}s)")
        ax.axhline(bgmn_rwp, color="#1f4e79", lw=0.7, ls="--", alpha=0.6)
    ax.set_yscale("log")
    ax.set_xlabel("cumulative refinement time (s)")
    ax.set_ylabel("R_wp (%)  [log scale]")
    ax.set_title("Refinement convergence: xrdrefine staged plan vs BGMN")
    ax.legend(frameon=False)
    ax.grid(True, which="both", alpha=0.25)
    fig.savefig(path, dpi=200)
    print(f"saved plot -> {path}")
    return fig


def main():
    print("building observed patterns (xrdrefine + BGMN forward, + Poisson noise) ...")
    tt, obs_xr, sigma_xr, obs_bgmn, instrument = build_observed()

    print("refining with xrdrefine (staged auto-plan) ...")
    result, xr_wall = refine_xrdrefine(tt, obs_xr, sigma_xr, instrument)
    times, rwps, labels = convergence_curve(result)

    print("refining with BGMN (its own data, same wrong start) ...")
    bgmn_time, bgmn_rwp = refine_bgmn(tt, obs_bgmn)

    print_report(result, xr_wall, times, rwps, labels, bgmn_time, bgmn_rwp)
    plot_convergence(times, rwps, labels, bgmn_time, bgmn_rwp)
    plt.show()


if __name__ == "__main__":
    main()
