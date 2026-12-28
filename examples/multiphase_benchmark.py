#!/usr/bin/env python
"""Single-phase quartz refinement vs pattern complexity: xrdrefine vs BGMN.

Run it directly::

    python examples/multiphase_benchmark.py

Two steps:

1. **Synthesise** four powder patterns with 1, 3, 5 and 9 crystalline phases
   (quartz is always present), using BGMN's forward model via
   ``synthetic_pattern.generate_by_bgmn``, add Poisson counting noise, and write
   them as ``1p.xy``, ``3p.xy``, ``5p.xy``, ``9p.xy`` (2theta, counts).

2. **Refine only quartz** (``tests/data/quartz.cif``) against each pattern with
   both engines. As more phases are added, quartz is a smaller fraction of the
   pattern and the other (unmodelled) phases become residual, so R_wp rises --
   this measures how each engine behaves fitting a target phase in an
   increasingly crowded pattern, and how fast.

The result is one figure (``multiphase_benchmark.png``) with R_wp and wall-clock
time versus the number of phases, for BGMN and xrdrefine.

Phases (all quartz-free CIFs from the Crystallography Open Database, public
domain, cached under ``examples/phases/``): corundum, fluorite, halite,
periclase, silicon, calcite, muscovite, biotite.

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

import synthetic_pattern as sp  # noqa: E402

# ============================== CONFIG ===============================
QUARTZ = str(_REPO / "tests" / "data" / "quartz.cif")
_D = _REPO / "tests" / "data"
_P = _REPO / "examples" / "phases"
# quartz is prepended to every set; these are the "other" phases, in the order
# they are added as the pattern grows.
OTHERS = [
    ("Corundum", str(_P / "1000032.cif")),
    ("Fluorite", str(_D / "caf2.cif")),
    ("Halite", str(_D / "nacl.cif")),
    ("Periclase", str(_P / "1000053.cif")),
    ("Silicon", str(_D / "si.cif")),
    ("Calcite", str(_P / "9000095.cif")),
    ("Muscovite", str(_D / "9001266.cif")),
    ("Biotite", str(_D / "9004411.cif")),
]
PHASE_COUNTS = [1, 3, 5, 9]
COUNTS_MAX = 50_000          # peak counts the pattern is scaled to before noise
SEED = 0
OUTPUT_PNG = str(_REPO / "examples" / "multiphase_benchmark.png")
# =====================================================================


def phase_set(n: int):
    """The n-phase mixture: quartz first, then the first n-1 "other" phases."""
    phases = [(QUARTZ, "Quartz", 1.0)]
    for name, cif in OTHERS[: n - 1]:
        phases.append((cif, name, 1.0))
    return phases


# --------------------------------------------------------------------------- #
# Step 1 -- synthesise the patterns
# --------------------------------------------------------------------------- #
def synthesise(n: int, path: Path):
    """BGMN forward pattern for the n-phase mix + Poisson noise -> path (.xy)."""
    tt, total, _per, _names, _diff = sp.generate_by_bgmn(phase_set(n))
    clean = total / total.max() * COUNTS_MAX
    rng = np.random.default_rng(SEED)
    obs = np.maximum(rng.poisson(np.maximum(clean, 0.0)).astype(float), 1.0)
    np.savetxt(path, np.column_stack([tt, obs]), fmt="%.6f")
    return tt, obs, np.sqrt(obs)


# --------------------------------------------------------------------------- #
# Step 2a -- refine quartz with xrdrefine
# --------------------------------------------------------------------------- #
def refine_xrdrefine(tt, obs, sigma, instrument):
    from xrdrefine.crystal.structure import Phase
    from xrdrefine.io.patterns import PatternData
    from xrdrefine.profile import fpa
    from xrdrefine.refine.refinement import Refinement

    # Start each refinement from a cold kernel cache so the timing reflects the
    # actual per-refinement work, not reuse warmed by earlier runs in this process.
    fpa._full_kernel_cached.cache_clear()
    fpa._instrument_kernel_cached.cache_clear()

    pattern = PatternData(tt, obs, sigma)
    phase = Phase.from_cif(QUARTZ, name="Quartz")
    t0 = time.perf_counter()
    result = Refinement(pattern, [phase], instrument).run(plan="auto", refine_adp=False)
    return time.perf_counter() - t0, result.agreement.rwp * 100.0


# --------------------------------------------------------------------------- #
# Step 2b -- refine quartz with BGMN
# --------------------------------------------------------------------------- #
def refine_bgmn(tt, obs):
    """Refine quartz against the pattern with BGMN; return (time_s, rwp%)."""
    from xrdrefine.crystal.structure import Structure
    from xrdrefine.io.bgmn_str import structure_to_str_model, write_str_text
    from xrdrefine.refine.parameters import Parameter

    bgmn_dir = sp._bgmn_dir()
    geq, ger = sp._pick_device(bgmn_dir)
    st = Structure.from_cif(QUARTZ)
    model = structure_to_str_model(st, scale=Parameter(value=0.1, vary=True, lower=0.0, upper=1e6))
    model.rp = 4
    for k in ("A", "C"):
        if k in model.lattice:
            p = model.lattice[k]
            p.vary = True
            p.lower, p.upper = p.value * 0.97, p.value * 1.03
    model.gewicht = Parameter(value=0.1, vary=True, lower=0.0, upper=1e6)
    for nm in ("k1", "k2"):
        model.broadening[nm] = Parameter(value=0.0)
    model.broadening["B1"] = Parameter(value=0.0001, vary=True, lower=0.0, upper=0.01)
    for atom, letter in zip(model.atoms, sp._wyckoff_letters(st), strict=True):
        atom.wyckoff = letter
    text = re.sub(r"(\sB=)[0-9.]+", r"\1A", write_str_text(model))  # trigonal tie b=a

    work = Path(tempfile.mkdtemp(prefix="bgmn_mp_"))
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
        return elapsed, (float(m.group(1)) if m else float("nan"))
    finally:
        shutil.rmtree(work, ignore_errors=True)


# --------------------------------------------------------------------------- #
# Plot
# --------------------------------------------------------------------------- #
def plot(counts, xr_rwp, xr_time, bg_rwp, bg_time, path=OUTPUT_PNG):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 8), sharex=True,
                                   constrained_layout=True)
    ax1.plot(counts, xr_rwp, "o-", color="#c0392b", lw=1.8, label="xrdrefine")
    ax1.plot(counts, bg_rwp, "s--", color="#1f4e79", lw=1.8, label="BGMN")
    ax1.set_ylabel("R_wp (%)")
    ax1.set_title("Single-phase quartz refinement vs number of phases in the pattern")
    ax1.legend(frameon=False)
    ax1.grid(True, alpha=0.25)
    ax1.text(0.5, -0.02,
             "patterns are BGMN-synthesised, so xrdrefine carries a fixed "
             "cross-engine peak-shape offset in R_wp;\nthe trend (R_wp rises as "
             "unmodelled phases grow) is the comparable signal",
             transform=ax1.transAxes, ha="center", va="top", fontsize=7.5,
             color="#555555")

    ax2.plot(counts, xr_time, "o-", color="#c0392b", lw=1.8, label="xrdrefine")
    ax2.plot(counts, bg_time, "s--", color="#1f4e79", lw=1.8, label="BGMN")
    ax2.set_ylabel("refinement wall time (s)")
    ax2.set_xlabel("number of phases in the synthesised pattern")
    ax2.set_xticks(counts)
    ax2.legend(frameon=False)
    ax2.grid(True, alpha=0.25)

    fig.savefig(path, dpi=200)
    print(f"saved plot -> {path}")
    return fig


def main():
    # One FPA instrument, calibrated to BGMN's resolution off the 1-phase pattern.
    tt, obs1, _ = synthesise(1, _REPO / "examples" / "1p.xy")
    _, ger = sp._pick_device(sp._bgmn_dir())
    cag = sp.fit_caglioti(tt, obs1)
    target = None
    if cag:
        u, v, w = cag
        th = math.radians(45.0 / 2.0)
        target = math.sqrt(max(u * math.tan(th) ** 2 + v * math.tan(th) + w, 1e-6))
    instrument = sp.fpa_instrument_for_device(ger, target)

    patterns = {1: (tt, obs1, np.sqrt(obs1))}
    for n in PHASE_COUNTS:
        if n == 1:
            continue
        patterns[n] = synthesise(n, _REPO / "examples" / f"{n}p.xy")

    xr_rwp, xr_time, bg_rwp, bg_time = [], [], [], []
    print(f"\n{'phases':>7}{'xr Rwp%':>10}{'xr s':>8}{'BGMN Rwp%':>11}{'BGMN s':>9}")
    for n in PHASE_COUNTS:
        t, o, s = patterns[n]
        xt, xr = refine_xrdrefine(t, o, s, instrument)
        bt, br = refine_bgmn(t, o)
        xr_rwp.append(xr)
        xr_time.append(xt)
        bg_rwp.append(br)
        bg_time.append(bt)
        print(f"{n:>7}{xr:>10.2f}{xt:>8.2f}{br:>11.2f}{bt:>9.2f}")

    plot(PHASE_COUNTS, xr_rwp, xr_time, bg_rwp, bg_time)
    plt.show()


if __name__ == "__main__":
    main()
