#!/usr/bin/env python
"""Single-phase (1p) quartz refinement: observed vs calculated, xrdrefine vs BGMN.

Run it directly::

    python examples/compare_1p.py

Refines quartz against the 1-phase pattern (``examples/1p.xy``, created by
``multiphase_benchmark.py``; regenerated here if missing) with both engines and
overlays observed / calculated / difference for each, so the fit quality -- and
the cross-engine peak-shape difference behind the R_wp gap -- is visible directly.

The pattern is BGMN-synthesised, so BGMN fits its own peak shape almost exactly
while xrdrefine fits the same peaks with its (independent) fundamental-parameters
profile: positions match, the shape differs slightly, and on sharp peaks that
shows up as a larger pointwise R_wp. This plot is where you can see that.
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

import multiphase_benchmark as mb  # noqa: E402
import synthetic_pattern as sp  # noqa: E402

QUARTZ = mb.QUARTZ
OUTPUT_PNG = str(_REPO / "examples" / "compare_1p.png")


def load_1p():
    """Return (two_theta, obs) for the 1-phase pattern, synthesising if absent."""
    path = _REPO / "examples" / "1p.xy"
    if not path.exists():
        mb.synthesise(1, path)
    data = np.loadtxt(path)
    return data[:, 0], data[:, 1]


def fit_xrdrefine(tt, obs):
    """Refine quartz with xrdrefine; return (two_theta, obs, calc, rwp%, time_s)."""
    from xrdrefine.crystal.structure import Phase
    from xrdrefine.io.patterns import PatternData
    from xrdrefine.refine.refinement import Refinement

    # Calibrate the FPA to BGMN's resolution (FWHM at 45 deg), as elsewhere.
    _, ger = sp._pick_device(sp._bgmn_dir())
    cag = sp.fit_caglioti(tt, obs)
    target = None
    if cag:
        u, v, w = cag
        th = math.radians(45.0 / 2.0)
        target = math.sqrt(max(u * math.tan(th) ** 2 + v * math.tan(th) + w, 1e-6))
    inst = sp.fpa_instrument_for_device(ger, target)

    pattern = PatternData(tt, obs, np.sqrt(obs))
    phase = Phase.from_cif(QUARTZ, name="Quartz")
    t0 = time.perf_counter()
    result = Refinement(pattern, [phase], inst).run(plan="auto", refine_adp=False)
    dt = time.perf_counter() - t0
    return result.two_theta, result.y_obs, result.y_calc, result.agreement.rwp * 100.0, dt


def fit_bgmn(tt, obs):
    """Refine quartz with BGMN; return (two_theta, obs, calc, rwp%, time_s)."""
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
    text = re.sub(r"(\sB=)[0-9.]+", r"\1A", write_str_text(model))

    work = Path(tempfile.mkdtemp(prefix="bgmn_1p_"))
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
        dt = time.perf_counter() - t0
        tt_d, _per, y_calc, _bkg = sp._read_dia(work / "r.dia", 1)
        lst = (work / "r.lst").read_text(errors="ignore") if (work / "r.lst").exists() else ""
        m = re.search(r"Rwp=([0-9.]+)", lst)
        rwp = float(m.group(1)) if m else float("nan")
        # BGMN's .dia y_obs column (index 1) is the measured data on its grid
        return tt_d, obs, y_calc, rwp, dt
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _panel(ax, tt, obs, calc, title):
    diff = obs - calc
    ax.plot(tt, obs, ".", ms=2.0, color="#333333", label="observed")
    ax.plot(tt, calc, "-", lw=0.9, color="#c0392b", label="calculated")
    off = -0.18 * obs.max()
    ax.plot(tt, diff + off, "-", lw=0.6, color="#1f8a4c", label="difference")
    ax.axhline(off, color="k", lw=0.4)
    ax.set_title(title, fontsize=11)
    ax.set_ylabel("intensity (counts)")
    ax.legend(frameon=False, fontsize=8, loc="upper right")


def main():
    tt, obs = load_1p()
    print("refining 1p quartz with xrdrefine ...")
    tx, ox, cx, rx, dx = fit_xrdrefine(tt, obs)
    print("refining 1p quartz with BGMN ...")
    tb, ob, cb, rb, db = fit_bgmn(tt, obs)
    print(f"  xrdrefine: Rwp={rx:.2f}%  ({dx:.2f}s)")
    print(f"  BGMN:      Rwp={rb:.2f}%  ({db:.2f}s)")

    fig, (a1, a2) = plt.subplots(2, 1, figsize=(11, 8), sharex=True,
                                 constrained_layout=True)
    _panel(a1, tx, ox, cx, f"xrdrefine — quartz fit of 1p.xy   (Rwp = {rx:.1f} %)")
    _panel(a2, tb, ob, cb, f"BGMN — quartz fit of 1p.xy   (Rwp = {rb:.1f} %)")
    a2.set_xlabel(r"2$\theta$ (degrees)")
    fig.suptitle("Single-phase quartz refinement: observed / calculated / difference",
                 fontsize=12)
    fig.savefig(OUTPUT_PNG, dpi=200)
    print(f"saved plot -> {OUTPUT_PNG}")
    plt.show()


if __name__ == "__main__":
    main()
