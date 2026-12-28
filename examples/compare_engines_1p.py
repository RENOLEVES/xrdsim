#!/usr/bin/env python
"""Three-engine quartz refinement comparison on 1p.xy: xrdrefine, BGMN, rietx.

Run it directly::

    RIETX_COMPILED=0 python examples/compare_engines_1p.py

Refines quartz (``tests/data/quartz.cif``) against the single-phase pattern
``examples/1p.xy`` (BGMN-synthesised + Poisson noise) with three independent
engines and compares:

* **R_wp** and wall-clock time, and
* the **recovered lattice parameters** a, c against the truth in the CIF -- the
  engine-independent correctness check (R_wp is inflated for xrdrefine and rietx
  because they fit BGMN-generated peak shapes with their own profiles; the cell
  they recover should nevertheless agree).

rietx (https://github.com/yue-here/rietx, MIT) is the reference package this
project's API was modelled on; it is imported from the gitignored
``_reference/rietx`` checkout with its compiled kernel tier off (``RIETX_COMPILED=0``).

Outputs a printed table and ``compare_engines_1p.png`` (observed / calculated /
difference for each engine).
"""

from __future__ import annotations

import math
import os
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
sys.path.insert(0, str(_REPO / "_reference" / "rietx" / "src"))
os.environ.setdefault("RIETX_COMPILED", "0")

import multiphase_benchmark as mb  # noqa: E402
import synthetic_pattern as sp  # noqa: E402

QUARTZ = str(_REPO / "tests" / "data" / "quartz.cif")
OUTPUT_PNG = str(_REPO / "examples" / "compare_engines_1p.png")


def truth_cell():
    """(a, c) from quartz.cif, the ground truth the refinements should recover."""
    from xrdrefine.crystal.structure import Structure
    st = Structure.from_cif(QUARTZ)
    return st.cell.a.value, st.cell.c.value


def load_1p():
    path = _REPO / "examples" / "1p.xy"
    if not path.exists():
        mb.synthesise(1, path)
    d = np.loadtxt(path)
    return d[:, 0], d[:, 1]


# --------------------------------------------------------------------------- #
def run_xrdrefine(tt, obs):
    from xrdrefine.crystal.structure import Phase
    from xrdrefine.io.patterns import PatternData
    from xrdrefine.refine.refinement import Refinement

    _, ger = sp._pick_device(sp._bgmn_dir())
    cag = sp.fit_caglioti(tt, obs)
    target = None
    if cag:
        u, v, w = cag
        th = math.radians(45.0 / 2.0)
        target = math.sqrt(max(u * math.tan(th) ** 2 + v * math.tan(th) + w, 1e-6))
    inst = sp.fpa_instrument_for_device(ger, target)
    phase = Phase.from_cif(QUARTZ, name="Quartz")
    t0 = time.perf_counter()
    res = Refinement(PatternData(tt, obs, np.sqrt(obs)), [phase], inst).run(
        plan="auto", refine_adp=False)
    dt = time.perf_counter() - t0
    cell = res.phases[0].structure.cell
    return {
        "name": "xrdrefine", "rwp": res.agreement.rwp * 100.0, "time": dt,
        "a": cell.a.value, "c": cell.c.value,
        "x": res.two_theta, "obs": res.y_obs, "calc": res.y_calc,
    }


def run_bgmn(tt, obs):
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

    work = Path(tempfile.mkdtemp(prefix="bgmn_cmp_"))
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
        lst = (work / "r.lst").read_text(errors="ignore")
        tt_d, _per, y_calc, _bkg = sp._read_dia(work / "r.dia", 1)
        rwp = float(re.search(r"Rwp=([0-9.]+)", lst).group(1))
        # Local parameters block reports A=, C= in nm -> Angstrom
        a_nm = float(re.search(r"\bA=([0-9.]+)", lst).group(1))
        c_nm = float(re.search(r"\bC=([0-9.]+)", lst).group(1))
        return {
            "name": "BGMN", "rwp": rwp, "time": dt, "a": a_nm * 10.0, "c": c_nm * 10.0,
            "x": tt_d, "obs": obs, "calc": y_calc,
        }
    finally:
        shutil.rmtree(work, ignore_errors=True)


def run_rietx(tt, obs):
    import rietx as rx

    data = rx.read_pattern(str(_REPO / "examples" / "1p.xy"))
    st = rx.Structure.from_cif(QUARTZ)
    inst = rx.Instrument.bragg_brentano(radiation="CuKa", goniometer_radius_mm=220.0, ka2_ratio=0.5)
    t0 = time.perf_counter()
    res = rx.Refinement(st, inst, history=False).fit(data, plan="mccusker_default")
    dt = time.perf_counter() - t0
    vals = [p.model_dump()["value"] for p in res.parameters]
    # trigonal quartz: first two refined lengths are a (=b), third is c
    a, c = vals[0], vals[2]
    return {
        "name": "rietx", "rwp": res.statistics.rwp * 100.0, "time": dt, "a": a, "c": c,
        "x": np.asarray(res.two_theta), "obs": np.asarray(res.y_obs),
        "calc": np.asarray(res.y_calc),
    }


# --------------------------------------------------------------------------- #
def _panel(ax, r, ta, tc):
    obs, calc, x = r["obs"], r["calc"], r["x"]
    diff = obs - calc
    off = -0.18 * obs.max()
    ax.plot(x, obs, ".", ms=1.8, color="#333333", label="obs")
    ax.plot(x, calc, "-", lw=0.8, color="#c0392b", label="calc")
    ax.plot(x, diff + off, "-", lw=0.6, color="#1f8a4c", label="diff")
    ax.axhline(off, color="k", lw=0.4)
    da, dc = (r["a"] - ta) * 1e3, (r["c"] - tc) * 1e3
    ax.set_title(f"{r['name']}:  Rwp={r['rwp']:.1f}%   t={r['time']:.2f}s   "
                 f"a={r['a']:.4f} (Δ{da:+.1f} mÅ)  c={r['c']:.4f} (Δ{dc:+.1f} mÅ)",
                 fontsize=10)
    ax.set_ylabel("counts")
    ax.legend(frameon=False, fontsize=7, loc="upper right")


def main():
    ta, tc = truth_cell()
    tt, obs = load_1p()
    results = [run_xrdrefine(tt, obs), run_bgmn(tt, obs), run_rietx(tt, obs)]

    print(f"\n  quartz truth (quartz.cif):  a = {ta:.4f} A   c = {tc:.4f} A\n")
    print(f"  {'engine':<11}{'Rwp %':>8}{'time s':>8}{'a (A)':>11}{'c (A)':>11}"
          f"{'da mA':>8}{'dc mA':>8}")
    for r in results:
        print(f"  {r['name']:<11}{r['rwp']:>8.2f}{r['time']:>8.2f}{r['a']:>11.4f}{r['c']:>11.4f}"
              f"{(r['a']-ta)*1e3:>8.1f}{(r['c']-tc)*1e3:>8.1f}")
    print("\n  (Rwp is inflated for xrdrefine & rietx: both fit BGMN-made peak shapes")
    print("   with their own profiles. The recovered cell is the fair comparison.)\n")

    fig, axes = plt.subplots(3, 1, figsize=(11, 10), sharex=True, constrained_layout=True)
    for ax, r in zip(axes, results, strict=True):
        _panel(ax, r, ta, tc)
    axes[-1].set_xlabel(r"2$\theta$ (degrees)")
    fig.suptitle("Single-phase quartz refinement — xrdrefine vs BGMN vs rietx", fontsize=12)
    fig.savefig(OUTPUT_PNG, dpi=200)
    print(f"saved plot -> {OUTPUT_PNG}")
    plt.show()


if __name__ == "__main__":
    main()
