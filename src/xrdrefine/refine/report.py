"""Refinement result and machine-readable fit report (M7).

:class:`RefinementResult` is what a refinement returns: the refined model, the
fitted profile, agreement indices, QPA, and diagnostics. :class:`FitReport` is
the JSON-serialisable summary built from it (numbers, not pixels), designed for
both humans and agents.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np


@dataclass(slots=True)
class Agreement:
    """Profile agreement indices."""

    rwp: float
    rp: float
    rexp: float
    gof: float  # chi^2 == gof**2
    r_bragg: dict[str, float] = field(default_factory=dict)  # per phase


@dataclass(slots=True)
class RefinementResult:
    """The outcome of a refinement.

    Attributes
    ----------
    status:
        ``"converged"``, ``"diverged"``, or ``"max_iter"``.
    agreement:
        Rwp / Rp / Rexp / GOF / R-Bragg.
    two_theta, y_obs, y_calc, y_bkg:
        The fitted profile on the pattern grid.
    phases, instrument:
        The refined model (parameters carry their esds).
    qpa:
        Quantitative phase analysis (wt% per phase, amorphous content).
    warnings:
        Explicit diagnostics: unknown keywords, parameters at bounds,
        non-positive-definite covariance, divergence (spec rule 6).
    """

    status: str
    agreement: Agreement
    two_theta: np.ndarray
    y_obs: np.ndarray
    y_calc: np.ndarray
    y_bkg: np.ndarray
    phases: list = field(default_factory=list)
    instrument: object | None = None
    qpa: dict = field(default_factory=dict)
    stages: list = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def summary(self) -> str:
        """One-screen text summary: Rwp, GOF, QPA wt%, lattice, size/strain."""
        a = self.agreement
        lines = [
            f"Refinement: status={self.status}",
            f"  Rwp={a.rwp:.4f}  Rp={a.rp:.4f}  Rexp={a.rexp:.4f}  GOF={a.gof:.3f}",
        ]
        for i, ph in enumerate(self.phases):
            name = getattr(ph, "name", None) or f"phase {i}"
            lines.append(f"Phase: {name}")
            lines.append(f"  scale = {_fmt(ph.scale)}")
            lines.append(f"  cell  = {_fmt_cell(ph.structure.cell)}")
            if getattr(ph, "size_nm", None) is not None and ph.size_nm.vary:
                lines.append(f"  crystallite size = {_fmt(ph.size_nm)} nm")
            if getattr(ph, "strain", None) is not None and ph.strain.vary:
                lines.append(f"  microstrain = {_fmt(ph.strain)}")
            if name in self.qpa:
                lines.append(f"  QPA weight fraction = {100 * self.qpa[name]:.1f} wt%")
        if self.stages:
            lines.append("Stages:")
            for s in self.stages:
                lines.append(
                    f"  {s['name']:<22} {s['status']:<11} "
                    f"Rwp {s['rwp_before']:.4f} -> {s['rwp_after']:.4f}"
                )
        for w in self.warnings:
            lines.append(f"warning: {w}")
        return "\n".join(lines)

    def report(self) -> FitReport:
        """Build the machine-readable :class:`FitReport` (numbers, not pixels)."""
        try:
            from .. import __version__
        except Exception:  # pragma: no cover
            __version__ = "unknown"
        a = self.agreement
        phases = []
        for i, ph in enumerate(self.phases):
            name = getattr(ph, "name", None) or f"phase_{i}"
            cell = ph.structure.cell
            entry = {
                "name": name,
                "space_group": ph.structure.space_group,
                "scale": _param_dict(ph.scale),
                "cell": {k: _param_dict(getattr(cell, k))
                         for k in ("a", "b", "c", "alpha", "beta", "gamma")},
                "atoms": [_atom_dict(at) for at in ph.structure.atoms],
            }
            if getattr(ph, "size_nm", None) is not None:
                entry["size_nm"] = _param_dict(ph.size_nm)
            if getattr(ph, "strain", None) is not None:
                entry["strain"] = _param_dict(ph.strain)
            if getattr(ph, "diffuse", None) is not None:
                entry["diffuse"] = {
                    "compton": _param_dict(ph.diffuse.compton),
                    "tds": _param_dict(ph.diffuse.tds),
                }
            if name in self.qpa:
                entry["weight_fraction"] = self.qpa[name]
            phases.append(entry)
        data = {
            "xrdrefine_version": __version__,
            "status": self.status,
            "agreement": {"rwp": a.rwp, "rp": a.rp, "rexp": a.rexp, "gof": a.gof,
                          "r_bragg": a.r_bragg},
            "n_points": int(np.asarray(self.two_theta).size),
            "phases": phases,
            "qpa": self.qpa,
            "stages": self.stages,
            "warnings": self.warnings,
        }
        return FitReport(data=data)

    def plot(self, path: str | os.PathLike[str] | None = None):
        """Plot obs/calc/diff with per-phase tick marks (M7)."""
        from ..plotting import plot_fit

        return plot_fit(self, path=path)

    def save(self, directory: str | os.PathLike[str]) -> None:
        """Write refined ``.cif`` + ``.str`` per phase, ``report.json``, summary, plot."""
        from ..io.bgmn_str import structure_to_str_model, write_str_file
        from ..io.cif import write_cif

        directory = os.fspath(directory)
        os.makedirs(directory, exist_ok=True)
        for i, ph in enumerate(self.phases):
            name = _safe_name(getattr(ph, "name", None) or f"phase_{i}")
            write_cif(ph.structure, os.path.join(directory, f"{name}.cif"))
            model = structure_to_str_model(ph.structure, scale=ph.scale)
            write_str_file(model, os.path.join(directory, f"{name}.str"))
        self.report().to_json(os.path.join(directory, "report.json"))
        with open(os.path.join(directory, "summary.txt"), "w", encoding="utf-8") as fh:
            fh.write(self.summary() + "\n")
        try:
            self.plot(os.path.join(directory, "fit.png"))
        except Exception as exc:  # plotting must never block saving the numbers
            self.warnings.append(f"plot failed: {exc}")


@dataclass(slots=True)
class FitReport:
    """JSON-serialisable fit report (numbers, not pixels)."""

    data: dict = field(default_factory=dict)

    def to_json(self, path: str | os.PathLike[str] | None = None) -> str:
        import json

        text = json.dumps(self.data, indent=2, default=float)
        if path is not None:
            with open(os.fspath(path), "w", encoding="utf-8") as fh:
                fh.write(text)
        return text


def _atom_dict(at) -> dict:
    d = {
        "label": at.label, "element": at.element,
        "x": _param_dict(at.x), "y": _param_dict(at.y), "z": _param_dict(at.z),
        "occupancy": _param_dict(at.occupancy),
    }
    if getattr(at, "u_aniso", None) is not None:
        d["u_aniso"] = dict(zip(
            ("u11", "u22", "u33", "u12", "u13", "u23"),
            (_param_dict(p) for p in at.u_aniso),
            strict=True,
        ))
    else:
        d["b_iso"] = _param_dict(at.b_iso)
    return d


def _param_dict(p) -> dict:
    return {"value": p.value, "esd": p.esd, "refined": p.vary, "unit": p.unit}


def _fmt(p) -> str:
    s = f"{p.value:.6g}"
    if p.esd:
        s += f"({_esd_digits(p.value, p.esd)})"
    return s


def _esd_digits(value: float, esd: float) -> str:
    """Crystallographic esd-in-parentheses on the last shown digits (best effort)."""
    try:
        return f"{esd:.2g}"
    except Exception:  # pragma: no cover
        return str(esd)


def _fmt_cell(cell) -> str:
    return (f"a={_fmt(cell.a)} b={_fmt(cell.b)} c={_fmt(cell.c)} "
            f"alpha={_fmt(cell.alpha)} beta={_fmt(cell.beta)} gamma={_fmt(cell.gamma)}")


def _safe_name(name: str) -> str:
    return "".join(ch if (ch.isalnum() or ch in "_-") else "_" for ch in name) or "phase"
