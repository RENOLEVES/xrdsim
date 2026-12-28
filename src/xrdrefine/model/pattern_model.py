"""The full forward model y_calc(2theta) and its parameter set (M5).

y_calc(2theta_i) = y_bkg + sum_phases S_p * sum_hkl I_hkl * Phi(2theta_i - 2theta_hkl)

with, for Rietveld, I_hkl = m * Lp * P_hkl * |F_hkl|^2. Pawley frees each I_hkl;
Le Bail extracts them from the data each evaluation. Peak positions use the
current cell plus zero-shift and specimen-displacement corrections; profiles come
from the instrument (FPA doublet internal, or pseudo-Voigt with a Ka2 companion).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from ..crystal import reflections, symmetry
from ..crystal.scattering import structure_factors
from ..refine.parameters import Parameter
from . import corrections
from .background import Background
from .instrument import Instrument

Mode = Literal["rietveld", "lebail", "pawley"]
_RAD2DEG = 180.0 / math.pi


@dataclass(slots=True)
class _PhaseState:
    """Fixed per-phase reflection bookkeeping (hkl list generated once)."""

    phase: object
    hkl: np.ndarray                      # (N, 3) int
    multiplicity: np.ndarray             # (N,)
    orbits: list                         # length N, each (M_i, 3) for PO averaging
    intensities: np.ndarray              # (N,) working intensities (Le Bail extraction)
    intensity_params: list | None = None  # per-reflection free Parameters (Pawley)


@dataclass(slots=True)
class PatternModel:
    """Assembles the calculated pattern and exposes its refinable parameters."""

    pattern: object
    phases: list
    instrument: Instrument
    background: Background
    mode: Mode = "rietveld"
    zero: Parameter = field(default_factory=lambda: Parameter(value=0.0))
    displacement: Parameter | None = None
    two_theta_limits: tuple[float, float] | None = None
    peak_window_deg: float = 2.0
    _states: list = field(default_factory=list)
    _mask: np.ndarray | None = None
    _uniform_grid: bool = False

    def __post_init__(self) -> None:
        tt = self.pattern.two_theta
        lo, hi = self.two_theta_limits or (float(tt[0]), float(tt[-1]))
        self._mask = (tt >= lo) & (tt <= hi)
        # A uniform grid lets the FPA peak sum be vectorised (one gather+interp
        # for all reflections) instead of a Python per-reflection loop.
        d = np.diff(tt)
        self._uniform_grid = bool(d.size and np.allclose(d, d[0], rtol=1e-6, atol=0.0))
        self.background.set_range(lo, hi)
        wl = self.instrument.wavelength
        margin = self.peak_window_deg
        self._states = []
        for ph in self.phases:
            refs = reflections.generate_reflections(
                ph.structure, wl,
                two_theta_min=max(0.5, lo - margin), two_theta_max=min(179.0, hi + margin),
            )
            sg = symmetry.space_group(ph.structure)
            hkl = np.array([r.hkl for r in refs], dtype=float)
            mult = np.array([r.multiplicity for r in refs], dtype=float)
            orbits = [np.array(sorted(symmetry._laue_orbit(r.hkl, sg)), dtype=float)
                      for r in refs]
            inten = np.ones(len(refs), dtype=float)
            iparams = None
            if self.mode == "pawley":
                iparams = [Parameter(value=1.0, vary=True, lower=0.0) for _ in refs]
            self._states.append(_PhaseState(ph, hkl, mult, orbits, inten, iparams))

    # ------------------------------------------------------------------ geometry
    def _two_theta_hkl(self, phase, hkl: np.ndarray, wavelength: float):
        phase.structure.cell.enforce()  # keep symmetry-tied cell params in sync
        gstar = corrections.reciprocal_metric(phase.structure.gemmi_cell())
        inv_d2 = np.einsum("ij,jk,ik->i", hkl, gstar, hkl)
        s = wavelength * np.sqrt(np.maximum(inv_d2, 0.0)) / 2.0
        ok = s < 1.0
        tt = np.full(hkl.shape[0], np.nan)
        tt[ok] = 2.0 * np.degrees(np.arcsin(s[ok]))
        shift = self.zero.value
        if self.displacement is not None:
            shift = shift + corrections.displacement_shift_deg(
                tt, self.displacement.value, self.instrument.geometry.goniometer_radius_mm
            )
        return tt + shift, ok, gstar

    def _rietveld_intensities(self, state, tt, ok, gstar):
        ph = state.phase
        wl = self.instrument.wavelength
        f2 = np.zeros(state.hkl.shape[0])
        hkl_ok = state.hkl[ok]
        f2[ok] = np.abs(structure_factors(ph.structure, hkl_ok, wavelength=wl)) ** 2
        lp = corrections.lorentz_polarization(
            np.where(ok, tt, 1.0), self.instrument.geometry.monochromator_two_theta_deg
        )
        inten = ph.scale.value * state.multiplicity * lp * f2
        po = ph.preferred_orientation
        if po is not None:
            factors = np.array([
                po.factor(tuple(int(v) for v in state.hkl[i]), gstar, state.orbits[i])
                for i in range(state.hkl.shape[0])
            ])
            inten = inten * factors
        return np.where(ok, inten, 0.0)

    # ------------------------------------------------------------------ evaluate
    def evaluate(self) -> np.ndarray:
        """Full calculated pattern y_calc on the pattern grid."""
        bkg, braggs, diffuses = self.evaluate_parts()
        y = bkg
        for part in (*braggs, *diffuses):
            y = y + part
        return y

    def evaluate_parts(self) -> tuple[np.ndarray, list, list]:
        """Calculated pattern split into (background, [Bragg per phase], [diffuse per phase]).

        The Bragg part of each phase is exactly linear in that phase's scale
        factor, so exposing it lets the optimiser build the scale derivative
        analytically (see ``refine/lm.py``) instead of by finite differences.
        ``evaluate()`` is just the sum of all three.
        """
        tt_grid = self.pattern.two_theta
        bkg = self.background.evaluate(tt_grid)
        wl = self.instrument.wavelength
        braggs: list = []
        diffuses: list = []
        for state in self._states:
            ph = state.phase
            tt, ok, gstar = self._two_theta_hkl(ph, state.hkl, wl)
            size = ph.size_nm.value if ph.size_nm else None
            strain = ph.strain.value if ph.strain else None
            if self.mode == "rietveld":
                inten = self._rietveld_intensities(state, tt, ok, gstar)
            elif self.mode == "pawley":
                vals = np.array([p.value for p in state.intensity_params])
                inten = np.where(ok, vals, 0.0)
            else:  # lebail: extract below
                inten = None
            braggs.append(self._phase_peaks(tt_grid, tt, ok, state, inten, size, strain, ph))
            diffuse = getattr(ph, "diffuse", None)
            if diffuse is not None:
                pol = corrections.polarization(
                    tt_grid, self.instrument.geometry.monochromator_two_theta_deg
                )
                diffuses.append(diffuse.evaluate(tt_grid, ph.structure, wl, polarization=pol))
            else:
                diffuses.append(np.zeros_like(tt_grid))
        return bkg, braggs, diffuses

    def _phase_peaks(self, tt_grid, tt, ok, state, inten, size, strain, ph):
        """Sum the reflection profiles for one phase (Le Bail extracts intensities)."""
        if self.mode == "lebail":
            return self._lebail_phase(tt_grid, tt, ok, state, size, strain)
        sel = ok & (inten > 0)
        if not sel.any():
            return np.zeros_like(tt_grid)
        if self.instrument.profile_mode == "fpa" and self._uniform_grid:
            return self._fpa_peaks_vectorized(tt_grid, tt[sel], inten[sel], size, strain)
        total = np.zeros_like(tt_grid)
        for i in range(state.hkl.shape[0]):
            if not ok[i] or inten[i] <= 0:
                continue
            total += inten[i] * self._single_peak(tt_grid, tt[i], size, strain)
        return total

    def _fpa_peaks_vectorized(self, tt_grid, centers, intens, size, strain):
        """Sum all FPA reflection profiles in one pass (uniform grid, FPA mode).

        Every reflection shares the same relative kernel grid, so the per-peak
        ``np.interp`` + scatter of :meth:`_single_peak` becomes a single gather +
        vectorised linear interpolation + ``np.add.at``. Numerically identical to
        the loop (same window, same linear interpolation, same left/right=0).
        """
        inst = self.instrument
        grid = None
        kernels = []
        for c in centers:                      # cached kernel lookup per reflection
            grid, k = inst.fpa_kernel(float(c), size_nm=size, strain=strain)
            kernels.append(k)
        kmat = np.asarray(kernels)             # (n, M)
        g0 = grid[0]
        step_k = grid[1] - grid[0]
        m = grid.size
        shifted = centers + inst.zero_shift_deg  # profile centres (match peak_profile)
        w = self.peak_window_deg
        step_out = tt_grid[1] - tt_grid[0]
        width = int(round(2.0 * w / step_out)) + 2
        lo = np.searchsorted(tt_grid, centers - w)
        hi = np.searchsorted(tt_grid, centers + w)     # exclusive window end (matches loop)
        cols = lo[:, None] + np.arange(width)[None, :]  # (n, width)
        in_win = (cols < hi[:, None]) & (cols < tt_grid.size)
        cols_c = np.clip(cols, 0, tt_grid.size - 1)
        x = tt_grid[cols_c] - shifted[:, None]          # offset into the relative kernel
        pos = (x - g0) / step_k
        i0 = np.floor(pos).astype(np.intp)
        frac = pos - i0
        valid = in_win & (i0 >= 0) & (i0 < m - 1)
        i0c = np.clip(i0, 0, m - 2)
        prof = (np.take_along_axis(kmat, i0c, 1) * (1.0 - frac)
                + np.take_along_axis(kmat, i0c + 1, 1) * frac)
        prof = np.where(valid, prof, 0.0) * intens[:, None]
        total = np.zeros_like(tt_grid)
        np.add.at(total, cols_c, prof)
        return total

    def _single_peak(self, tt_grid, center, size, strain):
        """One reflection's area-1 profile on a local window of the full grid."""
        w = self.peak_window_deg
        lo = np.searchsorted(tt_grid, center - w)
        hi = np.searchsorted(tt_grid, center + w)
        out = np.zeros_like(tt_grid)
        if hi <= lo:
            return out
        sub = tt_grid[lo:hi]
        prof = self.instrument.peak_profile(sub, center, size_nm=size, strain=strain)
        out[lo:hi] = prof
        return out

    def _lebail_phase(self, tt_grid, tt, ok, state, size, strain, *, n_iter: int = 8):
        """Le Bail: iteratively partition observed intensity among the reflections.

        Profiles are normalised to unit *sum* on the grid so I_k is the point-sum
        integrated intensity and calc = sum_k I_k phi_k is self-consistent. The
        extraction is iterated to (near) convergence each evaluation, seeded from
        the previous intensities, so y_calc is a smooth function of cell/profile.
        """
        obs = np.maximum(self.pattern.intensity - self.background.evaluate(tt_grid), 0.0)
        profiles = []
        idx = []
        for i in range(state.hkl.shape[0]):
            if not ok[i]:
                continue
            p = self._single_peak(tt_grid, tt[i], size, strain)
            s = p.sum()
            if s > 0:
                p = p / s                              # unit-sum, not unit-area
            profiles.append(p)
            idx.append(i)
        if not profiles:
            return np.zeros_like(tt_grid)
        prof = np.array(profiles)                      # (K, Ngrid), rows sum to 1
        inten = np.where(state.intensities[idx] > 0, state.intensities[idx], 1.0)
        for _ in range(n_iter):
            calc = np.maximum(inten @ prof, 1e-12)
            inten = inten * (prof @ (obs / calc))
        state.intensities[idx] = inten
        return inten @ prof

    # ------------------------------------------------------------------ params
    def parameters(self):
        params = list(self.background.parameters())
        params.append(("zero", self.zero))
        if self.displacement is not None:
            params.append(("displacement", self.displacement))
        # Empirical profile widths are refinable only in pseudo-Voigt mode; the
        # FPA description is "fundamental" and is not fitted (spec 1.4). These
        # default to fixed, so they only move when a plan or calibration frees
        # them (see refine/calibration.py).
        if self.instrument.profile_mode == "pseudovoigt":
            c = self.instrument.caglioti
            for name in ("u", "v", "w", "x", "y", "ig"):
                params.append((f"instrument.caglioti.{name}", getattr(c, name)))
        for p, state in enumerate(self._states):
            ph = state.phase
            pre = f"phase.{p}"
            params.append((f"{pre}.scale", ph.scale))
            params.extend(_cell_parameters(ph.structure.cell, f"{pre}.cell"))
            if ph.size_nm is not None:
                params.append((f"{pre}.size_nm", ph.size_nm))
            if ph.strain is not None:
                params.append((f"{pre}.strain", ph.strain))
            if ph.preferred_orientation is not None:
                params.extend(ph.preferred_orientation.parameters(f"{pre}.po"))
            if getattr(ph, "diffuse", None) is not None:
                params.extend(ph.diffuse.parameters(f"{pre}.diffuse"))
            if self.mode == "rietveld":
                for j, atom in enumerate(ph.structure.atoms):
                    ap = f"{pre}.atom.{j}"
                    # Anisotropic ADP supersedes B_iso (never expose both).
                    if atom.u_aniso is not None:
                        for nm, pp in zip(
                            ("u11", "u22", "u33", "u12", "u13", "u23"), atom.u_aniso,
                            strict=True,
                        ):
                            params.append((f"{ap}.uaniso.{nm}", pp))
                    else:
                        params.append((f"{ap}.biso", atom.b_iso))
                    params.append((f"{ap}.x", atom.x))
                    params.append((f"{ap}.y", atom.y))
                    params.append((f"{ap}.z", atom.z))
                    params.append((f"{ap}.occ", atom.occupancy))
            if self.mode == "pawley":
                for i, ip in enumerate(state.intensity_params):
                    params.append((f"{pre}.I.{i}", ip))
        return params


def _cell_parameters(cell, prefix: str):
    for name in ("a", "b", "c", "alpha", "beta", "gamma"):
        yield f"{prefix}.{name}", getattr(cell, name)
