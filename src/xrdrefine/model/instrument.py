"""Instrument description: geometry, radiation, and profile mode (M4).

An :class:`Instrument` carries the fundamental-parameters (FPA) description of a
diffractometer -- anode, Soller slits, detector window -- from which the
instrument profile is *computed by convolution* (see
:mod:`xrdrefine.profile.fpa`). A TCH pseudo-Voigt (Caglioti U/V/W + X/Y) fallback
is also provided. :meth:`Instrument.peak_profile` dispatches on ``profile_mode``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import yaml

from ..profile import fpa
from ..profile import pseudovoigt as pv
from ..profile.sample import size_fwhm_deg, strain_fwhm_deg
from ..refine.parameters import Parameter

ProfileMode = Literal["fpa", "pseudovoigt"]


@dataclass(slots=True)
class Geometry:
    """Bragg-Brentano / capillary geometry for the FPA engine."""

    kind: str = "bragg_brentano"
    goniometer_radius_mm: float = 240.0
    divergence_slit_deg: float = 0.0
    soller_primary_deg: float = 2.5
    soller_secondary_deg: float = 2.5
    detector: str = "point"
    # Effective equatorial detector acceptance that *broadens* each peak (a small
    # receiving slit, or a PSD channel). NOT the full PSD window, which is the
    # total opening and does not broaden individual peaks.
    receiving_slit_deg: float = 0.05
    psd_window_deg: float = 0.0  # total PSD opening (metadata; not a broadening)
    monochromator_two_theta_deg: float | None = None
    sample_length_mm: float | None = None
    capillary_diameter_mm: float | None = None
    # X-ray source (focal-line) width in mm; projected to deg via the radius.
    source_width_mm: float = 0.0
    # Specimen linear absorption coefficient (1/cm) for the transparency
    # aberration; 0 disables it (fine for strong absorbers).
    absorption_1_cm: float = 0.0


@dataclass(slots=True)
class Caglioti:
    """TCH pseudo-Voigt width parameters (used when profile_mode='pseudovoigt')."""

    u: Parameter = field(default_factory=lambda: Parameter(value=0.0))
    v: Parameter = field(default_factory=lambda: Parameter(value=0.0))
    w: Parameter = field(default_factory=lambda: Parameter(value=0.01, lower=0.0))
    x: Parameter = field(default_factory=lambda: Parameter(value=0.0, lower=0.0))
    y: Parameter = field(default_factory=lambda: Parameter(value=0.0, lower=0.0))
    ig: Parameter = field(default_factory=lambda: Parameter(value=0.0, lower=0.0))


@dataclass(slots=True)
class Instrument:
    """Diffractometer model used to build the instrument profile."""

    anode: str = "Cu"
    profile_mode: ProfileMode = "fpa"
    geometry: Geometry = field(default_factory=Geometry)
    caglioti: Caglioti = field(default_factory=Caglioti)
    include_kbeta: bool = False
    zero_shift_deg: float = 0.0
    wavelength_override: float | None = None

    # ------------------------------------------------------------------ #
    @property
    def wavelength(self) -> float:
        """Primary (Ka1) wavelength in Angstrom."""
        return self.wavelength_override or fpa.primary_wavelength(self.anode)

    # ------------------------------------------------------------------ factories
    @classmethod
    def bragg_brentano(
        cls,
        *,
        anode: str = "Cu",
        radius_mm: float = 240.0,
        divergence_slit_deg: float = 0.5,
        soller_primary_deg: float = 2.5,
        soller_secondary_deg: float = 2.5,
        detector: str = "psd_1d",
        psd_window_deg: float = 2.9,
        receiving_slit_deg: float = 0.05,
        monochromator_two_theta_deg: float | None = None,
        sample_length_mm: float | None = None,
        source_width_mm: float = 0.0,
        absorption_1_cm: float = 0.0,
        profile_mode: ProfileMode = "fpa",
        include_kbeta: bool = False,
    ) -> Instrument:
        """Lab Bragg-Brentano flat-plate preset with an FPA description (M4)."""
        if anode not in fpa._ANODES:
            raise ValueError(f"unknown anode {anode!r}; known: {sorted(fpa._ANODES)}")
        geom = Geometry(
            kind="bragg_brentano",
            goniometer_radius_mm=radius_mm,
            divergence_slit_deg=divergence_slit_deg,
            soller_primary_deg=soller_primary_deg,
            soller_secondary_deg=soller_secondary_deg,
            detector=detector,
            receiving_slit_deg=receiving_slit_deg,
            psd_window_deg=psd_window_deg if detector.startswith("psd") else 0.0,
            monochromator_two_theta_deg=monochromator_two_theta_deg,
            sample_length_mm=sample_length_mm,
            source_width_mm=source_width_mm,
            absorption_1_cm=absorption_1_cm,
        )
        return cls(anode=anode, profile_mode=profile_mode, geometry=geom,
                   include_kbeta=include_kbeta)

    @classmethod
    def debye_scherrer(
        cls, *, anode: str = "Cu", wavelength: float | None = None,
        capillary_diameter_mm: float | None = None, profile_mode: ProfileMode = "fpa",
        soller_primary_deg: float = 2.5, soller_secondary_deg: float = 2.5,
    ) -> Instrument:
        """Capillary / constant-wavelength transmission preset (M4)."""
        geom = Geometry(
            kind="debye_scherrer", soller_primary_deg=soller_primary_deg,
            soller_secondary_deg=soller_secondary_deg,
            capillary_diameter_mm=capillary_diameter_mm, detector="point",
        )
        return cls(anode=anode, profile_mode=profile_mode, geometry=geom,
                   wavelength_override=wavelength)

    @classmethod
    def from_yaml(cls, path: str | os.PathLike[str]) -> Instrument:
        """Load an instrument preset from a YAML file (``instruments/*.yaml``)."""
        with open(path, encoding="utf-8") as fh:
            data = yaml.safe_load(fh)
        geom_data = data.get("geometry", {})
        src = data.get("source", {})
        det = data.get("detector", {})
        geom = Geometry(
            kind=geom_data.get("kind", "bragg_brentano"),
            goniometer_radius_mm=geom_data.get("goniometer_radius_mm", 240.0),
            divergence_slit_deg=geom_data.get("divergence_slit_deg", 0.0),
            soller_primary_deg=geom_data.get("soller_primary_deg", 2.5),
            soller_secondary_deg=geom_data.get("soller_secondary_deg", 2.5),
            detector=det.get("kind", "point"),
            receiving_slit_deg=det.get("receiving_slit_deg", 0.05),
            psd_window_deg=det.get("psd_window_deg", 0.0),
            monochromator_two_theta_deg=src.get("monochromator_two_theta_deg"),
            sample_length_mm=geom_data.get("sample_length_mm"),
            source_width_mm=src.get("source_width_mm", 0.0) or 0.0,
            absorption_1_cm=data.get("specimen", {}).get("absorption_1_cm", 0.0) or 0.0,
        )
        cag = data.get("caglioti", {})
        caglioti = Caglioti(
            u=Parameter(value=cag.get("u", 0.0)),
            v=Parameter(value=cag.get("v", 0.0)),
            w=Parameter(value=cag.get("w", 0.01), lower=0.0),
            x=Parameter(value=cag.get("x", 0.0), lower=0.0),
            y=Parameter(value=cag.get("y", 0.0), lower=0.0),
            ig=Parameter(value=cag.get("ig", 0.0), lower=0.0),
        )
        return cls(
            anode=src.get("anode", "Cu"),
            profile_mode=data.get("profile_mode", "fpa"),
            geometry=geom,
            caglioti=caglioti,
            include_kbeta=src.get("include_kbeta", False),
            zero_shift_deg=data.get("zero_shift_deg", 0.0),
        )

    def to_yaml(self, path: str | os.PathLike[str]) -> None:
        """Write this instrument (e.g. after calibration against LaB6/Si)."""
        g = self.geometry
        data = {
            "name": f"{self.anode}_{g.kind}",
            "profile_mode": self.profile_mode,
            "source": {
                "anode": self.anode,
                "include_kbeta": self.include_kbeta,
                "monochromator_two_theta_deg": g.monochromator_two_theta_deg,
                "source_width_mm": g.source_width_mm,
            },
            "specimen": {"absorption_1_cm": g.absorption_1_cm},
            "geometry": {
                "kind": g.kind,
                "goniometer_radius_mm": g.goniometer_radius_mm,
                "divergence_slit_deg": g.divergence_slit_deg,
                "soller_primary_deg": g.soller_primary_deg,
                "soller_secondary_deg": g.soller_secondary_deg,
                "sample_length_mm": g.sample_length_mm,
            },
            "detector": {
                "kind": g.detector,
                "receiving_slit_deg": g.receiving_slit_deg,
                "psd_window_deg": g.psd_window_deg,
            },
            "zero_shift_deg": self.zero_shift_deg,
        }
        # Persist the empirical profile widths too, so a calibrated instrument
        # (refined Caglioti U/V/W) survives a round trip through YAML.
        c = self.caglioti
        if any(getattr(c, n).value for n in ("u", "v", "x", "y", "ig")) or c.w.value != 0.01:
            data["caglioti"] = {n: float(getattr(c, n).value)
                                for n in ("u", "v", "w", "x", "y", "ig")}
        with open(path, "w", encoding="utf-8") as fh:
            yaml.safe_dump(data, fh, sort_keys=False)

    # ------------------------------------------------------------------ profile
    def peak_profile(
        self,
        two_theta_out,
        two_theta0_deg: float,
        *,
        size_nm: float | None = None,
        strain: float | None = None,
    ) -> np.ndarray:
        """Area-normalised profile for a reflection at ``two_theta0_deg``.

        In FPA mode the Ka1/Ka2 emission doublet and geometry are convolved
        internally. In pseudo-Voigt mode this is a single-wavelength peak; the
        caller places the Ka2 companion (see M5).
        """
        center = two_theta0_deg + self.zero_shift_deg
        if self.profile_mode == "fpa":
            grid, k = self.fpa_kernel(two_theta0_deg, size_nm=size_nm, strain=strain)
            out = np.asarray(two_theta_out, dtype=float)
            return np.interp(out - center, grid, k, left=0.0, right=0.0)
        return self._pseudo_voigt_profile(two_theta_out, center, size_nm, strain)

    def fpa_kernel(self, two_theta0_deg: float, *, size_nm=None, strain=None):
        """The cached FPA peak kernel (grid, k) for one reflection (FPA mode).

        ``grid`` is the shared relative 2theta axis and ``k`` the area-normalised
        emission-geometry-sample kernel; the peak is placed at
        ``two_theta0_deg + zero_shift_deg`` by interpolation. Exposed so the
        forward model can gather kernels and interpolate all peaks in one
        vectorised pass instead of a Python loop.
        """
        g = self.geometry
        source_width_deg = (
            float(np.degrees(g.source_width_mm / g.goniometer_radius_mm))
            if g.source_width_mm and g.goniometer_radius_mm else 0.0
        )
        # mu_r = mu [1/cm] * R [cm]; radius is stored in mm.
        mu_r = g.absorption_1_cm * (g.goniometer_radius_mm / 10.0)
        center = two_theta0_deg + self.zero_shift_deg
        return fpa.full_kernel(
            center, anode=self.anode,
            soller1_deg=g.soller_primary_deg, soller2_deg=g.soller_secondary_deg,
            receiving_slit_deg=g.receiving_slit_deg,
            divergence_slit_deg=g.divergence_slit_deg,
            source_width_deg=source_width_deg, mu_r=mu_r,
            include_kbeta=self.include_kbeta, size_nm=size_nm, strain=strain,
            wavelength=self.wavelength,
        )

    def _pseudo_voigt_profile(self, two_theta_out, center, size_nm, strain):
        c = self.caglioti
        fg = float(pv.gaussian_fwhm(center, c.u.value, c.v.value, c.w.value, c.ig.value))
        fl = float(pv.lorentzian_fwhm(center, c.x.value, c.y.value))
        if strain:
            fg = float(np.hypot(fg, strain_fwhm_deg(center, strain)))  # Gaussian in quadrature
        if size_nm:
            fl = fl + float(size_fwhm_deg(center, size_nm, self.wavelength))  # Lorentzian adds
        f, eta = pv.tch_fwhm_eta(fg, fl)
        return pv.pseudo_voigt(two_theta_out, center, float(f), float(eta))
