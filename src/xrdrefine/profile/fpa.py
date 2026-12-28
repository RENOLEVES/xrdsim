"""Fundamental-parameters instrument profile (M4).

Builds a peak's profile by convolving, on a fine local 2theta grid:

    emission spectrum  (x)  axial divergence  (x)  receiving slit / PSD window
    (x)  flat-specimen (optional)  (x)  specimen transparency (optional)
    (x)  sample size (Lorentzian) + strain (Gaussian)

The instrument part (everything except the structure-dependent sample
broadening) is cached per 2theta because it does not change during refinement.

Physics status (see docs/VALIDATION.md):
* Emission spectra -- Cu uses the Hoelzer et al. (1997) four-line Ka set; other
  anodes use a Ka1/Ka2 doublet from tabulated wavelengths with an approximate
  natural linewidth.
* Axial divergence -- a physical Finger-Cox-Jephcoat model: each axial ray tilt
  psi shifts 2theta by -cot(2theta) psi^2 / 2, so the asymmetry vanishes at 90
  deg and reverses beyond it; psi is distributed as the convolution of the two
  Soller apertures.
* Receiving slit / PSD window -- a top-hat.
* Flat-specimen and transparency -- simplified, documented approximations, only
  applied when their geometry parameters are supplied.

References (docs/THEORY.md): Cheary & Coelho (1992); Cheary, Coelho & Cline
(2004); Finger, Cox & Jephcoat (1994); Hoelzer et al. (1997).
"""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from . import convolution as conv
from . import pseudovoigt as pv

_HC_EV_A = 12398.419843320026
_RAD2DEG = 180.0 / math.pi

# Ka1, Ka2, Kbeta wavelengths (Angstrom) and an approximate natural Ka1 linewidth
# (eV FWHM) per anode. Cu is overridden by the explicit Hoelzer set below.
_ANODES = {
    "Cr": {"Ka1": 2.289760, "Ka2": 2.293663, "Kb": 2.084920, "width_ev": 2.1},
    "Fe": {"Ka1": 1.936042, "Ka2": 1.939980, "Kb": 1.756620, "width_ev": 2.5},
    "Co": {"Ka1": 1.788996, "Ka2": 1.792835, "Kb": 1.620826, "width_ev": 2.5},
    "Cu": {"Ka1": 1.540598, "Ka2": 1.544426, "Kb": 1.392250, "width_ev": 2.5},
    "Mo": {"Ka1": 0.709319, "Ka2": 0.713609, "Kb": 0.632305, "width_ev": 6.5},
    "Ag": {"Ka1": 0.559421, "Ka2": 0.563813, "Kb": 0.497069, "width_ev": 10.0},
}

# Hoelzer et al. (1997) Cu Ka: (energy eV, FWHM eV, relative intensity).
_HOELZER_CU = [
    (8047.8372, 2.285, 0.957),
    (8045.3672, 3.358, 0.090),
    (8027.9935, 2.666, 0.334),
    (8026.5041, 3.571, 0.111),
]


def emission_lines(anode: str, *, include_kbeta: bool = False) -> list[tuple[float, float, float]]:
    """Emission lines as ``(wavelength_A, relative_intensity, fwhm_eV)``.

    Intensities are normalised to sum to 1 over the returned lines.
    """
    if anode not in _ANODES:
        raise ValueError(f"unknown anode {anode!r}; known: {sorted(_ANODES)}")
    info = _ANODES[anode]
    lines: list[tuple[float, float, float]] = []
    if anode == "Cu":
        for e_ev, w_ev, inten in _HOELZER_CU:
            lines.append((_HC_EV_A / e_ev, inten, w_ev))
    else:
        w = info["width_ev"]
        lines.append((info["Ka1"], 1.0, w))
        lines.append((info["Ka2"], 0.5, w))  # 2:1 degeneracy ratio
    if include_kbeta:
        lines.append((info["Kb"], 0.15, info["width_ev"]))
    total = sum(i for _, i, _ in lines)
    return [(wl, i / total, w) for wl, i, w in lines]


def primary_wavelength(anode: str) -> float:
    """The Ka1 wavelength (Angstrom) of an anode."""
    return _ANODES[anode]["Ka1"]


# --------------------------------------------------------------------------- #
# Component kernels on a relative 2theta grid (centred at 0)
# --------------------------------------------------------------------------- #
def emission_kernel(
    grid_deg: np.ndarray, two_theta0_deg: float, anode: str, *, include_kbeta: bool = False
) -> np.ndarray:
    """Emission profile vs 2theta relative to the Ka1 peak position.

    The doublet splitting grows with tan(theta): each line lambda_i diffracts at
    its own Bragg angle for the reflection's d-spacing (set by Ka1 at 2theta0).
    """
    lines = emission_lines(anode, include_kbeta=include_kbeta)
    lambda1 = lines[0][0]
    theta0 = math.radians(two_theta0_deg / 2.0)
    d = lambda1 / (2.0 * math.sin(theta0))
    k = np.zeros_like(grid_deg)
    two_theta_ref = None
    for wl, inten, w_ev in lines:
        s = wl / (2.0 * d)
        if abs(s) >= 1.0:
            continue
        tt_i = 2.0 * math.degrees(math.asin(s))
        if two_theta_ref is None:
            two_theta_ref = tt_i  # Ka1 reference
        theta_i = math.radians(tt_i / 2.0)
        d_i = d  # same d; wavelength sets the angle
        # Lorentzian width: dlambda = lambda^2/hc * dE; d(2theta)/dlambda = (180/pi)/(d cos theta)
        dlambda = wl * wl / _HC_EV_A * w_ev
        fwhm_2th = _RAD2DEG * dlambda / (d_i * math.cos(theta_i))
        k += inten * pv.lorentzian(grid_deg, tt_i - two_theta_ref, max(fwhm_2th, 1e-6))
    return conv.normalize_area(k, grid_deg[1] - grid_deg[0])


def axial_divergence_kernel(
    grid_deg: np.ndarray, two_theta0_deg: float, soller1_deg: float, soller2_deg: float
) -> np.ndarray:
    """Finger-Cox-Jephcoat axial-divergence kernel from the two Soller apertures.

    A ray with axial tilt psi shifts 2theta by -cot(2theta) psi^2/2; psi is drawn
    from the convolution of the two Soller half-apertures (uniform distributions).
    """
    step = grid_deg[1] - grid_deg[0]
    cot = _cotangent(math.radians(two_theta0_deg))
    a = math.radians(soller1_deg) / 2.0
    b = math.radians(soller2_deg) / 2.0
    if cot == 0.0 or (a == 0.0 and b == 0.0):
        return _delta_kernel(grid_deg)
    psi_max = a + b
    psi = np.linspace(-psi_max, psi_max, 4001)
    weight = _trapezoid_pdf(psi, a, b)
    delta_deg = -_RAD2DEG * cot * psi**2 / 2.0
    edges = np.concatenate([grid_deg - step / 2.0, grid_deg[-1:] + step / 2.0])
    hist, _ = np.histogram(delta_deg, bins=edges, weights=weight)
    if hist.sum() <= 0:
        return _delta_kernel(grid_deg)
    return conv.normalize_area(hist.astype(float), step)


def box_kernel(grid_deg: np.ndarray, width_deg: float) -> np.ndarray:
    """Area-normalised top-hat of full width ``width_deg`` (receiving slit / PSD)."""
    if width_deg <= 0:
        return _delta_kernel(grid_deg)
    k = (np.abs(grid_deg) <= width_deg / 2.0).astype(float)
    return conv.normalize_area(k, grid_deg[1] - grid_deg[0])


def source_kernel(grid_deg: np.ndarray, source_width_deg: float) -> np.ndarray:
    """Equatorial X-ray source (focal-line) image: a top-hat of its projected
    angular width ``focus_width_mm / goniometer_radius_mm`` (radians -> deg).

    The finite width of the tube focal line, imaged through the receiving optics,
    is a symmetric instrumental broadening independent of 2theta -- a standard
    fundamental-parameters component (Cheary & Coelho 1992) that was previously
    omitted, leaving xrdrefine's peaks unrealistically sharp.
    """
    return box_kernel(grid_deg, source_width_deg)


def transparency_kernel(
    grid_deg: np.ndarray, two_theta0_deg: float, mu_r: float
) -> np.ndarray:
    """Specimen-transparency aberration for a thick, flat, absorbing specimen.

    The beam penetrates the specimen, so diffraction from below the surface
    appears at slightly *lower* 2theta: an exponential tail toward low angle with
    characteristic width ``w = (180/pi) sin(2theta) / (2 mu R)`` in degrees, where
    ``mu_r = mu * R`` (linear absorption coefficient x goniometer radius,
    dimensionless). Negligible for strong absorbers, important for low-mu
    (organic, light-element) specimens. Cheary, Coelho & Cline (2004).
    """
    step = grid_deg[1] - grid_deg[0]
    if mu_r <= 0.0:
        return _delta_kernel(grid_deg)
    w = _RAD2DEG * math.sin(math.radians(two_theta0_deg)) / (2.0 * mu_r)
    if w < step:
        return _delta_kernel(grid_deg)
    # tail toward low angle; clip the exponent (grid<=0 side only) to avoid overflow
    expo = np.clip(grid_deg / w, -700.0, 0.0)
    k = np.where(grid_deg <= 0.0, np.exp(expo), 0.0)
    if k.sum() <= 0:
        return _delta_kernel(grid_deg)
    return conv.normalize_area(k, step)


def flat_specimen_kernel(
    grid_deg: np.ndarray, two_theta0_deg: float, divergence_slit_deg: float
) -> np.ndarray:
    """Simplified flat-specimen aberration: a one-sided low-angle tail.

    Magnitude ~ beta^2 cot(theta)/2 (beta = equatorial divergence); directed to
    low angle below 90 deg. Approximate (documented in VALIDATION.md).
    """
    step = grid_deg[1] - grid_deg[0]
    theta = math.radians(two_theta0_deg / 2.0)
    cot_theta = _cotangent(theta)
    beta = math.radians(divergence_slit_deg)
    width = _RAD2DEG * beta * beta * cot_theta / 2.0
    if abs(width) < step:
        return _delta_kernel(grid_deg)
    # uniform tail from the peak toward low angle (width<0 side if cot>0)
    lo, hi = (min(0.0, width), max(0.0, width))
    k = ((grid_deg >= lo) & (grid_deg <= hi)).astype(float)
    return conv.normalize_area(k, step)


def _sample_broadens(two_theta0_deg, size_nm, strain, wavelength, step) -> bool:
    """True if size/strain broadening is resolvable (>= one grid step) here."""
    from .sample import size_fwhm_deg, strain_fwhm_deg

    if size_nm and size_fwhm_deg(two_theta0_deg, size_nm, wavelength) >= step:
        return True
    return bool(strain and strain_fwhm_deg(two_theta0_deg, strain) >= step)


def sample_kernel(
    grid_deg: np.ndarray,
    two_theta0_deg: float,
    *,
    size_nm: float | None,
    strain: float | None,
    wavelength: float,
) -> np.ndarray:
    """Sample broadening: size (Lorentzian) convolved with strain (Gaussian)."""
    from .sample import size_fwhm_deg, strain_fwhm_deg

    step = grid_deg[1] - grid_deg[0]
    k = _delta_kernel(grid_deg)
    if size_nm:
        fl = float(size_fwhm_deg(two_theta0_deg, size_nm, wavelength))
        k = conv.convolve(k, pv.lorentzian(grid_deg, 0.0, fl), step)
    if strain:
        fg = float(strain_fwhm_deg(two_theta0_deg, strain))
        k = conv.convolve(k, pv.gaussian(grid_deg, 0.0, fg), step)
    return conv.normalize_area(k, step)


# --------------------------------------------------------------------------- #
# Full peak profile
# --------------------------------------------------------------------------- #
def instrument_kernel(
    two_theta0_deg: float,
    *,
    anode: str,
    soller1_deg: float,
    soller2_deg: float,
    receiving_slit_deg: float,
    divergence_slit_deg: float = 0.0,
    source_width_deg: float = 0.0,
    mu_r: float = 0.0,
    include_kbeta: bool = False,
    half_width_deg: float = 2.5,
    step_deg: float = 0.002,
) -> tuple[np.ndarray, np.ndarray]:
    """Cached emission ⊗ geometry kernel (no sample broadening). Returns (grid, k)."""
    return _instrument_kernel_cached(
        round(two_theta0_deg, 1), anode, round(soller1_deg, 4), round(soller2_deg, 4),
        round(receiving_slit_deg, 4), round(divergence_slit_deg, 4),
        round(source_width_deg, 4), round(mu_r, 2), include_kbeta,
        half_width_deg, step_deg,
    )


@lru_cache(maxsize=4096)
def _instrument_kernel_cached(
    two_theta0_deg, anode, soller1_deg, soller2_deg, receiving_slit_deg,
    divergence_slit_deg, source_width_deg, mu_r, include_kbeta, half_width_deg, step_deg,
):
    grid = conv.uniform_grid(half_width_deg, step_deg)
    step = grid[1] - grid[0]
    k = emission_kernel(grid, two_theta0_deg, anode, include_kbeta=include_kbeta)
    k = conv.convolve(k, axial_divergence_kernel(grid, two_theta0_deg, soller1_deg, soller2_deg),
                      step)
    k = conv.convolve(k, box_kernel(grid, receiving_slit_deg), step)
    if source_width_deg > 0:
        k = conv.convolve(k, source_kernel(grid, source_width_deg), step)
    if mu_r > 0:
        k = conv.convolve(k, transparency_kernel(grid, two_theta0_deg, mu_r), step)
    if divergence_slit_deg > 0:
        k = conv.convolve(k, flat_specimen_kernel(grid, two_theta0_deg, divergence_slit_deg), step)
    return grid, conv.normalize_area(k, step)


def full_kernel(
    two_theta0_deg: float,
    *,
    anode: str,
    soller1_deg: float,
    soller2_deg: float,
    receiving_slit_deg: float,
    divergence_slit_deg: float = 0.0,
    source_width_deg: float = 0.0,
    mu_r: float = 0.0,
    include_kbeta: bool = False,
    size_nm: float | None = None,
    strain: float | None = None,
    wavelength: float | None = None,
    half_width_deg: float = 2.5,
    step_deg: float = 0.002,
) -> tuple[np.ndarray, np.ndarray]:
    """Cached emission ⊗ geometry ⊗ sample kernel. Returns (grid, k).

    Keyed on the 2theta bucket (0.1 deg -- the emission/geometry kernel varies
    only slowly with 2theta, and the peak *position* is placed by interpolation at
    the exact centre, so a 0.1 deg shape bucket is accurate to <0.05% of the peak
    while giving ~10x fewer kernel rebuilds as the cell moves), the instrument
    parameters, and the size/strain values. During refinement, size/strain are
    constant for every stage and Jacobian column except their own, so this is a
    cache hit and the FFT convolutions are not repeated.
    """
    if wavelength is None:
        wavelength = primary_wavelength(anode)
    return _full_kernel_cached(
        round(two_theta0_deg, 1), anode, round(soller1_deg, 4), round(soller2_deg, 4),
        round(receiving_slit_deg, 4), round(divergence_slit_deg, 4),
        round(source_width_deg, 4), round(mu_r, 2), include_kbeta,
        half_width_deg, step_deg, size_nm, strain, wavelength,
    )


@lru_cache(maxsize=8192)
def _full_kernel_cached(
    two_theta0_deg, anode, soller1_deg, soller2_deg, receiving_slit_deg,
    divergence_slit_deg, source_width_deg, mu_r, include_kbeta, half_width_deg, step_deg,
    size_nm, strain, wavelength,
):
    grid, k = _instrument_kernel_cached(
        two_theta0_deg, anode, soller1_deg, soller2_deg, receiving_slit_deg,
        divergence_slit_deg, source_width_deg, mu_r, include_kbeta, half_width_deg, step_deg,
    )
    step = grid[1] - grid[0]
    if _sample_broadens(two_theta0_deg, size_nm, strain, wavelength, step):
        k = conv.convolve(
            k, sample_kernel(grid, two_theta0_deg, size_nm=size_nm, strain=strain,
                             wavelength=wavelength), step,
        )
        k = conv.normalize_area(k, step)
    return grid, k


def fpa_profile(
    two_theta_out,
    two_theta0_deg: float,
    *,
    anode: str,
    soller1_deg: float = 2.5,
    soller2_deg: float = 2.5,
    receiving_slit_deg: float = 0.0,
    divergence_slit_deg: float = 0.0,
    source_width_deg: float = 0.0,
    mu_r: float = 0.0,
    include_kbeta: bool = False,
    size_nm: float | None = None,
    strain: float | None = None,
    wavelength: float | None = None,
    half_width_deg: float = 2.5,
    step_deg: float = 0.002,
) -> np.ndarray:
    """Area-normalised FPA profile for a reflection at ``two_theta0_deg``.

    Evaluated on the ``two_theta_out`` grid (absolute deg 2theta). The returned
    profile integrates to 1 on that grid.
    """
    if wavelength is None:
        wavelength = primary_wavelength(anode)
    # The full (instrument + sample) kernel depends only on the 2theta bucket,
    # size, strain and instrument -- all constant across the base residual and
    # every Jacobian column except size/strain -- so it is cached and reused
    # rather than reconvolved on every peak of every evaluation.
    grid, k = full_kernel(
        two_theta0_deg, anode=anode, soller1_deg=soller1_deg, soller2_deg=soller2_deg,
        receiving_slit_deg=receiving_slit_deg, divergence_slit_deg=divergence_slit_deg,
        source_width_deg=source_width_deg, mu_r=mu_r, include_kbeta=include_kbeta,
        size_nm=size_nm, strain=strain, wavelength=wavelength,
        half_width_deg=half_width_deg, step_deg=step_deg,
    )
    out = np.asarray(two_theta_out, dtype=float)
    return np.interp(out - two_theta0_deg, grid, k, left=0.0, right=0.0)


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _cotangent(angle_rad: float) -> float:
    s = math.sin(angle_rad)
    if abs(s) < 1e-12:
        return 0.0
    return math.cos(angle_rad) / s


def _delta_kernel(grid_deg: np.ndarray) -> np.ndarray:
    k = np.zeros_like(grid_deg)
    k[k.size // 2] = 1.0 / (grid_deg[1] - grid_deg[0])
    return k


def _trapezoid_pdf(psi: np.ndarray, a: float, b: float) -> np.ndarray:
    """PDF of the sum of two uniform variables on [-a,a] and [-b,b]."""
    hi, lo = max(a, b), min(a, b)
    p = np.zeros_like(psi)
    ax = np.abs(psi)
    if lo == 0.0:
        p[ax <= hi] = 1.0
        return p
    flat = ax <= (hi - lo)
    ramp = (ax > (hi - lo)) & (ax <= (hi + lo))
    p[flat] = 1.0
    p[ramp] = (hi + lo - ax[ramp]) / (2.0 * lo)
    return p
