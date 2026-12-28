"""xrdrefine: fundamental-parameters Rietveld refinement of powder XRD.

Public, scriptable API (see docs and XRD_REFINEMENT_PROJECT.md spec 1.6)::

    import xrdrefine as xr

    pattern = xr.read_pattern("sample.xy")
    phases  = [xr.Phase.from_cif("quartz.cif"),
               xr.Phase.from_str("calcite.str")]
    inst    = xr.Instrument.bragg_brentano(anode="Cu", radius_mm=240,
                                           divergence_slit_deg=0.5)
    ref     = xr.Refinement(pattern, phases, inst)
    result  = ref.run(plan="auto")
    print(result.summary())
    result.plot("fit.png")
    result.save("out/")

Internal units are **Angstrom**, **degrees 2theta**, and **B in A^2**.
Conversions (e.g. BGMN .str nm -> Angstrom) happen only at the I/O boundary.

This is a milestone-0 scaffold: the public names below are the agreed API
surface. Bodies raise :class:`NotImplementedError` until their milestone lands.
"""

from __future__ import annotations

from importlib import metadata as _metadata

from .crystal.structure import Phase, Structure
from .io.patterns import read_pattern
from .model.corrections import MarchDollase, SphericalHarmonics
from .model.diffuse import DiffuseScattering
from .model.instrument import Instrument
from .refine.parameters import Parameter
from .refine.refinement import Refinement
from .refine.report import FitReport, RefinementResult

try:
    __version__ = _metadata.version("xrdrefine")
except _metadata.PackageNotFoundError:  # running from a source tree without install
    __version__ = "0.0.0"

__all__ = [
    "__version__",
    "read_pattern",
    "Phase",
    "Structure",
    "Instrument",
    "Refinement",
    "RefinementResult",
    "FitReport",
    "Parameter",
    "MarchDollase",
    "SphericalHarmonics",
    "DiffuseScattering",
]
