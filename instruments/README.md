# Instrument presets

YAML presets for `xrdrefine.Instrument.from_yaml(...)`. Each file describes a
real diffractometer's fundamental-parameters geometry (radius, slits, Sollers,
source, detector) so the instrument profile is *computed*, not fitted.

Schema and loader land in **M4**; `draft_bruker_d8_lynxeye.yaml` here is a
provisional sketch of the intended fields and is **not yet loadable**.

Planned presets: `bruker_d8_lynxeye.yaml`, `panalytical_empyrean_pixcel.yaml`.
An instrument can also be *calibrated* by refining a standard (LaB₆ SRM 660,
Si SRM 640) with the structure fixed and saving the refined parameters (M7).
