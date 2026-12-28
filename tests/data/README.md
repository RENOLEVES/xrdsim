# Test data provenance

Only **small, freely redistributable** files belong here. Every file must be
listed below with its source and licence. Large or non-redistributable data
(e.g. most of the Profex/BGMN `.str` database) must **not** be committed; point
tests at synthetic data generated from known models instead
(simulate -> add Poisson noise -> refine -> recover parameters).

| File | Description | Source | Licence |
|------|-------------|--------|---------|
| `nacl.cif` | NaCl, Fm-3m, a=5.64056 Å | hand-written from textbook crystallography (rock-salt structure) | public-domain facts |
| `si.cif` | Silicon, Fd-3m (origin 1), a=5.43102 Å | hand-written (diamond structure; NIST SRM 640 lattice) | public-domain facts |
| `caf2.cif` | Fluorite CaF₂, Fm-3m, a=5.46305 Å | hand-written from textbook crystallography | public-domain facts |
| `quartz.cif` | α-quartz SiO₂, P3₁21, a=4.9134 c=5.4052 Å | hand-written from standard α-quartz structure | public-domain facts |

These are minimal cells (lattice + space group + asymmetric-unit atoms) typed
from well-known published structures — no third-party CIF file was copied.
They drive the M1 structure-factor / d-spacing / multiplicity tests.

### BGMN `.str` fixtures (M2)

| File | Exercises | Source | Licence |
|------|-----------|--------|---------|
| `quartz.str` | nm units, refinable lattice with bounds, B1/k1/k2, GOAL, isotropic TDS | authored from the documented format | own work |
| `corundum.str` | `UNIT=ANGSTROEM`, `Formula`, `HermannMauguin` with `:H` setting, refinable coord | authored | own work |
| `plagioclase_mixed.str` | mixed occupancy `E=(…,…)`, named param `p`, `GEWICHT=SPHARn` (warn), `TDS=ANISO` (warn), triclinic | authored | own work |

These `.str` files are **authored by us from the BGMN format documented in
`docs/STR_FORMAT.md`** — the copyrighted BGMN manual and its examples were read
for the format spec but **not copied**. Small, freely redistributable real
`.str` files (e.g. from the Profex database, respecting their licences) can be
added later to broaden the round-trip corpus toward the spec's "≥10 files".

## Planned acquisitions

- A handful of small, redistributable BGMN `.str` examples for the M2
  round-trip parser tests (from the Profex structure database / BGMN
  distribution, respecting their licences).
- LaB6 (NIST SRM 660) and Si (SRM 640) patterns for M8 instrument/lattice
  validation, or synthetic equivalents if redistribution is restricted.
