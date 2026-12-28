# Extra phases for the multi-phase benchmark

These CIFs are used by `examples/multiphase_benchmark.py` to build patterns with
more phases than the small test set in `tests/data/` provides. They are cached
from the **Crystallography Open Database** (COD, <https://www.crystallography.net/>),
whose data are released into the **public domain** by the contributors.

| File | COD ID | Phase | Formula | Space group |
|------|--------|-------|---------|-------------|
| `1000032.cif` | 1000032 | Corundum | Al₂O₃ | R -3 c (H) |
| `9000095.cif` | 9000095 | Calcite  | CaCO₃ | R -3 c (H) |
| `1000053.cif` | 1000053 | Periclase | MgO | F m -3 m |

The remaining benchmark phases (quartz, fluorite, halite, silicon, muscovite,
biotite) come from `tests/data/`.
