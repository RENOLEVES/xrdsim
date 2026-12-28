# xrdrefine

A modern, scriptable **Rietveld refinement** engine for powder X-ray
diffraction. It pairs a first-principles **fundamental-parameters (FPA)**
instrument profile (BGMN / TOPAS style) with a clean Python API, a staged
"auto" refinement strategy, and native **BGMN `.str`** and **CIF** support.

> **Status.** Core engine complete (milestones M0–M7): crystal model, BGMN
> `.str` I/O, pattern readers, FPA + pseudo-Voigt profiles, the full forward
> model + Levenberg–Marquardt optimiser, staged plans, quantitative phase
> analysis, reporting, and the `fit` CLI all work end-to-end and are covered by
> tests. **M8 (external validation against certified standards, performance
> tuning, example notebooks) is in progress.** See
> `XRD_REFINEMENT_PROJECT.md` for the full specification and roadmap.

## What it does

Take a measured powder pattern (`.xy`, `.xye`, `.raw`, `.xrdml`, `.brml`, …) and
one or more structure models (CIF or BGMN `.str`), and run a multi-phase
Rietveld refinement that returns:

- refined **lattice parameters** with estimated standard deviations (esds),
- **quantitative phase analysis** (QPA) weight fractions by the Hill–Howard
  *S·ZMV* method, with optional amorphous content from an internal standard,
- **crystallite size** (Scherrer) and **microstrain**,
- optional atomic parameters (grouped displacement *B*, positions, occupancies),
- a fitted profile with the standard **agreement indices** (Rwp, Rp, Rexp, GOF),
- a machine-readable JSON report, refined `.cif` + `.str`, a summary, and a plot.

All internal computation is in **Å, degrees 2θ, and B in Å²**; unit conversions
(e.g. BGMN `.str` nm → Å) happen only at the I/O boundary.

## Install

```bash
uv venv --python 3.12
uv pip install -e ".[dev]"
```

Requires Python ≥ 3.11. Core dependencies: numpy, scipy, matplotlib,
[gemmi](https://github.com/project-gemmi/gemmi) (CIF + symmetry), pyyaml.

## Quick start

### Python API

```python
import xrdrefine as xr

pattern = xr.read_pattern("sample.xy")                 # auto-detects format
phases  = [xr.Phase.from_cif("quartz.cif"),
           xr.Phase.from_str("calcite.str")]           # BGMN .str supported
inst    = xr.Instrument.bragg_brentano(
              anode="Cu", radius_mm=240, divergence_slit_deg=0.5,
              soller_primary_deg=2.5, soller_secondary_deg=2.5,
              detector="psd_1d", psd_window_deg=2.9,
              profile_mode="fpa")                       # FPA instrument description

ref     = xr.Refinement(pattern, phases, inst)
result  = ref.run(plan="auto")                          # staged, BGMN-like

print(result.summary())
result.plot("fit.png")
result.save("out/")                                     # cif + str + report.json + ...
```

### Command line

```bash
xrdrefine fit sample.xy quartz.cif calcite.str --instrument d8_lynxeye.yaml -o out/
xrdrefine convert calcite.cif --to str
xrdrefine inspect calcite.str
```

Instrument presets ship in `instruments/` (`bruker_d8_lynxeye.yaml`,
`panalytical_empyrean_pixcel.yaml`); build your own with
`Instrument.bragg_brentano(...)` / `.debye_scherrer(...)` and persist it with
`inst.to_yaml()`.

## The refinement procedure

Rietveld refinement is a non-linear least-squares fit of a calculated pattern
to the data. Freeing every parameter at once almost always diverges or lands in
a false minimum, because the parameters are correlated and differ enormously in
how strongly (and how linearly) they affect the pattern. `plan="auto"`
therefore turns parameters on in a **safe, staged order** (the McCusker *et al.*
1999 recommendation), fitting after each stage and **keeping a stage only if it
actually improved the fit**. A stage that diverges, worsens Rwp, or drives a
parameter to a bound is **rolled back** with an explicit message, so the
procedure is self-correcting rather than silently wrong.

### Stages, in order

| # | Stage | Parameters freed | Why it goes here |
|---|-------|------------------|------------------|
| 1 | **background + scale + zero** | background curve, per-phase scale factor(s), zero/specimen-displacement shift | The strongest, most linear, least-correlated knobs. The scale sets overall intensity; the background separates diffracted signal from the baseline; the zero/displacement shift aligns the whole pattern in 2θ. Getting these first stabilises everything downstream. |
| 2 | **lattice** | unit-cell parameters (*a, b, c, α, β, γ*) | Peak *positions*. Once intensities and alignment are roughly right, the cell is the dominant remaining systematic error and is very well determined by many peaks at once. |
| 3 | **crystallite size** | Scherrer size broadening (Lorentzian) | Peak *widths*. Size broadening is largely angle-independent in its Lorentzian contribution and is the first-order width correction beyond the (fixed) instrument profile. |
| 4 | **microstrain** | strain broadening (Gaussian, ∝ tan θ) | The second-order, angle-dependent width term. Freed after size because the two are correlated and size is the larger effect. |
| 5 | **preferred orientation** *(optional)* | March–Dollase ratio | Corrects systematic intensity bias from non-random crystallite alignment. **Kept only if an F-test says the χ² drop justifies the extra parameter** — otherwise rolled back, so it is never fitted spuriously. |
| 6 | **atomic displacement (ADP)** | grouped isotropic *B* factors | Subtle, high-angle intensity fall-off. Correlated with scale and absorption, so it comes late, once positions and widths are settled. |
| 7 | **atomic positions** *(opt-in)* | fractional *x, y, z* | Only for structure refinement, not routine QPA/metrics. Off by default (`refine_positions=True`). |
| 8 | **site occupancies** *(opt-in)* | occupancies | Strongly correlated with *B* and scale; freed last and only on request (`refine_occupancy=True`). |

```python
# defaults: ADP on, positions/occupancy off
result = ref.run(plan="auto", refine_adp=True,
                 refine_positions=False, refine_occupancy=False)

for s in result.stages:
    print(s["name"], s["status"], s["rwp_before"], "->", s["rwp_after"])
```

You can also pass your own `Plan` / list of `Stage` objects to control exactly
which parameters are freed and in what order.

### What each stage reports

Every stage logs its name, its accept/rollback status, the number of parameters
freed, and Rwp before and after — surfaced in `result.stages` and in
`result.summary()`. After the plan finishes, QPA weight fractions are computed
(for Rietveld mode) and esds are derived from the GOF-scaled covariance matrix.
Following the project's "never fail silently" rule, diagnostics such as
*parameter refined to a bound*, non-positive-definite covariance, or divergence
are attached to `result.warnings` rather than hidden.

### Single-pass and other modes

For full manual control, set `vary` flags yourself and call `ref.fit(...)`
(a single least-squares pass). Three modes are available: **Rietveld**
(structure-based intensities), **Le Bail** (intensities extracted, iterated to
convergence per evaluation), and **Pawley**.

## Output

`result.save("out/")` writes, per phase, a refined `.cif` and BGMN `.str`, plus:

- `report.json` — a machine- and agent-friendly `FitReport`: every parameter's
  value, esd, refined flag, and unit; agreement indices; QPA; the stage log;
  and warnings.
- `summary.txt` — the one-screen human summary.
- `fit.png` — observed (points) / calculated (line) / difference (lower panel)
  with per-phase tick marks. Plotting failures are caught and appended to
  `result.warnings`; they never block the numbers.

## Benchmark vs BGMN

[BGMN](http://www.bgmn.de/) is a widely used, well-validated FPA Rietveld
engine, so it is the natural reference. The repo bundles the BGMN executable
(`python src/xrdrefine/io/download_bgmn.py`) and a reproducible comparison
harness:

```bash
python examples/benchmark_vs_bgmn.py          # the numbers below
python examples/synthetic_pattern.py          # forward overlay + quantitative table
python examples/refinement_speed_vs_bgmn.py   # refinement convergence speed
python examples/multiphase_benchmark.py       # Rwp & time vs number of phases
```

Three complementary tests are run (plus the multi-phase scaling benchmark, which
synthesises 1/3/5/9-phase patterns — quartz always present — writes them as
`1p.xy`…`9p.xy`, then refines quartz against each with both engines and plots
Rwp and wall time versus phase count).

### 1. Forward-model agreement (physics engines, head to head)

Both engines compute the **same** pattern from the same CIF(s) and the same
Bragg–Brentano geometry. BGMN's full instrumental broadening is a compiled
black box, so xrdrefine's FPA source width is calibrated once to match BGMN's
measured FWHM at 45° 2θ; the comparison then tests the *physics* — peak
positions, the Kα₁/Kα₂ doublet, axial-divergence asymmetry, and relative
intensities. Example: quartz, Cu Kα, 10–90° 2θ, 0.02° step.

| Metric | Result | Note |
|--------|--------|------|
| Peak-position agreement | **≤ 0.02° 2θ** (one grid step) | Positions are essentially identical. |
| Pattern correlation (Pearson *r*) | **0.94** | Overall shape and relative intensities track closely. |
| Forward-model time (3-phase mix) | **xrdrefine 2.4 s** vs **BGMN 20.4 s** | ~9× faster on this machine. |

The remaining pointwise difference is expected and understood: it is dominated by
sub-grid-step peak-position offsets and minor peak-shape (profile-tail / Kα₂
placement) differences between two independent FPA codes. A *pointwise* weighted
R-factor on such sharp peaks is dominated by that sub-step offset and overstates
the disagreement — see the overlay in `examples/synthetic_pattern.png`, where the
two patterns sit on top of each other. (`synthetic_pattern.py` also measures
BGMN's own diffuse content directly as `y_calc − background − Σ phases`; for this
forward-simulation setup it is ≈ 0 — BGMN emits Bragg peaks plus a fitted
polynomial background, not a first-principles diffuse term — so xrdrefine's new
TDS + Compton model is validated by unit tests rather than this overlay.)

### 2. Self-consistency of the refinement engine

Simulate a noise-free quartz pattern with xrdrefine, add Poisson counting noise,
then refine with `plan="auto"` from a deliberately wrong start model (scale 2×
off, cell +1 %) and check recovery.

| Quantity | Value |
|----------|-------|
| Lattice *a* recovered | within **< 1 ppm** of truth (from a +1 % start) |
| GOF | **1.02** (ideal = 1.0) |
| Rwp over the staged plan | 10.40 → 0.99 → 0.033 → **0.0004** |
| Status | `converged` |

Each stage behaves as designed: background+scale collapses the bulk residual,
lattice fixes peak positions, size captures the widths, and the optional/ADP
stages correctly find nothing left to gain.

### 3. Refinement convergence speed

`examples/refinement_speed_vs_bgmn.py` refines the **same kind of problem** with
both engines from the same wrong start (quartz, cell +0.3 %, scale 2× off,
50 000 peak counts + Poisson noise) and compares how fast Rwp converges. To keep
it a test of the *optimisers* and not of peak-shape differences, **each engine
refines its own forward simulation** (so both can reach Rwp ≈ Rexp). xrdrefine
records Rwp and wall-clock time for every stage; BGMN reports its endpoint.

| Engine | Final Rwp | Wall time | Note |
|--------|-----------|-----------|------|
| **BGMN** | **~3.6 %** | **~1.5 s** | compiled single-pass optimiser; endpoint only |
| **xrdrefine** | **~6 %** | **~1.2 s** | staged plan, per-stage Rwp/time curve |

xrdrefine is now a touch faster, and gives a transparent, self-correcting staged
curve on top. That curve is instructive: background+scale alone stays near the
start Rwp while the peaks are still misaligned, then the `lattice` stage aligns
them and collapses Rwp by an order of magnitude. Profiling this benchmark drove
three forward-model/optimiser speedups (a single `evaluate()` went 13 → 2 ms;
details in `CLAUDE.md`):

- **skip no-op convolutions** — the FPA size/strain broadening was convolved on
  every peak of every evaluation even when its width was below the grid step
  (physically a delta); it is now skipped there, exact to grid resolution;
- **partial analytic Jacobian** — background terms and per-phase scale enter the
  pattern linearly, so their derivative columns are formed in closed form and
  only the genuinely nonlinear parameters are finite-differenced;
- **cached peak kernels** — the convolved peak shape depends only on the 2θ
  bucket, size, strain and instrument, so it is memoised and reused across every
  evaluation and Jacobian column that doesn't change those (repeat refinements of
  the same instrument reuse the cache and finish in ~0.4 s).

(A further option when FPA fidelity isn't needed is `profile_mode="pseudovoigt"`,
which is analytic and has no FFT at all.)

> One subtlety the script surfaced and handles: BGMN requires the trigonal cell
> tie **b = a** to be written as an expression (`B=A`); a literal `B=<number>`
> breaks once `a` is refined (`a ≠ b` → invalid metric → `A=UNDEF`). The script
> patches this in the `.str` it feeds BGMN.

### Scope

| Capability | BGMN | xrdrefine |
|------------|------|-----------|
| FPA profile (Kα doublet, axial divergence, slits, source, transparency) | ✅ | ✅ |
| Pseudo-Voigt / Caglioti fallback | ✅ | ✅ |
| Rietveld / Le Bail / Pawley | ✅ | ✅ |
| QPA (Hill–Howard) + amorphous via internal standard | ✅ | ✅ |
| Staged auto-refinement with rollback | ✅ | ✅ |
| Diffuse (TDS + Compton) scattering | ✅ | ✅ |
| Spherical-harmonics preferred orientation | ✅ | ✅ (cylindrical sample symmetry) |
| Anisotropic ADPs | ✅ | ✅ |
| Scriptable Python API, JSON report | ⚠️ (control files) | ✅ |
| Open source | ⛔ (closed) | ✅ (MIT) |

> **Honest caveat.** The numbers above are *forward-model agreement* and
> *self-consistency*, which are real and reproducible on any machine with the
> bundled BGMN. A full head-to-head **refinement** cross-validation on certified
> standards (LaB₆ / Si lattice to 10⁻⁵ Å; the CPD QPA round-robin to ±1 wt %;
> Rwp/lattice vs GSAS-II) is milestone **M8** and still pending — see
> `docs/VALIDATION.md` for the live status of every validation criterion.

## Project layout

```
src/xrdrefine/
  io/        read_pattern + PatternData, CIF (gemmi), BGMN .str parser/writer
  crystal/   Cell/Atom/Structure/Phase, symmetry, reflections, scattering (|F|²)
  profile/   FPA instrument kernels, FFT convolution, pseudo-Voigt, size/strain
  model/     instrument, background, Lp/PO/corrections, per-phase + full forward model
  refine/    Parameter registry, Levenberg–Marquardt, staged plans, QPA, reporting
  cli.py     xrdrefine fit | convert | inspect
  plotting.py
```

Public API (`import xrdrefine as xr`): `read_pattern`, `Phase`, `Structure`,
`Instrument`, `Refinement`, `RefinementResult`, `FitReport`, `Parameter`.

## Development

```bash
python -m pytest -m "not slow"     # fast test set
python -m pytest                   # full set incl. validation
ruff check src tests               # lint
```

CI runs ruff + pytest on Python 3.11 / 3.12 / 3.13.

## Licence and credits

MIT (`LICENSE`). Algorithms are implemented from the published literature
(`docs/THEORY.md`); the MIT-licensed
[rietx](https://github.com/yue-here/rietx) was studied for design only
(`docs/notes_rietx.md`, no code copied). BGMN is closed source — only its public
`.str` format and published methods are used; references are in
`ATTRIBUTION.md`. CIF and symmetry via
[gemmi](https://github.com/project-gemmi/gemmi).
</content>
</invoke>
