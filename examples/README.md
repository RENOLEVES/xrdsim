# Examples

- **`benchmark_vs_bgmn.py`** — the reproducible BGMN comparison reported in the
  top-level `README.md`: forward-model agreement (xrdrefine FPA vs the bundled
  BGMN engine, resolution-matched) and a self-consistency test
  (simulate → Poisson noise → staged refine → recover). Prints real numbers.
- **`synthetic_pattern.py`** — overlays a multi-phase pattern computed by both
  engines (total + per-phase) and saves `synthetic_pattern.png`. Edit the
  `CONFIG` block to change phases, radiation, or the 2θ window.

Both need the bundled BGMN distribution; if missing, run once:

```bash
python src/xrdrefine/io/download_bgmn.py
```

`synthetic_pattern.py` also needs `spglib` (`pip install spglib`) for the
Wyckoff symbols BGMN requires.

```bash
python examples/benchmark_vs_bgmn.py
python examples/synthetic_pattern.py
```
