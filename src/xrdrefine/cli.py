"""Command-line interface: ``xrdrefine fit | convert | inspect`` (M2, M7).

The argument parser is wired up at M0 so ``xrdrefine --help`` works; the
subcommand bodies raise until their milestones land.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="xrdrefine", description=__doc__.splitlines()[0])
    parser.add_argument("--version", action="store_true", help="print version and exit")
    sub = parser.add_subparsers(dest="command")

    p_fit = sub.add_parser("fit", help="run a Rietveld refinement (M7)")
    p_fit.add_argument("pattern", help="measured pattern file")
    p_fit.add_argument("models", nargs="+", help="one or more .cif / .str models")
    p_fit.add_argument("--instrument", help="instrument preset YAML")
    p_fit.add_argument("-o", "--output", default="out/", help="output directory")

    p_conv = sub.add_parser("convert", help="convert between CIF and .str (M2)")
    p_conv.add_argument("model", help=".cif or .str to convert")
    p_conv.add_argument("--to", choices=["cif", "str"], required=True)
    p_conv.add_argument("-o", "--output", help="output file (default: input with new extension)")

    p_insp = sub.add_parser("inspect", help="show a parsed model and its refinable params (M2)")
    p_insp.add_argument("model", help=".cif or .str to inspect")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.version:
        from . import __version__

        print(__version__)
        return 0

    if args.command is None:
        parser.print_help()
        return 0

    if args.command == "convert":
        return _cmd_convert(args)
    if args.command == "inspect":
        return _cmd_inspect(args)
    if args.command == "fit":
        return _cmd_fit(args)

    raise NotImplementedError(f"`xrdrefine {args.command}` lands in a later milestone")


def _load_model(path: str):
    from .crystal.structure import Phase

    if str(path).lower().endswith(".str"):
        return Phase.from_str(path)
    return Phase.from_cif(path)


def _cmd_fit(args) -> int:
    from .io.patterns import read_pattern
    from .model.instrument import Instrument
    from .refine.refinement import Refinement

    pattern = read_pattern(args.pattern)
    phases = [_load_model(m) for m in args.models]
    if args.instrument:
        instrument = Instrument.from_yaml(args.instrument)
    else:
        instrument = Instrument.bragg_brentano(anode="Cu")
    result = Refinement(pattern, phases, instrument).run(plan="auto")
    result.save(args.output)
    print(result.summary())
    print(f"\nwrote outputs to {args.output}")
    return 0


def _cmd_convert(args) -> int:
    import os

    from .io.writers import convert_file

    out = args.output
    if out is None:
        root, _ = os.path.splitext(args.model)
        out = f"{root}.{args.to}"
    convert_file(args.model, args.to, out)
    print(f"wrote {out}")
    return 0


def _cmd_inspect(args) -> int:
    path = str(args.model)
    if path.lower().endswith(".str"):
        return _inspect_str(path)
    return _inspect_cif(path)


def _inspect_str(path: str) -> int:
    from .io.bgmn_str import parse_str_file

    warnings: list[str] = []
    model = parse_str_file(path, warnings=warnings)
    print(f"BGMN .str: {path}")
    print(f"  phase        : {model.phase}")
    print(f"  space group  : SpacegroupNo={model.spacegroup_no} HM={model.hermann_mauguin}")
    print(f"  unit         : {model.unit}")
    if model.formula:
        print(f"  formula      : {model.formula}")
    print("  refinable parameters:")
    for name, p in _str_refinables(model):
        bounds = f"[{p.lower:g}, {p.upper:g}]"
        print(f"    {name:12s} = {p.value:g}  {bounds}  {p.unit or ''}")
    print(f"  atoms        : {sum(len(a.species) for a in model.atoms)} "
          f"site(s) in asymmetric unit")
    for i, a in enumerate(model.atoms):
        species = ", ".join(
            f"{s.element}{s.charge:+d}" + (f"({s.occupancy_expr})" if s.occupancy_expr else "")
            for s in a.species
        )
        print(f"    [{i}] {species}  Wyckoff={a.wyckoff}")
    if model.goals:
        print(f"  goals        : {model.goals}")
    if warnings:
        print("  warnings:")
        for w in warnings:
            print(f"    - {w}")
    return 0


def _str_refinables(model):
    for name, p in model.lattice.items():
        if p.vary:
            yield name, p
    for name, p in model.broadening.items():
        if p.vary:
            yield name, p
    if model.gewicht is not None and model.gewicht.vary:
        yield "GEWICHT", model.gewicht
    for name, p in model.named_params.items():
        if p.vary:
            yield name, p
    for i, a in enumerate(model.atoms):
        for coord in ("x", "y", "z"):
            p = getattr(a, coord)
            if p is not None and p.vary:
                yield f"atom{i}.{coord}", p
        if a.tds is not None and a.tds.vary:
            yield f"atom{i}.TDS", a.tds


def _inspect_cif(path: str) -> int:
    from .crystal.structure import Structure

    st = Structure.from_cif(path)
    c = st.cell
    print(f"CIF: {path}")
    print(f"  name         : {st.name}")
    print(f"  space group  : {st.space_group}")
    print(f"  cell (A, deg): a={c.a.value:.5f} b={c.b.value:.5f} c={c.c.value:.5f} "
          f"alpha={c.alpha.value:g} beta={c.beta.value:g} gamma={c.gamma.value:g}")
    print(f"  atoms        : {len(st.atoms)} site(s)")
    for a in st.atoms:
        print(f"    {a.label:6s} {a.element:5s} "
              f"({a.x.value:.4f}, {a.y.value:.4f}, {a.z.value:.4f}) "
              f"occ={a.occupancy.value:.3f} B={a.b_iso.value:.4f}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
