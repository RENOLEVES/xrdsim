"""BGMN ``.str`` parser and writer (M2).

Implements only the *public* ``.str`` file format and BGMN's *published* methods
(never copied/decompiled code), as documented against the BGMN manual in
``docs/STR_FORMAT.md``. Unknown keywords warn and are preserved, never crash.

The pipeline is deliberately two-stage:

* :func:`parse_str_text` -> :class:`StrModel` keeps values **exactly as declared**
  (default unit nm), so ``parse -> write -> parse`` round-trips faithfully.
* :func:`str_model_to_phase` converts to a physical
  :class:`~xrdrefine.crystal.structure.Phase` in internal units (Angstrom, B in
  A^2): lengths x10, and TDS(nm^2) -> B(A^2) x100.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field

from ..refine.parameters import Parameter

# --------------------------------------------------------------------------- #
# Unit conversion
# --------------------------------------------------------------------------- #
_NM_TO_A = 10.0        # 1 nm = 10 Angstrom
_TDS_NM2_TO_B_A2 = 100.0  # B[A^2] = TDS[nm^2] * 100  (manual: "shift 2 places right")

_LATTICE_LENGTHS = ("A", "B", "C")
_LATTICE_ANGLES = ("ALPHA", "BETA", "GAMMA")
# Canonical casing for the broadening parameters (BGMN: upper-case B, lower-case k),
# keyed by their upper-cased form so lookup is case-insensitive.
_BROADENING_CANON = {"B1": "B1", "B2": "B2", "K1": "k1", "K2": "k2", "K3": "k3"}

# element[isotope][charge], e.g. SI, SI+4, O-2, C12+4
_SPECIES_RE = re.compile(r"^([A-Za-z]{1,2})(\d*)([+-]\d*)?$")


# --------------------------------------------------------------------------- #
# Parsed model (units as declared)
# --------------------------------------------------------------------------- #
@dataclass(slots=True)
class StrSpecies:
    """One scattering species on a (possibly mixed) site."""

    element: str
    isotope: int | None
    charge: int
    occupancy_expr: str  # original text: "", "p", "1-p", "0.5"


@dataclass(slots=True)
class StrAtom:
    """An atomic position in the asymmetric unit, as declared."""

    species: list[StrSpecies]
    wyckoff: str | None = None
    x: Parameter | None = None
    y: Parameter | None = None
    z: Parameter | None = None
    tds: Parameter | None = None  # isotropic, declared units (nm^2 by default)
    tds_aniso: bool = False


@dataclass(slots=True)
class StrModel:
    """A parsed ``.str`` phase, values in their declared units."""

    phase: str | None = None
    formula: str | None = None
    spacegroup_no: int | None = None
    hermann_mauguin: str | None = None
    unique_axis: str | None = None
    unit: str = "NM"  # "NM" or "ANGSTROEM"
    rp: int | None = None
    lattice: dict[str, Parameter] = field(default_factory=dict)
    gewicht: Parameter | None = None
    texture: str | None = None
    broadening: dict[str, Parameter] = field(default_factory=dict)
    named_params: dict[str, Parameter] = field(default_factory=dict)
    atoms: list[StrAtom] = field(default_factory=list)
    goals: list[str] = field(default_factory=list)
    unknown: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------- #
# Low-level helpers
# --------------------------------------------------------------------------- #
def _strip_comments(text: str) -> str:
    out = []
    for line in text.splitlines():
        i = line.find("//")
        out.append(line if i < 0 else line[:i])
    return "\n".join(out)


def _tokenize(text: str) -> list[str]:
    """Whitespace-separated statements, with commas inside parentheses kept."""
    return _strip_comments(text).split()


def _eval_frac(token: str) -> float:
    """Evaluate a scalar literal: float or a simple ``a/b`` fraction."""
    token = token.strip()
    if "/" in token:
        num, den = token.split("/", 1)
        return float(num) / float(den)
    return float(token)


def parse_value_spec(spec: str) -> tuple[float, float | None, float | None]:
    """Parse ``value``/``value_lo``/``value_lo^hi``/``value^hi_lo``.

    ``_`` introduces the lower bound and ``^`` the upper bound, in either order
    (the manual shows ``PARAM=g=1^2_0.5``). Fractions like ``1/2`` are allowed.
    """
    cut = len(spec)
    for ch in ("_", "^"):
        p = spec.find(ch)
        if p >= 0:
            cut = min(cut, p)
    value = _eval_frac(spec[:cut])
    lower = upper = None
    for mark, val in re.findall(r"([_^])([^_^]+)", spec[cut:]):
        if mark == "_":
            lower = _eval_frac(val)
        else:
            upper = _eval_frac(val)
    return value, lower, upper


def _make_param(spec: str, *, vary: bool, unit: str | None = None) -> Parameter:
    value, lower, upper = parse_value_spec(spec)
    return Parameter(
        value=value,
        vary=vary,
        lower=lower if lower is not None else -float("inf"),
        upper=upper if upper is not None else float("inf"),
        unit=unit,
    )


def _parse_species_list(body: str, warnings: list[str]) -> list[StrSpecies]:
    """Parse the species part of an ``E=`` token into one or more species.

    ``SI+4`` -> single; ``(CA+2,MG+2(p))`` -> mixed. Occupancy is the text in
    the trailing ``(...)`` of each species (default ""), kept for faithful
    resolution later.
    """
    body = body.strip()
    if body.startswith("(") and body.endswith(")"):
        inner = body[1:-1]
        parts = _split_top_level(inner, ",")
    else:
        parts = [body]
    species: list[StrSpecies] = []
    for part in parts:
        part = part.strip()
        occ = ""
        m = re.match(r"^([^(]+)\((.*)\)$", part)
        if m:
            sym, occ = m.group(1), m.group(2)
        else:
            sym = part
        sm = _SPECIES_RE.match(sym)
        if not sm:
            warnings.append(f"could not parse scattering species {sym!r}; kept as-is")
            species.append(StrSpecies(element=sym, isotope=None, charge=0, occupancy_expr=occ))
            continue
        el, iso, chg = sm.group(1), sm.group(2), sm.group(3)
        element = el[0].upper() + el[1:].lower()
        isotope = int(iso) if iso else None
        if chg:
            sign = 1 if chg[0] == "+" else -1
            mag = int(chg[1:]) if len(chg) > 1 else 1
            charge = sign * mag
        else:
            charge = 0
        species.append(
            StrSpecies(element=element, isotope=isotope, charge=charge, occupancy_expr=occ)
        )
    return species


def _split_top_level(s: str, sep: str) -> list[str]:
    """Split on ``sep`` only at parenthesis depth 0."""
    out, depth, cur = [], 0, []
    for ch in s:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        if ch == sep and depth == 0:
            out.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    out.append("".join(cur))
    return out


# --------------------------------------------------------------------------- #
# Parser
# --------------------------------------------------------------------------- #
def parse_str_text(text: str, *, warnings: list[str] | None = None) -> StrModel:
    """Parse ``.str`` text into a :class:`StrModel` (values as declared)."""
    warn = warnings if warnings is not None else []
    model = StrModel()
    current: StrAtom | None = None  # atom currently receiving coord/TDS tokens

    for tok in _tokenize(text):
        key, eq, rhs = tok.partition("=")
        key_l = key.lower()

        # ---- PARAM=NAME=spec -----------------------------------------------
        if key_l == "param":
            name, _, spec = rhs.partition("=")
            _assign(model, current, name, spec, vary=True, warn=warn)
            continue

        # ---- atom start -----------------------------------------------------
        if key == "E" or key.startswith("E("):
            if key.startswith("E("):
                warn.append(f"F-multiplicity atom descriptor {tok!r} parsed as a plain site")
            current = StrAtom(species=_parse_species_list(rhs, warn))
            model.atoms.append(current)
            continue

        # ---- GOAL -----------------------------------------------------------
        if key_l.startswith("goal"):
            model.goals.append(tok)
            continue

        if not eq:
            # bare keyword (rare in v1 scope)
            warn.append(f"unrecognised bare keyword {tok!r}; preserved")
            model.unknown.append(tok)
            continue

        _assign(model, current, key, rhs, vary=False, warn=warn)

    return model


def _assign(
    model: StrModel,
    current: StrAtom | None,
    key: str,
    rhs: str,
    *,
    vary: bool,
    warn: list[str],
) -> None:
    """Route a ``KEY=rhs`` (or ``PARAM=KEY=rhs``) assignment into the model."""
    ku = key.upper()
    kl = key.lower()

    # phase identity ---------------------------------------------------------
    if kl == "phase" and not vary:
        model.phase = rhs
        return
    if kl == "formula" and not vary:
        model.formula = rhs
        return
    if kl == "spacegroupno" and not vary:
        model.spacegroup_no = int(rhs)
        return
    if kl in ("hermannmauguin", "hermannmaugin") and not vary:
        model.hermann_mauguin = rhs
        return
    if kl == "uniqueaxis" and not vary:
        model.unique_axis = rhs
        return
    if kl == "unit" and not vary:
        model.unit = rhs.upper()
        return
    if kl == "rp" and not vary:
        model.rp = int(rhs)
        return

    # lattice ----------------------------------------------------------------
    if ku in _LATTICE_LENGTHS:
        model.lattice[ku] = _make_param(rhs, vary=vary, unit="nm")
        return
    if ku in _LATTICE_ANGLES:
        model.lattice[ku] = _make_param(rhs, vary=vary, unit="deg")
        return

    # scale / texture --------------------------------------------------------
    if ku == "GEWICHT":
        if rhs.upper().startswith("SPHAR"):
            model.texture = rhs
            warn.append(f"spherical-harmonics texture {rhs!r} captured; PO modelling lands in M5")
        else:
            model.gewicht = _make_param(rhs, vary=vary)
        return

    # broadening -------------------------------------------------------------
    if ku in _BROADENING_CANON:
        canon = _BROADENING_CANON[ku]
        unit = "nm" if canon in ("B1", "B2") else None
        model.broadening[canon] = _make_param(rhs, vary=vary, unit=unit)
        return

    # atom-local Wyckoff / coordinates / TDS ---------------------------------
    if kl == "wyckoff":
        if current is None:
            warn.append(f"Wyckoff={rhs} seen before any E=; ignored")
        else:
            current.wyckoff = rhs
        return
    if kl in ("x", "y", "z"):
        if current is None:
            warn.append(f"coordinate {key}={rhs} seen before any E=; ignored")
            return
        p = _make_param(rhs, vary=vary)
        setattr(current, kl, p)
        return
    if ku == "TDS":
        p_target = current if current is not None else None
        if rhs.upper().startswith("ANISO"):
            if current is not None:
                current.tds_aniso = True
            warn.append("TDS=ANISO captured; anisotropic displacement is not modelled in v1")
            return
        param = _make_param(rhs, vary=vary, unit="nm^2")
        if p_target is not None:
            p_target.tds = param
        else:
            # phase-level default TDS; store as a named param for fidelity
            model.named_params["TDS"] = param
        return

    # named parameter (occupancy driver etc.): a plain identifier assigned a
    # numeric value is a valid BGMN named parameter -- capture it faithfully.
    # A non-numeric (unmodelled) value is preserved with a warning instead.
    if re.match(r"^[A-Za-z][A-Za-z0-9_]*$", key):
        try:
            model.named_params[key] = _make_param(rhs, vary=vary)
            return
        except ValueError:
            pass

    warn.append(f"unrecognised keyword {key!r}={rhs!r}; preserved without interpretation")
    model.unknown.append(f"{'PARAM=' if vary else ''}{key}={rhs}")


# --------------------------------------------------------------------------- #
# Writer
# --------------------------------------------------------------------------- #
def _fmt(value: float) -> str:
    return f"{value:.10g}"


def _fmt_param(p: Parameter) -> str:
    s = _fmt(p.value)
    if p.vary:
        if p.lower != -float("inf"):
            s += f"_{_fmt(p.lower)}"
        if p.upper != float("inf"):
            s += f"^{_fmt(p.upper)}"
    return s


def _emit_assignment(name: str, p: Parameter) -> str:
    return f"PARAM={name}={_fmt_param(p)}" if p.vary else f"{name}={_fmt(p.value)}"


def write_str_text(model: StrModel) -> str:
    """Serialise a :class:`StrModel` back to ``.str`` text."""
    lines: list[str] = []

    head = []
    if model.phase is not None:
        head.append(f"PHASE={model.phase}")
    if model.formula is not None:
        head.append(f"Formula={model.formula}")
    if model.spacegroup_no is not None:
        head.append(f"SpacegroupNo={model.spacegroup_no}")
    if model.hermann_mauguin is not None:
        head.append(f"HermannMauguin={model.hermann_mauguin}")
    if model.unique_axis is not None:
        head.append(f"UniqueAxis={model.unique_axis}")
    if model.unit != "NM":
        head.append(f"UNIT={model.unit}")
    if model.rp is not None:
        head.append(f"RP={model.rp}")
    if head:
        lines.append(" ".join(head))

    lat = [_emit_assignment(k, model.lattice[k]) for k in model.lattice]
    if lat:
        lines.append(" ".join(lat))

    brd = [_emit_assignment(k, model.broadening[k]) for k in model.broadening]
    if brd:
        lines.append(" ".join(brd))

    named = [_emit_assignment(k, v) for k, v in model.named_params.items() if k != "TDS"]
    if named:
        lines.append(" ".join(named))

    scale_line = []
    if "TDS" in model.named_params:
        scale_line.append(_emit_assignment("TDS", model.named_params["TDS"]))
    if model.gewicht is not None:
        scale_line.append(_emit_assignment("GEWICHT", model.gewicht))
    if model.texture is not None:
        scale_line.append(f"GEWICHT={model.texture}")
    scale_line.extend(model.goals)
    if scale_line:
        lines.append(" ".join(scale_line))

    for atom in model.atoms:
        lines.append(_emit_atom(atom))

    for raw in model.unknown:
        lines.append(raw)

    return "\n".join(lines) + "\n"


def _emit_species(sp: StrSpecies) -> str:
    s = sp.element.upper()
    if sp.isotope is not None:
        s += str(sp.isotope)
    if sp.charge > 0:
        s += f"+{sp.charge}"
    elif sp.charge < 0:
        s += f"-{abs(sp.charge)}"
    if sp.occupancy_expr:
        s += f"({sp.occupancy_expr})"
    return s


def _emit_atom(atom: StrAtom) -> str:
    if len(atom.species) == 1:
        e = f"E={_emit_species(atom.species[0])}"
    else:
        e = "E=(" + ",".join(_emit_species(sp) for sp in atom.species) + ")"
    parts = [e]
    if atom.wyckoff is not None:
        parts.append(f"Wyckoff={atom.wyckoff}")
    for name in ("x", "y", "z"):
        p = getattr(atom, name)
        if p is not None:
            parts.append(_emit_assignment(name, p))
    if atom.tds_aniso:
        parts.append("TDS=ANISO")
    elif atom.tds is not None:
        parts.append(_emit_assignment("TDS", atom.tds))
    return " ".join(parts)


# --------------------------------------------------------------------------- #
# File-level convenience
# --------------------------------------------------------------------------- #
def parse_str_file(path: str | os.PathLike[str], *, warnings: list[str] | None = None) -> StrModel:
    with open(path, encoding="utf-8") as fh:
        return parse_str_text(fh.read(), warnings=warnings)


def write_str_file(model: StrModel, path: str | os.PathLike[str]) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(write_str_text(model))


# --------------------------------------------------------------------------- #
# Model <-> physical Phase/Structure (unit conversion lives here)
# --------------------------------------------------------------------------- #
def _species_symbol(sp: StrSpecies) -> str:
    """X-ray scattering label (isotope-independent), e.g. 'Si4+', 'O2-', 'Na'."""
    s = sp.element
    if sp.charge > 0:
        s += f"{sp.charge}+"
    elif sp.charge < 0:
        s += f"{abs(sp.charge)}-"
    return s


def _eval_occupancy(expr: str, named: dict[str, Parameter], warn: list[str]) -> float:
    if not expr:
        return 1.0
    env = {k: v.value for k, v in named.items()}
    try:
        return float(eval(expr, {"__builtins__": {}}, env))  # noqa: S307 - restricted env
    except Exception:
        warn.append(f"could not evaluate occupancy {expr!r}; defaulting to 1.0")
        return 1.0


def _spacegroup_hm(model: StrModel, warn: list[str]) -> str:
    import gemmi

    if model.spacegroup_no is not None:
        try:
            return gemmi.SpaceGroup(model.spacegroup_no).hm
        except Exception:
            warn.append(f"unknown SpacegroupNo={model.spacegroup_no}")
    if model.hermann_mauguin is not None:
        try:
            return gemmi.SpaceGroup(model.hermann_mauguin).hm
        except Exception:
            warn.append(f"gemmi could not parse HermannMauguin={model.hermann_mauguin!r}")
    warn.append("no usable space group in .str; assuming P 1")
    return "P 1"


def str_model_to_phase(model: StrModel, *, warnings: list[str] | None = None):
    """Build a physical :class:`~xrdrefine.crystal.structure.Phase` (Angstrom).

    Lengths are converted nm -> Angstrom and TDS(nm^2) -> B(A^2); when
    ``UNIT=ANGSTROEM`` the lengths are already Angstrom. Coordinates omitted in
    the ``.str`` (left to Wyckoff constraints) default to 0 with a warning.
    """
    from ..crystal.structure import Atom, Cell, Phase, Structure

    warn = warnings if warnings is not None else []
    len_scale = 1.0 if model.unit == "ANGSTROEM" else _NM_TO_A
    b_scale = 1.0 if model.unit == "ANGSTROEM" else _TDS_NM2_TO_B_A2

    def length(name: str, default: float) -> Parameter:
        p = model.lattice.get(name)
        if p is None:
            return Parameter(value=default, unit="A")
        return Parameter(value=p.value * len_scale, vary=p.vary,
                         lower=p.lower * len_scale if p.lower != -float("inf") else p.lower,
                         upper=p.upper * len_scale if p.upper != float("inf") else p.upper,
                         unit="A")

    def angle(name: str, default: float) -> Parameter:
        p = model.lattice.get(name)
        if p is None:
            return Parameter(value=default, unit="deg")
        return Parameter(value=p.value, vary=p.vary, lower=p.lower, upper=p.upper, unit="deg")

    a = length("A", 1.0)
    cell = Cell(
        a=a,
        b=length("B", a.value),
        c=length("C", a.value),
        alpha=angle("ALPHA", 90.0),
        beta=angle("BETA", 90.0),
        gamma=angle("GAMMA", 90.0),
    )

    atoms: list[Atom] = []
    for i, sa in enumerate(model.atoms):
        if sa.wyckoff is not None and (sa.y is None or sa.z is None or sa.x is None):
            warn.append(
                f"atom {i} (Wyckoff {sa.wyckoff}) omits coordinates; "
                "unspecified ones default to 0 (Wyckoff-constraint completion is a later feature)"
            )
        tds = sa.tds
        if tds is None and "TDS" in model.named_params:
            tds = model.named_params["TDS"]
        b_iso = Parameter(value=(tds.value * b_scale if tds else 0.0), lower=0.0, unit="A^2")
        for sp in sa.species:
            occ = _eval_occupancy(sp.occupancy_expr, model.named_params, warn)
            atoms.append(
                Atom(
                    label=f"{sp.element}{i + 1}",
                    element=_species_symbol(sp),
                    x=Parameter(value=sa.x.value if sa.x else 0.0),
                    y=Parameter(value=sa.y.value if sa.y else 0.0),
                    z=Parameter(value=sa.z.value if sa.z else 0.0),
                    occupancy=Parameter(value=occ, lower=0.0, unit="frac"),
                    b_iso=b_iso,
                    wyckoff=sa.wyckoff,
                )
            )

    hm = _spacegroup_hm(model, warn)
    from ..crystal import symmetry
    symmetry.apply_cell_symmetry(cell, hm)
    structure = Structure(cell=cell, space_group=hm, atoms=atoms, name=model.phase)
    scale = model.gewicht or Parameter(value=1.0, lower=0.0)
    metadata = {
        "formula": model.formula,
        "spacegroup_no": model.spacegroup_no,
        "rp": model.rp,
        "texture": model.texture,
        "broadening": {k: v for k, v in model.broadening.items()},
        "goals": list(model.goals),
        "unit": model.unit,
    }
    return Phase(structure=structure, scale=scale, name=model.phase, metadata=metadata)


def structure_to_str_model(structure, *, scale: Parameter | None = None) -> StrModel:
    """Build a :class:`StrModel` (BGMN nm units) from a physical structure.

    Writes **explicit** x, y, z and B->TDS so a CIF -> str -> CIF round trip
    preserves every coordinate and displacement.
    """
    import gemmi

    from ..crystal.scattering import parse_species

    model = StrModel(phase=structure.name)
    # Prefer SpacegroupNo (unambiguous, space-free). A BGMN H-M symbol never
    # contains spaces -- gemmi's does -- so only fall back to it, space-stripped,
    # when the number is unavailable.
    try:
        model.spacegroup_no = gemmi.SpaceGroup(structure.space_group).number
    except Exception:
        model.hermann_mauguin = structure.space_group.replace(" ", "")

    c = structure.cell
    model.lattice["A"] = Parameter(value=c.a.value / _NM_TO_A, unit="nm")
    model.lattice["B"] = Parameter(value=c.b.value / _NM_TO_A, unit="nm")
    model.lattice["C"] = Parameter(value=c.c.value / _NM_TO_A, unit="nm")
    model.lattice["ALPHA"] = Parameter(value=c.alpha.value, unit="deg")
    model.lattice["BETA"] = Parameter(value=c.beta.value, unit="deg")
    model.lattice["GAMMA"] = Parameter(value=c.gamma.value, unit="deg")

    for atom in structure.atoms:
        element, charge = parse_species(atom.element)
        occ = atom.occupancy.value
        sp = StrSpecies(
            element=element.upper(),
            isotope=None,
            charge=charge,
            occupancy_expr="" if abs(occ - 1.0) < 1e-12 else _fmt(occ),
        )
        model.atoms.append(
            StrAtom(
                species=[sp],
                wyckoff=atom.wyckoff,
                x=Parameter(value=atom.x.value),
                y=Parameter(value=atom.y.value),
                z=Parameter(value=atom.z.value),
                tds=Parameter(value=atom.b_iso.value / _TDS_NM2_TO_B_A2, unit="nm^2"),
            )
        )

    model.gewicht = scale or Parameter(value=1.0, lower=0.0)
    return model
