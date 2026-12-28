"""Measured-pattern readers with format auto-detection (M3).

:func:`read_pattern` sniffs the file (by extension, then by content) and
dispatches to a format reader, always returning a :class:`PatternData` on the
internal grid (degrees 2theta) with a per-point standard deviation.

Supported formats
-----------------
* ``.xy`` / ``.xye`` / ``.xys`` / ``.dat`` / ``.txt`` / ``.ascii`` / ``.csv`` --
  two or three whitespace- or comma-separated columns (2theta, intensity[, esd]).
* ``.xrdml`` -- PANalytical XML.
* ``.brml`` -- Bruker (a ZIP of XML).
* ``.raw`` -- Bruker binary, DIFFRACplus ``RAW1.01``. Older (``RAW``/``RAW2``)
  and newer (``RAW4.00``) variants are detected and reported with a clear error.

Esd handling
------------
If the file supplies a standard deviation it is used; otherwise sigma is derived
from counting statistics, sigma_i = sqrt(max(y_i, 1)).
"""

from __future__ import annotations

import os
import re
import struct
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass, field

import numpy as np


@dataclass(slots=True)
class PatternData:
    """A measured powder pattern on the internal grid.

    Attributes
    ----------
    two_theta:
        Scattering angle grid, **degrees 2theta**, strictly increasing.
    intensity:
        Measured counts (or arbitrary-scale intensity) at each point.
    sigma:
        Per-point standard deviation (always positive). From the file if present,
        else from counting statistics.
    wavelength:
        Primary wavelength in Angstrom, when known from the file.
    source:
        Originating file path, for provenance in the report.
    metadata:
        Reader-specific extras (e.g. how sigma was obtained, anode).
    """

    two_theta: np.ndarray
    intensity: np.ndarray
    sigma: np.ndarray
    wavelength: float | None = None
    source: str | None = None
    metadata: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return int(self.two_theta.size)

    def crop(self, lo: float, hi: float) -> PatternData:
        """Return a copy restricted to ``lo <= 2theta <= hi``."""
        mask = (self.two_theta >= lo) & (self.two_theta <= hi)
        return PatternData(
            two_theta=self.two_theta[mask].copy(),
            intensity=self.intensity[mask].copy(),
            sigma=self.sigma[mask].copy(),
            wavelength=self.wavelength,
            source=self.source,
            metadata=dict(self.metadata),
        )


def counting_sigma(intensity: np.ndarray) -> np.ndarray:
    """Counting-statistics standard deviation: sqrt(max(y, 1))."""
    return np.sqrt(np.maximum(np.asarray(intensity, dtype=float), 1.0))


def _finalize(
    two_theta,
    intensity,
    *,
    sigma=None,
    wavelength=None,
    source=None,
    metadata=None,
) -> PatternData:
    """Assemble a PatternData: sort by 2theta, fill/validate sigma."""
    tt = np.asarray(two_theta, dtype=float)
    y = np.asarray(intensity, dtype=float)
    if tt.size != y.size:
        raise ValueError(f"2theta and intensity length mismatch: {tt.size} vs {y.size}")
    if tt.size < 2:
        raise ValueError("pattern has fewer than two points")
    order = np.argsort(tt, kind="stable")
    tt, y = tt[order], y[order]
    meta = dict(metadata or {})
    if sigma is None:
        sig = counting_sigma(y)
        meta.setdefault("sigma_source", "counting_statistics")
    else:
        sig = np.asarray(sigma, dtype=float)[order]
        # guard against non-positive esds (zero weight / div-by-zero downstream)
        bad = ~(sig > 0)
        if bad.any():
            sig = sig.copy()
            sig[bad] = counting_sigma(y[bad])
        meta.setdefault("sigma_source", "file")
    return PatternData(
        two_theta=tt, intensity=y, sigma=sig, wavelength=wavelength,
        source=str(source) if source is not None else None, metadata=meta,
    )


# --------------------------------------------------------------------------- #
# Text column readers
# --------------------------------------------------------------------------- #
_COMMENT_PREFIXES = ("#", ";", "!", "'", '"', "*", "/")
_WAVELENGTH_RE = re.compile(r"(?:wavelength|lambda|wavel)\D*([0-9]+\.[0-9]+)", re.IGNORECASE)


def read_text_columns(path: str | os.PathLike[str]) -> PatternData:
    """Read a 2- or 3-column text pattern (xy/xye/xys/csv/dat/txt)."""
    tt: list[float] = []
    y: list[float] = []
    esd: list[float] = []
    has_esd = True
    wavelength = None
    with open(path, encoding="utf-8", errors="replace") as fh:
        for raw in fh:
            line = raw.strip()
            if not line:
                continue
            if line[0] in _COMMENT_PREFIXES:
                m = _WAVELENGTH_RE.search(line)
                if m and wavelength is None:
                    wavelength = float(m.group(1))
                continue
            parts = line.replace(",", " ").split()
            try:
                vals = [float(p) for p in parts[:3]]
            except ValueError:
                # a header or stray non-numeric line
                m = _WAVELENGTH_RE.search(line)
                if m and wavelength is None:
                    wavelength = float(m.group(1))
                continue
            if len(vals) < 2:
                continue
            tt.append(vals[0])
            y.append(vals[1])
            if len(vals) >= 3:
                esd.append(vals[2])
            else:
                has_esd = False
    if not tt:
        raise ValueError(f"no numeric data rows found in {path}")
    sigma = esd if (has_esd and len(esd) == len(tt)) else None
    return _finalize(tt, y, sigma=sigma, wavelength=wavelength, source=path)


# --------------------------------------------------------------------------- #
# XML helpers (namespace-insensitive)
# --------------------------------------------------------------------------- #
def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _iter_local(root, name: str):
    for el in root.iter():
        if _local(el.tag) == name:
            yield el


def _find_local(root, name: str):
    return next(_iter_local(root, name), None)


# --------------------------------------------------------------------------- #
# PANalytical .xrdml
# --------------------------------------------------------------------------- #
def read_xrdml(path: str | os.PathLike[str]) -> PatternData:
    root = ET.parse(path).getroot()

    wavelength = None
    k1 = _find_local(root, "kAlpha1")
    if k1 is not None and k1.text:
        try:
            wavelength = float(k1.text)
        except ValueError:
            pass

    dp = _find_local(root, "dataPoints")
    if dp is None:
        raise ValueError(f"no <dataPoints> in {path}")

    # NB: an empty ElementTree element is falsy, so test `is None` explicitly
    # rather than using `or` (which would discard a childless <intensities>).
    inten_el = _find_local(dp, "intensities")
    if inten_el is None:
        inten_el = _find_local(dp, "counts")
    if inten_el is None or not inten_el.text:
        raise ValueError(f"no intensities in {path}")
    intensity = np.array([float(v) for v in inten_el.text.split()], dtype=float)

    # Normalise by counting time if intensities are a rate*time already? Keep raw.
    two_theta = None
    for pos in _iter_local(dp, "positions"):
        if (pos.get("axis") or "").lower() in ("2theta", "twotheta"):
            lst = _find_local(pos, "listPositions")
            if lst is not None and lst.text:
                two_theta = np.array([float(v) for v in lst.text.split()], dtype=float)
            else:
                start = _find_local(pos, "startPosition")
                end = _find_local(pos, "endPosition")
                if start is not None and end is not None:
                    two_theta = np.linspace(
                        float(start.text), float(end.text), intensity.size
                    )
            break
    if two_theta is None:
        raise ValueError(f"no 2theta positions in {path}")

    # common counting time, if present, lets us keep counts honest for sigma
    meta = {}
    cct = _find_local(dp, "commonCountingTime")
    if cct is not None and cct.text:
        meta["counting_time_s"] = float(cct.text)
    return _finalize(two_theta, intensity, wavelength=wavelength, source=path, metadata=meta)


# --------------------------------------------------------------------------- #
# Bruker .brml (ZIP of XML)
# --------------------------------------------------------------------------- #
def read_brml(path: str | os.PathLike[str]) -> PatternData:
    with zipfile.ZipFile(path) as zf:
        names = [n for n in zf.namelist() if re.search(r"RawData.*\.xml$", n)]
        if not names:
            names = [n for n in zf.namelist() if n.endswith(".xml")]
        if not names:
            raise ValueError(f"no XML data route found in {path}")
        with zf.open(sorted(names)[0]) as fh:
            root = ET.parse(fh).getroot()

    # 2theta axis from the scan-axis info
    start = stop = incr = None
    for ax in _iter_local(root, "ScanAxisInfo"):
        axis = (ax.get("AxisName") or "").lower()
        if "twotheta" in axis or axis in ("2theta",):
            start = _float_child(ax, "Start")
            stop = _float_child(ax, "Stop")
            incr = _float_child(ax, "Increment")
            break

    # counts: the last numeric field of each <Datum> (conventional column order)
    counts: list[float] = []
    for datum in _iter_local(root, "Datum"):
        if not datum.text:
            continue
        fields = [f for f in datum.text.replace(";", ",").split(",") if f.strip()]
        try:
            counts.append(float(fields[-1]))
        except (ValueError, IndexError):
            continue
    if not counts:
        raise ValueError(f"no <Datum> intensity data in {path}")
    intensity = np.array(counts, dtype=float)

    n = intensity.size
    if start is not None and incr is not None and incr != 0:
        two_theta = start + incr * np.arange(n)
    elif start is not None and stop is not None:
        two_theta = np.linspace(start, stop, n)
    else:
        raise ValueError(f"no usable 2theta scan axis in {path}")

    wavelength = None
    wl = _find_local(root, "WaveLengthAverage")
    if wl is None:
        wl = _find_local(root, "WaveLengthKalpha1")
    if wl is not None:
        try:
            wavelength = float(wl.get("Value") or wl.text)
        except (TypeError, ValueError):
            pass
    return _finalize(two_theta, intensity, wavelength=wavelength, source=path)


def _float_child(el, name: str):
    child = _find_local(el, name)
    if child is None:
        return None
    text = child.get("Value") if child.get("Value") is not None else child.text
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


# --------------------------------------------------------------------------- #
# Bruker binary .raw
# --------------------------------------------------------------------------- #
def read_raw(path: str | os.PathLike[str]) -> PatternData:
    """Read a Bruker binary ``.raw`` file (DIFFRACplus ``RAW1.01``).

    Layout per the published DIFFRACplus file-exchange specification (file
    header 712 bytes; per-range header 304 bytes; float intensities follow).
    """
    with open(path, "rb") as fh:
        data = fh.read()
    magic = data[:7]
    if magic == b"RAW1.01":
        return _read_raw1(data, path)
    if magic[:4] in (b"RAW4",):
        raise ValueError(
            f"{path}: Bruker RAW4.00 (DIFFRAC.SUITE) is not yet supported; "
            "export to .brml, .xrdml, or .xy, or open an issue with a sample file"
        )
    if magic[:4] == b"RAW2" or magic[:4] == b"RAW ":
        raise ValueError(
            f"{path}: legacy Bruker/Siemens {magic[:4]!r} is not yet supported; "
            "export to .xy/.xye instead"
        )
    raise ValueError(f"{path}: not a recognised Bruker .raw file (magic {magic!r})")


def _read_raw1(data: bytes, path) -> PatternData:
    le = "<"
    (range_count,) = struct.unpack_from(le + "I", data, 12)
    alpha1 = struct.unpack_from(le + "d", data, 624)[0]
    wavelength = alpha1 if 0.1 < alpha1 < 10.0 else None

    meta = {"range_count": range_count}
    offset = 712
    if range_count < 1:
        raise ValueError(f"{path}: RAW1.01 declares no data ranges")

    # Read the first range (multi-range scans report only the first in v1).
    steps = struct.unpack_from(le + "I", data, offset + 4)[0]
    start_2theta = struct.unpack_from(le + "d", data, offset + 16)[0]
    step = struct.unpack_from(le + "d", data, offset + 176)[0]
    range_lambda = struct.unpack_from(le + "d", data, offset + 240)[0]
    supp = struct.unpack_from(le + "I", data, offset + 256)[0]
    if wavelength is None and 0.1 < range_lambda < 10.0:
        wavelength = range_lambda

    data_start = offset + 304 + supp
    intensity = np.frombuffer(data, dtype="<f4", count=steps, offset=data_start).astype(float)
    two_theta = start_2theta + step * np.arange(steps)
    if range_count > 1:
        meta["note"] = "only the first of multiple ranges was read"
    return _finalize(two_theta, intensity, wavelength=wavelength, source=path, metadata=meta)


# --------------------------------------------------------------------------- #
# Dispatch
# --------------------------------------------------------------------------- #
_EXT_READERS = {
    "xy": read_text_columns,
    "xye": read_text_columns,
    "xys": read_text_columns,
    "dat": read_text_columns,
    "txt": read_text_columns,
    "ascii": read_text_columns,
    "csv": read_text_columns,
    "xrdml": read_xrdml,
    "brml": read_brml,
    "raw": read_raw,
}


def _detect_format(path: str | os.PathLike[str]) -> str:
    ext = os.path.splitext(str(path))[1].lstrip(".").lower()
    if ext in _EXT_READERS:
        return ext
    # content sniff for unknown/missing extensions
    with open(path, "rb") as fh:
        head = fh.read(16)
    if head[:7] == b"RAW1.01" or head[:4] in (b"RAW4", b"RAW2", b"RAW "):
        return "raw"
    if head[:2] == b"PK":
        return "brml"  # ZIP container
    stripped = head.lstrip()
    if stripped[:1] == b"<":
        return "xrdml"  # some XML
    return "xy"  # default to text columns


def read_pattern(path: str | os.PathLike[str], *, fmt: str | None = None) -> PatternData:
    """Read a measured pattern, auto-detecting the format.

    Parameters
    ----------
    path:
        File to read.
    fmt:
        Force a specific reader (``"xy"``, ``"xye"``, ``"csv"``, ``"xrdml"``,
        ``"brml"``, ``"raw"``) instead of sniffing.
    """
    key = (fmt or _detect_format(path)).lower()
    reader = _EXT_READERS.get(key)
    if reader is None:
        raise ValueError(f"unknown pattern format {key!r}; known: {sorted(_EXT_READERS)}")
    return reader(path)
