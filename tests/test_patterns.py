"""M3 tests: pattern readers, auto-detection, and esd handling.

Files are synthesised in-process (no binary blobs committed): text columns, a
PANalytical .xrdml, a Bruker .brml ZIP, and a Bruker RAW1.01 binary built to the
published DIFFRACplus byte layout.
"""

from __future__ import annotations

import struct
import zipfile

import numpy as np
import pytest

from xrdrefine.io.patterns import PatternData, read_pattern

# --------------------------------------------------------------------------- #
# Text formats
# --------------------------------------------------------------------------- #

def test_xy_two_columns(tmp_path):
    p = tmp_path / "s.xy"
    p.write_text("# a comment\n10.0 100\n10.1 150\n10.2 90\n")
    pat = read_pattern(p)
    assert len(pat) == 3
    np.testing.assert_allclose(pat.two_theta, [10.0, 10.1, 10.2])
    np.testing.assert_allclose(pat.intensity, [100, 150, 90])
    # no esd column -> counting statistics
    np.testing.assert_allclose(pat.sigma, np.sqrt([100, 150, 90]))
    assert pat.metadata["sigma_source"] == "counting_statistics"


def test_xye_three_columns_uses_file_esd(tmp_path):
    p = tmp_path / "s.xye"
    p.write_text("10.0 100 5\n10.1 150 7\n10.2 90 4\n")
    pat = read_pattern(p)
    np.testing.assert_allclose(pat.sigma, [5, 7, 4])
    assert pat.metadata["sigma_source"] == "file"


def test_csv_and_comma_delimiter(tmp_path):
    p = tmp_path / "s.csv"
    p.write_text("20.0,1000\n20.05,1200\n20.1,1100\n")
    pat = read_pattern(p)
    assert len(pat) == 3
    np.testing.assert_allclose(pat.intensity, [1000, 1200, 1100])


def test_nonpositive_esd_falls_back_to_counting(tmp_path):
    p = tmp_path / "s.xye"
    p.write_text("10.0 100 0\n10.1 150 -2\n10.2 90 4\n")
    pat = read_pattern(p)
    # zero / negative esds replaced by sqrt(counts); the valid one kept
    assert pat.sigma[0] == pytest.approx(10.0)
    assert pat.sigma[1] == pytest.approx(np.sqrt(150))
    assert pat.sigma[2] == pytest.approx(4.0)


def test_rows_sorted_by_two_theta(tmp_path):
    p = tmp_path / "s.xy"
    p.write_text("10.2 90\n10.0 100\n10.1 150\n")
    pat = read_pattern(p)
    assert np.all(np.diff(pat.two_theta) > 0)
    assert pat.intensity[0] == 100  # moved with its 2theta


def test_wavelength_sniffed_from_comment(tmp_path):
    p = tmp_path / "s.xy"
    p.write_text("# wavelength 1.5406 Angstrom\n10 100\n11 110\n")
    pat = read_pattern(p)
    assert pat.wavelength == pytest.approx(1.5406)


def test_crop(tmp_path):
    p = tmp_path / "s.xy"
    p.write_text("".join(f"{10+i*0.5} {i}\n" for i in range(10)))
    pat = read_pattern(p)
    sub = pat.crop(11.0, 12.5)
    assert sub.two_theta.min() >= 11.0 and sub.two_theta.max() <= 12.5
    assert len(sub) < len(pat)


# --------------------------------------------------------------------------- #
# PANalytical .xrdml
# --------------------------------------------------------------------------- #

def _xrdml(start, end, counts):
    vals = " ".join(str(c) for c in counts)
    return f"""<?xml version="1.0"?>
<xrdMeasurements xmlns="http://www.xrdml.com/XRDMeasurement/1.5">
  <xrdMeasurement>
    <usedWavelength><kAlpha1 unit="Angstrom">1.540598</kAlpha1></usedWavelength>
    <scan>
      <dataPoints>
        <positions axis="2Theta" unit="deg">
          <startPosition>{start}</startPosition>
          <endPosition>{end}</endPosition>
        </positions>
        <commonCountingTime unit="seconds">0.5</commonCountingTime>
        <intensities unit="counts">{vals}</intensities>
      </dataPoints>
    </scan>
  </xrdMeasurement>
</xrdMeasurements>"""


def test_xrdml(tmp_path):
    p = tmp_path / "s.xrdml"
    p.write_text(_xrdml(10.0, 10.4, [100, 120, 140, 130, 110]))
    pat = read_pattern(p)
    assert len(pat) == 5
    np.testing.assert_allclose(pat.two_theta, [10.0, 10.1, 10.2, 10.3, 10.4])
    np.testing.assert_allclose(pat.intensity, [100, 120, 140, 130, 110])
    assert pat.wavelength == pytest.approx(1.540598)
    assert pat.metadata["counting_time_s"] == 0.5


# --------------------------------------------------------------------------- #
# Bruker .brml (ZIP of XML)
# --------------------------------------------------------------------------- #

def _brml_bytes(start, incr, counts, out):
    data = "".join(
        f"      <Datum>1,{0.5},{start + incr * i},{c}</Datum>\n"
        for i, c in enumerate(counts)
    )
    xml = f"""<?xml version="1.0"?>
<RawData>
  <DataRoutes><DataRoute>
    <ScanInformation><ScanAxes>
      <ScanAxisInfo AxisName="TwoTheta">
        <Start Value="{start}"/><Stop Value="{start + incr * (len(counts) - 1)}"/>
        <Increment Value="{incr}"/>
      </ScanAxisInfo>
    </ScanAxes></ScanInformation>
{data}  </DataRoute></DataRoutes>
</RawData>"""
    with zipfile.ZipFile(out, "w") as zf:
        zf.writestr("Experiment0/RawData0.xml", xml)


def test_brml(tmp_path):
    p = tmp_path / "s.brml"
    _brml_bytes(20.0, 0.02, [500, 540, 530, 560, 600, 580], p)
    pat = read_pattern(p)
    assert len(pat) == 6
    np.testing.assert_allclose(pat.two_theta[:3], [20.0, 20.02, 20.04])
    np.testing.assert_allclose(pat.intensity, [500, 540, 530, 560, 600, 580])


# --------------------------------------------------------------------------- #
# Bruker RAW1.01 binary (built to the published layout)
# --------------------------------------------------------------------------- #

def _raw1_bytes(start_2theta, step, counts, *, alpha1=1.540598):
    buf = bytearray(712)
    buf[0:7] = b"RAW1.01"
    struct.pack_into("<I", buf, 12, 1)             # range count
    struct.pack_into("<d", buf, 624, alpha1)       # Alpha1 wavelength
    rng = bytearray(304)
    struct.pack_into("<I", rng, 0, 304)            # header length
    struct.pack_into("<I", rng, 4, len(counts))    # steps
    struct.pack_into("<d", rng, 16, start_2theta)  # start 2theta
    struct.pack_into("<d", rng, 176, step)         # step size
    struct.pack_into("<d", rng, 240, alpha1)       # used lambda
    struct.pack_into("<I", rng, 256, 0)            # supplementary header size
    payload = struct.pack(f"<{len(counts)}f", *counts)
    return bytes(buf) + bytes(rng) + payload


def test_raw1_01(tmp_path):
    p = tmp_path / "s.raw"
    p.write_bytes(_raw1_bytes(10.0, 0.02, [100.0, 200.0, 150.0, 175.0]))
    pat = read_pattern(p)
    assert len(pat) == 4
    np.testing.assert_allclose(pat.two_theta, [10.0, 10.02, 10.04, 10.06])
    np.testing.assert_allclose(pat.intensity, [100, 200, 150, 175])
    assert pat.wavelength == pytest.approx(1.540598)


def test_raw4_reports_clear_error(tmp_path):
    p = tmp_path / "s.raw"
    p.write_bytes(b"RAW4.00" + bytes(100))
    with pytest.raises(ValueError, match="RAW4"):
        read_pattern(p)


# --------------------------------------------------------------------------- #
# Auto-detection
# --------------------------------------------------------------------------- #

def test_autodetect_by_content_without_extension(tmp_path):
    # RAW magic, no .raw extension
    p = tmp_path / "mystery"
    p.write_bytes(_raw1_bytes(5.0, 0.01, [1.0, 2.0, 3.0]))
    pat = read_pattern(p)
    assert len(pat) == 3

    # XML content, wrong extension
    q = tmp_path / "data.bin"
    q.write_text(_xrdml(30.0, 30.2, [1, 2, 3]))
    assert len(read_pattern(q)) == 3


def test_force_format_overrides_extension(tmp_path):
    p = tmp_path / "s.dat"
    p.write_text("40 10\n41 20\n")
    pat = read_pattern(p, fmt="xy")
    assert len(pat) == 2


def test_returns_pattern_data_type(tmp_path):
    p = tmp_path / "s.xy"
    p.write_text("1 1\n2 2\n")
    assert isinstance(read_pattern(p), PatternData)
