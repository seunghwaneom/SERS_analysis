import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pytest

from sers_core.spot_combination import build_total_spot_sum_figure, export_total_spot_sum
from sers_core.types import SpectralRecord


def total_records() -> list[SpectralRecord]:
    return [SpectralRecord(
        str(Path("C:/fixture/total") / f"{spot}_{voltage}.asc"), None, voltage, 0,
        "total", spot, np.array([0., 1., 2.]), np.array([1., 2., 3.]) * (index + 1) * (voltage + 2),
        {"is_voltage_applied": True, "voltage_kind": "applied", "sha256": "b" * 64},
    ) for voltage in (-1., 0., 1.) for index, spot in enumerate("ABCD")]


def test_total_figure_has_exact_voltage_sums() -> None:
    # Given
    records = total_records()
    # When
    figure = build_total_spot_sum_figure(records, include_sources=True)
    # Then
    assert len(figure.axes) == 1
    lines = figure.axes[0].lines
    totals = [line for line in lines if line.get_gid().startswith("total:")]
    sources = [line for line in lines if line.get_gid().startswith("source:")]
    assert len(totals) == 3
    assert len(sources) == 12
    for line, factor in zip(totals, (1, 2, 3), strict=True):
        np.testing.assert_array_equal(line.get_xdata(), [0, 1, 2])
        np.testing.assert_array_equal(line.get_ydata(), np.array([10, 20, 30]) * factor)
    assert len({tuple(line.get_color()) for line in totals}) == 3
    assert max(line.get_linewidth() for line in sources) < min(line.get_linewidth() for line in totals)
    assert "a.u." not in figure.axes[0].get_ylabel()
    assert "unknown" in figure.axes[0].get_ylabel()
    figure.canvas.draw()


def test_total_export_matches_rendered_arrays(tmp_path: Path) -> None:
    # Given
    records = total_records()
    expected = build_total_spot_sum_figure(records).axes[0].lines
    destination = tmp_path / "export"
    # When
    export_total_spot_sum(records, destination)
    # Then
    with (destination / "raw.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.reader(stream))
    values = np.asarray(rows[1:], dtype=float)
    for index, line in enumerate(expected):
        np.testing.assert_array_equal(values[:, 0], line.get_xdata())
        np.testing.assert_array_equal(values[:, index + 1], line.get_ydata())
    payload = json.loads((destination / "provenance.json").read_text(encoding="utf-8"))
    assert {member["filepath"] for c in payload["conditions"] for member in c["members"]} == {r.filepath for r in records}
    assert {member["sha256"] for c in payload["conditions"] for member in c["members"]} == {"b" * 64}
    assert (destination / "raw.png").read_bytes().startswith(b"\x89PNG")
    assert (destination / "raw.pdf").read_bytes().startswith(b"%PDF")


def test_total_export_refuses_existing_destination(tmp_path: Path) -> None:
    # Given
    sentinel = tmp_path / "raw.png"
    sentinel.write_bytes(b"existing")
    # When / Then
    with pytest.raises(FileExistsError):
        export_total_spot_sum(total_records(), tmp_path)
    assert sentinel.read_bytes() == b"existing"


def test_total_figure_accepts_publication_style() -> None:
    # Given
    from sers_core.visuals import PublicationStyle
    style = PublicationStyle(column="single", font_size=8.)
    # When
    figure = build_total_spot_sum_figure(total_records(), style=style)
    # Then
    np.testing.assert_array_equal(figure.get_size_inches(), style.figsize)
    assert figure.axes[0].xaxis.label.get_fontsize() == 8.


def test_total_export_preserves_condition_native_grids(tmp_path: Path) -> None:
    # Given
    from dataclasses import replace
    records = [replace(r, wavenumbers=r.wavenumbers + r.voltage * .25) for r in total_records()]
    expected = build_total_spot_sum_figure(records).axes[0].lines
    # When
    export_total_spot_sum(records, tmp_path / "native")
    # Then
    with (tmp_path / "native" / "raw.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.reader(stream))[1:]
    for index, line in enumerate(expected):
        present = [(float(row[0]), float(row[index + 1])) for row in rows if row[index + 1]]
        np.testing.assert_array_equal(np.asarray(present)[:, 0], line.get_xdata())
        np.testing.assert_array_equal(np.asarray(present)[:, 1], line.get_ydata())
