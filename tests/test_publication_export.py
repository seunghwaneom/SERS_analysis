from __future__ import annotations

from dataclasses import FrozenInstanceError
from importlib import import_module
from pathlib import Path
import re
import struct
from typing import Literal
from unittest.mock import patch

import matplotlib as mpl
from matplotlib.figure import Figure
from PIL import Image
from pypdf import PdfReader
import pytest



def exporter():
    # Assert the missing API rather than failing test collection on an import.
    from importlib.util import find_spec
    assert find_spec("sers_core.publication_export") is not None
    return import_module("sers_core.publication_export").export_publication_figure


def fixed_page_api():
    module = import_module("sers_core.publication_export")
    return module.FixedPageSpec, module.export_fixed_page_figure


def png_phys(path: Path) -> tuple[int, int, int]:
    payload = path.read_bytes()
    offset = 8
    while offset + 12 <= len(payload):
        size = struct.unpack(">I", payload[offset:offset + 4])[0]
        kind = payload[offset + 4:offset + 8]
        chunk = payload[offset + 8:offset + 8 + size]
        if kind == b"pHYs":
            return struct.unpack(">IIB", chunk)
        offset += size + 12
    raise AssertionError("PNG pHYs chunk missing")


@pytest.mark.parametrize("column,width", [("single", 3.3), ("double", 7.0)])
def test_vector_raster_outputs_and_physical_size(tmp_path: Path, column: Literal["single", "double"], width: float) -> None:
    # Given a real figure and an ambient tight-crop setting.
    export = exporter()
    figure = Figure(figsize=(8, 4))
    figure.subplots().plot([0, 1], [1, 2])
    # When exporting all supported companions.
    with mpl.rc_context({"savefig.bbox": "tight"}):
        paths = export(figure, tmp_path / "panel", formats=("pdf", "png", "svg"), column=column)
    # Then all are genuine formats at fixed physical dimensions.
    assert set(paths) == {"pdf", "png", "svg"}
    pdf = paths["pdf"].read_bytes()
    assert pdf.startswith(b"%PDF")
    media_box = re.search(rb"/MediaBox\s*\[\s*0\s+0\s+([\d.]+)\s+([\d.]+)\s*\]", pdf)
    assert media_box is not None
    assert float(media_box[1]) / 72 == pytest.approx(width)
    assert float(media_box[2]) / 72 == pytest.approx(figure.get_figheight())
    assert b"<svg" in paths["svg"].read_bytes()
    assert paths["png"].read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    with Image.open(paths["png"]) as image:
        assert image.size == (round(width * 300), round(figure.get_figheight() * 300))
        assert min(image.info["dpi"]) >= 300
        assert image.convert("RGBA").getpixel((0, 0)) == (255, 255, 255, 255)


def test_companion_failure_is_atomic_and_manifest_complete(tmp_path: Path) -> None:
    # Given a real first-format renderer and a failing second-format destination.
    export = exporter()
    figure = Figure()
    figure.subplots().plot([0, 1], [1, 2])
    real_save = Figure.savefig

    def save(current, destination, **kwargs):
        if kwargs["format"] == "png":
            Path(destination).write_bytes(b"partial")
            raise OSError("injected companion failure")
        return real_save(current, destination, **kwargs)

    # When the second save fails.
    with patch.object(Figure, "savefig", save), pytest.raises(OSError, match="companion"):
        export(figure, tmp_path / "panel")
    # Then neither partial companions nor staging directories remain.
    assert list(tmp_path.iterdir()) == []


def test_export_preserves_prior_outputs_on_companion_failure(tmp_path: Path) -> None:
    # Given a prior publication.
    export = exporter()
    prior = tmp_path / "panel.pdf"
    prior.write_bytes(b"prior")
    # When rendering fails before promotion.
    with patch.object(Figure, "savefig", side_effect=OSError("save failed")), pytest.raises(OSError):
        export(Figure(), tmp_path / "panel")
    # Then its bytes are unchanged.
    assert prior.read_bytes() == b"prior"
    assert list(tmp_path.iterdir()) == [prior]


def test_publication_export_keeps_arrays_and_gui_canvas(tmp_path: Path) -> None:
    # Given an attached canvas and measured curve.
    export = exporter()
    figure = Figure()
    canvas = figure.canvas
    line, = figure.subplots().plot([0, 1], [2, 3])
    # When exporting without transferring ownership.
    paths = export(figure, tmp_path / "panel")
    # Then companions are complete and source data/canvas survive.
    assert set(paths) == {"pdf", "png"}
    assert figure.canvas is canvas
    assert list(line.get_xdata()) == [0, 1]
    assert list(line.get_ydata()) == [2, 3]


@pytest.mark.parametrize("kwargs", [{"dpi": 160}, {"formats": ("jpg",)}, {"formats": ()}])
def test_invalid_export_options_leave_no_files(tmp_path: Path, kwargs) -> None:
    # Given options outside the publication contract.
    export = exporter()
    # When the export boundary parses them.
    with pytest.raises(ValueError):
        export(Figure(), tmp_path / "panel", **kwargs)
    # Then no output is created.
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    ("width_mm", "height_mm", "expected_pixels"),
    [(85.0, 120.0, (2008, 2835)), (180.0, 145.0, (4252, 3425))],
)
def test_fixed_page_actual_pdf_png_geometry_and_density(
    tmp_path: Path,
    width_mm: float,
    height_mm: float,
    expected_pixels: tuple[int, int],
) -> None:
    # Given a deterministic builder-sized vector figure and an ambient crop.
    FixedPageSpec, export = fixed_page_api()
    spec = FixedPageSpec(width_mm, height_mm)
    figure = Figure(figsize=spec.figsize)
    axis = figure.subplots()
    axis.plot([0, 1], [1, 2], linewidth=0.8, label="fixed")
    axis.set_xlabel("Fixed page")
    axis.legend()
    with mpl.rc_context({"savefig.bbox": "tight", "pdf.compression": 0}):
        paths = export(figure, tmp_path / "fixed", spec)
    # Then PDF remains vector at the declared physical page and PNG is exact.
    assert spec.pixel_size == expected_pixels
    pdf = paths["pdf"].read_bytes()
    media_box = re.search(
        rb"/MediaBox\s*\[\s*0\s+0\s+([\d.]+)\s+([\d.]+)\s*\]", pdf,
    )
    assert media_box is not None
    assert float(media_box[1]) == pytest.approx(width_mm / 25.4 * 72, abs=0.01)
    assert float(media_box[2]) == pytest.approx(height_mm / 25.4 * 72, abs=0.01)
    assert b"/FontFile2" in pdf
    assert "Fixed page" in PdfReader(paths["pdf"]).pages[0].extract_text()
    assert b"/Subtype /Image" not in pdf
    with Image.open(paths["png"]) as image:
        assert image.size == expected_pixels
    assert png_phys(paths["png"]) == (23623, 23623, 1)


@pytest.mark.parametrize(
    ("width_pixels", "height_pixels"),
    [
        (2, 3),
        (7, 11),
        (127, 257),
        (1000, 1001),
        (2008, 2835),
        (4252, 3425),
        (9999, 11),
        (13, 10001),
    ],
)
def test_fixed_page_png_size_is_exact_across_float_canvas_range(
    tmp_path: Path,
    width_pixels: int,
    height_pixels: int,
) -> None:
    # Pixel-derived physical dimensions exercise values that can multiply back
    # just below an integer when Agg converts a float canvas to an int.
    FixedPageSpec, export = fixed_page_api()
    width_mm = width_pixels * 25.4 / 600
    height_mm = height_pixels * 25.4 / 600
    spec = FixedPageSpec(width_mm, height_mm)
    figure = Figure(figsize=spec.figsize)
    paths = export(figure, tmp_path / "range", spec)
    with Image.open(paths["png"]) as image:
        assert image.size == (width_pixels, height_pixels)


def test_fixed_page_spec_is_immutable_and_builder_facing(tmp_path: Path) -> None:
    # Given explicit geometry rather than a width-only preset.
    FixedPageSpec, export = fixed_page_api()
    spec = FixedPageSpec(85, 100)
    assert spec.figsize == pytest.approx((85 / 25.4, 100 / 25.4))
    assert spec.pixel_size == (2008, 2362)
    assert spec.png_density_ppm == 23623
    with pytest.raises(FrozenInstanceError):
        spec.width_mm = 86
    # The helper keeps ordinary publication defaults separate.
    figure = Figure(figsize=spec.figsize)
    export(figure, tmp_path / "fixed", spec)
    assert figure.get_figwidth() == pytest.approx(spec.figsize[0])
    assert figure.get_figheight() == pytest.approx(spec.figsize[1])


@pytest.mark.parametrize(
    "kwargs",
    [
        {"width_mm": 0, "height_mm": 100},
        {"width_mm": -1, "height_mm": 100},
        {"width_mm": float("nan"), "height_mm": 100},
        {"width_mm": float("inf"), "height_mm": 100},
        {"width_mm": 0.01, "height_mm": 100},
        {"width_mm": True, "height_mm": 100},
        {"width_mm": 85, "height_mm": False},
        {"width_mm": 85, "height_mm": float("nan")},
        {"width_mm": 85, "height_mm": float("inf")},
        {"width_mm": 85, "height_mm": 0.01},
    ],
)
def test_fixed_page_rejects_bad_geometry_before_writes(tmp_path: Path, kwargs) -> None:
    FixedPageSpec, _ = fixed_page_api()
    with pytest.raises(ValueError):
        FixedPageSpec(**kwargs)
    assert list(tmp_path.iterdir()) == []


def test_fixed_page_rejects_finite_dimension_that_overflows_pixel_axis() -> None:
    FixedPageSpec, _ = fixed_page_api()
    with pytest.raises(ValueError, match="non-finite pixel axis"):
        FixedPageSpec(float.fromhex("0x1.fffffffffffffp+1023"), 100)


def test_fixed_page_requires_pdf_png_and_nominal_dpi() -> None:
    FixedPageSpec, _ = fixed_page_api()
    with pytest.raises(ValueError):
        FixedPageSpec(85, 100, dpi=300)
    with pytest.raises(ValueError):
        FixedPageSpec(85, 100, dpi=True)
    with pytest.raises(ValueError):
        FixedPageSpec(85, 100, formats=("pdf",))
    with pytest.raises(ValueError):
        FixedPageSpec(85, 100, formats=("pdf", "png", "png"))
    with pytest.raises(ValueError):
        FixedPageSpec(85, 100, formats=("pdf", "png", "jpg"))


def test_fixed_page_render_failure_is_atomic_and_preserves_canvas_data(tmp_path: Path) -> None:
    # Given an attached canvas and source arrays owned by the caller.
    FixedPageSpec, export = fixed_page_api()
    spec = FixedPageSpec(85, 120)
    figure = Figure(figsize=(8, 4))
    canvas = figure.canvas
    line, = figure.subplots().plot([0, 1], [2, 3])
    real_save = Figure.savefig

    def save(current, destination, **kwargs):
        if kwargs["format"] == "png":
            Path(destination).write_bytes(b"partial")
            raise OSError("injected fixed companion failure")
        return real_save(current, destination, **kwargs)

    with patch.object(Figure, "savefig", save), pytest.raises(OSError, match="fixed"):
        export(figure, tmp_path / "fixed", spec)
    assert list(tmp_path.iterdir()) == []
    assert figure.canvas is canvas
    assert tuple(figure.get_size_inches()) == pytest.approx(spec.figsize)
    assert list(line.get_xdata()) == [0, 1]
    assert list(line.get_ydata()) == [2, 3]


def test_fixed_page_promotion_failure_rolls_back_prior_companions(tmp_path: Path) -> None:
    # Given prior companions that must not be replaced by a partial promotion.
    FixedPageSpec, export = fixed_page_api()
    spec = FixedPageSpec(85, 120)
    prior_pdf = tmp_path / "fixed.pdf"
    prior_png = tmp_path / "fixed.png"
    prior_pdf.write_bytes(b"prior-pdf")
    prior_png.write_bytes(b"prior-png")
    real_replace = Path.replace
    calls = 0

    def replace(source, destination):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError("injected fixed promotion failure")
        return real_replace(source, destination)

    with patch.object(Path, "replace", replace), pytest.raises(OSError, match="promotion"):
        export(Figure(figsize=spec.figsize), tmp_path / "fixed", spec)
    assert prior_pdf.read_bytes() == b"prior-pdf"
    assert prior_png.read_bytes() == b"prior-png"
    assert sorted(path.name for path in tmp_path.iterdir()) == ["fixed.pdf", "fixed.png"]
