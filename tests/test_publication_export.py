from __future__ import annotations

from importlib import import_module
from pathlib import Path
import re
from typing import Literal
from unittest.mock import patch

import matplotlib as mpl
from matplotlib.figure import Figure
from PIL import Image
import pytest



def exporter():
    # Assert the missing API rather than failing test collection on an import.
    from importlib.util import find_spec
    assert find_spec("sers_core.publication_export") is not None
    return import_module("sers_core.publication_export").export_publication_figure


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
