"""Real center exports retain ownership and atomic companion publication."""
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
import numpy as np
from PIL import Image
import pytest

from sers_core import plotting, reporting
from tests.test_joint_peak_plotting import joint_result
from tests.test_reporting import _staged_reporting_result


def snapshot(directory):
    return {p.relative_to(directory).as_posix(): p.read_bytes()
            for p in directory.rglob("*") if p.is_file()}


def test_generic_report_retains_center_captions_after_temp_cleanup(tmp_path, monkeypatch):
    result = _staged_reporting_result(str(tmp_path / "source.asc"))
    output = tmp_path / "report"
    captions = {}
    exported = {}
    iterator = plotting.iter_staged_center_voltage_figures
    exporter = reporting.export_staged_center_voltage_plots

    def tracking(*args, **kwargs):
        for key, figure in iterator(*args, **kwargs):
            captions[key] = "\n".join(text.get_text() for text in figure.texts)
            yield key, figure

    def exporting(*args, **kwargs):
        paths = exporter(*args, **kwargs)
        directory = next(iter(paths.values())).parent
        exported["directory"] = directory
        exported["metadata"] = (directory / plotting.CENTER_VOLTAGE_MANIFEST_FILENAME).read_bytes()
        exported["paths"] = paths
        return paths

    monkeypatch.setattr(plotting, "iter_staged_center_voltage_figures", tracking)
    monkeypatch.setattr(reporting, "export_staged_center_voltage_plots", exporting)
    reporting.all_data_summary_to_png(result, output)
    assert not exported["directory"].exists()
    assert not list(tmp_path.glob(".report.*"))
    loaded = reporting.load_report_manifest(output / "summary_manifest.json")
    assets = {asset["path"]: asset for asset in loaded["assets"]}
    metadata_path = "assets/center_voltage/" + plotting.CENTER_VOLTAGE_MANIFEST_FILENAME
    assert metadata_path in assets
    sidecar = output / metadata_path
    assert sidecar.read_bytes() == exported["metadata"]
    descriptor = assets[metadata_path]
    assert descriptor["sha256"] == hashlib.sha256(sidecar.read_bytes()).hexdigest()
    assert descriptor["byte_size"] == sidecar.stat().st_size
    metadata = json.loads(sidecar.read_text(encoding="utf-8"))
    assert captions and all(captions.values())
    assert {(asset["region_id"], asset["component_id"], asset["format"])
            for asset in metadata["assets"]} == {
                (*key, extension) for key in captions for extension in ("png", "pdf")}
    for asset in metadata["assets"]:
        key = (asset["region_id"], asset["component_id"])
        assert asset["caption"] == captions[key]
        assert asset["path"] == exported["paths"][key].with_suffix("." + asset["format"]).name
        image = sidecar.parent / asset["path"]
        report_asset = assets[image.relative_to(output).as_posix()]
        assert asset["sha256"] == report_asset["sha256"] == hashlib.sha256(image.read_bytes()).hexdigest()
        assert asset["byte_size"] == report_asset["byte_size"] == image.stat().st_size
    assert plotting._load_center_voltage_manifest(sidecar.parent) is not None
    # The public loader must protect the caption metadata, not merely copy it.
    original = sidecar.read_bytes()
    try:
        sidecar.write_bytes(original.replace(b'"caption"', b'"captioN"', 1))
        with pytest.raises(ValueError, match="sha256 does not match"):
            reporting.load_report_manifest(output / "summary_manifest.json")
    finally:
        sidecar.write_bytes(original)


def test_center_export_real_companions_and_manifest(tmp_path, monkeypatch):
    result = joint_result()
    before = set(plt.get_fignums())
    captions = {}
    expected_arrays = {}
    iterator = plotting.iter_staged_center_voltage_figures
    exporter = plotting.export_publication_figure

    def arrays(figure):
        return [np.asarray(values).copy() for axis in figure.axes
                for values in (*[line.get_xydata() for line in axis.lines],
                               *[collection.get_offsets() for collection in axis.collections])]

    def tracking(*args, **kwargs):
        for key, figure in iterator(*args, **kwargs):
            captions[key] = "\n".join(text.get_text() for text in figure.texts)
            expected_arrays[id(figure)] = arrays(figure)
            yield key, figure

    def exporting(figure, *args, **kwargs):
        paths = exporter(figure, *args, **kwargs)
        for actual, expected in zip(arrays(figure), expected_arrays[id(figure)], strict=True):
            np.testing.assert_array_equal(actual, expected)
        canvas = FigureCanvasAgg(figure)
        canvas.draw()
        renderer = canvas.get_renderer()
        for axis in figure.axes:
            texts = [axis.title, axis.xaxis.label, axis.yaxis.label]
            # Locators also allocate ticks outside the view; those are not drawn.
            for coordinate in (axis.xaxis, axis.yaxis):
                low, high = sorted(coordinate.get_view_interval())
                texts.extend(tick.label1 for tick in coordinate.get_major_ticks()
                             if low <= tick.get_loc() <= high)
            for text in texts:
                if text.get_visible() and text.get_text():
                    assert text.get_fontsize() >= 7
                    assert figure.bbox.contains(*text.get_window_extent(renderer).get_points()[0])
                    assert figure.bbox.contains(*text.get_window_extent(renderer).get_points()[1])
            for legend in figure.legends:
                bounds = legend.get_window_extent(renderer)
                assert figure.bbox.contains(*bounds.get_points()[0])
                assert figure.bbox.contains(*bounds.get_points()[1])
                assert not bounds.overlaps(axis.get_window_extent(renderer))
        return paths

    monkeypatch.setattr(plotting, "iter_staged_center_voltage_figures", tracking)
    monkeypatch.setattr(plotting, "export_publication_figure", exporting)
    paths = plotting.export_staged_center_voltage_plots(result, tmp_path / "plots")
    assert set(paths) == {(r.region.region_id, c.component_id)
                          for r in result.region_results for c in r.fits[0].components}
    manifest = json.loads((tmp_path / "plots" / plotting.CENTER_VOLTAGE_MANIFEST_FILENAME).read_text(encoding="utf-8"))
    assets = {a["path"]: a for a in manifest["assets"]}
    for (region, component), png in paths.items():
        assert png.name == f"all_{region}_{component}_voltage.png"
        pdf = png.with_suffix(".pdf")
        with Image.open(png) as image:
            dpi = image.info["dpi"]
        assert pdf.exists() and min(dpi) >= 300, f"PDF exists={pdf.exists()}, PNG dpi={dpi}"
        assert pdf.read_bytes().startswith(b"%PDF-")
        with Image.open(png) as image:
            assert image.size == (2100, 1440)
        for path in (png, pdf):
            asset = assets[path.name]
            assert asset["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
            assert asset["byte_size"] == path.stat().st_size
            assert asset["format"] == path.suffix[1:]
            assert asset["caption"] == captions[(region, component)]
    assert set(assets) == {p.with_suffix(ext).name for p in paths.values() for ext in (".png", ".pdf")}
    assert plotting._load_center_voltage_manifest(tmp_path / "plots") is not None
    assert set(plt.get_fignums()) == before
    assert not list(tmp_path.glob(".plots.*"))


@pytest.mark.parametrize("ownership", ["unowned", "modified", "legacy"])
def test_pdf_collision_preserves_entire_destination(tmp_path, ownership):
    result = joint_result()
    directory = tmp_path / "plots"
    paths = plotting.export_staged_center_voltage_plots(result, directory)
    manifest_path = directory / plotting.CENTER_VOLTAGE_MANIFEST_FILENAME
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    pdf = next(iter(paths.values())).with_suffix(".pdf")
    if ownership in ("unowned", "legacy"):
        manifest["assets"] = [a for a in manifest["assets"] if not a["path"].endswith(".pdf")]
        for asset in manifest["assets"]:
            asset.pop("format", None)
        manifest_path.write_text(json.dumps(manifest))
        assert plotting._load_center_voltage_manifest(directory) is not None
    if ownership != "legacy":
        pdf.write_bytes(b"user-owned PDF")
    before = snapshot(directory)
    with pytest.raises(ValueError, match="collision|changed"):
        plotting.export_staged_center_voltage_plots(result, directory)
    assert snapshot(directory) == before
    assert not list(tmp_path.glob(".plots.*"))


@pytest.mark.parametrize("modified", [False, True])
def test_stale_pdf_cleanup_requires_matching_hash(tmp_path, modified):
    result = joint_result()
    directory = tmp_path / "plots"
    paths = plotting.export_staged_center_voltage_plots(result, directory)
    pdf = next(iter(paths.values())).with_suffix(".pdf")
    if modified:
        pdf.write_bytes(b"edited companion")
    plotting.export_staged_center_voltage_plots(result, directory, group="new")
    assert pdf.exists() == modified
    if modified:
        assert pdf.read_bytes() == b"edited companion"
    assert not list(tmp_path.glob(".plots.*"))


@pytest.mark.parametrize("failure", ["second-format", "cancel", "promotion"])
def test_companion_failure_restores_whole_destination(tmp_path, monkeypatch, failure):
    result = joint_result()
    directory = tmp_path / "plots"
    plotting.export_staged_center_voltage_plots(result, directory)
    (directory / "keep.txt").write_bytes(b"unrelated")
    before = snapshot(directory)
    save = Figure.savefig
    cancelled = False
    formats = []

    def saving(figure, filename, **kwargs):
        nonlocal cancelled
        formats.append(kwargs["format"])
        if failure == "second-format" and len(formats) == 2:
            raise OSError("second format failed")
        saved = save(figure, filename, **kwargs)
        if failure == "cancel":
            cancelled = True
        return saved

    original_replace = plotting.os.replace

    def replacing(source, target):
        if failure == "promotion" and Path(source).name.startswith(".plots.staging-"):
            raise OSError("promotion failed")
        return original_replace(source, target)

    monkeypatch.setattr(Figure, "savefig", saving)
    monkeypatch.setattr(plotting.os, "replace", replacing)
    with pytest.raises((OSError, RuntimeError), match="failed|cancel"):
        plotting.export_staged_center_voltage_plots(result, directory, cancel_check=lambda: cancelled)
    assert formats[0] == "pdf"
    if failure == "second-format":
        assert formats == ["pdf", "png"]
    assert snapshot(directory) == before
    assert not list(tmp_path.glob(".plots.*"))


def test_legacy_png_manifest_upgrades_without_pdf(tmp_path):
    result = joint_result()
    directory = tmp_path / "plots"
    paths = plotting.export_staged_center_voltage_plots(result, directory)
    manifest_path = directory / plotting.CENTER_VOLTAGE_MANIFEST_FILENAME
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["assets"] = [a for a in manifest["assets"] if a["path"].endswith(".png")]
    for asset in manifest["assets"]:
        asset.pop("format", None)
    manifest_path.write_text(json.dumps(manifest))
    for png in paths.values():
        png.with_suffix(".pdf").unlink()
    assert plotting.export_staged_center_voltage_plots(result, directory) == paths
    assert all(p.with_suffix(".pdf").is_file() for p in paths.values())


@pytest.mark.parametrize("name, format", [("unrelated.pdf", "pdf"), ("../x_voltage.pdf", "pdf"),
                                          ("x_voltage.pdf", "png"), ("x_voltage.exe", "exe")])
def test_manifest_rejects_invalid_filename_or_format(tmp_path, name, format):
    (tmp_path / plotting.CENTER_VOLTAGE_MANIFEST_FILENAME).write_text(json.dumps({
        "schema_version": plotting.CENTER_VOLTAGE_MANIFEST_SCHEMA_VERSION,
        "type": "center_voltage_plots", "assets": [
            {"path": name, "format": format, "sha256": "a" * 64, "byte_size": 1}]}))
    with pytest.raises(ValueError):
        plotting._load_center_voltage_manifest(tmp_path)
