"""Closed source-free reader for published reviewed C packages (SPEC-API-001).

Also holds the cross-domain and legacy-reader preservation checks.
"""
from __future__ import annotations

import csv
import hashlib
import io
import inspect
import json
import os
from pathlib import Path
import shutil

import pytest

from sers_core import candidate_discovery, fitters, pipeline, publication_export, reporting
from sers_core import io as sers_io
from sers_core import potential_response_reporting as prr
from sers_core import reviewed_a_publication
from sers_core.reporting import LegacyReportManifestView, load_report_manifest
from sers_core.types import canonical_sha256
from tests.test_potential_response_reporting import _reviewed_package_fixture
from tests.test_reviewed_a_package_reader import build_a_package
from tests.test_reviewed_uncertainty_projection import c_v1_view
from tests.test_reviewed_package_io import (
    assert_inside,
    assert_rejected,
    file_access_spy,
    rewrite_manifest,
    snapshot,
)


def build_c_package(directory: Path):
    """Publish one fresh reviewed C package with the existing writer."""
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / "reviewed"
    prepared, data, receipt = _reviewed_package_fixture(destination)
    manifest_path = prr.save_reviewed_potential_response_package(
        prepared, data, receipt, destination,
    )
    return manifest_path, prepared, data, receipt


@pytest.fixture(scope="module")
def published(tmp_path_factory):
    return build_c_package(tmp_path_factory.mktemp("reviewed-c"))


@pytest.fixture(scope="module")
def published_a(tmp_path_factory):
    return build_a_package(tmp_path_factory.mktemp("reviewed-a"))


@pytest.fixture
def package(tmp_path, published):
    """A private copy; the reader is portable, so the copy location is harmless."""
    root = tmp_path / "package"
    shutil.copytree(published[0].parent, root)
    return root


def _reject(root: Path, match: str) -> None:
    assert_rejected(
        prr.load_reviewed_potential_response_package, root,
        prr.PotentialResponseReportError, match,
    )


def test_fresh_c_package_round_trips_from_its_root_without_changing_bytes(published):
    manifest_path, prepared, data, receipt = published
    root = manifest_path.parent
    before = snapshot(root)
    manifest = json.loads(manifest_path.read_bytes())

    view = prr.load_reviewed_potential_response_package(root)

    assert snapshot(root) == before
    assert "domain" not in manifest
    assert view.schema_version == "sers-reviewed-potential-response-package/v2"
    assert view.domain == "C"
    assert view.references.result.sha256 == prepared.result_sha256
    assert view.references.evidence.sha256 == prepared.evidence_sha256
    evidence = view.references.evidence.to_dict()["projection"]
    assert evidence["result_ref"]["sha256"] == view.references.result.sha256
    assert view.receipt == receipt
    assert view.selection == prepared.selection
    assert view.recorded_destination == receipt["destination"]
    assert view.prepared_sha256 == prepared.prepared_sha256
    assert view.prepared_sha256_recomputed is True
    assert view.data_sha256 == data.csv_sha256
    assert view.row_count == data.descriptor["row_count"]
    assert view.matplotlib_version == prepared.spec.matplotlib_version
    expected = {f"figure.{asset.format}": (asset.sha256, asset.byte_length) for asset in prepared.assets}
    expected["plotted-data.csv"] = (data.csv_sha256, data.byte_length)
    summary = (root / "summary_ko.csv").read_bytes()
    assert summary.startswith(b"\xef\xbb\xbf")
    rows = list(csv.DictReader(io.StringIO(summary.decode("utf-8-sig"))))
    assert len(rows) >= data.descriptor["row_count"]
    expected["summary_ko.csv"] = (hashlib.sha256(summary).hexdigest(), len(summary))
    assert {name: (item.sha256, item.byte_length) for name, item in view.assets.items()} == expected
    with pytest.raises(TypeError):
        view.receipt["reviewer"] = "someone else"


@pytest.mark.parametrize("name", ["figure.png", "figure.pdf", "plotted-data.csv", "summary_ko.csv"])
def test_asset_byte_flip_is_rejected_by_name(package, name):
    payload = bytearray((package / name).read_bytes())
    payload[len(payload) // 2] ^= 0x01
    (package / name).write_bytes(bytes(payload))
    _reject(package, f"{name} SHA-256")


@pytest.mark.parametrize("extra", ["notes.txt", "figure.svg", ".reviewed-potential-staging-x"])
def test_unlisted_files_and_directories_are_rejected(package, extra):
    if extra.startswith("."):
        (package / extra).mkdir()
    else:
        (package / extra).write_bytes(b"extra")
    _reject(package, "unlisted entries")


@pytest.mark.parametrize("name", ["plotted-data.csv", "summary_ko.csv"])
def test_missing_asset_is_rejected(package, name):
    (package / name).unlink()
    _reject(package, "missing listed assets")


def test_v2_summary_requires_bom_even_when_rehashed(package):
    path = package / "summary_ko.csv"
    content = path.read_bytes()
    assert content.startswith(b"\xef\xbb\xbf")
    no_bom = content[3:]
    path.write_bytes(no_bom)

    def rehash(manifest):
        asset = next(item for item in manifest["assets"] if item["path"] == path.name)
        asset.update(sha256=hashlib.sha256(no_bom).hexdigest(), byte_length=len(no_bom))

    rewrite_manifest(package, rehash)
    _reject(package, "summary_ko.csv.*BOM")


def test_v2_manifest_without_summary_is_rejected_even_if_inventory_matches(package):
    (package / "summary_ko.csv").unlink()
    rewrite_manifest(
        package,
        lambda manifest: manifest.update(
            assets=[asset for asset in manifest["assets"] if asset["path"] != "summary_ko.csv"]
        ),
    )
    _reject(package, "assets do not list exactly")


def test_v1_package_with_original_machine_bytes_remains_readable(package):
    machine = {name: (package / name).read_bytes() for name in (
        "plotted-data.csv", "figure.pdf", "figure.png",
    )}
    (package / "summary_ko.csv").unlink()

    def legacy(manifest):
        manifest["schema_version"] = "sers-reviewed-potential-response-package/v1"
        manifest["assets"] = [
            asset for asset in manifest["assets"] if asset["path"] != "summary_ko.csv"
        ]

    rewrite_manifest(package, legacy)
    view = prr.load_reviewed_potential_response_package(package)
    assert view.schema_version == "sers-reviewed-potential-response-package/v1"
    assert set(view.assets) == set(machine)
    assert {name: (package / name).read_bytes() for name in machine} == machine


def test_v1_package_does_not_accept_a_relisted_summary(package):
    rewrite_manifest(package, lambda manifest: manifest.update(
        schema_version="sers-reviewed-potential-response-package/v1",
    ))
    _reject(package, "not a supported asset name|assets do not list exactly")


_DELETE = object()


@pytest.mark.parametrize("value", [
    "sers-reviewed-potential-response-package/v3",
    _DELETE,
    None,
    1,
    " sers-reviewed-potential-response-package/v1",
    "sers-reviewed-potential-response-package/v1 ",
    "sers-reviewed-potential-response-package/v2 ",
    "sers-reviewed-a-package/v1",
])
def test_unknown_package_versions_are_rejected_without_fallback(package, monkeypatch, value):
    def mutate(manifest):
        if value is _DELETE:
            del manifest["schema_version"]
        else:
            manifest["schema_version"] = value
    rewrite_manifest(package, mutate)
    fallbacks = []
    for owner, name in (
        (reporting, "load_report_manifest"),
        (prr, "load_potential_response_report"),
        (reviewed_a_publication, "load_reviewed_a_package"),
    ):
        monkeypatch.setattr(owner, name, lambda *a, **k: fallbacks.append(a))
    _reject(package, "Unsupported reviewed C package schema_version")
    assert fallbacks == []


@pytest.mark.parametrize("domain", ["A", None, "c"])
def test_receipt_domain_must_be_c(package, domain):
    rewrite_manifest(package, lambda m: m["receipt"].update(domain=domain))
    _reject(package, "receipt.domain must be 'C'")


def test_top_level_domain_key_is_unknown_for_c(package):
    rewrite_manifest(package, lambda m: m.update(domain="C"))
    _reject(package, "unknown fields")


def test_cross_domain_packages_are_rejected_both_ways(published, published_a):
    with pytest.raises(prr.PotentialResponseReportError, match="Unsupported reviewed C package"):
        prr.load_reviewed_potential_response_package(published_a[0].parent)
    with pytest.raises(ValueError, match="Unsupported reviewed A package"):
        reviewed_a_publication.load_reviewed_a_package(published[0].parent)


@pytest.mark.parametrize("location", [
    (), ("receipt",), ("assets", 0), ("prepared",), ("prepared", "spec"),
    ("prepared", "spec", "page"), ("prepared", "assets", 0), ("data",), ("references",),
])
def test_unknown_fields_are_rejected_at_every_level(package, location):
    def mutate(manifest):
        target = manifest
        for part in location:
            target = target[part]
        target["extra"] = None
    rewrite_manifest(package, mutate)
    _reject(package, "unknown fields|prepared.selection is invalid")


def test_unknown_selection_field_is_rejected(package):
    rewrite_manifest(package, lambda m: m["prepared"]["selection"].update(extra=None))
    _reject(package, "prepared.selection is invalid")


def test_unknown_field_inside_an_embedded_reference_is_rejected(package):
    rewrite_manifest(package, lambda m: m["references"]["evidence"].update(extra=None))
    _reject(package, "references.evidence is invalid")


def test_non_finite_manifest_text_is_rejected(package):
    raw = (package / "manifest.json").read_bytes()
    marker = b'"row_count":'
    start = raw.index(marker) + len(marker)
    end = start
    while raw[end:end + 1].isdigit():
        end += 1
    (package / "manifest.json").write_bytes(raw[:start] + b"Infinity" + raw[end:])
    _reject(package, "non-finite")


@pytest.mark.parametrize(("mutate", "match"), [
    (lambda m: m["assets"][0].update(byte_length=True), r"assets\[0\].byte_length"),
    (lambda m: m["prepared"]["spec"]["page"].update(dpi=True), "page.dpi"),
    (lambda m: m["data"].update(row_count=1.0), "data.row_count"),
    (lambda m: m["prepared"]["spec"].update(font_size_pt=True), "font_size_pt"),
])
def test_bool_and_float_are_not_accepted_as_integers(package, mutate, match):
    rewrite_manifest(package, mutate)
    _reject(package, match)


def test_duplicate_key_is_rejected(package):
    raw = (package / "manifest.json").read_bytes()
    (package / "manifest.json").write_bytes(b'{"schema_version":"x",' + raw[1:])
    _reject(package, "duplicate key")


def test_semantically_equal_non_canonical_bytes_are_rejected(package):
    manifest = json.loads((package / "manifest.json").read_bytes())
    (package / "manifest.json").write_bytes(json.dumps(manifest, indent=2).encode("utf-8"))
    _reject(package, "not canonical")


@pytest.mark.parametrize(("mutate", "match"), [
    (lambda m: m["receipt"].update(data_sha256="0" * 64), "receipt.data_sha256"),
    (lambda m: m["receipt"].update(evidence_sha256="0" * 64), "receipt.evidence_sha256"),
    (lambda m: m["data"].update(result_sha256="0" * 64), "data.result_sha256"),
    (lambda m: m["data"]["selection"].update(model_id="S"), "data.selection"),
    (lambda m: m["prepared"]["assets"][0].update(byte_length=1), "prepared"),
    (lambda m: m["data"].update(byte_length=1), "differs from data"),
    (lambda m: m["references"]["result"].update(sha256="0" * 64), "references.result is invalid"),
    (lambda m: m["prepared"]["spec"].update(layout_revision="other/v1"), "layout_revision"),
    (lambda m: m["prepared"]["spec"].update(renderer_version="0.0"), "renderer_version"),
    (lambda m: m["prepared"]["spec"]["page"].update(pixel_width=1), "fixed-page geometry"),
    (lambda m: m["prepared"]["spec"].update(minimum_font_size_pt=6.0), "type and line policy"),
])
def test_cross_field_bindings_are_enforced(package, mutate, match):
    rewrite_manifest(package, mutate)
    _reject(package, match)


def test_c_prepared_seal_is_recomputed(package):
    # A consistent substitution passes every equality but not the recomputed seal.
    forged = hashlib.sha256(b"forged").hexdigest()

    def mutate(manifest):
        for owner in (manifest["prepared"], manifest["data"], manifest["receipt"]):
            owner["prepared_sha256"] = forged
    rewrite_manifest(package, mutate)
    _reject(package, "does not match its metadata")


def test_recorded_seal_matches_the_writer_metadata(published):
    manifest = json.loads(published[0].read_bytes())
    prepared = dict(manifest["prepared"])
    recorded = prepared.pop("prepared_sha256")
    assert canonical_sha256(prepared) == recorded == published[1].prepared_sha256


def test_matplotlib_version_is_reported_not_pinned(package):
    def mutate(manifest):
        spec = manifest["prepared"]["spec"]
        spec["matplotlib_version"] = spec["renderer_version"] = "0.0.historical"
        sealed = {k: v for k, v in manifest["prepared"].items() if k != "prepared_sha256"}
        digest = canonical_sha256(sealed)
        for owner in (manifest["prepared"], manifest["data"], manifest["receipt"]):
            owner["prepared_sha256"] = digest
    rewrite_manifest(package, mutate)
    assert prr.load_reviewed_potential_response_package(package).matplotlib_version == "0.0.historical"


@pytest.mark.parametrize("value", ["", "   ", 7])
def test_writer_text_rule_for_reviewer_is_preserved(package, value):
    # The C writer rejects blank reviewer text (unlike A), so the reader does too.
    rewrite_manifest(package, lambda m: m["receipt"].update(reviewer=value))
    _reject(package, "non-blank text or null")


def test_unsupported_data_descriptor_version_is_rejected(package):
    rewrite_manifest(
        package,
        lambda m: m["data"].update(schema_version="sers-reviewed-potential-response-data/v3"),
    )
    _reject(package, "data descriptor schema_version")


def test_writer_data_descriptor_is_the_current_reader_literal(published):
    # The reader literal is frozen independently of the writer tuple; they must
    # agree for the version the writer emits.
    version = prr._REVIEWED_DATA_SCHEMA_VERSION
    assert version == "sers-reviewed-potential-response-data/v2"
    assert prr._C_PACKAGE_DATA_DESCRIPTORS[version][1] == prr._REVIEWED_DATA_COLUMNS
    assert set(prr._C_PACKAGE_DATA_DESCRIPTORS) == {
        "sers-reviewed-potential-response-data/v1",
        "sers-reviewed-potential-response-data/v2",
    }
    view = prr.load_reviewed_potential_response_package(published[0].parent)
    manifest = json.loads(published[0].read_bytes())
    assert manifest["data"]["schema_version"] == version
    assert manifest["data"]["columns"] == list(prr._REVIEWED_DATA_COLUMNS)
    assert view.data_sha256 == published[2].csv_sha256


def test_data_descriptor_columns_must_match_the_csv_header(package):
    # A v1 descriptor paired with v2 bytes keeps every digest binding intact;
    # only the header check can reject it.
    version = "sers-reviewed-potential-response-data/v1"
    rewrite_manifest(
        package,
        lambda m: m["data"].update(
            schema_version=version,
            columns=list(prr._C_PACKAGE_DATA_DESCRIPTORS[version][1]),
        ),
    )
    _reject(package, "header differs from data.columns")


def test_v1_data_package_remains_accepted(package):
    # Rebuild the package as a v1 writer would have emitted it: v1 CSV bytes,
    # v1 descriptor, and every digest that binds the CSV.
    version = "sers-reviewed-potential-response-data/v1"
    data_path = package / "plotted-data.csv"
    v1_bytes = c_v1_view(data_path.read_bytes())
    data_path.write_bytes(v1_bytes)
    digest = hashlib.sha256(v1_bytes).hexdigest()

    def mutate(manifest):
        manifest["data"].update(
            schema_version=version,
            columns=list(prr._C_PACKAGE_DATA_DESCRIPTORS[version][1]),
            sha256=digest,
            byte_length=len(v1_bytes),
        )
        manifest["receipt"]["data_sha256"] = digest
        for asset in manifest["assets"]:
            if asset["path"] == "plotted-data.csv":
                asset.update(sha256=digest, byte_length=len(v1_bytes))

    rewrite_manifest(package, mutate)
    view = prr.load_reviewed_potential_response_package(package)
    assert view.data_sha256 == digest
    assert v1_bytes.split(b"\r\n", 1)[0].decode("utf-8").split(",") == list(
        prr._C_PACKAGE_DATA_DESCRIPTORS[version][1]
    )


def test_moved_package_reports_recorded_destination(published, tmp_path):
    moved = tmp_path / "elsewhere" / "moved-package"
    moved.parent.mkdir()
    shutil.copytree(published[0].parent, tmp_path / "staging")
    (tmp_path / "staging").rename(moved)
    view = prr.load_reviewed_potential_response_package(moved)
    assert view.recorded_destination == published[3]["destination"]
    assert view.recorded_destination != str(moved.resolve())


def _forbid_module_functions(monkeypatch, module, calls):
    for name, value in vars(module).items():
        if inspect.isfunction(value) and value.__module__ == module.__name__:
            monkeypatch.setattr(
                module, name,
                lambda *a, _name=f"{module.__name__}.{name}", **k: calls.append(_name),
            )


def test_reader_is_source_free_and_touches_only_the_package(package, monkeypatch):
    prr.load_reviewed_potential_response_package(package)  # warm lazy imports
    calls: list[str] = []
    for module in (sers_io, fitters, pipeline, candidate_discovery):
        _forbid_module_functions(monkeypatch, module, calls)
    for owner, name in (
        (publication_export, "export_fixed_page_figure"),
        (prr, "export_fixed_page_figure"),
        (prr, "prepare_potential_response_figure"),
        (prr, "prepare_potential_response_figure_data"),
        (prr, "build_potential_response_figures"),
        (prr, "build_c_references"),
        (prr, "load_potential_response_report"),
        (prr, "save_reviewed_potential_response_package"),
        (reporting, "load_report_manifest"),
    ):
        monkeypatch.setattr(owner, name, lambda *a, _name=name, **k: calls.append(_name))
    with file_access_spy(monkeypatch) as seen:
        view = prr.load_reviewed_potential_response_package(package)
    assert view.domain == "C"
    assert calls == []
    assert_inside(seen, package)


@pytest.mark.parametrize("path", [
    "../figure.png", "sub/figure.png", "C:\\x\\figure.png", "FIGURE.png", "duplicate",
])
def test_unsafe_or_renamed_asset_paths_are_rejected_without_outside_reads(
    package, monkeypatch, path,
):
    shutil.copyfile(package / "figure.png", package.parent / "figure.png")

    def mutate(manifest):
        index = next(i for i, a in enumerate(manifest["assets"]) if a["path"] == "figure.png")
        if path == "duplicate":
            manifest["assets"].append(dict(manifest["assets"][index]))
        else:
            manifest["assets"][index]["path"] = path
    rewrite_manifest(package, mutate)
    with file_access_spy(monkeypatch) as seen:
        _reject(package, "unsafe path|not a supported asset name|more than once")
    assert all(Path(item).name != "figure.png" or Path(item).parent == package for item in seen)


def _symlink(link: Path, target: Path, *, directory: bool = False) -> None:
    try:
        os.symlink(target, link, target_is_directory=directory)
    except (OSError, NotImplementedError) as error:
        pytest.skip(f"NOT RUN: symlink creation is unavailable here ({error}).")


@pytest.mark.parametrize("name", ["figure.png", "manifest.json"])
def test_symlinked_members_are_rejected(package, tmp_path, name):
    outside = tmp_path / f"outside-{name}"
    shutil.copyfile(package / name, outside)
    (package / name).unlink()
    _symlink(package / name, outside)
    _reject(package, "not a link")


def test_symlinked_package_root_is_rejected(package, tmp_path):
    link = tmp_path / "linked-package"
    _symlink(link, package, directory=True)
    with pytest.raises(prr.PotentialResponseReportError, match="ordinary directory"):
        prr.load_reviewed_potential_response_package(link)


# Legacy reader preservation (REQ-E-5): the existing entry points keep their
# own results and errors and never delegate to the reviewed package readers.

def test_schema_less_v1_report_is_still_a_read_only_legacy_view(tmp_path):
    fixture = (
        b'{\n  "base_dir": "D:/legacy/source",\n'
        b'  "output_dir": "D:/legacy/report",\n'
        b'  "peak_mode": "single",\n  "selected_roi": [2210.0, 2250.0]\n}\n'
    )
    path = tmp_path / "summary_manifest.json"
    path.write_bytes(fixture)
    loaded = load_report_manifest(path)
    assert isinstance(loaded, LegacyReportManifestView)
    assert loaded.is_legacy is True
    assert loaded.publishable is False
    with pytest.raises(TypeError):
        loaded["peak_mode"] = "dual"
    assert path.read_bytes() == fixture


def test_legacy_readers_keep_rejecting_reviewed_packages_without_delegation(
    published, published_a, monkeypatch,
):
    delegated = []
    monkeypatch.setattr(
        reviewed_a_publication, "load_reviewed_a_package", lambda *a: delegated.append(a),
    )
    monkeypatch.setattr(
        prr, "load_reviewed_potential_response_package", lambda *a: delegated.append(a),
    )
    with pytest.raises(ValueError, match="Unsupported report manifest schema_version"):
        load_report_manifest(published_a[0])
    # Baseline captured before the reviewed readers existed:
    # PotentialResponseReportError("Potential-response manifest has unknown field data.")
    with pytest.raises(prr.PotentialResponseReportError, match="manifest has unknown field"):
        prr.load_potential_response_report(published[0].parent)
    assert delegated == []


def test_out_of_range_number_is_rejected_with_the_c_error_type(package):
    raw = (package / "manifest.json").read_bytes()
    marker = b'"columns":["source_id"'
    assert raw.count(marker) == 1
    (package / "manifest.json").write_bytes(raw.replace(marker, b'"columns":[1e400', 1))
    _reject(package, "non-finite")
