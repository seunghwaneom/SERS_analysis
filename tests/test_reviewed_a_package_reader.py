"""Closed source-free reader for published reviewed A packages (SPEC-API-001)."""
from __future__ import annotations

import hashlib
import inspect
import json
import os
from pathlib import Path
import shutil

import pytest

from sers_core import candidate_discovery, fitters, pipeline, publication_export, reporting
from sers_core import io as sers_io
from sers_core import potential_response_reporting
from sers_core import reviewed_a_publication as api
from sers_core.publication_export import FixedPageSpec
from sers_core.reporting import build_a_references
from tests.test_reporting import _a_reference_result
from tests.test_reviewed_a_publication import _receipt, _selection
from tests.test_reviewed_uncertainty_projection import a_v1_view
from tests.test_reviewed_package_io import (
    assert_inside,
    assert_rejected,
    file_access_spy,
    rewrite_manifest,
    snapshot,
)


def build_a_package(directory: Path):
    """Publish one fresh reviewed A package with the existing writer."""
    directory.mkdir(parents=True, exist_ok=True)
    result = _a_reference_result(str(directory / "source.asc"))
    prepared = api.prepare_a_figure(
        result, build_a_references(result),
        _selection(api, result, "native_fit_residual"), FixedPageSpec(180, 180),
    )
    data = api.prepare_a_figure_data(prepared)
    destination = directory / "reviewed"
    receipt = _receipt(prepared, data, destination)
    manifest_path = api.save_reviewed_a_package(prepared, data, receipt, destination)
    return manifest_path, prepared, data, receipt


@pytest.fixture(scope="module")
def published(tmp_path_factory):
    return build_a_package(tmp_path_factory.mktemp("reviewed-a"))


@pytest.fixture
def package(tmp_path, published):
    """A private copy; the reader is portable, so the copy location is harmless."""
    root = tmp_path / "package"
    shutil.copytree(published[0].parent, root)
    return root


@pytest.fixture
def historical_v1(package):
    # Reconstruct the exact pre-v2 writer inventory/manifest without touching
    # any machine asset, descriptor, receipt or prepared figure bytes.
    (package / "summary_ko.csv").unlink()
    def restore_v1(manifest):
        manifest["schema_version"] = "sers-reviewed-a-package/v1"
        manifest["assets"] = [
            asset for asset in manifest["assets"] if asset["path"] != "summary_ko.csv"
        ]
    rewrite_manifest(package, restore_v1)
    return package


def _reject(root: Path, match: str) -> None:
    assert_rejected(api.load_reviewed_a_package, root, ValueError, match)


def test_fresh_a_package_round_trips_from_its_root_without_changing_bytes(published):
    manifest_path, prepared, data, receipt = published
    root = manifest_path.parent
    before = snapshot(root)

    view = api.load_reviewed_a_package(root)

    assert snapshot(root) == before
    assert view.schema_version == "sers-reviewed-a-package/v2"
    assert view.domain == "A"
    assert view.references.result.sha256 == prepared.result_ref.sha256
    assert view.references.evidence.sha256 == prepared.evidence_ref.sha256
    assert view.receipt == receipt
    assert view.selection == prepared.selection
    assert view.recorded_destination == receipt["destination"]
    assert view.prepared_sha256 == prepared.prepared_sha256
    assert view.prepared_sha256_recomputed is False
    assert view.data_sha256 == data.csv_sha256
    assert view.row_count == len(prepared.rows)
    assert view.matplotlib_version == json.loads(manifest_path.read_bytes())["spec"]["matplotlib_version"]
    expected = {f"figure.{asset.format}": (asset.sha256, asset.byte_length) for asset in prepared.assets}
    expected["plotted-data.csv"] = (data.csv_sha256, data.byte_length)
    summary = (root / "summary_ko.csv").read_bytes()
    assert summary.startswith(b"\xef\xbb\xbf")
    expected["summary_ko.csv"] = (hashlib.sha256(summary).hexdigest(), len(summary))
    assert {name: (item.sha256, item.byte_length) for name, item in view.assets.items()} == expected
    with pytest.raises(TypeError):
        view.receipt["reviewer"] = "someone else"
    with pytest.raises(AttributeError):
        view.domain = "C"


def test_manifest_path_is_not_a_package_root(published):
    with pytest.raises(ValueError, match="ordinary directory"):
        api.load_reviewed_a_package(published[0])


def test_historical_v2_summary_unit_labels_are_read_without_reprojection(package, monkeypatch):
    # Given: the historical v2 count-labelled display companion, with its original binding.
    summary_path = package / "summary_ko.csv"
    payload = summary_path.read_bytes()
    historical_labels = {
        "observed": "관측 (counts)",
        "model": "모델 (counts)",
        "residual": "잔차 (counts)",
        "component": "성분 신호 (counts)",
    }
    for series, historical_label in historical_labels.items():
        payload = payload.replace(
            api._A_SUMMARY_SERIES[series][0].encode("utf-8"),
            historical_label.encode("utf-8"),
        )
    summary_path.write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()

    def rebind(manifest):
        summary = next(asset for asset in manifest["assets"] if asset["path"] == "summary_ko.csv")
        summary.update(sha256=digest, byte_length=len(payload))

    rewrite_manifest(package, rebind)
    before = snapshot(package)
    monkeypatch.setattr(
        api, "_summary_ko_bytes",
        lambda *_args: pytest.fail("A historical package must not be relabelled"),
    )
    # When: read through the actual closed package reader.
    view = api.load_reviewed_a_package(package)
    # Then: historical bytes remain valid and immutable; no new archive schema is needed.
    assert view.schema_version == "sers-reviewed-a-package/v2"
    assert view.assets["summary_ko.csv"].sha256 == digest
    assert snapshot(package) == before


@pytest.mark.parametrize("name", ["figure.png", "figure.pdf", "plotted-data.csv", "summary_ko.csv"])
def test_asset_byte_flip_is_rejected_by_name(package, name):
    payload = bytearray((package / name).read_bytes())
    payload[len(payload) // 2] ^= 0x01
    (package / name).write_bytes(bytes(payload))
    _reject(package, f"{name} SHA-256")


@pytest.mark.parametrize("extra", ["notes.txt", "figure.svg", ".reviewed-a-staging-x"])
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


def test_v2_summary_requires_bom_even_with_rebound_asset_hash(package):
    payload = (package / "summary_ko.csv").read_bytes()[3:]
    (package / "summary_ko.csv").write_bytes(payload)
    def rebind(manifest):
        summary = next(asset for asset in manifest["assets"] if asset["path"] == "summary_ko.csv")
        summary.update(sha256=hashlib.sha256(payload).hexdigest(), byte_length=len(payload))
    rewrite_manifest(package, rebind)
    _reject(package, "summary_ko.csv BOM or header")


def test_v2_manifest_cannot_omit_summary_even_when_file_is_removed(package):
    (package / "summary_ko.csv").unlink()
    rewrite_manifest(package, lambda m: m["assets"].pop(
        next(i for i, asset in enumerate(m["assets"]) if asset["path"] == "summary_ko.csv")
    ))
    _reject(package, "do not list exactly")


def test_v1_historical_inventory_and_machine_csv_are_unchanged(historical_v1, published):
    view = api.load_reviewed_a_package(historical_v1)
    assert view.schema_version == "sers-reviewed-a-package/v1"
    assert set(view.assets) == {"figure.pdf", "figure.png", "plotted-data.csv"}
    assert (historical_v1 / "plotted-data.csv").read_bytes() == (
        published[0].parent / "plotted-data.csv"
    ).read_bytes() == published[2].csv_bytes
    for name in ("figure.pdf", "figure.png"):
        assert (historical_v1 / name).read_bytes() == (published[0].parent / name).read_bytes()
    v1_manifest = json.loads((historical_v1 / "manifest.json").read_bytes())
    v2_manifest = json.loads(published[0].read_bytes())
    assert v1_manifest["data"] == v2_manifest["data"]
    assert v1_manifest["receipt"] == v2_manifest["receipt"]


def test_v1_manifest_cannot_list_summary(historical_v1):
    (historical_v1 / "summary_ko.csv").write_bytes(b"\xef\xbb\xbf")
    rewrite_manifest(historical_v1, lambda m: m["assets"].append({
        "path": "summary_ko.csv", "byte_length": 3,
        "sha256": hashlib.sha256(b"\xef\xbb\xbf").hexdigest(),
    }))
    _reject(historical_v1, "not a supported asset name")


def _set_schema(value):
    def mutate(manifest):
        if value is _DELETE:
            del manifest["schema_version"]
        else:
            manifest["schema_version"] = value
    return mutate


_DELETE = object()


@pytest.mark.parametrize("value", [
    "sers-reviewed-a-package/v3",
    _DELETE,
    None,
    1,
    " sers-reviewed-a-package/v1",
    "sers-reviewed-a-package/v1 ",
    "sers-reviewed-a-package/v2 ",
    "SERS-REVIEWED-A-PACKAGE/V1",
    "sers-reviewed-potential-response-package/v1",
])
def test_unknown_package_versions_are_rejected_without_fallback(package, monkeypatch, value):
    rewrite_manifest(package, _set_schema(value))
    fallbacks = []
    monkeypatch.setattr(reporting, "load_report_manifest", lambda *a, **k: fallbacks.append(a))
    monkeypatch.setattr(
        potential_response_reporting, "load_potential_response_report",
        lambda *a, **k: fallbacks.append(a),
    )
    monkeypatch.setattr(
        potential_response_reporting, "load_reviewed_potential_response_package",
        lambda *a, **k: fallbacks.append(a),
    )
    _reject(package, "Unsupported reviewed A package schema_version")
    assert fallbacks == []


def test_domain_must_be_a(package):
    rewrite_manifest(package, lambda manifest: manifest.update(domain="C"))
    _reject(package, "domain must be 'A'")


@pytest.mark.parametrize("location", [
    (), ("receipt",), ("assets", 0), ("spec",), ("selection",), ("prepared",),
    ("prepared", "assets", 0), ("data",), ("references",),
])
def test_unknown_fields_are_rejected_at_every_level(package, location):
    def mutate(manifest):
        target = manifest
        for part in location:
            target = target[part]
        target["extra"] = None
    rewrite_manifest(package, mutate)
    _reject(package, "unknown fields")


def test_unknown_field_inside_an_embedded_reference_is_rejected(package):
    rewrite_manifest(package, lambda m: m["references"]["result"].update(extra=None))
    _reject(package, "references.result is invalid")


def test_missing_field_is_rejected(package):
    rewrite_manifest(package, lambda m: m["receipt"].pop("reviewed_at"))
    _reject(package, "missing fields")


def test_non_finite_manifest_text_is_rejected(package):
    raw = (package / "manifest.json").read_bytes()
    marker = b'"row_count":'
    start = raw.index(marker) + len(marker)
    end = start
    while raw[end:end + 1].isdigit():
        end += 1
    (package / "manifest.json").write_bytes(raw[:start] + b"NaN" + raw[end:])
    _reject(package, "non-finite")


@pytest.mark.parametrize(("mutate", "match"), [
    (lambda m: m["assets"][0].update(byte_length=True), r"assets\[0\].byte_length"),
    (lambda m: (m["spec"].update(dpi=True), m["prepared"]["spec"].update(dpi=True)), "spec.dpi"),
    (lambda m: m["data"].update(row_count=1.0), "data.row_count"),
    (lambda m: m["prepared"].update(row_count=True), "prepared.row_count"),
])
def test_bool_and_float_are_not_accepted_as_integers(package, mutate, match):
    rewrite_manifest(package, mutate)
    _reject(package, match)


def test_duplicate_key_is_rejected(package):
    raw = (package / "manifest.json").read_bytes()
    (package / "manifest.json").write_bytes(b'{"domain":"A",' + raw[1:])
    _reject(package, "duplicate key")


def test_semantically_equal_non_canonical_bytes_are_rejected(package):
    manifest = json.loads((package / "manifest.json").read_bytes())
    (package / "manifest.json").write_bytes(json.dumps(manifest, indent=2).encode("utf-8"))
    _reject(package, "not canonical")


@pytest.mark.parametrize(("mutate", "match"), [
    (lambda m: m["receipt"].update(data_sha256="0" * 64), "receipt.data_sha256"),
    (lambda m: m["data"].update(row_count=m["data"]["row_count"] + 1), "data.row_count"),
    (lambda m: m["receipt"].update(result_sha256="0" * 64), "receipt.result_sha256"),
    (lambda m: m["prepared"].update(evidence_sha256="0" * 64), "prepared.evidence_sha256"),
    (lambda m: m["data"].update(prepared_sha256="0" * 64), "data.prepared_sha256"),
    (lambda m: m["prepared"]["selection"].update(model_id="other/1"), "prepared.selection"),
    (lambda m: m["prepared"]["spec"].update(renderer_revision="other"), "prepared.spec"),
    (lambda m: m["prepared"]["assets"][0].update(sha256="0" * 64), "differs from prepared.assets"),
    (lambda m: m["data"].update(sha256="0" * 64), "data binding"),
    (lambda m: m["references"]["result"].update(sha256="0" * 64), "references.result is invalid"),
])
def test_cross_field_bindings_are_enforced(package, mutate, match):
    rewrite_manifest(package, mutate)
    _reject(package, match)


def test_spec_must_agree_with_its_fixed_page_geometry(package):
    def mutate(manifest):
        for spec in (manifest["spec"], manifest["prepared"]["spec"]):
            spec["pixel_size"] = [spec["pixel_size"][0] + 1, spec["pixel_size"][1]]
    rewrite_manifest(package, mutate)
    _reject(package, "fixed-page geometry")


def test_unsupported_data_descriptor_version_is_rejected(package):
    rewrite_manifest(package, lambda m: m["data"].update(schema_version="sers-reviewed-a-data/v3"))
    _reject(package, "data descriptor schema_version")


def test_writer_data_descriptor_is_the_current_reader_literal(published):
    # The reader literal is frozen independently of the writer tuple; they must
    # agree for the version the writer emits.
    version = api._A_DATA_SCHEMA_VERSION
    assert version == "sers-reviewed-a-data/v2"
    assert api._A_PACKAGE_DATA_DESCRIPTORS[version][1] == api._ROW_COLUMNS
    assert set(api._A_PACKAGE_DATA_DESCRIPTORS) == {
        "sers-reviewed-a-data/v1",
        "sers-reviewed-a-data/v2",
    }
    manifest = json.loads(published[0].read_bytes())
    assert manifest["data"]["schema_version"] == version
    assert manifest["data"]["columns"] == list(api._ROW_COLUMNS)
    assert api.load_reviewed_a_package(published[0].parent).data_sha256 == published[2].csv_sha256


def test_data_descriptor_columns_must_match_the_csv_header(package):
    # A v1 descriptor paired with v2 bytes keeps every digest binding intact;
    # only the header check can reject it.
    version = "sers-reviewed-a-data/v1"
    rewrite_manifest(
        package,
        lambda m: m["data"].update(
            schema_version=version,
            columns=list(api._A_PACKAGE_DATA_DESCRIPTORS[version][1]),
        ),
    )
    _reject(package, "header differs from data.columns")


def test_v1_data_package_remains_accepted(package):
    # Rebuild the package as a v1 writer would have emitted it: v1 CSV bytes,
    # v1 descriptor, and every digest that binds the CSV.
    version = "sers-reviewed-a-data/v1"
    data_path = package / "plotted-data.csv"
    v1_bytes = a_v1_view(data_path.read_bytes())
    data_path.write_bytes(v1_bytes)
    digest = hashlib.sha256(v1_bytes).hexdigest()

    def mutate(manifest):
        manifest["data"].update(
            schema_version=version,
            columns=list(api._A_PACKAGE_DATA_DESCRIPTORS[version][1]),
            sha256=digest,
            byte_length=len(v1_bytes),
        )
        manifest["receipt"]["data_sha256"] = digest
        for asset in manifest["assets"]:
            if asset["path"] == "plotted-data.csv":
                asset.update(sha256=digest, byte_length=len(v1_bytes))

    rewrite_manifest(package, mutate)
    view = api.load_reviewed_a_package(package)
    assert view.data_sha256 == digest
    header = v1_bytes.decode("utf-8").splitlines()[0]
    assert header.split(",") == list(api._A_PACKAGE_DATA_DESCRIPTORS[version][1])


def test_writer_text_rule_for_reviewer_is_preserved(package):
    # The A writer accepts any text or null (unlike C), so the reader does too.
    rewrite_manifest(package, lambda m: m["receipt"].update(reviewer="  "))
    assert api.load_reviewed_a_package(package).receipt["reviewer"] == "  "
    rewrite_manifest(package, lambda m: m["receipt"].update(reviewer=7))
    _reject(package, "text or null")


def test_moved_package_reports_recorded_destination(published, tmp_path):
    moved = tmp_path / "elsewhere" / "moved-package"
    moved.parent.mkdir()
    shutil.copytree(published[0].parent, tmp_path / "staging")
    (tmp_path / "staging").rename(moved)
    view = api.load_reviewed_a_package(moved)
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
    api.load_reviewed_a_package(package)  # warm lazy imports outside the spy
    calls: list[str] = []
    for module in (sers_io, fitters, pipeline, candidate_discovery):
        _forbid_module_functions(monkeypatch, module, calls)
    for owner, name in (
        (publication_export, "export_fixed_page_figure"),
        (api, "export_fixed_page_figure"),
        (api, "prepare_a_figure"),
        (api, "_render_figure"),
        (api, "_resolved_rows"),
        (api, "build_a_references"),
        (api, "save_reviewed_a_package"),
        (reporting, "build_a_references"),
        (reporting, "load_report_manifest"),
    ):
        monkeypatch.setattr(owner, name, lambda *a, _name=name, **k: calls.append(_name))
    with file_access_spy(monkeypatch) as seen:
        view = api.load_reviewed_a_package(package)
    assert view.domain == "A"
    assert calls == []
    assert_inside(seen, package)


@pytest.mark.parametrize("path", [
    "../figure.png", "sub/figure.png", "C:\\x\\figure.png", "FIGURE.png", "duplicate",
])
def test_unsafe_or_renamed_asset_paths_are_rejected_without_outside_reads(
    package, monkeypatch, path,
):
    # A same-bytes decoy outside the package must never be consulted.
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
    with pytest.raises(ValueError, match="ordinary directory"):
        api.load_reviewed_a_package(link)


def test_out_of_range_number_is_rejected_as_non_finite(package):
    raw = (package / "manifest.json").read_bytes()
    marker = b'"columns":["series"'
    assert raw.count(marker) == 1
    (package / "manifest.json").write_bytes(raw.replace(marker, b'"columns":[1e400', 1))
    _reject(package, "non-finite")


def _set_renderer_revision(value):
    def mutate(manifest):
        for spec in (manifest["spec"], manifest["prepared"]["spec"]):
            spec["renderer_revision"] = value
    return mutate


def test_historical_v1_renderer_revision_is_accepted(historical_v1):
    # 1d78085 bumped the A renderer from v1 to v2 inside the same package schema.
    rewrite_manifest(historical_v1, _set_renderer_revision("sers-reviewed-a/v1"))
    assert api.load_reviewed_a_package(historical_v1).domain == "A"


@pytest.mark.parametrize("value", ["sers-reviewed-a/v3", "", None, 2])
def test_unknown_renderer_revision_is_rejected(package, value):
    rewrite_manifest(package, _set_renderer_revision(value))
    _reject(package, "renderer_revision is not a known revision")
