from __future__ import annotations

import csv
from collections.abc import Iterator
from dataclasses import fields
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from typing import TypedDict, assert_never

import matplotlib.pyplot as plt
import numpy as np
import pytest

from sers_core import plotting
from sers_core.nir_publication_plot_types import (
    PublicationFigureAsset,
    PublicationPlotRow,
)
from nir_publication_plot_fixtures import build_plot_fixture


class FileDescriptor(TypedDict):
    kind: str
    path: str
    byte_size: int
    sha256: str


class FigureDescriptor(TypedDict):
    asset_id: str
    group_id: str
    scope_id: str
    cohort_ids: list[str]
    region_ids: list[str]
    included_count: int
    excluded_count: int
    row_count: int
    diagnostic_sha256: str
    protocol_sha256: str
    corpus_manifest_sha256: str
    source_tree_sha256: str
    files: list[FileDescriptor]


class ExportManifest(TypedDict):
    schema_version: str
    type: str
    figure_count: int
    file_count: int
    figures: list[FigureDescriptor]
    assets: list[FileDescriptor]


@pytest.fixture(scope="module")
def publication_assets() -> Iterator[tuple[PublicationFigureAsset, ...]]:
    assets = plotting.build_nir_publication_figures(build_plot_fixture())
    try:
        yield assets
    finally:
        for asset in assets:
            plt.close(asset.figure)


def _manifest(path: Path) -> ExportManifest:
    payload: ExportManifest = json.loads(path.read_text(encoding="utf-8"))
    return payload


def _figure_entry(
    manifest: ExportManifest,
    asset: PublicationFigureAsset,
) -> FigureDescriptor:
    return next(
        entry
        for entry in manifest["figures"]
        if entry["group_id"] == asset.group_id
        and entry["scope_id"] == asset.scope_id
    )


def _csv_rows(
    destination: Path,
    entry: FigureDescriptor,
) -> tuple[list[str], list[dict[str, str]]]:
    descriptor = next(
        item for item in entry["files"] if item["kind"] == "exact_table_csv"
    )
    with (destination / descriptor["path"]).open(
        encoding="utf-8",
        newline="",
    ) as source:
        reader = csv.DictReader(source)
        return list(reader.fieldnames or ()), list(reader)


def test_export_writes_real_formats_exact_tables_and_complete_hash_manifest(
    tmp_path: Path,
    publication_assets: tuple[PublicationFigureAsset, ...],
) -> None:
    destination = tmp_path / "exports"
    line_data = {
        (index, axis_index, line_index): np.asarray(line.get_ydata()).copy()
        for index, asset in enumerate(publication_assets)
        for axis_index, axis in enumerate(asset.figure.axes)
        for line_index, line in enumerate(axis.lines)
    }
    axis_counts = tuple(len(asset.figure.axes) for asset in publication_assets)

    manifest_path = plotting.export_nir_publication_figures(
        publication_assets,
        destination,
    )

    assert manifest_path == destination / "manifest.json"
    manifest = _manifest(manifest_path)
    assert manifest["figure_count"] == len(publication_assets)
    expected_files = {
        path.name
        for path in destination.iterdir()
        if path != manifest_path
    }
    assert {item["path"] for item in manifest["assets"]} == expected_files
    assert manifest["file_count"] == len(expected_files)
    assert len(expected_files) == len(publication_assets) * 4

    signatures = {
        ".pdf": b"%PDF-",
        ".svg": b"<?xml",
        ".png": b"\x89PNG\r\n\x1a\n",
    }
    for descriptor in manifest["assets"]:
        path = destination / descriptor["path"]
        payload = path.read_bytes()
        assert len(payload) == descriptor["byte_size"]
        assert sha256(payload).hexdigest() == descriptor["sha256"]
        assert re.fullmatch(r"[A-Za-z0-9._-]+", path.name)
        if path.suffix in signatures:
            assert payload.startswith(signatures[path.suffix])

    assert tuple(len(asset.figure.axes) for asset in publication_assets) == axis_counts
    for key, before in line_data.items():
        asset_index, axis_index, line_index = key
        np.testing.assert_array_equal(
            publication_assets[asset_index]
            .figure.axes[axis_index]
            .lines[line_index]
            .get_ydata(),
            before,
        )


def test_csv_preserves_every_row_field_numeric_value_and_unavailability(
    tmp_path: Path,
    publication_assets: tuple[PublicationFigureAsset, ...],
) -> None:
    destination = tmp_path / "exports"
    manifest = _manifest(
        plotting.export_nir_publication_figures(
            publication_assets,
            destination,
        )
    )

    for checked_asset in publication_assets:
        checked_fields, checked_rows = _csv_rows(destination, _figure_entry(manifest, checked_asset))
        assert checked_fields == [field.name for field in fields(PublicationPlotRow)]
        assert len(checked_rows) == len(checked_asset.table_rows)
        for source_row, saved_row in zip(checked_asset.table_rows, checked_rows, strict=True):
            for field in fields(PublicationPlotRow):
                expected: str | int | float | None | tuple[str, ...] = getattr(source_row, field.name)
                match expected:
                    case None:
                        assert saved_row[field.name] == ""
                    case int() | float():
                        assert float(saved_row[field.name]) == expected
                    case str():
                        assert saved_row[field.name] == expected
                    case tuple():
                        assert json.loads(saved_row[field.name]) == list(expected)
                    case unreachable:
                        assert_never(unreachable)


    asset = next(
        candidate
        for candidate in publication_assets
        if any(row.x is not None and row.y is not None for row in candidate.table_rows)
    )
    fieldnames, rows = _csv_rows(destination, _figure_entry(manifest, asset))
    source = asset.table_rows[0]
    exported = rows[0]

    assert fieldnames == [field.name for field in fields(PublicationPlotRow)]
    assert len(rows) == len(asset.table_rows)
    assert exported["group_id"] == source.group_id
    assert exported["scope_id"] == source.scope_id
    assert exported["record_id"] == source.record_id
    assert exported["series_kind"] == source.series_kind
    assert exported["units"] == source.units
    assert exported["artist_gid"] == source.artist_gid
    for name, value in (
        ("potential_v", source.potential_v),
        ("x", source.x),
        ("y", source.y),
        ("value", source.value),
        ("standard_error", source.standard_error),
    ):
        if value is None:
            assert exported[name] == ""
        else:
            assert float(exported[name]) == value

    failure_asset = next(
        candidate
        for candidate in publication_assets
        if any(row.series_kind == "source_failure" for row in candidate.table_rows)
    )
    _, failure_rows = _csv_rows(
        destination,
        _figure_entry(manifest, failure_asset),
    )
    failure_source = next(
        row
        for row in failure_asset.table_rows
        if row.series_kind == "source_failure"
    )
    failure_row = next(
        row
        for row in failure_rows
        if row["record_id"] == failure_source.record_id
    )
    assert failure_row["value"] == ""
    assert failure_row["standard_error"] == ""
    assert failure_row["value"] != "0"
    assert json.loads(failure_row["failure_reasons"]) == list(
        failure_source.failure_reasons
    )
