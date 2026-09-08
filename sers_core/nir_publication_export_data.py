"""Exclusive export of exact-table-backed NIR publication figures."""
from __future__ import annotations

import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import tempfile
from typing import Final, TypeAlias

from .nir_publication_plot_types import PublicationFigureAsset, PublicationPlotRow
from .nir_publication_types import JsonObject


NIR_PUBLICATION_MANIFEST_FILENAME: Final = "manifest.json"
NIR_PUBLICATION_EXPORT_SCHEMA_VERSION: Final = "sers-nir-publication-export/v1"
_FIGURE_FORMATS: Final = ("pdf", "svg", "png")
_CSV_FIELDS: Final = (
    "group_id",
    "scope_id",
    "cohort_id",
    "region_id",
    "record_id",
    "variant_id",
    "component_id",
    "quantity_index",
    "physical_spot",
    "repeated_scan",
    "potential_v",
    "series_kind",
    "quantity",
    "x",
    "y",
    "value",
    "standard_error",
    "units",
    "uncertainty_kind",
    "uncertainty_unavailable_reason",
    "publication_status",
    "operational_status",
    "role",
    "baseline_method",
    "reference_record_id",
    "reference_variant_id",
    "reference_component_id",
    "reference_potential_v",
    "comparison_status",
    "failure_reasons",
    "artist_gid",
)

CsvCell: TypeAlias = str | int | float | None
PublishedLink: TypeAlias = tuple[Path, Path]


def _safe_part(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._")
    return (cleaned or "asset")[:48]


def _asset_stem(asset: PublicationFigureAsset) -> str:
    identity = f"{asset.group_id}\0{asset.scope_id}"
    digest = sha256(identity.encode("utf-8")).hexdigest()[:12]
    return (
        f"{_safe_part(asset.group_id)}--"
        f"{_safe_part(asset.scope_id)}--{digest}"
    )


def _row_values(row: PublicationPlotRow) -> tuple[CsvCell, ...]:
    return (
        row.group_id,
        row.scope_id,
        row.cohort_id,
        row.region_id,
        row.record_id,
        row.variant_id,
        row.component_id,
        row.quantity_index,
        row.physical_spot,
        row.repeated_scan,
        row.potential_v,
        row.series_kind,
        row.quantity,
        row.x,
        row.y,
        row.value,
        row.standard_error,
        row.units,
        row.uncertainty_kind,
        row.uncertainty_unavailable_reason,
        row.publication_status,
        row.operational_status,
        row.role,
        row.baseline_method,
        row.reference_record_id,
        row.reference_variant_id,
        row.reference_component_id,
        row.reference_potential_v,
        row.comparison_status,
        json.dumps(
            row.failure_reasons,
            ensure_ascii=False,
            separators=(",", ":"),
        ),
        row.artist_gid,
    )


def _write_table(path: Path, rows: tuple[PublicationPlotRow, ...]) -> None:
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(_CSV_FIELDS)
        writer.writerows(_row_values(row) for row in rows)


def _file_descriptor(path: Path, kind: str) -> JsonObject:
    digest = sha256()
    byte_size = 0
    with path.open("rb") as source:
        while block := source.read(1024 * 1024):
            byte_size += len(block)
            digest.update(block)
    return {
        "kind": kind,
        "path": path.name,
        "byte_size": byte_size,
        "sha256": digest.hexdigest(),
    }


def _export_asset(
    asset: PublicationFigureAsset,
    temporary: Path,
    stem: str,
) -> tuple[JsonObject, list[JsonObject]]:
    files: list[JsonObject] = []
    for extension in _FIGURE_FORMATS:
        path = temporary / f"{stem}.{extension}"
        asset.figure.savefig(path, format=extension, dpi=300)
        files.append(_file_descriptor(path, f"figure_{extension}"))

    table_path = temporary / f"{stem}.csv"
    _write_table(table_path, asset.table_rows)
    files.append(_file_descriptor(table_path, "exact_table_csv"))
    exported: JsonObject = {
        "asset_id": stem,
        "group_id": asset.group_id,
        "scope_id": asset.scope_id,
        "cohort_ids": list(asset.cohort_ids),
        "region_ids": list(asset.region_ids),
        "included_count": asset.included_count,
        "excluded_count": asset.excluded_count,
        "row_count": len(asset.table_rows),
        "diagnostic_sha256": asset.diagnostic_sha256,
        "protocol_sha256": asset.protocol_sha256,
        "corpus_manifest_sha256": asset.corpus_manifest_sha256,
        "source_tree_sha256": asset.source_tree_sha256,
        "files": files,
    }
    return exported, files
