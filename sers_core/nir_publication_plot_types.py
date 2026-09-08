"""Typed publication figures and exact plotted numerical rows."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from matplotlib.figure import Figure

from .nir_publication_quantity_types import UncertaintyKind
from .nir_publication_result import (
    OperationalStatus,
    PublicationStatus,
    VariantRole,
)


ComparisonStatus = Literal["supported", "unsupported"]


@dataclass(frozen=True, slots=True)
class PublicationPlotRow:
    group_id: str
    scope_id: str
    cohort_id: str | None
    region_id: str | None
    record_id: str
    variant_id: str | None
    component_id: str | None
    quantity_index: int | None
    physical_spot: str | None
    repeated_scan: str | None
    potential_v: float | None
    series_kind: str
    quantity: str | None
    x: float | None
    y: float | None
    value: float | None
    standard_error: float | None
    units: str
    uncertainty_kind: UncertaintyKind | None
    uncertainty_unavailable_reason: str | None = field(default=None, kw_only=True)
    publication_status: PublicationStatus | None
    operational_status: OperationalStatus | None
    role: VariantRole | None
    baseline_method: str | None
    reference_record_id: str | None
    reference_variant_id: str | None
    reference_component_id: str | None
    reference_potential_v: float | None
    comparison_status: ComparisonStatus | None
    failure_reasons: tuple[str, ...]
    artist_gid: str


@dataclass(frozen=True, slots=True)
class PublicationFigureAsset:
    group_id: str
    scope_id: str
    cohort_ids: tuple[str, ...]
    region_ids: tuple[str, ...]
    figure: Figure
    table_rows: tuple[PublicationPlotRow, ...]
    included_count: int
    excluded_count: int
    diagnostic_sha256: str
    protocol_sha256: str
    corpus_manifest_sha256: str
    source_tree_sha256: str
