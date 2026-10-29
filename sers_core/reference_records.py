"""Reference spectra (OCV / no potential recorded) projected from existing fits.

A reference is a record without an applied potential
(``FitResult.is_voltage_applied`` is False).  The final pipeline already fits
such records one by one (``fit_strategy == "individual"``), outside every
global objective, QC cell and SPOT slope.  This module only reads those stored
fits: it never refits, never edits a plan and never gives a reference a
potential.  The ``0.0`` stored in ``FitResult.voltage`` and
``SpectralRecord.voltage`` is an identity sentinel (it feeds matrix ids), not
a measurement, and nothing here reads it.

C and A are the comparison's region-window descriptors: the public
``band_observables.centroid`` / ``band_area`` over the masked native points
inside the region's own bounds, with the first-difference MAD noise sigma of
the complete masked corrected spectrum (before cropping to the region), the
same rule as the applied rows. A relative
A divides a reference's A by its SPOT's applied rows only; a SPOT without an
applied series has no relative A.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import get_args

import numpy as np

from .band_observables import Observable, band_area, centroid
from .fit_status import _CENTER_QUANTIFICATION_WARNINGS
from .multicohort_types import (
    REFERENCE_LABELS,
    CWindowRule,
    RelAConvention,
    ReferenceKind,
    ReferenceRow,
)
from .multicohort_summary import RegionDescriptorInputs, capture_region_inputs, descriptor_bounds
from .preprocess import first_difference_mad_sigma
from .types import (
    AdmissionLedgerExclusion,
    AnalysisResult,
    FitResult,
    PeakComponentFit,
    RegionAnalysisResult,
    SpectralRecord,
)

WINDOW_NOT_COVERING_SEARCH_RANGE = "window_not_covering_search_range"
NO_APPLIED_SERIES = "no_applied_series"
NO_APPLIED_AREA = "no_applied_area"
NON_POSITIVE_DENOMINATOR = "non_positive_or_non_finite_denominator"
REFERENCE_AREA_UNAVAILABLE = "reference_area_unavailable"


def is_reference_fit(fit: FitResult) -> bool:
    """A per-record fit of a record without an applied potential."""
    return fit.fit_strategy == "individual" and not fit.is_voltage_applied


def reference_kind(fit: FitResult) -> ReferenceKind:
    """``"ocv"`` for an OCV file, ``"none"`` for no or conflicting potential tokens."""
    if fit.is_voltage_applied:
        raise ValueError("An applied-potential record is not a reference spectrum.")
    return "ocv" if fit.voltage_label == "OCV" else "none"


def reference_label(fit: FitResult) -> str:
    """"OCV" or "no potential recorded"; never a potential value."""
    return REFERENCE_LABELS[reference_kind(fit)]


# --------------------------------------------------------------------------- coverage


@dataclass(frozen=True, slots=True)
class ReferenceCoverage:
    """Per-member window coverage; excluded members keep their ledger reason."""

    search_range_cm1: tuple[float, float]
    covering: tuple[SpectralRecord, ...]
    excluded: tuple[AdmissionLedgerExclusion, ...]

    @property
    def covering_record_ids(self) -> tuple[str, ...]:
        return tuple(record.filepath for record in self.covering)


def reference_coverage(
    records: Iterable[SpectralRecord], search_range: tuple[float, float],
) -> ReferenceCoverage:
    """Keep each member whose native grid spans the whole search range.

    The filter is per member, never the shared interval of the set: a member
    that does not reach both bounds goes to the exclusion ledger with reason
    ``window_not_covering_search_range``; input order is kept.
    """
    bounds = tuple(float(value) for value in search_range)
    if len(bounds) != 2 or not all(np.isfinite(bounds)) or not bounds[0] < bounds[1]:
        raise ValueError("The search range must be two increasing finite bounds.")
    lower, upper = bounds
    covering: list[SpectralRecord] = []
    excluded: list[AdmissionLedgerExclusion] = []
    seen: set[str] = set()
    for record in records:
        if record.filepath in seen:
            raise ValueError(f"Reference member {record.filepath!r} is listed twice.")
        seen.add(record.filepath)
        x = np.asarray(record.wavenumbers, dtype=float)
        x = x[np.isfinite(x)]
        if x.size and float(x.min()) <= lower and float(x.max()) >= upper:
            covering.append(record)
        else:
            excluded.append(AdmissionLedgerExclusion(record.filepath, WINDOW_NOT_COVERING_SEARCH_RANGE))
    return ReferenceCoverage((lower, upper), tuple(covering), tuple(excluded))


# --------------------------------------------------------------------------- projection


@dataclass(frozen=True, slots=True)
class _WindowValues:
    c: Observable
    a: Observable
    x: np.ndarray
    y: np.ndarray


def _region_window(fit: FitResult, bounds: tuple[float, float]) -> _WindowValues:
    empty = np.asarray([], dtype=float)
    if fit.x_corrected is None or fit.y_corrected is None or fit.fit_mask is None:
        missing = Observable(None, None, "no_corrected_spectrum")
        return _WindowValues(missing, missing, empty, empty)
    x = np.asarray(fit.x_corrected, dtype=float)
    y = np.asarray(fit.y_corrected, dtype=float)
    mask = np.asarray(fit.fit_mask, dtype=bool)
    if x.ndim != 1 or y.shape != x.shape or mask.shape != x.shape or not np.any(mask):
        missing = Observable(None, None, "no_corrected_spectrum")
        return _WindowValues(missing, missing, empty, empty)
    lower, upper = bounds
    selected = mask & (x >= lower) & (x <= upper) & np.isfinite(y)
    sigma = first_difference_mad_sigma(y[mask])
    if not np.isfinite(sigma):
        missing = Observable(None, None, "non_finite_noise_sigma")
        return _WindowValues(missing, missing, x[selected], y[selected])
    xx, yy = x[selected], y[selected]
    return _WindowValues(centroid(xx, yy, sigma), band_area(xx, yy, sigma), xx, yy)


def _applied_denominators(
    fits: Iterable[FitResult], bounds: tuple[float, float], convention: RelAConvention,
) -> dict[str, tuple[float | None, str | None]]:
    """Each SPOT's mean region-window A over its applied rows (references never enter)."""
    from .plotting import _fit_spot_identity

    by_spot: dict[str, dict[str, list[float]]] = {}
    for fit in fits:
        voltages = by_spot.setdefault(_fit_spot_identity(fit), {})
        values = voltages.setdefault(float(np.float64(fit.voltage)).hex(), [])
        area = _region_window(fit, bounds).a.value
        if area is not None and np.isfinite(area):
            values.append(float(area))
    result: dict[str, tuple[float | None, str | None]] = {}
    for spot, voltages in by_spot.items():
        if convention == "replicate_first":
            means = [float(np.mean(values)) for _key, values in sorted(
                voltages.items(), key=lambda item: float.fromhex(item[0])) if values]
            value = float(np.mean(means)) if means else None
        else:
            values = [area for areas in voltages.values() for area in areas]
            value = float(np.mean(values)) if values else None
        if value is None:
            result[spot] = (None, NO_APPLIED_AREA)
        elif not np.isfinite(value) or value <= 0.0:
            result[spot] = (None, NON_POSITIVE_DENOMINATOR)
        else:
            result[spot] = (value, None)
    return result


def _centre(fit: FitResult) -> tuple[float | None, float | None, str | None]:
    if not fit.success:
        return None, None, "fit_failed"
    if len(fit.components) != 1:
        return None, None, "multiple_components" if fit.components else "no_components"
    centre, error, reason, _ = _component_centre(fit, fit.components[0])
    return centre, error, reason


def _component_centre(
    fit: FitResult, component: PeakComponentFit,
) -> tuple[float | None, float | None, str | None, str | None]:
    if not fit.success:
        return None, None, "fit_failed", None
    withheld = tuple(code for code in fit.warnings if code in _CENTER_QUANTIFICATION_WARNINGS)
    if withheld:
        return None, None, "; ".join(withheld), None
    centre = float(component.center_cm1)
    if not np.isfinite(centre):
        return None, None, "non_finite_centre", None
    errors = [item.standard_error for item in component.standard_errors if item.name.endswith(".center_cm1")]
    error = float(errors[0]) if len(errors) == 1 else None
    if error is not None and (not np.isfinite(error) or error < 0.0):
        return centre, None, None, "invalid_centre_standard_error"
    return centre, error, None, None if error is not None else "centre_standard_error_unavailable"


@dataclass(frozen=True, slots=True)
class ReferencePeakGroup:
    """Conservative repeat identity, scoped to one owner and source/SPOT folder."""

    owner_id: str
    region_id: str
    region_bounds_cm1: tuple[float, float]
    spot_id: str
    spot_folder: str
    source_folder: str
    kind: ReferenceKind
    model_family: str
    component_count: int
    component_id: str | None
    candidate_id: str | None
    metal_group: str | None
    compound: str | None
    background_method: str | None
    likelihood: str


@dataclass(frozen=True, slots=True)
class ReferencePeakRow(ReferencePeakGroup):
    """Stored individual-component centre and fit SE, not calibrated uncertainty."""

    record_id: str
    fit_status: str
    centre_cm1: float | None
    centre_se_cm1: float | None
    reason: str | None
    centre_se_reason: str | None
    fit_error: str | None


@dataclass(frozen=True, slots=True)
class ReferencePeakRepeatSummary:
    """Unweighted descriptive scatter of available centres; never a fit SE or CI."""

    group: ReferencePeakGroup
    total: int
    n: int
    n_failed: int
    n_unavailable: int
    mean_centre_cm1: float | None
    sample_sd_cm1: float | None
    min_centre_cm1: float | None
    max_centre_cm1: float | None
    range_cm1: float | None


def reference_peak_rows(
    result: AnalysisResult, region_id: str, *, owner_id: str,
) -> tuple[ReferencePeakRow, ...]:
    """Read each reference component, including failures and withheld centres.

    No fitting or potential objective is invoked. Quantification warning codes
    use the same policy as ``fit_status.assessment_status``; staged individual
    fitting already copies those assessment codes into ``FitResult.warnings``.
    Missing SE does not become zero or prevent descriptive repeat scatter.
    A componentless failure has one explicit unavailable row.
    """
    from .plotting import _fit_spot_identity

    rows = []
    for fit in _region(result, region_id).fits:
        if not is_reference_fit(fit):
            continue
        for component in fit.components or (None,):
            centre, se, reason, se_reason = (
                _component_centre(fit, component) if component is not None else
                (None, None, "no_components" if fit.success else "fit_failed", None)
            )
            rows.append(ReferencePeakRow(
                owner_id=owner_id, region_id=region_id,
                region_bounds_cm1=fit.region_bounds_cm1,
                spot_id=_fit_spot_identity(fit), spot_folder=fit.spot_folder,
                source_folder=str(Path(fit.filepath).parent),
                kind=reference_kind(fit), model_family=fit.model_family,
                component_count=len(fit.components),
                component_id=component.component_id if component is not None else None,
                candidate_id=component.candidate_id if component is not None else None,
                metal_group=fit.metal_group, compound=fit.compound,
                background_method=fit.background_method, likelihood=fit.likelihood,
                record_id=fit.filepath, fit_status="fit_success" if fit.success else "fit_failed",
                centre_cm1=centre, centre_se_cm1=se, reason=reason,
                centre_se_reason=se_reason, fit_error=fit.error,
            ))
    return tuple(rows)


def reference_peak_repeat_summary(
    rows: Iterable[ReferencePeakRow],
) -> tuple[ReferencePeakRepeatSummary, ...]:
    """Group only matching owner/region/SPOT/source/model/component contexts.

    ``n`` counts available centres; ``n_failed`` and ``n_unavailable`` count
    disjoint excluded rows. Sample SD uses ddof=1 and is unavailable for n<2.
    No precision weighting, standard error of the mean or confidence claim.
    """
    grouped: dict[ReferencePeakGroup, list[ReferencePeakRow]] = {}
    seen: set[tuple[ReferencePeakGroup, str]] = set()
    for row in rows:
        group = ReferencePeakGroup(**{field.name: getattr(row, field.name) for field in fields(ReferencePeakGroup)})
        identity = (group, row.record_id)
        if identity in seen:
            raise ValueError(f"Reference component {row.record_id!r} is listed twice.")
        seen.add(identity)
        grouped.setdefault(group, []).append(row)
    summaries = []
    for group, members in grouped.items():
        values = [
            row.centre_cm1 for row in members
            if row.fit_status == "fit_success" and row.reason is None
            and row.centre_cm1 is not None and np.isfinite(row.centre_cm1)
        ]
        failed = sum(row.fit_status == "fit_failed" for row in members)
        n = len(values)
        low, high = (float(min(values)), float(max(values))) if values else (None, None)
        summaries.append(ReferencePeakRepeatSummary(
            group=group, total=len(members), n=n, n_failed=failed,
            n_unavailable=len(members) - n - failed,
            mean_centre_cm1=float(np.mean(values)) if n else None,
            sample_sd_cm1=float(np.std(values, ddof=1)) if n > 1 else None,
            min_centre_cm1=low, max_centre_cm1=high,
            range_cm1=high - low if high is not None and low is not None else None,
        ))
    return tuple(summaries)


def _raw_digests(result: AnalysisResult) -> dict[str, str]:
    digests: dict[str, str] = {}

    def add(record_id: str, digest: str) -> None:
        if digests.setdefault(record_id, digest) != digest:
            raise ValueError(f"Record {record_id!r} carries conflicting raw-byte digests.")

    for record in (*result.records, *result.raw_records, *result.source_records):
        if record.admission_binding is not None:
            add(record.filepath, record.admission_binding.raw_bytes_sha256)
    if result.input_admission is not None:
        for item in result.input_admission.admitted:
            add(item.record_id, item.binding.raw_bytes_sha256)
    return digests


def _region(result: AnalysisResult, region_id: str) -> RegionAnalysisResult:
    if result.plan is None or result.draft is not None:
        raise ValueError("Reference rows require a resolved final result.")
    region = next((item for item in result.region_results if item.region.region_id == region_id), None)
    if region is None:
        raise ValueError(f"Result has no selected region {region_id!r}.")
    return region


def reference_rows(
    result: AnalysisResult,
    region_id: str,
    c_window: CWindowRule = "region",
    *,
    owner_id: str,
    rel_a_convention: RelAConvention = "replicate_first",
    ca_bounds_cm1: tuple[float, float] | None = None,
) -> tuple[ReferenceRow, ...]:
    """One ``ReferenceRow`` per reference fit of the region, in fit order.

    ``owner_id`` is the comparison item that owns the rows (the cohort id for
    an in-cohort reference, the reference id for a standalone set).  The
    centre is the fitted model centre for a single component only.  The
    native curve is the region-window corrected spectrum divided by its own
    maximum, a display shape and never an intensity comparison. Only successful
    per-record reference fits are projected.
    """
    if c_window not in get_args(CWindowRule):
        raise ValueError(f"c_window must be one of {get_args(CWindowRule)}.")
    if rel_a_convention not in get_args(RelAConvention):
        raise ValueError(f"rel_a_convention must be one of {get_args(RelAConvention)}.")
    from .plotting import _fit_spot_identity

    region = _region(result, region_id)
    bounds = (float(region.region.bounds_cm1[0]), float(region.region.bounds_cm1[1]))
    applied = [
        fit for fit in region.fits
        if fit.success and fit.fit_strategy == "global_voltage_set"
        and fit.is_voltage_applied and np.isfinite(fit.voltage)
    ]
    denominators = _applied_denominators(applied, bounds, rel_a_convention)
    digests = _raw_digests(result)
    rows: list[ReferenceRow] = []
    for fit in region.fits:
        if not is_reference_fit(fit) or not fit.success:
            continue
        digest = digests.get(fit.filepath)
        if digest is None:
            raise ValueError(f"Reference record {fit.filepath!r} has no admission binding.")
        kind = reference_kind(fit)
        spot = _fit_spot_identity(fit)
        window = _region_window(fit, bounds)
        centre, centre_se, centre_reason = _centre(fit)
        denominator, denominator_reason = denominators.get(spot, (None, NO_APPLIED_SERIES))
        a_rel: float | None = None
        a_rel_reason: str | None
        if window.a.value is None:
            a_rel_reason = REFERENCE_AREA_UNAVAILABLE
        elif denominator is None:
            a_rel_reason = denominator_reason
        else:
            a_rel, a_rel_reason = window.a.value / denominator, None
        reasons = [
            f"{name}={reason}"
            for name, value, reason in (
                ("centre", centre, centre_reason),
                ("C", window.c.value, window.c.reason),
                ("A", window.a.value, window.a.reason),
            )
            if value is None
        ]
        peak = float(np.max(window.y)) if window.y.size else float("nan")
        normalised = window.y / peak if np.isfinite(peak) and peak > 0.0 else None
        rows.append(ReferenceRow(
            owner_id=owner_id,
            record_id=fit.filepath,
            raw_sha256=digest,
            kind=kind,
            label=REFERENCE_LABELS[kind],
            spot_id=spot,
            region_id=region_id,
            fit_status="fit_success" if fit.success else "fit_failed",
            centre_cm1=centre,
            centre_se_cm1=centre_se if centre is not None else None,
            c_cm1=window.c.value,
            c_se_cm1=window.c.se if window.c.value is not None else None,
            a=window.a.value,
            a_se=window.a.se if window.a.value is not None else None,
            a_rel=a_rel,
            a_rel_reason=a_rel_reason,
            native_x_cm1=tuple(float(value) for value in window.x) if normalised is not None else (),
            normalised_y=tuple(float(value) for value in normalised) if normalised is not None else (),
            reason="; ".join(reasons) or None,
        ))
    if ca_bounds_cm1 is None:
        return tuple(rows)
    return project_reference_inputs(
        tuple(rows), capture_region_inputs(result, region),
        ca_bounds_cm1=ca_bounds_cm1, rel_a_convention=rel_a_convention,
    )


def project_reference_inputs(
    rows: tuple[ReferenceRow, ...], inputs: RegionDescriptorInputs, *,
    ca_bounds_cm1: tuple[float, float] | None,
    unavailable_reason: str | None = None,
    rel_a_convention: RelAConvention = "replicate_first",
) -> tuple[ReferenceRow, ...]:
    """Shared-window descriptors; original reference centres/curves are copied."""
    if (ca_bounds_cm1 is None) != (unavailable_reason is not None):
        raise ValueError("Unavailable reference bounds require an explicit reason.")
    bounds = descriptor_bounds(ca_bounds_cm1, inputs.original_bounds_cm1) if ca_bounds_cm1 else None
    values = {
        record.record_id: record.values(bounds) if bounds else (
            Observable(None, None, unavailable_reason), Observable(None, None, unavailable_reason),
        ) for record in inputs.records
    }
    by_spot: dict[str, dict[float, list[float]]] = {}
    for record in inputs.records:
        if not record.applied or not record.success:
            continue
        assert record.potential_v is not None
        voltages = by_spot.setdefault(record.spot_id, {})
        areas = voltages.setdefault(record.potential_v, [])
        area = values[record.record_id][1].value
        if area is not None:
            areas.append(area)
    denominators = {}
    for spot, voltages in by_spot.items():
        means = (
            [float(np.mean(areas)) for _v, areas in sorted(voltages.items()) if areas]
            if rel_a_convention == "replicate_first" else [a for areas in voltages.values() for a in areas]
        )
        value = float(np.mean(means)) if means else None
        denominators[spot] = (
            (None, NO_APPLIED_AREA) if value is None else
            (None, NON_POSITIVE_DENOMINATOR) if not np.isfinite(value) or value <= 0 else (value, None)
        )
    projected = []
    for row in rows:
        c, a = values[row.record_id]
        denominator, reason = denominators.get(row.spot_id, (None, NO_APPLIED_SERIES))
        reasons = [part for part in (row.reason or "").split("; ") if part.startswith("centre=")]
        reasons.extend(f"{name}={value.reason}" for name, value in (("C", c), ("A", a)) if value.value is None)
        projected.append(replace(
            row, c_cm1=c.value, c_se_cm1=c.se, a=a.value, a_se=a.se,
            a_rel=a.value / denominator if a.value is not None and denominator is not None else None,
            a_rel_reason=REFERENCE_AREA_UNAVAILABLE if a.value is None else reason,
            reason="; ".join(reasons) or None,
        ))
    return tuple(projected)


__all__ = [
    "NO_APPLIED_AREA",
    "NO_APPLIED_SERIES",
    "NON_POSITIVE_DENOMINATOR",
    "REFERENCE_AREA_UNAVAILABLE",
    "WINDOW_NOT_COVERING_SEARCH_RANGE",
    "ReferenceCoverage",
    "ReferencePeakGroup",
    "ReferencePeakRow",
    "ReferencePeakRepeatSummary",
    "is_reference_fit",
    "reference_coverage",
    "reference_kind",
    "reference_label",
    "reference_rows",
    "reference_peak_rows",
    "reference_peak_repeat_summary",
]
