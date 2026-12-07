"""Read-only, per-SPOT region-window descriptors of resolved cohort fits."""

from __future__ import annotations

from dataclasses import dataclass, replace
from hashlib import sha256
from typing import Any

import numpy as np

from .band_observables import Observable, band_area, centroid, linear_slope
from .config import acquisition_profile_sha256
from .multicohort_types import (
    CohortEntry, CohortProjection, ComponentSlope, CWindowRule, QuantitySummary,
    RecordObservable, ReferenceRow, RegionProjection, RelAConvention, SpotQuantities,
)
from .plotting import _fit_curve_xy, _fit_spot_identity, within_spot_scales
from .preprocess import first_difference_mad_sigma
from .types import AnalysisResult, FitResult, RegionAnalysisResult, SpotSlopeResult, canonical_json_bytes


def descriptor_bounds(
    bounds: tuple[float, float], original: tuple[float, float],
) -> tuple[float, float]:
    values = tuple(float(value) for value in bounds)
    if len(values) != 2 or not all(np.isfinite(values)) or not values[0] < values[1]:
        raise ValueError("C/A bounds must be two increasing finite values.")
    if values[0] < original[0] or values[1] > original[1]:
        raise ValueError("C/A bounds must be contained in the original selected region.")
    return values[0], values[1]


@dataclass(frozen=True, slots=True)
class NativeDescriptorInput:
    """Detached native observations, not a fitted result or a display mean."""

    record_id: str
    spot_id: str
    potential_v: float | None
    applied: bool
    success: bool
    x: np.ndarray | None
    y: np.ndarray | None
    mask: np.ndarray | None
    acquisition_x: np.ndarray | None

    def values(self, bounds: tuple[float, float]) -> tuple[Observable, Observable]:
        missing = Observable(None, None, "fit_failed")
        if not self.success:
            return missing, missing
        if self.x is None or self.y is None or self.mask is None:
            missing = Observable(None, None, "no_corrected_spectrum")
            return missing, missing
        x, y, mask, grid = self.x, self.y, self.mask, self.acquisition_x
        if x.ndim != 1 or y.shape != x.shape or mask.shape != x.shape:
            raise ValueError("Corrected arrays and fit mask must match.")
        nominal = (x >= bounds[0]) & (x <= bounds[1])
        complete = (
            grid is not None and grid.size > 0
            and grid[0] <= bounds[0] and grid[-1] >= bounds[1]
            and np.all(np.isfinite(x)) and np.all(np.diff(x) > 0)
            and np.array_equal(x[nominal], grid[(grid >= bounds[0]) & (grid <= bounds[1])])
            and np.all(mask[nominal]) and np.all(np.isfinite(y[nominal]))
        )
        if not complete:
            missing = Observable(None, None, "unsupported_native_coverage")
            return missing, missing
        if not np.all(np.isfinite(y[mask])):
            missing = Observable(None, None, "non_finite_noise_sigma")
            return missing, missing
        return _native_values(x, y, mask, bounds)


@dataclass(frozen=True, slots=True)
class RegionDescriptorInputs:
    region_id: str
    original_bounds_cm1: tuple[float, float]
    records: tuple[NativeDescriptorInput, ...]


@dataclass(frozen=True, slots=True)
class ProjectionInputs:
    """Small process capsule: original projections plus per-record native inputs."""

    owner_id: str
    plan_sha256: str
    source_bindings: tuple[tuple[str, str], ...]
    regions: tuple[RegionDescriptorInputs, ...]
    projection: CohortProjection | None
    references: tuple[ReferenceRow, ...]

    def content_sha256(self) -> str:
        def array_identity(array: np.ndarray | None) -> Any:
            return None if array is None else {
                "dtype": array.dtype.str, "shape": list(array.shape),
                "sha256": sha256(array.tobytes()).hexdigest(),
            }
        return sha256(canonical_json_bytes({
            "owner_id": self.owner_id, "plan_sha256": self.plan_sha256,
            "source_bindings": self.source_bindings,
            "projection_sha256": self.projection.content_sha256() if self.projection else None,
            "references": [row.to_dict() for row in self.references],
            "regions": [{
                "region_id": region.region_id, "original_bounds_cm1": region.original_bounds_cm1,
                "records": [{
                    "record_id": row.record_id, "spot_id": row.spot_id,
                    "potential_v": row.potential_v, "applied": row.applied, "success": row.success,
                    **{name: array_identity(getattr(row, name)) for name in ("x", "y", "mask", "acquisition_x")},
                } for row in region.records],
            } for region in self.regions],
        })).hexdigest()


def capture_region_inputs(result: AnalysisResult, region: RegionAnalysisResult) -> RegionDescriptorInputs:
    sources = {record.filepath: record for record in (result.source_records or result.raw_records)}

    def copy(values, dtype) -> np.ndarray | None:
        if values is None:
            return None
        array = np.array(values, dtype=dtype, copy=True)
        array.setflags(write=False)
        return array

    records = []
    for fit in region.fits:
        source = sources.get(fit.filepath)
        grid = np.unique(source.wavenumbers) if source is not None else None
        records.append(NativeDescriptorInput(
            fit.filepath, _fit_spot_identity(fit),
            float(fit.voltage) if fit.is_voltage_applied else None,
            fit.is_voltage_applied and fit.fit_strategy == "global_voltage_set", fit.success,
            copy(fit.x_corrected, float), copy(fit.y_corrected, float),
            copy(fit.fit_mask, bool), copy(grid, float),
        ))
    lower, upper = region.region.bounds_cm1
    return RegionDescriptorInputs(region.region.region_id, (float(lower), float(upper)), tuple(records))


def capture_projection_inputs(
    result: AnalysisResult, *, owner_id: str, projection: CohortProjection | None,
    references: tuple[ReferenceRow, ...],
) -> ProjectionInputs:
    if result.plan is None or result.draft is not None:
        raise ValueError("Descriptor inputs require a resolved result.")
    sources = result.source_records or result.raw_records
    if any(record.admission_binding is None for record in sources):
        raise ValueError("Descriptor inputs require source admission bindings.")
    return ProjectionInputs(
        owner_id, result.plan.content_sha256,
        tuple((record.filepath, record.admission_binding.raw_bytes_sha256)
              for record in sources if record.admission_binding is not None),
        tuple(capture_region_inputs(result, region) for region in result.region_results),
        projection, references,
    )


def _native_values(
    x: np.ndarray, y: np.ndarray, mask: np.ndarray, bounds: tuple[float, float],
) -> tuple[Observable, Observable]:
    if not np.any(mask):
        missing = Observable(None, None, "no_masked_native_points")
        return missing, missing
    # Always estimate noise on the original mask, before cropping descriptors.
    sigma = first_difference_mad_sigma(y[mask])
    selected = mask & (x >= bounds[0]) & (x <= bounds[1])
    return centroid(x[selected], y[selected], sigma), band_area(x[selected], y[selected], sigma)


def region_window_values(
    fit: FitResult, bounds: tuple[float, float],
) -> tuple[Observable, Observable]:
    """C and A on masked native corrected points; no endpoint subtraction/refit."""
    missing = Observable(None, None, "fit_failed")
    if not fit.success:
        return missing, missing
    if fit.x_corrected is None or fit.y_corrected is None or fit.fit_mask is None:
        missing = Observable(None, None, "no_corrected_spectrum")
        return missing, missing
    x, y = np.asarray(fit.x_corrected, dtype=float), np.asarray(fit.y_corrected, dtype=float)
    mask = np.asarray(fit.fit_mask, dtype=bool)
    if x.ndim != 1 or y.shape != x.shape or mask.shape != x.shape:
        raise ValueError("Corrected arrays and fit mask must match.")
    return _native_values(x, y, mask, bounds)


def _applied_fits(region: RegionAnalysisResult) -> list[FitResult]:
    return [fit for fit in region.fits
            if fit.is_voltage_applied and fit.fit_strategy == "global_voltage_set"]


def shape_voltage_rows(region: RegionAnalysisResult) -> tuple[
    dict[tuple[float, str], tuple[np.ndarray, np.ndarray]], dict[str, float], dict[str, str],
]:
    """Per-potential normalized SPOT curves, before any cross-SPOT display mean.

    Uses the same common-SPOT, fitted-peak scale and replicate-first operations
    as ``spot_mean_voltage_view``. No interpolation or failed-curve substitution.
    """
    fits = _applied_fits(region)
    curves: dict[tuple[float, str], list[tuple[np.ndarray, np.ndarray, np.ndarray]]] = {}
    for fit in fits:
        values = _fit_curve_xy(fit) if fit.success else None
        if values is not None:
            if not all(np.all(np.isfinite(array)) for array in values):
                raise ValueError("Shape arrays must be finite.")
            curves.setdefault((float(fit.voltage), _fit_spot_identity(fit)), []).append(values)
    voltages = sorted({voltage for voltage, _spot in curves})
    spots = sorted({_fit_spot_identity(fit) for fit in fits})
    common = [spot for spot in spots if voltages and all((v, spot) in curves for v in voltages)]
    reasons = {spot: "no fitted curve at every potential" for spot in spots if spot not in common}
    scales = within_spot_scales(curves, common, voltages)
    reasons.update({spot: "no positive fitted peak to scale within SPOT"
                    for spot in common if spot not in scales})
    rows: dict[tuple[float, str], tuple[np.ndarray, np.ndarray]] = {}
    for spot in common:
        if spot not in scales:
            continue
        groups = [curves[(v, spot)] for v in voltages]
        x0 = groups[0][0][0]
        if any(not np.array_equal(x, x0) for group in groups for x, _y, _f in group):
            reasons[spot] = "native grids differ within SPOT (no interpolation)"
            continue
        for voltage, group in zip(voltages, groups, strict=True):
            rows[(voltage, spot)] = (
                x0, np.mean([y for _x, y, _f in group], axis=0) / scales[spot],
            )
    if rows:
        x0 = next(iter(rows.values()))[0]
        if any(not np.array_equal(x, x0) for x, _y in rows.values()):
            reasons.update({spot: "native grids differ between SPOTs (no interpolation)" for spot in common})
            rows.clear()
    return rows, scales, reasons


def _summary(quantity, rank, values, total) -> QuantitySummary:
    valid = [value for value in values if value is not None]
    return QuantitySummary(
        quantity, rank, float(np.median(valid)) if valid else None,
        min(valid) if valid else None, max(valid) if valid else None, len(valid), total,
    )


def _descriptor_fields(observations: list[RecordObservable], convention: RelAConvention) -> dict[str, Any]:
    valid_a = [row for row in observations if row.a is not None]
    by_voltage: dict[float, list[float]] = {}
    for row in valid_a:
        assert row.a is not None
        by_voltage.setdefault(row.potential_v, []).append(row.a)
    denominator_values = (
        [float(np.mean(values)) for _v, values in sorted(by_voltage.items())]
        if convention == "replicate_first" else [row.a for row in valid_a if row.a is not None]
    )
    denominator = float(np.mean(denominator_values)) if denominator_values else None
    rel_reason = None
    if denominator is None:
        rel_reason = "no_valid_area"
    elif not np.isfinite(denominator) or denominator <= 0:
        denominator, rel_reason = None, "non_positive_or_non_finite_denominator"
    observations = [replace(
        row, a_rel=row.a / denominator if row.a is not None and denominator is not None else None,
        a_rel_se=row.a_se / denominator if row.a_se is not None and denominator is not None else None,
        reason=(None if row.c_cm1 is not None and row.a is not None and denominator is not None
                else (row.reason if row.reason != "denominator_not_computed" else rel_reason)),
    ) for row in observations]
    valid_c = [row for row in observations if row.c_cm1 is not None]
    weighted = [row for row in valid_c if row.c_se_cm1 is not None and row.c_se_cm1 > 0]
    ols = linear_slope(np.array([row.potential_v for row in valid_c]),
                       np.array([row.c_cm1 for row in valid_c]))
    wls = linear_slope(np.array([row.potential_v for row in weighted]),
                       np.array([row.c_cm1 for row in weighted]),
                       np.array([row.c_se_cm1 for row in weighted]))
    reason = ols.reason or ols.se_reason
    if len({row.potential_v for row in valid_c}) < 3:
        reason = "fewer_than_three_potentials"
        ols, wls = replace(ols, se=None), replace(wls, se=None)
    return {
        "observables": tuple(observations),
        "c_slope_ols": ols.value, "c_slope_ols_se": ols.se,
        "c_slope_wls": wls.value, "c_slope_wls_se": wls.se,
        "c_slope_n": len(valid_c), "c_slope_reason": reason,
        "rel_a_denominator": denominator,
        "rel_a_denominator_members": tuple(row.record_id for row in observations),
        "rel_a_n_valid": len(valid_a), "rel_a_reason": rel_reason,
    }


def _component_slopes(
    region: RegionAnalysisResult, members: list[FitResult], spot: str,
) -> tuple[ComponentSlope, ...]:
    # Repeated sweeps of one physical SPOT have separate matrix-local keys.
    # Rank inside each matrix before comparing their descriptive positions.
    matrix_ids = {fit.global_fit_id or "" for fit in members}
    slopes = [slope for slope in region.spot_slopes if slope.spot_id == spot]
    ranked: dict[int, list[tuple[tuple[str, str], list[float], list[SpotSlopeResult]]]] = {}
    for matrix_id in sorted(matrix_ids):
        centers: dict[tuple[str, str], list[float]] = {}
        for fit in members:
            if fit.success and (fit.global_fit_id or "") == matrix_id:
                for component in fit.components:
                    # The fitter's covariance/slope identity uses this sentinel
                    # for an unassigned candidate, not the component ID itself.
                    key = (component.candidate_id or "unassigned", component.component_id)
                    centers.setdefault(key, []).append(float(component.center_cm1))
        medians = {key: float(np.median(values)) for key, values in centers.items()}
        matrix_slopes = [slope for slope in slopes if not matrix_id or slope.matrix_id == matrix_id]
        for slope in matrix_slopes:
            centers.setdefault((slope.candidate_id, slope.component_id), [])
        keys = sorted(centers, key=lambda key: (medians.get(key, float("inf")), key))
        for rank, key in enumerate(keys, 1):
            matches = [s for s in matrix_slopes if (s.candidate_id, s.component_id) == key]
            ranked.setdefault(rank, []).append((key, centers[key], matches))

    rows = []
    for rank, groups in sorted(ranked.items()):
        keys = {key for key, _centers, _slopes in groups}
        values = [center for _key, centers, _slopes in groups for center in centers]
        matches = [slope for _key, _centers, slopes in groups for slope in slopes]
        median = float(np.median(values)) if values else None
        if len(keys) > 1:
            rows.append(ComponentSlope(
                rank, median, "unassigned", f"rank-{rank}-unassigned",
                "slope_ineligible_candidate_identity", 0, None, None,
                "candidate_identity_differs_between_matrices",
            ))
            continue
        key = next(iter(keys))
        # There is no registered pooling rule for independent sweep slopes.
        # Keep them in the result; never select the first or fabricate an SE.
        slope = matches[0] if len(groups) == 1 and len(matches) == 1 else None
        reason = "multiple_matrix_slopes_require_review" if len(groups) > 1 or len(matches) > 1 else "no_slope_result"
        rows.append(ComponentSlope(
            rank, median, key[0], key[1], slope.status if slope else "no_slope_result",
            slope.voltage_count if slope else 0, slope.slope if slope else None,
            slope.standard_error if slope else None,
            slope.uncertainty_unavailable_reason if slope else reason,
        ))
    return tuple(rows)


def _summarize_region(region: RegionAnalysisResult, convention: RelAConvention) -> RegionProjection:
    fits = _applied_fits(region)
    shape_rows, scales, shape_reasons = shape_voltage_rows(region)
    spots = []
    for spot in sorted({_fit_spot_identity(fit) for fit in fits}):
        members = [fit for fit in fits if _fit_spot_identity(fit) == spot]
        observations = []
        for fit in members:
            c, a = region_window_values(fit, region.region.bounds_cm1)
            observations.append(RecordObservable(
                fit.filepath, float(fit.voltage), c.value, c.se, a.value, a.se, None, None,
                c.reason or a.reason or "denominator_not_computed",
            ))
        descriptor_fields = _descriptor_fields(observations, convention)
        curves = [values for (_v, s), values in sorted(shape_rows.items()) if s == spot]
        shape_y = tuple(float(v) for v in np.mean([y for _x, y in curves], axis=0)) if curves else ()
        spots.append(SpotQuantities(
            spot_id=spot, record_count=len(members), centre_slopes=_component_slopes(region, members, spot),
            shape_x_cm1=tuple(float(v) for v in curves[0][0]) if curves else (), shape_y=shape_y,
            shape_scale=scales.get(spot) if curves else None, shape_n_potentials=len(curves),
            shape_reason=None if curves else shape_reasons.get(spot, "no_shape_curves"),
            **descriptor_fields,
        ))
    summaries = [_summary("c_slope_ols", None, [s.c_slope_ols for s in spots], len(spots)),
                 _summary("c_slope_wls", None, [s.c_slope_wls for s in spots], len(spots))]
    for rank in range(1, region.final_decision.choice.component_count + 1):
        summaries.append(_summary("centre_slope", rank,
                                  [next((c.slope_cm1_per_v for c in s.centre_slopes if c.rank == rank), None)
                                   for s in spots], len(spots)))
    return RegionProjection(region.region.region_id, region.region.bounds_cm1,
                            region.final_decision.choice.component_count, tuple(spots), tuple(summaries))


def summarize_cohort(
    result: AnalysisResult, cohort: CohortEntry, *,
    c_window: CWindowRule = "region", rel_a_convention: RelAConvention = "replicate_first",
    ca_bounds_cm1: tuple[float, float] | None = None,
) -> CohortProjection:
    """Project one resolved result without loading a source or running a fitter."""
    if result.plan is None or result.draft is not None:
        raise ValueError("A cohort projection requires a resolved result without a draft.")
    if c_window != "region" or rel_a_convention not in ("replicate_first", "record_mean"):
        raise ValueError("Unsupported comparison descriptor convention.")
    sources = result.source_records or result.raw_records
    if set(cohort.member_paths) != {record.filepath for record in sources}:
        raise ValueError("Cohort membership differs from the resolved result.")
    bindings = [record.admission_binding for record in sources]
    if any(binding is None for binding in bindings):
        raise ValueError("Every projected source requires its producer admission binding.")
    projection = CohortProjection(
        cohort.cohort_id, cohort.molecule, cohort.metal_folder_label, cohort.date,
        tuple(_summarize_region(region, rel_a_convention) for region in result.region_results),
        result.plan.content_sha256, acquisition_profile_sha256(result.plan.acquisition_profile),
        tuple(record.filepath for record in sources),
        tuple(binding.raw_bytes_sha256 for binding in bindings if binding is not None),
        rel_a_convention, metal_confirmed=cohort.metal_confirmed,
    )
    if ca_bounds_cm1 is None:
        return projection
    inputs = capture_projection_inputs(result, owner_id=cohort.cohort_id, projection=projection, references=())
    projected, _ = project_comparison_inputs(inputs, ca_bounds_cm1=ca_bounds_cm1)
    assert projected is not None
    return projected


def project_comparison_inputs(
    inputs: ProjectionInputs, *, ca_bounds_cm1: tuple[float, float] | None,
    unavailable_reason: str | None = None, rel_a_convention: RelAConvention = "replicate_first",
) -> tuple[CohortProjection | None, tuple[ReferenceRow, ...]]:
    """Recompute C/A only; copy all fitted, shape and source identities exactly."""
    from .reference_records import project_reference_inputs

    if (ca_bounds_cm1 is None) != (unavailable_reason is not None):
        raise ValueError("Unavailable descriptor bounds require an explicit reason.")
    regions = []
    projection = inputs.projection
    for region in (() if projection is None else projection.regions):
        assert projection is not None
        native = next(item for item in inputs.regions if item.region_id == region.region_id)
        bounds = descriptor_bounds(ca_bounds_cm1, native.original_bounds_cm1) if ca_bounds_cm1 else None
        by_id = {row.record_id: row for row in native.records}
        spots = []
        for spot in region.spots:
            observations = []
            for row in spot.observables:
                if bounds is None:
                    c = a = Observable(None, None, unavailable_reason)
                else:
                    c, a = by_id[row.record_id].values(bounds)
                observations.append(replace(
                    row, c_cm1=c.value, c_se_cm1=c.se, a=a.value, a_se=a.se,
                    a_rel=None, a_rel_se=None, reason=c.reason or a.reason or "denominator_not_computed",
                ))
            spots.append(replace(spot, **_descriptor_fields(observations, projection.rel_a_convention)))
        summaries = tuple(
            _summary(s.quantity, None, [getattr(spot, s.quantity) for spot in spots], len(spots))
            if s.quantity in ("c_slope_ols", "c_slope_wls") else s for s in region.summaries
        )
        # WP0 requires increasing bounds. With no applicable intersection retain
        # the original field, but publish no descriptors and an explicit audit.
        regions.append(replace(region, window_cm1=bounds or region.window_cm1,
                               spots=tuple(spots), summaries=summaries))
    references = tuple(
        row for region in inputs.regions for row in project_reference_inputs(
            tuple(row for row in inputs.references if row.region_id == region.region_id), region,
            ca_bounds_cm1=ca_bounds_cm1, unavailable_reason=unavailable_reason,
            rel_a_convention=rel_a_convention,
        )
    )
    return replace(projection, regions=tuple(regions)) if projection is not None else None, references
