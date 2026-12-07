from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Iterable, Literal, Optional, Tuple

import numpy as np

from ._covariance_math import covariance_bilinear
from .publication_aggregation import AggregateProvenance, covariance_identity
from .publication_inference import (
    ARITHMETIC_AGGREGATE_PRODUCER,
    CONDITIONAL_AGGREGATE_PRODUCER,
    CONDITIONAL_GLS_ASSUMPTIONS,
    CONDITIONAL_GLS_PRODUCER,
    DESCRIPTIVE_OLS_PRODUCER,
    SlopeInference,
)

from .types import (
    AggregateSlopeResult,
    FitResult,
    MatrixFitProvenance,
    SlopeCovariance,
    SlopeCovarianceOrderEntry,
    SpectralRecord,
    SpotSlopeResult,
    canonical_sha256,
)


_COVARIANCE_CONDITION_LIMIT = 1.0e12
_NORMAL_95 = 1.959963984540054
_SLOPE_INTERVAL_TYPE = "local-linear correlated-covariance 95% interval"


def group_by_folder(records: list[SpectralRecord]) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = {}
    for record in records:
        groups.setdefault(record.spot_folder, []).append(record.filepath)
    return groups


def group_by_letter(records: list[SpectralRecord]) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = {}
    for record in records:
        key = record.spot_letter if record.spot_letter is not None else "None"
        groups.setdefault(key, []).append(record.filepath)
    return groups


def group_all(records: list[SpectralRecord]) -> dict[str, list[str]]:
    return {"All": [record.filepath for record in records]}


def _usable_covariance(values: np.ndarray | None, size: int) -> bool:
    if (
        values is None
        or values.ndim != 2
        or values.shape != (size, size)
        or size == 0
        or not np.all(np.isfinite(values))
    ):
        return False
    try:
        return bool(
            np.linalg.matrix_rank(values) == size
            and np.isfinite(np.linalg.cond(values))
            and np.linalg.cond(values) <= _COVARIANCE_CONDITION_LIMIT
        )
    except np.linalg.LinAlgError:
        return False


def _linear_map_gls(
    voltages: np.ndarray,
    covariance: np.ndarray,
) -> np.ndarray | None:
    if not _usable_covariance(covariance, voltages.size):
        return None
    design = np.column_stack((np.ones(voltages.size, dtype=float), voltages))
    try:
        solved_design = np.linalg.solve(covariance, design)
        normal = design.T @ solved_design
        if not _usable_covariance(normal, 2):
            return None
        return np.linalg.solve(normal, solved_design.T)
    except np.linalg.LinAlgError:
        return None


def _descriptive_slope(voltages: np.ndarray, centers: np.ndarray) -> float:
    design = np.column_stack((np.ones(voltages.size, dtype=float), voltages))
    coefficients, _residuals, rank, _singular_values = np.linalg.lstsq(
        design, centers, rcond=None
    )
    return float(coefficients[1]) if rank == 2 else np.nan


def _inference_contract(
    item: SpotSlopeResult | AggregateSlopeResult,
    voltage_range: tuple[float, float] | None,
) -> SlopeInference:
    aggregate = isinstance(item, AggregateSlopeResult)
    available = item.interval_95 is not None
    if available:
        kind = "native_weight_gls"
        producer = CONDITIONAL_AGGREGATE_PRODUCER if aggregate else CONDITIONAL_GLS_PRODUCER
    elif item.method == "none":
        kind, producer = "none", None
    elif item.method == "arithmetic_mean_spot_slopes":
        kind, producer = "equal_observed_mean", ARITHMETIC_AGGREGATE_PRODUCER
    else:
        kind, producer = "descriptive_ols", DESCRIPTIVE_OLS_PRODUCER
    return SlopeInference(
        quantity_kind="design_projection", estimator_kind=kind,
        uncertainty_kind="conditional_fit_covariance" if available else "none",
        voltage_range_v=voltage_range, center_definition="component_model_maximum",
        target_population="observed_spot_slopes" if aggregate else "observed_spot_slope",
        producer_id=producer, interval_status="available" if available else "unavailable",
        confidence_level=0.95 if available else None,
        conditioning=CONDITIONAL_GLS_ASSUMPTIONS if available else (),
        uncertainty_unavailable_reason=item.uncertainty_unavailable_reason,
        plug_in_covariance=available,
    )


def _annotate_aggregate(
    result: AggregateSlopeResult,
    members: list[SpotSlopeResult],
    covariance: SlopeCovariance | None,
) -> AggregateSlopeResult:
    valid = [item for item in members if item.slope is not None and np.isfinite(item.slope)]
    identities = tuple(item.identity for item in valid)
    count = len(valid)
    effective = None
    source = None
    source_id = None
    if result.standard_error is not None:
        index = {} if covariance is None else {row.identity: i for i, row in enumerate(covariance.order)}
        if covariance is not None and all(identity in index for identity in identities):
            indices = [index[identity] for identity in identities]
            candidate = covariance.values[np.ix_(indices, indices)]
            if _usable_covariance(candidate, count):
                effective = candidate
                source = covariance.source
                source_id = covariance_identity(covariance.values, covariance.scalar_identity, source)
        if effective is None and count == 1:
            effective = np.asarray([[result.standard_error ** 2]])
            source = "spot_interval_variance"
    if result.method == "correlated_gls_spot_slopes":
        kind = "native_weight_gls"
        solved = np.linalg.solve(effective, np.ones(count))
        weights = tuple(solved / solved.sum())
    elif count == 1:
        kind, weights = "single_observed", (1.0,)
    elif count:
        kind, weights = "equal_weight_observed", tuple(np.full(count, 1.0 / count))
    else:
        kind, weights = "unavailable", ()
    contexts = [item.inference for item in valid if item.inference is not None]
    complete_context = contexts and len(contexts) == count
    target_id = contexts[0].target_id if complete_context else None
    estimate_ids = tuple(context.estimate_id for context in contexts)
    if len(estimate_ids) != count or any(value is None for value in estimate_ids):
        estimate_ids = ()
    provenance = AggregateProvenance(
        aggregate_kind=kind, ordered_member_ids=identities, actual_weights=weights,
        effective_covariance=effective, covariance_source=source, source_covariance_id=source_id,
        fallback_reason=result.uncertainty_unavailable_reason if effective is None else None,
        target_id=target_id, ordered_estimate_ids=estimate_ids,
    )
    provenance.validate_result(result.mean_slope, result.standard_error, [item.slope for item in valid], result.method)
    inference = _inference_contract(result, contexts[0].voltage_range_v) if complete_context else None
    return replace(result, inference=inference, aggregation=provenance)


def aggregate_spot_slopes(
    spot_slopes: Iterable[SpotSlopeResult],
    slope_covariance: SlopeCovariance | None,
    *,
    location_free_order: bool = True,
    withhold_incompatible_targets: bool = False,
) -> tuple[AggregateSlopeResult, ...]:
    """Aggregate spot estimates without pooling raw fitted centers.

    Incompatible targets raise unless explicitly withheld. Withheld results
    retain membership counts but have no shared target or aggregation algebra.
    """

    slopes = tuple(spot_slopes)
    if len({item.identity for item in slopes}) != len(slopes):
        raise ValueError("Cannot aggregate duplicate slope identities.")
    grouped: dict[tuple[str, str, str], list[SpotSlopeResult]] = {}
    for item in slopes:
        grouped.setdefault(
            (item.region_id, item.candidate_id, item.component_id), []
        ).append(item)

    covariance_index = (
        {}
        if slope_covariance is None
        else {
            entry.identity: index
            for index, entry in enumerate(slope_covariance.order)
        }
    )
    results: list[AggregateSlopeResult] = []
    # Groups keep the first-appearance order of the input rows.  Region,
    # candidate and component ids hash folder paths, so sorting by them would
    # reorder the output when data move.  Member order and arithmetic follow the
    # input as given, which archived reports rely on when replaying stored rows.
    # The frozen legacy policy keeps its archived id order.
    for identity in grouped if location_free_order else sorted(grouped):
        region_id, candidate_id, component_id = identity
        all_spots = grouped[identity]
        if len({item.selected_choice_id for item in all_spots}) != 1:
            raise ValueError("Cannot aggregate slopes with mixed selected model choices.")
        valid = [item for item in all_spots if item.slope is not None and np.isfinite(item.slope)]
        total_count = len(all_spots)
        valid_count = len(valid)
        contexts = [item.inference for item in valid]
        if any(context is not None for context in contexts):
            if any(context is None for context in contexts) or len({
                (context.quantity_kind, context.center_definition, context.voltage_range_v,
                 context.target_population, context.target_id)
                for context in contexts if context is not None
            }) != 1:
                if not withhold_incompatible_targets:
                    raise ValueError("Cannot aggregate slopes with different or unknown target mappings.")
                results.append(
                    AggregateSlopeResult(
                        region_id, candidate_id, component_id,
                        "aggregate_slope_unavailable_incompatible_targets",
                        "none", valid_count, total_count,
                        uncertainty_unavailable_reason="incompatible_target_mappings",
                    )
                )
                continue
        if valid_count == 0:
            results.append(
                AggregateSlopeResult(
                    region_id,
                    candidate_id,
                    component_id,
                    "aggregate_slope_unavailable_no_valid_spots",
                    "none",
                    0,
                    total_count,
                    uncertainty_unavailable_reason="no_valid_spot_slopes",
                )
            )
            continue

        values = np.asarray([item.slope for item in valid], dtype=float)
        indices = [covariance_index.get(item.identity) for item in valid]
        covariance_slice: np.ndarray | None = None
        if slope_covariance is not None and all(index is not None for index in indices):
            integer_indices = np.asarray(indices, dtype=int)
            candidate_slice = slope_covariance.values[
                np.ix_(integer_indices, integer_indices)
            ]
            if _usable_covariance(candidate_slice, valid_count):
                covariance_slice = candidate_slice

        if valid_count == 1:
            mean = float(values[0])
            propagated_standard_error = valid[0].standard_error
            if covariance_slice is None and propagated_standard_error is None:
                results.append(
                    AggregateSlopeResult(
                        region_id,
                        candidate_id,
                        component_id,
                        "aggregate_slope_single_spot",
                        "single_spot",
                        1,
                        total_count,
                        mean_slope=mean,
                        uncertainty_unavailable_reason="single_spot_uncertainty_unavailable",
                    )
                )
            else:
                standard_error = (
                    float(propagated_standard_error)
                    if covariance_slice is None
                    else float(np.sqrt(covariance_slice[0, 0]))
                )
                results.append(
                    AggregateSlopeResult(
                        region_id,
                        candidate_id,
                        component_id,
                        "aggregate_slope_single_spot",
                        "single_spot",
                        1,
                        total_count,
                        mean_slope=mean,
                        standard_error=standard_error,
                        interval_95=(
                            mean - _NORMAL_95 * standard_error,
                            mean + _NORMAL_95 * standard_error,
                        ),
                        interval_type=_SLOPE_INTERVAL_TYPE,
                    )
                )
            continue

        between_spot_sd = float(np.std(values, ddof=1))
        if covariance_slice is None:
            results.append(
                AggregateSlopeResult(
                    region_id,
                    candidate_id,
                    component_id,
                    "aggregate_slope_ci_unavailable",
                    "arithmetic_mean_spot_slopes",
                    valid_count,
                    total_count,
                    mean_slope=float(np.mean(values)),
                    uncertainty_unavailable_reason="correlated_covariance_unavailable",
                    between_spot_sd=between_spot_sd,
                )
            )
            continue

        ones = np.ones(valid_count, dtype=float)
        try:
            solved_ones = np.linalg.solve(covariance_slice, ones)
        except np.linalg.LinAlgError:
            solved_ones = np.empty(0, dtype=float)
        denominator = float(ones @ solved_ones) if solved_ones.size else np.nan
        if not np.isfinite(denominator) or denominator <= 0.0:
            results.append(
                AggregateSlopeResult(
                    region_id,
                    candidate_id,
                    component_id,
                    "aggregate_slope_ci_unavailable",
                    "arithmetic_mean_spot_slopes",
                    valid_count,
                    total_count,
                    mean_slope=float(np.mean(values)),
                    uncertainty_unavailable_reason="correlated_covariance_unavailable",
                    between_spot_sd=between_spot_sd,
                )
            )
            continue
        mean = float((solved_ones @ values) / denominator)
        standard_error = float(np.sqrt(1.0 / denominator))
        results.append(
            AggregateSlopeResult(
                region_id,
                candidate_id,
                component_id,
                "aggregate_slope_available",
                "correlated_gls_spot_slopes",
                valid_count,
                total_count,
                mean_slope=mean,
                standard_error=standard_error,
                interval_95=(
                    mean - _NORMAL_95 * standard_error,
                    mean + _NORMAL_95 * standard_error,
                ),
                interval_type=_SLOPE_INTERVAL_TYPE,
                between_spot_sd=between_spot_sd,
            )
        )
    return tuple(
        item if item.status == "aggregate_slope_unavailable_incompatible_targets" else
        _annotate_aggregate(item, grouped[(item.region_id, item.candidate_id, item.component_id)], slope_covariance)
        for item in results
    )


RemlSpotSlopeStatus = Literal[
    "available",
    "unavailable_single_spot",
    "unavailable_no_covariance",
    "unavailable_reml_failed",
]


@dataclass(frozen=True, slots=True)
class RemlSpotSlopeSummary:
    """Descriptive between-SPOT REML heterogeneity summary alongside GLS."""

    region_id: str
    candidate_id: str
    component_id: str
    status: RemlSpotSlopeStatus
    valid_spot_count: int
    total_spot_count: int
    reml_mean_slope: float | None = None
    reml_standard_error: float | None = None
    reml_interval_95: tuple[float, float] | None = None
    between_spot_tau: float | None = None
    between_spot_variance: float | None = None
    reason: str | None = None


def summarize_spot_slopes_reml(
    spot_slopes: Iterable[SpotSlopeResult],
    slope_covariance: SlopeCovariance | None,
    *,
    location_free_order: bool = True,
    maxiter: int = 200,
) -> tuple[RemlSpotSlopeSummary, ...]:
    """Summarize multi-SPOT random-effects heterogeneity via REML without altering GLS."""
    from .stark_hierarchy import _reml

    slopes = tuple(spot_slopes)
    if len({item.identity for item in slopes}) != len(slopes):
        raise ValueError("Cannot summarize duplicate slope identities.")
    grouped: dict[tuple[str, str, str], list[SpotSlopeResult]] = {}
    for item in slopes:
        grouped.setdefault(
            (item.region_id, item.candidate_id, item.component_id), []
        ).append(item)

    covariance_index = (
        {}
        if slope_covariance is None
        else {
            entry.identity: index
            for index, entry in enumerate(slope_covariance.order)
        }
    )
    summaries: list[RemlSpotSlopeSummary] = []
    for identity in grouped if location_free_order else sorted(grouped):
        region_id, candidate_id, component_id = identity
        all_spots = grouped[identity]
        if len({item.selected_choice_id for item in all_spots}) != 1:
            raise ValueError("Cannot summarize slopes with mixed selected model choices.")
        valid = [
            item
            for item in all_spots
            if item.slope is not None and np.isfinite(item.slope)
        ]
        total_count = len(all_spots)
        valid_count = len(valid)
        if valid_count < 2:
            summaries.append(
                RemlSpotSlopeSummary(
                    region_id=region_id,
                    candidate_id=candidate_id,
                    component_id=component_id,
                    status="unavailable_single_spot",
                    valid_spot_count=valid_count,
                    total_spot_count=total_count,
                    reason="fewer_than_two_valid_spots",
                )
            )
            continue

        values = np.asarray([float(item.slope) for item in valid], dtype=float)
        indices = [covariance_index.get(item.identity) for item in valid]
        within_cov: np.ndarray | None = None
        if slope_covariance is not None and all(index is not None for index in indices):
            integer_indices = np.asarray(indices, dtype=int)
            candidate_slice = slope_covariance.values[
                np.ix_(integer_indices, integer_indices)
            ]
            if _usable_covariance(candidate_slice, valid_count):
                within_cov = candidate_slice
        if within_cov is None and all(
            item.standard_error is not None
            and np.isfinite(item.standard_error)
            and float(item.standard_error) > 0.0
            for item in valid
        ):
            candidate_diag = np.diag(
                np.asarray([float(item.standard_error) ** 2 for item in valid], dtype=float)
            )
            if _usable_covariance(candidate_diag, valid_count):
                within_cov = candidate_diag

        if within_cov is None:
            summaries.append(
                RemlSpotSlopeSummary(
                    region_id=region_id,
                    candidate_id=candidate_id,
                    component_id=component_id,
                    status="unavailable_no_covariance",
                    valid_spot_count=valid_count,
                    total_spot_count=total_count,
                    reason="within_spot_covariance_unavailable",
                )
            )
            continue

        fit = _reml(
            values,
            within_cov,
            [np.eye(valid_count, dtype=float)],
            maxiter=maxiter,
        )
        if not fit.get("fit_success"):
            summaries.append(
                RemlSpotSlopeSummary(
                    region_id=region_id,
                    candidate_id=candidate_id,
                    component_id=component_id,
                    status="unavailable_reml_failed",
                    valid_spot_count=valid_count,
                    total_spot_count=total_count,
                    reason=str(fit.get("reason", "reml_optimizer_failed")),
                )
            )
            continue

        mean = float(fit["mean"])
        mean_variance = float(fit["mean_variance"])
        variance_values = fit.get("variance_values") or (0.0,)
        tau2 = max(float(variance_values[0]), 0.0)
        se = float(np.sqrt(max(mean_variance, 0.0)))
        tau = float(np.sqrt(tau2))
        if not (np.isfinite(mean) and np.isfinite(se) and np.isfinite(tau)):
            summaries.append(
                RemlSpotSlopeSummary(
                    region_id=region_id,
                    candidate_id=candidate_id,
                    component_id=component_id,
                    status="unavailable_reml_failed",
                    valid_spot_count=valid_count,
                    total_spot_count=total_count,
                    reason="nonfinite_reml_estimate",
                )
            )
            continue

        summaries.append(
            RemlSpotSlopeSummary(
                region_id=region_id,
                candidate_id=candidate_id,
                component_id=component_id,
                status="available",
                valid_spot_count=valid_count,
                total_spot_count=total_count,
                reml_mean_slope=mean,
                reml_standard_error=se,
                reml_interval_95=(
                    mean - _NORMAL_95 * se,
                    mean + _NORMAL_95 * se,
                ),
                between_spot_tau=tau,
                between_spot_variance=tau2,
            )
        )
    return tuple(summaries)


def fallback_center_axis_ids(
    provenance: MatrixFitProvenance,
    fit_results: Iterable[FitResult],
    region_id: str,
    *,
    location_free_order: bool = True,
) -> tuple[tuple[str, str, str, str, str, str], ...]:
    """Center axes of a fitted matrix that has no center covariance.

    The axes follow the fitter's objective rows, the order the covariance path
    uses, so the potentials of one band line up the same way in every SPOT.
    Fit order follows file names, which put "+0.0V" before "-0.2V"; the
    ordered potentials enter the publication target id, so that order would
    split one band's SPOTs into separate targets.  The frozen legacy policy
    keeps its archived fit order.  A fitted row outside the objective rows is
    an identity error, not a row to order by its path, so it raises.
    """

    fits = [
        fit
        for fit in fit_results
        if fit.success
        and fit.region_id == region_id
        and fit.fit_strategy == "global_voltage_set"
        and fit.global_fit_id == provenance.matrix_id
        and fit.is_voltage_applied
        and np.isfinite(fit.voltage)
    ]
    if location_free_order:
        position = {
            row_id[3]: index for index, row_id in enumerate(provenance.objective_row_ids)
        }
        missing = [fit.filepath for fit in fits if fit.filepath not in position]
        if missing:
            raise ValueError(
                "A fitted matrix row is missing from its objective rows: "
                + ", ".join(missing)
            )
        fits.sort(key=lambda fit: position[fit.filepath])
    return tuple(
        (
            provenance.matrix_id,
            (fit.spot_letter or fit.spot_folder).strip(),
            float(np.float64(fit.voltage)).hex(),
            fit.filepath,
            component.candidate_id,
            component.component_id,
        )
        for fit in fits
        for component in fit.components
        if component.candidate_id
    )


def compute_correlated_slope_inference(
    region_id: str,
    selected_choice_id: str,
    fit_results: Iterable[FitResult],
    matrix_fit_provenance: Iterable[MatrixFitProvenance],
    *,
    diagnostic_collector: dict[tuple[str, ...], dict[str, Any]] | None = None,
    basis_collector: dict[tuple[str, ...], dict[str, Any]] | None = None,
    location_free_order: bool = True,
) -> tuple[
    tuple[SpotSlopeResult, ...],
    SlopeCovariance | None,
    tuple[AggregateSlopeResult, ...],
]:
    """Infer per-spot and aggregate slopes from successful global matrix fits.

    Covariance-aware estimates retain every correlation induced by the shared
    spectral fit.  When any required covariance solve is unsafe, only an
    explicitly descriptive point estimate is returned.

    Output order does not depend on folder location: matrix blocks follow
    their SPOT ids and fitted content, and rows inside a block follow the
    fitted-centre component index and then the SPOT id.
    """

    fits = tuple(fit_results)
    provenances = tuple(
        item
        for item in matrix_fit_provenance
        if item.fit_status == "fit_success"
        and item.choice_id == selected_choice_id
    )
    if not location_free_order:
        # The frozen legacy policy keeps its archived matrix_id order.
        provenances = tuple(sorted(provenances, key=lambda item: item.matrix_id))
    spot_results: list[SpotSlopeResult] = []
    voltage_ranges: dict[tuple[str, ...], tuple[float, float] | None] = {}
    covariance_blocks: list[np.ndarray] = []
    covariance_orders: list[SlopeCovarianceOrderEntry] = []
    # Per matrix: order key, slice of spot_results, usable slope block and its
    # row order.  Blocks are placed only after every matrix is evaluated.
    matrix_outputs: list[
        tuple[tuple[Any, ...], int, int, np.ndarray | None, list[SlopeCovarianceOrderEntry]]
    ] = []

    for provenance in provenances:
        matrix_start = len(spot_results)
        matrix_block: np.ndarray | None = None
        center_covariance = provenance.center_covariance
        order = () if center_covariance is None else center_covariance.order
        if center_covariance is None:
            axis_identities = provenance.center_covariance_axis_ids
            order_records = tuple(
                (matrix_id, spot_id, voltage_hex, record_id, candidate_id, component_id)
                for matrix_id, spot_id, voltage_hex, record_id, candidate_id, component_id
                in axis_identities
            )
        else:
            order_records = tuple(entry.identity for entry in order)

        if not order_records:
            order_records = fallback_center_axis_ids(
                provenance, fits, region_id, location_free_order=location_free_order
            )

        grouped_axes: dict[tuple[str, str, str], list[int]] = {}
        centers = np.full(len(order_records), np.nan, dtype=float)
        identity_valid = np.ones(len(order_records), dtype=bool)
        for axis_index, axis in enumerate(order_records):
            matrix_id, spot_id, voltage_hex, record_id, candidate_id, component_id = axis
            grouped_axes.setdefault((candidate_id, component_id, spot_id), []).append(axis_index)
            matching_components = [
                component
                for fit in fits
                if fit.success
                and fit.region_id == region_id
                and fit.fit_strategy == "global_voltage_set"
                and fit.global_fit_id == matrix_id
                and fit.filepath == record_id
                and fit.is_voltage_applied
                and np.isfinite(fit.voltage)
                and float(np.float64(fit.voltage)).hex() == voltage_hex
                and (fit.spot_letter or fit.spot_folder).strip() == spot_id
                for component in fit.components
                if component.candidate_id == candidate_id
                and component.component_id == component_id
                and np.isfinite(component.center_cm1)
            ]
            if len(matching_components) != 1:
                identity_valid[axis_index] = False
            else:
                centers[axis_index] = matching_components[0].center_cm1

        matrix_covariance = (
            None
            if center_covariance is None
            else np.asarray(center_covariance.values, dtype=float)
        )
        matrix_covariance_valid = _usable_covariance(
            matrix_covariance, len(order_records)
        )
        matrix_maps: list[np.ndarray] = []
        matrix_map_orders: list[SlopeCovarianceOrderEntry] = []
        # Axes repeat one (candidate, component) suffix sequence per spectrum,
        # ordered by fitted centre, so first appearance gives the component
        # index without relying on path-derived candidate ids.
        component_rank: dict[tuple[str, str], int] = {}
        for axis in order_records:
            component_rank.setdefault((axis[4], axis[5]), len(component_rank))

        for candidate_id, component_id, spot_id in sorted(
            grouped_axes,
            key=(
                (lambda key: (component_rank[(key[0], key[1])], key[2]))
                if location_free_order
                else None
            ),
        ):
            axis_indices = np.asarray(
                grouped_axes[(candidate_id, component_id, spot_id)], dtype=int
            )
            voltage_groups: dict[float, list[int]] = {}
            for axis_index in axis_indices:
                voltage = float.fromhex(order_records[axis_index][2])
                voltage_groups.setdefault(voltage, []).append(int(axis_index))
            voltages = np.asarray(sorted(voltage_groups), dtype=float)
            slope_identity = (
                region_id,
                provenance.matrix_id,
                selected_choice_id,
                candidate_id,
                component_id,
                spot_id,
            )
            voltage_ranges[slope_identity] = (
                (float(voltages.min()), float(voltages.max())) if voltages.size else None
            )
            basis = None
            if basis_collector is not None:
                basis = {
                    "row_identity": slope_identity,
                    "center_axis_order": order_records,
                    "member_axis_indices": axis_indices.copy(),
                    "original_centers_cm1": centers.copy(),
                    "identity_valid_mask": identity_valid.copy(),
                    "matrix_covariance_cm2": None if matrix_covariance is None else matrix_covariance.copy(),
                    "matrix_covariance_usable": matrix_covariance_valid,
                    "matrix_input_sha256": provenance.matrix_input_sha256,
                    "assessment_input_sha256": provenance.assessment_input_sha256,
                    "center_covariance_source": provenance.covariance_source,
                    "center_covariance_method": provenance.covariance_method,
                    "collapsed_potentials_v": voltages.copy(),
                    "collapse_transform": None,
                    "collapsed_centers_cm1": None,
                    "collapsed_covariance_cm2": None,
                    "collapsed_slope_map": None,
                    "full_slope_map": None,
                }
                basis_collector[slope_identity] = basis
            if np.any(~identity_valid[axis_indices]):
                spot_results.append(
                    SpotSlopeResult(
                        *slope_identity,
                        status="slope_ineligible_candidate_identity",
                        method="none",
                        voltage_count=int(voltages.size),
                        uncertainty_unavailable_reason="candidate_component_identity_unavailable",
                    )
                )
                continue
            if voltages.size < 3:
                spot_results.append(
                    SpotSlopeResult(
                        *slope_identity,
                        status="slope_ineligible_insufficient_voltage",
                        method="none",
                        voltage_count=int(voltages.size),
                        uncertainty_unavailable_reason="fewer_than_three_distinct_voltages",
                    )
                )
                continue

            transform = np.zeros((voltages.size, len(order_records)), dtype=float)
            covariance_available = matrix_covariance_valid
            for group_index, voltage in enumerate(voltages):
                indices = np.asarray(voltage_groups[float(voltage)], dtype=int)
                weights = np.full(indices.size, 1.0 / indices.size, dtype=float)
                covariance_slice = (
                    None
                    if matrix_covariance is None
                    else matrix_covariance[np.ix_(indices, indices)]
                )
                if covariance_available and _usable_covariance(
                    covariance_slice, indices.size
                ):
                    try:
                        ones = np.ones(indices.size, dtype=float)
                        solved = np.linalg.solve(covariance_slice, ones)
                        denominator = float(ones @ solved)
                        if not np.isfinite(denominator) or denominator <= 0.0:
                            covariance_available = False
                        else:
                            weights = solved / denominator
                    except np.linalg.LinAlgError:
                        covariance_available = False
                else:
                    covariance_available = False
                transform[group_index, indices] = weights

            collapsed_centers = transform[:, axis_indices] @ centers[axis_indices]
            if basis is not None:
                basis["collapse_transform"] = transform.copy()
                basis["collapsed_centers_cm1"] = collapsed_centers.copy()
            if not np.all(np.isfinite(collapsed_centers)):
                spot_results.append(
                    SpotSlopeResult(
                        *slope_identity,
                        status="slope_ineligible_candidate_identity",
                        method="none",
                        voltage_count=int(voltages.size),
                        uncertainty_unavailable_reason="candidate_component_identity_unavailable",
                    )
                )
                continue

            cell_covariance = None
            if covariance_available and matrix_covariance is not None:
                cell_covariance = transform @ matrix_covariance @ transform.T
                linear_map = _linear_map_gls(voltages, cell_covariance)
            else:
                linear_map = None
            if basis is not None:
                basis["collapsed_covariance_cm2"] = None if cell_covariance is None else cell_covariance.copy()
            if linear_map is None:
                if diagnostic_collector is not None:
                    diagnostic_collector[slope_identity] = _center_trend_diagnostic(
                        voltages, collapsed_centers, None, None
                    )
                spot_results.append(
                    SpotSlopeResult(
                        *slope_identity,
                        status="slope_ci_unavailable",
                        method="descriptive_ols",
                        voltage_count=int(voltages.size),
                        slope=_descriptive_slope(voltages, collapsed_centers),
                        uncertainty_unavailable_reason="correlated_center_covariance_unavailable",
                    )
                )
                continue

            coefficients = linear_map @ collapsed_centers
            slope_map = linear_map[1] @ transform
            slope_variance = covariance_bilinear(slope_map, matrix_covariance, slope_map)
            if not np.isfinite(slope_variance) or slope_variance < 0.0:
                if diagnostic_collector is not None:
                    diagnostic_collector[slope_identity] = _center_trend_diagnostic(
                        voltages, collapsed_centers, None, None
                    )
                spot_results.append(
                    SpotSlopeResult(
                        *slope_identity,
                        status="slope_ci_unavailable",
                        method="descriptive_ols",
                        voltage_count=int(voltages.size),
                        slope=_descriptive_slope(voltages, collapsed_centers),
                        uncertainty_unavailable_reason="correlated_center_covariance_unavailable",
                    )
                )
                continue
            slope = float(coefficients[1])
            if diagnostic_collector is not None:
                diagnostic_collector[slope_identity] = _center_trend_diagnostic(
                    voltages, collapsed_centers, cell_covariance, coefficients
                )
            standard_error = float(np.sqrt(slope_variance))
            if basis is not None:
                basis["collapsed_slope_map"] = linear_map[1].copy()
                basis["full_slope_map"] = slope_map.copy()
            spot_results.append(
                SpotSlopeResult(
                    *slope_identity,
                    status="slope_included",
                    method="correlated_gls",
                    voltage_count=int(voltages.size),
                    slope=slope,
                    standard_error=standard_error,
                    interval_95=(
                        slope - _NORMAL_95 * standard_error,
                        slope + _NORMAL_95 * standard_error,
                    ),
                    interval_type=_SLOPE_INTERVAL_TYPE,
                )
            )
            matrix_maps.append(np.asarray(slope_map, dtype=float))
            matrix_map_orders.append(SlopeCovarianceOrderEntry(*slope_identity))

        if matrix_maps and matrix_covariance is not None:
            maps = np.asarray(matrix_maps, dtype=float)
            block = np.asarray([
                [covariance_bilinear(left, matrix_covariance, right) for right in maps]
                for left in maps
            ], dtype=float)
            if _usable_covariance(block, len(matrix_maps)):
                matrix_block = block
        matrix_outputs.append((
            _matrix_order_key(
                order_records, component_rank, centers, matrix_covariance,
                provenance.matrix_id,
            ),
            matrix_start,
            len(spot_results),
            matrix_block,
            matrix_map_orders,
        ))

    # Matrices are independent, so placing whole blocks is an exact permutation.
    ordered_results: list[SpotSlopeResult] = []
    for _key, start, end, block, block_order in (
        sorted(matrix_outputs, key=lambda item: item[0])
        if location_free_order
        else matrix_outputs
    ):
        ordered_results.extend(spot_results[start:end])
        if block is not None:
            covariance_blocks.append(block)
            covariance_orders.extend(block_order)
    spot_results = ordered_results

    slope_covariance: SlopeCovariance | None = None
    if covariance_blocks:
        total_size = sum(block.shape[0] for block in covariance_blocks)
        values = np.zeros((total_size, total_size), dtype=float)
        offset = 0
        for block in covariance_blocks:
            size = block.shape[0]
            values[offset : offset + size, offset : offset + size] = block
            offset += size
        slope_covariance = SlopeCovariance(
            values,
            tuple(covariance_orders),
            "center_covariance_gls_propagation",
            _SLOPE_INTERVAL_TYPE,
        )

    spot_tuple = tuple(
        replace(item, inference=_inference_contract(item, voltage_ranges[item.identity]))
        for item in spot_results
    )
    if basis_collector is not None:
        from .stark_slope_binding import slope_basis_digest

        for item in spot_tuple:
            basis_collector[item.identity].update(
                status=item.status, method=item.method,
                uncertainty_unavailable_reason=item.uncertainty_unavailable_reason,
            )
            basis_collector[item.identity]["basis_id"] = slope_basis_digest(basis_collector[item.identity])
    return spot_tuple, slope_covariance, aggregate_spot_slopes(
        spot_tuple, slope_covariance, location_free_order=location_free_order,
        withhold_incompatible_targets=True,
    )


def _matrix_order_key(
    order_records: tuple[tuple[str, str, str, str, str, str], ...],
    component_rank: dict[tuple[str, str], int],
    centers: np.ndarray,
    matrix_covariance: np.ndarray | None,
    matrix_id: str,
) -> tuple[tuple[str, ...], str, str]:
    """Order a matrix block by its SPOT ids and fitted content.

    Record, candidate and matrix ids hash folder paths.  The content digest
    covers each axis's SPOT id, potential, component index, fitted centre and
    centre variance as a sorted set, so file order inside the matrix does not
    matter either.  Off-diagonal covariance is not hashed, so matrices that
    agree on all of these fall back to matrix_id order.
    """

    size = len(order_records)
    variances = (
        np.diag(matrix_covariance)
        if matrix_covariance is not None and matrix_covariance.shape == (size, size)
        else np.full(size, np.nan)
    )
    content = sorted(
        [
            axis[1],
            axis[2],
            component_rank[(axis[4], axis[5])],
            float(centers[index]).hex(),
            float(variances[index]).hex(),
        ]
        for index, axis in enumerate(order_records)
    )
    return (
        tuple(sorted({axis[1] for axis in order_records})),
        canonical_sha256(content),
        matrix_id,
    )


def _center_trend_diagnostic(
    voltages: np.ndarray,
    centers: np.ndarray,
    covariance: np.ndarray | None,
    coefficients: np.ndarray | None,
) -> dict[str, Any]:
    design = np.column_stack((np.ones(voltages.size), voltages))
    method = "correlated_gls" if coefficients is not None else "descriptive_ols"
    if coefficients is None:
        coefficients = np.linalg.lstsq(design, centers, rcond=None)[0]
    predicted = design @ coefficients
    residuals = centers - predicted
    denominator = float(np.sum((centers - np.mean(centers)) ** 2))
    q_per_dof = None
    standard_errors = None
    if covariance is not None:
        standard_errors = np.sqrt(np.maximum(0.0, np.diag(covariance)))
        if voltages.size > 2:
            q_per_dof = float(residuals @ np.linalg.solve(covariance, residuals) / (voltages.size - 2))
    return {
        "voltages": voltages.copy(), "centers": centers.copy(),
        "center_standard_errors": standard_errors,
        "intercept": float(coefficients[0]), "slope": float(coefficients[1]),
        "predicted": predicted, "residuals": residuals,
        "rmse": float(np.sqrt(np.mean(residuals ** 2))),
        "r2": 1.0 - float(residuals @ residuals) / denominator if denominator > 0.0 else np.nan,
        "trend_q_per_dof": q_per_dof, "method": method,
    }


def _linear_fit_with_scores(
    x: np.ndarray,
    y: np.ndarray,
    weights: Optional[np.ndarray] = None,
    sigma_clip: float = 3.0,
) -> dict[str, float]:
    scores = {
        "slope": np.nan,
        "intercept": np.nan,
        "r2": np.nan,
        "rmse": np.nan,
        "outlier_count": 0,
        "rank": 0,
    }
    if x.size < 2 or np.unique(x).size < 2:
        scores["rank"] = int(x.size > 0)
        return scores

    # Initial fit (weighted if weights provided)
    if weights is not None and np.any(weights > 0):
        w = np.where(np.isfinite(weights) & (weights > 0), weights, 0.0)
        # Normalize weights to prevent ill-conditioning in polyfit
        w_max = np.max(w)
        if w_max > 0:
            w = w / w_max
    else:
        w = np.ones_like(x, dtype=float)
    effective_levels = np.unique(x[w > 0]).size
    if effective_levels < 2:
        scores["rank"] = int(effective_levels)
        return scores

    # Iterative sigma-clipping (max 3 iterations)
    mask = np.ones(x.size, dtype=bool)
    for _ in range(3):
        coeff, _, rank, _, _ = np.polyfit(x[mask], y[mask], 1, w=w[mask], full=True)
        scores["rank"] = int(rank)
        if rank < 2:
            return scores
        y_pred = np.polyval(coeff, x)
        residual = y - y_pred
        w_mask = w[mask]
        if np.any(w_mask != 1.0) and np.sum(w_mask) > 0:
            std = float(np.sqrt(np.average((residual[mask]) ** 2, weights=w_mask)))
        else:
            std = np.std(residual[mask])
        if std <= 0:
            break
        new_mask = np.abs(residual) <= sigma_clip * std
        if np.array_equal(mask, new_mask):
            break
        if np.sum(new_mask) < 2 or np.unique(x[new_mask & (w > 0)]).size < 2:
            break
        mask = new_mask

    # Final fit on inliers; a numerical rank failure is not a measured trend.
    coeff, _, rank, _, _ = np.polyfit(x[mask], y[mask], 1, w=w[mask], full=True)
    scores["rank"] = int(rank)
    scores["outlier_count"] = int(np.sum(~mask))
    if rank < 2:
        return scores
    y_pred = np.polyval(coeff, x[mask])
    residual = y[mask] - y_pred
    denom = float(np.sum((y[mask] - np.mean(y[mask])) ** 2))
    scores.update(
        slope=float(coeff[0]),
        intercept=float(coeff[1]),
        r2=1.0 - float(np.sum(residual**2) / denom) if denom > 0 else np.nan,
        rmse=float(np.sqrt(np.mean(residual**2))),
    )
    return scores


def build_group_maps(records: list[SpectralRecord], group_kinds: Tuple[str, ...]) -> dict[str, dict[str, list[str]]]:
    maps: dict[str, dict[str, list[str]]] = {}
    if "folder" in group_kinds:
        maps["folder"] = group_by_folder(records)
    if "letter" in group_kinds:
        maps["letter"] = group_by_letter(records)
    if "all" in group_kinds:
        maps["all"] = group_all(records)
    return maps


def _component_summary(
    fit_results: list[FitResult],
    component_id: str,
) -> dict[str, Any]:
    values: list[tuple[FitResult, Any]] = []
    for result in fit_results:
        if not result.success:
            continue
        component = next(
            (
                item
                for item in result.components
                if item.component_id == component_id
            ),
            None,
        )
        if component is not None and np.isfinite(component.center_cm1):
            values.append((result, component))

    centers = np.asarray(
        [component.center_cm1 for _result, component in values],
        dtype=float,
    )
    widths = np.asarray(
        [component.fwhm_cm1 for _result, component in values],
        dtype=float,
    )
    candidate_ids = tuple(
        sorted(
            {
                component.candidate_id
                for _result, component in values
                if component.candidate_id is not None
            }
        )
    )
    linearity: dict[str, Any] | None = None
    applied = [
        (result, component)
        for result, component in values
        if result.is_voltage_applied and np.isfinite(result.voltage)
    ]
    if applied:
        voltages = np.asarray([result.voltage for result, _ in applied], dtype=float)
        distinct_voltage_level_count = int(np.unique(voltages).size)
        if distinct_voltage_level_count < 3:
            linearity = {
                "status": "insufficient_distinct_voltage_levels",
                "sample_count": len(applied),
                "distinct_voltage_level_count": distinct_voltage_level_count,
            }
        else:
            applied_centers = np.asarray(
                [component.center_cm1 for _result, component in applied],
                dtype=float,
            )
            standard_errors: list[float | None] = []
            for _result, component in applied:
                center_error = next(
                    (
                        item.standard_error
                        for item in component.standard_errors
                        if item.name.endswith(".center_cm1")
                        and np.isfinite(item.standard_error)
                        and item.standard_error > 0.0
                    ),
                    None,
                )
                standard_errors.append(center_error)
            weights = (
                np.asarray([1.0 / item for item in standard_errors], dtype=float)
                if all(item is not None for item in standard_errors)
                else None
            )
            linearity = _linear_fit_with_scores(
                voltages,
                applied_centers,
                weights=weights,
            )
            linearity.update(
                sample_count=len(applied),
                distinct_voltage_level_count=distinct_voltage_level_count,
            )

    return {
        "fit_count": len(values),
        "candidate_ids": candidate_ids,
        "mean_center_cm1": float(np.mean(centers)) if centers.size else np.nan,
        "median_center_cm1": float(np.median(centers)) if centers.size else np.nan,
        "mean_fwhm_cm1": float(np.mean(widths)) if widths.size else np.nan,
        "median_fwhm_cm1": float(np.median(widths)) if widths.size else np.nan,
        "linearity": linearity,
    }


def summarize_group(
    fit_results: list[FitResult],
) -> dict[str, Any]:
    successful = [item for item in fit_results if item.success]
    applied = [item for item in successful if item.is_voltage_applied]
    rmse_values = [
        float(item.rmse)
        for item in successful
        if item.rmse is not None and np.isfinite(item.rmse)
    ]
    component_ids = tuple(
        sorted(
            {
                component.component_id
                for result in successful
                for component in result.components
            }
        )
    )
    families = tuple(sorted({item.model_family for item in fit_results}))
    component_counts = tuple(
        sorted({len(item.components) for item in successful})
    )
    total = len(fit_results)
    return {
        "fit_count": total,
        "success_count": len(successful),
        "applied_voltage_count": len(applied),
        "success_rate": float(len(successful) / total) if total else 0.0,
        "mean_rmse": float(np.mean(rmse_values)) if rmse_values else None,
        "median_rmse": float(np.median(rmse_values)) if rmse_values else None,
        "rmse_availability": "available" if rmse_values else "unavailable",
        "rmse_unavailable_reason": (
            None
            if rmse_values
            else "No successful fit produced a finite RMSE."
        ),
        "model_families": families,
        "component_counts": component_counts,
        "components": {
            component_id: _component_summary(fit_results, component_id)
            for component_id in component_ids
        },
    }


def build_summaries(
    grouped_records: dict[str, dict[str, list[str]]],
    fit_results: list[FitResult],
) -> dict[str, dict[str, dict[str, Any]]]:
    summaries: dict[str, dict[str, dict[str, Any]]] = {}
    for group_kind, groups in grouped_records.items():
        summaries[group_kind] = {}
        for group_name, filepaths in groups.items():
            allowed = set(filepaths)
            summaries[group_kind][group_name] = summarize_group(
                [item for item in fit_results if item.filepath in allowed]
            )
    return summaries


