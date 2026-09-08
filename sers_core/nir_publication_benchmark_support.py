"""Observable identities and predeclared numeric evidence for corpus prediction."""
from __future__ import annotations

from typing import Final
from math import isfinite
from .nir_publication_benchmark_corpus import BenchmarkObservation
from .nir_publication_benchmark_types import BenchmarkObservationResult, BenchmarkStatus
from .nir_publication_conditions import AcquisitionSettings
from .nir_publication_identity import AcquisitionIdentity
from .nir_publication_recovery_types import ComponentId, PredictedComponent, RecordId, RecoveryPredictionRecord
from .nir_publication_result import PublicationRecordRegionResult
from .types import CandidateSet, SpectralRecord


_EMPTY_SETTINGS: Final = AcquisitionSettings(
    exposure_time=None,
    accumulation_count=None,
    laser_power=None,
    objective=None,
    grating=None,
    laser_wavelength=None,
    slit_width=None,
    evidence=(),
    conflicting_fields=(),
    missing_fields=(),
)


def _record(observation: BenchmarkObservation) -> SpectralRecord:
    identity = observation.identity
    voltage = identity.voltage_v if identity.voltage_v is not None else 0.0
    spot = (
        str(identity.physical_spot_index)
        if identity.physical_spot_index is not None
        else identity.record_id
    )
    return SpectralRecord(
        filepath=f"benchmark://{identity.record_id}",
        datetime=None,
        voltage=voltage,
        suffix=identity.scan_index or 0,
        spot_folder=f"SPOT{spot}",
        spot_letter=spot,
        wavenumbers=observation.x,
        intensities=observation.y,
        metadata={
            "intensity_units": "synthetic_observation",
            "voltage_kind": (
                "applied"
                if identity.voltage_v is not None
                else "none"
            ),
            "voltage_label": (
                f"{voltage:g} V"
                if identity.voltage_v is not None
                else "Unknown"
            ),
        },
    )


def _identity(
    observation: BenchmarkObservation,
) -> AcquisitionIdentity:
    item = observation.identity
    voltage = item.voltage_v
    return AcquisitionIdentity(
        archive_relative_path=item.record_id,
        experiment=item.case_id,
        acquisition=item.record_id,
        condition=item.case_id,
        molecule="synthetic_validation_observation",
        date="Unknown",
        physical_spot=(
            str(item.physical_spot_index)
            if item.physical_spot_index is not None
            else item.record_id
        ),
        repeated_scan=(
            str(item.scan_index)
            if item.scan_index is not None
            else str(item.replicate_index or 0)
        ),
        filename_replicate=0,
        potential_kind="applied" if voltage is not None else "unknown",
        potential_value_v=voltage,
        potential_label=f"{voltage:g} V" if voltage is not None else "Unknown",
        spectral_domain_cm1=(
            float(observation.x[0]),
            float(observation.x[-1]),
            observation.x.size,
        ),
        acquisition_settings=_EMPTY_SETTINGS,
    )


def _empty_result(
    observation: BenchmarkObservation,
    candidates: CandidateSet | None,
    status: BenchmarkStatus,
    reasons: tuple[str, ...],
) -> BenchmarkObservationResult:
    return BenchmarkObservationResult(
        record_id=observation.identity.record_id,
        identity=observation.identity,
        status=status,
        reasons=reasons,
        candidates=candidates,
        region_results=(),
        prediction=None,
    )


def _prediction(region_result: PublicationRecordRegionResult) -> tuple[RecoveryPredictionRecord | None, tuple[str, ...]]:
    selected = next(
        (
            variant
            for variant in region_result.variants
            if variant.role == "selected_candidate"
        ),
        None,
    )
    if selected is None:
        diagnostic_fits = tuple(
            variant for variant in region_result.variants
            if variant.fit is not None and variant.fit.success
            and variant.quantities is not None and variant.quantities.components
        )
        if diagnostic_fits:
            selected = min(
                diagnostic_fits,
                key=lambda variant: (
                    variant.assessment.aicc
                    if variant.assessment is not None
                    and variant.assessment.aicc is not None
                    and isfinite(variant.assessment.aicc)
                    else float("inf"),
                    variant.choice.component_count,
                    variant.variant_id,
                ),
            )
    if selected is None or selected.quantities is None:
        return None, (
            "selected_fit_quantities_unavailable",
        )
    assessment = selected.assessment
    fit = selected.fit
    quantities = selected.quantities
    supported = bool(
        selected.role == "selected_candidate"
        and selected.operational_validity.status == "fit_succeeded"
        and fit is not None
        and fit.success
        and assessment is not None
        and assessment.eligible
        and region_result.recommendation.status == "recommended"
        and quantities.uncertainty_kind == "conditional_local"
        and all(
            component.standard_errors is not None
            for component in quantities.components
        )
    )
    reasons = tuple(selected.operational_validity.reasons)
    if selected.role != "selected_candidate":
        reasons += ("diagnostic_only_no_selected_candidate", region_result.recommendation.rationale)
    if assessment is not None:
        reasons += tuple(assessment.rejection_reasons)
    if quantities.uncertainty_unavailable_reason is not None:
        reasons += (quantities.uncertainty_unavailable_reason,)
    prediction = RecoveryPredictionRecord(
        record_id=RecordId(region_result.record_id),
        quantities=quantities,
        components=tuple(
            PredictedComponent(
                component_id=ComponentId(component.component_id),
                quantity_index=index,
                supported_before_truth=supported,
            )
            for index, component in enumerate(fit.components if fit else ())
        ),
    )
    return prediction, reasons
