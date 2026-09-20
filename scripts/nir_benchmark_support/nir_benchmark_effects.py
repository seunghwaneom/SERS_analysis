"""Project pre-truth single-band predictions into hierarchical effect inputs."""
from __future__ import annotations

import math

from .nir_candidate_inputs import CandidateDriverError
from sers_core.nir_publication_benchmark_types import BenchmarkObservationResult
from sers_core.nir_publication_effect_types import (
    CohortId,
    EffectObservation,
    EffectValues,
    RecordId,
    ScanId,
    SpotId,
)

_EMPTY = EffectValues(None, None, None, None)


def _associated_values(item: BenchmarkObservationResult) -> tuple[EffectValues, EffectValues]:
    prediction = item.prediction
    if prediction is None or len(prediction.components) != 1:
        return _EMPTY, _EMPTY
    claim = prediction.components[0]
    if not claim.supported_before_truth:
        return _EMPTY, _EMPTY
    quantity = prediction.quantities.components[claim.quantity_index]
    values = EffectValues(quantity.center_cm1, quantity.fwhm_cm1, quantity.height, quantity.area)
    errors = quantity.standard_errors
    standard_errors = _EMPTY if errors is None else EffectValues(*errors)
    return values, standard_errors


def effect_observations(
    rows: tuple[BenchmarkObservationResult, ...],
    kind: str,
) -> tuple[EffectObservation, ...]:
    """Retain every requested voltage record, including unsupported associations."""
    selected = tuple(item for item in rows if item.identity.kind == kind)
    values = {item.record_id: _associated_values(item) for item in selected}
    references: dict[tuple[int, int, int], BenchmarkObservationResult] = {}
    for item in selected:
        identity = item.identity
        if identity.cohort_index is None or identity.physical_spot_index is None or identity.scan_index is None:
            raise CandidateDriverError("Voltage record lacks hierarchy.")
        if math.isclose(float(identity.voltage_v or 0.0), 0.0, abs_tol=1e-12):
            references[(identity.cohort_index, identity.physical_spot_index, identity.scan_index)] = item
    observations: list[EffectObservation] = []
    for item in selected:
        identity = item.identity
        if identity.cohort_index is None or identity.physical_spot_index is None or identity.scan_index is None or identity.voltage_v is None:
            raise CandidateDriverError("Voltage record lacks effect identity.")
        reference = references[(identity.cohort_index, identity.physical_spot_index, identity.scan_index)]
        current_values, current_errors = values[item.record_id]
        reference_values, reference_errors = values[reference.record_id]
        observations.append(EffectObservation(
            RecordId(item.record_id),
            CohortId(f"{identity.case_id}-{identity.cohort_index:04d}"),
            SpotId(str(identity.physical_spot_index)),
            ScanId(str(identity.scan_index)),
            RecordId(reference.record_id),
            identity.voltage_v,
            current_values,
            reference_values,
            current_errors,
            reference_errors,
        ))
    return tuple(observations)
