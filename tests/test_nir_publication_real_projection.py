from __future__ import annotations

import numpy as np
import pytest

from sers_core import pipeline
_REAL_COMPARISON = pipeline.score_publication_real_comparison  # Existing public seam must import before new comparison modules.
from sers_core.models import component_parameter_names
from sers_core.nir_publication_protocol_fields import PublicationProtocolError
from sers_core.nir_publication_real_projection import candidate_alternative, original_comparator
from sers_core.nir_publication_real_types import (
    ContentSha256, OriginalProjectionSource, RawArrayReference,
)


def _reference() -> RawArrayReference:
    return RawArrayReference(
        "artifacts/nir-publication/diagnostic.json", "d" * 64,
        "/records/items/7/fits/3/arrays/raw_wavenumbers_cm1",
        "/records/items/7/fits/3/arrays/raw_intensities",
    )


def _record():
    return {
        "path": "record.asc",
        "cohort_id": "cohort-a",
        "identity": {
            "experiment": "experiment", "condition": "condition",
            "molecule": "molecule", "date": "20260907", "physical_spot": "A",
        },
    }


def _fit(*, candidate: bool = False):
    context_axis = [2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
    baseline = [20.0, 21.0, 22.0, 23.0, 24.0, 25.0] if candidate else [10.0, 11.0, 12.0, 13.0, 14.0, 15.0]
    arrays = {
        "roi_wavenumbers_cm1": [4.0, 5.0, 6.0],
        "roi_intensities": [92.0, 92.0, 92.0],
        "corrected_wavenumbers_cm1": context_axis,
        "corrected_intensities": [80.0, 80.0, 82.0, 82.0, 82.0, 80.0],
        "fitted_intensities": [1.0, 2.0, 3.0],
        "noise_sigma": [2.0, 2.0, 2.0],
        "fit_mask": [False, False, True, True, True, False],
        "baseline": baseline,
    }
    if not candidate:
        arrays.update({
            "raw_wavenumbers_cm1": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
            "raw_intensities": [100.0, 101.0, 102.0, 103.0, 104.0, 105.0, 106.0, 107.0, 108.0],
        })
    return {
        "region_id": "region-a", "model_family": "pseudo_voigt",
        "parameter_order": list(component_parameter_names("pseudo_voigt", 1)),
        "success": True, "arrays": arrays,
        "assessment": {
            "assessments": [
                {"model_family": "pseudo_voigt", "component_count": 1},
                {"model_family": "asymmetric_pseudo_voigt", "component_count": 1},
            ],
        },
    }


def _candidate_payload(reference: RawArrayReference):
    fit = _fit(candidate=True)
    fit["raw_arrays_reference"] = {
        "artifact": reference.artifact,
        "artifact_sha256": reference.artifact_sha256,
        "wavenumbers_json_pointer": reference.wavenumbers_json_pointer,
        "intensities_json_pointer": reference.intensities_json_pointer,
    }
    return {
        "schema": "sers-nir-publication-candidate/v1",
        "record_id": "record.asc", "cohort_id": "cohort-a",
        "region": {"region_id": "region-a"}, "baseline_method": "iarpls",
        "model_choice": {"family": "pseudo_voigt", "component_count": 1},
        "operational_validity": {"status": "fit_succeeded", "reasons": []},
        "fit": fit,
        "assessment": {"eligible": True, "residuals": [{"unresolved_peak_count": 0}]},
        "component_validity": [{"validity": {"status": "withheld"}}],
    }


def test_context_larger_than_roi_uses_fit_mask_and_original_raw_observation_pointer() -> None:
    # Given: production-shaped context arrays, a smaller ROI, corrected roi_intensities,
    # and a candidate JSONL row pointing to immutable ORIGINAL raw arrays.
    assert callable(pipeline.score_publication_real_comparison)
    reference = _reference()
    original = original_comparator(
        _record(), _fit(), OriginalProjectionSource(ContentSha256("f" * 64), reference),
    )

    # When: the referenced candidate projection is parsed.
    candidate = candidate_alternative(_candidate_payload(reference), original, residual_index=0)

    # Then: observations come directly from ORIGINAL raw data and baseline aligns by fit_mask.
    assert original.residual is not None
    assert candidate.residual is not None
    assert original.residual.observed.tolist() == [104.0, 105.0, 106.0]
    assert original.residual.predicted.tolist() == [13.0, 15.0, 17.0]
    assert candidate.residual.predicted.tolist() == [23.0, 25.0, 27.0]
    assert candidate.residual.observed is original.residual.observed
    assert candidate.residual.observed.flags.writeable is False
    with pytest.raises(ValueError):
        candidate.residual.observed[0] = 0.0


def test_candidate_raw_pointer_must_name_the_supplied_original_arrays() -> None:
    # Given: a candidate row whose raw-array JSON pointer names a different fit.
    assert callable(pipeline.score_publication_real_comparison)
    reference = _reference()
    original = original_comparator(
        _record(), _fit(), OriginalProjectionSource(ContentSha256("f" * 64), reference),
    )
    payload = _candidate_payload(reference)
    payload["fit"]["raw_arrays_reference"]["intensities_json_pointer"] = "/records/items/8/fits/0/arrays/raw_intensities"

    # When/Then: parsing rejects the pointer instead of trusting candidate-side observations.
    with pytest.raises(PublicationProtocolError, match="raw-array pointers"):
        candidate_alternative(payload, original, residual_index=0)


def test_baseline_context_length_is_not_required_to_equal_roi_length() -> None:
    # Given: an ORIGINAL fit with six context points and only three active ROI points.
    assert callable(pipeline.score_publication_real_comparison)
    fit = _fit()

    # When: the fit is projected through the production array contract.
    original = original_comparator(
        _record(), fit,
        OriginalProjectionSource(ContentSha256("f" * 64), _reference()),
    )

    # Then: the context is accepted and only fit_mask-selected baseline values are used.
    assert original.raw_spectrum.axis.size == 9
    assert original.residual is not None
    assert original.residual.axis.size == 3
