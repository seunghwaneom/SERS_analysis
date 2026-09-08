from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import CancelledError
from dataclasses import fields

import numpy as np
import pytest

from sers_core import pipeline
from sers_core.fitters import RegionModelInput, StagedRegionFitter, _RecordFitDetails
from sers_core.nir_publication_quantity_types import PublicationQuantities
from sers_core.types import CancelCheck, FitResult, ModelAssessment, ModelChoice
from nir_publication_fitting_fixture import build_fitting_request


def test_supplied_region_retains_real_model_and_baseline_fit_variants() -> None:
    fit_region = pipeline.fit_publication_region
    request = build_fitting_request()
    record, identity, candidates = request.records[0], request.identities[0], request.candidates
    original_x, original_y = record.wavenumbers.copy(), record.intensities.copy()
    # When: the publication numerical API fits the supplied cohort-region.
    results = fit_region(request)

    # Then: every real model/baseline result is retained without publication.
    assert "truth" not in {
        field.name for field in fields(type(request))
    }
    assert len(results) == 1
    result = results[0]
    assert result.record is record
    assert result.identity is identity
    assert result.candidates is candidates
    assert result.published_variant_id is None
    assert len(result.recommendation.assessments) == 4

    variants = result.variants
    assert len(variants) == 8
    assert {variant.baseline_method for variant in variants} == {
        "arpls",
        "iarpls",
    }
    expected_choices = (("pseudo_voigt", 1), ("asymmetric_pseudo_voigt", 1),
                        ("pseudo_voigt", 2), ("asymmetric_pseudo_voigt", 2))
    for offset in (0, 4):
        assert tuple(
            (variant.choice.family, variant.choice.component_count)
            for variant in variants[offset : offset + 4]
        ) == expected_choices
    assert len({variant.variant_id for variant in variants}) == len(variants)
    assert all(isinstance(variant.fit, FitResult) for variant in variants)
    assert all(
        isinstance(variant.assessment, ModelAssessment)
        for variant in variants
    )
    assert all(
        isinstance(variant.quantities, PublicationQuantities)
        for variant in variants
    )

    successful = [
        variant
        for variant in variants
        if variant.fit is not None and variant.fit.success
    ]
    assert successful
    for variant in successful:
        assert variant.fit is not None
        assert variant.fit.x_corrected is not None
        assert variant.fit.y_corrected is not None
        assert variant.fit.baseline is not None
        assert variant.fit.fitted_y is not None
        assert variant.quantities is not None
        assert variant.quantities.components
        assert all(
            component.validity.status == "withheld"
            and component.validity.reasons
            == ("frozen_validation_not_scored",)
            for component in variant.components
        )
    assert not any(
        component.validity.status == "supported"
        for variant in variants
        for component in variant.components
    )
    np.testing.assert_array_equal(record.wavenumbers, original_x)
    np.testing.assert_array_equal(record.intensities, original_y)
    doublet = next(
        variant for variant in variants
        if variant.baseline_method == "iarpls" and variant.choice == ModelChoice("pseudo_voigt", 2)
    )
    assert doublet.fit is not None and doublet.fit.success
    ordered = sorted(doublet.fit.components, key=lambda component: component.center_cm1)
    np.testing.assert_allclose([component.center_cm1 for component in ordered], (2230.0, 2250.0), atol=0.2)
    np.testing.assert_allclose([component.height for component in ordered], (100.0, 75.0), rtol=0.08)


def test_cancellation_reaches_the_active_model_fit(monkeypatch: pytest.MonkeyPatch) -> None:
    # Given: cancellation is requested as the actual model fitting operation begins.
    fit_region = pipeline.fit_publication_region
    request = build_fitting_request()
    original = StagedRegionFitter._fit_choice
    entered = False
    returned = False
    cancellation = CancelledError()

    def observe(
        self: StagedRegionFitter, inputs: RegionModelInput, choice: ModelChoice,
        *, cancel_check: CancelCheck | None,
        progress_callback: Callable[[], None] | None = None,
    ) -> tuple[tuple[FitResult, ...], tuple[_RecordFitDetails, ...]]:
        nonlocal entered, returned
        entered = True
        result = original(self, inputs, choice, cancel_check=cancel_check, progress_callback=progress_callback)
        returned = True
        return result

    def cancel() -> None:
        if entered:
            raise cancellation

    monkeypatch.setattr(StagedRegionFitter, "_fit_choice", observe)
    # When: the full region API runs with the subscribed cancellation callback.
    with pytest.raises(CancelledError) as caught:
        fit_region(request, cancel_check=cancel)
    # Then: cancellation escapes inside the fit, not after all models finish.
    assert caught.value is cancellation
    assert entered and not returned
