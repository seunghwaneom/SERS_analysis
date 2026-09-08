from __future__ import annotations

from dataclasses import replace
from typing import Literal, assert_never, get_args

import pytest

from nir_publication_result_fixtures import record_result
from sers_core.nir_publication_result import (
    OperationalStatus, OperationalValidity, PublicationStatus, PublicationValidity,
)

ResultFault = Literal[
    "missing_reference", "duplicate_reference", "alternative", "withheld",
    "failed_fit", "missing_fit", "missing_quantities", "missing_uncertainty",
    "missing_assessment", "ineligible_assessment", "bad_index",
    "wrong_component", "wrong_source",
]


def test_supported_reference_retains_joint_quantities() -> None:
    # Given/When: a supported selected fit is projected with real core objects.
    result = record_result()
    variant = result.variants[0]
    # Then: the selected identity and complete covariance remain available.
    assert result.published_variant_id == variant.variant_id
    assert variant.quantities is not None
    assert variant.quantities.derived_covariance is not None
    assert variant.quantities.derived_covariance.shape == (4, 4)


def test_withheld_estimate_remains_diagnostic_without_auto_publication() -> None:
    # Given: an optimizer-successful estimate without publication support.
    source = record_result()
    variant = source.variants[0]
    component = replace(variant.components[0], validity=PublicationValidity("withheld", ("coverage",)))
    # When: publication is explicitly withheld.
    result = replace(
        source, variants=(replace(variant, components=(component,)),),
        published_variant_id=None,
    )
    # Then: diagnostic quantities and covariance are not removed or promoted.
    assert result.published_variant_id is None
    assert result.variants[0].fit is variant.fit
    assert result.variants[0].quantities is variant.quantities


@pytest.mark.parametrize("fault", get_args(ResultFault))
def test_publication_reference_rejects_unsupported_or_mismatched_fit(fault: ResultFault) -> None:
    # Given: one inconsistency at the publication-result boundary.
    source = record_result()
    variant = source.variants[0]
    assert variant.fit is not None and variant.quantities is not None
    assert variant.assessment is not None
    reference = variant.variant_id
    match fault:
        case "missing_reference":
            reference = "absent"
        case "duplicate_reference":
            pass
        case "alternative":
            variant = replace(variant, role="eligible_alternative")
        case "withheld":
            component = replace(variant.components[0], validity=PublicationValidity("withheld", ("coverage",)))
            variant = replace(variant, components=(component,))
        case "failed_fit":
            variant = replace(variant, fit=replace(variant.fit, success=False, error="solver"))
        case "missing_fit":
            variant = replace(variant, fit=None)
        case "missing_quantities":
            variant = replace(variant, quantities=None)
        case "missing_uncertainty":
            quantity = replace(variant.quantities.components[0], standard_errors=None)
            variant = replace(variant, quantities=replace(variant.quantities, components=(quantity,)))
        case "missing_assessment":
            variant = replace(variant, assessment=None)
        case "ineligible_assessment":
            variant = replace(variant, assessment=replace(variant.assessment, eligible=False))
        case "bad_index":
            variant = replace(variant, components=(replace(variant.components[0], quantity_index=2),))
        case "wrong_component":
            variant = replace(variant, components=(replace(variant.components[0], component_id="other"),))
        case "wrong_source":
            variant = replace(variant, fit=replace(variant.fit, filepath="/other.asc"))
        case unreachable:
            assert_never(unreachable)
    variants = (variant, variant) if fault == "duplicate_reference" else (variant,)
    # When/Then: invalid publication references fail instead of entering summaries.
    with pytest.raises(ValueError):
        replace(source, variants=variants, published_variant_id=reference)


@pytest.mark.parametrize("status", ["withheld", "unavailable"])
def test_unsupported_validity_requires_reasons(status: PublicationStatus) -> None:
    # Given/When/Then: withholding must retain an explicit explanation.
    with pytest.raises(ValueError):
        PublicationValidity(status, ())


@pytest.mark.parametrize("status", ["fit_failed", "not_attempted"])
def test_unsuccessful_operation_requires_reasons(status: OperationalStatus) -> None:
    # Given/When/Then: an unsuccessful operation cannot lose its failure evidence.
    with pytest.raises(ValueError):
        OperationalValidity(status, ())
