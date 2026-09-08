"""Real fitted objects spanning compatible and unrelated scan cohorts."""
from __future__ import annotations

from dataclasses import replace
from typing import Final

from sers_core.models import pseudo_voigt, publication_quantities
from sers_core.nir_publication_result import (
    OperationalValidity, PublicationQuantificationResult, PublicationRecordFailure,
    PublicationRecordRegionResult, PublicationValidity,
)
from nir_publication_result_fixtures import record_result

HASH: Final = "a" * 64


def _with_retained_diagnostics(result: PublicationRecordRegionResult) -> PublicationRecordRegionResult:
    selected = result.variants[0]
    assert selected.fit is not None and selected.fit.x_roi is not None
    component = replace(selected.fit.components[0], center_cm1=selected.fit.components[0].center_cm1 + 0.25)
    alternative_fit = replace(
        selected.fit, components=(component,), covariance=None, background_method="asls",
        fitted_y=pseudo_voigt(selected.fit.x_roi, component.height, component.center_cm1, component.sigma_cm1, component.eta),
    )
    alternative = replace(
        selected, variant_id="asls-alternative", role="eligible_alternative",
        baseline_method="asls", fit=alternative_fit,
        quantities=publication_quantities(alternative_fit, result.region.bounds_cm1),
        components=(replace(selected.components[0], validity=PublicationValidity("withheld", ("baseline_sensitive",))),),
    )
    failed = replace(
        selected,
        variant_id="iarpls-failed",
        role="ineligible_alternative",
        fit=None,
        quantities=None,
        assessment=None,
        operational_validity=OperationalValidity(
            "fit_failed",
            ("nonconvergence",),
        ),
        components=(),
    )
    return replace(result, variants=(selected, alternative, failed))


def _unrelated(result: PublicationRecordRegionResult) -> PublicationRecordRegionResult:
    region = replace(result.region, region_id="band-unrelated")
    recommendation = replace(
        result.recommendation,
        region_id=region.region_id,
    )
    variants = tuple(
        replace(
            variant,
            fit=(
                None
                if variant.fit is None
                else replace(variant.fit, region_id=region.region_id)
            ),
        )
        for variant in result.variants
    )
    return replace(
        result,
        identity=replace(
            result.identity,
            experiment="unrelated-experiment",
            acquisition="unrelated-experiment/SPOTC1",
            condition="unrelated-condition",
            molecule="unrelated-molecule",
        ),
        region=region,
        recommendation=recommendation,
        variants=variants,
    )


def build_plot_fixture() -> PublicationQuantificationResult:
    records = tuple(
        _with_retained_diagnostics(
            record_result(
                spot=spot,
                scan=scan,
                potential=potential,
                cohort=cohort,
            )
        )
        for spot, scan, cohort in (
            ("A", "1", "cohort-a1"),
            ("A", "2", "cohort-a2"),
            ("B", "1", "cohort-b1"),
        )
        for potential in (0.0, 1.0)
    )
    unrelated = tuple(
        _unrelated(
            _with_retained_diagnostics(
                record_result(
                    spot="C",
                    scan="1",
                    potential=potential,
                    cohort="cohort-unrelated",
                )
            )
        )
        for potential in (0.0, 1.0)
    )
    failure = PublicationRecordFailure(
        "unreadable-record",
        "unrelated/unreadable.asc",
        "unreadable",
        ("decode_error",),
    )
    return PublicationQuantificationResult(
        HASH,
        HASH,
        HASH,
        HASH,
        records + unrelated,
        (failure,),
    )
