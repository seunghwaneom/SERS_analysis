"""Truth-free fitting of one supplied publication cohort and region."""
from __future__ import annotations


from .config import build_analysis_plan_draft
from .fitters import LEGACY_FIT_POLICY
from .models import publication_quantities
from .nir_publication_fitting_variants import (
    PUBLICATION_MODEL_CHOICES,
    BaselineFitRequest,
    BaselineRun,
    ChoiceRun,
    fit_baseline_variants,
)
from .nir_publication_fitting_types import NOISE_IDENTITY, PublicationRegionFitRequest
from .nir_publication_quantity_types import (
    PublicationQuantities,
    PublicationQuantityError,
)
from .nir_publication_result import (
    OperationalStatus,
    OperationalValidity,
    PublicationComponentResult,
    PublicationFitVariant,
    PublicationRecordRegionResult,
    PublicationValidity,
    VariantRole,
)
from .pipeline import _prepare_staged_working_records
from .preprocess import ProjectBaselineProvider
from .types import (
    CancelCheck,
    CandidateSet,
    SelectedRegion,
    SpectralRecord,
)


def _variant_role(
    baseline_index: int,
    primary: BaselineRun,
    choice_run: ChoiceRun,
) -> VariantRole:
    assessment = choice_run.assessment
    if (
        baseline_index == 0
        and primary.recommendation.recommendation == choice_run.choice
        and assessment is not None
        and assessment.eligible
    ):
        return "selected_candidate"
    if assessment is not None and assessment.eligible:
        return "eligible_alternative"
    return "ineligible_alternative"


def _variant_id(
    baseline_run: BaselineRun,
    choice_run: ChoiceRun,
) -> str:
    choice = choice_run.choice
    return (
        f"{baseline_run.baseline.method}-"
        f"{choice.family}-{choice.component_count}-"
        f"{NOISE_IDENTITY}-{baseline_run.configuration_sha256}"
    )


def _record_variants(
    request: PublicationRegionFitRequest,
    baseline_runs: tuple[BaselineRun, ...],
    record_index: int,
) -> tuple[PublicationFitVariant, ...]:
    primary = baseline_runs[0]
    variants: list[PublicationFitVariant] = []
    for baseline_index, baseline_run in enumerate(baseline_runs):
        for choice_run in baseline_run.choices:
            role = _variant_role(
                baseline_index,
                primary,
                choice_run,
            )
            variant_id = _variant_id(baseline_run, choice_run)
            if choice_run.fits is None:
                reason = choice_run.error or "fit_not_attempted"
                variants.append(
                    PublicationFitVariant(
                        variant_id=variant_id,
                        role=role,
                        baseline_method=baseline_run.baseline.method,
                        noise_identity=NOISE_IDENTITY,
                        configuration_sha256=(
                            baseline_run.configuration_sha256
                        ),
                        choice=choice_run.choice,
                        fit=None,
                        quantities=None,
                        assessment=choice_run.assessment,
                        operational_validity=OperationalValidity(
                            "not_attempted",
                            (reason,),
                        ),
                        components=(),
                    )
                )
                continue

            fit = choice_run.fits[record_index]
            projection_reason: str | None = None
            quantities: PublicationQuantities | None
            try:
                quantities = publication_quantities(
                    fit,
                    request.region.bounds_cm1,
                )
            except PublicationQuantityError as exc:
                quantities = None
                projection_reason = (
                    f"publication_quantities_failed:{exc.reason}:{exc.detail}"
                )

            status: OperationalStatus
            if fit.success:
                status = "fit_succeeded"
                operational_reasons = tuple(
                    reason
                    for reason in (
                        choice_run.error,
                        projection_reason,
                    )
                    if reason is not None
                )
            else:
                status = "fit_failed"
                operational_reasons = tuple(
                    reason
                    for reason in (
                        choice_run.error,
                        fit.error,
                        projection_reason,
                    )
                    if reason is not None
                ) or ("fit_failed_without_reason",)

            component_results: tuple[PublicationComponentResult, ...] = ()
            if quantities is not None and quantities.components:
                component_results = tuple(
                    PublicationComponentResult(
                        component_id=component.component_id,
                        candidate_id=component.candidate_id,
                        quantity_index=index,
                        validity=PublicationValidity(
                            "withheld",
                            ("frozen_validation_not_scored",),
                        ),
                    )
                    for index, component in enumerate(fit.components)
                )

            variants.append(
                PublicationFitVariant(
                    variant_id=variant_id,
                    role=role,
                    baseline_method=baseline_run.baseline.method,
                    noise_identity=NOISE_IDENTITY,
                    configuration_sha256=(
                        baseline_run.configuration_sha256
                    ),
                    choice=choice_run.choice,
                    fit=fit,
                    quantities=quantities,
                    assessment=choice_run.assessment,
                    operational_validity=OperationalValidity(
                        status,
                        operational_reasons,
                    ),
                    components=component_results,
                )
            )
    return tuple(variants)


def fit_publication_region(
    request: PublicationRegionFitRequest,
    *,
    cancel_check: CancelCheck | None = None,
) -> tuple[PublicationRecordRegionResult, ...]:
    """Fit one supplied cohort-region without accepting validation truth."""
    if cancel_check is not None:
        cancel_check()
    working = _prepare_staged_working_records(
        list(request.records),
        request.config,
        request.config.acquisition_profile,
        cancel_check=cancel_check,
    )
    plan = build_analysis_plan_draft(
        lifecycle="regions_selected",
        acquisition_profile=request.config.acquisition_profile,
        candidates=request.candidates,
        selected_regions=(request.region,),
        preprocessing_provenance={
            "method": "publication_region_fit",
        },
    )
    provider = ProjectBaselineProvider(
        maximum_spacing_ratio=(
            request.config.acquisition_profile.discovery.maximum_spacing_ratio
        )
    )
    baseline_runs = fit_baseline_variants(
        BaselineFitRequest(
            region=request.region,
            working_records=tuple(working),
            plan=plan,
            provider=provider,
            config=request.config,
            warning_policy=request.warning_policy,
            cancel_check=cancel_check,
            baseline_specs=request.baseline_specs,
            policy=LEGACY_FIT_POLICY,
        )
    )
    primary_recommendation = baseline_runs[0].recommendation

    results: list[PublicationRecordRegionResult] = []
    for index, (record, identity) in enumerate(
        zip(request.records, request.identities, strict=True)
    ):
        if cancel_check is not None:
            cancel_check()
        results.append(
            PublicationRecordRegionResult(
                record_id=identity.archive_relative_path,
                cohort_id=request.cohort_id,
                record=record,
                identity=identity,
                region=request.region,
                candidates=request.candidates,
                recommendation=primary_recommendation,
                variants=_record_variants(
                    request,
                    baseline_runs,
                    index,
                ),
                published_variant_id=None,
            )
        )
    return tuple(results)
