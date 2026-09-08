"""Shared runtime and validation support derivation for general SERS."""
from __future__ import annotations

from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from typing import cast

import numpy as np

from .config import AnalysisConfig
from .general_sers_corpus_types import (
    GeneralSersSupportEnvelope,
    GeneralSersSupportObservation,
)
from .nir_publication_fitting_types import NOISE_IDENTITY
from .nir_publication_quantity_types import PublicationQuantities
from .nir_publication_result import PublicationValidity
from .nir_publication_types import JsonObject
from .types import (
    CandidateSet,
    FitResult,
    ModelAssessment,
    SelectedRegion,
    VoltageSetMatrix,
)


def _canonical_bytes(value: JsonObject) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _source_identities() -> JsonObject:
    from . import candidate_discovery, config, fitters, io, models, pipeline, preprocess
    from . import (
        nir_publication_recovery,
        nir_publication_recovery_decisions,
        nir_publication_recovery_metrics,
        nir_publication_recovery_rates,
    )

    modules = (
        io,
        preprocess,
        candidate_discovery,
        config,
        pipeline,
        fitters,
        models,
        nir_publication_recovery,
        nir_publication_recovery_decisions,
        nir_publication_recovery_metrics,
        nir_publication_recovery_rates,
    )
    identities: JsonObject = {
        module.__name__: sha256(Path(module.__file__).read_bytes()).hexdigest()
        for module in modules
    }
    identities[__name__] = sha256(Path(__file__).read_bytes()).hexdigest()
    return identities


def general_sers_estimator_identity(config: AnalysisConfig) -> JsonObject:
    """Project the exact behavioral estimator identity used at runtime."""
    from . import pipeline

    preprocessing = dict(pipeline._staged_preprocessing_provenance(config))
    for label in (
        "profile_id",
        "profile_sha256",
        "profile_source_kind",
        "profile_base_id",
    ):
        preprocessing.pop(label, None)
    profile = cast(JsonObject, asdict(config.acquisition_profile))
    profile.pop("profile_id", None)
    region_search = cast(JsonObject, profile["region_search"])
    region_search.pop("search_range_cm1", None)
    region_search.pop("fallback_region_cm1", None)
    identity: JsonObject = {
        "source_identities": _source_identities(),
        "preprocessing": cast(JsonObject, preprocessing),
        "profile_behavioral": profile,
        "config_behavioral": {
            "refinement_iterations": config.refinement_iterations,
            "center_max_deviation": config.center_max_deviation,
        },
        "case_scoped_fields": {
            "base_dir": "input location only",
            "region_search.search_range_cm1": "case spectral domain",
            "region_search.fallback_region_cm1": "case spectral domain",
        },
        "nonbehavioral_fields": [
            "profile_id",
            "acquisition_profile_sha256",
            "profile_source_kind",
            "profile_base_id",
            "verbose",
            "io_workers",
            "plot_scope",
            "group_kinds",
            "max_plots",
        ],
        "selection_policy": {
            "selection_rule": "production_suggested_regions_and_returned_candidate_ids",
            "selected_count_policy": "assessment_policy_for_selected_peaks",
            "accepted_decision_origins": ["analyst_accept"],
            "required_choice": "recommendation",
            "accepted_region_origins": ["automatic"],
        },
        "observation_derivation": (
            "sers_core.general_sers_support.build_general_sers_support_observation"
        ),
        "estimator_strategy": {
            "final_entry": "StagedRegionFitter.fit_voltage_sets",
            "matrix_grouping": "canonical_parent_directory",
            "global_eligibility": ">=2 objective rows and >=2 distinct applied potentials",
            "shared_parameters_per_component": ["sigma_cm1", "eta"],
            "local_parameters_per_record": ["height", "center_cm1"],
            "individual_fallback": "_fit_record for rows without an eligible matrix",
        },
    }
    canonical_identity = cast(JsonObject, json.loads(_canonical_bytes(identity)))
    return {
        **canonical_identity,
        "content_sha256": sha256(_canonical_bytes(canonical_identity)).hexdigest(),
    }


def build_general_sers_support_observation(
    fit: FitResult,
    quantities: PublicationQuantities,
    region: SelectedRegion,
    candidates: CandidateSet,
    assessment: ModelAssessment,
    config: AnalysisConfig,
    *,
    matrix_context: VoltageSetMatrix | None = None,
) -> GeneralSersSupportObservation:
    """Derive the single shared, truth-free support observation."""
    if not fit.success or fit.x_roi is None or fit.rmse is None:
        raise ValueError("Support observation requires a successful fit with ROI and RMSE.")
    if not quantities.components:
        raise ValueError("Support observation requires projected components.")
    x_roi = np.asarray(fit.x_roi, dtype=float)
    spacing = np.diff(x_roi)
    if spacing.size == 0 or np.any(spacing <= 0.0):
        raise ValueError("Support observation requires a strictly increasing fitted ROI.")
    spacing_ratio = float(np.max(spacing) / np.min(spacing))
    snr = min(component.height / max(float(fit.rmse), 1e-12) for component in quantities.components)
    samples = min(
        component.fwhm_cm1 / float(np.max(spacing))
        for component in quantities.components
    )
    edge_distance = min(
        min(
            component.center_cm1 - region.bounds_cm1[0],
            region.bounds_cm1[1] - component.center_cm1,
        )
        / component.fwhm_cm1
        for component in quantities.components
    )
    separation: float | None = None
    if len(quantities.components) > 1:
        separation = min(
            abs(left.center_cm1 - right.center_cm1)
            / max(left.fwhm_cm1, right.fwhm_cm1)
            for index, left in enumerate(quantities.components)
            for right in quantities.components[index + 1 :]
        )
    provenance = dict(fit.baseline_provenance)
    required_provenance = {
        "method",
        "provider",
        "provider_version",
        "parameters",
        "context_pad_cm1",
        "irregular_grid_policy",
        "records",
    }
    baseline_method = (
        str(provenance["method"])
        if required_provenance.issubset(provenance)
        else "unavailable"
    )
    sigma = None if fit.sigma is None else np.asarray(fit.sigma, dtype=float)
    noise_identity = (
        NOISE_IDENTITY
        if fit.likelihood == "estimated_noise_gaussian"
        and sigma is not None
        and sigma.shape == x_roi.shape
        and np.all(np.isfinite(sigma))
        and np.all(sigma > 0.0)
        else "unavailable"
    )
    candidates_by_id = {
        candidate.candidate_id: candidate for candidate in candidates.candidates
    }
    flags = tuple(
        sorted(
            {
                flag
                for candidate_id in region.candidate_ids
                for observation in candidates_by_id[candidate_id].observations
                if observation.record_id == fit.filepath
                for flag in observation.flags
            }
        )
    )
    matrix = (
        matrix_context
        if matrix_context is not None and matrix_context.matrix_id == fit.global_fit_id
        else None
    )
    shared_keys = tuple(dict(fit.global_shared_parameters))
    shared_parameter_scope = tuple(
        parameter
        for parameter in ("sigma_cm1", "eta", "asymmetry")
        if any(key.endswith(f"_{parameter}") for key in shared_keys)
    )
    objective_rows = (
        ()
        if matrix is None
        else tuple(
            row
            for row in matrix.rows
            if row.row_status in ("included_global", "duplicate_replicate")
        )
    )
    return GeneralSersSupportObservation(
        component_count=len(quantities.components),
        baseline_method=baseline_method,
        noise_identity=noise_identity,
        snr=snr,
        samples_across_fwhm=samples,
        edge_distance_fwhm=edge_distance,
        minimum_separation_larger_fwhm=separation,
        spacing_ratio=spacing_ratio,
        assessment_eligible=assessment.eligible,
        uncertainty_kind=quantities.uncertainty_kind,
        flags=flags,
        fit_strategy=fit.fit_strategy,
        shared_parameter_scope=shared_parameter_scope,
        model_family=fit.model_family,
        matrix_objective_row_count=len(objective_rows),
        matrix_distinct_potential_count=len({row.voltage for row in objective_rows}),
    )


def evaluate_general_sers_support(
    observation: GeneralSersSupportObservation,
    envelope: GeneralSersSupportEnvelope,
) -> PublicationValidity:
    """Evaluate every frozen support rule and retain every failed reason."""
    reasons: list[str] = []
    if observation.component_count not in envelope.eligible_component_counts:
        reasons.append("component_count_outside_frozen_support")
    if observation.baseline_method not in envelope.eligible_baselines:
        reasons.append("baseline_method_outside_frozen_support")
    if observation.noise_identity not in envelope.eligible_noise_identities:
        reasons.append("noise_identity_outside_frozen_support")
    if observation.snr < envelope.minimum_snr:
        reasons.append("snr_below_frozen_minimum")
    if observation.samples_across_fwhm < envelope.minimum_samples_across_fwhm:
        reasons.append("samples_across_fwhm_below_frozen_minimum")
    if observation.edge_distance_fwhm < envelope.minimum_edge_distance_fwhm:
        reasons.append("edge_distance_below_frozen_minimum")
    separation = observation.minimum_separation_larger_fwhm
    if separation is not None and separation < envelope.minimum_separation_larger_fwhm:
        reasons.append("component_separation_below_frozen_minimum")
    if observation.spacing_ratio > envelope.maximum_spacing_ratio:
        reasons.append("spacing_ratio_above_frozen_maximum")
    if not observation.assessment_eligible:
        reasons.append("assessment_status_not_eligible")
    if observation.uncertainty_kind != envelope.required_uncertainty_kind:
        reasons.append("uncertainty_kind_not_conditional_local")
    if (
        envelope.required_fit_strategy is not None
        and observation.fit_strategy != envelope.required_fit_strategy
    ):
        reasons.append("estimator_strategy_outside_frozen_support")
    if (
        envelope.required_shared_parameter_scope
        and observation.shared_parameter_scope != envelope.required_shared_parameter_scope
    ):
        reasons.append("shared_parameter_scope_outside_frozen_support")
    if (
        envelope.eligible_model_families
        and observation.model_family not in envelope.eligible_model_families
    ):
        reasons.append("model_family_outside_frozen_support")
    if observation.matrix_distinct_potential_count < envelope.minimum_distinct_potentials:
        reasons.append("distinct_potentials_below_frozen_minimum")
    if observation.matrix_objective_row_count < envelope.minimum_objective_rows:
        reasons.append("objective_rows_below_frozen_minimum")
    reasons.extend(
        f"excluded_flag:{flag}"
        for flag in observation.flags
        if flag in envelope.excluded_flags
    )
    if reasons:
        return PublicationValidity("withheld", tuple(reasons))
    return PublicationValidity("supported", ())
