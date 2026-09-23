"""General-SERS support policy and deterministic validation-repair runner."""
from __future__ import annotations

from dataclasses import asdict, replace
from hashlib import sha256
import json
import os
from pathlib import Path
from typing import cast

import numpy as np
from scipy.optimize import linear_sum_assignment

from .config import (
    AnalysisConfig,
    acquisition_profile_sha256,
    build_analysis_plan_draft,
    built_in_acquisition_profile,
    resolve_analysis_plan,
    validate_acquisition_profile,
)
from .fitters import LEGACY_FIT_POLICY
from .general_sers_corpus import generate_general_sers_corpus
from .general_sers_corpus_types import (
    GeneralSersCase,
    GeneralSersCorpusManifest,
    GeneralSersSupportEnvelope,
)
from .general_sers_support import (
    build_general_sers_support_observation,
    evaluate_general_sers_support,
    general_sers_estimator_identity,
)
from .nir_publication_quantity_types import UncertaintyKind
from .nir_publication_types import JsonObject, JsonValue
from .types import FinalRegionDecision

GENERAL_SERS_EVIDENCE_ROOT = Path(__file__).resolve().parent / "general_sers_evidence" / "v3"
GENERAL_SERS_SUPPORT_ENVELOPE_PATH = GENERAL_SERS_EVIDENCE_ROOT / "support-envelope.json"
GENERAL_SERS_SUPPORT_PROTOCOL_PATH = GENERAL_SERS_EVIDENCE_ROOT / "calibration-protocol.json"
GENERAL_SERS_CORPUS_MANIFEST_PATH = GENERAL_SERS_EVIDENCE_ROOT / "corpus-manifest.json"

_REPAIR_SCHEMA = "general-sers-validation-repair/v3"

REQUIRED_HOLDOUT_METRICS = {
    "holdout-estimator-control": (
        "strong_recovery_lower_min",
        "coverage_lower_min",
        "nominal_coverage_contained",
        "informative_interval_fraction_min",
    ),
    "holdout-realistic-core": (
        "strong_recovery_lower_min",
        "coverage_lower_min",
        "nominal_coverage_contained",
        "informative_interval_fraction_min",
    ),
}

_UNSUPPORTED_DEVELOPMENT_CASES = {
    "development-left-boundary",
    "development-right-boundary",
    "development-left-truncated",
    "development-right-truncated",
    "development-severe-nonuniform",
    "development-clipping",
    "development-duplicate-x",
    "development-nonfinite",
    "development-no-common-domain",
    "development-negative-band",
    "development-step-baseline",
}


class GeneralSersValidationError(ValueError):
    """Typed immutable-evidence or recognized source-transition failure."""

    def __init__(self, reason: str, detail: str) -> None:
        self.reason = reason
        self.detail = detail
        super().__init__(detail)



def _canonical_bytes(value: JsonObject) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _with_content_sha256(payload: JsonObject) -> JsonObject:
    body = {key: value for key, value in payload.items() if key != "content_sha256"}
    return {**body, "content_sha256": sha256(_canonical_bytes(body)).hexdigest()}


def _read_self_hashed(path: Path) -> JsonObject:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise GeneralSersValidationError(
            "artifact_invalid",
            f"Invalid immutable general SERS artifact {path}: {exc}",
        ) from exc
    if not isinstance(value, dict):
        raise GeneralSersValidationError(
            "artifact_invalid",
            f"General SERS artifact must be a JSON object: {path}",
        )
    payload = cast(JsonObject, value)
    expected = sha256(
        _canonical_bytes({key: item for key, item in payload.items() if key != "content_sha256"})
    ).hexdigest()
    if payload.get("content_sha256") != expected:
        raise GeneralSersValidationError(
            "artifact_hash_mismatch",
            f"General SERS artifact self-hash mismatch: {path}",
        )
    return payload


def _write_new(path: Path, payload: JsonObject) -> JsonObject:
    value = _with_content_sha256(payload)
    data = _canonical_bytes(value) + b"\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("xb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
    except FileExistsError as exc:
        raise FileExistsError(f"Immutable artifact already exists: {path}") from exc
    return value


def _load_manifest(path: Path) -> GeneralSersCorpusManifest:
    value = _read_self_hashed(path)
    cases_value = cast(list[JsonObject], value["cases"])
    assets_value = cast(list[list[str]], value["asset_sha256s"])
    cases = tuple(
        GeneralSersCase(
            case_id=cast(str, case["case_id"]),
            stratum=cast(str, case["stratum"]),
            seed=cast(int, case["seed"]),
            factors=tuple(tuple(cast(list[str], row)) for row in cast(list[JsonValue], case["factors"])),
            record_ids=tuple(cast(list[str], case["record_ids"])),
            cohort_ids=tuple(cast(list[str], case.get("cohort_ids", []))),
            designated_record_ids=tuple(
                cast(list[str], case.get("designated_record_ids", []))
            ),
        )
        for case in cases_value
    )
    return GeneralSersCorpusManifest(
        schema_version=cast(str, value["schema_version"]),
        generator_sha256=cast(str, value["generator_sha256"]),
        cases=cases,
        asset_sha256s=tuple((row[0], row[1]) for row in assets_value),
        content_sha256=cast(str, value["content_sha256"]),
    )


def load_general_sers_support_envelope(path: str | Path) -> GeneralSersSupportEnvelope:
    """Load a self-hashed envelope and validate sibling protocol/corpus identities."""
    source = Path(path)
    value = _read_self_hashed(source)
    envelope = GeneralSersSupportEnvelope(
        schema_version=cast(str, value["schema_version"]),
        protocol_sha256=cast(str, value["protocol_sha256"]),
        corpus_manifest_sha256=cast(str, value["corpus_manifest_sha256"]),
        eligible_component_counts=tuple(cast(list[int], value["eligible_component_counts"])),
        eligible_baselines=tuple(cast(list[str], value["eligible_baselines"])),
        eligible_noise_identities=tuple(cast(list[str], value["eligible_noise_identities"])),
        minimum_snr=float(cast(float, value["minimum_snr"])),
        minimum_samples_across_fwhm=float(cast(float, value["minimum_samples_across_fwhm"])),
        minimum_edge_distance_fwhm=float(cast(float, value["minimum_edge_distance_fwhm"])),
        minimum_separation_larger_fwhm=float(cast(float, value["minimum_separation_larger_fwhm"])),
        maximum_spacing_ratio=float(cast(float, value["maximum_spacing_ratio"])),
        required_assessment_status="eligible",
        required_uncertainty_kind="conditional_local",
        excluded_flags=tuple(cast(list[str], value["excluded_flags"])),
        content_sha256=cast(str, value["content_sha256"]),
        required_fit_strategy=cast(str | None, value.get("required_fit_strategy")),
        required_shared_parameter_scope=tuple(
            cast(list[str], value.get("required_shared_parameter_scope", []))
        ),
        eligible_model_families=tuple(
            cast(list[str], value.get("eligible_model_families", []))
        ),
        minimum_distinct_potentials=int(value.get("minimum_distinct_potentials", 0)),
        minimum_objective_rows=int(value.get("minimum_objective_rows", 0)),
        calibrated_truth_snr_range=(
            None
            if value.get("calibrated_truth_snr_range") is None
            else tuple(cast(list[float], value["calibrated_truth_snr_range"]))
        ),
    )
    protocol_path = source.with_name("calibration-protocol.json")
    manifest_path = source.with_name("corpus-manifest.json")
    if protocol_path.exists() or manifest_path.exists():
        if not protocol_path.is_file() or not manifest_path.is_file():
            raise ValueError("Support evidence siblings must be complete.")
        protocol = _read_self_hashed(protocol_path)
        manifest = _load_manifest(manifest_path)
        if (
            envelope.protocol_sha256 != protocol["content_sha256"]
            or envelope.corpus_manifest_sha256 != manifest.content_sha256
            or protocol["corpus_manifest_sha256"] != manifest.content_sha256
        ):
            raise ValueError("General SERS protocol/corpus/envelope identity mismatch.")
    return envelope


def _runtime_config(case_root: Path) -> AnalysisConfig:
    base = built_in_acquisition_profile()
    case_id = next(
        (part for part in reversed(case_root.parts) if part.startswith(("development-", "calibration-", "candidate-", "holdout-"))),
        case_root.name,
    )
    if any(part in ("calibration", "candidate", "holdout") for part in case_root.parts):
        search_range = (2190.0, 2270.0)
    elif "shifted-domain" in case_id:
        search_range = (2260.0, 2360.0)
    elif "no-common-domain" in case_id:
        search_range = (2060.0, 2370.0)
    else:
        search_range = (2180.0, 2280.0)
    profile = validate_acquisition_profile(
        replace(
            base,
            region_search=replace(
                base.region_search,
                search_range_cm1=search_range,
                fallback_region_cm1=search_range,
            ),
        )
    )
    return AnalysisConfig(
        base_dir=str(case_root),
        acquisition_profile=profile,
        acquisition_profile_sha256=acquisition_profile_sha256(profile),
        profile_source_kind="built_in",
        profile_base_id=base.profile_id,
        assessment_fit_attempts=2,
        assessment_fit_maxfev=1_200,
        assessment_fit_tolerance=1e-8,
        fit_attempts=6,
        fit_maxfev=6_000,
        random_seed=0,
        verbose=False,
    )


def _config_identity(config: AnalysisConfig) -> JsonObject:
    from . import pipeline

    preprocessing = pipeline._staged_preprocessing_provenance(config)
    normalized_config_repr = repr(config).replace(config.base_dir, "<corpus-root>")
    estimator_identity = general_sers_estimator_identity(config)
    projection: JsonObject = {
        "normalized_config_repr": normalized_config_repr,
        "preprocessing": cast(JsonObject, preprocessing),
        "estimator_identity": estimator_identity,
    }
    return {
        "runtime_config_sha256": sha256(repr(config).encode("utf-8")).hexdigest(),
        "normalized_config_sha256": sha256(
            normalized_config_repr.encode("utf-8")
        ).hexdigest(),
        "preprocessing_sha256": sha256(_canonical_bytes(cast(JsonObject, preprocessing))).hexdigest(),
        "projection_sha256": sha256(_canonical_bytes(projection)).hexdigest(),
        "estimator_identity_sha256": estimator_identity["content_sha256"],
    }


def _prediction_record(record_id: str, status: str, reasons: list[str]) -> JsonObject:
    return {
        "record_id": record_id,
        "status": status,
        "reasons": reasons,
        "components": [],
    }


def _run_case_cohort(
    corpus_root: Path,
    case: GeneralSersCase,
    prediction_root: Path,
    protocol_sha256: str,
    support_envelope: GeneralSersSupportEnvelope,
    *,
    score_truth: bool = True,
) -> JsonObject:
    from . import pipeline
    from .io import load_spectral_data
    from .models import publication_quantities

    case_root = corpus_root / Path(case.record_ids[0]).parent.parent
    config = _runtime_config(case_root)
    admission = load_spectral_data(str(case_root))
    relative_by_path = {
        str((corpus_root / record_id).resolve()): record_id for record_id in case.record_ids
    }
    stages = ["io_admission"]
    predictions: dict[str, JsonObject] = {}
    for entry in admission.skipped:
        record_id = relative_by_path[str(Path(entry.filepath).resolve())]
        predictions[record_id] = _prediction_record(
            record_id,
            "source_admission_failed",
            [entry.reason or "source_admission_failed_without_reason"],
        )
    operational_error: str | None = None
    unresolved_status = "no_candidate"
    unresolved_reasons = ["production_discovery_returned_no_candidate"]
    discovery_evidence: JsonObject | None = None
    final_fit_count = 0
    plan_preprocessing_sha256: str | None = None
    if admission.records:
        try:
            discovered = pipeline.run_analysis_on_records(
                list(admission.records), config, fit_policy=LEGACY_FIT_POLICY,
            )
            stages.append("discovery")
            if discovered.draft is None or discovered.draft.candidates is None:
                raise RuntimeError("Production discovery did not return a candidate draft.")
            suggestions = discovered.draft.suggested_regions
            discovered_candidates = discovered.draft.candidates
            discovery_evidence = {
                "candidate_set_sha256": sha256(
                    repr(discovered_candidates).encode("utf-8")
                ).hexdigest(),
                "candidate_ids": [
                    candidate.candidate_id
                    for candidate in discovered_candidates.candidates
                ],
                "candidate_centers_cm1": [
                    candidate.center_cm1
                    for candidate in discovered_candidates.candidates
                ],
                "candidate_flags": [
                    list(candidate.flags)
                    for candidate in discovered_candidates.candidates
                ],
                "suggested_regions": [
                    {
                        "region_id": region.region_id,
                        "bounds_cm1": list(region.bounds_cm1),
                        "candidate_ids": list(region.candidate_ids),
                    }
                    for region in suggestions
                ],
                "preprocessing_provenance_sha256": sha256(
                    repr(discovered.draft.preprocessing_provenance).encode("utf-8")
                ).hexdigest(),
            }
            if discovered_candidates.candidates:
                unresolved_status = "no_eligible_model"
                unresolved_reasons = ["production_assessment_not_final"]
            if discovered_candidates.candidates and suggestions:
                selected = build_analysis_plan_draft(
                    lifecycle="regions_selected",
                    acquisition_profile=config.acquisition_profile,
                    candidates=discovered.draft.candidates,
                    suggested_regions=suggestions,
                    selected_regions=suggestions,
                    preprocessing_provenance=discovered.draft.preprocessing_provenance,
                    schema_version=1,
                )
                assessed = pipeline.run_analysis_on_records(
                    list(admission.records),
                    config,
                    selected,
                    assessment_only=True,
                    fit_policy=LEGACY_FIT_POLICY,
                )
                stages.append("assessment")
                if assessed.draft is None:
                    raise RuntimeError("Production assessment did not return a draft.")
                assessment_reasons = sorted(
                    {
                        reason
                        for recommendation in assessed.draft.recommendations
                        for assessment in recommendation.assessments
                        for reason in assessment.rejection_reasons
                    }
                )
                if assessment_reasons:
                    unresolved_reasons = assessment_reasons
                decisions: list[FinalRegionDecision] = []
                for recommendation in assessed.draft.recommendations:
                    choice = recommendation.recommendation
                    eligible = (
                        choice is not None
                        and any(
                            assessment.choice == choice and assessment.eligible
                            for assessment in recommendation.assessments
                        )
                    )
                    if not eligible:
                        decisions = []
                        break
                    decisions.append(
                        FinalRegionDecision(
                            region_id=recommendation.region_id,
                            choice=choice,
                            origin="analyst_accept",
                            override_reason=(
                                "Accepted actual ambiguous production recommendation "
                                "for frozen validation."
                                if recommendation.status == "ambiguous"
                                else None
                            ),
                            decided_by="general-sers-validation/v2",
                            decided_at="2026-09-08T00:00:00Z",
                        )
                    )
                if decisions and len(decisions) == len(assessed.draft.selected_regions):
                    decided = build_analysis_plan_draft(
                        lifecycle="assessed",
                        acquisition_profile=assessed.draft.acquisition_profile,
                        candidates=assessed.draft.candidates,
                        suggested_regions=assessed.draft.suggested_regions,
                        selected_regions=assessed.draft.selected_regions,
                        recommendations=assessed.draft.recommendations,
                        partial_decisions=tuple(decisions),
                        preprocessing_provenance=assessed.draft.preprocessing_provenance,
                        schema_version=1,
                    )
                    final = pipeline.run_analysis_on_records(
                        list(admission.records), config, resolve_analysis_plan(decided),
                        fit_policy=LEGACY_FIT_POLICY,
                    )
                    if final.plan is None:
                        raise RuntimeError(
                            "Production recommendation did not resolve to Final."
                        )
                    stages.extend(("resolution", "Final"))
                    plan_preprocessing_sha256 = sha256(
                        repr(final.plan.preprocessing_provenance).encode("utf-8")
                    ).hexdigest()
                    for region_result in final.region_results:
                        final_fit_count += len(region_result.fits)
                        for fit in region_result.fits:
                            record_id = relative_by_path[str(Path(fit.filepath).resolve())]
                            prediction = predictions.setdefault(
                                record_id,
                                _prediction_record(record_id, "fit_failed", []),
                            )
                            if not fit.success:
                                cast(list[str], prediction["reasons"]).append(
                                    fit.error or "fit_failed_without_reason"
                                )
                                continue
                            quantities = publication_quantities(
                                fit, region_result.region.bounds_cm1
                            )
                            prediction["status"] = "fit_succeeded"
                            assessment = next(
                                item
                                for item in region_result.recommendation.assessments
                                if item.choice == region_result.final_decision.choice
                            )
                            support_observation = build_general_sers_support_observation(
                                fit,
                                quantities,
                                region_result.region,
                                final.plan.candidates,
                                assessment,
                                config,
                                matrix_context=next(
                                    (
                                        matrix
                                        for matrix in region_result.voltage_matrices
                                        if matrix.matrix_id == fit.global_fit_id
                                    ),
                                    None,
                                ),
                            )
                            support_validity = evaluate_general_sers_support(
                                support_observation, support_envelope
                            )
                            supported_before_truth = (
                                support_validity.status == "supported"
                            )
                            serialized_components = cast(
                                list[JsonObject], prediction["components"]
                            )
                            serialized_components.extend(
                                {
                                    "component_id": f"{region_result.region.region_id}:{component.component_id}",
                                    "region_id": region_result.region.region_id,
                                    "region_bounds_cm1": list(region_result.region.bounds_cm1),
                                    "fit_model_family": fit.model_family,
                                    "baseline_method": (
                                        config.acquisition_profile.discovery.baseline.method
                                    ),
                                    "fit_strategy": fit.fit_strategy,
                                    "fit_global_id": fit.global_fit_id,
                                    "fit_configuration_sha256": sha256(
                                        repr((
                                            fit.region_bounds_cm1,
                                            fit.model_family,
                                            fit.parameter_order,
                                            fit.background_method,
                                            fit.baseline_provenance,
                                        )).encode("utf-8")
                                    ).hexdigest(),
                                    "center_cm1": quantity.center_cm1,
                                    "fwhm_cm1": quantity.fwhm_cm1,
                                    "height": quantity.height,
                                    "fixed_support_area": quantity.area,
                                    "standard_errors": quantity.standard_errors,
                                    "uncertainty_kind": quantities.uncertainty_kind,
                                    "supported_before_truth": supported_before_truth,
                                    "support_observation": asdict(support_observation),
                                    "support_reasons": list(support_validity.reasons),
                                }
                                for component, quantity in zip(
                                    fit.components, quantities.components, strict=True
                                )
                            )
            for record in admission.records:
                record_id = relative_by_path[str(Path(record.filepath).resolve())]
                predictions.setdefault(
                    record_id,
                    _prediction_record(
                        record_id, unresolved_status, list(unresolved_reasons)
                    ),
                )
        except (ValueError, RuntimeError) as exc:
            operational_error = f"{type(exc).__name__}:{exc}"
            for record in admission.records:
                record_id = relative_by_path[str(Path(record.filepath).resolve())]
                predictions.setdefault(
                    record_id,
                    _prediction_record(record_id, "fit_failed", [operational_error]),
                )
    ordered_predictions = [predictions[record_id] for record_id in case.record_ids]
    for prediction in ordered_predictions:
        prediction["discovery_evidence"] = discovery_evidence
    prediction_payload = _write_new(
        prediction_root / f"{case.case_id}.json",
        {
            "schema_version": "general-sers-predictions/v2",
            "case_id": case.case_id,
            "discovery_evidence": discovery_evidence,
            "records": ordered_predictions,
        },
    )
    score: JsonObject = {}
    if score_truth:
        truths = [
            cast(
                JsonObject,
                json.loads(
                    (corpus_root / record_id)
                    .with_suffix(".truth.json")
                    .read_text(encoding="utf-8")
                ),
            )
            for record_id in case.record_ids
        ]
        score = _score_case(truths, ordered_predictions, protocol_sha256)
    return {
        "case_id": case.case_id,
        "stratum": case.stratum,
        "record_count": len(case.record_ids),
        "admitted_count": len(admission.loaded),
        "admission_failure_count": len(admission.skipped),
        "production_stages": stages,
        "operational_error": operational_error,
        "final_fit_count": final_fit_count,
        "operational_outcome_count": len(ordered_predictions),
        "supported_claim_count": sum(
            cast(bool, component["supported_before_truth"])
            for prediction in ordered_predictions
            for component in cast(list[JsonObject], prediction["components"])
        ),
        "prediction_sha256": prediction_payload["content_sha256"],
        "config_identity": _config_identity(config),
        "plan_preprocessing_sha256": plan_preprocessing_sha256,
        **score,
    }



def _run_case(
    corpus_root: Path,
    case: GeneralSersCase,
    prediction_root: Path,
    protocol_sha256: str,
    support_envelope: GeneralSersSupportEnvelope,
) -> JsonObject:
    """Run one full production chain per independent confirmatory cohort."""
    if not case.cohort_ids:
        return _run_case_cohort(
            corpus_root, case, prediction_root, protocol_sha256, support_envelope
        )
    cohort_results: list[JsonObject] = []
    records: list[JsonObject] = []
    for cohort_index, cohort_id in enumerate(case.cohort_ids):
        record_ids = case.record_ids[3 * cohort_index : 3 * cohort_index + 3]
        cohort_case = GeneralSersCase(
            case_id=f"{case.case_id}--{cohort_id}",
            stratum=case.stratum,
            seed=case.seed + 3 * cohort_index,
            factors=case.factors,
            record_ids=record_ids,
            cohort_ids=(cohort_id,),
            designated_record_ids=(record_ids[cohort_index % 3],),
        )
        result = _run_case_cohort(
            corpus_root,
            cohort_case,
            prediction_root / "cohorts" / case.case_id,
            protocol_sha256,
            support_envelope,
            score_truth=False,
        )
        cohort_results.append(result)
        prediction = _read_self_hashed(
            prediction_root
            / "cohorts"
            / case.case_id
            / f"{cohort_case.case_id}.json"
        )
        cohort_records = cast(list[JsonObject], prediction["records"])
        for slot, record in enumerate(cohort_records):
            record["cohort_id"] = cohort_id
            record["cohort_index"] = cohort_index
            record["potential_slot"] = slot
        records.extend(cohort_records)
    prediction_payload = _write_new(
        prediction_root / f"{case.case_id}.json",
        {
            "schema_version": "general-sers-predictions/v3",
            "case_id": case.case_id,
            "cohort_count": len(case.cohort_ids),
            "records": records,
        },
    )
    # Held-out truth is loaded only after all production predictions are durable.
    truths = [
        cast(
            JsonObject,
            json.loads(
                (corpus_root / record_id)
                .with_suffix(".truth.json")
                .read_text(encoding="utf-8")
            ),
        )
        for record_id in case.record_ids
    ]
    score = _score_case_views(case, truths, records, protocol_sha256)
    global_fit_ids = {
        cast(str, component["fit_global_id"])
        for record in records
        for component in cast(list[JsonObject], record["components"])
        if component.get("fit_global_id") is not None
    }
    cohort_prediction_sha256s = [
        [cast(str, row["case_id"]), cast(str, row["prediction_sha256"])]
        for row in cohort_results
    ]
    matrix_integrity_errors: list[str] = []
    for cohort_index, cohort_id in enumerate(case.cohort_ids):
        cohort_records = records[3 * cohort_index : 3 * cohort_index + 3]
        components = [
            cast(list[JsonObject], record["components"])
            for record in cohort_records
        ]
        if not all(len(items) == 1 for items in components):
            continue
        cohort_components = [items[0] for items in components]
        ids = {component.get("fit_global_id") for component in cohort_components}
        if len(ids) != 1 or None in ids:
            matrix_integrity_errors.append(f"{cohort_id}:global_fit_identity")
        if any(component.get("fit_strategy") != "global_voltage_set" for component in cohort_components):
            matrix_integrity_errors.append(f"{cohort_id}:fit_strategy")
        if [record.get("potential_slot") for record in cohort_records] != [0, 1, 2]:
            matrix_integrity_errors.append(f"{cohort_id}:potential_slots")
    shared_fwhm_slot_equality = all(
        len(
            {
                round(float(component[0]["fwhm_cm1"]), 12)
                for component in (
                    cast(list[JsonObject], record["components"])
                    for record in records[3 * cohort_index : 3 * cohort_index + 3]
                )
                if component
            }
        ) <= 1
        for cohort_index in range(len(case.cohort_ids))
    )
    return {
        "case_id": case.case_id,
        "stratum": case.stratum,
        "record_count": len(case.record_ids),
        "cohort_count": len(case.cohort_ids),
        "admitted_count": sum(cast(int, row["admitted_count"]) for row in cohort_results),
        "admission_failure_count": sum(
            cast(int, row["admission_failure_count"]) for row in cohort_results
        ),
        "production_stages": [
            stage
            for stage in ("io_admission", "discovery", "assessment", "resolution", "Final")
            if any(stage in cast(list[str], row["production_stages"]) for row in cohort_results)
        ],
        "production_chain_count": len(cohort_results),
        "operational_error": next(
            (
                cast(str, row["operational_error"])
                for row in cohort_results
                if row["operational_error"] is not None
            ),
            None,
        ),
        "final_fit_count": sum(cast(int, row["final_fit_count"]) for row in cohort_results),
        "operational_outcome_count": len(records),
        "supported_claim_count": sum(
            cast(bool, component["supported_before_truth"])
            for record in records
            for component in cast(list[JsonObject], record["components"])
        ),
        "prediction_sha256": prediction_payload["content_sha256"],
        "config_identity": cohort_results[0]["config_identity"],
        "cohort_config_identities": [row["config_identity"] for row in cohort_results],
        "plan_preprocessing_sha256": None,
        "global_fit_count": len(global_fit_ids),
        "cohort_prediction_sha256s": cohort_prediction_sha256s,
        "matrix_integrity_errors": matrix_integrity_errors,
        "shared_fwhm_slot_equality": shared_fwhm_slot_equality,
        **score,
    }


def _withheld_before_truth_count(predictions: list[JsonObject]) -> int:
    """Count each expected one-band trial unavailable before truth as withheld."""
    return sum(
        not components
        or not all(cast(bool, component["supported_before_truth"]) for component in components)
        for prediction in predictions
        for components in (cast(list[JsonObject], prediction["components"]),)
    )


def _score_case_views(
    case: GeneralSersCase,
    truths: list[JsonObject],
    predictions: list[JsonObject],
    protocol_sha256: str,
) -> JsonObject:
    truth_by_id = {cast(str, row["record_id"]): row for row in truths}
    prediction_by_id = {cast(str, row["record_id"]): row for row in predictions}

    def score_ids(record_ids: tuple[str, ...]) -> JsonObject:
        return _score_case(
            [truth_by_id[record_id] for record_id in record_ids],
            [prediction_by_id[record_id] for record_id in record_ids],
            protocol_sha256,
        )

    primary = score_ids(case.designated_record_ids)
    slot_scores = [score_ids(case.record_ids[slot::3]) for slot in range(3)]
    all_scores = slot_scores
    primary_predictions = [prediction_by_id[item] for item in case.designated_record_ids]
    withheld_before_truth_count = _withheld_before_truth_count(primary_predictions)
    return {
        "truth_components_per_record": [
            len(cast(list[JsonObject], truth["components"])) for truth in truths
        ],
        "truth_component_denominator": sum(
            cast(int, score["truth_component_denominator"]) for score in all_scores
        ),
        "prediction_component_denominator": sum(
            cast(int, score["prediction_component_denominator"]) for score in all_scores
        ),
        "matched_component_count": sum(
            cast(int, score["matched_component_count"]) for score in all_scores
        ),
        "missed_component_count": sum(
            cast(int, score["missed_component_count"]) for score in all_scores
        ),
        "extra_claim_count": sum(
            cast(int, score["extra_claim_count"]) for score in all_scores
        ),
        "component_accounting": [
            item
            for score in all_scores
            for item in cast(list[JsonObject], score["component_accounting"])
        ],
        "recovery_score": primary["recovery_score"],
        "recovery_views": {
            "primary": primary["recovery_score"],
            "slot:-0.10V": slot_scores[0]["recovery_score"],
            "slot:+0.00V": slot_scores[1]["recovery_score"],
            "slot:+0.10V": slot_scores[2]["recovery_score"],
        },
        "scored_truth_supports": [
            item
            for score in all_scores
            for item in cast(list[JsonObject], score["scored_truth_supports"])
        ],
        "primary_record_ids": list(case.designated_record_ids),
        "withheld_before_truth_count": withheld_before_truth_count,
        "width_drift_errors": [
            {
                "record_id": record_id,
                "potential_slot": truth_by_id[record_id].get("potential_slot"),
                "true_fwhm_cm1": cast(list[JsonObject], truth_by_id[record_id]["components"])[0]["fwhm_cm1"],
                "predicted_fwhm_cm1": (
                    cast(list[JsonObject], prediction_by_id[record_id]["components"])[0]["fwhm_cm1"]
                    if cast(list[JsonObject], prediction_by_id[record_id]["components"])
                    else None
                ),
            }
            for record_id in case.record_ids
        ] if dict(case.factors).get("width") == "within_cohort_drift" else [],
    }

def _score_case(
    truths: list[JsonObject],
    predictions: list[JsonObject],
    protocol_sha256: str,
) -> JsonObject:
    from . import pipeline
    from .nir_publication_quantity_types import PublicationComponent, PublicationQuantities
    from .nir_publication_recovery_types import (
        ComponentId,
        IntervalRules,
        MarginalLevels,
        MetricSpec,
        PredictedComponent,
        RecoveryPredictionRecord,
        RecoveryTolerances,
        RecoveryTruthComponent,
        RecoveryTruthRecord,
        RecordId,
        StrongBandRules,
        ValidatedRecoveryProtocolCase,
    )

    from .general_sers_corpus import (
        _truth_area_on_support,
        _truth_envelope_area_on_support,
    )

    prediction_by_id = {
        cast(str, prediction["record_id"]): prediction
        for prediction in predictions
    }
    truth_records: list[RecoveryTruthRecord] = []
    scored_truth_supports: list[JsonObject] = []
    for truth in truths:
        record_id = cast(str, truth["record_id"])
        prediction = prediction_by_id[record_id]
        predicted_components = cast(list[JsonObject], prediction["components"])
        discovery = prediction.get("discovery_evidence")
        suggested_regions = (
            []
            if not isinstance(discovery, dict)
            else cast(list[JsonObject], discovery.get("suggested_regions", []))
        )
        projected_truth_components: list[RecoveryTruthComponent] = []
        observable_components = truth.get("observable_envelope_components")
        estimand_components = (
            cast(list[JsonObject], observable_components)
            if isinstance(observable_components, list)
            else cast(list[JsonObject], truth["components"])
        )
        for component in estimand_components:
            center = float(component["center_cm1"])
            if predicted_components:
                nearest = min(
                    predicted_components,
                    key=lambda predicted: abs(
                        float(predicted["center_cm1"]) - center
                    ),
                )
                support = tuple(cast(list[float], nearest["region_bounds_cm1"]))
            else:
                containing = [
                    region
                    for region in suggested_regions
                    if float(cast(list[float], region["bounds_cm1"])[0])
                    <= center
                    <= float(cast(list[float], region["bounds_cm1"])[1])
                ]
                support = tuple(
                    cast(
                        list[float],
                        (
                            containing[0]["bounds_cm1"]
                            if containing
                            else truth["fixed_support_bounds_cm1"]
                        ),
                    )
                )
            scored_area = (
                _truth_envelope_area_on_support(
                    cast(list[JsonObject], truth["latent_components"]),
                    (float(support[0]), float(support[1])),
                )
                if component.get("estimand_kind") == "observable_band_envelope"
                else _truth_area_on_support(
                    component, (float(support[0]), float(support[1]))
                )
            )
            scored_truth_supports.append(
                {
                    "record_id": record_id,
                    "component_id": component["component_id"],
                    "support_bounds_cm1": [float(support[0]), float(support[1])],
                    "fixed_support_area": scored_area,
                }
            )
            projected_truth_components.append(
                RecoveryTruthComponent(
                    component_id=ComponentId(cast(str, component["component_id"])),
                    center_cm1=center,
                    fwhm_cm1=float(component["fwhm_cm1"]),
                    height=float(component["actual_profile_height"]),
                    area=scored_area,
                    snr=float(truth["target_snr"]),
                )
            )
        truth_records.append(
            RecoveryTruthRecord(
                record_id=RecordId(cast(str, truth["record_id"])),
                shape=cast(str, truth["shape_identity"]),
                noise=cast(str, truth["noise_identity"]),
                baseline=cast(str, truth["baseline_identity"]),
                sampling_step_cm1=float(truth["sampling_step_cm1"]),
                components=tuple(projected_truth_components),
            )
        )
    prediction_records: list[RecoveryPredictionRecord] = []
    for prediction in predictions:
        components = cast(list[JsonObject], prediction["components"])
        if not components:
            continue
        quantity_components: list[PublicationComponent] = []
        claims: list[PredictedComponent] = []
        for index, component in enumerate(components):
            standard_errors_value = component["standard_errors"]
            standard_errors = (
                None
                if standard_errors_value is None
                else tuple(float(value) for value in cast(list[float], standard_errors_value))
            )
            quantity_components.append(
                PublicationComponent(
                    center_cm1=float(component["center_cm1"]),
                    fwhm_cm1=float(component["fwhm_cm1"]),
                    height=float(component["height"]),
                    area=float(component["fixed_support_area"]),
                    standard_errors=standard_errors,
                )
            )
            claims.append(
                PredictedComponent(
                    component_id=ComponentId(cast(str, component["component_id"])),
                    quantity_index=index,
                    supported_before_truth=cast(bool, component["supported_before_truth"]),
                )
            )
        uncertainty_kind = cast(str, components[0]["uncertainty_kind"])
        prediction_records.append(
            RecoveryPredictionRecord(
                record_id=RecordId(cast(str, prediction["record_id"])),
                quantities=PublicationQuantities(
                    components=tuple(quantity_components),
                    derived_covariance=None,
                    uncertainty_kind=cast(UncertaintyKind, uncertainty_kind),
                    uncertainty_unavailable_reason=(
                        None if uncertainty_kind == "conditional_local" else "missing_covariance"
                    ),
                ),
                components=tuple(claims),
            )
        )
    marginal_shapes = tuple(sorted({record.shape for record in truth_records}))
    marginal_noises = tuple(sorted({record.noise for record in truth_records}))
    marginal_baselines = tuple(sorted({record.baseline for record in truth_records}))
    case = ValidatedRecoveryProtocolCase(
        protocol_id="general-sers-validation/v2",
        protocol_sha256=protocol_sha256,
        case_id=cast(str, truths[0]["case_id"]),
        metric_specs=(
            MetricSpec("strong_recovery_lower_min", 0.80, "minimum"),
            MetricSpec("marginal_recovery_lower_min", 0.80, "minimum"),
            MetricSpec("coverage_lower_min", 0.80, "minimum"),
            MetricSpec("nominal_coverage_contained", 1.0, "minimum"),
            MetricSpec("marginal_coverage_min", 0.80, "minimum"),
            MetricSpec("marginal_coverage_max", 0.99, "maximum"),
            MetricSpec("informative_interval_fraction_min", 55.0 / 60.0, "minimum"),
            MetricSpec("challenging_claims_supported", 1.0, "minimum"),
        ),
        recovery=RecoveryTolerances(0.5, 0.10, 0.20, 0.20, 0.20),
        intervals=IntervalRules(0.95, 0.95, 0.40, 0.40, 0.40),
        strong=StrongBandRules(12.0, 1.5, 9.0),
        marginals=MarginalLevels(marginal_shapes, marginal_noises, marginal_baselines),
        challenging_minimum_independent_records=60,
    )
    score = pipeline.score_publication_recovery(
        tuple(truth_records), tuple(prediction_records), case
    )
    truth_counts = [len(record.components) for record in truth_records]
    truth_denominator = sum(truth_counts)
    prediction_denominator = sum(len(record.components) for record in prediction_records)
    matched = sum(item.status == "matched" for item in score.accounting)
    missed = sum(item.status == "missed" for item in score.accounting)
    serialized_score = cast(
        JsonObject,
        json.loads(
            json.dumps(asdict(score), default=lambda value: value.item())
        ),
    )
    return {
        "truth_components_per_record": truth_counts,
        "truth_component_denominator": truth_denominator,
        "prediction_component_denominator": prediction_denominator,
        "matched_component_count": matched,
        "missed_component_count": missed,
        "extra_claim_count": len(score.extra_claims),
        "component_accounting": serialized_score["accounting"],
        "recovery_score": serialized_score,
        "scored_truth_supports": scored_truth_supports,
    }

def _calibration_protocol(
    manifest: GeneralSersCorpusManifest,
    estimator_identity: JsonObject,
) -> JsonObject:
    return _with_content_sha256(
        {
            "schema_version": "general-sers-calibration/v3",
            "corpus_manifest_sha256": manifest.content_sha256,
            "estimator_identity": estimator_identity,
            "record_counts": {
                "development_mechanism": 3,
                "calibration_estimator_control": {"cohorts": 60, "records": 180, "potentials_per_cohort": 3},
                "calibration_realistic_core": {"cohorts": 60, "records": 180, "potentials_per_cohort": 3},
                "calibration_flat_null": {"cohorts": 60, "records": 180, "potentials_per_cohort": 3},
                "calibration_shot_point_stress": {"cohorts": 60, "records": 180, "potentials_per_cohort": 3},
                "calibration_ar1_point_stress": {"cohorts": 60, "records": 180, "potentials_per_cohort": 3},
                "candidate_realistic_core": {"cohorts": 60, "records": 180, "potentials_per_cohort": 3},
                "candidate_flat_null": {"cohorts": 60, "records": 180, "potentials_per_cohort": 3},
                "holdout_estimator_control": {"cohorts": 60, "records": 180, "potentials_per_cohort": 3},
                "holdout_realistic_core": {"cohorts": 60, "records": 180, "potentials_per_cohort": 3},
                "holdout_flat_null": {"cohorts": 60, "records": 180, "potentials_per_cohort": 3},
            },
            "point_recovery": {
                "center_absolute_floor_cm1": 0.5,
                "center_fraction_of_true_fwhm": 0.10,
                "fwhm_relative": 0.20,
                "height_relative": 0.20,
                "fixed_support_area_relative": 0.20,
                "wilson_lower_minimum": 0.80,
            },
            "conditional_local_intervals": {
                "nominal_level": 0.95,
                "wilson_level": 0.95,
                "wilson_lower_minimum": 0.80,
                "minimum_informative_count": 55,
                "record_count": 60,
                "relative_full_width_maximum": 0.40,
            },
            "provisional_envelope": {
                "component_count": 1,
                "baseline": "arpls",
                "noise_identity": "independent_first_difference_mad",
                "minimum_snr": 12.0,
                "minimum_samples_across_fwhm": 9.0,
                "minimum_edge_distance_fwhm": 2.5,
                "maximum_spacing_ratio": 1.05,
                "required_assessment_status": "eligible",
                "required_uncertainty_kind": "conditional_local",
                "required_fit_strategy": "global_voltage_set",
                "required_shared_parameter_scope": ["sigma_cm1", "eta"],
                "eligible_model_families": ["pseudo_voigt"],
                "minimum_distinct_potentials": 3,
                "minimum_objective_rows": 3,
                "calibrated_truth_snr_range": [16.0, 34.0],
                "excluded_flags": ["edge", "possible_saturation", "irregular_grid"],
            },
            "selection_rule": "production_suggested_regions_and_returned_candidate_ids",
            "selected_count_policy": "assessment_policy_for_selected_peaks",
        }
    )


def _metric_pass(case_result: JsonObject, metric_id: str) -> bool:
    score = cast(JsonObject, case_result["recovery_score"])
    metrics = cast(list[JsonObject], score["metrics"])
    metric = next(item for item in metrics if item["metric_id"] == metric_id)
    return metric["passed"] is True


def _supported_extra_count(case_result: JsonObject) -> int:
    score = cast(JsonObject, case_result["recovery_score"])
    extras = cast(list[JsonObject], score["extra_claims"])
    return max(
        cast(int, case_result.get("supported_claim_count", 0)),
        sum(cast(bool, extra["supported_before_truth"]) for extra in extras),
    )


def _unsupported_controls_pass(case_results: list[JsonObject]) -> bool:
    by_id = {cast(str, row["case_id"]): row for row in case_results}
    for case_id in _UNSUPPORTED_DEVELOPMENT_CASES:
        row = by_id.get(case_id)
        if row is None:
            return False
        if (
            cast(int, row["operational_outcome_count"])
            != cast(int, row["record_count"])
            or cast(int, row["supported_claim_count"]) != 0
            or cast(int, row["matched_component_count"])
            + cast(int, row["missed_component_count"])
            != cast(int, row["truth_component_denominator"])
            or cast(int, row["matched_component_count"])
            + cast(int, row["extra_claim_count"])
            != cast(int, row["prediction_component_denominator"])
        ):
            return False
    return True


def _support_envelope_payload(
    protocol: JsonObject,
    manifest: GeneralSersCorpusManifest,
) -> JsonObject:
    return _with_content_sha256(
        {
            "schema_version": "general-sers-support/v2",
            "protocol_sha256": protocol["content_sha256"],
            "corpus_manifest_sha256": manifest.content_sha256,
            "eligible_component_counts": [1],
            "eligible_baselines": ["arpls"],
            "eligible_noise_identities": ["independent_first_difference_mad"],
            "minimum_snr": 12.0,
            "minimum_samples_across_fwhm": 9.0,
            "minimum_edge_distance_fwhm": 2.5,
            "minimum_separation_larger_fwhm": 1.5,
            "maximum_spacing_ratio": 1.05,
            "required_assessment_status": "eligible",
            "required_uncertainty_kind": "conditional_local",
            "required_fit_strategy": "global_voltage_set",
            "required_shared_parameter_scope": ["sigma_cm1", "eta"],
            "eligible_model_families": ["pseudo_voigt"],
            "minimum_distinct_potentials": 3,
            "minimum_objective_rows": 3,
            "calibrated_truth_snr_range": [16.0, 34.0],
            "excluded_flags": ["edge", "possible_saturation", "irregular_grid"],
        }
    )


def _support_envelope_contract(
    protocol: JsonObject,
    manifest: GeneralSersCorpusManifest,
) -> GeneralSersSupportEnvelope:
    payload = _support_envelope_payload(protocol, manifest)
    return GeneralSersSupportEnvelope(
        schema_version="general-sers-support/v2",
        protocol_sha256=cast(str, payload["protocol_sha256"]),
        corpus_manifest_sha256=cast(str, payload["corpus_manifest_sha256"]),
        eligible_component_counts=(1,),
        eligible_baselines=("arpls",),
        eligible_noise_identities=("independent_first_difference_mad",),
        minimum_snr=12.0,
        minimum_samples_across_fwhm=9.0,
        minimum_edge_distance_fwhm=2.5,
        minimum_separation_larger_fwhm=1.5,
        maximum_spacing_ratio=1.05,
        required_assessment_status="eligible",
        required_uncertainty_kind="conditional_local",
        excluded_flags=("edge", "possible_saturation", "irregular_grid"),
        content_sha256=cast(str, payload["content_sha256"]),
        required_fit_strategy="global_voltage_set",
        required_shared_parameter_scope=("sigma_cm1", "eta"),
        eligible_model_families=("pseudo_voigt",),
        minimum_distinct_potentials=3,
        minimum_objective_rows=3,
        calibrated_truth_snr_range=(16.0, 34.0),
    )


def _publish_accepted_evidence(
    run_root: Path,
    package_root: Path = GENERAL_SERS_EVIDENCE_ROOT,
) -> None:
    names = (
        "calibration-protocol.json",
        "corpus-manifest.json",
        "support-envelope.json",
    )
    if package_root.exists():
        if any(
            (package_root / name).read_bytes() != (run_root / name).read_bytes()
            for name in names
        ):
            raise GeneralSersValidationError(
                "accepted_evidence_collision",
                "Accepted general SERS v2 evidence already exists with different bytes.",
            )
        validate_packaged_general_sers_evidence()
        return
    stage = package_root.with_name(f".{package_root.name}.staging-{os.getpid()}")
    if stage.exists():
        raise FileExistsError(f"Accepted-evidence staging path already exists: {stage}")
    stage.mkdir(parents=True)
    try:
        for name in names:
            with (stage / name).open("xb") as stream:
                stream.write((run_root / name).read_bytes())
        os.replace(stage, package_root)
    except BaseException:
        import shutil

        shutil.rmtree(stage, ignore_errors=True)
        raise


def _validate_repair(root: Path) -> JsonObject:
    manifest = _load_manifest(root / "corpus-manifest.json")
    for relative, expected in manifest.asset_sha256s:
        asset = root / "corpus" / relative
        if not asset.is_file() or sha256(asset.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Immutable corpus asset hash mismatch: {relative}")
    protocol = _read_self_hashed(root / "calibration-protocol.json")
    freeze = _read_self_hashed(root / "pre-analysis-freeze.json")
    support_freeze = _read_self_hashed(root / "support-freeze-receipt.json")
    results = _read_self_hashed(root / "development-calibration-results.json")
    summary = _read_self_hashed(root / "validation-summary.json")

    # Validate immutable artifact relationships before comparing them with the
    # current source tree. A recognized source transition may select a new run;
    # it must never route around corruption in a completed historical run.
    if (
        protocol["corpus_manifest_sha256"] != manifest.content_sha256
        or freeze["protocol_sha256"] != protocol["content_sha256"]
        or freeze["corpus_manifest_sha256"] != manifest.content_sha256
    ):
        raise ValueError("Protocol/corpus/pre-analysis-freeze identity mismatch.")
    if (
        support_freeze["pre_analysis_freeze_sha256"] != freeze["content_sha256"]
        or support_freeze["calibration_protocol_sha256"]
        != protocol["content_sha256"]
        or support_freeze["development_calibration_results_sha256"]
        != results["content_sha256"]
    ):
        raise ValueError("Support-freeze artifact identity mismatch.")
    if (
        summary["manifest_sha256"] != manifest.content_sha256
        or summary["protocol_sha256"] != protocol["content_sha256"]
        or summary["freeze_sha256"] != freeze["content_sha256"]
        or summary["results_sha256"] != results["content_sha256"]
        or summary["support_freeze_sha256"] != support_freeze["content_sha256"]
    ):
        raise ValueError("Validation summary artifact identity mismatch.")

    result_cases = cast(list[JsonObject], results["cases"])
    evaluated_cases = tuple(
        case for case in manifest.cases
        if case.stratum in ("development", "calibration")
    )
    frozen_configs = cast(JsonObject, freeze["runtime_config_identities"])
    if len(result_cases) != len(evaluated_cases):
        raise ValueError("Results do not cover every development/calibration case.")
    for case, row in zip(evaluated_cases, result_cases, strict=True):
        frozen_config = cast(JsonObject, frozen_configs[case.case_id])
        if row["config_identity"] != frozen_config:
            raise ValueError("Results/frozen runtime config identity mismatch.")
        prediction = _read_self_hashed(
            root / "predictions" / f"{row['case_id']}.json"
        )
        if prediction["content_sha256"] != row["prediction_sha256"]:
            raise ValueError("Prediction identity changed after serialization.")
        for cohort_case_id, expected_sha256 in cast(
            list[list[str]], row.get("cohort_prediction_sha256s", [])
        ):
            cohort_prediction = _read_self_hashed(
                root
                / "predictions"
                / "cohorts"
                / case.case_id
                / f"{cohort_case_id}.json"
            )
            if cohort_prediction["content_sha256"] != expected_sha256:
                raise ValueError("Cohort prediction identity changed after serialization.")

    candidate_path = root / "candidate-decision.json"
    holdout_path = root / "holdout-results.json"
    support_path = root / "support-envelope.json"
    if cast(bool, summary.get("holdout_opened", False)):
        candidate = _read_self_hashed(candidate_path)
        holdout = _read_self_hashed(holdout_path)
        if (
            candidate["support_freeze_sha256"] != support_freeze["content_sha256"]
            or holdout["support_freeze_sha256"] != support_freeze["content_sha256"]
            or summary.get("candidate_decision_sha256") != candidate["content_sha256"]
            or summary.get("holdout_results_sha256") != holdout["content_sha256"]
        ):
            raise ValueError("Candidate/holdout/freeze/summary identity mismatch.")
        for row in cast(list[JsonObject], holdout["cases"]):
            case_id = cast(str, row["case_id"])
            if row["config_identity"] != frozen_configs[case_id]:
                raise ValueError("Holdout/frozen runtime config identity mismatch.")
            prediction = _read_self_hashed(
                root / "predictions" / f"{case_id}.json"
            )
            if prediction["content_sha256"] != row["prediction_sha256"]:
                raise ValueError("Holdout prediction identity mismatch.")
        if summary["status"] == "passed":
            envelope = load_general_sers_support_envelope(support_path)
            if summary.get("support_envelope_sha256") != envelope.content_sha256:
                raise ValueError("Accepted support envelope/summary identity mismatch.")
        elif support_path.exists() or summary.get("support_envelope_sha256") is not None:
            raise ValueError("Failed holdout cannot expose a support envelope.")
    elif candidate_path.exists() or holdout_path.exists() or support_path.exists():
        raise ValueError("Sealed candidate/holdout artifacts appeared before their gate.")
    elif any(
        summary.get(field) is not None
        for field in (
            "candidate_decision_sha256",
            "holdout_results_sha256",
            "support_envelope_sha256",
        )
    ):
        raise ValueError("Sealed summary contains candidate/holdout identities.")

    generator_path = Path(
        cast(str, __import__("sers_core.general_sers_corpus", fromlist=["x"]).__file__)
    )
    generator_changed = (
        sha256(generator_path.read_bytes()).hexdigest() != freeze["generator_sha256"]
    )
    representative_case = next(
        case for case in manifest.cases
        if case.case_id == "calibration-estimator-control"
    )
    representative_config = _runtime_config(
        root / "corpus" / Path(representative_case.record_ids[0]).parent.parent
    )
    current_estimator_identity = general_sers_estimator_identity(
        representative_config
    )
    frozen_sources = cast(JsonObject, freeze["source_identities"])
    current_sources = dict(
        cast(JsonObject, current_estimator_identity["source_identities"])
    )
    current_sources[__name__] = sha256(Path(__file__).read_bytes()).hexdigest()
    owned_support_name = "sers_core.general_sers_support"
    owned_support_changed = (
        frozen_sources.get(owned_support_name) != current_sources.get(owned_support_name)
    )
    shared_numerical_changes = {
        name
        for name in set(frozen_sources).intersection(current_sources)
        if name not in (__name__, owned_support_name)
        and frozen_sources[name] != current_sources[name]
    }
    if shared_numerical_changes:
        raise GeneralSersValidationError(
            "source_identity_mismatch",
            "Frozen production numerical/scorer identity changed: "
            + ", ".join(sorted(shared_numerical_changes)),
        )
    validation_changed = frozen_sources.get(__name__) != current_sources[__name__]
    source_schema_extended = set(current_sources) != set(frozen_sources)
    if (
        generator_changed
        or validation_changed
        or source_schema_extended
        or owned_support_changed
    ):
        raise GeneralSersValidationError(
            "source_version_transition",
            "Recognized generator/validation source version transition.",
        )
    if protocol.get("estimator_identity") != current_estimator_identity:
        raise GeneralSersValidationError(
            "estimator_identity_mismatch",
            "Protocol estimator identity differs from the current behavioral estimator.",
        )
    for case, row in zip(evaluated_cases, result_cases, strict=True):
        frozen_config = cast(JsonObject, frozen_configs[case.case_id])
        current_config = _config_identity(
            _runtime_config(root / "corpus" / Path(case.record_ids[0]).parent.parent)
        )
        if frozen_config != current_config:
            raise ValueError("Frozen runtime config identity mismatch.")
    if cast(bool, summary.get("holdout_opened", False)):
        holdout = _read_self_hashed(holdout_path)
        for row in cast(list[JsonObject], holdout["cases"]):
            case_id = cast(str, row["case_id"])
            frozen_config = cast(JsonObject, frozen_configs[case_id])
            current_config = _config_identity(
                _runtime_config(root / "corpus" / Path(
                    next(
                        case.record_ids[0]
                        for case in manifest.cases
                        if case.case_id == case_id
                    )
                ).parent.parent)
            )
            if frozen_config != current_config:
                raise ValueError("Holdout runtime config identity mismatch.")
    return summary


def _tree_sha256(root: Path) -> str:
    entries = [
        (path.relative_to(root).as_posix(), sha256(path.read_bytes()).hexdigest())
        for path in root.rglob("*")
        if path.is_file()
    ]
    return sha256(
        json.dumps(sorted(entries), separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _select_repair_root(output_root: Path) -> Path:
    version = 2
    while True:
        candidate = output_root / f"v{version}"
        if not (candidate / "validation-summary.json").exists():
            if candidate.exists() and any(candidate.iterdir()):
                version += 1
                continue
            return candidate
        try:
            _validate_repair(candidate)
        except GeneralSersValidationError as exc:
            if exc.reason != "source_version_transition":
                raise
            version += 1
            continue
        return candidate


def run_general_sers_validation(output: str | Path) -> JsonObject:
    """Run the next immutable experiment in protocol-declared decision order."""
    output_root = Path(output)
    repair_root = _select_repair_root(output_root)
    if (repair_root / "validation-summary.json").exists():
        return _validate_repair(repair_root)
    if repair_root.exists() and any(repair_root.iterdir()):
        raise FileExistsError("Partial validation evidence is immutable and cannot be regenerated.")
    repair_root.mkdir(parents=True, exist_ok=True)
    corpus_root = repair_root / "corpus"
    manifest = generate_general_sers_corpus(corpus_root)
    with (repair_root / "corpus-manifest.json").open("xb") as stream:
        stream.write((corpus_root / "corpus-manifest.json").read_bytes())
    representative_case = next(
        case for case in manifest.cases
        if case.case_id == "calibration-estimator-control"
    )
    representative_config = _runtime_config(
        corpus_root / Path(representative_case.record_ids[0]).parent.parent
    )
    estimator_identity = general_sers_estimator_identity(representative_config)
    protocol = _calibration_protocol(manifest, estimator_identity)
    with (repair_root / "calibration-protocol.json").open("xb") as stream:
        stream.write(_canonical_bytes(protocol) + b"\n")
    provisional_envelope = _support_envelope_contract(protocol, manifest)
    evaluated_cases = tuple(
        case for case in manifest.cases
        if case.stratum in ("development", "calibration")
    )
    config_identities: JsonObject = {
        case.case_id: _config_identity(
            _runtime_config(corpus_root / Path(case.record_ids[0]).parent.parent)
        )
        for case in manifest.cases
    }
    source_identities = dict(
        cast(JsonObject, estimator_identity["source_identities"])
    )
    source_identities[__name__] = sha256(Path(__file__).read_bytes()).hexdigest()
    freeze = _write_new(
        repair_root / "pre-analysis-freeze.json",
        {
            "schema_version": _REPAIR_SCHEMA,
            "audit_root": repair_root.name,
            "superseded_audit_roots": {
                path.name: _tree_sha256(path)
                for path in sorted(output_root.glob("v[0-9]*"))
                if path.is_dir() and path != repair_root
            },
            "generator_sha256": manifest.generator_sha256,
            "corpus_manifest_sha256": manifest.content_sha256,
            "protocol_sha256": protocol["content_sha256"],
            "source_identities": source_identities,
            "runtime_config_identities": config_identities,
            "selection_rule": protocol["selection_rule"],
            "selected_candidate_count_policy": protocol["selected_count_policy"],
            "evaluation_scope": ["development", "calibration"],
            "candidate_holdout_status": "sealed",
        },
    )
    case_results = [
        _run_case(
            corpus_root, case, repair_root / "predictions",
            cast(str, protocol["content_sha256"]),
            provisional_envelope,
        )
        for case in evaluated_cases
    ]
    for case, result in zip(evaluated_cases, case_results, strict=True):
        if result["config_identity"] != config_identities[case.case_id]:
            raise ValueError("Executed runtime config differs from pre-analysis freeze.")
    results = _write_new(
        repair_root / "development-calibration-results.json",
        {
            "schema_version": _REPAIR_SCHEMA,
            "cases": case_results,
            "case_count": len(case_results),
            "record_count": sum(cast(int, row["record_count"]) for row in case_results),
            "truth_component_denominator": sum(
                cast(int, row["truth_component_denominator"]) for row in case_results
            ),
            "prediction_component_denominator": sum(
                cast(int, row["prediction_component_denominator"]) for row in case_results
            ),
        },
    )
    integrity_errors: list[str] = []
    for case, row in zip(evaluated_cases, case_results, strict=True):
        if cast(int, row["record_count"]) != len(case.record_ids):
            integrity_errors.append(f"{case.case_id}:record_denominator_mismatch")
        if cast(int, row["operational_outcome_count"]) != len(case.record_ids):
            integrity_errors.append(f"{case.case_id}:operational_outcome_mismatch")
        if (
            cast(int, row["matched_component_count"])
            + cast(int, row["missed_component_count"])
            != cast(int, row["truth_component_denominator"])
        ):
            integrity_errors.append(f"{case.case_id}:truth_accounting_mismatch")
        if (
            cast(int, row["matched_component_count"])
            + cast(int, row["extra_claim_count"])
            != cast(int, row["prediction_component_denominator"])
        ):
            integrity_errors.append(f"{case.case_id}:prediction_accounting_mismatch")
        if case.stratum == "calibration" and (
            len(case.record_ids) != 180 or len(case.cohort_ids) != 60
        ):
            integrity_errors.append(f"{case.case_id}:confirmatory_size_mismatch")
        if case.stratum == "calibration" and row.get("production_chain_count") != 60:
            integrity_errors.append(f"{case.case_id}:production_chain_count_mismatch")
        if case.stratum == "calibration" and len(
            cast(list[str], row.get("primary_record_ids", []))
        ) != 60:
            integrity_errors.append(f"{case.case_id}:primary_view_size_mismatch")
        if case.stratum == "calibration" and row["operational_error"] is not None:
            integrity_errors.append(f"{case.case_id}:runtime_interface_error")
        if (
            case.case_id in {
                "calibration-estimator-control",
                "calibration-realistic-core",
            }
            and cast(list[str], row.get("matrix_integrity_errors", []))
        ):
            integrity_errors.append(f"{case.case_id}:matrix_context_mismatch")
        if (
            case.case_id in {
                "calibration-estimator-control",
                "calibration-realistic-core",
            }
            and row.get("shared_fwhm_slot_equality") is not True
        ):
            integrity_errors.append(f"{case.case_id}:shared_fwhm_slot_mismatch")
    by_id = {cast(str, row["case_id"]): row for row in case_results}
    control = by_id["calibration-estimator-control"]
    realistic = by_id["calibration-realistic-core"]
    flat_null = by_id["calibration-flat-null"]
    control_point = _metric_pass(control, "strong_recovery_lower_min")
    control_intervals = all(
        _metric_pass(control, metric)
        for metric in (
            "coverage_lower_min", "nominal_coverage_contained",
            "informative_interval_fraction_min",
        )
    )
    realistic_point = _metric_pass(realistic, "strong_recovery_lower_min")
    realistic_intervals = all(
        _metric_pass(realistic, metric)
        for metric in (
            "coverage_lower_min", "nominal_coverage_contained",
            "informative_interval_fraction_min",
        )
    )
    null_pass = _supported_extra_count(flat_null) == 0
    unsupported_pass = _unsupported_controls_pass(case_results)
    if integrity_errors:
        decision = "implementation_invalid"
    elif not unsupported_pass:
        decision = "unsupported_control_failure"
    elif (
        cast(int, control.get("withheld_before_truth_count", 0)) > 5
        or cast(int, realistic.get("withheld_before_truth_count", 0)) > 5
    ):
        decision = "support_policy_attainability_failure"
    elif not control_point:
        decision = "production_point_failure"
    elif not control_intervals:
        decision = "conditional_interval_failure"
    elif not realistic_point:
        decision = "model_misspecification_or_support_limit"
    elif not realistic_intervals:
        decision = "conditional_interval_failure"
    elif not null_pass:
        decision = "false_supported_null"
    else:
        decision = "calibration_passed"
    support_freeze = _write_new(
        repair_root / "support-freeze-receipt.json",
        {
            "schema_version": _REPAIR_SCHEMA,
            "pre_analysis_freeze_sha256": freeze["content_sha256"],
            "calibration_protocol_sha256": protocol["content_sha256"],
            "development_calibration_results_sha256": results["content_sha256"],
            "calibration_decision": decision,
            "integrity_errors": integrity_errors,
            "unsupported_controls_passed": unsupported_pass,
            "eligible_tier": "realistic_core" if decision == "calibration_passed" else None,
            "candidate_policy": "no_change_unless_single_factor_challenger_authorized",
        },
    )
    candidate_status = "not_opened_calibration_block"
    candidate_decision: JsonObject | None = None
    holdout_results: JsonObject | None = None
    support_envelope: JsonObject | None = None
    if decision == "calibration_passed":
        candidate_status = "no_change"
        candidate_decision = _write_new(
            repair_root / "candidate-decision.json",
            {
                "schema_version": _REPAIR_SCHEMA,
                "decision": "no_change",
                "reason": "No challenger was required by passing calibration gates.",
                "candidate_fit_count": 0,
                "support_freeze_sha256": support_freeze["content_sha256"],
            },
        )
        holdout_cases = tuple(
            case for case in manifest.cases if case.stratum == "holdout"
        )
        holdout_rows = [
            _run_case(
                corpus_root, case, repair_root / "predictions",
                cast(str, protocol["content_sha256"]),
                provisional_envelope,
            )
            for case in holdout_cases
        ]
        holdout_results = _write_new(
            repair_root / "holdout-results.json",
            {
                "schema_version": _REPAIR_SCHEMA,
                "opened_once": True,
                "support_freeze_sha256": support_freeze["content_sha256"],
                "cases": holdout_rows,
            },
        )
        holdout_by_id = {
            cast(str, row["case_id"]): row for row in holdout_rows
        }
        holdout_null = holdout_by_id["holdout-flat-null"]
        holdout_pass = (
            all(
                _metric_pass(holdout_by_id[case_id], metric_id)
                for case_id, metric_ids in REQUIRED_HOLDOUT_METRICS.items()
                for metric_id in metric_ids
            )
            and _supported_extra_count(holdout_null) == 0
        )
        decision = "passed" if holdout_pass else "holdout_failed"
        if holdout_pass:
            support_envelope = _support_envelope_payload(protocol, manifest)
            with (repair_root / "support-envelope.json").open("xb") as stream:
                stream.write(_canonical_bytes(support_envelope) + b"\n")
    final_fit_count = sum(
        cast(int, row["final_fit_count"]) for row in case_results
    )
    if holdout_results is not None:
        final_fit_count += sum(
            cast(int, row["final_fit_count"])
            for row in cast(list[JsonObject], holdout_results["cases"])
        )
    summary = _write_new(
        repair_root / "validation-summary.json",
        {
            "schema_version": _REPAIR_SCHEMA,
            "audit_root": repair_root.name,
            "status": decision,
            "development_calibration_case_count": len(case_results),
            "development_calibration_record_count": sum(
                cast(int, row["record_count"]) for row in case_results
            ),
            "final_fit_count": final_fit_count,
            "truth_component_denominator": results["truth_component_denominator"],
            "prediction_component_denominator": results["prediction_component_denominator"],
            "manifest_sha256": manifest.content_sha256,
            "protocol_sha256": protocol["content_sha256"],
            "freeze_sha256": freeze["content_sha256"],
            "results_sha256": results["content_sha256"],
            "support_freeze_sha256": support_freeze["content_sha256"],
            "candidate_status": candidate_status,
            "candidate_decision_sha256": (
                None if candidate_decision is None else candidate_decision["content_sha256"]
            ),
            "holdout_opened": holdout_results is not None,
            "holdout_results_sha256": (
                None if holdout_results is None else holdout_results["content_sha256"]
            ),
            "support_envelope_sha256": (
                None if support_envelope is None else support_envelope["content_sha256"]
            ),
        },
    )
    _validate_repair(repair_root)
    if decision == "passed":
        _publish_accepted_evidence(repair_root)
    return summary


def validate_packaged_general_sers_evidence() -> GeneralSersSupportEnvelope:
    """Validate package evidence only when a runtime consumer requests it."""
    return load_general_sers_support_envelope(GENERAL_SERS_SUPPORT_ENVELOPE_PATH)
