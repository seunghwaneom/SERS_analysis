"""Project exact staged Final fits into evidence-complete publication results.

The adapter performs no numerical fitting. It revalidates source and frozen
support bytes, projects quantities from the supplied Final ``FitResult``
objects, and retains every source, region, failure, and assessed alternative.
"""
from __future__ import annotations

from dataclasses import fields, is_dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
from typing import Mapping, cast

import numpy as np

from .config import AnalysisConfig, acquisition_profile_sha256
from .general_sers_corpus_types import GeneralSersSupportEnvelope
from .general_sers_publication_types import (
    EvidenceArtifactRole,
    GeneralSersPublicationError,
    GeneralSersPublicationErrorReason,
    GeneralSersPublicationEvidence,
    PublicationEvidenceArtifact,
)
from .general_sers_source import PublicationSourceSnapshot, source_file_sha256
from .general_sers_support import (
    build_general_sers_support_observation,
    evaluate_general_sers_support,
    general_sers_estimator_identity,
)
from .nir_publication_identity import acquisition_identity, cohort_id
from .nir_publication_quantities import publication_quantities
from .nir_publication_quantity_types import PublicationQuantityError
from .nir_publication_result import (
    OperationalValidity,
    PublicationComponentResult,
    PublicationFitVariant,
    PublicationQuantificationResult,
    PublicationRecordFailure,
    PublicationRecordRegionResult,
    PublicationValidity,
)
from .scenarios import analysis_plan_to_dict
from .types import (
    AnalysisResult,
    CandidateSet,
    FitResult,
    ModelAssessment,
    ModelChoice,
    RegionAnalysisResult,
    canonical_json_bytes,
)

_PROTOCOL_FILENAME = "calibration-protocol.json"
_CORPUS_FILENAME = "corpus-manifest.json"


def _error(
    reason: GeneralSersPublicationErrorReason, detail: str
) -> GeneralSersPublicationError:
    return GeneralSersPublicationError(reason, detail)


def _normalized_path(path: str | Path) -> str:
    return os.path.normcase(os.path.abspath(os.fspath(path)))


def _json_projection(value: object) -> object:
    """Return a closed JSON projection without repr-based shortcuts."""
    if is_dataclass(value) and not isinstance(value, type):
        return {
            field.name: _json_projection(getattr(value, field.name))
            for field in fields(value)
        }
    if isinstance(value, Mapping):
        return {str(key): _json_projection(item) for key, item in value.items()}
    if isinstance(value, np.ndarray):
        return _json_projection(value.tolist())
    if isinstance(value, np.generic):
        return _json_projection(value.item())
    if isinstance(value, (tuple, list)):
        if type(value).__name__ == "_FrozenJsonObject" or (
            bool(value)
            and all(
                isinstance(item, tuple)
                and len(item) == 2
                and isinstance(item[0], str)
                for item in value
            )
        ):
            return {item[0]: _json_projection(item[1]) for item in value}
        return [_json_projection(item) for item in value]
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    raise TypeError(f"Unsupported publication JSON value: {type(value).__name__}.")


def _artifact(
    artifact_id: str,
    role: EvidenceArtifactRole,
    package_path: str,
    *,
    content: bytes | None = None,
    source_path: Path | None = None,
    digest: str | None = None,
    media_type: str = "application/json",
) -> PublicationEvidenceArtifact:
    actual_digest = digest if digest is not None else sha256(content or b"").hexdigest()
    return PublicationEvidenceArtifact(
        artifact_id, role, package_path, actual_digest, media_type, source_path, content
    )


def _read_bytes(path: Path, role: str) -> bytes:
    try:
        return path.read_bytes()
    except OSError as exc:
        raise _error(
            "artifact_unreadable",
            f"Required {role} artifact is unreadable: {path}: {exc}",
        ) from exc


def _reject_duplicate_json_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _self_hashed_json(path: Path, data: bytes, role: str) -> dict[str, object]:
    try:
        value = json.loads(data, object_pairs_hook=_reject_duplicate_json_keys)
        if not isinstance(value, dict):
            raise ValueError("top-level value is not an object")
        body = {key: item for key, item in value.items() if key != "content_sha256"}
        expected = sha256(canonical_json_bytes(body)).hexdigest()
        if value.get("content_sha256") != expected:
            raise ValueError("self-hash mismatch")
    except (UnicodeDecodeError, json.JSONDecodeError, TypeError, ValueError) as exc:
        raise _error(
            "support_protocol_mismatch",
            f"Invalid immutable {role} artifact {path}: {exc}",
        ) from exc
    return value


def _load_support_artifacts(
    envelope_path: Path, protocol_path: Path, corpus_path: Path
) -> tuple[
    GeneralSersSupportEnvelope,
    dict[str, object],
    dict[str, object],
    bytes,
    bytes,
    bytes,
]:
    if (
        protocol_path.resolve() != envelope_path.with_name(_PROTOCOL_FILENAME).resolve()
        or corpus_path.resolve() != envelope_path.with_name(_CORPUS_FILENAME).resolve()
    ):
        raise _error(
            "support_protocol_mismatch",
            "Supplied support protocol and corpus paths must be the envelope loader siblings.",
        )
    envelope_bytes = _read_bytes(envelope_path, "support envelope")
    protocol_bytes = _read_bytes(protocol_path, "support protocol")
    corpus_bytes = _read_bytes(corpus_path, "corpus manifest")
    envelope_json = _self_hashed_json(envelope_path, envelope_bytes, "support envelope")
    protocol_json = _self_hashed_json(protocol_path, protocol_bytes, "support protocol")
    corpus_json = _self_hashed_json(corpus_path, corpus_bytes, "corpus manifest")
    scope_fields: dict[str, tuple[str, ...]] = {}
    for name in ("required_shared_parameter_scope", "eligible_model_families"):
        values = envelope_json.get(name, [])
        if not isinstance(values, list):
            raise _error("support_protocol_mismatch", f"{name} must be a JSON array.")
        labels: list[str] = []
        for value in values:
            if not isinstance(value, str):
                raise _error(
                    "support_protocol_mismatch", f"{name} must contain strings.",
                )
            labels.append(value)
        scope_fields[name] = tuple(labels)
    matrix_minima: dict[str, int] = {}
    for name in ("minimum_distinct_potentials", "minimum_objective_rows"):
        value = envelope_json.get(name, 0)
        if type(value) is not int:
            raise _error("support_protocol_mismatch", f"{name} must be a JSON integer.")
        matrix_minima[name] = value
    try:
        if envelope_json.get("schema_version") not in (
            "general-sers-support/v1", "general-sers-support/v2",
        ):
            raise ValueError("unsupported support-envelope schema")
        if (
            envelope_json.get("required_assessment_status") != "eligible"
            or envelope_json.get("required_uncertainty_kind") != "conditional_local"
        ):
            raise ValueError("unsupported support-envelope policy literals")
        envelope = GeneralSersSupportEnvelope(
            schema_version=(
                "general-sers-support/v2"
                if envelope_json["schema_version"] == "general-sers-support/v2"
                else "general-sers-support/v1"
            ),
            protocol_sha256=cast(str, envelope_json["protocol_sha256"]),
            corpus_manifest_sha256=cast(str, envelope_json["corpus_manifest_sha256"]),
            eligible_component_counts=tuple(
                cast(list[int], envelope_json["eligible_component_counts"])
            ),
            eligible_baselines=tuple(
                cast(list[str], envelope_json["eligible_baselines"])
            ),
            eligible_noise_identities=tuple(
                cast(list[str], envelope_json["eligible_noise_identities"])
            ),
            minimum_snr=cast(float, envelope_json["minimum_snr"]),
            minimum_samples_across_fwhm=cast(
                float, envelope_json["minimum_samples_across_fwhm"]
            ),
            minimum_edge_distance_fwhm=cast(
                float, envelope_json["minimum_edge_distance_fwhm"]
            ),
            minimum_separation_larger_fwhm=cast(
                float, envelope_json["minimum_separation_larger_fwhm"]
            ),
            maximum_spacing_ratio=cast(float, envelope_json["maximum_spacing_ratio"]),
            required_assessment_status="eligible",
            required_uncertainty_kind="conditional_local",
            excluded_flags=tuple(cast(list[str], envelope_json["excluded_flags"])),
            content_sha256=cast(str, envelope_json["content_sha256"]),
            required_fit_strategy=envelope_json.get("required_fit_strategy"),
            required_shared_parameter_scope=scope_fields["required_shared_parameter_scope"],
            eligible_model_families=scope_fields["eligible_model_families"],
            minimum_distinct_potentials=matrix_minima["minimum_distinct_potentials"],
            minimum_objective_rows=matrix_minima["minimum_objective_rows"],
            calibrated_truth_snr_range=(
                tuple(envelope_json["calibrated_truth_snr_range"])
                if envelope_json.get("calibrated_truth_snr_range") is not None
                else None
            ),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise _error(
            "support_protocol_mismatch",
            f"Support envelope and sibling evidence are inconsistent: {exc}",
        ) from exc
    protocol_digest = protocol_json.get("content_sha256")
    corpus_digest = corpus_json.get("content_sha256")
    if (
        getattr(envelope, "protocol_sha256", None) != protocol_digest
        or getattr(envelope, "corpus_manifest_sha256", None) != corpus_digest
        or protocol_json.get("corpus_manifest_sha256") != corpus_digest
        or envelope_json.get("protocol_sha256") != protocol_digest
        or envelope_json.get("corpus_manifest_sha256") != corpus_digest
    ):
        raise _error(
            "support_protocol_mismatch",
            "Support envelope, protocol, and corpus content digests do not agree.",
        )
    estimator_identity = protocol_json.get("estimator_identity")
    if not isinstance(estimator_identity, dict):
        raise _error(
            "support_protocol_mismatch",
            "Support protocol does not contain a complete estimator_identity object.",
        )
    estimator_body = {
        key: value
        for key, value in estimator_identity.items()
        if key != "content_sha256"
    }
    estimator_digest = sha256(canonical_json_bytes(estimator_body)).hexdigest()
    if estimator_identity.get("content_sha256") != estimator_digest:
        raise _error(
            "support_protocol_mismatch",
            "Support protocol estimator_identity self-hash does not match its content.",
        )
    return (
        envelope, protocol_json, corpus_json,
        envelope_bytes, protocol_bytes, corpus_bytes,
    )


def _identity_difference_paths(expected: object, actual: object, path: str = "") -> list[str]:
    if isinstance(expected, Mapping) and isinstance(actual, Mapping):
        differences: list[str] = []
        for key in sorted(set(expected) | set(actual)):
            child = f"{path}.{key}" if path else str(key)
            if key not in expected or key not in actual:
                differences.append(child)
            else:
                differences.extend(_identity_difference_paths(expected[key], actual[key], child))
        return differences
    return [] if expected == actual else [path]


def _estimator_mismatch_reasons(
    protocol: Mapping[str, object], config: AnalysisConfig
) -> tuple[str, ...]:
    expected = cast(Mapping[str, object], protocol["estimator_identity"])
    # Protocol JSON has arrays while the in-memory identity may contain tuples.
    # Compare canonical JSON values, not Python container implementation details.
    actual = cast(
        Mapping[str, object],
        json.loads(canonical_json_bytes(general_sers_estimator_identity(config))),
    )
    return tuple(
        f"estimator_identity_mismatch:{path}"
        for path in _identity_difference_paths(expected, actual)
    )


def _selection_reasons(
    protocol: Mapping[str, object],
    region_origin: str,
    decision_origin: str,
    decision_choice: ModelChoice,
    recommendation_choice: ModelChoice | None,
) -> tuple[str, ...]:
    estimator = cast(Mapping[str, object], protocol["estimator_identity"])
    policy = estimator.get("selection_policy")
    if not isinstance(policy, Mapping):
        return ("estimator_identity_mismatch:selection_policy",)
    reasons: list[str] = []
    region_origins = policy.get("accepted_region_origins")
    if not isinstance(region_origins, list) or region_origin not in region_origins:
        reasons.append("region_origin_outside_frozen_selection_rule")
    decision_origins = policy.get("accepted_decision_origins")
    if not isinstance(decision_origins, list) or decision_origin not in decision_origins:
        reasons.append("decision_origin_outside_frozen_selection_policy")
    if policy.get("required_choice") != "recommendation":
        reasons.append("estimator_identity_mismatch:selection_policy.required_choice")
    elif decision_choice != recommendation_choice:
        reasons.append("selected_choice_differs_from_frozen_recommendation")
    return tuple(reasons)


def _validate_result_boundary(
    result: AnalysisResult, config: AnalysisConfig, snapshot: PublicationSourceSnapshot
) -> None:
    if result.plan is None:
        if result.voltage_independent_finalized or result.voltage_independent_results:
            detail = (
                "Analysis has voltage_independent_finalized/voltage_independent_results but no "
                "resolved plan; native BandModelFit evidence cannot be relabeled as publication "
                "FitResult evidence."
            )
        else:
            detail = "Analysis has no resolved Final plan."
        raise _error("unresolved_analysis", detail)
    plan = result.plan
    plan_profile = cast(dict[str, object], _json_projection(plan.acquisition_profile))
    config_profile = cast(dict[str, object], _json_projection(config.acquisition_profile))
    plan_profile.pop("profile_id", None)
    config_profile.pop("profile_id", None)
    if (
        plan_profile != config_profile
        or acquisition_profile_sha256(config.acquisition_profile)
        != config.acquisition_profile_sha256
    ):
        raise _error(
            "fit_plan_mismatch",
            "Resolved plan acquisition profile behavior does not match the supplied analysis config.",
        )
    actual_provenance = cast(dict[str, object], _json_projection(plan.preprocessing_provenance))
    for label in (
        "profile_id",
        "profile_sha256",
        "profile_source_kind",
        "profile_base_id",
    ):
        actual_provenance.pop(label, None)
    expected_identity = cast(
        Mapping[str, object], general_sers_estimator_identity(config)
    )
    expected_provenance = expected_identity.get("preprocessing")
    if not isinstance(expected_provenance, Mapping):
        raise _error(
            "fit_plan_mismatch",
            "Runtime estimator identity has no preprocessing projection.",
        )
    actual_config_provenance = {
        key: actual_provenance.get(key) for key in expected_provenance
    }
    if actual_config_provenance != expected_provenance:
        differences = _identity_difference_paths(
            expected_provenance, actual_config_provenance
        )
        detail = ", ".join(differences) if differences else "unknown field"
        raise _error(
            "fit_plan_mismatch",
            f"Resolved Final plan preprocessing provenance does not match the supplied config: {detail}.",
        )
    admission_paths = tuple(
        _normalized_path(entry.filepath) for entry in snapshot.admission.loaded
    )
    raw_paths = tuple(_normalized_path(record.filepath) for record in result.raw_records)
    candidate_paths = tuple(_normalized_path(path) for path in plan.candidates.record_ids)
    if len(set(admission_paths)) != len(admission_paths) or len(set(raw_paths)) != len(raw_paths):
        raise _error(
            "source_membership_mismatch",
            "Loaded admission and Final raw records require unique normalized filepath identities.",
        )
    if set(admission_paths) != set(raw_paths):
        raise _error(
            "source_membership_mismatch",
            "Loaded admission paths do not match the Final raw-record filepath identities.",
        )
    if len(set(candidate_paths)) != len(candidate_paths) or set(candidate_paths) != set(raw_paths):
        raise _error(
            "fit_plan_mismatch",
            "Resolved plan candidate record identities do not match Final raw records.",
        )
    if tuple(item.region for item in result.region_results) != result.plan.selected_regions:
        raise _error(
            "fit_plan_mismatch",
            "Final region results do not preserve the exact selected regions.",
        )
    for region_result in result.region_results:
        choices = tuple(item.choice for item in region_result.recommendation.assessments)
        if region_result.final_decision.choice not in choices:
            raise _error(
                "fit_plan_mismatch",
                f"Region {region_result.region.region_id!r} Final choice has no assessment.",
            )
        fit_paths = tuple(_normalized_path(fit.filepath) for fit in region_result.fits)
        if len(set(fit_paths)) != len(fit_paths) or set(fit_paths) != set(raw_paths):
            raise _error(
                "fit_plan_mismatch",
                f"Region {region_result.region.region_id!r} Final fit filepath identities do not match raw records.",
            )
        for fit in region_result.fits:
            if (
                fit.region_id != region_result.region.region_id
                or fit.region_bounds_cm1 != region_result.region.bounds_cm1
            ):
                raise _error(
                    "fit_plan_mismatch",
                    f"Final fit {fit.filepath!r} does not match its exact selected region.",
                )


def _source_evidence(
    snapshot: PublicationSourceSnapshot, source_root: Path
) -> tuple[bytes, tuple[PublicationEvidenceArtifact, ...], tuple[PublicationRecordFailure, ...]]:
    loaded = {
        _normalized_path(entry.filepath): entry for entry in snapshot.admission.loaded
    }
    skipped = {
        _normalized_path(entry.filepath): entry for entry in snapshot.admission.skipped
    }
    discovered_ids = tuple(
        _normalized_path(filepath) for filepath in snapshot.admission.discovered
    )
    if len(set(discovered_ids)) != len(discovered_ids):
        raise _error(
            "duplicate_evidence_identity",
            "Discovered sources contain duplicate normalized filepath identities.",
        )
    digests = {
        _normalized_path(filepath): digest
        for filepath, digest in snapshot.source_sha256s
    }
    if len(digests) != len(snapshot.source_sha256s):
        raise _error(
            "duplicate_evidence_identity",
            "Admission snapshot contains duplicate normalized filepath identities.",
        )
    rows: list[dict[str, object]] = []
    artifacts: list[PublicationEvidenceArtifact] = []
    failures: list[PublicationRecordFailure] = []
    package_paths: set[str] = set()
    for filepath in sorted(snapshot.admission.discovered, key=_normalized_path):
        path = Path(filepath)
        path_identity = _normalized_path(filepath)
        try:
            relative = path.resolve().relative_to(source_root.resolve()).as_posix()
        except ValueError as exc:
            raise _error(
                "source_membership_mismatch",
                f"Discovered source is outside source_root: {filepath}",
            ) from exc
        state = "loaded" if path_identity in loaded else "skipped"
        reason = None if state == "loaded" else skipped[path_identity].reason
        recorded_digest = digests.get(path_identity)
        if recorded_digest is None:
            if state == "loaded":
                raise _error(
                    "artifact_unreadable",
                    f"No accepted admission-time digest is available for admitted source input: {filepath}",
                )
            rows.append({
                "archive_relative_path": relative,
                "sha256": None,
                "admission_state": state,
                "reason": reason,
            })
            failures.append(PublicationRecordFailure(
                relative,
                relative,
                "source_admission_failed",
                (
                    reason or "source_admission_failed_without_reason",
                    "source_digest_unavailable_at_admission",
                ),
            ))
            continue
        try:
            current_digest = source_file_sha256(path)
        except OSError as exc:
            raise _error(
                "artifact_unreadable",
                f"Source input became unreadable after admission: {filepath}: {exc}",
            ) from exc
        if current_digest != recorded_digest:
            raise _error(
                "artifact_digest_mismatch",
                f"Source input changed after admission: {filepath}",
            )
        rows.append({
            "archive_relative_path": relative,
            "sha256": recorded_digest,
            "admission_state": state,
            "reason": reason,
        })
        package_path = f"evidence/source-input/{relative}"
        if package_path.casefold() in package_paths:
            raise _error(
                "duplicate_evidence_identity",
                f"Source package path collides case-insensitively: {package_path}",
            )
        package_paths.add(package_path.casefold())
        artifacts.append(_artifact(
            f"source-input:{relative}", "source_input", package_path,
            source_path=path, digest=recorded_digest, media_type="application/octet-stream",
        ))
        if state == "skipped":
            failures.append(PublicationRecordFailure(
                relative, relative, "source_admission_failed",
                (reason or "source_admission_failed_without_reason",),
            ))
    manifest = {"schema_version": "general-sers-source-manifest/v1", "sources": rows}
    return canonical_json_bytes(manifest), tuple(artifacts), tuple(failures)


def _configuration_digest(
    plan_digest: str,
    config_digest: str,
    decision: object,
    fit: FitResult | None,
    choice: ModelChoice,
) -> str:
    fit_provenance: object = None
    if fit is not None:
        fit_provenance = {
            "region_bounds_cm1": list(fit.region_bounds_cm1),
            "model_family": fit.model_family,
            "parameter_order": list(fit.parameter_order),
            "background_method": fit.background_method,
            "background_score": fit.background_score,
            "baseline_provenance": _json_projection(fit.baseline_provenance),
            "likelihood": fit.likelihood,
            "fit_strategy": fit.fit_strategy,
            "global_fit_id": fit.global_fit_id,
            "global_shared_parameters": _json_projection(fit.global_shared_parameters),
        }
    return sha256(canonical_json_bytes({
        "analysis_plan_sha256": plan_digest,
        "analysis_config_sha256": config_digest,
        "decision": _json_projection(decision),
        "choice": _json_projection(choice),
        "fit_provenance": fit_provenance,
    })).hexdigest()


def _chosen_assessment(
    assessments: tuple[ModelAssessment, ...], choice: ModelChoice
) -> ModelAssessment:
    matches = tuple(item for item in assessments if item.choice == choice)
    if len(matches) != 1:
        raise _error(
            "fit_plan_mismatch",
            f"Final choice {choice!r} requires exactly one matching assessment.",
        )
    return matches[0]


def _selected_variant(
    fit: FitResult,
    region_result: RegionAnalysisResult,
    candidates: CandidateSet,
    config: AnalysisConfig,
    envelope: GeneralSersSupportEnvelope,
    global_reasons: tuple[str, ...],
    plan_digest: str,
    config_digest: str,
) -> PublicationFitVariant:
    decision = region_result.final_decision
    assessment = _chosen_assessment(region_result.recommendation.assessments, decision.choice)
    digest = _configuration_digest(plan_digest, config_digest, decision, fit, decision.choice)
    variant_id = f"final-{decision.choice.family}-{decision.choice.component_count}-{digest}"
    baseline_provenance = dict(fit.baseline_provenance)
    baseline_method = str(baseline_provenance.get("method", "unavailable"))
    noise_identity = "unavailable"
    if not fit.success:
        return PublicationFitVariant(
            variant_id, "selected_candidate", baseline_method,
            noise_identity, digest, decision.choice, fit, None, assessment,
            OperationalValidity("fit_failed", (fit.error or "fit_failed_without_reason",)),
            tuple(PublicationComponentResult(
                component.component_id, component.candidate_id, index,
                PublicationValidity("unavailable", ("fit_failed",)),
            ) for index, component in enumerate(fit.components)),
        )
    projection_reason: str | None = None
    try:
        quantities = publication_quantities(fit, region_result.region.bounds_cm1)
    except PublicationQuantityError as exc:
        quantities = None
        projection_reason = f"publication_quantities_failed:{exc.reason}:{exc.detail}"
    if quantities is None:
        reason = projection_reason or "publication_quantities_unavailable"
        return PublicationFitVariant(
            variant_id, "selected_candidate", baseline_method,
            noise_identity, digest, decision.choice, fit, None, assessment,
            OperationalValidity("fit_succeeded", (reason,)),
            tuple(PublicationComponentResult(
                component.component_id, component.candidate_id, index,
                PublicationValidity("unavailable", (reason,)),
            ) for index, component in enumerate(fit.components)),
        )
    if len(quantities.components) != len(fit.components):
        raise _error(
            "fit_plan_mismatch",
            f"Quantity projection count differs from Final fit for {fit.filepath!r}.",
        )
    try:
        observation = build_general_sers_support_observation(
            fit, quantities, region_result.region, candidates, assessment, config,
            matrix_context=next(
                (matrix for matrix in region_result.voltage_matrices
                 if matrix.matrix_id == fit.global_fit_id),
                None,
            ),
        )
        baseline_method = observation.baseline_method
        noise_identity = observation.noise_identity
        validity = evaluate_general_sers_support(observation, envelope)
    except ValueError as exc:
        baseline_method = "unavailable"
        validity = PublicationValidity("withheld", (f"support_observation_unavailable:{exc}",))
    if global_reasons:
        validity = PublicationValidity(
            "withheld", tuple(dict.fromkeys((*validity.reasons, *global_reasons)))
        )
    return PublicationFitVariant(
        variant_id, "selected_candidate", baseline_method,
        noise_identity, digest, decision.choice, fit, quantities, assessment,
        OperationalValidity("fit_succeeded", ()),
        tuple(PublicationComponentResult(
            component.component_id, component.candidate_id, index, validity,
        ) for index, component in enumerate(fit.components)),
    )


def _alternative_variant(
    assessment: ModelAssessment,
    region_result: RegionAnalysisResult,
    plan_digest: str,
    config_digest: str,
) -> PublicationFitVariant:
    digest = _configuration_digest(
        plan_digest, config_digest, region_result.final_decision, None, assessment.choice
    )
    return PublicationFitVariant(
        f"assessed-not-attempted-{assessment.choice.family}-{assessment.choice.component_count}-{digest}",
        "eligible_alternative" if assessment.eligible else "ineligible_alternative",
        "unavailable", "unavailable", digest, assessment.choice, None, None, assessment,
        OperationalValidity(
            "not_attempted", ("final_analysis_did_not_execute_alternative_record_fit",)
        ),
        (),
    )


def build_general_sers_publication_evidence(
    result: AnalysisResult,
    config: AnalysisConfig,
    source_snapshot: PublicationSourceSnapshot,
    *,
    source_root: str | Path,
    support_envelope_path: str | Path,
    support_protocol_path: str | Path,
    corpus_manifest_path: str | Path,
) -> GeneralSersPublicationEvidence:
    """Build publication evidence from the supplied exact staged Final result."""
    if not isinstance(result, AnalysisResult):
        raise TypeError("result must be an AnalysisResult; packages cannot be relabeled.")
    if not isinstance(config, AnalysisConfig):
        raise TypeError("config must be AnalysisConfig.")
    if not isinstance(source_snapshot, PublicationSourceSnapshot):
        raise TypeError("source_snapshot must be PublicationSourceSnapshot.")
    _validate_result_boundary(result, config, source_snapshot)
    assert result.plan is not None

    source_root_path = Path(source_root)
    source_manifest_bytes, source_artifacts, failures = _source_evidence(
        source_snapshot, source_root_path
    )
    (
        envelope, protocol, corpus,
        envelope_bytes, protocol_bytes, corpus_bytes,
    ) = _load_support_artifacts(
        Path(support_envelope_path), Path(support_protocol_path), Path(corpus_manifest_path)
    )
    plan_bytes = canonical_json_bytes(analysis_plan_to_dict(result.plan))
    config_bytes = canonical_json_bytes(_json_projection(config))
    diagnostics_bytes = canonical_json_bytes(_json_projection(result.diagnostics))
    plan_digest = sha256(plan_bytes).hexdigest()
    config_digest = sha256(config_bytes).hexdigest()
    diagnostic_digest = sha256(diagnostics_bytes).hexdigest()
    source_tree_digest = sha256(source_manifest_bytes).hexdigest()
    estimator_reasons = _estimator_mismatch_reasons(protocol, config)

    records: list[PublicationRecordRegionResult] = []
    for region_result in result.region_results:
        selection_reasons = _selection_reasons(
            protocol,
            region_result.region.selection_origin,
            region_result.final_decision.origin,
            region_result.final_decision.choice,
            region_result.recommendation.recommendation,
        )
        shared_reasons = tuple(dict.fromkeys((*estimator_reasons, *selection_reasons)))
        alternatives = tuple(
            _alternative_variant(assessment, region_result, plan_digest, config_digest)
            for assessment in region_result.recommendation.assessments
            if assessment.choice != region_result.final_decision.choice
        )
        fits_by_path = {
            _normalized_path(fit.filepath): fit for fit in region_result.fits
        }
        for record in result.raw_records:
            fit = fits_by_path[_normalized_path(record.filepath)]
            identity = acquisition_identity(source_root_path, record)
            selected = _selected_variant(
                fit, region_result, result.plan.candidates, config, envelope,
                shared_reasons, plan_digest, config_digest,
            )
            records.append(PublicationRecordRegionResult(
                identity.archive_relative_path,
                cohort_id(identity),
                record,
                identity,
                region_result.region,
                result.plan.candidates,
                region_result.recommendation,
                (selected, *alternatives),
                selected.variant_id if any(
                    component.validity.status == "supported"
                    for component in selected.components
                ) else None,
            ))

    artifacts = (
        _artifact("diagnostics", "diagnostics", "evidence/diagnostics.json", content=diagnostics_bytes),
        _artifact("analysis-config", "analysis_config", "evidence/analysis-config.json", content=config_bytes),
        _artifact("analysis-plan", "analysis_plan", "evidence/analysis-plan.json", content=plan_bytes),
        _artifact("support-protocol", "support_protocol", "evidence/calibration-protocol.json", content=protocol_bytes),
        _artifact("corpus-manifest", "corpus_manifest", "evidence/corpus-manifest.json", content=corpus_bytes),
        _artifact("support-envelope", "support_envelope", "evidence/support-envelope.json", content=envelope_bytes),
        _artifact("source-manifest", "source_manifest", "evidence/source-manifest.json", content=source_manifest_bytes),
        *source_artifacts,
    )
    quantification = PublicationQuantificationResult(
        diagnostic_digest,
        cast(str, protocol["content_sha256"]),
        cast(str, corpus["content_sha256"]),
        source_tree_digest,
        tuple(records),
        failures,
    )
    return GeneralSersPublicationEvidence(quantification, artifacts, ())
