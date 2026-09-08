"""Faithful tests for projection of exact staged Final results."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, replace
from hashlib import sha256
import json
from pathlib import Path
from typing import Callable

import numpy as np
import pytest

from sers_core import general_sers_publication as publication_adapter, pipeline
from sers_core.config import (
    AnalysisConfig,
    acquisition_profile_sha256,
    analysis_plan_content_sha256,
    build_analysis_plan_draft,
    built_in_acquisition_profile,
    resolve_analysis_plan,
    validate_acquisition_profile,
)
from sers_core.general_sers_publication import build_general_sers_publication_evidence
from sers_core.general_sers_publication_types import GeneralSersPublicationError
from sers_core.general_sers_source import (
    PublicationSourceSnapshot,
    capture_publication_source_snapshot,
)
from sers_core.general_sers_support import general_sers_estimator_identity
from sers_core.io import AdmissionResult, load_spectral_data
from sers_core.nir_publication_quantities import publication_quantities
from sers_core.types import (
    AnalysisResult,
    FinalRegionDecision,
    canonical_json_bytes,
    freeze_json_mapping,
)


@dataclass
class RuntimeCase:
    root: Path
    admission: AdmissionResult
    snapshot: PublicationSourceSnapshot
    config: AnalysisConfig
    discovered: AnalysisResult
    final: AnalysisResult
    envelope: Path
    protocol: Path
    corpus: Path


def _spectrum(offset: float) -> str:
    x = np.linspace(2180.0, 2280.0, 201)
    baseline = 20.0 + 0.012 * (x - 2180.0)
    peak = (
        (82.0 + offset) * np.exp(-0.5 * ((x - 2207.0) / 2.8) ** 2)
        + (90.0 + offset) * np.exp(-0.5 * ((x - 2253.0) / 3.2) ** 2)
    )
    ripple = 0.03 * np.sin(x * 0.7 + offset)
    rows = "\n".join(f"{a:.8f} {b:.10f}" for a, b in zip(x, baseline + peak + ripple))
    return "Date and Time: Mon Jan 06 10:00:00 2026\n" + rows + "\n"


def _hashed(payload: dict[str, object]) -> dict[str, object]:
    body = {key: value for key, value in payload.items() if key != "content_sha256"}
    return {**body, "content_sha256": sha256(canonical_json_bytes(body)).hexdigest()}


def _write_json(path: Path, payload: dict[str, object]) -> None:
    path.write_bytes(canonical_json_bytes(payload) + b"\n")


def _write_support(
    root: Path,
    config: AnalysisConfig,
    *,
    mutate_identity: Callable[[dict[str, object]], None] | None = None,
    minimum_snr: float = 0.0,
) -> tuple[Path, Path, Path]:
    root.mkdir(parents=True, exist_ok=True)
    corpus = _hashed({
        "schema_version": "general-sers-corpus/v1",
        "generator_sha256": "1" * 64,
        "cases": [],
        "asset_sha256s": [],
    })
    identity = deepcopy(general_sers_estimator_identity(config))
    if mutate_identity is not None:
        mutate_identity(identity)
        identity = _hashed(identity)
    protocol = _hashed({
        "schema_version": "general-sers-calibration/v2",
        "corpus_manifest_sha256": corpus["content_sha256"],
        "estimator_identity": identity,
    })
    envelope = _hashed({
        "schema_version": "general-sers-support/v1",
        "protocol_sha256": protocol["content_sha256"],
        "corpus_manifest_sha256": corpus["content_sha256"],
        "eligible_component_counts": [1, 2, 3],
        "eligible_baselines": ["arpls"],
        "eligible_noise_identities": ["independent_first_difference_mad"],
        "minimum_snr": minimum_snr,
        "minimum_samples_across_fwhm": 0.0,
        "minimum_edge_distance_fwhm": 0.0,
        "minimum_separation_larger_fwhm": 0.0,
        "maximum_spacing_ratio": 2.0,
        "required_assessment_status": "eligible",
        "required_uncertainty_kind": "conditional_local",
        "excluded_flags": ["possible_saturation", "irregular_grid", "edge"],
    })
    corpus_path = root / "corpus-manifest.json"
    protocol_path = root / "calibration-protocol.json"
    envelope_path = root / "support-envelope.json"
    _write_json(corpus_path, corpus)
    _write_json(protocol_path, protocol)
    _write_json(envelope_path, envelope)
    return envelope_path, protocol_path, corpus_path


def _build_case(tmp_path: Path) -> RuntimeCase:
    source = tmp_path / "source"
    spot = source / "experiment" / "SPOT A1"
    spot.mkdir(parents=True)
    (spot / "sample 0V.asc").write_text(_spectrum(0.0), encoding="utf-8")
    (spot / "sample 1V.asc").write_text(_spectrum(4.0), encoding="utf-8")
    (spot / "sample unknown.asc").write_text(_spectrum(2.0), encoding="utf-8")
    (spot / "broken.asc").write_text("2235.0\n", encoding="utf-8")
    admission = load_spectral_data(str(source))
    snapshot = capture_publication_source_snapshot(admission)

    base = built_in_acquisition_profile()
    profile = validate_acquisition_profile(replace(
        base,
        region_search=replace(
            base.region_search,
            search_range_cm1=(2180.0, 2280.0),
            fallback_region_cm1=(2180.0, 2280.0),
            minimum_region_points=12,
            suggested_region_width_cm1=30.0,
        ),
        discovery=replace(
            base.discovery,
            minimum_support_records=1,
            minimum_support_fraction=0.25,
            maximum_candidates=3,
        ),
    ))
    config = AnalysisConfig(
        base_dir=str(source),
        acquisition_profile=profile,
        acquisition_profile_sha256=acquisition_profile_sha256(profile),
        profile_source_kind="built_in",
        profile_base_id=base.profile_id,
        verbose=False,
    )
    discovered = pipeline.run_analysis_on_records(list(admission.records), config)
    assert discovered.draft is not None and discovered.draft.candidates is not None
    assert discovered.draft.candidates.candidates and discovered.draft.suggested_regions
    selected_regions = discovered.draft.suggested_regions
    assert len(selected_regions) >= 2
    selected = build_analysis_plan_draft(
        lifecycle="regions_selected",
        acquisition_profile=profile,
        candidates=discovered.draft.candidates,
        suggested_regions=discovered.draft.suggested_regions,
        selected_regions=selected_regions,
        preprocessing_provenance=discovered.draft.preprocessing_provenance,
    )
    assessed = pipeline.run_analysis_on_records(
        list(admission.records), config, selected, assessment_only=True
    )
    assert assessed.draft is not None
    assert all(item.recommendation is not None for item in assessed.draft.recommendations)
    assert all(
        any(
            assessment.choice == recommendation.recommendation and assessment.eligible
            for assessment in recommendation.assessments
        )
        for recommendation in assessed.draft.recommendations
    )
    decisions = tuple(
        FinalRegionDecision(
            recommendation.region_id,
            recommendation.recommendation,
            "analyst_accept",
            "Accepted actual ambiguous recommendation."
            if recommendation.status == "ambiguous"
            else None,
            "publication-adapter-test",
            "2026-09-08T00:00:00Z",
        )
        for recommendation in assessed.draft.recommendations
    )
    decided = build_analysis_plan_draft(
        lifecycle="assessed",
        acquisition_profile=profile,
        candidates=assessed.draft.candidates,
        suggested_regions=assessed.draft.suggested_regions,
        selected_regions=assessed.draft.selected_regions,
        recommendations=assessed.draft.recommendations,
        partial_decisions=decisions,
        preprocessing_provenance=assessed.draft.preprocessing_provenance,
    )
    final = pipeline.run_analysis_on_records(
        list(admission.records), config, resolve_analysis_plan(decided)
    )
    envelope, protocol, corpus = _write_support(tmp_path / "support", config)
    return RuntimeCase(
        source, admission, snapshot, config, discovered, final,
        envelope, protocol, corpus,
    )


@pytest.fixture(scope="module")
def runtime_case(tmp_path_factory: pytest.TempPathFactory) -> RuntimeCase:
    return _build_case(tmp_path_factory.mktemp("general-sers-publication"))


def _build(case: RuntimeCase, **overrides: object):
    values = {
        "result": case.final,
        "config": case.config,
        "source_snapshot": case.snapshot,
        "source_root": case.root,
        "support_envelope_path": case.envelope,
        "support_protocol_path": case.protocol,
        "corpus_manifest_path": case.corpus,
    }
    values.update(overrides)
    return build_general_sers_publication_evidence(**values)


def test_real_final_projects_original_fits_quantities_and_complete_ledgers(
    runtime_case: RuntimeCase, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refit_forbidden(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("publication adapter must not refit")

    monkeypatch.setattr("sers_core.pipeline.run_analysis_on_records", refit_forbidden)
    monkeypatch.setattr("sers_core.pipeline.fit_publication_region", refit_forbidden)
    monkeypatch.setattr("sers_core.pipeline.fit_publication_archive", refit_forbidden)
    monkeypatch.setattr("sers_core.pipeline.StagedRegionFitter", refit_forbidden)
    monkeypatch.setattr("sers_core.nir_publication_fitting.fit_publication_region", refit_forbidden)
    observation_calls: list[object] = []
    evaluation_calls: list[object] = []
    actual_builder = publication_adapter.build_general_sers_support_observation
    actual_evaluator = publication_adapter.evaluate_general_sers_support

    def observed_builder(*args: object, **kwargs: object):
        observation = actual_builder(*args, **kwargs)
        observation_calls.append(observation)
        return observation

    def observed_evaluator(*args: object, **kwargs: object):
        validity = actual_evaluator(*args, **kwargs)
        evaluation_calls.append(validity)
        return validity

    monkeypatch.setattr(publication_adapter, "build_general_sers_support_observation", observed_builder)
    monkeypatch.setattr(publication_adapter, "evaluate_general_sers_support", observed_evaluator)
    evidence = _build(runtime_case)

    assert len(runtime_case.final.region_results) >= 2
    assert len(evidence.quantification.records) == (
        len(runtime_case.final.raw_records) * len(runtime_case.final.region_results)
    )
    for index, record_result in enumerate(evidence.quantification.records):
        region_index, record_index = divmod(index, len(runtime_case.final.raw_records))
        region_result = runtime_case.final.region_results[region_index]
        selected = record_result.variants[0]
        original_fit = region_result.fits[record_index]
        assert selected.fit is original_fit
        assert original_fit.background_method is None
        assert selected.baseline_method == dict(original_fit.baseline_provenance)["method"]
        assert selected.noise_identity == "independent_first_difference_mad"
        expected = publication_quantities(original_fit, region_result.region.bounds_cm1)
        assert selected.quantities is not None
        assert selected.quantities.components == expected.components
        assert np.array_equal(
            selected.quantities.derived_covariance,
            expected.derived_covariance,
        )
        assert record_result.candidates is runtime_case.final.plan.candidates
        assert tuple(
            variant.assessment
            for variant in record_result.variants[1:]
        ) == tuple(
            assessment
            for assessment in region_result.recommendation.assessments
            if assessment.choice != region_result.final_decision.choice
        )
        assert all(
            variant.fit is None
            and variant.baseline_method == "unavailable"
            and variant.noise_identity == "unavailable"
            and variant.operational_validity.status == "not_attempted"
            and variant.operational_validity.reasons
            == ("final_analysis_did_not_execute_alternative_record_fit",)
            for variant in record_result.variants[1:]
        )
    assert len(evidence.quantification.failures) == 1
    failure = evidence.quantification.failures[0]
    assert failure.archive_relative_path.endswith("broken.asc")
    assert failure.reasons == (runtime_case.admission.skipped[0].reason,)
    assert evidence.ratio_covariances == ()

    by_role = {artifact.role: artifact for artifact in evidence.artifacts if artifact.role != "source_input"}
    for artifact in evidence.artifacts:
        data = artifact.content if artifact.content is not None else artifact.source_path.read_bytes()
        assert sha256(data).hexdigest() == artifact.sha256
    assert evidence.quantification.diagnostic_sha256 == by_role["diagnostics"].sha256
    assert evidence.quantification.source_tree_sha256 == by_role["source_manifest"].sha256
    assert evidence.quantification.protocol_sha256 == json.loads(
        by_role["support_protocol"].content
    )["content_sha256"]
    assert evidence.quantification.corpus_manifest_sha256 == json.loads(
        by_role["corpus_manifest"].content
    )["content_sha256"]
    assert len([item for item in evidence.artifacts if item.role == "source_input"]) == len(
        runtime_case.admission.discovered
    )
    assert any(record.identity.potential_value_v is None for record in evidence.quantification.records)
    assert all(record.published_variant_id is not None for record in evidence.quantification.records)
    assert len(observation_calls) == len(evidence.quantification.records)
    assert len(evaluation_calls) == len(evidence.quantification.records)
    assert all(validity.status == "supported" for validity in evaluation_calls)
    assert (
        runtime_case.config.assessment_fit_attempts,
        runtime_case.config.assessment_fit_maxfev,
        runtime_case.config.assessment_fit_tolerance,
        runtime_case.config.fit_attempts,
        runtime_case.config.fit_maxfev,
        runtime_case.config.random_seed,
    ) == (2, 1200, 1e-8, 6, 6000, 0)


def test_source_mutation_and_membership_mismatch_are_typed(
    runtime_case: RuntimeCase, tmp_path: Path
) -> None:
    changed = Path(runtime_case.admission.loaded[0].filepath)
    original = changed.read_bytes()
    changed.write_bytes(original + b"# mutation\n")
    try:
        with pytest.raises(GeneralSersPublicationError) as caught:
            _build(runtime_case)
        assert caught.value.reason == "artifact_digest_mismatch"
    finally:
        changed.write_bytes(original)

    changed.unlink()
    try:
        with pytest.raises(GeneralSersPublicationError) as unreadable:
            _build(runtime_case)
        assert unreadable.value.reason == "artifact_unreadable"
        assert "became unreadable" in unreadable.value.detail
    finally:
        changed.write_bytes(original)

    empty = PublicationSourceSnapshot(
        AdmissionResult((), (), ()), ()
    )
    with pytest.raises(GeneralSersPublicationError) as caught:
        _build(runtime_case, source_snapshot=empty)
    assert caught.value.reason == "source_membership_mismatch"


def test_unavailable_skipped_admission_digest_retains_healthy_records(
    runtime_case: RuntimeCase,
) -> None:
    skipped_path = runtime_case.admission.skipped[0].filepath
    digests = tuple(
        item for item in runtime_case.snapshot.source_sha256s if item[0] != skipped_path
    )
    snapshot = PublicationSourceSnapshot(runtime_case.admission, digests)
    evidence = _build(runtime_case, source_snapshot=snapshot)
    assert len(evidence.quantification.records) == (
        len(runtime_case.final.raw_records) * len(runtime_case.final.region_results)
    )
    failure = evidence.quantification.failures[0]
    assert failure.reasons == (
        runtime_case.admission.skipped[0].reason,
        "source_digest_unavailable_at_admission",
    )
    manifest = next(
        artifact for artifact in evidence.artifacts if artifact.role == "source_manifest"
    )
    rows = json.loads(manifest.content)["sources"]
    skipped_row = next(row for row in rows if row["admission_state"] == "skipped")
    assert skipped_row["sha256"] is None
    assert not any(
        artifact.role == "source_input" and artifact.source_path == Path(skipped_path)
        for artifact in evidence.artifacts
    )


def test_admitted_source_without_digest_cannot_be_promoted(runtime_case: RuntimeCase) -> None:
    admitted_path = runtime_case.admission.loaded[0].filepath
    missing = tuple(
        item for item in runtime_case.snapshot.source_sha256s if item[0] != admitted_path
    )
    snapshot = PublicationSourceSnapshot(runtime_case.admission, missing)
    with pytest.raises(GeneralSersPublicationError) as caught:
        _build(runtime_case, source_snapshot=snapshot)
    assert caught.value.reason == "artifact_unreadable"
    assert "admission-time digest" in caught.value.detail


def test_support_missing_sibling_tamper_and_divergent_paths_are_typed(
    runtime_case: RuntimeCase, tmp_path: Path
) -> None:
    with pytest.raises(GeneralSersPublicationError) as missing:
        _build(runtime_case, support_envelope_path=tmp_path / "missing" / "support-envelope.json")
    assert missing.value.reason == "support_protocol_mismatch"  # supplied siblings disagree first

    divergent = tmp_path / "elsewhere" / "calibration-protocol.json"
    with pytest.raises(GeneralSersPublicationError) as sibling:
        _build(runtime_case, support_protocol_path=divergent)
    assert sibling.value.reason == "support_protocol_mismatch"

    original = runtime_case.protocol.read_bytes()
    runtime_case.protocol.write_bytes(original + b"x")
    try:
        with pytest.raises(GeneralSersPublicationError) as tampered:
            _build(runtime_case)
        assert tampered.value.reason == "support_protocol_mismatch"
    finally:
        runtime_case.protocol.write_bytes(original)

    absent_root = tmp_path / "absent"
    with pytest.raises(GeneralSersPublicationError) as absent:
        _build(
            runtime_case,
            support_envelope_path=absent_root / "support-envelope.json",
            support_protocol_path=absent_root / "calibration-protocol.json",
            corpus_manifest_path=absent_root / "corpus-manifest.json",
        )
    assert absent.value.reason == "artifact_unreadable"


def test_nested_estimator_identity_self_hash_is_verified(
    runtime_case: RuntimeCase, tmp_path: Path
) -> None:
    envelope, protocol, corpus = _write_support(tmp_path / "nested-corrupt", runtime_case.config)
    protocol_json = json.loads(protocol.read_bytes())
    protocol_json["estimator_identity"]["preprocessing"]["fitting"]["fit_attempts"] = 999
    protocol_json = _hashed(protocol_json)
    envelope_json = json.loads(envelope.read_bytes())
    envelope_json["protocol_sha256"] = protocol_json["content_sha256"]
    envelope_json = _hashed(envelope_json)
    _write_json(protocol, protocol_json)
    _write_json(envelope, envelope_json)
    with pytest.raises(GeneralSersPublicationError) as caught:
        _build(
            runtime_case,
            support_envelope_path=envelope,
            support_protocol_path=protocol,
            corpus_manifest_path=corpus,
        )
    assert caught.value.reason == "support_protocol_mismatch"
    assert "estimator_identity" in caught.value.detail


@pytest.mark.parametrize(
    ("mutator", "named_reason"),
    [
        (
            lambda identity: identity["source_identities"].__setitem__(
                "sers_core.fitters", "f" * 64
            ),
            "estimator_identity_mismatch:source_identities.sers_core.fitters",
        ),
        (
            lambda identity: identity["preprocessing"]["fitting"].__setitem__(
                "fit_attempts", 999
            ),
            "estimator_identity_mismatch:preprocessing.fitting.fit_attempts",
        ),
        (
            lambda identity: identity["profile_behavioral"]["discovery"].__setitem__(
                "minimum_width_cm1", 999.0
            ),
            "estimator_identity_mismatch:profile_behavioral.discovery.minimum_width_cm1",
        ),
        (
            lambda identity: identity["selection_policy"].__setitem__(
                "selected_count_policy", "different"
            ),
            "estimator_identity_mismatch:selection_policy.selected_count_policy",
        ),
    ],
)
def test_field_specific_estimator_mismatch_withholds_without_dropping_fit(
    runtime_case: RuntimeCase,
    tmp_path: Path,
    mutator: Callable[[dict[str, object]], None],
    named_reason: str,
) -> None:
    envelope, protocol, corpus = _write_support(
        tmp_path / named_reason.replace(":", "-"), runtime_case.config,
        mutate_identity=mutator,
    )
    evidence = _build(
        runtime_case,
        support_envelope_path=envelope,
        support_protocol_path=protocol,
        corpus_manifest_path=corpus,
    )
    variant = evidence.quantification.records[0].variants[0]
    assert variant.fit is runtime_case.final.region_results[0].fits[0]
    assert variant.components
    assert all(component.validity.status == "withheld" for component in variant.components)
    assert named_reason in variant.components[0].validity.reasons


def test_nonbehavioral_labels_and_paths_do_not_withhold(runtime_case: RuntimeCase) -> None:
    relabeled = replace(
        runtime_case.config,
        base_dir=str(runtime_case.root / "a-different-label"),
        profile_source_kind="file",
        profile_base_id="renamed-profile",
        verbose=not runtime_case.config.verbose,
        io_workers=runtime_case.config.io_workers + 1,
    )
    evidence = _build(runtime_case, config=relabeled)
    reasons = evidence.quantification.records[0].variants[0].components[0].validity.reasons
    assert not any(reason.startswith("estimator_identity_mismatch") for reason in reasons)


def test_coherent_profile_labels_in_plan_and_config_are_nonbehavioral(
    runtime_case: RuntimeCase,
) -> None:
    assert runtime_case.final.plan is not None
    profile = replace(
        runtime_case.config.acquisition_profile,
        profile_id="coherently-relabeled-profile",
    )
    config = replace(
        runtime_case.config,
        acquisition_profile=profile,
        acquisition_profile_sha256=acquisition_profile_sha256(profile),
        profile_source_kind="file",
        profile_base_id="coherently-relabeled-base",
    )
    provenance = dict(runtime_case.final.plan.preprocessing_provenance)
    provenance.update({
        "profile_id": profile.profile_id,
        "profile_sha256": config.acquisition_profile_sha256,
        "profile_source_kind": config.profile_source_kind,
        "profile_base_id": config.profile_base_id,
    })
    plan = replace(
        runtime_case.final.plan,
        acquisition_profile=profile,
        preprocessing_provenance=freeze_json_mapping(provenance),
        content_sha256="",
    )
    plan = replace(plan, content_sha256=analysis_plan_content_sha256(plan))
    evidence = _build(runtime_case, result=replace(runtime_case.final, plan=plan), config=config)
    reasons = evidence.quantification.records[0].variants[0].components[0].validity.reasons
    assert not any(reason.startswith("estimator_identity_mismatch") for reason in reasons)


def test_old_final_cannot_be_mislabeled_with_changed_fitting_config(
    runtime_case: RuntimeCase, tmp_path: Path
) -> None:
    changed_config = replace(
        runtime_case.config,
        fit_maxfev=runtime_case.config.fit_maxfev + 1,
        despike_threshold=runtime_case.config.despike_threshold + 0.5,
    )
    envelope, protocol, corpus = _write_support(tmp_path / "changed-config", changed_config)
    with pytest.raises(GeneralSersPublicationError) as caught:
        _build(
            runtime_case,
            config=changed_config,
            support_envelope_path=envelope,
            support_protocol_path=protocol,
            corpus_manifest_path=corpus,
        )
    assert caught.value.reason == "fit_plan_mismatch"
    assert "preprocessing" in caught.value.detail


def test_fit_association_uses_normalized_filepath_not_position(
    runtime_case: RuntimeCase,
) -> None:
    reversed_loaded = tuple(reversed(runtime_case.admission.loaded))
    admission = AdmissionResult(
        runtime_case.admission.discovered,
        reversed_loaded,
        runtime_case.admission.skipped,
    )
    snapshot = PublicationSourceSnapshot(admission, runtime_case.snapshot.source_sha256s)
    reversed_result = replace(
        runtime_case.final,
        records=tuple(reversed(runtime_case.final.records)),
        raw_records=tuple(reversed(runtime_case.final.raw_records)),
    )
    evidence = _build(runtime_case, result=reversed_result, source_snapshot=snapshot)
    first_region = runtime_case.final.region_results[0]
    fits_by_path = {
        publication_adapter._normalized_path(fit.filepath): fit for fit in first_region.fits
    }
    first_record = evidence.quantification.records[0]
    assert first_record.record is reversed_result.raw_records[0]
    assert first_record.variants[0].fit is fits_by_path[
        publication_adapter._normalized_path(first_record.record.filepath)
    ]


def test_duplicate_or_missing_fit_filepath_identity_is_refused(
    runtime_case: RuntimeCase,
) -> None:
    first = runtime_case.final.region_results[0]
    duplicate = replace(first, fits=(first.fits[0], first.fits[0], *first.fits[2:]))
    with pytest.raises(GeneralSersPublicationError) as duplicate_error:
        _build(
            runtime_case,
            result=replace(
                runtime_case.final,
                region_results=(duplicate, *runtime_case.final.region_results[1:]),
            ),
        )
    assert duplicate_error.value.reason == "fit_plan_mismatch"
    assert "identit" in duplicate_error.value.detail


def test_outside_envelope_and_unavailable_uncertainty_withhold(runtime_case: RuntimeCase) -> None:
    envelope, protocol, corpus = _write_support(
        runtime_case.root.parent / "strict-support", runtime_case.config, minimum_snr=1e20
    )
    strict = _build(
        runtime_case,
        support_envelope_path=envelope,
        support_protocol_path=protocol,
        corpus_manifest_path=corpus,
    )
    assert "snr_below_frozen_minimum" in (
        strict.quantification.records[0].variants[0].components[0].validity.reasons
    )

    region = runtime_case.final.region_results[0]
    no_covariance = replace(region.fits[0], covariance=None)
    changed_region = replace(region, fits=(no_covariance, *region.fits[1:]))
    changed_result = replace(
        runtime_case.final,
        region_results=(changed_region, *runtime_case.final.region_results[1:]),
    )
    unavailable = _build(runtime_case, result=changed_result)
    selected = unavailable.quantification.records[0].variants[0]
    assert selected.quantities is not None
    assert selected.quantities.uncertainty_kind == "unavailable"
    assert selected.components[0].validity.status == "withheld"
    assert "uncertainty_kind_not_conditional_local" in selected.components[0].validity.reasons

    wrong_likelihood = replace(region.fits[0], likelihood="not_the_fitted_likelihood")
    likelihood_region = replace(region, fits=(wrong_likelihood, *region.fits[1:]))
    likelihood_result = replace(
        runtime_case.final,
        region_results=(likelihood_region, *runtime_case.final.region_results[1:]),
    )
    likelihood_evidence = _build(runtime_case, result=likelihood_result)
    likelihood_variant = likelihood_evidence.quantification.records[0].variants[0]
    assert likelihood_variant.noise_identity == "unavailable"
    assert "noise_identity_outside_frozen_support" in (
        likelihood_variant.components[0].validity.reasons
    )


def test_failed_final_fit_and_every_assessed_alternative_are_retained(runtime_case: RuntimeCase) -> None:
    region = runtime_case.final.region_results[0]
    failed = replace(region.fits[0], success=False, error="deliberate_final_failure")
    changed = replace(
        runtime_case.final,
        region_results=(
            replace(region, fits=(failed, *region.fits[1:])),
            *runtime_case.final.region_results[1:],
        ),
    )
    evidence = _build(runtime_case, result=changed)
    selected = evidence.quantification.records[0].variants[0]
    assert selected.fit is failed
    assert selected.operational_validity.status == "fit_failed"
    assert selected.operational_validity.reasons == ("deliberate_final_failure",)
    alternatives = evidence.quantification.records[0].variants[1:]
    assert len(alternatives) == len(region.recommendation.assessments) - 1
    assert {item.role for item in alternatives}.issubset(
        {"eligible_alternative", "ineligible_alternative"}
    )


def test_selection_origin_and_override_are_explicit_withhold_reasons(runtime_case: RuntimeCase) -> None:
    region = runtime_case.final.region_results[0]
    manual_region = replace(region.region, selection_origin="manual")
    override = replace(
        region.final_decision,
        origin="analyst_override",
        override_reason="test override",
    )
    changed_region = replace(region, region=manual_region, final_decision=override)
    assert runtime_case.final.plan is not None
    changed_plan = replace(
        runtime_case.final.plan,
        selected_regions=(manual_region, *runtime_case.final.plan.selected_regions[1:]),
        final_decisions=(override, *runtime_case.final.plan.final_decisions[1:]),
        content_sha256="",
    )
    changed_plan = replace(
        changed_plan,
        content_sha256=analysis_plan_content_sha256(changed_plan),
    )
    changed = replace(
        runtime_case.final,
        plan=changed_plan,
        region_results=(changed_region, *runtime_case.final.region_results[1:]),
    )
    evidence = _build(runtime_case, result=changed)
    reasons = evidence.quantification.records[0].variants[0].components[0].validity.reasons
    assert "region_origin_outside_frozen_selection_rule" in reasons
    assert "decision_origin_outside_frozen_selection_policy" in reasons


def test_unresolved_and_special_independent_final_are_refused(runtime_case: RuntimeCase) -> None:
    with pytest.raises(GeneralSersPublicationError) as ordinary:
        _build(runtime_case, result=runtime_case.discovered)
    assert ordinary.value.reason == "unresolved_analysis"

    special = replace(runtime_case.discovered)
    special.voltage_independent_finalized = True
    with pytest.raises(GeneralSersPublicationError) as independent:
        _build(runtime_case, result=special)
    assert independent.value.reason == "unresolved_analysis"
    assert "voltage_independent_finalized" in independent.value.detail
    assert "BandModelFit" in independent.value.detail


def test_publication_package_or_any_non_analysis_result_is_rejected(runtime_case: RuntimeCase) -> None:
    from sers_core.stark_publication_run import PublicationPackage

    package = PublicationPackage(
        output_dir=runtime_case.root,
        run_id="not-an-analysis-result",
        manifest={},
        result=runtime_case.final,
        context={},
    )
    with pytest.raises(TypeError, match="AnalysisResult"):
        _build(runtime_case, result=package)


def _write_v2_support(
    root: Path, config: AnalysisConfig, **changes: int | float | str | list[str],
) -> tuple[Path, Path, Path]:
    envelope, protocol, corpus = _write_support(root, config)
    payload = json.loads(envelope.read_bytes())
    payload.update({
        "schema_version": "general-sers-support/v2",
        "required_fit_strategy": "global_voltage_set",
        "required_shared_parameter_scope": ["sigma_cm1", "eta"],
        "eligible_model_families": ["pseudo_voigt"],
        "minimum_distinct_potentials": 2,
        "minimum_objective_rows": 2,
        "calibrated_truth_snr_range": [16.0, 34.0],
        **changes,
    })
    _write_json(envelope, _hashed(payload))
    return envelope, protocol, corpus


def test_v2_support_uses_matching_final_matrix_context(
    runtime_case: RuntimeCase, tmp_path: Path,
) -> None:
    envelope, protocol, corpus = _write_v2_support(tmp_path / "v2", runtime_case.config)
    evidence = _build(
        runtime_case, support_envelope_path=envelope,
        support_protocol_path=protocol, corpus_manifest_path=corpus,
    )
    global_count = 0
    individual_count = 0
    for record in evidence.quantification.records:
        selected = record.variants[0]
        reasons = {reason for component in selected.components for reason in component.validity.reasons}
        if selected.fit.fit_strategy == "global_voltage_set":
            global_count += 1
            assert "distinct_potentials_below_frozen_minimum" not in reasons
            assert "objective_rows_below_frozen_minimum" not in reasons
        else:
            individual_count += 1
            assert "estimator_strategy_outside_frozen_support" in reasons
            assert record.published_variant_id is None
    assert global_count == 4
    assert individual_count == 2


@pytest.mark.parametrize(
    ("field", "value", "reason"),
    (
        ("minimum_distinct_potentials", 99, "distinct_potentials_below_frozen_minimum"),
        ("minimum_objective_rows", 99, "objective_rows_below_frozen_minimum"),
        ("eligible_model_families", ["untested-family"], "model_family_outside_frozen_support"),
        ("required_shared_parameter_scope", ["untested-shape"], "shared_parameter_scope_outside_frozen_support"),
    ),
)
def test_v2_support_scope_constraints_are_not_ignored(
    runtime_case: RuntimeCase, tmp_path: Path, field: str,
    value: int | list[str], reason: str,
) -> None:
    envelope, protocol, corpus = _write_v2_support(
        tmp_path / field, runtime_case.config, **{field: value},
    )
    evidence = _build(
        runtime_case, support_envelope_path=envelope,
        support_protocol_path=protocol, corpus_manifest_path=corpus,
    )
    assert all(record.published_variant_id is None for record in evidence.quantification.records)
    assert all(
        reason in component.validity.reasons
        for record in evidence.quantification.records
        for component in record.variants[0].components
    )


@pytest.mark.parametrize(
    ("field", "value"),
    (
        ("eligible_model_families", "voigt"),
        ("required_shared_parameter_scope", "eta"),
    ),
)
def test_v2_support_rejects_scalar_scope_collections(
    runtime_case: RuntimeCase, tmp_path: Path, field: str, value: str,
) -> None:
    envelope, protocol, corpus = _write_v2_support(
        tmp_path / field, runtime_case.config, **{field: value},
    )
    with pytest.raises(GeneralSersPublicationError) as caught:
        _build(
            runtime_case, support_envelope_path=envelope,
            support_protocol_path=protocol, corpus_manifest_path=corpus,
        )
    assert caught.value.reason == "support_protocol_mismatch"


@pytest.mark.parametrize("field", ("minimum_distinct_potentials", "minimum_objective_rows"))
@pytest.mark.parametrize("value", (True, 1.5))
def test_v2_support_rejects_noninteger_matrix_minima(
    runtime_case: RuntimeCase, tmp_path: Path, field: str, value: bool | float,
) -> None:
    envelope, protocol, corpus = _write_v2_support(
        tmp_path / field, runtime_case.config, **{field: value},
    )
    with pytest.raises(GeneralSersPublicationError) as caught:
        _build(
            runtime_case, support_envelope_path=envelope,
            support_protocol_path=protocol, corpus_manifest_path=corpus,
        )
    assert caught.value.reason == "support_protocol_mismatch"
