from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import pytest


def _observation(**changes: object):
    from sers_core.general_sers_corpus_types import GeneralSersSupportObservation

    values = dict(
        component_count=1,
        baseline_method="arpls",
        noise_identity="independent_first_difference_mad",
        snr=30.0,
        samples_across_fwhm=12.0,
        edge_distance_fwhm=5.0,
        minimum_separation_larger_fwhm=None,
        spacing_ratio=1.0,
        assessment_eligible=True,
        uncertainty_kind="conditional_local",
        flags=(),
    )
    values.update(changes)
    return GeneralSersSupportObservation(**values)


def test_support_policy_requires_every_frozen_rule() -> None:
    from sers_core.general_sers_corpus_types import GeneralSersSupportEnvelope
    from sers_core.general_sers_validation import evaluate_general_sers_support

    envelope = GeneralSersSupportEnvelope(
        schema_version="general-sers-support/v1", protocol_sha256="1" * 64,
        corpus_manifest_sha256="2" * 64, eligible_component_counts=(1, 2),
        eligible_baselines=("arpls",),
        eligible_noise_identities=("independent_first_difference_mad",),
        minimum_snr=20.0, minimum_samples_across_fwhm=8.0,
        minimum_edge_distance_fwhm=2.0, minimum_separation_larger_fwhm=1.25,
        maximum_spacing_ratio=1.05, required_assessment_status="eligible",
        required_uncertainty_kind="conditional_local",
        excluded_flags=("edge", "possible_saturation"), content_sha256="3" * 64,
    )
    assert evaluate_general_sers_support(_observation(), envelope).status == "supported"
    rejected = evaluate_general_sers_support(
        _observation(snr=5.0, uncertainty_kind="unavailable", flags=("edge",)), envelope
    )
    assert rejected.status == "withheld"
    assert set(rejected.reasons) == {
        "snr_below_frozen_minimum", "uncertainty_kind_not_conditional_local",
        "excluded_flag:edge",
    }


def test_envelope_loader_rejects_self_hash_changes(tmp_path: Path) -> None:
    from sers_core.general_sers_validation import load_general_sers_support_envelope

    path = tmp_path / "support.json"
    path.write_text(json.dumps({"schema_version": "general-sers-support/v1"}), encoding="utf-8")
    with pytest.raises(ValueError):
        load_general_sers_support_envelope(path)


@pytest.fixture(scope="module")
def repaired_validation(tmp_path_factory: pytest.TempPathFactory) -> Path:
    from sers_core.general_sers_validation import run_general_sers_validation

    root = tmp_path_factory.mktemp("general-sers-v2") / "validation-root"
    run_general_sers_validation(root)
    return root


def test_runner_executes_every_development_and_calibration_record(
    repaired_validation: Path,
) -> None:
    from sers_core.general_sers_validation import run_general_sers_validation

    root = repaired_validation
    summary = run_general_sers_validation(root)
    repair = root / "v2"
    assert "status" in summary
    manifest = json.loads((repair / "corpus-manifest.json").read_text(encoding="utf-8"))
    evaluated = [
        case for case in manifest["cases"]
        if case["stratum"] in ("development", "calibration")
    ]
    results = json.loads(
        (repair / "development-calibration-results.json").read_text(encoding="utf-8")
    )
    freeze = json.loads(
        (repair / "pre-analysis-freeze.json").read_text(encoding="utf-8")
    )
    assert {
        "sers_core.fitters",
        "sers_core.nir_publication_recovery",
        "sers_core.nir_publication_recovery_metrics",
        "sers_core.nir_publication_recovery_rates",
    } <= set(freeze["source_identities"])
    assert {row["case_id"] for row in results["cases"]} == {
        case["case_id"] for case in evaluated
    }
    assert sum(row["record_count"] for row in results["cases"]) == sum(
        len(case["record_ids"]) for case in evaluated
    )
    assert all(
        row["production_stages"][0] == "io_admission" for row in results["cases"]
    )
    assert all(
        "discovery" in row["production_stages"]
        for row in results["cases"]
        if row["admitted_count"] > 0 and row["operational_error"] is None
    )
    assert all(
        "Final" in row["production_stages"]
        for row in results["cases"]
        if row["final_fit_count"] > 0
    )
    calibration_by_id = {
        row["case_id"]: row
        for row in results["cases"]
        if row["stratum"] == "calibration"
    }
    for case_id in (
        "calibration-estimator-control",
        "calibration-realistic-core",
    ):
        row = calibration_by_id[case_id]
        assert row["production_chain_count"] == 60
        assert 0 < row["final_fit_count"] <= 180
        assert row["final_fit_count"] == 3 * row["global_fit_count"]
        assert len(row["primary_record_ids"]) == 60
        assert set(row["recovery_views"]) == {
            "primary", "slot:-0.10V", "slot:+0.00V", "slot:+0.10V"
        }
    control_prediction = json.loads(
        (repair / "predictions" / "calibration-estimator-control.json").read_text(
            encoding="utf-8"
        )
    )
    assert all(
        component["support_observation"]["baseline_method"] == "arpls"
        for record in control_prediction["records"]
        for component in record["components"]
    )
    for row in results["cases"]:
        prediction = json.loads(
            (repair / "predictions" / f"{row['case_id']}.json").read_text(
                encoding="utf-8"
            )
        )
        assert len(prediction["records"]) == row["record_count"]
        if "discovery" in row["production_stages"]:
            assert any(
                record["discovery_evidence"] is not None
                for record in prediction["records"]
            )
        if row["stratum"] == "calibration":
            for record in prediction["records"]:
                truth = json.loads(
                    (repair / "corpus" / record["record_id"])
                    .with_suffix(".truth.json")
                    .read_text(encoding="utf-8")
                )
                scored_supports = {
                    support["component_id"]: support["support_bounds_cm1"]
                    for support in row["scored_truth_supports"]
                    if support["record_id"] == record["record_id"]
                }
                for truth_component in truth["components"]:
                    if record["components"]:
                        nearest = min(
                            record["components"],
                            key=lambda component: abs(
                                component["center_cm1"]
                                - truth_component["center_cm1"]
                            ),
                        )
                        assert (
                            scored_supports[truth_component["component_id"]]
                            == nearest["region_bounds_cm1"]
                        )
                for component in record["components"]:
                    assert component["supported_before_truth"] == (
                        component["support_reasons"] == []
                    )
        assert row["truth_component_denominator"] == sum(
            row["truth_components_per_record"]
        )
        assert (
            row["matched_component_count"] + row["missed_component_count"]
            == row["truth_component_denominator"]
        )
        assert (
            row["matched_component_count"] + row["extra_claim_count"]
            == row["prediction_component_denominator"]
        )
    assessment_rejections = [
        row for row in results["cases"]
        if "assessment" in row["production_stages"]
        and row["final_fit_count"] == 0
        and row["admitted_count"] > 0
    ]
    for row in assessment_rejections:
        prediction = json.loads(
            (repair / "predictions" / f"{row['case_id']}.json").read_text(
                encoding="utf-8"
            )
        )
        assert all(
            record["status"] in ("no_candidate", "no_eligible_model")
            and record["reasons"] != ["production_no_final_fit"]
            for record in prediction["records"]
            if record["status"] != "source_admission_failed"
        )

    if summary["candidate_status"] == "not_opened_calibration_block":
        assert not (repair / "candidate-decision.json").exists()
        assert not (repair / "holdout-results.json").exists()
    else:
        assert (repair / "candidate-decision.json").is_file()
        assert (repair / "holdout-results.json").is_file()

    before = {
        path.relative_to(repair): path.read_bytes()
        for path in repair.rglob("*") if path.is_file()
    }
    assert run_general_sers_validation(root) == summary
    assert before == {
        path.relative_to(repair): path.read_bytes()
        for path in repair.rglob("*") if path.is_file()
    }


def test_completed_repair_rejects_config_and_artifact_mutation(
    repaired_validation: Path,
    tmp_path: Path,
) -> None:
    from sers_core.general_sers_validation import (
        GeneralSersValidationError, run_general_sers_validation,
    )

    root = tmp_path / "mutation-root"
    shutil.copytree(repaired_validation, root)
    summary_path = root / "v2" / "validation-summary.json"
    original = summary_path.read_bytes()
    summary_path.write_bytes(original.replace(b'"status":', b'"tampered_status":'))
    with pytest.raises(ValueError, match="hash|identity|immutable"):
        run_general_sers_validation(root)
    summary_path.write_bytes(original)

    freeze_path = root / "v2" / "pre-analysis-freeze.json"
    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    first_case = next(iter(freeze["runtime_config_identities"]))
    freeze["runtime_config_identities"][first_case]["runtime_config_sha256"] = "f" * 64
    body = {key: value for key, value in freeze.items() if key != "content_sha256"}
    freeze["content_sha256"] = hashlib.sha256(
        json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    freeze_path.write_text(
        json.dumps(freeze, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="config|freeze|identity"):
        run_general_sers_validation(root)

    fitter_root = tmp_path / "fitter-mutation-root"
    shutil.copytree(repaired_validation, fitter_root)
    fitter_freeze_path = fitter_root / "v2" / "pre-analysis-freeze.json"
    fitter_freeze = json.loads(fitter_freeze_path.read_text(encoding="utf-8"))
    fitter_freeze["source_identities"]["sers_core.fitters"] = "f" * 64
    fitter_body = {
        key: value
        for key, value in fitter_freeze.items()
        if key != "content_sha256"
    }
    fitter_freeze["content_sha256"] = hashlib.sha256(
        json.dumps(fitter_body, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    fitter_freeze_path.write_text(
        json.dumps(fitter_freeze, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    def relink(path: Path, field: str, value: str) -> str:
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload[field] = value
        payload.pop("content_sha256")
        digest = hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        payload["content_sha256"] = digest
        path.write_text(
            json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n",
            encoding="utf-8",
        )
        return digest

    support_digest = relink(
        fitter_root / "v2" / "support-freeze-receipt.json",
        "pre_analysis_freeze_sha256", fitter_freeze["content_sha256"],
    )
    fitter_summary_path = fitter_root / "v2" / "validation-summary.json"
    relink(fitter_summary_path, "freeze_sha256", fitter_freeze["content_sha256"])
    relink(fitter_summary_path, "support_freeze_sha256", support_digest)

    with pytest.raises(GeneralSersValidationError) as caught:
        run_general_sers_validation(fitter_root)
    assert caught.value.reason == "source_identity_mismatch"
    assert not (fitter_root / "v3").exists()

def test_envelope_loader_rejects_mutually_incompatible_siblings(tmp_path: Path) -> None:
    from sers_core.general_sers_corpus import generate_general_sers_corpus
    from sers_core.general_sers_validation import load_general_sers_support_envelope

    corpus = tmp_path / "generated"
    manifest = generate_general_sers_corpus(corpus, manifest_only=True)
    (tmp_path / "corpus-manifest.json").write_bytes(
        (corpus / "corpus-manifest.json").read_bytes()
    )

    def hashed(payload: dict[str, object]) -> dict[str, object]:
        body = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return {**payload, "content_sha256": hashlib.sha256(body).hexdigest()}

    protocol = hashed(
        {
            "schema_version": "general-sers-calibration/v2",
            "corpus_manifest_sha256": manifest.content_sha256,
        }
    )
    (tmp_path / "calibration-protocol.json").write_text(
        json.dumps(protocol, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    envelope = hashed(
        {
            "schema_version": "general-sers-support/v1",
            "protocol_sha256": protocol["content_sha256"],
            "corpus_manifest_sha256": manifest.content_sha256,
            "eligible_component_counts": [1],
            "eligible_baselines": ["arpls"],
            "eligible_noise_identities": ["independent_first_difference_mad"],
            "minimum_snr": 10.0,
            "minimum_samples_across_fwhm": 8.0,
            "minimum_edge_distance_fwhm": 2.0,
            "minimum_separation_larger_fwhm": 1.5,
            "maximum_spacing_ratio": 1.05,
            "required_assessment_status": "eligible",
            "required_uncertainty_kind": "conditional_local",
            "excluded_flags": ["edge"],
        }
    )
    envelope_path = tmp_path / "support-envelope.json"
    envelope_path.write_text(
        json.dumps(envelope, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    assert load_general_sers_support_envelope(envelope_path).protocol_sha256 == protocol["content_sha256"]

    incompatible = hashed(
        {
            "schema_version": "general-sers-calibration/v2",
            "corpus_manifest_sha256": "f" * 64,
        }
    )
    (tmp_path / "calibration-protocol.json").write_text(
        json.dumps(incompatible, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="identity"):
        load_general_sers_support_envelope(envelope_path)


def test_protocol_wilson_attainability_boundaries() -> None:
    from sers_core.nir_publication_recovery_rates import wilson
    from sers_core.nir_publication_recovery_types import MetricDenominator

    assert wilson(MetricDenominator("one", 1, 1), 0.95) == pytest.approx(
        (0.20654931437723745, 1.0)
    )
    assert wilson(MetricDenominator("55-of-60", 55, 60), 0.95) == pytest.approx(
        (0.8193105798166558, 0.9638795433982692)
    )
    assert wilson(MetricDenominator("54-of-60", 54, 60), 0.95)[0] == pytest.approx(
        0.7985053527602123
    )
    assert wilson(MetricDenominator("60-of-60", 60, 60), 0.95)[0] == pytest.approx(
        0.9398281478579101
    )
    assert wilson(MetricDenominator("null", 0, 60), 0.95)[1] == pytest.approx(
        0.06017185214208986
    )


def test_validation_uses_only_production_recommendations_and_final() -> None:
    import inspect
    import sers_core.general_sers_validation as validation

    source = inspect.getsource(validation)
    assert "analyst_override" not in source
    assert "fit_publication_region(" not in source


def test_recognized_source_transition_routes_without_mutating_prior_version(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sers_core.general_sers_validation as validation

    output = tmp_path / "validation"
    rejected = output / "v2"
    rejected.mkdir(parents=True)
    original = b'{"rejected":"immutable"}\n'
    (rejected / "validation-summary.json").write_bytes(original)

    def source_transition(path: Path) -> dict[str, object]:
        assert path == rejected
        raise validation.GeneralSersValidationError(
            "source_version_transition", "recognized test transition"
        )

    monkeypatch.setattr(validation, "_validate_repair", source_transition)
    assert validation._select_repair_root(output) == output / "v3"
    assert (rejected / "validation-summary.json").read_bytes() == original

def test_public_runner_rejects_tampered_completed_evidence_in_place(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sers_core.general_sers_validation as validation

    output = tmp_path / "tampered"
    v2 = output / "v2"
    v2.mkdir(parents=True)
    original = b'{"tampered":true}\n'
    (v2 / "validation-summary.json").write_bytes(original)
    monkeypatch.setattr(
        validation,
        "generate_general_sers_corpus",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("tampering must not start another experiment")
        ),
    )
    with pytest.raises(ValueError, match="artifact|hash|immutable"):
        validation.run_general_sers_validation(output)
    assert not (output / "v3").exists()
    assert (v2 / "validation-summary.json").read_bytes() == original


@pytest.mark.parametrize(
    ("artifact_name", "field_name"),
    (
        ("validation-summary.json", "protocol_sha256"),
        ("validation-summary.json", "manifest_sha256"),
        ("support-freeze-receipt.json", "calibration_protocol_sha256"),
        (
            "support-freeze-receipt.json",
            "development_calibration_results_sha256",
        ),
    ),
)
def test_static_replay_links_block_source_transition(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    artifact_name: str,
    field_name: str,
) -> None:
    import sers_core.general_sers_validation as validation
    from sers_core.general_sers_corpus_types import (
        GeneralSersCase,
        GeneralSersCorpusManifest,
    )

    case = GeneralSersCase(
        "calibration-estimator-control",
        "calibration",
        200_000,
        (("shape", "control"),),
        ("cases/calibration/calibration-estimator-control/SPOTA1/a.asc",),
    )
    manifest = GeneralSersCorpusManifest(
        "general-sers-corpus/v2", "a" * 64, (case,), (), "b" * 64
    )
    current_validation_sha = hashlib.sha256(
        Path(validation.__file__).read_bytes()
    ).hexdigest()
    estimator_identity = {
        "source_identities": {
            "sers_core.general_sers_support": "c" * 64,
        },
        "content_sha256": "d" * 64,
    }
    config_identity = {"identity": "frozen"}
    artifacts = {
        "calibration-protocol.json": {
            "content_sha256": "1" * 64,
            "corpus_manifest_sha256": manifest.content_sha256,
            "estimator_identity": estimator_identity,
        },
        "pre-analysis-freeze.json": {
            "content_sha256": "2" * 64,
            "generator_sha256": "0" * 64,
            "protocol_sha256": "1" * 64,
            "corpus_manifest_sha256": manifest.content_sha256,
            "source_identities": {
                "sers_core.general_sers_support": "c" * 64,
                "sers_core.general_sers_validation": current_validation_sha,
            },
            "runtime_config_identities": {case.case_id: config_identity},
        },
        "development-calibration-results.json": {
            "content_sha256": "3" * 64,
            "cases": [
                {
                    "case_id": case.case_id,
                    "config_identity": config_identity,
                    "prediction_sha256": "6" * 64,
                }
            ],
        },
        "support-freeze-receipt.json": {
            "content_sha256": "4" * 64,
            "pre_analysis_freeze_sha256": "2" * 64,
            "calibration_protocol_sha256": "1" * 64,
            "development_calibration_results_sha256": "3" * 64,
        },
        "validation-summary.json": {
            "content_sha256": "5" * 64,
            "manifest_sha256": manifest.content_sha256,
            "protocol_sha256": "1" * 64,
            "freeze_sha256": "2" * 64,
            "results_sha256": "3" * 64,
            "support_freeze_sha256": "4" * 64,
            "holdout_opened": False,
            "candidate_decision_sha256": None,
            "holdout_results_sha256": None,
            "support_envelope_sha256": None,
        },
        "calibration-estimator-control.json": {"content_sha256": "6" * 64},
    }
    artifacts[artifact_name][field_name] = "f" * 64
    monkeypatch.setattr(validation, "_load_manifest", lambda path: manifest)
    monkeypatch.setattr(
        validation,
        "_read_self_hashed",
        lambda path: artifacts[path.name],
    )
    monkeypatch.setattr(validation, "_runtime_config", lambda path: object())
    monkeypatch.setattr(
        validation,
        "general_sers_estimator_identity",
        lambda config: estimator_identity,
    )
    with pytest.raises(ValueError, match="identity mismatch"):
        validation._validate_repair(tmp_path)


def test_independent_truth_area_uses_actual_selected_support() -> None:
    from sers_core.general_sers_corpus import _component_truth, _truth_area_on_support

    parameters = {
        "shape": "estimator_control_pseudo_voigt",
        "height": 100.0,
        "center_cm1": 100.0,
        "width_parameter_cm1": 3.0,
        "eta": 0.4,
        "gaussian_sigma_cm1": 1.5,
        "lorentz_gamma_cm1": 1.5,
    }
    generated = _component_truth(parameters, (60.0, 140.0), (80.0, 120.0))
    scored = _truth_area_on_support(generated, (90.0, 110.0))
    assert scored < generated["fixed_support_area"]


def test_holdout_gate_requires_control_and_realistic_interval_metrics() -> None:
    from sers_core.general_sers_validation import REQUIRED_HOLDOUT_METRICS

    assert REQUIRED_HOLDOUT_METRICS == {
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


def test_success_publication_is_byte_identical_and_no_replace(tmp_path: Path) -> None:
    from sers_core.general_sers_validation import _publish_accepted_evidence

    run_root = tmp_path / "run"
    run_root.mkdir()
    payloads = {
        "calibration-protocol.json": b"protocol\n",
        "corpus-manifest.json": b"manifest\n",
        "support-envelope.json": b"envelope\n",
    }
    for name, data in payloads.items():
        (run_root / name).write_bytes(data)
    package_root = tmp_path / "package" / "v2"
    _publish_accepted_evidence(run_root, package_root)
    assert {
        name: (package_root / name).read_bytes() for name in payloads
    } == payloads
    (run_root / "support-envelope.json").write_bytes(b"changed\n")
    with pytest.raises(ValueError, match="different bytes"):
        _publish_accepted_evidence(run_root, package_root)


def test_shared_support_builder_matches_real_fit_geometry() -> None:
    from tests.nir_publication_fitting_fixture import build_fitting_request
    from sers_core import pipeline
    from sers_core.general_sers_support import build_general_sers_support_observation

    request = build_fitting_request()
    result = pipeline.fit_publication_region(request)[0]
    variant = next(
        item for item in result.variants
        if item.fit is not None and item.quantities is not None and item.assessment is not None
    )
    observation = build_general_sers_support_observation(
        variant.fit,
        variant.quantities,
        request.region,
        request.candidates,
        variant.assessment,
        request.config,
    )
    assert variant.fit.background_method is None
    assert dict(variant.fit.baseline_provenance)["method"] == "arpls"
    assert observation.component_count == len(variant.fit.components)
    assert observation.baseline_method == "arpls"
    assert observation.noise_identity == "independent_first_difference_mad"
    assert observation.assessment_eligible == variant.assessment.eligible
    assert observation.uncertainty_kind == variant.quantities.uncertainty_kind
    assert observation.samples_across_fwhm > 0.0
    assert observation.spacing_ratio >= 1.0


def test_estimator_identity_ignores_labels_but_binds_behavior(tmp_path: Path) -> None:
    from dataclasses import replace
    from sers_core.general_sers_support import general_sers_estimator_identity
    from sers_core.general_sers_validation import _runtime_config

    config = _runtime_config(tmp_path / "case-a")
    identity = general_sers_estimator_identity(config)
    relabeled = replace(
        config,
        base_dir=str(tmp_path / "case-b"),
        profile_source_kind="file",
        profile_base_id="different-label",
        verbose=not config.verbose,
        io_workers=config.io_workers + 1,
    )
    assert general_sers_estimator_identity(relabeled) == identity
    assert general_sers_estimator_identity(
        replace(config, fit_attempts=config.fit_attempts + 1)
    ) != identity
    assert general_sers_estimator_identity(
        replace(config, refinement_iterations=config.refinement_iterations + 1)
    ) != identity
    assert general_sers_estimator_identity(
        replace(config, center_max_deviation=config.center_max_deviation + 1.0)
    ) != identity
    assert json.loads(json.dumps(identity)) == identity
    assert identity["selection_policy"] == {
        "selection_rule": "production_suggested_regions_and_returned_candidate_ids",
        "selected_count_policy": "assessment_policy_for_selected_peaks",
        "accepted_decision_origins": ["analyst_accept"],
        "required_choice": "recommendation",
        "accepted_region_origins": ["automatic"],
    }


def test_validation_config_matches_delivered_gui_budgets(tmp_path: Path) -> None:
    from sers_core.general_sers_validation import _runtime_config

    config = _runtime_config(tmp_path / "case")
    assert config.assessment_fit_attempts == 2
    assert config.assessment_fit_maxfev == 1200
    assert config.assessment_fit_tolerance == 1e-8
    assert config.fit_attempts == 6
    assert config.fit_maxfev == 6000
    assert config.random_seed == 0


def test_shared_support_builder_withholds_missing_provenance_and_likelihood() -> None:
    from dataclasses import replace
    from tests.nir_publication_fitting_fixture import build_fitting_request
    from sers_core import pipeline
    from sers_core.general_sers_support import build_general_sers_support_observation

    request = build_fitting_request()
    result = pipeline.fit_publication_region(request)[0]
    variant = next(
        item for item in result.variants
        if item.fit is not None and item.quantities is not None and item.assessment is not None
    )
    missing = build_general_sers_support_observation(
        replace(variant.fit, baseline_provenance=()),
        variant.quantities,
        request.region,
        request.candidates,
        variant.assessment,
        request.config,
    )
    wrong_likelihood = build_general_sers_support_observation(
        replace(variant.fit, likelihood="unsupported_likelihood"),
        variant.quantities,
        request.region,
        request.candidates,
        variant.assessment,
        request.config,
    )
    assert missing.baseline_method == "unavailable"
    assert wrong_likelihood.noise_identity == "unavailable"


def test_support_policy_binds_global_voltage_matrix_context() -> None:
    from sers_core.general_sers_corpus_types import GeneralSersSupportEnvelope
    from sers_core.general_sers_validation import evaluate_general_sers_support

    envelope = GeneralSersSupportEnvelope(
        schema_version="general-sers-support/v2",
        protocol_sha256="1" * 64,
        corpus_manifest_sha256="2" * 64,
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
        excluded_flags=("edge",),
        content_sha256="3" * 64,
        required_fit_strategy="global_voltage_set",
        required_shared_parameter_scope=("sigma_cm1", "eta"),
        eligible_model_families=("pseudo_voigt",),
        minimum_distinct_potentials=3,
        minimum_objective_rows=3,
        calibrated_truth_snr_range=(16.0, 34.0),
    )
    supported = _observation(
        fit_strategy="global_voltage_set",
        shared_parameter_scope=("sigma_cm1", "eta"),
        model_family="pseudo_voigt",
        matrix_objective_row_count=3,
        matrix_distinct_potential_count=3,
    )
    assert evaluate_general_sers_support(supported, envelope).status == "supported"
    individual = _observation(
        fit_strategy="individual",
        shared_parameter_scope=(),
        model_family="pseudo_voigt",
        matrix_objective_row_count=0,
        matrix_distinct_potential_count=0,
    )
    validity = evaluate_general_sers_support(individual, envelope)
    assert validity.status == "withheld"
    assert len(validity.reasons) == len(set(validity.reasons))
    assert "estimator_strategy_outside_frozen_support" in validity.reasons
    assert "distinct_potentials_below_frozen_minimum" in validity.reasons


def test_validation_config_keeps_true_gui_discovery_defaults(tmp_path: Path) -> None:
    from sers_core.config import built_in_acquisition_profile
    from sers_core.general_sers_validation import _runtime_config

    expected = built_in_acquisition_profile()
    actual = _runtime_config(
        tmp_path / "cases" / "calibration" / "calibration-realistic-core" / "C00"
    )
    assert actual.acquisition_profile.discovery == expected.discovery
    assert (
        actual.acquisition_profile.region_search.minimum_region_points
        == expected.region_search.minimum_region_points
    )


def test_pretruth_withholding_counts_missing_predictions() -> None:
    from sers_core.general_sers_validation import _withheld_before_truth_count

    assert _withheld_before_truth_count(
        [
            {"components": []},
            {"components": [{"supported_before_truth": False}]},
            {"components": [{"supported_before_truth": True}]},
        ]
    ) == 2
