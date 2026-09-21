import copy
from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import stat
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from scipy.special import gammaincc
import sers_core.reporting as reporting
from sers_core.assessment_reporting import _redact_paths

from sers_core.config import (
    AnalysisConfig,
    acquisition_profile_sha256,
    analysis_plan_content_sha256,
    build_analysis_plan_draft,
    built_in_acquisition_profile,
    resolve_analysis_plan,
    validate_acquisition_profile,
)
from sers_core.pipeline import _staged_preprocessing_provenance
from sers_core.reporting import (
    AReference,
    AReferenceBundle,
    REPORT_MANIFEST_SCHEMA_VERSION,
    SERS_A_EVIDENCE_PROJECTION_SCHEMA,
    SERS_A_RESULT_PROJECTION_SCHEMA,
    a_reference_sha256,
    LegacyReportManifestView,
    ReportPublicationError,
    all_data_summary_to_png,
    build_a_evidence_reference,
    build_a_references,
    build_a_result_reference,
    load_report_manifest,
    validate_a_evidence_reference,
    validate_a_result_reference,
    write_report_manifest,
)
from sers_core.types import (
    AdmissionLedgerExclusion,
    AdmissionLedgerRecord,
    AdmissionLedgerSnapshot,
    AggregateSlopeResult,
    AnalysisResult,
    BaselineChallengeSpec,
    CandidateSet,
    CenterCovariance,
    CenterCovarianceOrderEntry,
    ComponentRecommendation,
    FinalRegionDecision,
    FitResult,
    ModelAssessment,
    ModelChoice,
    MatrixFitProvenance,
    ParameterUncertainty,
    PeakCandidate,
    PeakObservation,
    PeakComponentFit,
    ProducerAdmissionBinding,
    RegionAnalysisResult,
    ResidualDiagnostics,
    SelectedRegion,
    SpectralRecord,
    SlopeCovariance,
    SlopeCovarianceOrderEntry,
    SpotSlopeResult,
    VoltageMatrixQCCell,
    VoltageMatrixRow,
    VoltageSetMatrix,
    canonical_json_bytes as frozen_json_bytes,
    freeze_json_mapping,
    native_record_content_sha256,
)


def _staged_reporting_result(
    source_path: str,
    *,
    provider_version: str = "1.2.1",
    component_center: float = 2228.0,
) -> AnalysisResult:
    base_profile = built_in_acquisition_profile()
    baseline = replace(base_profile.discovery.baseline, provider_version=provider_version)
    challengers = BaselineChallengeSpec(
        enabled=True,
        methods=("iarpls", "snip"),
        center_drift_cm1=1.0,
        width_relative_drift=0.25,
        count_mismatch_is_sensitive=True,
    )
    profile = validate_acquisition_profile(
        replace(
            base_profile,
            discovery=replace(
                base_profile.discovery,
                baseline=baseline,
                challengers=challengers,
            ),
        )
    )
    region = SelectedRegion(
        "region-a",
        (2210.0, 2250.0),
        (),
        "cli_plan",
        "Generic two-component region.",
    )
    choices = (
        ModelChoice("pseudo_voigt", 1),
        ModelChoice("asymmetric_pseudo_voigt", 1),
        ModelChoice("pseudo_voigt", 2),
        ModelChoice("asymmetric_pseudo_voigt", 2),
    )
    residual = ResidualDiagnostics(0.0, 1.0, 0.1, 2.0, 0, ("white_residuals",))
    assessments = tuple(
        ModelAssessment(
            choice=choice,
            record_count=1,
            n_points=80,
            n_parameters=6 if choice.component_count == 1 else 12,
            neg2_log_likelihood=10.0 + index,
            aic=20.0 + index,
            aicc=21.0 + index,
            bic=22.0 + index,
            covariance_condition=10.0,
            eligible=index == 2,
            rejection_reasons=() if index == 2 else ("not_selected",),
            residuals=(residual,),
        )
        for index, choice in enumerate(choices)
    )
    choice = choices[2]
    recommendation = ComponentRecommendation(
        region.region_id,
        "recommended",
        choice,
        assessments,
        "Two components are supported.",
    )
    decision = FinalRegionDecision(
        region.region_id,
        choice,
        "cli_auto_unambiguous",
        None,
        "fixture",
        "2026-08-28T00:00:00Z",
    )
    plan = resolve_analysis_plan(
        build_analysis_plan_draft(
            lifecycle="assessed",
            acquisition_profile=profile,
            candidates=CandidateSet(
                search_range_cm1=profile.region_search.search_range_cm1,
                candidates=(),
                config=profile.discovery,
                record_ids=("source-a",),
            ),
            selected_regions=(region,),
            recommendations=(recommendation,),
            partial_decisions=(decision,),
            preprocessing_provenance={
                "profile_sha256": acquisition_profile_sha256(profile),
                "normalization": "minmax",
                "baseline_sensitivity": {
                    "providers": ["iarpls", "snip"],
                    "status": "stable",
                },
            },
        )
    )
    components = (
        PeakComponentFit(
            "component-a",
            None,
            100.0,
            component_center,
            2.0,
            0.3,
            None,
            4.7,
            (ParameterUncertainty("center_cm1", 0.1),),
        ),
        PeakComponentFit(
            "component-b",
            None,
            70.0,
            2240.0,
            2.5,
            0.5,
            None,
            5.9,
            (ParameterUncertainty("center_cm1", 0.2),),
        ),
    )
    fit = FitResult(
        filepath=source_path,
        region_id=region.region_id,
        region_bounds_cm1=region.bounds_cm1,
        model_family="pseudo_voigt",
        components=components,
        parameter_order=("component-a.height", "component-a.center_cm1"),
        covariance=None,
        success=True,
        error=None,
        voltage=-0.5,
        spot_folder="spot-a",
        rmse=0.2,
        r2_like=0.99,
        aicc=21.0,
        bic=22.0,
        background_method="arpls",
        baseline_provenance=(
            ("provider", "pybaselines"),
            ("provider_version", provider_version),
            ("challengers", ("iarpls", "snip")),
        ),
        x_roi=np.linspace(2210.0, 2250.0, 81),
        y_roi=np.ones(81),
        fitted_y=np.ones(81),
    )
    record = SpectralRecord(
        source_path,
        datetime(2026, 8, 28, tzinfo=timezone.utc),
        -0.5,
        1,
        "spot-a",
        "a",
        np.asarray([2210.0, 2250.0]),
        np.asarray([1.0, 2.0]),
    )
    return AnalysisResult(
        records=[record],
        raw_records=[record],
        draft=None,
        plan=plan,
        region_results=[
            RegionAnalysisResult(
                region,
                recommendation,
                decision,
                [fit],
                {"residual_provenance": {"method": "standardized"}},
            )
        ],
        diagnostics={"message": "D:/outside/private/file.asc"},
    )


def _global_reporting_result(source_path: str, *, interval_available: bool = True) -> AnalysisResult:
    result = _staged_reporting_result(source_path)
    candidates = tuple(
        PeakCandidate(
            candidate_id, center, 10.0, 4.0, 1, 1, 1.0,
            (PeakObservation("source-a", index, center, 10.0, 4.0, center - 2.0, center + 2.0, None),),
        )
        for index, (candidate_id, center) in enumerate((("candidate-a", 2228.0), ("candidate-b", 2240.0)))
    )
    selected_region = replace(
        result.region_results[0].region, candidate_ids=tuple(item.candidate_id for item in candidates),
    )
    matrix_id, matrix_input, assessment_input = "1" * 64, "2" * 64, "3" * 64
    rows = (
        VoltageMatrixRow(matrix_id, "spot-a", -0.5, "record-a", "D:/dataset/a.asc", "included_global"),
        VoltageMatrixRow(matrix_id, "spot-a", 0.0, "record-b", "D:/dataset/b.asc", "included_global"),
        VoltageMatrixRow(matrix_id, "spot-a", 0.5, "record-c", "D:/dataset/c.asc", "included_global"),
    )
    arrays = np.asarray([[1.0, 2.0], [1.0, 2.0], [1.0, 2.0]])
    matrix = VoltageSetMatrix(
        matrix_id, matrix_input, "region-a", (2210.0, 2250.0), "D:/dataset", selected_region.candidate_ids, rows, (),
        tuple(VoltageMatrixQCCell(matrix_id, "spot-a", value, "observed", (row.record_id,)) for value, row in zip((-0.5, 0.0, 0.5), rows)),
        "global_eligible", (), arrays, arrays + 1.0, np.ones_like(arrays), np.ones_like(arrays, dtype=bool),
    )
    covariance_order = tuple(
        CenterCovarianceOrderEntry(matrix_id, row.spot_id, row.voltage_hex, row.record_id, "candidate-a", "component-a")
        for row in rows
    )
    center_covariance = CenterCovariance(
        np.asarray([[0.04, 0.01, 0.0], [0.01, 0.05, 0.01], [0.0, 0.01, 0.04]]), covariance_order,
        "winning_full_native_grid_weighted_jacobian", "dense_pinv_normal_matrix", 12.0,
    )
    provenance = MatrixFitProvenance(
        matrix_id, matrix_input, assessment_input, "pseudo_voigt_2", "fit_success", "recommended",
        tuple(row.identity for row in rows), center_covariance, center_covariance.method, center_covariance.source, True,
        center_covariance.scalar_identity,
    )
    assessment = replace(
        result.region_results[0].recommendation.assessments[2],
        record_count=3, n_points=6, n_parameters=2, neg2_log_likelihood=9.0,
        aic=13.0, aicc=17.0, bic=12.58, chi2=5.0, chi2_dof=4,
        reduced_chi2=1.25, chi2_p_value=None, fit_status="fit_success",
        matrix_fit_provenance=(provenance,),
    )
    recommendation = replace(
        result.region_results[0].recommendation,
        assessments=(assessment, result.region_results[0].recommendation.assessments[3]),
        assessment_input_sha256=assessment_input,
    )
    if interval_available:
        spot_slope = SpotSlopeResult(
            "region-a", matrix_id, "pseudo_voigt_2", "candidate-a", "component-a", "spot-a",
            "slope_included", "correlated_gls", 3, 2.5, 0.2, (2.1, 2.9),
            "local-linear correlated-covariance 95% interval", None,
        )
        aggregate = AggregateSlopeResult(
            "region-a", "candidate-a", "component-a", "aggregate_slope_single_spot",
            "random_effects_spot_slopes", 1, 1, 2.5, 0.2, (2.1, 2.9),
            "local-linear correlated-covariance 95% interval", None, None,
        )
        slope_covariance = SlopeCovariance(
            np.asarray([[0.04]]),
            (SlopeCovarianceOrderEntry("region-a", matrix_id, "pseudo_voigt_2", "candidate-a", "component-a", "spot-a"),),
            "center_covariance_gls_propagation", "local-linear correlated-covariance 95% interval",
        )
    else:
        spot_slope = SpotSlopeResult(
            "region-a", matrix_id, "pseudo_voigt_2", "candidate-a", "component-a", "spot-a",
            "slope_ci_unavailable", "correlated_gls", 3, 2.5, None, None, None,
            "center_covariance_unavailable",
        )
        aggregate = AggregateSlopeResult(
            "region-a", "candidate-a", "component-a", "aggregate_slope_ci_unavailable",
            "random_effects_spot_slopes", 1, 1, 2.5, None, None, None,
            "correlated_covariance_unavailable", None,
        )
        slope_covariance = None
    region_result = replace(
        result.region_results[0], region=selected_region, recommendation=recommendation,
        fits=tuple(
            replace(fit, components=tuple(
                replace(component, candidate_id=candidate.candidate_id)
                for component, candidate in zip(fit.components, candidates)
            ))
            for fit in result.region_results[0].fits
        ),
        voltage_matrices=(matrix,), spot_slopes=(spot_slope,),
        slope_covariance=slope_covariance, aggregate_slopes=(aggregate,),
    )
    plan = replace(
        result.plan,
        candidates=replace(result.plan.candidates, candidates=candidates),
        selected_regions=(selected_region,), recommendations=(recommendation,),
        preprocessing_provenance=freeze_json_mapping({
            **reporting._plain_json(result.plan.preprocessing_provenance),
            "legacy_requested_choice": {"component_count": 2},
        }),
    )
    plan = replace(plan, content_sha256=analysis_plan_content_sha256(plan))
    return replace(result, plan=plan, region_results=(region_result,))


def _a_reference_result(source_path: str) -> AnalysisResult:
    result = _staged_reporting_result(source_path)
    record = result.raw_records[0]
    raw = b"header\r\n2210 1\r\n2250 2\r\n"
    binding = ProducerAdmissionBinding(
        record_id=record.filepath,
        raw_bytes_sha256=hashlib.sha256(raw).hexdigest(),
        raw_byte_length=len(raw),
        native_content_schema="spectral-record-content/v1",
        native_content_sha256=native_record_content_sha256(record),
    )
    record.admission_binding = binding
    profile = result.plan.acquisition_profile
    preprocessing = _staged_preprocessing_provenance(AnalysisConfig(
        base_dir=str(Path(source_path).parent),
        acquisition_profile=profile,
        acquisition_profile_sha256=acquisition_profile_sha256(profile),
        profile_source_kind="built_in",
        profile_base_id="nir-cn-v1",
        spectrum_normalization="minmax",
        assessment_fit_attempts=2,
        assessment_fit_maxfev=100,
        fit_attempts=2,
        fit_maxfev=100,
        verbose=False,
    ))
    plan = replace(
        result.plan,
        candidates=replace(result.plan.candidates, record_ids=(record.filepath,)),
        preprocessing_provenance=freeze_json_mapping(preprocessing),
    )
    plan = replace(plan, content_sha256=analysis_plan_content_sha256(plan))
    context = freeze_json_mapping({
        "schema": "sers-a-producer-context/v1",
        "producer_policy_version": "sers-a-producer-policy/v1",
        "native_content_schema": "spectral-record-content/v1",
        "source_record_ids": [record.filepath],
        "source_bindings": [{
            "record_id": binding.record_id,
            "raw_bytes_sha256": binding.raw_bytes_sha256,
            "raw_byte_length": binding.raw_byte_length,
            "native_content_schema": binding.native_content_schema,
            "native_content_sha256": binding.native_content_sha256,
        }],
        "profile_sha256": acquisition_profile_sha256(profile),
        "profile_source_kind": "built_in",
        "profile_base_id": "nir-cn-v1",
    })
    input_admission = AdmissionLedgerSnapshot(
        schema_version="sers-a-admission-ledger/v1",
        discovered_record_ids=(record.filepath,),
        admitted=(AdmissionLedgerRecord(record.filepath, binding),),
        excluded=(),
        selected_record_ids=(record.filepath,),
    )
    return replace(
        result,
        plan=plan,
        records=(record,),
        raw_records=(record,),
        producer_context=context,
        input_admission=input_admission,
        diagnostics={"record_count": 1, "region_count": 1, "fit_count": 1, "success_count": 1},
    )


class StagedReportingV2Tests(unittest.TestCase):
    def test_reference_hash_preserves_json_object_and_array_types(self) -> None:
        mapping = {"nested": {"first": 1, "second": 2}}
        pairs = {"nested": [["first", 1], ["second", 2]]}
        object_hash = a_reference_sha256(SERS_A_RESULT_PROJECTION_SCHEMA, mapping)
        self.assertNotEqual(
            object_hash,
            a_reference_sha256(SERS_A_RESULT_PROJECTION_SCHEMA, pairs),
        )
        self.assertEqual(
            object_hash,
            a_reference_sha256(SERS_A_RESULT_PROJECTION_SCHEMA, freeze_json_mapping(mapping)),
        )
        expected = {
            "domain": "sers-reviewed-result/a/v1",
            "projection": mapping,
        }
        self.assertEqual(
            object_hash,
            hashlib.sha256(json.dumps(
                expected, sort_keys=True, separators=(",", ":"),
                ensure_ascii=False, allow_nan=False,
            ).encode("utf-8")).hexdigest(),
        )

    def test_a_reference_projection_is_closed_and_domain_separated(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            result = _a_reference_result(str(Path(tmpdir) / "source.asc"))
            bundle = build_a_references(result)

            self.assertEqual(
                bundle.result_ref.schema_version,
                SERS_A_RESULT_PROJECTION_SCHEMA,
            )
            self.assertEqual(
                bundle.evidence_ref.schema_version,
                SERS_A_EVIDENCE_PROJECTION_SCHEMA,
            )
            self.assertNotEqual(
                bundle.result_ref.sha256,
                bundle.evidence_ref.sha256,
            )
            reordered_projection = dict(
                reversed(tuple(bundle.result_ref.to_dict()["projection"].items()))
            )
            reordered = AReference(
                SERS_A_RESULT_PROJECTION_SCHEMA,
                bundle.result_ref.sha256,
                reordered_projection,
            )
            self.assertEqual(reordered.sha256, bundle.result_ref.sha256)
            result_projection = bundle.result_ref.to_dict()["projection"]
            evidence_projection = bundle.evidence_ref.to_dict()["projection"]
            self.assertNotIn("content_sha256", result_projection)
            self.assertNotIn("decided_by", result_projection)
            self.assertIn("content_sha256", evidence_projection["plan"])
            self.assertIn("final_decisions", evidence_projection["plan"])
            self.assertIs(
                validate_a_result_reference(bundle.result_ref),
                bundle.result_ref,
            )
            self.assertIs(
                validate_a_evidence_reference(bundle.evidence_ref),
                bundle.evidence_ref,
            )

            swapped = copy.deepcopy(bundle.result_ref.to_dict())
            swapped["projection"]["working_records"].append(
                copy.deepcopy(swapped["projection"]["working_records"][0])
            )
            swapped["sha256"] = a_reference_sha256(
                SERS_A_RESULT_PROJECTION_SCHEMA,
                swapped["projection"],
            )
            with self.assertRaises(ValueError):
                validate_a_result_reference(swapped)

            unknown = copy.deepcopy(bundle.result_ref.to_dict())
            unknown["projection"]["unexpected"] = True
            unknown["sha256"] = a_reference_sha256(
                SERS_A_RESULT_PROJECTION_SCHEMA,
                unknown["projection"],
            )
            with self.assertRaisesRegex(ValueError, "unknown field"):
                validate_a_result_reference(unknown)

    def test_frozen_pair_arrays_remain_arrays_and_source_datetime_keeps_isoformat(self) -> None:
        frozen = freeze_json_mapping({
            "ordered_pairs": [("first", 1), ("second", 2)],
        })
        plain = reporting._a_plain(frozen, "frozen")
        self.assertEqual(
            plain,
            {"ordered_pairs": [["first", 1], ["second", 2]]},
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            result = _a_reference_result(str(Path(tmpdir) / "source.asc"))
            reference = build_a_result_reference(result)
            serialized_datetime = reference.to_dict()["projection"]["source_records"][0]["datetime"]
            self.assertEqual(serialized_datetime, "2026-08-28T00:00:00+00:00")

    def test_a_reference_rejects_unbound_native_mutation_and_ambiguous_values(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            source = Path(tmpdir) / "source.asc"
            result = _a_reference_result(str(source))
            with self.assertRaisesRegex(ValueError, "admission binding"):
                result.raw_records[0].admission_binding = None
                build_a_result_reference(result)

            result = _a_reference_result(str(source))
            result.raw_records[0].metadata["sam_compound"] = "changed"
            with self.assertRaisesRegex(ValueError, "native content"):
                build_a_result_reference(result)

            result = _a_reference_result(str(source))
            result.plan = replace(
                result.plan,
                preprocessing_provenance=freeze_json_mapping({
                    **dict(result.plan.preprocessing_provenance),
                    "unsupported_variant": {"value": 1},
                }),
            )
            with self.assertRaisesRegex(ValueError, "unsupported source variant"):
                build_a_result_reference(result)

            result = _a_reference_result(str(source))
            result.raw_records[0].filepath = str(source.with_name("changed.asc"))
            with self.assertRaisesRegex(ValueError, "source record order"):
                build_a_result_reference(result)

            result = _a_reference_result(str(source))
            context = dict(result.producer_context)
            context["producer_policy_version"] = "untrusted-build-hash"
            result.producer_context = freeze_json_mapping(context)
            with self.assertRaisesRegex(ValueError, "producer_policy_version"):
                build_a_result_reference(result)

            result = _a_reference_result(str(source))
            reference = build_a_result_reference(result)
            malformed = reference.to_dict()
            malformed["projection"]["regions"][0]["fits"][0]["success"] = 1
            malformed["sha256"] = a_reference_sha256(
                SERS_A_RESULT_PROJECTION_SCHEMA,
                malformed["projection"],
            )
            with self.assertRaisesRegex(ValueError, "boolean"):
                validate_a_result_reference(malformed)

            malformed = reference.to_dict()
            malformed["projection"]["regions"][0]["fits"][0]["components"] = [1]
            malformed["sha256"] = a_reference_sha256(
                SERS_A_RESULT_PROJECTION_SCHEMA,
                malformed["projection"],
            )
            with self.assertRaises(ValueError):
                validate_a_result_reference(malformed)

            mismatched_binding = reference.to_dict()
            mismatched_binding["projection"]["source_records"][0]["admission_binding"][
                "raw_bytes_sha256"
            ] = "f" * 64
            mismatched_binding["sha256"] = a_reference_sha256(
                SERS_A_RESULT_PROJECTION_SCHEMA,
                mismatched_binding["projection"],
            )
            with self.assertRaisesRegex(ValueError, "source binding"):
                validate_a_result_reference(mismatched_binding)

            mismatched_selected = reference.to_dict()
            mismatched_selected["projection"]["selected_record_ids"] = ["other-source.asc"]
            mismatched_selected["sha256"] = a_reference_sha256(
                SERS_A_RESULT_PROJECTION_SCHEMA,
                mismatched_selected["projection"],
            )
            with self.assertRaisesRegex(ValueError, "selected IDs"):
                validate_a_result_reference(mismatched_selected)

            forged_native = reference.to_dict()
            forged_native["projection"]["source_records"][0]["wavenumbers"]["values"][0] += 0.25
            forged_native["sha256"] = a_reference_sha256(
                SERS_A_RESULT_PROJECTION_SCHEMA,
                forged_native["projection"],
            )
            with self.assertRaisesRegex(ValueError, "native content digest"):
                validate_a_result_reference(forged_native)
            with self.assertRaisesRegex(ValueError, "native content digest"):
                AReference(
                    SERS_A_RESULT_PROJECTION_SCHEMA,
                    forged_native["sha256"],
                    freeze_json_mapping(forged_native["projection"]),
                )

            malformed = reference.to_dict()
            malformed["projection"]["regions"][0]["fits"][0]["metrics"]["rmse"]["value"] = float("nan")
            with self.assertRaises(ValueError):
                AReference(
                    SERS_A_RESULT_PROJECTION_SCHEMA,
                    a_reference_sha256(
                        SERS_A_RESULT_PROJECTION_SCHEMA,
                        malformed["projection"],
                    ),
                    freeze_json_mapping(malformed["projection"]),
                )

    def test_a_reference_requires_complete_intake_ledger_and_preserves_exclusion_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            result = _a_reference_result(str(Path(tmpdir) / "source.asc"))
            result.input_admission = None
            with self.assertRaisesRegex(ValueError, "admission ledger"):
                build_a_result_reference(result)

            result = _a_reference_result(str(Path(tmpdir) / "source.asc"))
            extra_id = str(Path(tmpdir) / "not-selected.asc")
            excluded_id = str(Path(tmpdir) / "excluded.asc")
            extra_binding = ProducerAdmissionBinding(
                record_id=extra_id,
                raw_bytes_sha256="1" * 64,
                raw_byte_length=12,
                native_content_schema="spectral-record-content/v1",
                native_content_sha256="2" * 64,
            )
            result.input_admission = AdmissionLedgerSnapshot(
                schema_version="sers-a-admission-ledger/v1",
                discovered_record_ids=(
                    result.raw_records[0].filepath,
                    extra_id,
                    excluded_id,
                ),
                admitted=(
                    AdmissionLedgerRecord(
                        result.raw_records[0].filepath,
                        result.raw_records[0].admission_binding,
                    ),
                    AdmissionLedgerRecord(extra_id, extra_binding),
                ),
                excluded=(
                    AdmissionLedgerExclusion(excluded_id, "malformed"),
                ),
                selected_record_ids=(result.raw_records[0].filepath,),
            )
            with patch("sers_core.reporting.Path.read_bytes", side_effect=AssertionError("source read")):
                first = build_a_references(result)
            self.assertEqual(
                first.evidence_ref.to_dict()["projection"]["input_admission"]["excluded"][0]["reason"],
                "malformed",
            )
            missing_ledger = first.evidence_ref.to_dict()
            missing_ledger["projection"].pop("input_admission")
            missing_ledger["sha256"] = a_reference_sha256(
                SERS_A_EVIDENCE_PROJECTION_SCHEMA,
                missing_ledger["projection"],
            )
            with self.assertRaisesRegex(ValueError, "input_admission"):
                validate_a_evidence_reference(missing_ledger)
            changed_ledger = replace(
                result,
                input_admission=AdmissionLedgerSnapshot(
                    schema_version="sers-a-admission-ledger/v1",
                    discovered_record_ids=(
                        result.raw_records[0].filepath,
                        extra_id,
                        excluded_id,
                    ),
                    admitted=(
                        AdmissionLedgerRecord(
                            result.raw_records[0].filepath,
                            result.raw_records[0].admission_binding,
                        ),
                        AdmissionLedgerRecord(extra_id, extra_binding),
                    ),
                    excluded=(
                        AdmissionLedgerExclusion(excluded_id, "different_reason"),
                    ),
                    selected_record_ids=(result.raw_records[0].filepath,),
                ),
            )
            second = build_a_references(changed_ledger)
            self.assertEqual(first.result_ref.sha256, second.result_ref.sha256)
            self.assertNotEqual(first.evidence_ref.sha256, second.evidence_ref.sha256)

    def test_audit_only_enrichment_changes_evidence_not_result_and_excludes_render_fields(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            result = _a_reference_result(str(Path(tmpdir) / "source.asc"))
            first = build_a_references(result)
            changed_decision = replace(
                result.plan.final_decisions[0],
                decided_at="2026-09-21T12:34:56+09:00",
            )
            changed_plan = replace(
                result.plan,
                final_decisions=(changed_decision,),
            )
            changed_plan = replace(
                changed_plan,
                content_sha256=analysis_plan_content_sha256(changed_plan),
            )
            second = build_a_references(replace(result, plan=changed_plan))
            self.assertEqual(first.result_ref.sha256, second.result_ref.sha256)
            self.assertNotEqual(first.evidence_ref.sha256, second.evidence_ref.sha256)
            self.assertNotIn("figure", second.result_ref.to_dict()["projection"])
            self.assertNotIn("path", second.result_ref.to_dict()["projection"])
            self.assertNotIn("dpi", second.result_ref.to_dict()["projection"])
            self.assertNotIn("save_time", second.result_ref.to_dict()["projection"])
            rendered = replace(
                result,
                gallery_result={"path": "plot.png", "dpi": 600, "figure": "rendered"},
            )
            rendered_refs = build_a_references(rendered)
            self.assertEqual(first.result_ref.sha256, rendered_refs.result_ref.sha256)
            self.assertEqual(first.evidence_ref.sha256, rendered_refs.evidence_ref.sha256)
            scientific = _a_reference_result(str(Path(tmpdir) / "source.asc"))
            scientific.plan = replace(
                scientific.plan,
                preprocessing_provenance=freeze_json_mapping({
                    **json.loads(frozen_json_bytes(scientific.plan.preprocessing_provenance)),
                    "normalization": "none",
                }),
            )
            scientific.plan = replace(
                scientific.plan,
                content_sha256=analysis_plan_content_sha256(scientific.plan),
            )
            scientific_refs = build_a_references(scientific)
            self.assertNotEqual(first.result_ref.sha256, scientific_refs.result_ref.sha256)
            self.assertNotEqual(first.evidence_ref.sha256, scientific_refs.evidence_ref.sha256)

            audit = _a_reference_result(str(Path(tmpdir) / "source.asc"))
            audit.diagnostics = {
                **audit.diagnostics,
                "execution_timing_seconds": {"total": 1.0},
            }
            audit_refs = build_a_references(audit)
            self.assertEqual(first.result_ref.sha256, audit_refs.result_ref.sha256)
            self.assertNotEqual(first.evidence_ref.sha256, audit_refs.evidence_ref.sha256)
            invalid_diagnostics = _a_reference_result(str(Path(tmpdir) / "source.asc"))
            invalid_diagnostics.diagnostics = {"record_count": {"nested": "arbitrary"}}
            with self.assertRaises(ValueError):
                build_a_evidence_reference(invalid_diagnostics)
            with self.assertRaises(ValueError):
                build_a_evidence_reference(
                    result,
                    audit={
                        "schema": "sers-a-audit/v1",
                        "entries": [{"field": "operator_note", "value": "reviewed"}],
                    },
                )

    def test_rehashed_portable_references_reject_plan_links_and_fit_bounds(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            result = _a_reference_result(str(Path(tmpdir) / "source.asc"))
            bundle = build_a_references(result)

            def rehash(schema: str, payload: dict[str, object]) -> AReference:
                return AReference(
                    schema,
                    a_reference_sha256(schema, payload),
                    freeze_json_mapping(payload),
                )

            invalid_plan = copy.deepcopy(bundle.evidence_ref.to_dict()["projection"])
            invalid_plan["plan"]["final_decisions"][0]["origin"] = "unknown_origin"
            with self.assertRaises(ValueError):
                rehash(SERS_A_EVIDENCE_PROJECTION_SCHEMA, invalid_plan)

            stale_hash = copy.deepcopy(bundle.evidence_ref.to_dict()["projection"])
            stale_hash["plan"]["content_sha256"] = "0" * 64
            with self.assertRaises(ValueError):
                rehash(SERS_A_EVIDENCE_PROJECTION_SCHEMA, stale_hash)

            duplicate_preprocessing = copy.deepcopy(
                bundle.evidence_ref.to_dict()["projection"]
            )
            duplicate_preprocessing["preprocessing"]["normalization"] = "none"
            with self.assertRaisesRegex(ValueError, "preprocessing"):
                rehash(SERS_A_EVIDENCE_PROJECTION_SCHEMA, duplicate_preprocessing)

            unknown_preprocessing = copy.deepcopy(bundle.result_ref.to_dict()["projection"])
            unknown_preprocessing["preprocessing"]["schema"] = "unknown-preprocessing/v9"
            with self.assertRaisesRegex(ValueError, "schema"):
                rehash(SERS_A_RESULT_PROJECTION_SCHEMA, unknown_preprocessing)

            malformed_fitting = copy.deepcopy(bundle.result_ref.to_dict()["projection"])
            malformed_fitting["preprocessing"]["fitting"]["random_seed"] = {
                "unexpected": 1,
            }
            with self.assertRaisesRegex(ValueError, "random_seed"):
                rehash(SERS_A_RESULT_PROJECTION_SCHEMA, malformed_fitting)

            stale_profile_hash = copy.deepcopy(bundle.result_ref.to_dict()["projection"])
            stale_profile_hash["producer_context"]["profile_sha256"] = "0" * 64
            stale_profile_hash["preprocessing"]["profile_sha256"] = "0" * 64
            with self.assertRaisesRegex(ValueError, "profile hash"):
                rehash(SERS_A_RESULT_PROJECTION_SCHEMA, stale_profile_hash)

            wrong_profile_id = copy.deepcopy(bundle.result_ref.to_dict()["projection"])
            wrong_profile_id["preprocessing"]["profile_id"] = "unrelated-profile"
            with self.assertRaisesRegex(ValueError, "profile ID"):
                rehash(SERS_A_RESULT_PROJECTION_SCHEMA, wrong_profile_id)

            changed_result = _a_reference_result(str(Path(tmpdir) / "other.asc"))
            changed_bundle = build_a_references(changed_result)
            relinked = copy.deepcopy(changed_bundle.evidence_ref.to_dict()["projection"])
            relinked["result_ref_sha256"] = bundle.result_ref.sha256
            relinked_evidence = rehash(SERS_A_EVIDENCE_PROJECTION_SCHEMA, relinked)
            with self.assertRaisesRegex(ValueError, "producer context"):
                AReferenceBundle(bundle.result_ref, relinked_evidence)

            invalid_bounds = copy.deepcopy(bundle.result_ref.to_dict()["projection"])
            invalid_bounds["regions"][0]["fits"][0]["region_bounds_cm1"] = [
                2211.0,
                2250.0,
            ]
            with self.assertRaisesRegex(ValueError, "fit bounds"):
                rehash(SERS_A_RESULT_PROJECTION_SCHEMA, invalid_bounds)

    def test_historical_fixed_count_report_retains_immutable_plan_and_rejects_tampering(self) -> None:
        from sers_core.scenarios import (
            analysis_plan_from_dict,
            archived_analysis_plan_from_dict,
        )
        from sers_core.types import AnalysisPlanDraft, ResolvedAnalysisPlan

        with tempfile.TemporaryDirectory() as tmpdir:
            result = _global_reporting_result(str(Path(tmpdir) / "source.asc"))
            output = Path(tmpdir) / "report"
            manifest = write_report_manifest(result, output)
            # Historical reports compared only N components, without a requested-count override.
            historical_plan = replace(result.plan, preprocessing_provenance=freeze_json_mapping({}))
            historical_plan = replace(
                historical_plan, content_sha256=analysis_plan_content_sha256(historical_plan),
            )
            manifest["plan"]["preprocessing_provenance"] = {}
            manifest["plan"]["content_sha256"] = historical_plan.content_sha256
            manifest_path = output / "summary_manifest.json"
            archive_bytes = json.dumps(manifest).encode("utf-8")
            manifest_path.write_bytes(archive_bytes)
            original_payload = copy.deepcopy(manifest["plan"])

            loaded = load_report_manifest(manifest_path)
            self.assertEqual(reporting._plain_json(loaded["plan"]), original_payload)
            self.assertEqual(manifest_path.read_bytes(), archive_bytes)
            with self.assertRaises(TypeError):
                loaded["plan"]["content_sha256"] = "0" * 64
            restored = archived_analysis_plan_from_dict(original_payload)
            self.assertIsInstance(restored, ResolvedAnalysisPlan)
            self.assertEqual(restored.content_sha256, historical_plan.content_sha256)
            self.assertEqual(restored.final_decisions, historical_plan.final_decisions)
            self.assertEqual(
                tuple(item.choice for item in restored.recommendations[0].assessments),
                (ModelChoice("pseudo_voigt", 2), ModelChoice("asymmetric_pseudo_voigt", 2)),
            )
            resumed = analysis_plan_from_dict(original_payload)
            self.assertIsInstance(resumed, AnalysisPlanDraft)
            self.assertEqual(resumed.lifecycle, "regions_selected")
            self.assertEqual(resumed.recommendations, ())
            self.assertEqual(resumed.partial_decisions, ())
            self.assertNotEqual(resumed.content_sha256, historical_plan.content_sha256)
            self.assertEqual(manifest["plan"], original_payload)
            with self.assertRaises(ValueError):
                write_report_manifest(replace(result, plan=restored), Path(tmpdir) / "republished")

            tampered = copy.deepcopy(manifest)
            tampered["plan"]["recommendations"][0]["rationale"] = "Changed after publication."
            with self.assertRaisesRegex(ValueError, "content_sha256"):
                load_report_manifest(tampered)

            invalid_plan = replace(
                historical_plan,
                recommendations=(replace(
                    historical_plan.recommendations[0],
                    assessments=historical_plan.recommendations[0].assessments[:1],
                ),),
            )
            tampered["plan"] = {
                "artifact_type": "resolved_analysis_plan",
                **reporting._plain_json(replace(
                    invalid_plan, content_sha256=analysis_plan_content_sha256(invalid_plan),
                )),
            }
            with self.assertRaises(ValueError):
                load_report_manifest(tampered)

    def test_automatic_lower_count_report_preserves_pool_decision_and_exact_hash(self) -> None:
        from sers_core.scenarios import analysis_plan_from_dict, analysis_plan_to_dict

        with tempfile.TemporaryDirectory() as tmpdir:
            result = _global_reporting_result(str(Path(tmpdir) / "source.asc"))
            original = result.region_results[0]
            third = replace(
                result.plan.candidates.candidates[0],
                candidate_id="candidate-c", center_cm1=2245.0,
            )
            candidates = replace(
                result.plan.candidates,
                candidates=(*result.plan.candidates.candidates, third),
            )
            region = replace(
                original.region,
                candidate_ids=(*original.region.candidate_ids, third.candidate_id),
            )
            selected = original.recommendation.assessments[0]
            rejected = original.recommendation.assessments[1]
            recommendation = replace(
                original.recommendation,
                assessments=tuple(
                    selected if choice == selected.choice else replace(rejected, choice=choice)
                    for count in (1, 2, 3)
                    for family in ("pseudo_voigt", "asymmetric_pseudo_voigt")
                    for choice in (ModelChoice(family, count),)
                ),
            )
            plan = resolve_analysis_plan(build_analysis_plan_draft(
                lifecycle="assessed",
                acquisition_profile=result.plan.acquisition_profile,
                candidates=candidates,
                selected_regions=(region,),
                recommendations=(recommendation,),
                partial_decisions=(original.final_decision,),
                preprocessing_provenance={},
            ))
            result = replace(
                result,
                plan=plan,
                region_results=(replace(
                    original,
                    region=region,
                    recommendation=recommendation,
                    voltage_matrices=tuple(
                        replace(matrix, selected_candidate_ids=region.candidate_ids)
                        for matrix in original.voltage_matrices
                    ),
                ),),
            )
            output = Path(tmpdir) / "report"
            manifest = write_report_manifest(result, output)
            loaded = load_report_manifest(output / "summary_manifest.json")
            self.assertEqual(
                loaded["regions"][0]["global_assessment"]["selected_choice_id"],
                "pseudo_voigt_2",
            )
            restored = analysis_plan_from_dict(analysis_plan_to_dict(plan))
            self.assertEqual(restored.selected_regions[0].candidate_ids, region.candidate_ids)
            self.assertEqual(restored.final_decisions[0].choice.component_count, 2)
            self.assertEqual(
                {component["candidate_id"] for component in loaded["regions"][0]["fits"][0]["components"]},
                {"candidate-a", "candidate-b"},
            )
            malformed = copy.deepcopy(manifest)
            choices = malformed["regions"][0]["global_assessment"]["choices"]
            selected_payload = next(item for item in choices if item["choice_id"] == "pseudo_voigt_2")
            selected_payload["matrix_fits"][0]["assessment_input_sha256"] = "f" * 64
            with self.assertRaises(ValueError):
                load_report_manifest(malformed)

    def test_final_optimizer_provenance_is_separate_from_screening_assessment(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            result = _global_reporting_result(str(Path(tmpdir) / "source.asc"))
            region = result.region_results[0]
            screening = region.recommendation.assessments[0].matrix_fit_provenance[0]
            final = replace(screening, assessment_input_sha256="4" * 64)
            result = replace(result, region_results=(replace(region, final_fit_provenance=(final,)),))
            output = Path(tmpdir) / "report"
            manifest = write_report_manifest(result, output)
            loaded = load_report_manifest(output / "summary_manifest.json")
            published = loaded["regions"][0]
            self.assertEqual(published["global_assessment"]["assessment_input_sha256"], "3" * 64)
            self.assertEqual(published["global_assessment"]["choices"][0]["matrix_fits"][0]["assessment_input_sha256"], "3" * 64)
            self.assertEqual(published["final_matrix_fits"][0]["assessment_input_sha256"], "4" * 64)
            mutations = (
                ("assessment_input_sha256", "invalid"),
                ("matrix_input_sha256", "f" * 64),
                ("choice_id", "asymmetric_pseudo_voigt_2"),
                ("objective_row_ids", []),
                ("used_all_active_native_points", False),
            )
            for key, value in mutations:
                with self.subTest(key=key):
                    malformed = copy.deepcopy(manifest)
                    malformed["regions"][0]["final_matrix_fits"][0][key] = value
                    with self.assertRaises(ValueError):
                        load_report_manifest(malformed)
            malformed = copy.deepcopy(manifest)
            malformed["regions"][0]["global_assessment"]["choices"][0]["matrix_fits"][0]["assessment_input_sha256"] = "4" * 64
            with self.assertRaisesRegex(ValueError, "does not match"):
                load_report_manifest(malformed)

    def test_global_report_uses_final_choice_when_assessment_is_ambiguous_or_overridden(self) -> None:
        alternative = ModelChoice("asymmetric_pseudo_voigt", 2)
        for automated_choice in (None, alternative):
            with self.subTest(automated_choice=automated_choice), tempfile.TemporaryDirectory() as tmpdir:
                result = _global_reporting_result(str(Path(tmpdir) / "source.asc"))
                region = result.region_results[0]
                decision = replace(
                    region.final_decision,
                    origin="analyst_override",
                    override_reason="Reviewed eligible family and residuals.",
                )
                other_assessment = replace(
                    region.recommendation.assessments[0],
                    choice=alternative,
                    matrix_fit_provenance=(),
                )
                recommendation = replace(
                    region.recommendation,
                    status="ambiguous",
                    recommendation=automated_choice,
                    assessments=(region.recommendation.assessments[0], other_assessment),
                )
                plan = replace(
                    result.plan, recommendations=(recommendation,), final_decisions=(decision,)
                )
                plan = replace(plan, content_sha256=analysis_plan_content_sha256(plan))
                result = replace(
                    result, plan=plan,
                    region_results=(replace(region, recommendation=recommendation, final_decision=decision),),
                )

                output = Path(tmpdir) / "report"
                manifest = write_report_manifest(result, output)
                published = manifest["regions"][0]
                self.assertEqual(published["global_assessment"]["selected_choice_id"], "pseudo_voigt_2")
                self.assertEqual(
                    published["recommendation"]["recommendation"],
                    None if automated_choice is None else {"family": alternative.family, "component_count": 2},
                )
                loaded = load_report_manifest(output / "summary_manifest.json")
                self.assertEqual(loaded["regions"][0]["spot_slopes"][0]["status"], "slope_included")
                malformed = copy.deepcopy(manifest)
                malformed["regions"][0]["final_decision"]["choice"]["family"] = alternative.family
                with self.assertRaisesRegex(ValueError, "final_decision.choice is inconsistent"):
                    load_report_manifest(malformed)

    def test_global_analysis_report_serializes_matrix_model_full_covariance_and_slope_provenance(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            output = Path(tmpdir) / "report"
            manifest = write_report_manifest(_global_reporting_result(str(Path(tmpdir) / "source.asc")), output)
            region = manifest["regions"][0]
            self.assertEqual(region["voltage_matrices"][0]["matrix_id"], "1" * 64)
            self.assertEqual(region["voltage_matrices"][0]["dimensions"], {"stored_rows": 3, "max_points": 2, "active_points": 6})
            self.assertNotIn("x", region["voltage_matrices"][0])
            assessment = region["global_assessment"]
            self.assertEqual(assessment["assessment_input_sha256"], "3" * 64)
            self.assertEqual(assessment["choices"][0]["n"], 6)
            self.assertEqual(assessment["choices"][0]["k"], 2)
            covariance = assessment["choices"][0]["matrix_fits"][0]["center_covariance"]
            self.assertEqual((len(covariance["order"]), len(covariance["values"])), (3, 3))
            self.assertEqual(covariance["source"], "winning_full_native_grid_weighted_jacobian")
            self.assertEqual(region["spot_slopes"][0]["method"], "correlated_gls")
            self.assertEqual(region["slope_covariance"]["source"], "center_covariance_gls_propagation")
            self.assertEqual(region["aggregate_slopes"][0]["valid_spot_count"], 1)
            loaded = load_report_manifest(output / "summary_manifest.json")
            self.assertEqual(
                loaded["regions"][0]["global_assessment"]["assessment_input_sha256"],
                assessment["assessment_input_sha256"],
            )
            malformed = json.loads(json.dumps(manifest))
            malformed["regions"][0]["slope_covariance"]["values"][0] = []
            with self.assertRaisesRegex(ValueError, "square"):
                load_report_manifest(malformed)

    def test_report_encodes_local_linear_interval_or_unavailable_reason_without_nonstandard_nan(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            output = Path(tmpdir) / "report"
            manifest = write_report_manifest(
                _global_reporting_result(str(Path(tmpdir) / "source.asc"), interval_available=False), output
            )
            slope = manifest["regions"][0]["spot_slopes"][0]
            self.assertIsNone(slope["interval_95"])
            self.assertIsNone(slope["interval_type"])
            self.assertEqual(slope["uncertainty_unavailable_reason"], "center_covariance_unavailable")
            aggregate = manifest["regions"][0]["aggregate_slopes"][0]
            self.assertEqual(aggregate["uncertainty_unavailable_reason"], "correlated_covariance_unavailable")
            text = (output / "summary_manifest.json").read_text(encoding="utf-8")
            self.assertNotIn("NaN", text)
            self.assertNotIn("Infinity", text)
            json.loads(text, parse_constant=lambda value: self.fail(value))

    def test_covariance_payloads_reject_non_real_and_nonfinite_scalars(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            output = Path(tmpdir) / "report"
            manifest = write_report_manifest(
                _global_reporting_result(str(Path(tmpdir) / "source.asc")), output
            )
            invalid_values = (True, "0.04", None, float("nan"), float("inf"), float("-inf"))
            covariance_paths = (
                ("center_covariance", lambda payload: payload["regions"][0]["global_assessment"]["choices"][0]["matrix_fits"][0]["center_covariance"]),
                ("slope_covariance", lambda payload: payload["regions"][0]["slope_covariance"]),
            )
            for covariance_name, covariance_at in covariance_paths:
                for invalid in invalid_values:
                    with self.subTest(covariance=covariance_name, invalid=repr(invalid)):
                        malformed = json.loads(json.dumps(manifest))
                        covariance_at(malformed)["values"][0][0] = invalid
                        with self.assertRaisesRegex(ValueError, "finite real number"):
                            load_report_manifest(malformed)
            for invalid in (True, "12.0", None, float("nan"), float("inf"), -1.0):
                with self.subTest(condition_number=repr(invalid)):
                    malformed = json.loads(json.dumps(manifest))
                    covariance = covariance_paths[0][1](malformed)
                    covariance["condition_number"] = invalid
                    with self.assertRaisesRegex(ValueError, "condition_number"):
                        load_report_manifest(malformed)

    def test_global_provenance_domains_reject_semantic_tampering(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            output = Path(tmpdir) / "report"
            manifest = write_report_manifest(
                _global_reporting_result(str(Path(tmpdir) / "source.asc")), output
            )
            cases = (
                (
                    "center_covariance_order_mismatch",
                    lambda payload: payload["regions"][0]["global_assessment"]["choices"][0]["matrix_fits"][0]["center_covariance"]["order"][0].__setitem__("record_id", "forged-record"),
                    "axis",
                ),
                (
                    "center_axis_ids_order_mismatch",
                    lambda payload: payload["regions"][0]["global_assessment"]["choices"][0]["matrix_fits"][0].__setitem__("center_covariance_axis_ids", list(reversed(payload["regions"][0]["global_assessment"]["choices"][0]["matrix_fits"][0]["center_covariance_axis_ids"]))),
                    "axis",
                ),
                (
                    "invalid_spot_slope_method",
                    lambda payload: payload["regions"][0]["spot_slopes"][0].__setitem__("method", "raw_center_pooled_regression"),
                    "method",
                ),
                (
                    "invalid_aggregate_method",
                    lambda payload: payload["regions"][0]["aggregate_slopes"][0].__setitem__("method", "raw_center_pooled_regression"),
                    "method",
                ),
                (
                    "invalid_aggregate_counts",
                    lambda payload: payload["regions"][0]["aggregate_slopes"][0].__setitem__("valid_spot_count", 2),
                    "count",
                ),
                (
                    "invalid_aggregate_interval_type",
                    lambda payload: payload["regions"][0]["aggregate_slopes"][0].__setitem__("interval_type", "calibrated frequentist 95% interval"),
                    "interval_type",
                ),
                (
                    "asset_duplicate_descriptor_non_plot",
                    lambda payload: payload["assets"].append(copy.deepcopy(payload["assets"][0])),
                    "duplicate",
                ),
            )
            for name, mutate, error_pattern in cases:
                with self.subTest(case=name):
                    malformed = json.loads(json.dumps(manifest))
                    mutate(malformed)
                    with self.assertRaisesRegex(ValueError, error_pattern):
                        load_report_manifest(malformed)

    def test_global_loader_rejects_forged_locked_status_domains(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            output = Path(tmpdir) / "report"
            manifest = write_report_manifest(
                _global_reporting_result(str(Path(tmpdir) / "source.asc")), output
            )
            cases = (
                (
                    "matrix_status",
                    lambda payload: payload["regions"][0]["voltage_matrices"][0].__setitem__(
                        "status", "forged_matrix_status"
                    ),
                ),
                (
                    "row_status",
                    lambda payload: payload["regions"][0]["voltage_matrices"][0]["rows"][0].__setitem__(
                        "row_status", "forged_row_status"
                    ),
                ),
                (
                    "qc_cell_status",
                    lambda payload: payload["regions"][0]["voltage_matrices"][0]["qc_cells"][0].__setitem__(
                        "status", "forged_qc_status"
                    ),
                ),
                (
                    "exclusion_status",
                    lambda payload: payload["regions"][0]["voltage_matrices"][0]["exclusions"].append(
                        {
                            "region_id": "region-a",
                            "canonical_parent_id": "4" * 64,
                            "reference_id": "missing-record",
                            "status": "forged_exclusion_status",
                            "reason": "fixture",
                        }
                    ),
                ),
                (
                    "assessment_operation",
                    lambda payload: payload["regions"][0]["global_assessment"].__setitem__(
                        "assessment_operation", "forged_operation"
                    ),
                ),
                (
                    "assessment_decision_status",
                    lambda payload: payload["regions"][0]["global_assessment"].__setitem__(
                        "decision_status", "forged_decision"
                    ),
                ),
                (
                    "choice_fit_status",
                    lambda payload: payload["regions"][0]["global_assessment"]["choices"][0].__setitem__(
                        "fit_status", "forged_fit_status"
                    ),
                ),
                (
                    "matrix_fit_status",
                    lambda payload: payload["regions"][0]["global_assessment"]["choices"][0]["matrix_fits"][0].__setitem__(
                        "fit_status", "forged_fit_status"
                    ),
                ),
                (
                    "matrix_fit_decision_status",
                    lambda payload: payload["regions"][0]["global_assessment"]["choices"][0]["matrix_fits"][0].__setitem__(
                        "decision_status", "forged_decision"
                    ),
                ),
            )
            for name, mutate in cases:
                with self.subTest(case=name):
                    malformed = json.loads(json.dumps(manifest))
                    mutate(malformed)
                    with self.assertRaisesRegex(ValueError, "status|operation"):
                        load_report_manifest(malformed)

    def test_global_loader_rejects_non_real_assessment_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            output = Path(tmpdir) / "report"
            manifest = write_report_manifest(
                _global_reporting_result(str(Path(tmpdir) / "source.asc")), output
            )
            metric_names = (
                "neg2_log_likelihood", "aic", "aicc", "bic", "chi2",
                "chi2_dof", "reduced_chi2", "covariance_condition",
            )
            for metric in metric_names:
                for invalid in (True, "5.0"):
                    with self.subTest(metric=metric, invalid=repr(invalid)):
                        malformed = json.loads(json.dumps(manifest))
                        malformed["regions"][0]["global_assessment"]["choices"][0][metric] = invalid
                        with self.assertRaisesRegex(ValueError, "finite real number"):
                            load_report_manifest(malformed)

    def test_included_slope_rejects_unavailable_reason_with_valid_interval(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            output = Path(tmpdir) / "report"
            manifest = write_report_manifest(
                _global_reporting_result(str(Path(tmpdir) / "source.asc")), output
            )
            malformed = json.loads(json.dumps(manifest))
            malformed["regions"][0]["spot_slopes"][0]["uncertainty_unavailable_reason"] = "forged"
            with self.assertRaisesRegex(ValueError, "uncertainty_unavailable_reason"):
                load_report_manifest(malformed)

    def test_global_identity_and_included_slope_provenance_reject_semantic_tampering(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            output = Path(tmpdir) / "report"
            manifest = write_report_manifest(
                _global_reporting_result(str(Path(tmpdir) / "source.asc")), output
            )
            cases = (
                (
                    "assessment_sha_null",
                    lambda payload: payload["regions"][0]["global_assessment"].__setitem__(
                        "assessment_input_sha256", None
                    ),
                    "assessment_input_sha256",
                ),
                (
                    "selected_choice_type_bool",
                    lambda payload: payload["regions"][0]["global_assessment"].__setitem__(
                        "selected_choice_id", True
                    ),
                    "selected_choice_id",
                ),
                (
                    "choice_id_mismatch",
                    lambda payload: payload["regions"][0]["global_assessment"]["choices"][0].__setitem__(
                        "choice_id", "forged_choice"
                    ),
                    "choice_id",
                ),
                (
                    "matrix_fit_choice_id_mismatch",
                    lambda payload: payload["regions"][0]["global_assessment"]["choices"][0]["matrix_fits"][0].__setitem__(
                        "choice_id", "forged_choice"
                    ),
                    "choice_id",
                ),
                (
                    "included_spot_covariance_provenance_unavailable",
                    lambda payload: payload["regions"][0]["spot_slopes"][0]["covariance_provenance"].__setitem__(
                        "availability", "unavailable"
                    ),
                    "covariance provenance",
                ),
                (
                    "included_spot_covariance_provenance_missing_source",
                    lambda payload: payload["regions"][0]["spot_slopes"][0]["covariance_provenance"].__setitem__(
                        "source", None
                    ),
                    "covariance provenance",
                ),
                (
                    "included_spot_missing_slope_covariance",
                    lambda payload: payload["regions"][0].__setitem__(
                        "slope_covariance", None
                    ),
                    "slope_covariance",
                ),
            )
            for name, mutate, error_pattern in cases:
                with self.subTest(case=name):
                    malformed = json.loads(json.dumps(manifest))
                    mutate(malformed)
                    with self.assertRaisesRegex(ValueError, error_pattern):
                        load_report_manifest(malformed)

    def test_included_slope_requires_complete_matching_covariance_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            output = Path(tmpdir) / "report"
            manifest = write_report_manifest(
                _global_reporting_result(str(Path(tmpdir) / "source.asc")), output
            )
            cases = (
                (
                    "provenance_interval_mismatch",
                    lambda payload: payload["regions"][0]["spot_slopes"][0]["covariance_provenance"].__setitem__(
                        "interval_type", None
                    ),
                ),
                (
                    "provenance_reason_present",
                    lambda payload: payload["regions"][0]["spot_slopes"][0]["covariance_provenance"].__setitem__(
                        "reason", "forged"
                    ),
                ),
                (
                    "interval_contains_bool",
                    lambda payload: payload["regions"][0]["spot_slopes"][0].__setitem__(
                        "interval_95", [True, 2.9]
                    ),
                ),
                (
                    "covariance_order_missing_identity",
                    lambda payload: payload["regions"][0]["slope_covariance"]["order"][0].__setitem__(
                        "spot_id", "forged-spot"
                    ),
                ),
                (
                    "covariance_source_mismatch",
                    lambda payload: payload["regions"][0]["slope_covariance"].__setitem__(
                        "source", "forged-source"
                    ),
                ),
                (
                    "selected_choice_unknown",
                    lambda payload: payload["regions"][0]["global_assessment"].__setitem__(
                        "selected_choice_id", "forged_choice"
                    ),
                ),
                (
                    "included_slope_without_selected_choice",
                    lambda payload: payload["regions"][0]["global_assessment"].__setitem__(
                        "selected_choice_id", None
                    ),
                ),
                (
                    "covariance_order_choice_mismatch",
                    lambda payload: payload["regions"][0]["slope_covariance"]["order"][0].__setitem__(
                        "selected_choice_id", "forged_choice"
                    ),
                ),
            )
            for name, mutate in cases:
                with self.subTest(case=name):
                    malformed = json.loads(json.dumps(manifest))
                    mutate(malformed)
                    with self.assertRaises(ValueError):
                        load_report_manifest(malformed)

    def test_v2_writer_round_trips_generic_regions_components_and_provenance(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            asset = root / "region.png"
            asset.write_bytes(b"generic-region-figure")
            output = root / "report"
            result = _staged_reporting_result(str(root / "source.asc"))

            written = write_report_manifest(
                result,
                output,
                assets={"region_components": (asset,)},
                generated_at="2026-08-28T12:00:00Z",
            )
            loaded = load_report_manifest(output / "summary_manifest.json")

            self.assertEqual(written["schema_version"], REPORT_MANIFEST_SCHEMA_VERSION)
            self.assertFalse(loaded.is_legacy)
            self.assertTrue(loaded.publishable)
            self.assertEqual(loaded["regions"][0]["region"]["region_id"], "region-a")
            self.assertEqual(
                [item["component_id"] for item in loaded["regions"][0]["fits"][0]["components"]],
                ["component-a", "component-b"],
            )
            self.assertEqual(
                loaded["plan"]["acquisition_profile"]["discovery"]["challengers"]["methods"],
                ("iarpls", "snip"),
            )
            self.assertEqual(
                loaded["regions"][0]["recommendation"]["assessments"][2]["residuals"][0]["flags"],
                ("white_residuals",),
            )
            managed_assets = {asset["kind"]: asset for asset in loaded["assets"]}
            self.assertEqual(
                managed_assets["region_components"]["path"],
                "assets/region_components/region.png",
            )
            self.assertEqual(managed_assets["analysis_report"]["path"], "analysis_report.md")

    def test_manifest_records_source_hash_availability_and_finite_failure_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            source = root / "source.asc"
            source.write_bytes(b"2200 1\n2201 2\n")
            result = _staged_reporting_result(str(source))
            fit = result.region_results[0].fits[0]
            failed = replace(
                fit,
                success=False,
                error="optimizer failed",
                rmse=float("nan"),
                r2_like=float("nan"),
                aicc=float("nan"),
                bic=float("nan"),
            )
            result = replace(
                result,
                region_results=[
                    replace(result.region_results[0], fits=[failed]),
                ],
            )
            manifest = write_report_manifest(result, root / "report")
            record = manifest["records"][0]
            self.assertEqual(
                record["source_content"]["sha256"],
                hashlib.sha256(source.read_bytes()).hexdigest(),
            )
            self.assertEqual(record["source_content"]["availability"], "available")
            source.write_bytes(b"2200 9\n2201 10\n")
            mutated = write_report_manifest(
                result,
                root / "mutated-report",
            )
            self.assertNotEqual(
                record["source_content"]["sha256"],
                mutated["records"][0]["source_content"]["sha256"],
            )
            metrics = manifest["regions"][0]["fits"][0]["metrics"]
            self.assertEqual(metrics["rmse"]["value"], None)
            self.assertEqual(metrics["rmse"]["availability"], "unavailable")
            self.assertIn("non-finite", metrics["rmse"]["reason"])
            self.assertNotIn("NaN", (root / "report" / "summary_manifest.json").read_text(encoding="utf-8"))

    def test_report_exports_loader_authoritative_potential_identities(self) -> None:
        from sers_core.io import load_spectral_data
        from sers_core.nir_publication_protocol import read_protocol_json
        from sers_core.nir_publication_protocol_fields import array, mapping, text
        from sers_core.nir_publication_types import JsonValue

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            source = root / "source"
            source.mkdir()
            filenames = (
                "unknown.asc",
                "mixed OCV 0_25V.asc",
                "sample OCV.asc",
                "sample -1V.asc",
                "sample 0V.asc",
                "sample +1V.asc",
            )
            for filename in filenames:
                _ = (source / filename).write_text("2200 1\n2201 2\n", encoding="utf-8")
            records = list(load_spectral_data(str(source)).require_complete().records)
            applied = next(record for record in records if Path(record.filepath).name == "sample 0V.asc")
            result = _staged_reporting_result(applied.filepath)
            result = replace(result, records=records, raw_records=records)

            manifest = write_report_manifest(result, root / "report")
            reloaded, _ = read_protocol_json(root / "report" / "summary_manifest.json", "manifest")
            manifest_records = array(reloaded["records"], "manifest.records")
            exported: dict[str, tuple[JsonValue, ...]] = {}
            for value in manifest_records:
                record = mapping(value, "manifest.record")
                metadata = mapping(record["metadata"], "record.metadata")
                stem = text(metadata["filename_stem"], "metadata.filename_stem")
                exported[stem + ".asc"] = (
                    record["voltage"],
                    metadata["voltage_kind"],
                    metadata["voltage_label"],
                    metadata["is_voltage_applied"],
                    metadata["potential_tokens"],
                )

            self.assertEqual(
                exported,
                {
                    "unknown.asc": (0.0, "none", "unknown", False, []),
                    "mixed OCV 0_25V.asc": (0.0, "none", "ambiguous", False, ["OCV", "0_25V"]),
                    "sample OCV.asc": (0.0, "ocv", "OCV", False, ["OCV"]),
                    "sample -1V.asc": (-1.0, "applied", "-1.00V", True, ["-1V"]),
                    "sample 0V.asc": (0.0, "applied", "0.00V", True, ["0V"]),
                    "sample +1V.asc": (1.0, "applied", "1.00V", True, ["+1V"]),
                },
            )
            self.assertEqual(reloaded["records"], manifest["records"])

    def test_report_uses_sers_raman_title_and_exposes_missing_source_hash(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            output = root / "report"
            manifest = write_report_manifest(
                _staged_reporting_result(str(root / "missing.asc")),
                output,
            )
            self.assertEqual(manifest["records"][0]["source_content"]["availability"], "unavailable")
            self.assertIsNone(manifest["records"][0]["source_content"]["sha256"])
            self.assertIn(
                "# SERS/Raman analysis methodology report",
                (output / "analysis_report.md").read_text(encoding="utf-8"),
            )
            serialized = (output / "summary_manifest.json").read_text(encoding="utf-8")
            self.assertNotIn(str(root), serialized)
            self.assertNotIn("source_path", serialized)

    def test_v2_reader_binds_region_results_and_fit_sources_to_root_plan(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            result = _staged_reporting_result(str(root / "source.asc"))
            manifest = write_report_manifest(result, root / "report")
            legacy_v2 = copy.deepcopy(manifest)
            for key in (
                "voltage_matrices", "global_assessment", "spot_slopes",
                "slope_covariance", "aggregate_slopes", "final_matrix_fits",
            ):
                legacy_v2["regions"][0].pop(key)
            for key in ("fit_strategy", "global_fit_id", "global_shared_parameters"):
                legacy_v2["regions"][0]["fits"][0].pop(key)
            legacy_recommendation = legacy_v2["regions"][0]["recommendation"]
            for key in ("assessment_operation", "assessment_input_sha256"):
                legacy_recommendation.pop(key)
            for assessment in legacy_recommendation["assessments"]:
                for key in (
                    "chi2", "chi2_dof", "reduced_chi2", "chi2_p_value",
                    "fit_status", "matrix_fit_provenance",
                ):
                    assessment.pop(key)
            self.assertEqual(
                load_report_manifest(legacy_v2)["regions"][0]["region"]["region_id"],
                "region-a",
            )
            mutations = (
                ("missing_region", lambda payload: payload["regions"].clear()),
                ("duplicate_region", lambda payload: payload["regions"].append(copy.deepcopy(payload["regions"][0]))),
                ("unknown_region", lambda payload: payload["regions"][0]["region"].__setitem__("region_id", "unknown")),
                ("altered_region", lambda payload: payload["regions"][0]["region"].__setitem__("bounds_cm1", [2200.0, 2260.0])),
                ("foreign_recommendation", lambda payload: payload["regions"][0]["recommendation"].__setitem__("region_id", "unknown")),
                ("altered_same_region_assessment", lambda payload: payload["regions"][0]["recommendation"]["assessments"][2].__setitem__("aicc", 999.0)),
                ("altered_decision", lambda payload: payload["regions"][0]["final_decision"].__setitem__("decided_by", "another analyst")),
                ("unregistered_fit_source", lambda payload: payload["regions"][0]["fits"][0].__setitem__("source_id", "f" * 64)),
                ("foreign_fit_region", lambda payload: payload["regions"][0]["fits"][0].__setitem__("region_id", "unknown")),
                ("altered_fit_bounds", lambda payload: payload["regions"][0]["fits"][0].__setitem__("region_bounds_cm1", [2200.0, 2260.0])),
                ("altered_fit_family", lambda payload: payload["regions"][0]["fits"][0].__setitem__("model_family", "asymmetric_pseudo_voigt")),
            )
            for version, original in (("current", manifest), ("legacy_v2", legacy_v2)):
                for name, mutate in mutations:
                    with self.subTest(version=version, mutation=name):
                        malformed = copy.deepcopy(original)
                        mutate(malformed)
                        with self.assertRaises(ValueError):
                            load_report_manifest(malformed)
            detached_scores = copy.deepcopy(manifest)
            detached_scores["regions"][0]["global_assessment"]["choices"][0]["aicc"] = 98765.0
            with self.assertRaises(ValueError):
                load_report_manifest(detached_scores)
            first = result.region_results[0]
            second = replace(
                first, region=replace(first.region, region_id="region-b"),
                recommendation=replace(first.recommendation, region_id="region-b"),
                final_decision=replace(first.final_decision, region_id="region-b"),
                fits=tuple(replace(fit, region_id="region-b") for fit in first.fits),
            )
            ordered_regions = (first, second)
            plan = replace(
                result.plan,
                selected_regions=tuple(item.region for item in ordered_regions),
                recommendations=tuple(item.recommendation for item in ordered_regions),
                final_decisions=tuple(item.final_decision for item in ordered_regions),
            )
            plan = replace(plan, content_sha256=analysis_plan_content_sha256(plan))
            ordered = write_report_manifest(
                replace(result, plan=plan, region_results=ordered_regions), root / "ordered",
            )
            ordered["regions"].reverse()
            with self.assertRaises(ValueError):
                load_report_manifest(ordered)

    def test_writer_rejects_incomplete_or_unregistered_region_results(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            mutations = (
                lambda invalid: setattr(invalid, "region_results", ()),
                lambda invalid: setattr(invalid.region_results[0].fits[0], "filepath", str(root / "unregistered.asc")),
            )
            for index, mutate in enumerate(mutations):
                with self.subTest(case=index):
                    invalid = _staged_reporting_result(str(root / "source.asc"))
                    mutate(invalid)
                    output = root / f"invalid-{index}"
                    with self.assertRaises(ValueError):
                        write_report_manifest(invalid, output)
                    self.assertFalse(output.exists())

    def test_v2_reader_is_closed_world_and_rejects_future_versions(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "summary_manifest.json"
            result = _staged_reporting_result(str(Path(tmpdir) / "source.asc"))
            write_report_manifest(result, Path(tmpdir) / "report")
            payload = json.loads(
                (Path(tmpdir) / "report" / "summary_manifest.json").read_text(encoding="utf-8")
            )
            payload["unexpected"] = True
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "unknown field"):
                load_report_manifest(path)
            payload.pop("unexpected")
            payload["schema_version"] = "sers-report-manifest/v3"
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Unsupported report manifest schema_version"):
                load_report_manifest(path)

    def test_v2_asset_descriptors_reject_unsafe_paths_sizes_hashes_and_directories(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            asset = root / "asset.png"
            asset.write_bytes(b"asset")
            report = root / "report"
            write_report_manifest(
                _staged_reporting_result(str(root / "source.asc")),
                report,
                assets={"region_components": (asset,)},
            )
            manifest_path = report / "summary_manifest.json"
            original = json.loads(manifest_path.read_text(encoding="utf-8"))
            invalid_cases = (
                ("path", "", "unsafe"),
                ("path", ".", "unsafe"),
                ("path", "..", "unsafe"),
                ("path", "assets/region_components", "file"),
                ("byte_size", True, "byte_size"),
                ("byte_size", 1.5, "byte_size"),
                ("byte_size", -1, "byte_size"),
                ("sha256", "g" * 64, "sha256"),
            )

            for field, value, message in invalid_cases:
                with self.subTest(field=field, value=value):
                    payload = json.loads(json.dumps(original))
                    payload["assets"][0][field] = value
                    manifest_path.write_text(json.dumps(payload), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, message):
                        load_report_manifest(manifest_path)

    def test_v2_promotion_failure_rolls_back_exact_prior_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            output = root / "report"
            output.mkdir()
            prior = output / "prior.bin"
            prior.write_bytes(b"exact prior output")
            real_replace = os.replace
            calls = 0

            def fail_second_rename(source, destination):
                nonlocal calls
                calls += 1
                if calls == 2:
                    raise OSError("injected promotion failure")
                return real_replace(source, destination)

            with patch("sers_core.reporting.os.replace", side_effect=fail_second_rename):
                with self.assertRaisesRegex(ReportPublicationError, "promotion"):
                    write_report_manifest(
                        _staged_reporting_result(str(root / "source.asc")),
                        output,
                    )

            self.assertEqual((output / "prior.bin").read_bytes(), b"exact prior output")
            self.assertEqual(list(root.glob(".report.recovery-backup-*")), [])
            self.assertEqual(list(root.glob(".report.staging-*")), [])

    def test_v2_completed_promotion_survives_backup_cleanup_failure(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            output = root / "report"
            output.mkdir()
            (output / "prior.bin").write_bytes(b"previous output")
            with (
                patch(
                    "sers_core.reporting.shutil.rmtree",
                    side_effect=PermissionError("injected backup cleanup denial"),
                ) as cleanup,
                self.assertLogs("sers_core.reporting", level="WARNING") as captured,
            ):
                manifest = write_report_manifest(
                    _staged_reporting_result(str(root / "source.asc")),
                    output,
                )

            manifest_path = output / "summary_manifest.json"
            self.assertTrue(load_report_manifest(manifest_path).publishable)
            self.assertEqual(json.loads(manifest_path.read_text(encoding="utf-8")), manifest)
            self.assertFalse((output / "prior.bin").exists())
            backups = list(root.glob(".report.recovery-backup-*"))
            self.assertEqual(len(backups), 1)
            self.assertEqual((backups[0] / "prior.bin").read_bytes(), b"previous output")
            cleanup.assert_called_once_with(backups[0])
            self.assertIn("Report saved successfully", captured.output[0])
            self.assertIn(str(backups[0]), captured.output[0])
            self.assertEqual(list(root.glob(".report.staging-*")), [])

    def test_v2_failed_rollback_preserves_recoverable_prior_backup(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            output = root / "report"
            output.mkdir()
            (output / "prior.bin").write_bytes(b"only recoverable prior output")
            real_replace = os.replace
            calls = 0

            def fail_promotion_and_rollback(source, destination):
                nonlocal calls
                calls += 1
                if calls in {2, 3}:
                    raise OSError(f"injected rename failure {calls}")
                return real_replace(source, destination)

            with patch(
                "sers_core.reporting.os.replace",
                side_effect=fail_promotion_and_rollback,
            ):
                with self.assertRaisesRegex(
                    ReportPublicationError,
                    "recoverable backup",
                ) as raised:
                    write_report_manifest(
                        _staged_reporting_result(str(root / "source.asc")),
                        output,
                    )

            backups = list(root.glob(".report.recovery-backup-*"))
            self.assertEqual(backups, [raised.exception.recovery_backup])
            self.assertFalse(output.exists())
            self.assertEqual(
                (backups[0] / "prior.bin").read_bytes(),
                b"only recoverable prior output",
            )
            self.assertEqual(list(root.glob(".report.staging-*")), [])

    def test_schema_less_v1_is_byte_immutable_read_only_legacy(self) -> None:
        fixture = (
            b'{\n  "base_dir": "D:/legacy/source",\n'
            b'  "output_dir": "D:/legacy/report",\n'
            b'  "peak_mode": "single",\n  "selected_roi": [2210.0, 2250.0]\n}\n'
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "summary_manifest.json"
            path.write_bytes(fixture)
            loaded = load_report_manifest(path)

            self.assertIsInstance(loaded, LegacyReportManifestView)
            self.assertTrue(loaded.is_legacy)
            self.assertFalse(loaded.publishable)
            with self.assertRaises(TypeError):
                loaded["peak_mode"] = "dual"
            self.assertEqual(path.read_bytes(), fixture)

    def test_explicit_v2_png_writer_uses_generic_region_component_assets(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            output = Path(tmpdir) / "report"
            result = _staged_reporting_result(str(Path(tmpdir) / "source.asc"))
            self.assertEqual(len(result.region_results), 1)
            manifest = all_data_summary_to_png(
                result,
                output,
                generated_at="2026-08-28T12:00:00Z",
            )

            self.assertEqual(manifest["schema_version"], REPORT_MANIFEST_SCHEMA_VERSION)
            self.assertEqual(
                {asset["kind"] for asset in manifest["assets"]},
                {"analysis_report", "center_voltage", "fit_overlays", "voltage-matrix-qc",
                 "global-model-evidence", "spot-slope-small-multiples", "aggregate-slope-forest"},
            )
            analysis_report = next(
                asset
                for asset in manifest["assets"]
                if asset["kind"] == "analysis_report"
            )
            self.assertEqual(analysis_report["path"], "analysis_report.md")
            self.assertEqual(
                {
                    (asset["kind"], Path(asset["path"]).name)
                    for asset in manifest["assets"]
                    if Path(asset["path"]).suffix == ".png"
                },
                {
                    ("center_voltage", "all_region-a_component-a_voltage.png"),
                    ("center_voltage", "all_region-a_component-b_voltage.png"),
                    ("fit_overlays", "all_region-a_source_fit.png"),
                    ("voltage-matrix-qc", "all_region-a_voltage-matrix-qc.png"),
                    ("global-model-evidence", "all_region-a_global-model-evidence.png"),
                    ("spot-slope-small-multiples", "all_region-a_spot-slope-small-multiples.png"),
                    ("aggregate-slope-forest", "all_region-a_aggregate-slope-forest.png"),
                },
            )
            self.assertTrue(
                all((output / asset["path"]).is_file() for asset in manifest["assets"])
            )
            from PIL import Image
            asset_paths = {asset["path"] for asset in manifest["assets"]}
            for asset in manifest["assets"]:
                path = Path(asset["path"])
                if path.suffix == ".png" and asset["kind"] != "center_voltage":
                    self.assertIn(path.with_suffix(".pdf").as_posix(), asset_paths)
                    with Image.open(output / path) as image:
                        self.assertGreaterEqual(min(image.info["dpi"]), 300)

    def test_png_writer_preserves_published_gallery_assets_without_closing_ui_figures(self) -> None:
        from sers_core.plotting import build_analysis_gallery_result
        from sers_core.types import MANDATORY_GALLERY_FIGURE_NAMES

        with tempfile.TemporaryDirectory() as tmpdir:
            result = _global_reporting_result(str(Path(tmpdir) / "source.asc"))
            gallery = build_analysis_gallery_result(result)
            self.assertEqual(gallery.status, "complete")
            result = replace(result, gallery_result=gallery)
            figure_numbers = {figure.number for figure in gallery.figures.values()}
            original_canvases = {key: figure.canvas for key, figure in gallery.figures.items()}
            original_sizes = {key: tuple(figure.get_size_inches()) for key, figure in gallery.figures.items()}
            try:
                output = Path(tmpdir) / "report"
                with (
                    patch(
                        "sers_core.plotting.plt.subplots",
                        side_effect=AssertionError("Report export must not create GUI figure managers."),
                    ),
                    patch(
                        "sers_core.plotting.plt.figure",
                        side_effect=AssertionError("Report export must not create GUI figure managers."),
                    ),
                ):
                    manifest = all_data_summary_to_png(result, output)
                gallery_kinds = {key[1] for key in gallery.figures}
                assets = [asset for asset in manifest["assets"] if asset["kind"] in gallery_kinds]
                self.assertEqual(len(assets), 2 * len(gallery.figures))
                self.assertTrue(set(MANDATORY_GALLERY_FIGURE_NAMES) <= {asset["kind"] for asset in assets})
                loaded = load_report_manifest(output / "summary_manifest.json")
                self.assertTrue(gallery_kinds <= {item["kind"] for item in loaded["plot_manifest"]})
                for asset in assets:
                    signatures = {".png": b"\x89PNG\r\n\x1a\n", ".pdf": b"%PDF"}
                    self.assertTrue((output / asset["path"]).read_bytes().startswith(signatures[Path(asset["path"]).suffix]))
                self.assertTrue(all(reporting.plt.fignum_exists(number) for number in figure_numbers))
                for key, figure in gallery.figures.items():
                    self.assertIs(figure.canvas, original_canvases[key])
                    self.assertEqual(tuple(figure.get_size_inches()), original_sizes[key])
            finally:
                for figure in gallery.figures.values():
                    reporting.plt.close(figure)

    def test_lazy_png_writer_streams_mandatory_gallery_without_caching_figures_on_result(self) -> None:
        from sers_core.types import MANDATORY_GALLERY_FIGURE_NAMES

        with tempfile.TemporaryDirectory() as tmpdir:
            result = _global_reporting_result(str(Path(tmpdir) / "source.asc"))
            self.assertIsNone(result.gallery_result)
            produced = []
            before = set(reporting.plt.get_fignums())

            def track(iterator):
                def tracked(*args, **kwargs):
                    for key, figure in iterator(*args, **kwargs):
                        self.assertTrue(all(not previous.axes for previous in produced))
                        produced.append(figure)
                        yield key, figure
                return tracked

            with (
                patch.object(reporting, "iter_staged_fit_overlay_figures", track(reporting.iter_staged_fit_overlay_figures)),
                patch.object(reporting, "iter_analysis_gallery_figures", track(reporting.iter_analysis_gallery_figures)),
                patch("sers_core.plotting.plt.figure", side_effect=AssertionError("GUI figure manager")),
            ):
                manifest = all_data_summary_to_png(result, Path(tmpdir) / "report")
            self.assertIsNone(result.gallery_result)
            self.assertTrue(set(MANDATORY_GALLERY_FIGURE_NAMES) <= {asset["kind"] for asset in manifest["assets"]})
            self.assertTrue(produced and all(not figure.axes for figure in produced))
            self.assertEqual(set(reporting.plt.get_fignums()), before)

    def test_lazy_gallery_save_failure_preserves_prior_report_and_closes_generated_figures(self) -> None:
        from matplotlib.figure import Figure

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            output = root / "report"
            output.mkdir()
            prior = output / "prior.bin"
            prior.write_bytes(b"prior report")
            result = _global_reporting_result(str(root / "source.asc"))
            original_save = Figure.savefig
            original_gallery = reporting.iter_analysis_gallery_figures
            produced = []

            def tracked(*args, **kwargs):
                for key, figure in original_gallery(*args, **kwargs):
                    produced.append(figure)
                    yield key, figure

            def save(figure, destination, *args, **kwargs):
                if "global-model-evidence" in str(destination):
                    raise RuntimeError("Synthetic gallery save failure")
                return original_save(figure, destination, *args, **kwargs)

            with (
                patch.object(reporting, "iter_analysis_gallery_figures", tracked),
                patch.object(Figure, "savefig", save),
                self.assertRaisesRegex(RuntimeError, "Synthetic gallery save failure"),
            ):
                all_data_summary_to_png(result, output)
            self.assertEqual(prior.read_bytes(), b"prior report")
            self.assertEqual(list(output.iterdir()), [prior])
            self.assertTrue(produced and all(not figure.axes for figure in produced))
            self.assertFalse(any(path.name.startswith(".report.") for path in root.iterdir()))

    def test_staged_report_publishes_detailed_analysis_methodology(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            output = root / "report"
            write_report_manifest(
                _staged_reporting_result(str(root / "source.asc")),
                output,
                generated_at="2026-08-28T12:00:00Z",
            )

            report_path = output / "analysis_report.md"
            self.assertTrue(report_path.is_file())
            validated_manifest = load_report_manifest(output / "summary_manifest.json")
            report_asset = next(
                asset
                for asset in validated_manifest["assets"]
                if asset["kind"] == "analysis_report"
            )
            self.assertEqual(report_asset["path"], "analysis_report.md")

            report = report_path.read_text(encoding="utf-8")
            for section in (
                "## Acquisition and preprocessing",
                "## Region selection and model decisions",
                "## Fit results",
                "## Provenance limits",
            ):
                with self.subTest(section=section):
                    self.assertIn(section, report)
            for value in (
                '"normalization":"minmax"',
                '"method":"arpls"',
                '"provider_version":"1.2.1"',
                '"minimum_prominence_noise_ratio":3.0',
                '"smoothing_window_cm1":null',
                '"search_range_cm1":[2200.0,2280.0]',
                '"warnings":[]',
                '"model_family":"pseudo_voigt"',
                '"center_cm1":2228.0',
                '"flags":["white_residuals"]',
            ):
                with self.subTest(value=value):
                    self.assertIn(value, report)

    def test_cancelled_v2_report_writer_leaves_no_partial_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            output = Path(tmpdir) / "report"
            calls = 0

            def cancel_after_staging() -> bool:
                nonlocal calls
                calls += 1
                return calls >= 2

            with self.assertRaisesRegex(RuntimeError, "cancel"):
                write_report_manifest(
                    _staged_reporting_result(str(Path(tmpdir) / "source.asc")),
                    output,
                    cancel_check=cancel_after_staging,
                )
            self.assertFalse(output.exists())
            self.assertEqual(list(Path(tmpdir).glob(".*.staging-*")), [])


class AssessedReportTests(unittest.TestCase):
    def test_assessment_path_redaction_handles_embedded_unicode_windows_unc_file_uri_and_posix(self) -> None:
        value = (
            "Windows C:\\사용자 이름\\측정 data.asc; "
            "UNC \\\\server\\공유 폴더\\raw data.csv; "
            "URI file:///D:/사용자 이름/raw data.txt; "
            "POSIX /tmp/실험 데이터/raw data.json"
        )
        redacted = _redact_paths(value)
        self.assertEqual(redacted.count("<path>"), 4)
        for leaked in ("사용자 이름", "공유 폴더", "/tmp/", "file:///"):
            self.assertNotIn(leaked, redacted)

    def test_assessed_no_eligible_report_preserves_methodology_and_rejections(self) -> None:
        profile = built_in_acquisition_profile()
        candidate = PeakCandidate(
            candidate_id="candidate-cn-2228",
            center_cm1=2228.125,
            prominence=17.25,
            width_cm1=3.5,
            support_record_count=3,
            total_record_count=5,
            support_fraction=0.6,
            observations=(
                PeakObservation(
                    record_id="record-1",
                    sample_index=7,
                    center_cm1=2228.125,
                    prominence=17.25,
                    width_cm1=3.5,
                    left_base_cm1=2226.5,
                    right_base_cm1=2229.75,
                    plateau_width_cm1=None,
                    flags=("baseline_sensitive",),
                ),
            ),
            flags=("baseline_sensitive", "width_unavailable"),
        )
        paired_candidate = replace(
            candidate,
            candidate_id="candidate-cn-2232",
            center_cm1=2232.125,
        )
        candidates = CandidateSet(
            search_range_cm1=profile.region_search.search_range_cm1,
            candidates=(candidate, paired_candidate),
            config=profile.discovery,
            record_ids=("record-1", "record-2", "record-3", "record-4", "record-5"),
            warnings=(
                "arPLS did not converge for record-3",
                "candidate-cn-2228 is baseline sensitive",
            ),
        )
        region = SelectedRegion(
            region_id="region-cn",
            bounds_cm1=(2220.0, 2236.0),
            candidate_ids=(candidate.candidate_id,),
            selection_origin="cli_plan",
            rationale="Candidate-centered assessed region.",
        )
        paired_region = SelectedRegion(
            region_id="region-cn-paired",
            bounds_cm1=(2220.0, 2236.0),
            candidate_ids=(candidate.candidate_id, paired_candidate.candidate_id),
            selection_origin="cli_plan",
            rationale="Two-candidate assessed region.",
        )
        choices = (
            ModelChoice("pseudo_voigt", 1),
            ModelChoice("asymmetric_pseudo_voigt", 1),
            ModelChoice("pseudo_voigt", 2),
            ModelChoice("asymmetric_pseudo_voigt", 2),
        )
        rejection_reasons = (
            "single_component_residual_structure",
            "asymmetric_covariance_ill_conditioned",
            "two_component_unresolved_peak",
            "asymmetric_two_component_no_converged_basin",
        )
        residual_flags = (
            "residual_shoulders",
            "residual_autocorrelation",
            "unresolved_peak",
            "fit_nonconvergence",
        )
        assessments = tuple(
            ModelAssessment(
                choice=choice,
                record_count=5,
                n_points=81,
                n_parameters=5 if choice.component_count == 1 else 10,
                neg2_log_likelihood=100.0 + index,
                aic=110.0 + index,
                aicc=111.0 + index,
                bic=112.0 + index,
                chi2=float(
                    81 - (5 if choice.component_count == 1 else 10)
                ),
                chi2_dof=(
                    81 - (5 if choice.component_count == 1 else 10)
                ),
                reduced_chi2=1.0,
                chi2_p_value=float(
                    gammaincc(
                        (
                            81
                            - (
                                5
                                if choice.component_count == 1
                                else 10
                            )
                        )
                        / 2.0,
                        (
                            81
                            - (
                                5
                                if choice.component_count == 1
                                else 10
                            )
                        )
                        / 2.0,
                    )
                ),
                covariance_condition=10.0**(index + 3),
                eligible=False,
                rejection_reasons=(rejection_reasons[index],),
                residuals=(
                    ResidualDiagnostics(
                        mean_standardized=0.1 * index,
                        std_standardized=1.0 + index,
                        lag1_autocorrelation=0.2 + index,
                        max_abs_standardized=2.0 + index,
                        unresolved_peak_count=index,
                        flags=(residual_flags[index],),
                    ),
                ),
            )
            for index, choice in enumerate(choices)
        )
        provenance = {
            "profile_sha256": acquisition_profile_sha256(profile),
            "normalization": "background_match",
            "discovery_execution": {
                "schema": "nir-discovery-execution/v1",
                "primary_records": [
                    {
                        "record_id": "D:/private/acquisition/source.asc",
                        "input_stage": "sorted_despiked_normalized_full_range",
                        "despike": {"enabled": True, "corrected_indices": [7]},
                        "normalization": {"kind": "background_match_major_peak_excluded_safe"},
                        "baseline": {
                            "method": "arpls",
                            "provider": "pybaselines",
                            "parameters": {"lam": 100000.0},
                        },
                        "noise": {
                            "estimator": "first_difference_mad_div_sqrt2/v1",
                            "sigma": 0.125,
                            "prominence_threshold": 0.375,
                        },
                        "smoothing": {
                            "requested_window_cm1": 1.0,
                            "applied": True,
                            "irregular_grid": False,
                        },
                    }
                ],
            },
        }
        draft = build_analysis_plan_draft(
            lifecycle="assessed",
            acquisition_profile=profile,
            candidates=candidates,
            selected_regions=(region, paired_region),
            recommendations=(
                ComponentRecommendation(
                    region_id=region.region_id,
                    status="no_eligible_model",
                    recommendation=None,
                    assessments=assessments[:2],
                    rationale="Every one-peak alternative was rejected.",
                    assessment_input_sha256="4" * 64,
                ),
                ComponentRecommendation(
                    region_id=paired_region.region_id,
                    status="no_eligible_model",
                    recommendation=None,
                    assessments=assessments,
                    rationale="Every alternative in the two-candidate pool was rejected.",
                    assessment_input_sha256="4" * 64,
                ),
            ),
            preprocessing_provenance=provenance,
        )
        record = SpectralRecord(
            filepath="D:/private/acquisition/source.asc",
            datetime=datetime(2026, 9, 1, tzinfo=timezone.utc),
            voltage=-0.5,
            suffix=1,
            spot_folder="spot-a",
            spot_letter="a",
            wavenumbers=np.asarray([2220.0, 2236.0]),
            intensities=np.asarray([1.0, 2.0]),
        )
        result = AnalysisResult(
            records=[record],
            raw_records=[record],
            draft=draft,
            plan=None,
            region_results=[],
            diagnostics={},
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            first_output = root / "first" / "assessment"
            second_output = root / "second" / "assessment"
            first = reporting.write_assessment_report(
                result,
                first_output,
                generated_at="2026-09-01T00:00:00.000000Z",
            )
            second = reporting.write_assessment_report(
                result,
                second_output,
                generated_at="2026-09-01T00:00:00.000000Z",
            )

            manifest = first.manifest
            self.assertEqual(manifest["schema_version"], "sers-assessment-report-manifest/v1")
            self.assertEqual(manifest["type"], "sers-assessment-report-manifest")
            self.assertEqual(manifest["draft"]["artifact_type"], "analysis_plan_draft")
            self.assertEqual(manifest["assessment"]["execution_state"], "assessment_only")
            self.assertEqual(manifest["assessment"]["decision_state"], "unresolved")
            self.assertEqual(manifest["assessment"]["final_fit_state"], "not_run")
            self.assertEqual(
                manifest["assessment"]["no_eligible_region_ids"],
                [region.region_id, paired_region.region_id],
            )
            self.assertNotIn("plan", manifest)
            self.assertNotIn("regions", manifest)
            self.assertNotIn("final_decisions", manifest)
            self.assertNotIn("fits", manifest)
            self.assertIsNone(manifest["draft"]["recommendations"][0]["recommendation"])
            self.assertEqual(
                [
                    item["eligible"]
                    for recommendation in manifest["draft"]["recommendations"]
                    for item in recommendation["assessments"]
                ],
                [False] * 6,
            )
            self.assertEqual(
                [
                    item["choice"]["component_count"]
                    for recommendation in manifest["draft"]["recommendations"]
                    for item in recommendation["assessments"]
                ],
                [1, 1, 1, 1, 2, 2],
            )
            self.assertEqual(
                [
                    item["rejection_reasons"][0]
                    for recommendation in manifest["draft"]["recommendations"]
                    for item in recommendation["assessments"]
                ],
                list(rejection_reasons[:2]) + list(rejection_reasons),
            )
            self.assertEqual(manifest["draft"]["candidates"]["warnings"], list(candidates.warnings))
            self.assertEqual(manifest["draft"]["preprocessing_provenance"], provenance)

            manifest_path = first_output / "assessment_manifest.json"
            report_path = first_output / "assessment_report.md"
            second_report = second_output / "assessment_report.md"
            self.assertTrue(manifest_path.is_file())
            self.assertTrue(report_path.is_file())
            first_report_bytes = report_path.read_bytes()
            self.assertEqual(first_report_bytes, second_report.read_bytes())
            self.assertNotIn(b"\r\n", first_report_bytes)
            self.assertTrue(first_report_bytes.endswith(b"\n"))
            report_asset = manifest["assets"][0]
            self.assertEqual(report_asset["kind"], "assessment_report")
            self.assertEqual(report_asset["path"], "assessment_report.md")
            self.assertEqual(report_asset["sha256"], hashlib.sha256(first_report_bytes).hexdigest())
            self.assertEqual(report_asset["byte_size"], len(first_report_bytes))

            report = first_report_bytes.decode("utf-8")
            for value in (
                "2228.125",
                "17.25",
                "support_record_count\":3",
                "baseline_sensitive",
                "width_unavailable",
                "arpls",
                "first_difference_mad_div_sqrt2/v1",
                "prominence_threshold\":0.375",
                "requested_window_cm1\":1.0",
                '"chi2":76.0',
                '"chi2_dof":76',
                '"reduced_chi2":',
                '"chi2_p_value":',
                *rejection_reasons,
                *residual_flags,
            ):
                with self.subTest(value=value):
                    self.assertIn(value, report)
            self.assertNotIn("Fit results", report)
            self.assertIn("# SERS/Raman assessed methodology report", report)
            self.assertNotIn("D:/private/acquisition/source.asc", report)
            self.assertNotIn(str(first_output), report)

            with self.assertRaises(ValueError):
                load_report_manifest(manifest_path)
            self.assertTrue(reporting.load_assessment_report_manifest(manifest_path).publishable)
            report_path.write_bytes(first_report_bytes + b"!")
            with self.assertRaises(ValueError):
                reporting.load_assessment_report_manifest(manifest_path)

            cancelled_output = root / "cancelled"
            calls = 0

            def cancel_after_staging() -> bool:
                nonlocal calls
                calls += 1
                return calls >= 2

            with self.assertRaisesRegex(RuntimeError, "cancel"):
                reporting.write_assessment_report(
                    result,
                    cancelled_output,
                    generated_at="2026-09-01T00:00:00.000000Z",
                    cancel_check=cancel_after_staging,
                )
            self.assertFalse(cancelled_output.exists())
            self.assertEqual(list(root.glob(".cancelled.assessment-staging-*")), [])

            overwrite_output = root / "overwrite"
            reporting.write_assessment_report(
                result,
                overwrite_output,
                generated_at="2026-09-01T00:00:00.000000Z",
            )
            real_replace = os.replace

            def make_backup_read_only(source, destination):
                real_replace(source, destination)
                if ".assessment-backup-" in str(destination):
                    os.chmod(destination, stat.S_IREAD)

            try:
                with patch(
                    "sers_core.assessment_reporting.os.replace",
                    side_effect=make_backup_read_only,
                ):
                    reporting.write_assessment_report(
                        result,
                        overwrite_output,
                        generated_at="2026-09-01T00:00:00.000000Z",
                    )
            finally:
                for leftover in root.glob(".overwrite.assessment-backup-*"):
                    os.chmod(leftover, stat.S_IRWXU)
            self.assertEqual(list(root.glob(".overwrite.assessment-backup-*")), [])


def test_global_analysis_report_serializes_matrix_model_full_covariance_and_slope_provenance() -> None:
    StagedReportingV2Tests(
        "test_global_analysis_report_serializes_matrix_model_full_covariance_and_slope_provenance"
    ).debug()


def test_report_encodes_local_linear_interval_or_unavailable_reason_without_nonstandard_nan() -> None:
    StagedReportingV2Tests(
        "test_report_encodes_local_linear_interval_or_unavailable_reason_without_nonstandard_nan"
    ).debug()


def _task13_write_json(artifact_dir: Path, name: str, payload: object) -> Path:
    artifact_dir.mkdir(parents=True, exist_ok=True)
    target = artifact_dir / name
    encoded = (
        json.dumps(payload, allow_nan=False, sort_keys=True, separators=(",", ":"))
        + "\n"
    ).encode("utf-8")
    if target.exists():
        assert target.read_bytes() == encoded, f"immutable evidence differs: {target}"
    else:
        target.write_bytes(encoded)
    assert json.loads(target.read_text(encoding="utf-8")) == json.loads(encoded)
    assert b"NaN" not in encoded and b"Infinity" not in encoded
    return target


def test_complete_and_no_eligible_global_exports_are_additive_and_json_standard(
    tmp_path: Path,
) -> None:
    artifact_dir = tmp_path / "artifacts"
    artifact_dir.mkdir()
    with tempfile.TemporaryDirectory(dir=artifact_dir) as tmpdir:
        root = Path(tmpdir)
        complete = _global_reporting_result(
            str(artifact_dir / "task-13-reporting-source.asc")
        )
        complete_publication = write_report_manifest(
            complete,
            root / "complete",
            generated_at="2026-09-04T00:00:00.000000Z",
        )
        complete_path = _task13_write_json(
            artifact_dir,
            "task-13-complete-report.json",
            dict(complete_publication),
        )
        complete_payload = json.loads(complete_path.read_text(encoding="utf-8"))
        assert complete_payload["schema_version"] == REPORT_MANIFEST_SCHEMA_VERSION
        assert complete_payload["type"] == "sers-report-manifest"
        region_payload = complete_payload["regions"][0]
        assert region_payload["voltage_matrices"]
        assert region_payload["global_assessment"]["choices"][0]["matrix_fits"]
        assert region_payload["spot_slopes"]
        assert region_payload["slope_covariance"]
        assert region_payload["aggregate_slopes"]
        assert complete_payload["plot_manifest"] == []

        resolved = complete.plan
        assert resolved is not None
        ineligible = tuple(
            replace(
                assessment,
                eligible=False,
                rejection_reasons=("no_eligible_fixture",),
            )
            for assessment in resolved.recommendations[0].assessments
        )
        recommendation = replace(
            resolved.recommendations[0],
            status="no_eligible_model",
            recommendation=None,
            assessments=ineligible,
        )
        draft = build_analysis_plan_draft(
            lifecycle="assessed",
            acquisition_profile=resolved.acquisition_profile,
            candidates=resolved.candidates,
            selected_regions=resolved.selected_regions,
            recommendations=(recommendation,),
            preprocessing_provenance=resolved.preprocessing_provenance,
        )
        assessment_only = AnalysisResult(
            records=complete.records,
            raw_records=complete.raw_records,
            draft=draft,
            plan=None,
            region_results=(),
            diagnostics={},
        )
        assessment_publication = reporting.write_assessment_report(
            assessment_only,
            root / "assessment-only",
            generated_at="2026-09-04T00:00:00.000000Z",
        )
        assessment_path = _task13_write_json(
            artifact_dir,
            "task-13-no-eligible-report.json",
            dict(assessment_publication.manifest),
        )
        assessment_payload = json.loads(assessment_path.read_text(encoding="utf-8"))
        assert assessment_payload["assessment"] == {
            "execution_state": "assessment_only",
            "decision_state": "unresolved",
            "final_fit_state": "not_run",
            "no_eligible_region_ids": [recommendation.region_id],
        }
        assert "regions" not in assessment_payload
        assert "matrix_provenance" not in assessment_payload
        assert all(
            not item["eligible"]
            for item in assessment_payload["draft"]["recommendations"][0]["assessments"]
        )


if __name__ == "__main__":
    unittest.main()
