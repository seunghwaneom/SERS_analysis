from __future__ import annotations

import copy
from dataclasses import replace
import json
from pathlib import Path

import pytest

from sers_core import assessment_reporting
from sers_core.config import (
    analysis_plan_content_sha256,
    build_analysis_plan_draft,
    built_in_acquisition_profile,
)
from sers_core.reporting import _plain_json
from sers_core.scenarios import analysis_plan_from_dict, archived_analysis_plan_from_dict
from sers_core.types import (
    AnalysisResult,
    CandidateSet,
    ComponentRecommendation,
    ModelAssessment,
    ModelChoice,
    PeakCandidate,
    SelectedRegion,
    freeze_json_mapping,
)


def _no_eligible_result() -> AnalysisResult:
    profile = built_in_acquisition_profile()
    candidates = tuple(
        PeakCandidate(
            f"candidate-{index}", center, 1.0, 2.0, 1, 1, 1.0, (),
        )
        for index, center in enumerate((2200.0, 2240.0))
    )
    regions = tuple(
        SelectedRegion(
            f"region-{index}", (candidate.center_cm1 - 5.0, candidate.center_cm1 + 5.0),
            (candidate.candidate_id,), "automatic", "Selected supported peak.",
        )
        for index, candidate in enumerate(candidates)
    )
    assessments = tuple(
        ModelAssessment(
            choice=ModelChoice(family, 1), record_count=1, n_points=0,
            n_parameters=parameter_count, neg2_log_likelihood=None, aic=None,
            aicc=None, bic=None, covariance_condition=None, eligible=False,
            rejection_reasons=("fit_failed",), residuals=(), fit_status="fit_failed",
        )
        for family, parameter_count in (("pseudo_voigt", 4), ("asymmetric_pseudo_voigt", 5))
    )
    draft = build_analysis_plan_draft(
        lifecycle="assessed",
        acquisition_profile=profile,
        candidates=CandidateSet(
            (2180.0, 2300.0), candidates, profile.discovery, ("synthetic.asc",),
        ),
        selected_regions=regions,
        recommendations=tuple(
            ComponentRecommendation(
                region_id=region.region_id, status="no_eligible_model",
                recommendation=None, assessments=assessments,
                rationale="Neither model converged.",
                assessment_input_sha256=str(index + 1) * 64,
            )
            for index, region in enumerate(regions)
        ),
        preprocessing_provenance={},
    )
    return AnalysisResult(
        records=[], raw_records=[], draft=draft, plan=None,
        region_results=[], diagnostics={},
    )


def test_historical_no_eligible_report_retains_assessment_and_original_hash(tmp_path: Path) -> None:
    result = _no_eligible_result()
    source = result.draft
    region = SelectedRegion(
        "merged-region", (2195.0, 2245.0),
        tuple(candidate.candidate_id for candidate in source.candidates.candidates),
        "manual", "Selected supported candidates together.",
    )
    recommendation = replace(
        source.recommendations[0],
        region_id=region.region_id,
        assessments=tuple(
            replace(assessment, choice=ModelChoice(assessment.choice.family, 2))
            for assessment in source.recommendations[0].assessments
        ),
    )
    current = build_analysis_plan_draft(
        lifecycle="assessed",
        acquisition_profile=source.acquisition_profile,
        candidates=source.candidates,
        selected_regions=(region,),
        recommendations=(recommendation,),
        preprocessing_provenance={"legacy_requested_choice": {"component_count": 2}},
    )
    publication = assessment_reporting.write_assessment_report(
        replace(result, draft=current), tmp_path / "report",
    )
    historical = replace(current, preprocessing_provenance=freeze_json_mapping({}))
    historical = replace(historical, content_sha256=analysis_plan_content_sha256(historical))
    manifest = copy.deepcopy(publication.manifest)
    manifest["draft"]["preprocessing_provenance"] = {}
    manifest["draft"]["content_sha256"] = historical.content_sha256
    path = publication.output_dir / "assessment_manifest.json"
    archive_bytes = json.dumps(manifest).encode("utf-8")
    path.write_bytes(archive_bytes)

    loaded = assessment_reporting.load_assessment_report_manifest(path)
    assert _plain_json(loaded["draft"]) == manifest["draft"]
    assert path.read_bytes() == archive_bytes
    with pytest.raises(TypeError):
        loaded["draft"]["lifecycle"] = "regions_selected"
    archived = archived_analysis_plan_from_dict(manifest["draft"])
    assert archived == historical
    assert archived.recommendations[0].status == "no_eligible_model"
    assert analysis_plan_from_dict(manifest["draft"]).lifecycle == "regions_selected"
    with pytest.raises(ValueError):
        assessment_reporting.write_assessment_report(
            replace(result, draft=archived), tmp_path / "republished",
        )

    tampered = copy.deepcopy(manifest)
    tampered["draft"]["recommendations"][0]["assessments"][0]["rejection_reasons"] = []
    with pytest.raises(ValueError, match="content_sha256"):
        assessment_reporting.load_assessment_report_manifest(tampered)


@pytest.mark.parametrize("tampering", ["swapped_regions", "changed_rejection"])
def test_assessment_manifest_rejects_evidence_diverging_from_draft(
    tmp_path: Path, tampering: str,
) -> None:
    publication = assessment_reporting.write_assessment_report(
        _no_eligible_result(), tmp_path / "report",
    )
    manifest_path = publication.output_dir / "assessment_manifest.json"
    assert assessment_reporting.load_assessment_report_manifest(manifest_path).publishable
    manifest = copy.deepcopy(publication.manifest)
    if tampering == "swapped_regions":
        manifest["global_assessments"].reverse()
    else:
        manifest["global_assessments"][0]["choices"][0]["rejection_reasons"] = [
            "covariance_ill_conditioned",
        ]

    with pytest.raises(ValueError, match="draft recommendation"):
        assessment_reporting.load_assessment_report_manifest(manifest)


def test_assessment_publication_preserves_backup_after_postcommit_cleanup_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    output = tmp_path / "report"
    output.mkdir()
    prior_bytes = b"Exact previous report contents\x00\xff"
    (output / "previous.bin").write_bytes(prior_bytes)
    remove_tree = assessment_reporting._remove_export_tree
    failed = False

    def fail_first_backup_removal(path: Path, *, ignore_errors: bool = False) -> None:
        nonlocal failed
        if ".assessment-backup-" in path.name and not failed:
            failed = True
            raise PermissionError("A previous-output file is still open.")
        remove_tree(path, ignore_errors=ignore_errors)

    monkeypatch.setattr(assessment_reporting, "_remove_export_tree", fail_first_backup_removal)
    publication = assessment_reporting.write_assessment_report(
        _no_eligible_result(), output, generated_at="2026-09-01T00:00:00Z",
    )

    loaded = assessment_reporting.load_assessment_report_manifest(
        publication.output_dir / "assessment_manifest.json",
    )
    assert loaded.publishable
    assert (output / "assessment_report.md").is_file()
    assert not (output / "previous.bin").exists()
    backups = list(tmp_path.glob(".report.assessment-backup-*"))
    assert len(backups) == 1
    assert (backups[0] / "previous.bin").read_bytes() == prior_bytes
    assert list(tmp_path.glob(".report.assessment-staging-*")) == []
