from __future__ import annotations

import copy
from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from sers_core import assessment_reporting
from sers_core.config import analysis_plan_content_sha256
from sers_core.reporting import _plain_json
from sers_core.scenarios import analysis_plan_from_dict, archived_analysis_plan_from_dict, analysis_plan_to_dict
from sers_core.types import (
    AnalysisResult,
    ModelChoice,
    SelectedRegion,
    freeze_json_mapping,
)


_ARCHIVE = Path(__file__).parent / "fixtures" / "historical_assessment_v1.json"


def _no_eligible_result() -> AnalysisResult:
    draft = archived_analysis_plan_from_dict(json.loads(_ARCHIVE.read_text(encoding="utf-8")))
    return AnalysisResult(
        records=[], raw_records=[], draft=draft, plan=None,
        region_results=[], diagnostics={},
    )


def _historical_publication(output: Path, draft=None):
    manifest = json.loads((_ARCHIVE.parent / "historical_assessment_manifest_v1.json").read_text(encoding="utf-8"))
    if draft is not None:
        from sers_core.reporting import _assessment_payload
        manifest["draft"] = analysis_plan_to_dict(draft)
        manifest["global_assessments"] = [_assessment_payload(item) for item in draft.recommendations]
        manifest["assessment"]["no_eligible_region_ids"] = [item.region_id for item in draft.recommendations]
    output.mkdir()
    (output / "assessment_report.md").write_bytes(
        (_ARCHIVE.parent / "historical_assessment_report_v1.md").read_bytes()
    )
    (output / "assessment_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False), encoding="utf-8"
    )
    return SimpleNamespace(manifest=manifest, output_dir=output)


def test_v2_identity_rejects_archived_status_even_with_recomputed_digest() -> None:
    archived = _no_eligible_result().draft
    payload = analysis_plan_to_dict(archived)
    payload["schema_version"] = 2
    for recommendation in payload["recommendations"]:
        recommendation["warning_codes"] = []
        for assessment in recommendation["assessments"]:
            assessment["warning_codes"] = []
    with pytest.raises(ValueError):
        archived_analysis_plan_from_dict(payload)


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
    current = replace(
        source, selected_regions=(region,), recommendations=(recommendation,),
        preprocessing_provenance=freeze_json_mapping({"legacy_requested_choice": {"component_count": 2}}),
    )
    current = replace(current, content_sha256=analysis_plan_content_sha256(current))
    publication = _historical_publication(tmp_path / "report", current)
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
    publication = _historical_publication(tmp_path / "report")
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
    tmp_path: Path,
) -> None:
    output = tmp_path / "report"
    output.mkdir()
    prior_bytes = b"Exact previous report contents\x00\xff"
    (output / "previous.bin").write_bytes(prior_bytes)
    backup = tmp_path / ".report.assessment-backup-historical"
    backup.mkdir()
    (backup / "previous.bin").write_bytes(prior_bytes)
    output.rename(tmp_path / "old-report")
    publication = _historical_publication(output)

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
