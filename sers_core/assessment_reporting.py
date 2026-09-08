"""Atomic publication of methodology evidence for assessed no-eligible drafts."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import logging
from math import isfinite
import os
from pathlib import Path, PurePosixPath
import re
import secrets
from typing import Any

from .config import validate_analysis_plan_draft
from .plotting import _remove_export_tree
from .scenarios import archived_analysis_plan_from_dict, analysis_plan_to_dict
from .types import AnalysisPlanDraft, AnalysisResult

ASSESSMENT_REPORT_SCHEMA_VERSION = "sers-assessment-report-manifest/v1"
_ASSESSMENT_REPORT_TYPE = "sers-assessment-report-manifest"
_MANIFEST_NAME = "assessment_manifest.json"
_REPORT_NAME = "assessment_report.md"


@dataclass(frozen=True, slots=True)
class AssessmentReportPublication:
    manifest: dict[str, object]
    output_dir: Path


def _json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":"))


def _mapping(value: object) -> Mapping[str, object]:
    return value if isinstance(value, Mapping) else {}


def _safe_execution_provenance(provenance: object) -> dict[str, object]:
    execution = _mapping(_mapping(provenance).get("discovery_execution"))
    records = execution.get("primary_records")
    items = records if isinstance(records, Sequence) and not isinstance(records, (str, bytes)) else ()
    return {
        "schema": execution.get("schema"),
        "primary_record_count": len(items),
        "primary_records": [
            {key: _mapping(record).get(key) for key in ("input_stage", "despike", "normalization", "baseline", "noise", "smoothing")}
            for record in items
        ],
    }


def _public_candidates(candidates: object) -> list[dict[str, object]]:
    values = _mapping(candidates).get("candidates")
    items = values if isinstance(values, Sequence) and not isinstance(values, (str, bytes)) else ()
    return [
        {key: _mapping(item).get(key) for key in (
            "candidate_id", "center_cm1", "prominence", "width_cm1", "support_record_count",
            "total_record_count", "support_fraction", "flags",
        )}
        for item in sorted(items, key=lambda item: str(_mapping(item).get("candidate_id")))
    ]


def _safe_diagnostics(value: object) -> object:
    """Keep structured diagnostics while redacting path-bearing text recursively."""
    if isinstance(value, Mapping):
        return {
            str(key): _safe_diagnostics(item)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_safe_diagnostics(item) for item in value]
    return _redact_paths(value) if isinstance(value, str) else value


_PATH_TOKEN_RE = re.compile(
    r"""
    file://[^\r\n;`"'<>()[\]{}]+
    |(?<![A-Za-z0-9_])[A-Za-z]:[\\/][^\r\n;<>:"|?*`"'()[\]{}]+
    |(?<!\S)\\\\[^\r\n;<>:"|?*`"'()[\]{}]+
    |(?<![A-Za-z0-9_:])/(?:[^\r\n;<>:`"'()[\]{}]+/)*[^\r\n;<>:`"'()[\]{}]+
    """,
    re.VERBOSE,
)


def _redact_paths(text: str) -> str:
    """Redact absolute file paths embedded in prose, including paths with spaces."""
    return _PATH_TOKEN_RE.sub("<path>", text)


def _render_assessment_report(manifest: Mapping[str, object]) -> str:
    draft = _mapping(manifest.get("draft"))
    profile = _mapping(draft.get("acquisition_profile"))
    discovery = _mapping(profile.get("discovery"))
    candidates = _mapping(draft.get("candidates"))
    assessment = _mapping(manifest.get("assessment"))
    lines = [
        "# SERS/Raman assessed methodology report", "",
        "This is an assessment-only report. No model was eligible and no final fit was run.", "",
        "## Assessment state", "", "```json", _json(assessment), "```", "",
        "## Analysis identity", "", "```json", _json({
            "draft_content_sha256": draft.get("content_sha256"),
            "acquisition_profile_schema_version": profile.get("schema_version"),
            "acquisition_profile_id": profile.get("profile_id"),
        }), "```", "",
        "## Acquisition and preprocessing", "", "### Region search", "```json", _json(profile.get("region_search")), "```", "",
        "### Discovery baseline, challenger, and candidate protocol", "```json", _json({
            "baseline": discovery.get("baseline"), "challengers": discovery.get("challengers"),
            "minimum_prominence_noise_ratio": discovery.get("minimum_prominence_noise_ratio"),
            "minimum_width_cm1": discovery.get("minimum_width_cm1"),
            "maximum_width_cm1": discovery.get("maximum_width_cm1"),
            "minimum_separation_cm1": discovery.get("minimum_separation_cm1"),
            "smoothing_window_cm1": discovery.get("smoothing_window_cm1"),
            "warnings": candidates.get("warnings"),
        }), "```", "",
        "### Executed preprocessing provenance", "```json", _json(_safe_execution_provenance(draft.get("preprocessing_provenance"))), "```", "",
        "## Candidates", "", "```json", _json(_public_candidates(candidates)), "```", "",
        "## Region assessments and rejections", "",
    ]
    for recommendation in draft.get("recommendations", []):
        lines.extend(["```json", _json(recommendation), "```", ""])
    if "global_assessments" in manifest:
        lines.extend(["## Global assessment evidence", "", "```json", _json(manifest["global_assessments"]), "```", ""])
    lines.extend([
        "## Diagnostics", "", "```json", _json(_safe_diagnostics(manifest.get("diagnostics"))), "```", "",
        "## Provenance limits", "",
        "Absolute source and output paths, timestamps, raw spectra, and final-fit output are excluded from this Markdown projection. The assessment manifest is the authoritative machine-readable evidence.", "",
    ])
    report = "\n".join(lines)
    report = _redact_paths(report)
    return re.sub(r"\b\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})\b", "<timestamp>", report)


def _require_no_eligible_result(result: AnalysisResult) -> AnalysisPlanDraft:
    if not isinstance(result, AnalysisResult):
        raise ValueError("Assessment reporting requires an AnalysisResult.")
    if result.plan is not None or result.draft is None or result.region_results:
        raise ValueError("Assessment reporting requires an unresolved assessed draft.")
    draft = validate_analysis_plan_draft(result.draft)
    if draft.lifecycle not in {"assessed", "awaiting_decisions"}:
        raise ValueError("Assessment reporting requires an assessed or awaiting_decisions draft.")
    if not draft.recommendations or any(
        recommendation.status != "no_eligible_model" or any(item.eligible for item in recommendation.assessments)
        for recommendation in draft.recommendations
    ):
        raise ValueError("Assessment reporting requires no eligible model in every region.")
    return draft


def _asset(path: Path) -> dict[str, object]:
    payload = path.read_bytes()
    return {"kind": "assessment_report", "path": _REPORT_NAME, "byte_size": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}


def _closed(
    value: object,
    location: str,
    keys: set[str],
    required: set[str] | None = None,
) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{location} must be an object.")
    unknown, missing = set(value) - keys, (required or keys) - set(value)
    if unknown:
        raise ValueError(f"{location} has unknown field: {sorted(unknown)[0]}.")
    if missing:
        raise ValueError(f"{location} is missing required field: {sorted(missing)[0]}.")
    return value


def _validate_json(value: object, location: str = "assessment manifest") -> None:
    if isinstance(value, float) and not isfinite(value):
        raise ValueError(f"{location} contains a non-finite number.")
    if isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError(f"{location} has a non-string key.")
            _validate_json(item, location)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _validate_json(item, location)
    elif value is not None and not isinstance(value, (str, bool, int, float)):
        raise ValueError(f"{location} contains a non-JSON value.")


def _validate_manifest(payload: Mapping[str, object], manifest_dir: Path | None = None) -> Mapping[str, object]:
    top_keys = {"schema_version", "type", "generated_at", "assessment", "draft", "diagnostics", "assets", "global_assessments"}
    data = _closed(payload, "assessment manifest", top_keys, top_keys - {"global_assessments"})
    if data["schema_version"] != ASSESSMENT_REPORT_SCHEMA_VERSION or data["type"] != _ASSESSMENT_REPORT_TYPE:
        raise ValueError("Unsupported assessment report manifest schema or type.")
    if not isinstance(data["generated_at"], str):
        raise ValueError("assessment manifest generated_at must be a string.")
    draft = archived_analysis_plan_from_dict(_closed(data["draft"], "assessment manifest draft", {
        "artifact_type", "schema_version", "lifecycle", "acquisition_profile", "candidates", "suggested_regions", "selected_regions", "recommendations", "partial_decisions", "preprocessing_provenance", "content_sha256",
    }))
    if not isinstance(draft, AnalysisPlanDraft):
        raise ValueError("assessment manifest requires a draft.")
    _require_no_eligible_draft(draft)
    assessment = _closed(data["assessment"], "assessment manifest assessment", {"execution_state", "decision_state", "final_fit_state", "no_eligible_region_ids"})
    expected_ids = [item.region_id for item in draft.recommendations]
    if assessment != {"execution_state": "assessment_only", "decision_state": "unresolved", "final_fit_state": "not_run", "no_eligible_region_ids": expected_ids}:
        raise ValueError("assessment manifest has an inconsistent assessment state.")
    if "global_assessments" in data:
        summaries = data["global_assessments"]
        if not isinstance(summaries, list) or len(summaries) != len(draft.recommendations):
            raise ValueError("assessment manifest global_assessments has inconsistent scope.")
        from .reporting import _assessment_payload, _validate_assessment_payload
        for index, summary in enumerate(summaries):
            _validate_assessment_payload(summary, f"assessment manifest global_assessments[{index}]")
            if summary != _assessment_payload(draft.recommendations[index]):
                raise ValueError(
                    f"assessment manifest global_assessments[{index}] "
                    "does not match its draft recommendation."
                )
    assets = data["assets"]
    if not isinstance(assets, list) or len(assets) != 1:
        raise ValueError("assessment manifest requires exactly one report asset.")
    asset = _closed(assets[0], "assessment manifest asset", {"kind", "path", "byte_size", "sha256"})
    if asset.get("kind") != "assessment_report" or asset.get("path") != _REPORT_NAME or type(asset.get("byte_size")) is not int or asset["byte_size"] < 0 or not isinstance(asset.get("sha256"), str) or not re.fullmatch(r"[0-9a-f]{64}", asset["sha256"]):
        raise ValueError("assessment manifest asset is invalid.")
    if manifest_dir is not None:
        report_path = manifest_dir / PurePosixPath(_REPORT_NAME)
        if not report_path.is_file() or _asset(report_path) != dict(asset):
            raise ValueError("assessment manifest asset does not match its file.")
    _validate_json(data)
    return data


def _require_no_eligible_draft(draft: AnalysisPlanDraft) -> None:
    if draft.lifecycle not in {"assessed", "awaiting_decisions"} or not draft.recommendations or any(
        item.status != "no_eligible_model" or any(assessment.eligible for assessment in item.assessments)
        for item in draft.recommendations
    ):
        raise ValueError("assessment manifest draft is not a no-eligible assessment.")


def load_assessment_report_manifest(source: str | Path | Mapping[str, object]) -> Any:
    """Load a strict v1 assessment report manifest with managed-asset integrity."""
    manifest_dir = None
    if isinstance(source, Mapping):
        payload: object = dict(source)
    else:
        path = Path(source)
        manifest_dir = path.parent
        def pairs(items: list[tuple[str, object]]) -> dict[str, object]:
            if len({key for key, _ in items}) != len(items):
                raise ValueError("Assessment manifest contains duplicate keys.")
            return dict(items)
        payload = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=pairs, parse_constant=lambda value: (_ for _ in ()).throw(ValueError(f"Invalid JSON numeric constant: {value}.")))
    if not isinstance(payload, Mapping):
        raise ValueError("Assessment manifest must contain an object.")
    from .reporting import ReportManifestView
    return ReportManifestView(_validate_manifest(payload, manifest_dir))


def write_assessment_report(result: AnalysisResult, output_dir: str | Path, *, generated_at: str | None = None, cancel_check=None) -> AssessmentReportPublication:
    """Atomically publish a strict no-eligible assessment report and manifest."""
    draft = _require_no_eligible_result(result)
    output = Path(output_dir).resolve(strict=False)
    output.parent.mkdir(parents=True, exist_ok=True)
    token = secrets.token_hex(8)
    stage = output.parent / f".{output.name}.assessment-staging-{token}"
    backup = output.parent / f".{output.name}.assessment-backup-{token}"
    promoted = False
    backed_up = False
    def cancelled() -> None:
        if cancel_check is not None and cancel_check():
            raise RuntimeError("Assessment report publication cancelled.")
    try:
        cancelled()
        stage.mkdir()
        from .reporting import _assessment_payload, _compatible_plan_payload, _plain_json
        manifest: dict[str, object] = {
            "schema_version": ASSESSMENT_REPORT_SCHEMA_VERSION, "type": _ASSESSMENT_REPORT_TYPE,
            "generated_at": generated_at or datetime.now(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z"),
            "assessment": {"execution_state": "assessment_only", "decision_state": "unresolved", "final_fit_state": "not_run", "no_eligible_region_ids": [item.region_id for item in draft.recommendations]},
            "draft": _compatible_plan_payload(draft),
            "global_assessments": [_assessment_payload(item) for item in draft.recommendations],
            "diagnostics": _plain_json(result.diagnostics), "assets": [],
        }
        report_path = stage / _REPORT_NAME
        report_path.write_bytes(_render_assessment_report(manifest).encode("utf-8"))
        manifest["assets"] = [_asset(report_path)]
        _validate_manifest(manifest, stage)
        (stage / _MANIFEST_NAME).write_text(_json(manifest) + "\n", encoding="utf-8")
        cancelled()
        if output.exists():
            os.replace(output, backup)
            backed_up = True
        try:
            os.replace(stage, output)
        except OSError:
            if backed_up:
                os.replace(backup, output)
                backed_up = False
            raise
        promoted = True
        if backed_up:
            try:
                _remove_export_tree(backup)
            except OSError as cleanup_error:
                logging.getLogger(__name__).warning(
                    "Assessment report saved successfully to %s; some previous-output "
                    "backup files could not be removed from %s: %s",
                    output,
                    backup,
                    cleanup_error,
                )
        return AssessmentReportPublication(manifest, output)
    finally:
        if not promoted and stage.exists():
            _remove_export_tree(stage, ignore_errors=True)
