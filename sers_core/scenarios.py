from __future__ import annotations

from difflib import get_close_matches
from dataclasses import dataclass, field, replace
from datetime import datetime
import json
import re
from pathlib import Path
from typing import Any, Mapping
import math

import numpy as np

from .run_spec import normalize_analysis_modality
from .config import (
    AnalysisConfig,
    BUILT_IN_ACQUISITION_PROFILE_ID,
    _reset_outdated_assessment_policy,
    acquisition_profile_sha256,
    build_analysis_plan_draft,
    built_in_acquisition_profile,
    derive_acquisition_profile,
    validate_analysis_plan_draft,
    validate_archived_analysis_plan,
    validate_resolved_analysis_plan,
)
from .preprocess import full_range_preprocessing_provenance
from .types import (
    AcquisitionProfile,
    AnalysisPlanDraft,
    BaselineChallengeSpec,
    BaselineSpec,
    CandidateDiscoveryConfig,
    CandidateSet,
    CenterCovariance,
    CenterCovarianceOrderEntry,
    ComponentRecommendation,
    FinalRegionDecision,
    ModelAssessment,
    ModelChoice,
    MatrixFitProvenance,
    PeakCandidate,
    PeakObservation,
    RecordContentDigest,
    RegionSearchConfig,
    ResidualDiagnostics,
    ResolvedAnalysisPlan,
    SelectedRegion,
    WarningEvidence,
    freeze_json_mapping,
    _canonical_json_value,
    _FrozenJsonArray,
    _is_frozen_json_mapping,
)

from .visuals import DEFAULT_PRESET, DEFAULT_THEME, normalize_preset, normalize_theme

SCENARIO_SCHEMA_VERSION = 2
WORKSPACE_SCHEMA_VERSION = 3
VISUAL_PRESET_SCHEMA_VERSION = 1


@dataclass(frozen=True, slots=True)
class ComparisonScenario:
    name: str
    dates: tuple[str, ...] = ()
    metal: str = "Both"
    keyword: str = ""
    dataset_level: str = "group"
    selected_folders: tuple[str, ...] = ()
    selected_files: tuple[str, ...] = ()
    preset: str = DEFAULT_PRESET
    theme: str = DEFAULT_THEME
    analysis_plan: AnalysisPlanDraft | ResolvedAnalysisPlan | None = None

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("Scenario name must be non-empty.")
        if self.analysis_plan is None:
            raise ValueError("Scenario requires an analysis plan.")
        if isinstance(self.analysis_plan, AnalysisPlanDraft):
            validate_analysis_plan_draft(self.analysis_plan)
        else:
            validate_resolved_analysis_plan(self.analysis_plan)

    def with_plan(self, plan: AnalysisPlanDraft | ResolvedAnalysisPlan) -> "ComparisonScenario":
        return replace(self, analysis_plan=plan)

    @property
    def slug(self) -> str:
        return _safe_slug(self.name)


@dataclass(slots=True)
class ExplorerWorkspaceState:
    name: str = "last-session"
    preset: str = DEFAULT_PRESET
    theme: str = DEFAULT_THEME
    comparison_view: str = "cards"
    comparison_mode_enabled: bool = True
    dates: list[str] = field(default_factory=list)
    metal: str = "Both"
    keyword: str = ""
    dataset_level: str = "group"
    selected_folders: list[str] = field(default_factory=list)
    selected_files: list[str] = field(default_factory=list)
    error_mode: str = "sem"
    max_fit_plots: int = 12
    show_classic_plots: bool = False
    active_scenario_name: str | None = None
    active_scenarios: list[ComparisonScenario] = field(default_factory=list)
    saved_at: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))
    ui_mode: str = "advanced"
    analysis_type: str = "nir"
    uvvis_source_paths: list[str] = field(default_factory=list)
    uvvis_wavelength_range: tuple[float, float] = (300.0, 900.0)
    uvvis_normalize: bool = False
    setting_source: str = "workspace"
    plot_scope: str = "core"

    def normalized(self) -> "ExplorerWorkspaceState":
        self.preset = normalize_preset(self.preset)
        self.theme = normalize_theme(self.theme)
        self.dates = [str(item) for item in self.dates]
        self.keyword = self.keyword.strip()
        self.selected_folders = [str(item) for item in self.selected_folders]
        self.selected_files = [str(item) for item in self.selected_files]
        self.uvvis_source_paths = [str(item) for item in self.uvvis_source_paths]
        self.uvvis_wavelength_range = (
            float(self.uvvis_wavelength_range[0]),
            float(self.uvvis_wavelength_range[1]),
        )
        self.max_fit_plots = max(int(self.max_fit_plots), 1)
        self.analysis_type = normalize_analysis_modality(self.analysis_type)
        return self

    @property
    def slug(self) -> str:
        return _safe_slug(self.name)


def _project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _safe_slug(text: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "-", text.strip())
    cleaned = cleaned.strip("-._")
    return cleaned.lower() or "scenario"


def visual_preset_dir(project_root: Path | None = None) -> Path:
    root = project_root or _project_root()
    path = root / "config" / "visual_presets"
    path.mkdir(parents=True, exist_ok=True)
    return path


def comparison_scenario_dir(project_root: Path | None = None) -> Path:
    root = project_root or _project_root()
    path = root / "config" / "comparison_scenarios"
    path.mkdir(parents=True, exist_ok=True)
    return path


def workspace_state_dir(project_root: Path | None = None) -> Path:
    root = project_root or _project_root()
    path = root / "config" / "workspace_states"
    path.mkdir(parents=True, exist_ok=True)
    return path


@dataclass(slots=True)
class RestoreResolution:
    resolved_state: ExplorerWorkspaceState
    requested_dates: list[str] = field(default_factory=list)
    restored_dates: list[str] = field(default_factory=list)
    missing_dates: list[str] = field(default_factory=list)
    requested_folders: list[str] = field(default_factory=list)
    restored_folders: list[str] = field(default_factory=list)
    missing_folders: list[str] = field(default_factory=list)
    requested_files: list[str] = field(default_factory=list)
    restored_files: list[str] = field(default_factory=list)
    missing_files: list[str] = field(default_factory=list)
    date_suggestions: dict[str, list[str]] = field(default_factory=dict)
    folder_suggestions: dict[str, list[str]] = field(default_factory=dict)
    file_suggestions: dict[str, list[str]] = field(default_factory=dict)
    auto_remapped_dates: dict[str, str] = field(default_factory=dict)
    auto_remapped_folders: dict[str, str] = field(default_factory=dict)
    auto_remapped_files: dict[str, str] = field(default_factory=dict)

    @property
    def has_missing(self) -> bool:
        return bool(self.missing_dates or self.missing_folders or self.missing_files)

    @property
    def has_suggestions(self) -> bool:
        return bool(self.date_suggestions or self.folder_suggestions or self.file_suggestions)

    @property
    def has_auto_remaps(self) -> bool:
        return bool(self.auto_remapped_dates or self.auto_remapped_folders or self.auto_remapped_files)


def save_visual_preset(name: str, payload: dict[str, Any], project_root: Path | None = None) -> Path:
    path = visual_preset_dir(project_root) / f"{_safe_slug(name)}.json"
    data = {
        "schema_version": VISUAL_PRESET_SCHEMA_VERSION,
        "kind": "visual_preset",
        "name": name,
        **payload,
    }
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def load_visual_preset(name_or_path: str, project_root: Path | None = None) -> dict[str, Any]:
    candidate = Path(name_or_path)
    if not candidate.exists():
        candidate = visual_preset_dir(project_root) / f"{_safe_slug(name_or_path)}.json"
    return json.loads(candidate.read_text(encoding="utf-8"))


def list_saved_visual_presets(project_root: Path | None = None) -> list[Path]:
    return sorted(visual_preset_dir(project_root).glob("*.json"))


def _partition_requested_items(requested: list[str], available: list[str]) -> tuple[list[str], list[str]]:
    available_set = set(available)
    restored = [item for item in requested if item in available_set]
    missing = [item for item in requested if item not in available_set]
    return restored, missing


def _suggest_replacements(missing: list[str], available: list[str], limit: int = 3) -> dict[str, list[str]]:
    if not missing or not available:
        return {}
    available_values = list(available)
    suggestions: dict[str, list[str]] = {}
    is_date_like = all(value.isdigit() and len(value) == 8 for value in available_values)
    for item in missing:
        if is_date_like and item.isdigit() and len(item) == 8:
            ranked = sorted(available_values, key=lambda candidate: abs(int(candidate) - int(item)))
            chosen = ranked[:limit]
        else:
            chosen = get_close_matches(item, available_values, n=limit, cutoff=0.35)
        if chosen:
            suggestions[item] = chosen
    return suggestions


def resolve_workspace_restore(
    state: ExplorerWorkspaceState,
    *,
    available_dates: list[str],
    available_folders: list[str],
    available_files: list[str],
) -> RestoreResolution:
    normalized = state.normalized()
    restored_dates, missing_dates = _partition_requested_items(normalized.dates, list(available_dates))
    restored_folders, missing_folders = _partition_requested_items(normalized.selected_folders, list(available_folders))
    restored_files, missing_files = _partition_requested_items(normalized.selected_files, list(available_files))
    resolved_state = replace(
        normalized,
        dates=restored_dates,
        selected_folders=restored_folders,
        selected_files=restored_files,
    )
    return RestoreResolution(
        resolved_state=resolved_state,
        requested_dates=list(normalized.dates),
        restored_dates=restored_dates,
        missing_dates=missing_dates,
        requested_folders=list(normalized.selected_folders),
        restored_folders=restored_folders,
        missing_folders=missing_folders,
        requested_files=list(normalized.selected_files),
        restored_files=restored_files,
        missing_files=missing_files,
        date_suggestions=_suggest_replacements(missing_dates, list(available_dates)),
        folder_suggestions=_suggest_replacements(missing_folders, list(available_folders)),
        file_suggestions=_suggest_replacements(missing_files, list(available_files)),
    )


def _apply_conservative_item_remap(
    *,
    requested: list[str],
    restored: list[str],
    missing: list[str],
    suggestions: dict[str, list[str]],
) -> tuple[list[str], list[str], dict[str, str]]:
    if not requested:
        return list(restored), list(missing), {}
    exact_restored = set(restored)
    resolved_values: list[str] = []
    unresolved: list[str] = []
    remapped: dict[str, str] = {}
    for item in requested:
        if item in exact_restored:
            candidate = item
        else:
            candidate_list = suggestions.get(item, [])
            if len(candidate_list) == 1:
                candidate = candidate_list[0]
                remapped[item] = candidate
            else:
                unresolved.append(item)
                continue
        if candidate not in resolved_values:
            resolved_values.append(candidate)
    return resolved_values, unresolved, remapped


def apply_conservative_auto_remap(resolution: RestoreResolution) -> RestoreResolution:
    remapped_dates, remaining_dates, date_remaps = _apply_conservative_item_remap(
        requested=resolution.requested_dates,
        restored=resolution.restored_dates,
        missing=resolution.missing_dates,
        suggestions=resolution.date_suggestions,
    )
    remapped_folders, remaining_folders, folder_remaps = _apply_conservative_item_remap(
        requested=resolution.requested_folders,
        restored=resolution.restored_folders,
        missing=resolution.missing_folders,
        suggestions=resolution.folder_suggestions,
    )
    remapped_files, remaining_files, file_remaps = _apply_conservative_item_remap(
        requested=resolution.requested_files,
        restored=resolution.restored_files,
        missing=resolution.missing_files,
        suggestions=resolution.file_suggestions,
    )
    return replace(
        resolution,
        resolved_state=replace(
            resolution.resolved_state,
            dates=remapped_dates,
            selected_folders=remapped_folders,
            selected_files=remapped_files,
        ),
        missing_dates=remaining_dates,
        missing_folders=remaining_folders,
        missing_files=remaining_files,
        auto_remapped_dates=date_remaps,
        auto_remapped_folders=folder_remaps,
        auto_remapped_files=file_remaps,
    )


def _staged_plain(value: object) -> object:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if hasattr(value, "__dataclass_fields__"):
        return {
            item.name: _staged_plain(getattr(value, item.name))
            for item in value.__dataclass_fields__.values()
            if (item.name != "candidate_filter_cm1" or getattr(value, item.name) is not None)
            # Assessments without evidence keep their pre-evidence bytes.
            and (item.name != "warning_evidence" or getattr(value, item.name))
            and (item.name != "peak_names" or getattr(value, item.name))
        }
    if _is_frozen_json_mapping(value) or isinstance(value, _FrozenJsonArray):
        return _canonical_json_value(value)
    if isinstance(value, tuple):
        if (
            bool(value)
            and all(
                isinstance(item, tuple)
                and len(item) == 2
                and isinstance(item[0], str)
                for item in value
            )
        ):
            return {item[0]: _staged_plain(item[1]) for item in value}
        return [_staged_plain(item) for item in value]
    if isinstance(value, list):
        return [_staged_plain(item) for item in value]
    if isinstance(value, Mapping):
        return {str(key): _staged_plain(item) for key, item in value.items()}
    return value


def analysis_plan_to_dict(
    plan: AnalysisPlanDraft | ResolvedAnalysisPlan,
) -> dict[str, object]:
    if isinstance(plan, AnalysisPlanDraft):
        validate_archived_analysis_plan(plan)
        artifact_type = "analysis_plan_draft"
    elif isinstance(plan, ResolvedAnalysisPlan):
        validate_archived_analysis_plan(plan)
        artifact_type = "resolved_analysis_plan"
    else:
        raise TypeError("Expected AnalysisPlanDraft or ResolvedAnalysisPlan.")
    payload = _staged_plain(plan)
    assert isinstance(payload, dict)
    if plan.schema_version == 1:
        for recommendation in payload["recommendations"]:
            recommendation.pop("warning_codes", None)
            recommendation.pop("warning_evidence", None)
            for assessment in recommendation["assessments"]:
                assessment.pop("warning_codes", None)
                assessment.pop("warning_evidence", None)
    return {"artifact_type": artifact_type, **payload}


def _required(data: Mapping[str, object], key: str) -> object:
    if key not in data:
        raise ValueError(f"Analysis plan is missing required field: {key}.")
    return data[key]


def _mapping(value: object, field_name: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise ValueError(f"Analysis plan field {field_name!r} must be an object.")
    return value

def _closed_mapping(
    value: object,
    field_name: str,
    allowed_keys: set[str],
) -> Mapping[str, object]:
    data = _mapping(value, field_name)
    unknown = sorted(set(data) - allowed_keys)
    if unknown:
        raise ValueError(
            f"Analysis plan field {field_name!r} contains unknown keys: {', '.join(unknown)}."
        )
    missing = sorted(allowed_keys - set(data))
    if missing:
        raise ValueError(
            f"Analysis plan field {field_name!r} is missing required keys: {', '.join(missing)}."
        )
    return data


def _boolean(value: object, field_name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"Analysis plan field {field_name!r} must be boolean.")
    return value


def _sequence(value: object, field_name: str) -> tuple[object, ...]:
    if isinstance(value, (str, bytes, Mapping)) or not isinstance(value, (list, tuple)):
        raise ValueError(f"Analysis plan field {field_name!r} must be an array.")
    return tuple(value)

def _string(value: object, field_name: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"Analysis plan field {field_name!r} must be a string.")
    return value


def _integer(value: object, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"Analysis plan field {field_name!r} must be an integer.")
    return value


def _number(value: object, field_name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
    ):
        raise ValueError(
            f"Analysis plan field {field_name!r} must be a finite number."
        )
    return float(value)


def _optional_number(value: object, field_name: str) -> float | None:
    return None if value is None else _number(value, field_name)


def _pair(value: object, field_name: str) -> tuple[float, float]:
    items = _sequence(value, field_name)
    if len(items) != 2:
        raise ValueError(
            f"Analysis plan field {field_name!r} must contain exactly two values."
        )
    return (
        _number(items[0], f"{field_name}[0]"),
        _number(items[1], f"{field_name}[1]"),
    )


def _strings(value: object, field_name: str) -> tuple[str, ...]:
    return tuple(
        _string(item, f"{field_name}[{index}]")
        for index, item in enumerate(_sequence(value, field_name))
    )


def _baseline_from_dict(value: object) -> BaselineSpec:
    data = _closed_mapping(value, "baseline", {
        "method", "parameters", "context_pad_cm1", "provider",
        "provider_version", "irregular_grid_policy",
    })
    parameters = _required(data, "parameters")
    if not isinstance(parameters, Mapping):
        raise ValueError("Baseline parameters must be an object.")
    return BaselineSpec(
        method=_string(_required(data, "method"), "baseline.method"),
        parameters=freeze_json_mapping(parameters),
        context_pad_cm1=_number(_required(data, "context_pad_cm1"), "baseline.context_pad_cm1"),
        provider=_string(_required(data, "provider"), "baseline.provider"),
        provider_version=_string(_required(data, "provider_version"), "baseline.provider_version"),
        irregular_grid_policy=_string(_required(data, "irregular_grid_policy"), "baseline.irregular_grid_policy"),
    )


def _challengers_from_dict(value: object) -> BaselineChallengeSpec:
    data = _closed_mapping(value, "challengers", {
        "enabled", "methods", "center_drift_cm1", "width_relative_drift",
        "count_mismatch_is_sensitive",
    })
    return BaselineChallengeSpec(
        enabled=_boolean(_required(data, "enabled"), "challengers.enabled"),
        methods=_strings(_required(data, "methods"), "challengers.methods"),
        center_drift_cm1=_number(_required(data, "center_drift_cm1"), "challengers.center_drift_cm1"),
        width_relative_drift=_number(_required(data, "width_relative_drift"), "challengers.width_relative_drift"),
        count_mismatch_is_sensitive=_boolean(
            _required(data, "count_mismatch_is_sensitive"),
            "challengers.count_mismatch_is_sensitive",
        ),
    )


def _region_search_from_dict(value: object) -> RegionSearchConfig:
    data = _closed_mapping({
        "candidate_filter_cm1": None,
        **_mapping(value, "region_search"),
    }, "region_search", {
        "search_range_cm1", "fallback_region_cm1", "suggested_region_width_cm1",
        "step_cm1", "minimum_region_points", "optimization_iterations",
        "minimum_points_for_score", "selection_policy",
        "candidate_filter_cm1",
    })
    return RegionSearchConfig(
        search_range_cm1=_pair(_required(data, "search_range_cm1"), "region_search.search_range_cm1"),
        fallback_region_cm1=_pair(_required(data, "fallback_region_cm1"), "region_search.fallback_region_cm1"),
        suggested_region_width_cm1=_number(_required(data, "suggested_region_width_cm1"), "region_search.suggested_region_width_cm1"),
        step_cm1=_number(_required(data, "step_cm1"), "region_search.step_cm1"),
        minimum_region_points=_integer(_required(data, "minimum_region_points"), "region_search.minimum_region_points"),
        optimization_iterations=_integer(_required(data, "optimization_iterations"), "region_search.optimization_iterations"),
        minimum_points_for_score=_integer(_required(data, "minimum_points_for_score"), "region_search.minimum_points_for_score"),
        selection_policy=_string(_required(data, "selection_policy"), "region_search.selection_policy"),
        candidate_filter_cm1=(
            None if data.get("candidate_filter_cm1") is None
            else _pair(data["candidate_filter_cm1"], "region_search.candidate_filter_cm1")
        ),
    )


def _discovery_from_dict(value: object) -> CandidateDiscoveryConfig:
    data = _closed_mapping(value, "discovery", {
        "minimum_prominence_noise_ratio", "minimum_relative_prominence",
        "minimum_separation_cm1", "minimum_width_cm1",
        "maximum_width_cm1", "maximum_candidates", "baseline", "challengers",
        "smoothing_window_cm1", "aggregation_tolerance_cm1", "minimum_support_fraction",
        "minimum_support_records", "maximum_spacing_ratio", "plateau_minimum_samples",
        "saturation_relative_tolerance", "instrument_ceiling_fraction",
    })
    return CandidateDiscoveryConfig(
        minimum_prominence_noise_ratio=_number(_required(data, "minimum_prominence_noise_ratio"), "discovery.minimum_prominence_noise_ratio"),
        minimum_relative_prominence=_number(_required(data, "minimum_relative_prominence"), "discovery.minimum_relative_prominence"),
        minimum_separation_cm1=_number(_required(data, "minimum_separation_cm1"), "discovery.minimum_separation_cm1"),
        minimum_width_cm1=_number(_required(data, "minimum_width_cm1"), "discovery.minimum_width_cm1"),
        maximum_width_cm1=_optional_number(_required(data, "maximum_width_cm1"), "discovery.maximum_width_cm1"),
        maximum_candidates=_integer(_required(data, "maximum_candidates"), "discovery.maximum_candidates"),
        baseline=_baseline_from_dict(_required(data, "baseline")),
        challengers=_challengers_from_dict(_required(data, "challengers")),
        smoothing_window_cm1=_optional_number(_required(data, "smoothing_window_cm1"), "discovery.smoothing_window_cm1"),
        aggregation_tolerance_cm1=_number(_required(data, "aggregation_tolerance_cm1"), "discovery.aggregation_tolerance_cm1"),
        minimum_support_fraction=_number(_required(data, "minimum_support_fraction"), "discovery.minimum_support_fraction"),
        minimum_support_records=_integer(_required(data, "minimum_support_records"), "discovery.minimum_support_records"),
        maximum_spacing_ratio=_number(_required(data, "maximum_spacing_ratio"), "discovery.maximum_spacing_ratio"),
        plateau_minimum_samples=_integer(_required(data, "plateau_minimum_samples"), "discovery.plateau_minimum_samples"),
        saturation_relative_tolerance=_number(_required(data, "saturation_relative_tolerance"), "discovery.saturation_relative_tolerance"),
        instrument_ceiling_fraction=_number(_required(data, "instrument_ceiling_fraction"), "discovery.instrument_ceiling_fraction"),
    )


def _profile_from_dict(value: object) -> AcquisitionProfile:
    data = _closed_mapping(value, "acquisition_profile", {
        "schema_version", "profile_id", "region_search", "discovery",
    })
    return AcquisitionProfile(
        schema_version=_integer(_required(data, "schema_version"), "acquisition_profile.schema_version"),
        profile_id=_string(_required(data, "profile_id"), "acquisition_profile.profile_id"),
        region_search=_region_search_from_dict(_required(data, "region_search")),
        discovery=_discovery_from_dict(_required(data, "discovery")),
    )


def _observation_from_dict(value: object) -> PeakObservation:
    data = _closed_mapping(value, "observation", {
        "record_id", "sample_index", "center_cm1", "prominence", "width_cm1",
        "left_base_cm1", "right_base_cm1", "plateau_width_cm1", "flags",
    })
    return PeakObservation(
        record_id=_string(_required(data, "record_id"), "observation.record_id"),
        sample_index=_integer(_required(data, "sample_index"), "observation.sample_index"),
        center_cm1=_number(_required(data, "center_cm1"), "observation.center_cm1"),
        prominence=_number(_required(data, "prominence"), "observation.prominence"),
        width_cm1=_optional_number(_required(data, "width_cm1"), "observation.width_cm1"),
        left_base_cm1=_optional_number(_required(data, "left_base_cm1"), "observation.left_base_cm1"),
        right_base_cm1=_optional_number(_required(data, "right_base_cm1"), "observation.right_base_cm1"),
        plateau_width_cm1=_optional_number(_required(data, "plateau_width_cm1"), "observation.plateau_width_cm1"),
        flags=_strings(_required(data, "flags"), "observation.flags"),
    )


def _candidate_from_dict(value: object) -> PeakCandidate:
    data = _closed_mapping(value, "candidate", {
        "candidate_id", "center_cm1", "prominence", "width_cm1",
        "support_record_count", "total_record_count", "support_fraction",
        "observations", "flags",
    })
    return PeakCandidate(
        candidate_id=_string(_required(data, "candidate_id"), "candidate.candidate_id"),
        center_cm1=_number(_required(data, "center_cm1"), "candidate.center_cm1"),
        prominence=_number(_required(data, "prominence"), "candidate.prominence"),
        width_cm1=_optional_number(_required(data, "width_cm1"), "candidate.width_cm1"),
        support_record_count=_integer(_required(data, "support_record_count"), "candidate.support_record_count"),
        total_record_count=_integer(_required(data, "total_record_count"), "candidate.total_record_count"),
        support_fraction=_number(_required(data, "support_fraction"), "candidate.support_fraction"),
        observations=tuple(
            _observation_from_dict(item)
            for item in _sequence(_required(data, "observations"), "candidate.observations")
        ),
        flags=_strings(_required(data, "flags"), "candidate.flags"),
    )


def _candidate_set_from_dict(value: object) -> CandidateSet:
    data = _closed_mapping(value, "candidates", {
        "search_range_cm1", "candidates", "config", "record_ids",
        "record_digests", "warnings",
    })
    return CandidateSet(
        search_range_cm1=_pair(_required(data, "search_range_cm1"), "candidates.search_range_cm1"),
        candidates=tuple(
            _candidate_from_dict(item)
            for item in _sequence(_required(data, "candidates"), "candidates.candidates")
        ),
        config=_discovery_from_dict(_required(data, "config")),
        record_ids=_strings(_required(data, "record_ids"), "candidates.record_ids"),
        record_digests=tuple(
            _record_content_digest_from_dict(item)
            for item in _sequence(
                _required(data, "record_digests"),
                "candidates.record_digests",
            )
        ),
        warnings=_strings(_required(data, "warnings"), "candidates.warnings"),
    )


def _record_content_digest_from_dict(value: object) -> RecordContentDigest:
    data = _closed_mapping(value, "record digest", {"record_id", "sha256"})
    record_id = _string(_required(data, "record_id"), "record digest.record_id")
    sha256 = _string(_required(data, "sha256"), "record digest.sha256")
    if not re.fullmatch(r"[0-9a-f]{64}", sha256):
        raise ValueError("record digest.sha256 must be a lowercase SHA-256 digest.")
    return RecordContentDigest(record_id=record_id, sha256=sha256)


def _region_from_dict(value: object) -> SelectedRegion:
    data = _closed_mapping(value, "region", {
        "region_id", "bounds_cm1", "candidate_ids", "selection_origin", "rationale",
    })
    return SelectedRegion(
        region_id=_string(_required(data, "region_id"), "region.region_id"),
        bounds_cm1=_pair(_required(data, "bounds_cm1"), "region.bounds_cm1"),
        candidate_ids=_strings(_required(data, "candidate_ids"), "region.candidate_ids"),
        selection_origin=_string(_required(data, "selection_origin"), "region.selection_origin"),
        rationale=_string(_required(data, "rationale"), "region.rationale"),
    )


def _choice_from_dict(value: object) -> ModelChoice:
    data = _closed_mapping(value, "choice", {"family", "component_count"})
    return ModelChoice(
        family=_string(_required(data, "family"), "choice.family"),
        component_count=_integer(_required(data, "component_count"), "choice.component_count"),
    )


def _residual_from_dict(value: object) -> ResidualDiagnostics:
    data = _closed_mapping(value, "residual", {
        "mean_standardized", "std_standardized", "lag1_autocorrelation",
        "max_abs_standardized", "unresolved_peak_count", "flags",
    })
    return ResidualDiagnostics(
        mean_standardized=_number(_required(data, "mean_standardized"), "residual.mean_standardized"),
        std_standardized=_number(_required(data, "std_standardized"), "residual.std_standardized"),
        lag1_autocorrelation=_optional_number(_required(data, "lag1_autocorrelation"), "residual.lag1_autocorrelation"),
        max_abs_standardized=_number(_required(data, "max_abs_standardized"), "residual.max_abs_standardized"),
        unresolved_peak_count=_integer(_required(data, "unresolved_peak_count"), "residual.unresolved_peak_count"),
        flags=_strings(_required(data, "flags"), "residual.flags"),
    )


def _warning_evidence_from_dict(value: object) -> WarningEvidence:
    data = _closed_mapping(value, "warning evidence", {
        "code", "subject", "quantity", "observed", "lower", "upper", "status",
    })
    status = _string(_required(data, "status"), "warning_evidence.status")
    if status not in {"measured", "not_computed", "covariance_unavailable"}:
        raise ValueError(f"Unsupported warning evidence status: {status!r}.")
    return WarningEvidence(
        code=_string(_required(data, "code"), "warning_evidence.code"),
        subject=_string(_required(data, "subject"), "warning_evidence.subject"),
        quantity=_string(_required(data, "quantity"), "warning_evidence.quantity"),
        observed=_optional_number(_required(data, "observed"), "warning_evidence.observed"),
        lower=_optional_number(_required(data, "lower"), "warning_evidence.lower"),
        upper=_optional_number(_required(data, "upper"), "warning_evidence.upper"),
        status=status,  # type: ignore[arg-type]
    )


def _center_covariance_order_entry_from_dict(
    value: object,
) -> CenterCovarianceOrderEntry:
    data = _closed_mapping(value, "center covariance order entry", {
        "matrix_id", "spot_id", "voltage_hex", "record_id", "candidate_id",
        "component_id",
    })
    return CenterCovarianceOrderEntry(
        matrix_id=_string(_required(data, "matrix_id"), "center covariance order.matrix_id"),
        spot_id=_string(_required(data, "spot_id"), "center covariance order.spot_id"),
        voltage_hex=_string(_required(data, "voltage_hex"), "center covariance order.voltage_hex"),
        record_id=_string(_required(data, "record_id"), "center covariance order.record_id"),
        candidate_id=_string(_required(data, "candidate_id"), "center covariance order.candidate_id"),
        component_id=_string(_required(data, "component_id"), "center covariance order.component_id"),
    )


def _center_covariance_from_dict(value: object) -> CenterCovariance:
    data = _closed_mapping(value, "center covariance", {
        "values", "order", "source", "method", "condition_number",
    })
    values = _sequence(_required(data, "values"), "center covariance.values")
    try:
        array = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("center covariance.values must be a numeric matrix.") from exc
    if array.ndim != 2:
        raise ValueError("center covariance.values must be a two-dimensional matrix.")
    return CenterCovariance(
        values=array,
        order=tuple(
            _center_covariance_order_entry_from_dict(item)
            for item in _sequence(_required(data, "order"), "center covariance.order")
        ),
        source=_string(_required(data, "source"), "center covariance.source"),
        method=_string(_required(data, "method"), "center covariance.method"),
        condition_number=_number(
            _required(data, "condition_number"),
            "center covariance.condition_number",
        ),
    )


def _matrix_fit_provenance_from_dict(value: object) -> MatrixFitProvenance:
    data = _closed_mapping(value, "matrix fit provenance", {
        "matrix_id", "matrix_input_sha256", "assessment_input_sha256", "choice_id",
        "fit_status", "decision_status", "objective_row_ids", "center_covariance",
        "covariance_method", "covariance_source", "used_all_active_native_points",
        "center_covariance_axis_ids",
    })
    return MatrixFitProvenance(
        matrix_id=_string(_required(data, "matrix_id"), "matrix fit provenance.matrix_id"),
        matrix_input_sha256=_string(_required(data, "matrix_input_sha256"), "matrix fit provenance.matrix_input_sha256"),
        assessment_input_sha256=_string(_required(data, "assessment_input_sha256"), "matrix fit provenance.assessment_input_sha256"),
        choice_id=_string(_required(data, "choice_id"), "matrix fit provenance.choice_id"),
        fit_status=_string(_required(data, "fit_status"), "matrix fit provenance.fit_status"),
        decision_status=_string(_required(data, "decision_status"), "matrix fit provenance.decision_status"),
        objective_row_ids=tuple(
            _strings(item, "matrix fit provenance.objective_row_ids")
            for item in _sequence(
                _required(data, "objective_row_ids"),
                "matrix fit provenance.objective_row_ids",
            )
        ),
        center_covariance=(
            None
            if _required(data, "center_covariance") is None
            else _center_covariance_from_dict(data["center_covariance"])
        ),
        covariance_method=(
            None
            if _required(data, "covariance_method") is None
            else _string(data["covariance_method"], "matrix fit provenance.covariance_method")
        ),
        covariance_source=(
            None
            if _required(data, "covariance_source") is None
            else _string(data["covariance_source"], "matrix fit provenance.covariance_source")
        ),
        used_all_active_native_points=_boolean(
            _required(data, "used_all_active_native_points"),
            "matrix fit provenance.used_all_active_native_points",
        ),
        center_covariance_axis_ids=tuple(
            _strings(item, "matrix fit provenance.center_covariance_axis_ids")
            for item in _sequence(
                _required(data, "center_covariance_axis_ids"),
                "matrix fit provenance.center_covariance_axis_ids",
            )
        ),
    )


def _assessment_from_dict(value: object, schema_version: int) -> ModelAssessment:
    optional = {
        "chi2",
        "chi2_dof",
        "reduced_chi2",
        "chi2_p_value",
        "fit_status",
        "matrix_fit_provenance",
        "warning_evidence",
    }
    allowed = {
        "choice", "record_count", "n_points", "n_parameters", "neg2_log_likelihood",
        "aic", "aicc", "bic", "covariance_condition", "eligible",
        "rejection_reasons", "residuals", "chi2", "chi2_dof",
        "reduced_chi2", "chi2_p_value",
        "fit_status", "matrix_fit_provenance",
    }
    if schema_version == 2:
        allowed.update({"warning_codes", "warning_evidence"})
    data = _mapping(value, "assessment")
    unknown = sorted(set(data) - allowed)
    if unknown:
        raise ValueError(
            "Analysis plan field 'assessment' contains unknown keys: "
            + ", ".join(unknown)
            + "."
        )
    missing = sorted((allowed - optional) - set(data))
    if missing:
        raise ValueError(
            "Analysis plan field 'assessment' is missing required keys: "
            + ", ".join(missing)
            + "."
        )
    chi2_dof = data.get("chi2_dof")
    return ModelAssessment(
        choice=_choice_from_dict(_required(data, "choice")),
        record_count=_integer(_required(data, "record_count"), "assessment.record_count"),
        n_points=_integer(_required(data, "n_points"), "assessment.n_points"),
        n_parameters=_integer(_required(data, "n_parameters"), "assessment.n_parameters"),
        neg2_log_likelihood=_optional_number(_required(data, "neg2_log_likelihood"), "assessment.neg2_log_likelihood"),
        aic=_optional_number(_required(data, "aic"), "assessment.aic"),
        aicc=_optional_number(_required(data, "aicc"), "assessment.aicc"),
        bic=_optional_number(_required(data, "bic"), "assessment.bic"),
        chi2=_optional_number(data.get("chi2"), "assessment.chi2"),
        chi2_dof=(
            None
            if chi2_dof is None
            else _integer(chi2_dof, "assessment.chi2_dof")
        ),
        reduced_chi2=_optional_number(
            data.get("reduced_chi2"),
            "assessment.reduced_chi2",
        ),
        chi2_p_value=_optional_number(
            data.get("chi2_p_value"),
            "assessment.chi2_p_value",
        ),
        fit_status=(
            None
            if data.get("fit_status") is None
            else _string(data["fit_status"], "assessment.fit_status")
        ),
        matrix_fit_provenance=tuple(
            _matrix_fit_provenance_from_dict(item)
            for item in _sequence(
                data.get("matrix_fit_provenance", ()),
                "assessment.matrix_fit_provenance",
            )
        ),
        covariance_condition=_optional_number(_required(data, "covariance_condition"), "assessment.covariance_condition"),
        eligible=_boolean(_required(data, "eligible"), "assessment.eligible"),
        rejection_reasons=_strings(_required(data, "rejection_reasons"), "assessment.rejection_reasons"),
        residuals=tuple(
            _residual_from_dict(item)
            for item in _sequence(_required(data, "residuals"), "assessment.residuals")
        ),
        warning_codes=_strings(_required(data, "warning_codes"), "assessment.warning_codes") if schema_version == 2 else (),
        warning_evidence=tuple(
            _warning_evidence_from_dict(item)
            for item in _sequence(data.get("warning_evidence", ()), "assessment.warning_evidence")
        ),
    )


def _recommendation_from_dict(value: object, schema_version: int) -> ComponentRecommendation:
    data = _mapping(value, "recommendation")
    allowed = {
        "region_id", "status", "recommendation", "assessments", "rationale",
        "assessment_operation", "assessment_input_sha256",
    }
    if schema_version == 2:
        allowed.add("warning_codes")
    unknown = sorted(set(data) - allowed)
    if unknown:
        raise ValueError(
            "Analysis plan field 'recommendation' contains unknown keys: "
            + ", ".join(unknown)
            + "."
        )
    missing = sorted({
        "region_id", "status", "recommendation", "assessments", "rationale",
    } - set(data))
    if missing:
        raise ValueError(
            "Analysis plan field 'recommendation' is missing required keys: "
            + ", ".join(missing)
            + "."
        )
    choice = _required(data, "recommendation")
    return ComponentRecommendation(
        region_id=_string(_required(data, "region_id"), "recommendation.region_id"),
        status=_string(_required(data, "status"), "recommendation.status"),
        recommendation=None if choice is None else _choice_from_dict(choice),
        assessments=tuple(
            _assessment_from_dict(item, schema_version)
            for item in _sequence(_required(data, "assessments"), "recommendation.assessments")
        ),
        rationale=_string(_required(data, "rationale"), "recommendation.rationale"),
        assessment_operation=_string(
            data.get("assessment_operation", "ready"),
            "recommendation.assessment_operation",
        ),
        assessment_input_sha256=(
            None
            if data.get("assessment_input_sha256") is None
            else _string(
                data["assessment_input_sha256"],
                "recommendation.assessment_input_sha256",
            )
        ),
        warning_codes=_strings(_required(data, "warning_codes"), "recommendation.warning_codes") if schema_version == 2 else (),
    )


def _decision_from_dict(value: object) -> FinalRegionDecision:
    optional_keys = {"peak_names"} if isinstance(value, Mapping) and "peak_names" in value else set()
    data = _closed_mapping(value, "decision", {
        "region_id", "choice", "origin", "override_reason", "decided_by", "decided_at",
    } | optional_keys)
    def optional_string(key: str) -> str | None:
        item = _required(data, key)
        return None if item is None else _string(item, f"decision.{key}")
    return FinalRegionDecision(
        region_id=_string(_required(data, "region_id"), "decision.region_id"),
        choice=_choice_from_dict(_required(data, "choice")),
        origin=_string(_required(data, "origin"), "decision.origin"),
        override_reason=optional_string("override_reason"),
        decided_by=optional_string("decided_by"),
        decided_at=optional_string("decided_at"),
        peak_names=_strings(data.get("peak_names", ()), "decision.peak_names"),
    )


def _deserialize_analysis_plan(
    data: Mapping[str, object],
) -> AnalysisPlanDraft | ResolvedAnalysisPlan:
    if not isinstance(data, Mapping):
        raise ValueError("Analysis plan payload must be an object.")
    artifact_type = _string(
        _required(data, "artifact_type"),
        "artifact_type",
    )
    if artifact_type not in {"analysis_plan_draft", "resolved_analysis_plan"}:
        raise ValueError(f"Unsupported analysis plan artifact_type: {artifact_type!r}.")
    common_keys = {
        "artifact_type",
        "schema_version",
        "acquisition_profile",
        "candidates",
        "selected_regions",
        "recommendations",
        "preprocessing_provenance",
        "content_sha256",
    }
    if artifact_type == "analysis_plan_draft":
        allowed_keys = common_keys | {
            "lifecycle",
            "suggested_regions",
            "partial_decisions",
        }
    else:
        allowed_keys = common_keys | {"final_decisions"}
    data = _closed_mapping(data, "analysis_plan", allowed_keys)
    schema_version = _integer(_required(data, "schema_version"), "schema_version")
    if schema_version not in (1, 2):
        raise ValueError("Unsupported analysis plan schema version.")
    profile = _profile_from_dict(_required(data, "acquisition_profile"))
    candidates_value = data.get("candidates")
    candidates = (
        None if candidates_value is None else _candidate_set_from_dict(candidates_value)
    )
    selected_regions = tuple(
        _region_from_dict(item)
        for item in _sequence(_required(data, "selected_regions"), "selected_regions")
    )
    recommendations = tuple(
        _recommendation_from_dict(item, schema_version)
        for item in _sequence(_required(data, "recommendations"), "recommendations")
    )
    provenance = _required(data, "preprocessing_provenance")
    if not isinstance(provenance, Mapping):
        raise ValueError("Analysis plan preprocessing_provenance must be an object.")
    content_sha256 = _string(
        _required(data, "content_sha256"),
        "content_sha256",
    )
    if artifact_type == "analysis_plan_draft":
        plan = AnalysisPlanDraft(
            schema_version=_integer(
                _required(data, "schema_version"),
                "schema_version",
            ),
            lifecycle=_string(
                _required(data, "lifecycle"),
                "lifecycle",
            ),
            acquisition_profile=profile,
            candidates=candidates,
            suggested_regions=tuple(
                _region_from_dict(item)
                for item in _sequence(_required(data, "suggested_regions"), "suggested_regions")
            ),
            selected_regions=selected_regions,
            recommendations=recommendations,
            partial_decisions=tuple(
                _decision_from_dict(item)
                for item in _sequence(_required(data, "partial_decisions"), "partial_decisions")
            ),
            preprocessing_provenance=freeze_json_mapping(provenance),
            content_sha256=content_sha256,
        )
        return plan
    if candidates is None:
        raise ValueError("Resolved analysis plan requires candidates.")
    plan = ResolvedAnalysisPlan(
        schema_version=_integer(
            _required(data, "schema_version"),
            "schema_version",
        ),
        acquisition_profile=profile,
        candidates=candidates,
        selected_regions=selected_regions,
        recommendations=recommendations,
        final_decisions=tuple(
            _decision_from_dict(item)
            for item in _sequence(_required(data, "final_decisions"), "final_decisions")
        ),
        preprocessing_provenance=freeze_json_mapping(provenance),
        content_sha256=content_sha256,
    )
    return plan


def archived_analysis_plan_from_dict(
    data: Mapping[str, object],
) -> AnalysisPlanDraft | ResolvedAnalysisPlan:
    """Read historical evidence with its original plan and hash, never for resume."""
    return validate_archived_analysis_plan(_deserialize_analysis_plan(data))


def analysis_plan_from_dict(
    data: Mapping[str, object],
) -> AnalysisPlanDraft | ResolvedAnalysisPlan:
    """Restore a resumable plan, resetting obsolete assessments for fresh analysis."""
    restored = _reset_outdated_assessment_policy(_deserialize_analysis_plan(data))
    if isinstance(restored, AnalysisPlanDraft):
        return validate_analysis_plan_draft(restored)
    return validate_resolved_analysis_plan(restored)


def load_analysis_plan(
    source: str | Path | Mapping[str, object],
) -> AnalysisPlanDraft | ResolvedAnalysisPlan:
    if isinstance(source, Mapping):
        return analysis_plan_from_dict(source)
    path = Path(source)
    pairs: list[tuple[str, object]]

    def object_pairs_hook(items: list[tuple[str, object]]) -> dict[str, object]:
        seen: set[str] = set()
        for key, _ in items:
            if key in seen:
                raise ValueError(f"JSON object contains duplicate key: {key!r}.")
            seen.add(key)
        return dict(items)

    payload = json.loads(
        path.read_text(encoding="utf-8"),
        object_pairs_hook=object_pairs_hook,
        parse_constant=lambda value: (_ for _ in ()).throw(
            ValueError(f"Invalid JSON numeric constant: {value}.")
        ),
    )
    if not isinstance(payload, Mapping):
        raise ValueError("Analysis plan file must contain an object.")
    return analysis_plan_from_dict(payload)


def _finite_legacy(data: Mapping[str, object], key: str, default: float) -> float:
    value = data.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"legacy field {key} must be finite.")
    return float(value)


def _positive_legacy_int(data: Mapping[str, object], key: str, default: int) -> int:
    value = data.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"legacy field {key} must be a positive integer.")
    return value

def _legacy_bool(data: Mapping[str, object], key: str, default: bool) -> bool:
    value = data.get(key, default)
    if not isinstance(value, bool):
        raise ValueError(f"legacy field {key} must be boolean.")
    return value


def _validate_retained_legacy_configuration(data: Mapping[str, object]) -> None:
    for key, default in (
        ("fit_maxfev", 6000),
        ("fit_attempts", 6),
        ("refinement_iterations", 3),
        ("io_workers", 1),
        ("max_plots", 12),
    ):
        _positive_legacy_int(data, key, default)
    center_max_deviation = _finite_legacy(data, "center_max_deviation", 5.0)
    if center_max_deviation <= 0:
        raise ValueError("legacy field center_max_deviation must be positive.")
    random_seed = data.get("random_seed", 0)
    if isinstance(random_seed, bool) or not isinstance(random_seed, int):
        raise ValueError("legacy field random_seed must be an integer.")
    plot_scope = data.get("plot_scope", "core")
    if plot_scope not in {"dashboard", "core", "extended", "none"}:
        raise ValueError("legacy field plot_scope is invalid.")
    group_kinds = data.get("group_kinds", ("folder", "letter", "all"))
    if (
        not isinstance(group_kinds, (list, tuple))
        or not group_kinds
        or any(item not in {"folder", "letter", "all"} for item in group_kinds)
        or len(set(group_kinds)) != len(group_kinds)
    ):
        raise ValueError("legacy field group_kinds is invalid.")
    _legacy_bool(data, "verbose", True)
    _legacy_bool(data, "single_peak_use_asymmetry", True)
    _legacy_bool(data, "dual_peak_use_asymmetry", True)


def migrate_legacy_workspace_to_staged_draft(
    data: Mapping[str, object],
) -> AnalysisPlanDraft:
    if not isinstance(data, Mapping):
        raise ValueError("Legacy workspace payload must be an object.")
    version = data.get("schema_version", 1)
    _validate_retained_legacy_configuration(data)
    if isinstance(version, bool) or not isinstance(version, int) or version not in {1, 2}:
        raise ValueError(f"Unsupported legacy workspace schema: {version!r}.")
    method = str(data.get("background_method", "arpls")).lower()
    use_als = data.get("use_als", False)
    if not isinstance(use_als, bool):
        raise ValueError("legacy use_als must be boolean.")
    if method == "poly":
        raise ValueError("legacy_poly_requires_review")
    if method not in {"arpls", "endpoint", "als", "auto"}:
        raise ValueError("legacy_background_method")
    if method != "auto" and use_als:
        raise ValueError("legacy baseline state is contradictory.")
    normalization = str(data.get("normalization", "minmax"))
    if normalization not in {"none", "minmax", "background_match"}:
        raise ValueError("legacy normalization is invalid.")
    speed_profile = str(data.get("speed_profile", "balanced"))
    if speed_profile not in {"accurate", "balanced", "fast"}:
        raise ValueError("legacy speed_profile is invalid.")
    roi_mode = str(data.get("roi_mode", "auto"))
    if roi_mode not in {
        "fixed", "auto", "peak_detect", "raw_auto", "fit_auto", "off", "roi_off"
    }:
        raise ValueError("legacy roi_mode is invalid.")
    if data.get("use_filename_wavenumber_roi", False):
        raise ValueError("legacy_filename_roi_requires_review")
    despike_enabled = data.get("despike_enabled", False)
    if not isinstance(despike_enabled, bool):
        raise ValueError("legacy despike_enabled must be boolean.")
    despike_threshold = _finite_legacy(data, "despike_threshold", 8.0)
    despike_width = _finite_legacy(data, "despike_max_width_cm1", 1.0)
    despike_passes = _positive_legacy_int(data, "despike_max_passes", 3)
    if despike_threshold <= 0 or despike_width <= 0:
        raise ValueError("legacy despike thresholds must be positive.")
    context = _finite_legacy(data, "background_context_pad_cm1", 25.0)
    if context < 0:
        raise ValueError("legacy background_context_pad_cm1 must be non-negative.")

    if method == "als" or (method == "auto" and use_als):
        effective_method = "asls"
    elif method in {"endpoint", "auto"}:
        effective_method = "endpoint"
    else:
        effective_method = "arpls"
    if effective_method == "arpls":
        arpls_lambda = _finite_legacy(data, "arpls_lambda", 1e5)
        arpls_tolerance = _finite_legacy(data, "arpls_ratio", 1e-6)
        if arpls_lambda <= 0 or arpls_tolerance <= 0:
            raise ValueError("legacy arpls_lambda/arpls_ratio must be positive.")
        parameters = freeze_json_mapping(
            {
                "lam": arpls_lambda,
                "tol": arpls_tolerance,
                "max_iter": _positive_legacy_int(data, "arpls_niter", 50),
                "diff_order": 2,
            }
        )
        provider = "pybaselines"
        provider_version = "1.2.1"
    elif effective_method == "asls":
        als_lambda = _finite_legacy(data, "als_lambda", 1e5)
        als_p = _finite_legacy(data, "als_p", 0.001)
        if als_lambda <= 0 or not 0 < als_p < 1:
            raise ValueError("legacy als_lambda/als_p are invalid.")
        parameters = freeze_json_mapping(
            {
                "lam": als_lambda,
                "p": als_p,
                "max_iter": _positive_legacy_int(data, "als_niter", 10),
                "tol": 0.0,
                "diff_order": 2,
            }
        )
        provider = "pybaselines"
        provider_version = "1.2.1"
    else:
        parameters = freeze_json_mapping({})
        provider = "project_endpoint"
        provider_version = "project-endpoint/v1"
    baseline = BaselineSpec(
        method=effective_method,
        parameters=parameters,
        context_pad_cm1=context,
        provider=provider,
        provider_version=provider_version,
        irregular_grid_policy="uniform_baseline_interpolation",
    )
    challengers = BaselineChallengeSpec(
        enabled=False,
        methods=(),
        center_drift_cm1=1.0,
        width_relative_drift=0.25,
        count_mismatch_is_sensitive=True,
    )
    base = built_in_acquisition_profile()
    search_range = (
        _finite_legacy(data, "search_start", 2200.0),
        _finite_legacy(data, "search_end", 2280.0),
    )
    fallback = (
        _finite_legacy(data, "roi_start", 2180.0),
        _finite_legacy(data, "roi_end", 2280.0),
    )
    if search_range[0] >= search_range[1] or fallback[0] >= fallback[1]:
        raise ValueError("legacy ROI/search ranges must have start < end.")
    region_search = replace(
        base.region_search,
        search_range_cm1=search_range,
        fallback_region_cm1=fallback,
        suggested_region_width_cm1=_finite_legacy(data, "roi_width", 40.0),
        step_cm1=_finite_legacy(data, "roi_step", 5.0),
        optimization_iterations=_positive_legacy_int(
            data, "roi_optimization_iterations", 2
        ),
        minimum_points_for_score=_positive_legacy_int(
            data, "minimum_points_for_score", 3
        ),
        selection_policy=("explicit" if roi_mode == "fixed" else "automatic"),
    )
    discovery = replace(
        base.discovery,
        baseline=baseline,
        challengers=challengers,
    )
    migrated_profile = derive_acquisition_profile(
        base,
        region_search=region_search,
        discovery=discovery,
    )
    legacy_choice_mode = str(data.get("peak_mode", "auto"))
    if legacy_choice_mode not in {"single", "dual", "auto"}:
        raise ValueError("legacy peak_mode is invalid.")
    if legacy_choice_mode == "auto":
        requested_choice = None
    else:
        requested_choice = {"component_count": 1 if legacy_choice_mode == "single" else 2}
    legacy_source_keys = (
        "background_method",
        "use_als",
        "arpls_lambda",
        "arpls_ratio",
        "arpls_niter",
        "als_lambda",
        "als_p",
        "als_niter",
        "background_context_pad_cm1",
        "single_peak_use_asymmetry",
        "dual_peak_use_asymmetry",
        "fit_maxfev",
        "fit_attempts",
        "refinement_iterations",
        "center_max_deviation",
        "random_seed",
        "io_workers",
        "plot_scope",
        "group_kinds",
        "verbose",
        "max_plots",
    )
    fit_maxfev = _positive_legacy_int(data, "fit_maxfev", 6000)
    fit_attempts = _positive_legacy_int(data, "fit_attempts", 6)
    refinement_iterations = _positive_legacy_int(
        data,
        "refinement_iterations",
        3,
    )
    random_seed = data.get("random_seed", 0)
    assert isinstance(random_seed, int) and not isinstance(random_seed, bool)
    profile_sha256 = acquisition_profile_sha256(migrated_profile)


    preprocessing_config = AnalysisConfig(
        base_dir=".",
        acquisition_profile=migrated_profile,
        acquisition_profile_sha256=profile_sha256,
        profile_source_kind="workspace",
        profile_base_id=BUILT_IN_ACQUISITION_PROFILE_ID,
        spectrum_normalization=normalization,
        despike_enabled=despike_enabled,
        despike_threshold=despike_threshold,
        despike_max_passes=despike_passes,
        despike_max_width_cm1=despike_width,
        endpoint_leveling_enabled=data.get("endpoint_leveling_enabled", True),
        endpoint_leveling_fraction=data.get("endpoint_leveling_fraction", 0.02),
    )
    provenance = {
        **full_range_preprocessing_provenance(preprocessing_config),
        "legacy_workspace_schema": version,
        "speed_profile": speed_profile,
        "profile_id": migrated_profile.profile_id,
        "profile_sha256": profile_sha256,
        "profile_source_kind": "workspace",
        "profile_base_id": BUILT_IN_ACQUISITION_PROFILE_ID,
        "refinement_iterations": refinement_iterations,
        "fitting": {
            "assessment_fit_attempts": 2,
            "assessment_fit_maxfev": 1200,
            "assessment_fit_tolerance": 1e-8,
            "fit_attempts": fit_attempts,
            "fit_maxfev": fit_maxfev,
            "random_seed": random_seed,
            "likelihood": "estimated_noise_gaussian",
        },
        "legacy_source_config": {
            key: data[key] for key in legacy_source_keys if key in data
        },
        "legacy_requested_choice": requested_choice,
        "legacy_requested_region": {
            "bounds_cm1": list(fallback),
            "roi_mode": roi_mode,
        },
        "migration_profile_source_kind": "workspace",
        "migration_profile_base_id": BUILT_IN_ACQUISITION_PROFILE_ID,
    }
    return build_analysis_plan_draft(
        lifecycle=(
            "needs_baseline_review"
            if effective_method == "asls"
            else "needs_discovery"
        ),
        acquisition_profile=migrated_profile,
        preprocessing_provenance=provenance,
    )

@dataclass(frozen=True, slots=True)
class LoadedWorkspaceState:
    workspace_state: ExplorerWorkspaceState
    analysis_plan: AnalysisPlanDraft | ResolvedAnalysisPlan


def scenario_to_dict(scenario: ComparisonScenario) -> dict[str, object]:
    assert scenario.analysis_plan is not None
    return {
        "schema_version": SCENARIO_SCHEMA_VERSION,
        "kind": "explorer_scenario",
        "name": scenario.name,
        "dates": list(scenario.dates),
        "metal": scenario.metal,
        "keyword": scenario.keyword,
        "dataset_level": scenario.dataset_level,
        "selected_folders": list(scenario.selected_folders),
        "selected_files": list(scenario.selected_files),
        "preset": normalize_preset(scenario.preset),
        "theme": normalize_theme(scenario.theme),
        "analysis_plan": analysis_plan_to_dict(scenario.analysis_plan),
    }


def scenario_from_dict(data: Mapping[str, object]) -> ComparisonScenario:
    allowed = {
        "schema_version", "kind", "name", "dates", "metal", "keyword",
        "dataset_level", "selected_folders", "selected_files", "preset", "theme",
        "analysis_plan",
    }
    payload = _closed_mapping(data, "scenario", allowed)
    if payload["schema_version"] != SCENARIO_SCHEMA_VERSION or payload["kind"] != "explorer_scenario":
        raise ValueError("Unsupported scenario schema.")
    plan_payload = _mapping(payload["analysis_plan"], "analysis_plan")
    return ComparisonScenario(
        name=str(payload["name"]),
        dates=tuple(str(item) for item in _sequence(payload["dates"], "dates")),
        metal=str(payload["metal"]),
        keyword=str(payload["keyword"]),
        dataset_level=str(payload["dataset_level"]),
        selected_folders=tuple(str(item) for item in _sequence(payload["selected_folders"], "selected_folders")),
        selected_files=tuple(str(item) for item in _sequence(payload["selected_files"], "selected_files")),
        preset=str(payload["preset"]),
        theme=str(payload["theme"]),
        analysis_plan=analysis_plan_from_dict(plan_payload),
    )


def save_scenario(scenario: ComparisonScenario, project_root: Path | None = None) -> Path:
    path = comparison_scenario_dir(project_root) / f"{scenario.slug}.json"
    path.write_text(json.dumps(scenario_to_dict(scenario), ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def load_scenario(name_or_path: str, project_root: Path | None = None) -> ComparisonScenario:
    candidate = Path(name_or_path)
    if not candidate.exists():
        candidate = comparison_scenario_dir(project_root) / f"{_safe_slug(name_or_path)}.json"
    return scenario_from_dict(json.loads(candidate.read_text(encoding="utf-8")))


def list_saved_scenarios(project_root: Path | None = None) -> list[Path]:
    return sorted(comparison_scenario_dir(project_root).glob("*.json"))


def workspace_state_to_dict(
    state: ExplorerWorkspaceState,
    plan: AnalysisPlanDraft | ResolvedAnalysisPlan,
) -> dict[str, object]:
    workspace = state.normalized()
    return {
        "schema_version": WORKSPACE_SCHEMA_VERSION,
        "kind": "explorer_workspace",
        "name": workspace.name,
        "preset": workspace.preset,
        "theme": workspace.theme,
        "comparison_view": workspace.comparison_view,
        "comparison_mode_enabled": workspace.comparison_mode_enabled,
        "dates": list(workspace.dates),
        "metal": workspace.metal,
        "keyword": workspace.keyword,
        "dataset_level": workspace.dataset_level,
        "selected_folders": list(workspace.selected_folders),
        "selected_files": list(workspace.selected_files),
        "error_mode": workspace.error_mode,
        "max_fit_plots": workspace.max_fit_plots,
        "show_classic_plots": workspace.show_classic_plots,
        "active_scenario_name": workspace.active_scenario_name,
        "active_scenarios": [scenario_to_dict(item) for item in workspace.active_scenarios],
        "saved_at": workspace.saved_at,
        "ui_mode": workspace.ui_mode,
        "analysis_type": workspace.analysis_type,
        "uvvis_source_paths": list(workspace.uvvis_source_paths),
        "uvvis_wavelength_range": list(workspace.uvvis_wavelength_range),
        "uvvis_normalize": workspace.uvvis_normalize,
        "setting_source": workspace.setting_source,
        "plot_scope": workspace.plot_scope,
        "analysis_plan": analysis_plan_to_dict(plan),
    }


def _workspace_v3_from_dict(payload: Mapping[str, object]) -> LoadedWorkspaceState:
    allowed = {
        "schema_version", "kind", "name", "preset", "theme", "comparison_view",
        "comparison_mode_enabled", "dates", "metal", "keyword", "dataset_level",
        "selected_folders", "selected_files", "error_mode", "max_fit_plots",
        "show_classic_plots", "active_scenario_name", "active_scenarios", "saved_at",
        "ui_mode", "analysis_type", "uvvis_source_paths", "uvvis_wavelength_range",
        "uvvis_normalize", "setting_source", "plot_scope", "analysis_plan",
    }
    data = _closed_mapping(payload, "workspace", allowed)
    if data["schema_version"] != WORKSPACE_SCHEMA_VERSION or data["kind"] != "explorer_workspace":
        raise ValueError("Unsupported workspace schema.")
    plan_payload = _mapping(data["analysis_plan"], "analysis_plan")
    try:
        plan = analysis_plan_from_dict(plan_payload)
    except ValueError as exc:
        if "acquisition_profile" in str(exc):
            raise ValueError("missing_acquisition_profile") from exc
        raise
    wavelength = _sequence(data["uvvis_wavelength_range"], "uvvis_wavelength_range")
    state = ExplorerWorkspaceState(
        name=str(data["name"]),
        preset=str(data["preset"]),
        theme=str(data["theme"]),
        comparison_view=str(data["comparison_view"]),
        comparison_mode_enabled=_boolean(data["comparison_mode_enabled"], "comparison_mode_enabled"),
        dates=[str(item) for item in _sequence(data["dates"], "dates")],
        metal=str(data["metal"]),
        keyword=str(data["keyword"]),
        dataset_level=str(data["dataset_level"]),
        selected_folders=[str(item) for item in _sequence(data["selected_folders"], "selected_folders")],
        selected_files=[str(item) for item in _sequence(data["selected_files"], "selected_files")],
        error_mode=str(data["error_mode"]),
        max_fit_plots=int(data["max_fit_plots"]),
        show_classic_plots=_boolean(data["show_classic_plots"], "show_classic_plots"),
        active_scenario_name=None if data["active_scenario_name"] is None else str(data["active_scenario_name"]),
        active_scenarios=[scenario_from_dict(_mapping(item, "active_scenarios")) for item in _sequence(data["active_scenarios"], "active_scenarios")],
        saved_at=str(data["saved_at"]),
        ui_mode=str(data["ui_mode"]),
        analysis_type=str(data["analysis_type"]),
        uvvis_source_paths=[str(item) for item in _sequence(data["uvvis_source_paths"], "uvvis_source_paths")],
        uvvis_wavelength_range=(float(wavelength[0]), float(wavelength[1])),
        uvvis_normalize=_boolean(data["uvvis_normalize"], "uvvis_normalize"),
        setting_source=str(data["setting_source"]),
        plot_scope=str(data["plot_scope"]),
    ).normalized()
    return LoadedWorkspaceState(state, plan)


def load_workspace_state(
    source: str | Path | Mapping[str, object],
    project_root: Path | None = None,
) -> LoadedWorkspaceState:
    del project_root
    if isinstance(source, Mapping):
        payload = source
    else:
        candidate = Path(source)
        if not candidate.exists():
            candidate = workspace_state_dir() / f"{_safe_slug(str(source))}.json"
        payload = json.loads(candidate.read_text(encoding="utf-8"))
    version = payload.get("schema_version", 1)
    if version in {1, 2}:
        plan = migrate_legacy_workspace_to_staged_draft(payload)
        state = ExplorerWorkspaceState(
            name=str(payload.get("name", "last-session")),
            preset=str(payload.get("preset", DEFAULT_PRESET)),
            theme=str(payload.get("theme", DEFAULT_THEME)),
            comparison_view=str(payload.get("comparison_view", "cards")),
            comparison_mode_enabled=bool(payload.get("comparison_mode_enabled", True)),
            dates=[str(item) for item in payload.get("dates", [])],
            metal=str(payload.get("metal", "Both")),
            keyword=str(payload.get("keyword", "")),
            dataset_level=str(payload.get("dataset_level", "group")),
            selected_folders=[str(item) for item in payload.get("selected_folders", [])],
            selected_files=[str(item) for item in payload.get("selected_files", [])],
            error_mode=str(payload.get("error_mode", "sem")),
            max_fit_plots=int(payload.get("max_fit_plots", 12)),
            show_classic_plots=bool(payload.get("show_classic_plots", False)),
            active_scenario_name=None,
            active_scenarios=[],
            saved_at=str(payload.get("saved_at", datetime.now().isoformat(timespec="seconds"))),
            ui_mode=str(payload.get("ui_mode", "advanced")),
            analysis_type=str(payload.get("analysis_type", "nir")),
            uvvis_source_paths=[str(item) for item in payload.get("uvvis_source_paths", [])],
            uvvis_wavelength_range=tuple(payload.get("uvvis_wavelength_range", (300.0, 900.0))),
            uvvis_normalize=bool(payload.get("uvvis_normalize", False)),
            setting_source="migrated workspace",
            plot_scope=str(payload.get("plot_scope", "core")),
        ).normalized()
        return LoadedWorkspaceState(state, plan)
    return _workspace_v3_from_dict(payload)


def workspace_state_from_dict(data: Mapping[str, object]) -> LoadedWorkspaceState:
    return load_workspace_state(data)


def save_workspace_state(
    state: ExplorerWorkspaceState,
    plan: AnalysisPlanDraft | ResolvedAnalysisPlan,
    project_root: Path | None = None,
) -> Path:
    path = workspace_state_dir(project_root) / f"{state.slug}.json"
    path.write_text(json.dumps(workspace_state_to_dict(state, plan), ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def list_saved_workspace_states(project_root: Path | None = None) -> list[Path]:
    return sorted(workspace_state_dir(project_root).glob("*.json"))
