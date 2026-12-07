from __future__ import annotations

import argparse
from concurrent.futures import CancelledError
import hashlib
import importlib
import inspect
import json
import os
import shutil
import sys
import threading
import time
import traceback
import warnings
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from types import MappingProxyType
from typing import Any, Callable, Mapping, Sequence, cast

import matplotlib
import numpy as np
from sers_core.folder_defaults import default_data_root
from sers_core.run_spec import NIRRunSpec, RunSpec, normalize_analysis_modality
from sers_core.types import AnalysisPlanDraft, CancelCheck, ResolvedAnalysisPlan


_CLI_LOAD_STATE = threading.local()


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_ROOT = default_data_root()
DEFAULT_NIR_DATA_ROOT = DEFAULT_DATA_ROOT
DEFAULT_UVVIS_DATA_ROOT = Path(
    os.environ.get("SERS_UVVIS_DATA_ROOT", str(DEFAULT_NIR_DATA_ROOT))
)
UVVIS_FILE_EXTENSIONS = (".asc", ".csv", ".tsv", ".txt")
@dataclass(frozen=True, slots=True)
class NIRSpeedProfile:
    fit_attempts: int
    refinement_iterations: int
    optimization_iterations: int
    baseline_method: str
    arpls_max_iter: int


NIR_SPEED_PROFILES: Mapping[str, NIRSpeedProfile] = MappingProxyType(
    {
        "accurate": NIRSpeedProfile(6, 3, 2, "iarpls", 50),
        "balanced": NIRSpeedProfile(4, 2, 1, "iarpls", 30),
        "fast": NIRSpeedProfile(2, 1, 1, "endpoint", 15),
    }
)


class CLIUsageError(ValueError):
    """Invalid CLI/profile/plan input (exit status 2)."""


class MissingProviderError(RuntimeError):
    """A selected baseline provider is unavailable (exit status 5)."""


@dataclass(frozen=True, slots=True)
class CLIOutcome:
    exit_code: int
    result: Any
    config: Any
    run_spec: Any | None
    analysis_plan: Any | None


@dataclass(slots=True)
class UVVisRunConfig:
    """UV/Vis CLI config; normalize affects plots only and summaries remain raw."""

    source_paths: list[str]
    wavelength_range: tuple[float, float]
    normalize: bool = False
    plot_scope: str = "dashboard"
    analysis_type: str = "uvvis"


@dataclass(slots=True)
class UVVisRunResult:
    records: list[Any]
    summaries: list[Any]
    diagnostics: dict[str, Any]


def ensure_project_on_path() -> None:
    if not (PROJECT_DIR / "sers_core").is_dir():
        raise FileNotFoundError(
            f"Could not find sers_core next to this script: {PROJECT_DIR}"
        )
    project_dir_text = str(PROJECT_DIR)
    if project_dir_text not in sys.path:
        sys.path.insert(0, project_dir_text)


def find_first_asc_parent(root: Path, max_scan: int = 20000) -> Path | None:
    """Return the first ASC parent while bounding all inspected files."""
    if not root.exists() or max_scan <= 0:
        return None
    pending = [root]
    scanned = 0
    while pending:
        directory = pending.pop(0)
        try:
            entries = sorted(os.scandir(directory), key=lambda item: item.name.casefold())
        except OSError:
            continue
        for entry in entries:
            if entry.is_dir(follow_symlinks=False):
                pending.append(Path(entry.path))
                continue
            if not entry.is_file(follow_symlinks=False):
                continue
            scanned += 1
            if entry.name.lower().endswith(".asc"):
                return Path(entry.path).parent
            if scanned >= max_scan:
                return None
    return None


def find_asc_parent_counts(root: Path, max_scan: int = 20000) -> dict[Path, int]:
    """Count ASC files by direct parent while bounding all inspected files."""
    if not root.exists() or max_scan <= 0:
        return {}
    pending = [root]
    scanned = 0
    counts: dict[Path, int] = {}
    while pending:
        directory = pending.pop(0)
        try:
            entries = sorted(os.scandir(directory), key=lambda item: item.name.casefold())
        except OSError:
            continue
        for entry in entries:
            if entry.is_dir(follow_symlinks=False):
                pending.append(Path(entry.path))
                continue
            if not entry.is_file(follow_symlinks=False):
                continue
            scanned += 1
            if entry.name.lower().endswith(".asc"):
                parent = Path(entry.path).parent
                counts[parent] = counts.get(parent, 0) + 1
            if scanned >= max_scan:
                return counts
    return counts


def resolve_base_dir(base_dir: str | None, data_root: Path) -> Path:
    if base_dir:
        return Path(base_dir).expanduser().resolve()
    detected = find_first_asc_parent(data_root)
    if detected is not None:
        return detected.resolve()
    return data_root.resolve()


def json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return [json_safe(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        return value.item()
    return value


def _staged_json_object(value: object, field_name: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise CLIUsageError(f"{field_name} must be a JSON object.")
    return value


def _staged_closed_object(
    value: object,
    field_name: str,
    allowed_keys: set[str],
) -> Mapping[str, object]:
    data = _staged_json_object(value, field_name)
    unknown = sorted(set(data) - allowed_keys)
    if unknown:
        raise CLIUsageError(
            f"{field_name} contains unknown fields: {', '.join(unknown)}."
        )
    return data


def _staged_required(data: Mapping[str, object], key: str, field_name: str) -> object:
    if key not in data:
        raise CLIUsageError(f"{field_name} is missing required field {key!r}.")
    return data[key]


def _staged_sequence(value: object, field_name: str) -> Sequence[object]:
    if not isinstance(value, (list, tuple)):
        raise CLIUsageError(f"{field_name} must be a JSON array.")
    return value


def _staged_number(value: object, field_name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not np.isfinite(value)
    ):
        raise CLIUsageError(f"{field_name} must be a finite real number.")
    return float(value)


def _staged_integer(value: object, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise CLIUsageError(f"{field_name} must be an integer.")
    return value


def _staged_string(value: object, field_name: str) -> str:
    if not isinstance(value, str):
        raise CLIUsageError(f"{field_name} must be a string.")
    return value


def _staged_boolean(value: object, field_name: str) -> bool:
    if not isinstance(value, bool):
        raise CLIUsageError(f"{field_name} must be boolean.")
    return value


def _staged_optional_number(value: object, field_name: str) -> float | None:
    return None if value is None else _staged_number(value, field_name)


def _staged_pair(value: object, field_name: str) -> tuple[float, float]:
    items = _staged_sequence(value, field_name)
    if len(items) != 2:
        raise CLIUsageError(f"{field_name} must contain exactly two values.")
    return (
        _staged_number(items[0], f"{field_name}[0]"),
        _staged_number(items[1], f"{field_name}[1]"),
    )


def _profile_from_staged_json(value: object):
    from sers_core.config import validate_acquisition_profile
    from sers_core.types import (
        AcquisitionProfile,
        BaselineChallengeSpec,
        BaselineSpec,
        CandidateDiscoveryConfig,
        RegionSearchConfig,
        freeze_json_mapping,
    )

    profile_data = _staged_closed_object(
        value,
        "acquisition profile",
        {"schema_version", "profile_id", "region_search", "discovery"},
    )
    search_data = _staged_closed_object(
        _staged_required(profile_data, "region_search", "acquisition profile"),
        "region_search",
        {
            "search_range_cm1", "fallback_region_cm1", "suggested_region_width_cm1",
            "step_cm1", "minimum_region_points", "optimization_iterations",
            "minimum_points_for_score", "selection_policy",
            "candidate_filter_cm1",
        },
    )
    discovery_data = _staged_closed_object(
        _staged_required(profile_data, "discovery", "acquisition profile"),
        "discovery",
        {
            "minimum_prominence_noise_ratio", "minimum_relative_prominence",
            "minimum_separation_cm1",
            "minimum_width_cm1", "maximum_width_cm1", "maximum_candidates",
            "baseline", "challengers", "smoothing_window_cm1",
            "aggregation_tolerance_cm1", "minimum_support_fraction",
            "minimum_support_records", "maximum_spacing_ratio",
            "plateau_minimum_samples", "saturation_relative_tolerance",
            "instrument_ceiling_fraction",
        },
    )
    baseline_data = _staged_closed_object(
        _staged_required(discovery_data, "baseline", "discovery"),
        "baseline",
        {
            "method", "parameters", "context_pad_cm1", "provider",
            "provider_version", "irregular_grid_policy",
        },
    )
    challenger_data = _staged_closed_object(
        _staged_required(discovery_data, "challengers", "discovery"),
        "challengers",
        {
            "enabled", "methods", "center_drift_cm1", "width_relative_drift",
            "count_mismatch_is_sensitive",
        },
    )
    parameters = _staged_json_object(
        _staged_required(baseline_data, "parameters", "baseline"),
        "baseline.parameters",
    )
    challenger_methods = tuple(
        _staged_string(item, f"challengers.methods[{index}]")
        for index, item in enumerate(
            _staged_sequence(
                _staged_required(challenger_data, "methods", "challengers"),
                "challengers.methods",
            )
        )
    )
    try:
        profile = AcquisitionProfile(
            schema_version=_staged_integer(
                _staged_required(profile_data, "schema_version", "acquisition profile"),
                "acquisition_profile.schema_version",
            ),
            profile_id=_staged_string(
                _staged_required(profile_data, "profile_id", "acquisition profile"),
                "acquisition_profile.profile_id",
            ),
            region_search=RegionSearchConfig(
                search_range_cm1=_staged_pair(
                    _staged_required(search_data, "search_range_cm1", "region_search"),
                    "region_search.search_range_cm1",
                ),
                fallback_region_cm1=_staged_pair(
                    _staged_required(search_data, "fallback_region_cm1", "region_search"),
                    "region_search.fallback_region_cm1",
                ),
                suggested_region_width_cm1=_staged_number(
                    _staged_required(search_data, "suggested_region_width_cm1", "region_search"),
                    "region_search.suggested_region_width_cm1",
                ),
                step_cm1=_staged_number(
                    _staged_required(search_data, "step_cm1", "region_search"),
                    "region_search.step_cm1",
                ),
                minimum_region_points=_staged_integer(
                    _staged_required(search_data, "minimum_region_points", "region_search"),
                    "region_search.minimum_region_points",
                ),
                optimization_iterations=_staged_integer(
                    _staged_required(search_data, "optimization_iterations", "region_search"),
                    "region_search.optimization_iterations",
                ),
                minimum_points_for_score=_staged_integer(
                    _staged_required(search_data, "minimum_points_for_score", "region_search"),
                    "region_search.minimum_points_for_score",
                ),
                selection_policy=_staged_string(
                    _staged_required(search_data, "selection_policy", "region_search"),
                    "region_search.selection_policy",
                ),
                candidate_filter_cm1=(
                    None if search_data.get("candidate_filter_cm1") is None
                    else _staged_pair(
                        search_data["candidate_filter_cm1"],
                        "region_search.candidate_filter_cm1",
                    )
                ),
            ),
            discovery=CandidateDiscoveryConfig(
                minimum_prominence_noise_ratio=_staged_number(
                    _staged_required(discovery_data, "minimum_prominence_noise_ratio", "discovery"),
                    "discovery.minimum_prominence_noise_ratio",
                ),
                minimum_relative_prominence=_staged_number(
                    _staged_required(discovery_data, "minimum_relative_prominence", "discovery"),
                    "discovery.minimum_relative_prominence",
                ),
                minimum_separation_cm1=_staged_number(
                    _staged_required(discovery_data, "minimum_separation_cm1", "discovery"),
                    "discovery.minimum_separation_cm1",
                ),
                minimum_width_cm1=_staged_number(
                    _staged_required(discovery_data, "minimum_width_cm1", "discovery"),
                    "discovery.minimum_width_cm1",
                ),
                maximum_width_cm1=_staged_optional_number(
                    _staged_required(discovery_data, "maximum_width_cm1", "discovery"),
                    "discovery.maximum_width_cm1",
                ),
                maximum_candidates=_staged_integer(
                    _staged_required(discovery_data, "maximum_candidates", "discovery"),
                    "discovery.maximum_candidates",
                ),
                baseline=BaselineSpec(
                    method=_staged_string(_staged_required(baseline_data, "method", "baseline"), "baseline.method"),
                    parameters=freeze_json_mapping(parameters),
                    context_pad_cm1=_staged_number(_staged_required(baseline_data, "context_pad_cm1", "baseline"), "baseline.context_pad_cm1"),
                    provider=_staged_string(_staged_required(baseline_data, "provider", "baseline"), "baseline.provider"),
                    provider_version=_staged_string(_staged_required(baseline_data, "provider_version", "baseline"), "baseline.provider_version"),
                    irregular_grid_policy=_staged_string(_staged_required(baseline_data, "irregular_grid_policy", "baseline"), "baseline.irregular_grid_policy"),
                ),
                challengers=BaselineChallengeSpec(
                    enabled=_staged_boolean(_staged_required(challenger_data, "enabled", "challengers"), "challengers.enabled"),
                    methods=challenger_methods,
                    center_drift_cm1=_staged_number(_staged_required(challenger_data, "center_drift_cm1", "challengers"), "challengers.center_drift_cm1"),
                    width_relative_drift=_staged_number(_staged_required(challenger_data, "width_relative_drift", "challengers"), "challengers.width_relative_drift"),
                    count_mismatch_is_sensitive=_staged_boolean(_staged_required(challenger_data, "count_mismatch_is_sensitive", "challengers"), "challengers.count_mismatch_is_sensitive"),
                ),
                smoothing_window_cm1=_staged_optional_number(
                    _staged_required(discovery_data, "smoothing_window_cm1", "discovery"),
                    "discovery.smoothing_window_cm1",
                ),
                aggregation_tolerance_cm1=_staged_number(_staged_required(discovery_data, "aggregation_tolerance_cm1", "discovery"), "discovery.aggregation_tolerance_cm1"),
                minimum_support_fraction=_staged_number(_staged_required(discovery_data, "minimum_support_fraction", "discovery"), "discovery.minimum_support_fraction"),
                minimum_support_records=_staged_integer(_staged_required(discovery_data, "minimum_support_records", "discovery"), "discovery.minimum_support_records"),
                maximum_spacing_ratio=_staged_number(_staged_required(discovery_data, "maximum_spacing_ratio", "discovery"), "discovery.maximum_spacing_ratio"),
                plateau_minimum_samples=_staged_integer(_staged_required(discovery_data, "plateau_minimum_samples", "discovery"), "discovery.plateau_minimum_samples"),
                saturation_relative_tolerance=_staged_number(_staged_required(discovery_data, "saturation_relative_tolerance", "discovery"), "discovery.saturation_relative_tolerance"),
                instrument_ceiling_fraction=_staged_number(_staged_required(discovery_data, "instrument_ceiling_fraction", "discovery"), "discovery.instrument_ceiling_fraction"),
            ),
        )
        return validate_acquisition_profile(profile)
    except CLIUsageError:
        raise
    except (TypeError, ValueError) as exc:
        raise CLIUsageError(f"Invalid acquisition profile: {exc}") from exc


def _load_staged_acquisition_profile(source: str):
    from sers_core.config import (
        BUILT_IN_ACQUISITION_PROFILE_ID,
        RECOMMENDED_ACQUISITION_PROFILE_ID,
        STABLE_ACQUISITION_PROFILE_ID,
        built_in_acquisition_profile,
    )

    source_text = str(source).strip()
    if source_text in {
        BUILT_IN_ACQUISITION_PROFILE_ID,
        STABLE_ACQUISITION_PROFILE_ID,
        RECOMMENDED_ACQUISITION_PROFILE_ID,
    }:
        return built_in_acquisition_profile(source_text), "built_in"
    path = Path(source_text).expanduser()
    if not path.is_file():
        raise CLIUsageError(
            f"Unknown acquisition profile ID or JSON path: {source_text!r}."
        )

    def reject_duplicate_keys(items: list[tuple[str, object]]) -> dict[str, object]:
        result: dict[str, object] = {}
        for key, item in items:
            if key in result:
                raise CLIUsageError(
                    f"Acquisition profile JSON contains duplicate key {key!r}."
                )
            result[key] = item
        return result

    try:
        payload = json.loads(
            path.read_text(encoding="utf-8"),
            object_pairs_hook=reject_duplicate_keys,
        )
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise CLIUsageError(
            f"Could not read acquisition profile JSON {path}: {exc}"
        ) from exc
    data = _staged_json_object(payload, "acquisition profile")
    if "artifact_type" in data:
        if data["artifact_type"] != "acquisition_profile":
            raise CLIUsageError(
                f"Unsupported acquisition profile artifact_type: {data['artifact_type']!r}."
            )
        data = {key: item for key, item in data.items() if key != "artifact_type"}
    return _profile_from_staged_json(data), "file"


def load_staged_acquisition_profile(source: str | Path):
    """Return the validated acquisition profile named by an ID or JSON path.

    The desktop console calls this on its injected core module so profile
    parsing is never duplicated.  It preserves the parser's own error detail and
    reports it as ``ValueError`` for GUI use.
    """
    try:
        profile, _source_kind = _load_staged_acquisition_profile(str(source))
    except CLIUsageError as exc:
        raise ValueError(str(exc)) from exc
    return profile


def _thaw_staged_json(value: object) -> object:
    if isinstance(value, tuple):
        if all(
            isinstance(item, tuple)
            and len(item) == 2
            and isinstance(item[0], str)
            for item in value
        ):
            return {item[0]: _thaw_staged_json(item[1]) for item in value}
        return [_thaw_staged_json(item) for item in value]
    return value


def _staged_arpls_baseline(template, max_iter: int):
    from sers_core.config import built_in_acquisition_profile
    from sers_core.types import BaselineSpec, freeze_json_mapping

    active = (
        template
        if template.method == "arpls"
        else built_in_acquisition_profile().discovery.baseline
    )
    parameters = _thaw_staged_json(active.parameters)
    if not isinstance(parameters, dict):
        raise CLIUsageError("arPLS baseline parameters are invalid.")
    if "stability_comparison_max_iter" not in parameters:
        parameters["max_iter"] = int(max_iter)
    return BaselineSpec(
        method="arpls",
        parameters=freeze_json_mapping(parameters),
        context_pad_cm1=active.context_pad_cm1,
        provider="pybaselines",
        provider_version="1.2.1",
        irregular_grid_policy="uniform_baseline_interpolation",
    )


def _staged_iarpls_baseline(template):
    from sers_core.config import (
        RECOMMENDED_ACQUISITION_PROFILE_ID,
        built_in_acquisition_profile,
    )
    from sers_core.types import BaselineSpec, freeze_json_mapping

    active = (
        template
        if template.method == "iarpls"
        else built_in_acquisition_profile(
            RECOMMENDED_ACQUISITION_PROFILE_ID
        ).discovery.baseline
    )
    parameters = _thaw_staged_json(active.parameters)
    if not isinstance(parameters, dict):
        raise CLIUsageError("iarPLS baseline parameters are invalid.")
    return BaselineSpec(
        method="iarpls",
        parameters=freeze_json_mapping(parameters),
        context_pad_cm1=active.context_pad_cm1,
        provider="pybaselines",
        provider_version="1.2.1",
        irregular_grid_policy="uniform_baseline_interpolation",
    )


def _staged_baseline_for_method(template, method: str, arpls_max_iter: int):
    from sers_core.types import BaselineSpec, freeze_json_mapping

    if method == "iarpls":
        return _staged_iarpls_baseline(template)
    if method == "arpls":
        return _staged_arpls_baseline(template, arpls_max_iter)
    if method == "endpoint":
        return BaselineSpec(
            method="endpoint",
            parameters=freeze_json_mapping({}),
            context_pad_cm1=template.context_pad_cm1,
            provider="project_endpoint",
            provider_version="project-endpoint/v1",
            irregular_grid_policy="uniform_baseline_interpolation",
        )
    raise CLIUsageError("CLI baseline method must be iarpls, arpls, or endpoint.")


def _parse_staged_challengers(value: str | None, current):
    from sers_core.types import BaselineChallengeSpec

    if value is None:
        return current
    requested = tuple(
        item.strip().lower() for item in str(value).split(",") if item.strip()
    )
    allowed_order = ("iarpls", "rolling_ball", "snip")
    unknown = sorted(set(requested) - set(allowed_order))
    if unknown:
        raise CLIUsageError(
            f"Unsupported baseline challengers: {', '.join(unknown)}."
        )
    if len(requested) != len(set(requested)):
        raise CLIUsageError("Baseline challengers must be unique.")
    methods = tuple(method for method in allowed_order if method in requested)
    return BaselineChallengeSpec(
        enabled=bool(methods),
        methods=methods,
        center_drift_cm1=current.center_drift_cm1,
        width_relative_drift=current.width_relative_drift,
        count_mismatch_is_sensitive=current.count_mismatch_is_sensitive,
    )


def _resolve_new_staged_profile(args: argparse.Namespace):
    from sers_core.config import (
        acquisition_profile_sha256,
        derive_acquisition_profile,
        validate_acquisition_profile,
    )

    base, base_source_kind = _load_staged_acquisition_profile(
        args.acquisition_profile
    )
    if base.discovery.baseline.method == "asls":
        raise CLIUsageError(
            "Migration-only AsLS profiles must be loaded through --analysis-plan."
        )
    base_id = base.profile_id.split("@", 1)[0]
    speed = NIR_SPEED_PROFILES[args.speed_profile]
    search = replace(
        base.region_search,
        optimization_iterations=speed.optimization_iterations,
    )
    speed_baseline_method = (
        "endpoint"
        if speed.baseline_method == "endpoint"
        else (
            base.discovery.baseline.method
            if base.discovery.baseline.method in {"arpls", "iarpls"}
            else speed.baseline_method
        )
    )
    discovery = replace(
        base.discovery,
        baseline=_staged_baseline_for_method(
            base.discovery.baseline,
            speed_baseline_method,
            speed.arpls_max_iter,
        ),
    )

    search_overrides = {
        "candidate_filter_cm1": (
            None
            if args.search_range is None
            else tuple(float(item) for item in args.search_range)
        ),
        "search_range_cm1": (
            None
            if args.search_range is None
            else tuple(float(item) for item in args.search_range)
        ),
        "fallback_region_cm1": (
            None
            if args.fallback_region is None
            else tuple(float(item) for item in args.fallback_region)
        ),
        "suggested_region_width_cm1": args.region_width,
        "step_cm1": args.roi_step,
    }
    discovery_overrides = {
        "minimum_relative_prominence": getattr(args, "minimum_relative_prominence", None),
        "minimum_separation_cm1": args.minimum_separation_cm1,
        "minimum_width_cm1": args.minimum_width_cm1,
        "maximum_width_cm1": args.maximum_width_cm1,
        "aggregation_tolerance_cm1": args.aggregation_tolerance_cm1,
        "minimum_support_fraction": args.minimum_support_fraction,
        "minimum_support_records": args.minimum_support_records,
        "smoothing_window_cm1": args.smoothing_window_cm1,
    }
    search = replace(
        search,
        **{
            key: item
            for key, item in search_overrides.items()
            if item is not None
        },
    )
    discovery = replace(
        discovery,
        **{
            key: item
            for key, item in discovery_overrides.items()
            if item is not None
        },
    )
    if args.baseline_method is not None:
        discovery = replace(
            discovery,
            baseline=_staged_baseline_for_method(
                discovery.baseline,
                args.baseline_method,
                speed.arpls_max_iter,
            ),
        )
    discovery = replace(
        discovery,
        challengers=_parse_staged_challengers(
            args.baseline_challengers,
            discovery.challengers,
        ),
    )
    provisional = replace(
        base,
        profile_id=base_id,
        region_search=search,
        discovery=discovery,
    )
    try:
        validate_acquisition_profile(provisional)
    except (TypeError, ValueError) as exc:
        raise CLIUsageError(f"Invalid staged profile overrides: {exc}") from exc
    if acquisition_profile_sha256(provisional) == acquisition_profile_sha256(base):
        return base, base_source_kind, base_id
    derived = derive_acquisition_profile(
        base,
        region_search=search,
        discovery=discovery,
    )
    return derived, "cli_override", base_id


def _staged_plan_provenance(plan) -> dict[str, object]:
    provenance = _thaw_staged_json(plan.preprocessing_provenance)
    if not isinstance(provenance, dict):
        raise CLIUsageError("Analysis plan provenance is invalid.")
    return provenance


def _staged_plan_runtime_settings(plan) -> dict[str, object]:
    provenance = _staged_plan_provenance(plan)
    required = {
        "profile_source_kind",
        "profile_base_id",
        "speed_profile",
        "normalization",
        "despike",
        "endpoint_leveling",
        "fitting",
    }
    missing = sorted(required - set(provenance))
    if missing:
        raise CLIUsageError(
            "Analysis plan is missing frozen runtime provenance: "
            + ", ".join(missing)
            + "."
        )
    despike = _staged_json_object(provenance["despike"], "plan despike")
    endpoint_leveling = _staged_json_object(
        provenance["endpoint_leveling"], "plan endpoint_leveling"
    )
    fitting = _staged_json_object(provenance["fitting"], "plan fitting")
    refinement_iterations = provenance.get(
        "refinement_iterations",
        fitting.get("refinement_iterations"),
    )
    if refinement_iterations is None:
        raise CLIUsageError(
            "Analysis plan is missing frozen refinement_iterations."
        )
    return {
        "profile_source_kind": provenance["profile_source_kind"],
        "profile_base_id": provenance["profile_base_id"],
        "speed_profile": provenance["speed_profile"],
        "fit_maxfev": fitting.get("fit_maxfev"),
        "fit_attempts": fitting.get("fit_attempts"),
        "refinement_iterations": refinement_iterations,
        "random_seed": fitting.get("random_seed"),
        "normalization": provenance["normalization"],
        "despike_enabled": despike.get("enabled"),
        "despike_threshold": despike.get("threshold"),
        "despike_max_passes": despike.get("max_passes"),
        "despike_max_width_cm1": despike.get("max_width_cm1"),
        "endpoint_leveling_enabled": endpoint_leveling.get("enabled"),
        "endpoint_leveling_fraction": endpoint_leveling.get("fraction"),
    }

def _staged_plan_fitting_value(
    plan,
    field: str,
    default: int,
) -> object:
    provenance = _staged_plan_provenance(plan)
    fitting = provenance.get("fitting")
    if not isinstance(fitting, Mapping):
        return default
    value = fitting.get(field)
    return default if value is None else value


def _build_staged_spec(
    args: argparse.Namespace,
    source_paths: Sequence[str],
    profile,
    *,
    profile_source_kind: str,
    profile_base_id: str,
    speed_profile: str,
    fit_maxfev: int,
    fit_attempts: int,
    refinement_iterations: int,
    random_seed: int,
    normalization: str,
    despike_enabled: bool,
    despike_threshold: float,
    despike_max_passes: int,
    despike_max_width_cm1: float,
    endpoint_leveling_enabled: bool,
    endpoint_leveling_fraction: float,
):
    from sers_core.run_spec import (
        NIRRunInputs,
        RunSpecValidationError,
        build_run_spec,
    )

    try:
        return build_run_spec("nir",
            NIRRunInputs(
                source_paths=tuple(str(item) for item in source_paths),
                profile_id=profile.profile_id,
                acquisition_profile=profile,
                profile_source_kind=profile_source_kind,
                profile_base_id=profile_base_id,
                speed_profile=speed_profile,
                fit_maxfev=fit_maxfev,
                fit_attempts=fit_attempts,
                refinement_iterations=refinement_iterations,
                random_seed=random_seed,
                normalization=normalization,
                io_workers=args.io_workers,
                plot_scope=args.plot_scope,
                despike_enabled=despike_enabled,
                despike_threshold=despike_threshold,
                despike_max_passes=despike_max_passes,
                despike_max_width_cm1=despike_max_width_cm1,
                endpoint_leveling_enabled=endpoint_leveling_enabled,
                endpoint_leveling_fraction=endpoint_leveling_fraction,
            )
        )
    except RunSpecValidationError as exc:
        raise CLIUsageError(str(exc)) from exc


def _staged_provenance_for_spec(spec: RunSpec) -> dict[str, object]:
    from sers_core.pipeline import _staged_preprocessing_provenance
    from sers_core.run_spec import nir_run_spec_to_analysis_config

    if not isinstance(spec, NIRRunSpec):
        raise CLIUsageError("Staged preprocessing requires NIR/SERS input.")
    return {
        **_staged_preprocessing_provenance(nir_run_spec_to_analysis_config(spec, base_dir=spec.source_paths[0])),
        "speed_profile": spec.speed_profile,
        "refinement_iterations": spec.refinement_iterations,
    }


def resolve_staged_nir_request(
    args: argparse.Namespace,
    *,
    source_paths: Sequence[str],
):
    from sers_core.config import (
        build_analysis_plan_draft,
        replace_migration_baseline,
    )
    from sers_core.scenarios import load_analysis_plan

    try:
        plan = load_analysis_plan(args.analysis_plan) if args.analysis_plan else None
    except (OSError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise CLIUsageError(f"Invalid analysis plan: {exc}") from exc

    if getattr(args, "extra_search", None) is not None and (
        not isinstance(plan, AnalysisPlanDraft)
        or plan.lifecycle not in {"assessed", "awaiting_decisions"}
    ):
        raise CLIUsageError(
            "--extra-search requires an assessed or awaiting_decisions AnalysisPlanDraft."
        )

    if plan is not None and getattr(plan, "lifecycle", None) == "needs_baseline_review":
        speed = NIR_SPEED_PROFILES[args.speed_profile]
        if args.baseline_method is None:
            spec = _build_staged_spec(
                args,
                source_paths,
                plan.acquisition_profile,
                profile_source_kind="workspace",
                profile_base_id=plan.acquisition_profile.profile_id.split("@", 1)[0],
                speed_profile=args.speed_profile,
                fit_maxfev=_staged_plan_fitting_value(
                    plan,
                    "fit_maxfev",
                    6000,
                ),
                fit_attempts=(
                    speed.fit_attempts
                    if args.fit_attempts is None
                    else args.fit_attempts
                ),
                refinement_iterations=(
                    speed.refinement_iterations
                    if args.refinement_iterations is None
                    else args.refinement_iterations
                ),
                random_seed=_staged_plan_fitting_value(
                    plan,
                    "random_seed",
                    0,
                ),
                normalization=args.normalization,
                despike_enabled=args.despike_enabled,
                despike_threshold=args.despike_threshold,
                despike_max_passes=args.despike_max_passes,
                despike_max_width_cm1=args.despike_max_width_cm1,
                endpoint_leveling_enabled=args.endpoint_leveling_enabled,
                endpoint_leveling_fraction=args.endpoint_leveling_fraction,
            )
            return spec, plan
        challengers = _parse_staged_challengers(
            args.baseline_challengers,
            plan.acquisition_profile.discovery.challengers,
        )
        baseline = _staged_baseline_for_method(
            plan.acquisition_profile.discovery.baseline,
            args.baseline_method,
            speed.arpls_max_iter,
        )
        try:
            replacement = replace_migration_baseline(
                plan,
                baseline,
                challengers=challengers,
            )
        except ValueError as exc:
            raise CLIUsageError(f"Invalid baseline review: {exc}") from exc
        spec = _build_staged_spec(
            args,
            source_paths,
            replacement.acquisition_profile,
            profile_source_kind="cli_override",
            profile_base_id=replacement.acquisition_profile.profile_id.split("@", 1)[0],
            speed_profile=args.speed_profile,
            fit_attempts=(
                speed.fit_attempts
                if args.fit_attempts is None
                else args.fit_attempts
            ),
            fit_maxfev=_staged_plan_fitting_value(
                plan,
                "fit_maxfev",
                6000,
            ),
            refinement_iterations=(
                speed.refinement_iterations
                if args.refinement_iterations is None
                else args.refinement_iterations
            ),
            random_seed=_staged_plan_fitting_value(
                plan,
                "random_seed",
                0,
            ),
            normalization=args.normalization,
            despike_enabled=args.despike_enabled,
            despike_threshold=args.despike_threshold,
            despike_max_passes=args.despike_max_passes,
            despike_max_width_cm1=args.despike_max_width_cm1,
            endpoint_leveling_enabled=args.endpoint_leveling_enabled,
            endpoint_leveling_fraction=args.endpoint_leveling_fraction,
        )
        provenance = _staged_plan_provenance(replacement)
        provenance.update(_staged_provenance_for_spec(spec))
        replacement = build_analysis_plan_draft(
            lifecycle="needs_discovery",
            acquisition_profile=replacement.acquisition_profile,
            preprocessing_provenance=provenance,
        )
        return spec, replacement

    if plan is not None:
        if args.discover_only and not hasattr(plan, "lifecycle"):
            raise CLIUsageError(
                "--discover-only cannot be combined with a resolved analysis plan."
            )
        settings = _staged_plan_runtime_settings(plan)
        spec = _build_staged_spec(
            args,
            source_paths,
            plan.acquisition_profile,
            profile_source_kind=str(settings["profile_source_kind"]),
            profile_base_id=str(settings["profile_base_id"]),
            speed_profile=str(settings["speed_profile"]),
            fit_maxfev=settings["fit_maxfev"],
            fit_attempts=settings["fit_attempts"],
            refinement_iterations=settings["refinement_iterations"],
            random_seed=settings["random_seed"],
            normalization=str(settings["normalization"]),
            despike_enabled=settings["despike_enabled"],
            despike_threshold=settings["despike_threshold"],
            despike_max_passes=settings["despike_max_passes"],
            despike_max_width_cm1=settings["despike_max_width_cm1"],
            endpoint_leveling_enabled=settings["endpoint_leveling_enabled"],
            endpoint_leveling_fraction=settings["endpoint_leveling_fraction"],
        )
        return spec, plan

    profile, source_kind, base_id = _resolve_new_staged_profile(args)
    speed = NIR_SPEED_PROFILES[args.speed_profile]
    spec = _build_staged_spec(
        args,
        source_paths,
        profile,
        profile_source_kind=source_kind,
        profile_base_id=base_id,
        speed_profile=args.speed_profile,
        fit_maxfev=(
            6000 if args.fit_maxfev is None else args.fit_maxfev
        ),
        fit_attempts=(
            speed.fit_attempts
            if args.fit_attempts is None
            else args.fit_attempts
        ),
        refinement_iterations=(
            speed.refinement_iterations
            if args.refinement_iterations is None
            else args.refinement_iterations
        ),
        random_seed=(
            0 if args.random_seed is None else args.random_seed
        ),
        normalization=args.normalization,
        despike_enabled=args.despike_enabled,
        despike_threshold=args.despike_threshold,
        despike_max_passes=args.despike_max_passes,
        despike_max_width_cm1=args.despike_max_width_cm1,
        endpoint_leveling_enabled=args.endpoint_leveling_enabled,
        endpoint_leveling_fraction=args.endpoint_leveling_fraction,
    )
    return spec, None


def normalize_dir_path(path_text: str) -> str:
    return str(Path(path_text).expanduser().resolve())


def make_dir_label(path_text: str) -> str:
    path = Path(path_text)
    parent = path.parent.name
    return f"{path.name} [{parent}]" if parent else path.name


def normalize_analysis_type(value: str | None) -> str:
    """Compatibility name for the shared modality alias normalization."""
    return normalize_analysis_modality(value)


def dedupe_paths(paths: list[Path]) -> list[Path]:
    unique: list[Path] = []
    seen: set[str] = set()
    for path in paths:
        key = str(path).casefold()
        if key not in seen:
            unique.append(path)
            seen.add(key)
    return unique


def selected_base_dirs(args: argparse.Namespace) -> list[Path]:
    return [
        Path(path_text).expanduser().resolve()
        for path_text in getattr(args, "base_dirs", []) or []
        if str(path_text).strip()
    ]


def _raise_for_implicit_nested_asc_scope(data_root: Path) -> None:
    root = data_root.resolve()
    folders = sorted(
        find_asc_parent_counts(root).items(),
        key=lambda item: str(item[0]).casefold(),
    )
    listed = [
        f"{folder.relative_to(root).as_posix()} ({count} .asc)"
        for folder, count in folders[:20]
    ]
    if len(folders) > 20:
        listed.append(f"... ({len(folders) - 20} more folders)")
    raise CLIUsageError(
        "Detected nested .asc folders under --data-root: "
        + "; ".join(listed)
        + ". Pass --base-dir <folder> to choose a source folder, or pass "
        "--base-dir <data_root> to analyze the whole tree recursively."
    )


def resolve_analysis_dirs(args: argparse.Namespace, data_root: Path) -> list[Path]:
    selected = selected_base_dirs(args)
    if not selected:
        base_dir = getattr(args, "base_dir", None)
        selected = [resolve_base_dir(base_dir, data_root)]
        if not base_dir and selected[0] != data_root.resolve():
            if len(find_asc_parent_counts(data_root)) > 1:
                _raise_for_implicit_nested_asc_scope(data_root)
    return dedupe_paths(selected)


def resolve_analysis_paths(args: argparse.Namespace, data_root: Path) -> list[Path]:
    selected = selected_base_dirs(args)
    if not selected and getattr(args, "base_dir", None):
        selected = [Path(args.base_dir).expanduser().resolve()]
    if not selected:
        selected = [data_root.resolve()]
    return dedupe_paths(selected)


def load_records_from_dirs(
    directories: list[Path],
    max_workers: int,
    *,
    cancel_check: CancelCheck | None = None,
) -> tuple[list[Any], dict[str, int]]:
    from sers_core.io import InputAdmissionError, NoReadableSpectraError, load_spectral_data, partial_parse_warnings

    if cancel_check is not None:
        cancel_check()
    _CLI_LOAD_STATE.admissions = ()
    records_by_path: dict[str, Any] = {}
    counts: dict[str, int] = {}
    loaded_admissions: list[Any] = []
    for directory in directories:
        if cancel_check is not None:
            cancel_check()
        if not directory.exists():
            counts[str(directory)] = 0
            continue
        admission = load_spectral_data(
            str(directory),
            max_workers=max_workers,
            cancel_check=cancel_check,
        )
        try:
            admission.require_complete()
        except NoReadableSpectraError as exc:
            raise CLIUsageError(
                f"{exc} Folder: {directory}. Choose a folder that contains "
                "readable .asc spectra."
            ) from exc
        except InputAdmissionError as exc:
            skipped = "; ".join(
                f"{Path(entry.filepath).name}: {entry.reason}"
                for entry in admission.skipped
            )
            raise CLIUsageError(
                f"{len(admission.skipped)} of {len(admission.discovered)} .asc "
                f"file(s) in {directory} could not be read and the CLI does not "
                f"skip files silently. Move or fix them, then rerun. Excluded: "
                f"{skipped}"
            ) from exc
        loaded_admissions.append(admission)
        loaded = admission.records
        if cancel_check is not None:
            cancel_check()
        counts[str(directory)] = len(loaded)
        for record in loaded:
            if cancel_check is not None:
                cancel_check()
            records_by_path[record.filepath] = record
    records = sorted(
        records_by_path.values(),
        key=lambda record: (record.voltage, record.suffix, record.filepath),
    )
    if cancel_check is not None:
        cancel_check()
    _CLI_LOAD_STATE.admissions = tuple(loaded_admissions)
    for warning in partial_parse_warnings(records):
        print(warning)
    return records, counts


def _merge_cli_admissions(
    admissions: Sequence[Any],
    selected_records: Sequence[Any],
) -> Any | None:
    if not admissions or not selected_records:
        return None
    if any(getattr(record, "admission_binding", None) is None for record in selected_records):
        return None
    if len(admissions) == 1 and {
        record.filepath for record in admissions[0].records
    } == {record.filepath for record in selected_records}:
        return admissions[0]
    from sers_core.io import AdmissionResult

    discovered = tuple(dict.fromkeys(
        filepath for admission in admissions for filepath in admission.discovered
    ))
    loaded_by_path: dict[str, Any] = {}
    skipped_by_path: dict[str, Any] = {}
    for admission in admissions:
        for entry in admission.loaded:
            loaded_by_path[entry.filepath] = entry
        for entry in admission.skipped:
            if entry.filepath not in loaded_by_path:
                skipped_by_path[entry.filepath] = entry
    loaded = tuple(
        loaded_by_path[filepath]
        for filepath in discovered
        if filepath in loaded_by_path
    )
    skipped = tuple(
        skipped_by_path[filepath]
        for filepath in discovered
        if filepath in skipped_by_path
    )
    return AdmissionResult(
        discovered=discovered,
        loaded=loaded,
        skipped=skipped,
    )


def _staged_nir_scope_summary(
    records: Sequence[Any],
    source_paths: Sequence[str],
) -> dict[str, object]:
    spot_counts: dict[str, int] = {}
    voltage_counts: dict[str, int] = {}
    for record in records:
        spot_folder = getattr(record, "spot_folder", None)
        if spot_folder is not None:
            spot_key = str(spot_folder)
            spot_counts[spot_key] = spot_counts.get(spot_key, 0) + 1
        metadata = getattr(record, "metadata", {})
        voltage_label = (
            metadata.get("voltage_label")
            if isinstance(metadata, Mapping)
            else None
        )
        voltage = voltage_label or getattr(record, "voltage", None)
        if voltage is not None:
            voltage_key = str(voltage)
            voltage_counts[voltage_key] = voltage_counts.get(voltage_key, 0) + 1
    selected_records = len(records)
    return {
        "discovered_asc": selected_records,
        "selected_records": selected_records,
        "excluded_asc": 0,
        "spot_count": len(spot_counts),
        "spot_counts": dict(sorted(spot_counts.items())),
        "voltage_counts": dict(sorted(voltage_counts.items())),
        "source_paths": list(source_paths),
    }


def run_cc_comparison(
    source_paths: Sequence[str | Path],
    settings: Any,
    *,
    output_dir: str | Path | None = None,
    cancel_check: CancelCheck | None = None,
) -> tuple[Any, Path | None]:
    """Compare one explicitly selected raw ASC spot series for the desktop GUI.

    ``settings`` must be caller-declared ``CCFitSettings``. Directories use
    complete recursive admission; explicit files are parsed without loading
    their unselected siblings. Missing, empty, or malformed sources fail the
    whole request. No preprocessing, normalization, or spot pooling is applied.
    An optional report destination must be new; the returned path is index.html.
    """
    from sers_core.cc_mechanism import CCFitSettings, compare_cc_models
    from sers_core.cc_mechanism_reporting import save_cc_mechanism_report
    from sers_core.io import load_spectral_data, load_spectral_record

    if cancel_check is not None:
        cancel_check()
    if not isinstance(settings, CCFitSettings):
        raise TypeError("settings must be CCFitSettings")
    if isinstance(source_paths, (str, bytes, Path)):
        raise TypeError("source_paths must be a sequence of explicit files or directories")
    if not source_paths:
        raise ValueError("Select at least one ASC file or directory for CC comparison")

    records_by_path: dict[str, Any] = {}
    for source in source_paths:
        if cancel_check is not None:
            cancel_check()
        if isinstance(source, str) and not source.strip():
            raise ValueError("CC source paths must not be empty")
        path = Path(source).expanduser().resolve(strict=True)
        if path.is_dir():
            records = load_spectral_data(
                str(path), cancel_check=cancel_check,
            ).require_complete().records
        elif path.is_file():
            records = (load_spectral_record(str(path)),)
        else:
            raise ValueError(f"CC source must be an ASC file or directory: {path}")
        for record in records:
            if cancel_check is not None:
                cancel_check()
            key = os.path.normcase(str(Path(record.filepath).resolve()))
            records_by_path.setdefault(key, record)

    records = sorted(
        records_by_path.values(),
        key=lambda record: (record.voltage, record.suffix, record.filepath),
    )
    result = compare_cc_models(records, settings, cancel_check=cancel_check)
    if cancel_check is not None:
        cancel_check()
    report_path = (
        save_cc_mechanism_report(result, output_dir, cancel_check=cancel_check)
        if output_dir is not None else None
    )
    return result, report_path


def is_uvvis_file(path: Path) -> bool:
    suffix = path.suffix.lower()
    return suffix in UVVIS_FILE_EXTENSIONS


def load_uvvis_records_from_paths(
    paths: list[Path],
    *,
    cancel_check: CancelCheck | None = None,
) -> tuple[list[Any], dict[str, int], list[str]]:
    from sers_core.uvvis import iter_uvvis_filepaths, load_uvvis_record

    if cancel_check is not None:
        cancel_check()
    records_by_path: dict[str, Any] = {}
    counts: dict[str, int] = {}
    warnings: list[str] = []
    for source in paths:
        if cancel_check is not None:
            cancel_check()
        candidates: list[str] = []
        if source.is_file() and is_uvvis_file(source):
            candidates = [str(source)]
        elif source.is_dir():
            candidates = list(
                iter_uvvis_filepaths(
                    str(source),
                    cancel_check=cancel_check,
                )
            )
        if cancel_check is not None:
            cancel_check()

        loaded_count = 0
        for candidate in candidates:
            if cancel_check is not None:
                cancel_check()
            try:
                record = load_uvvis_record(candidate)
            except CancelledError:
                raise
            except Exception as exc:
                if cancel_check is not None:
                    cancel_check()
                warnings.append(f"{candidate}: {exc}")
                continue
            if cancel_check is not None:
                cancel_check()
            key = str(Path(record.filepath).expanduser().resolve()).casefold()
            if key not in records_by_path:
                loaded_count += 1
            records_by_path[key] = record
        counts[str(source)] = loaded_count

    records = sorted(
        records_by_path.values(),
        key=lambda record: (
            str(record.metadata.get("sample_name", "")).lower(),
            str(record.filepath).lower(),
        ),
    )
    if cancel_check is not None:
        cancel_check()
    return records, counts, warnings


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run staged SERS NIR, opt-in observed potential-response, or isolated UV/Vis analysis."
    )
    parser.add_argument("--base-dir", default=None)
    parser.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT))
    parser.add_argument(
        "--task", choices=("staged", "potential_response"), default="staged",
        help="Select the opt-in direct task; the default keeps the staged NIR path.",
    )
    parser.add_argument(
        "--potential-settings", default=None, metavar="JSON",
        help="Frozen potential-response settings JSON file or inline object.",
    )
    parser.add_argument(
        "--potential-review-output", default=None, metavar="NEWFILE",
        help="Write the source/candidate review to a new JSON file.",
    )
    parser.add_argument(
        "--potential-metadata", default=None, metavar="JSON",
        help="Optional metadata override JSON file or inline object for raw sources.",
    )
    parser.add_argument(
        "--potential-bootstrap", type=int, default=0, metavar="N",
        help="Optional moving-block validation replicates (default: 0; opt in explicitly).",
    )
    parser.add_argument(
        "--potential-bootstrap-block-size", type=int, default=8, metavar="N",
        help="Moving-block bootstrap block size (used only with --potential-bootstrap).",
    )
    parser.add_argument(
        "--potential-bootstrap-seed", type=int, default=None, metavar="N",
        help="Optional deterministic bootstrap seed.",
    )
    parser.add_argument(
        "--potential-bootstrap-model", choices=("R", "S", "RS", "R_W", "RS_W", "E3"),
        default=None, metavar="MODEL",
        help="Model ID to validate; required when fitting multiple models.",
    )
    parser.add_argument(
        "--potential-bootstrap-shared", action="store_true", default=False,
        help="Share native-grid residual blocks across voltages (requires compatible grids).",
    )
    parser.add_argument(
        "--analysis-type",
        choices=("nir", "sers", "uvvis", "uv-vis", "uv/vis"),
        default="nir",
    )
    parser.add_argument("--analysis-plan", default=None)
    parser.add_argument("--write-analysis-plan", default=None)
    parser.add_argument(
        "--extra-search", type=int, default=None, metavar="FACTOR",
        help=(
            "Opt in to re-assessing the plan's regions with FACTOR x starts and "
            "FACTOR x evaluation budget under otherwise identical conditions. "
            "Never modifies the input plan; writes "
            "<write-analysis-plan stem>.extra-search.json."
        ),
    )
    parser.add_argument(
        "--report-output", default=None, metavar="DIRECTORY",
        help="Write a resolved staged-analysis report to a new directory.",
    )
    parser.add_argument(
        "--publication-phase",
        choices=("diagnose", "freeze", "prepare-validation"),
        default=None,
        help="Run publication diagnosis, freeze a protocol, or prepare its validation corpus.",
    )
    parser.add_argument(
        "--publication-output",
        default=None,
        metavar="DIRECTORY",
    )
    parser.add_argument("--protocol-input", default=None, metavar="JSON")
    parser.add_argument("--frozen-protocol", default=None, metavar="JSON")
    parser.add_argument("--discover-only", action="store_true")
    parser.add_argument(
        "--decide", nargs=3, action="append", default=None,
        metavar=("REGION_ID", "FAMILY", "COMPONENT_COUNT"),
        help="Select a fitted model from a saved assessment; repeat per region.",
    )
    parser.add_argument("--decision-reason", default=None, metavar="TEXT")
    parser.add_argument("--decided-by", default=None, metavar="NAME")
    parser.add_argument(
        "--region",
        nargs=2,
        type=float,
        action="append",
        metavar=("START_CM1", "END_CM1"),
        default=[],
    )
    parser.add_argument(
        "--acquisition-profile",
        default="nir-cn-iarpls-v3",
        metavar="ID_OR_JSON",
        help=(
            "Built-in acquisition profile ID (nir-cn-iarpls-v3 [default], "
            "nir-cn-stable-v2, nir-cn-v1) or JSON path."
        ),
    )
    parser.add_argument(
        "--search-range",
        nargs=2,
        type=float,
        metavar=("START_CM1", "END_CM1"),
        default=None,
        help="Keep candidate centers in this interval after full-range discovery; does not crop spectra.",
    )
    parser.add_argument(
        "--fallback-region",
        nargs=2,
        type=float,
        metavar=("START_CM1", "END_CM1"),
        default=None,
    )
    parser.add_argument("--region-width", type=float, default=None)
    parser.add_argument("--roi-step", type=float, default=None)
    parser.add_argument("--minimum-relative-prominence", type=float, default=None)
    parser.add_argument("--minimum-separation-cm1", type=float, default=None)
    parser.add_argument("--minimum-width-cm1", type=float, default=None)
    parser.add_argument("--maximum-width-cm1", type=float, default=None)
    parser.add_argument("--aggregation-tolerance-cm1", type=float, default=None)
    parser.add_argument("--minimum-support-fraction", type=float, default=None)
    parser.add_argument("--minimum-support-records", type=int, default=None)
    parser.add_argument("--smoothing-window-cm1", type=float, default=None)
    parser.add_argument(
        "--baseline-method",
        choices=("iarpls", "arpls", "endpoint"),
        default=None,
    )
    parser.add_argument(
        "--baseline-challengers",
        default=None,
        metavar="METHODS",
        help="Comma-separated subset of iarpls,rolling_ball,snip.",
    )
    parser.add_argument(
        "--speed-profile",
        choices=tuple(NIR_SPEED_PROFILES),
        default="balanced",
    )
    parser.add_argument("--fit-attempts", type=int, default=None)
    parser.add_argument("--fit-maxfev", type=int, default=None)
    parser.add_argument(
        "--voltage-solver",
        choices=("lsmr", "dense-exact"),
        default="dense-exact",
        help=(
            "Voltage-set least-squares solver; dense-exact is the CLI default "
            "and recorded in diagnostics, while lsmr selects the legacy Krylov "
            "solver (default: dense-exact)."
        ),
    )
    parser.add_argument(
        "--covariance-conditioning",
        choices=("raw", "column-scaled"),
        default="column-scaled",
        help=(
            "Covariance conditioning; column-scaled is the CLI default, judges "
            "covariance rank/condition on column-normalized parameters, and is "
            "recorded in the audit; raw selects legacy unscaled conditioning "
            "(default: column-scaled)."
        ),
    )
    parser.add_argument(
        "--noise-model",
        choices=("roi-first-diff-mad", "flank-ar1-profile"),
        default="roi-first-diff-mad",
        help=(
            "Noise and IC model for staged fitting; flank-ar1-profile uses "
            "flank AR(1) noise and profile-QAICc (default: roi-first-diff-mad)."
        ),
    )
    parser.add_argument(
        "--width-parametrization",
        choices=("sigma", "fwhm"),
        default="sigma",
        help=(
            "Width parametrization; fwhm is opt-in, makes the optimizer vary the "
            "true component FWHM within the profile's exact width range, and is "
            "recorded in the audit (default: sigma)."
        ),
    )
    parser.add_argument("--random-seed", type=int, default=None)
    parser.add_argument("--refinement-iterations", type=int, default=None)
    parser.add_argument(
        "--normalization",
        choices=("none", "minmax", "background_match"),
        default="none",
        help="Intensity processing: none preserves native detector counts (default).",
    )
    parser.add_argument("--io-workers", type=int, default=4)
    parser.add_argument(
        "--despike",
        dest="despike_enabled",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Remove isolated spikes before baseline correction (default: on).",
    )
    parser.add_argument("--despike-threshold", type=float, default=8.0)
    parser.add_argument("--despike-max-passes", type=int, default=3)
    parser.add_argument("--despike-max-width-cm1", type=float, default=2.0)
    parser.add_argument(
        "--endpoint-leveling",
        dest="endpoint_leveling_enabled",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Level full-range edge tilt after despiking (default: on).",
    )
    parser.add_argument(
        "--endpoint-leveling-fraction",
        type=float,
        default=0.02,
        help="Fraction of samples at each full-range edge; > 0 and <= 0.25 (default: 0.02).",
    )
    parser.add_argument(
        "--uvvis-wavelength-range",
        nargs=2,
        type=float,
        metavar=("START_NM", "END_NM"),
        default=(300.0, 900.0),
    )
    parser.add_argument(
        "--uvvis-normalize",
        action="store_true",
        help=(
            "Normalize UV/Vis plot traces only; summaries and diagnostics metrics "
            "remain on the raw input scale."
        ),
    )
    parser.add_argument(
        "--plot-scope",
        choices=("dashboard", "core", "extended", "none"),
        default="none",
    )
    parser.add_argument("--save-diagnostics", default=None)
    parser.add_argument("--matplotlib-backend", default=None)
    parser.add_argument(
        "--gui",
        action="store_true",
        help="Launch the active interactive UI (Panel browser console by default).",
    )
    parser.add_argument(
        "--legacy-tk",
        action="store_true",
        help="Use the frozen legacy Tk desktop GUI instead of Panel when launching --gui.",
    )
    parser.add_argument(
        "--debug", action="store_true",
        help="Show a traceback for unexpected runtime failures.",
    )
    return parser


def run_uvvis_from_args(
    args: argparse.Namespace,
    *,
    run_plots: bool = True,
    cancel_check: CancelCheck | None = None,
) -> tuple[UVVisRunResult, UVVisRunConfig]:
    if cancel_check is not None:
        cancel_check()
    ensure_project_on_path()

    from sers_core.uvvis import plot_uvvis_summary, summarize_uvvis_records

    data_root = Path(args.data_root).expanduser().resolve()
    analysis_paths = resolve_analysis_paths(args, data_root)
    wavelength_range = tuple(float(value) for value in args.uvvis_wavelength_range)
    if not all(np.isfinite(value) for value in wavelength_range) or wavelength_range[0] >= wavelength_range[1]:
        raise CLIUsageError("UV/Vis wavelength range must be finite with start < end.")

    load_started = time.perf_counter()
    records, path_counts, load_warnings = load_uvvis_records_from_paths(
        analysis_paths,
        cancel_check=cancel_check,
    )
    if cancel_check is not None:
        cancel_check()
    load_elapsed = time.perf_counter() - load_started

    print(f"PROJECT_DIR: {PROJECT_DIR}")
    print("ANALYSIS_TYPE: UV/Vis")
    print(f"DATA_ROOT: {data_root} | exists: {data_root.exists()}")
    print(
        f"UVVIS_SOURCES: {len(analysis_paths)} | loaded records: {len(records)} "
        f"| load: {load_elapsed:.2f}s"
    )
    for source, count in path_counts.items():
        if cancel_check is not None:
            cancel_check()
        print(f"  - {source}: {count} UV/Vis records")
    for warning in load_warnings:
        if cancel_check is not None:
            cancel_check()
        print(f"UVVIS_LOAD_WARNING: {warning}")

    if not records:
        raise CLIUsageError(
            "No readable UV/Vis ASC/CSV/TSV/TXT files found under selected paths. "
            "Choose a UV/Vis file/folder, or pass --base-dir."
        )

    summaries = summarize_uvvis_records(
        records,
        wavelength_range=wavelength_range,
        cancel_check=cancel_check,
    )
    if cancel_check is not None:
        cancel_check()
    config = UVVisRunConfig(
        source_paths=[str(path) for path in analysis_paths],
        wavelength_range=wavelength_range,
        normalize=bool(args.uvvis_normalize),
        plot_scope=args.plot_scope,
    )
    plot_normalized = config.normalize
    diagnostics = {
        "analysis_type": "uvvis",
        "source_paths": [str(path) for path in analysis_paths],
        "path_counts": path_counts,
        "record_count": len(records),
        "wavelength_range": wavelength_range,
        "normalize": config.normalize,
        "plot_normalized": plot_normalized,
        "normalization_scope": "plot_only" if plot_normalized else "none",
        "summary_metrics_scope": "raw",
        "load_warnings": load_warnings,
        "summaries": [asdict(summary) for summary in summaries],
    }
    result = UVVisRunResult(records=records, summaries=summaries, diagnostics=diagnostics)

    print("UVVIS_SUMMARY:")
    for summary in summaries:
        if cancel_check is not None:
            cancel_check()
        fwhm_text = "n/a" if summary.fwhm is None else f"{summary.fwhm:.2f}"
        print(
            f"  - {summary.sample_name}: peak={summary.peak_wavelength:.2f} nm, "
            f"intensity={summary.peak_absorbance:.5g}, baseline={summary.baseline_absorbance:.5g}, "
            f"area={summary.area:.5g}, fwhm={fwhm_text}, points={summary.point_count}"
        )

    cancellation_open = True

    def check_open_cancellation() -> None:
        if cancellation_open and cancel_check is not None:
            cancel_check()

    if args.save_diagnostics:
        output_path = Path(args.save_diagnostics).expanduser().resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        serialized_diagnostics = json.dumps(
            json_safe(diagnostics),
            ensure_ascii=False,
            indent=2,
        )
        check_open_cancellation()
        output_path.write_text(serialized_diagnostics, encoding="utf-8")
        cancellation_open = False
        print(f"Saved diagnostics: {output_path}")

    if run_plots and args.plot_scope != "none":
        check_open_cancellation()
        plot_uvvis_summary(
            records,
            wavelength_range=wavelength_range,
            normalize=bool(args.uvvis_normalize),
            title="UV/Vis intensity",
        )
        check_open_cancellation()
        import matplotlib.pyplot as plt

        plt.show()
        check_open_cancellation()

    check_open_cancellation()

    return result, config


def _staged_profile_requires_pybaselines(profile) -> bool:
    discovery = profile.discovery
    return (
        discovery.baseline.provider == "pybaselines"
        or discovery.baseline.method == "asls"
        or discovery.challengers.enabled
    )


def _require_staged_profile_provider(profile) -> None:
    if not _staged_profile_requires_pybaselines(profile):
        return
    try:
        provider = importlib.import_module("pybaselines")
    except ModuleNotFoundError as exc:
        raise MissingProviderError("missing_pybaselines") from exc
    if getattr(provider, "__version__", None) != "1.2.1":
        raise MissingProviderError(
            "missing_pybaselines: staged NIR requires pybaselines==1.2.1"
        )


def _staged_candidate_source_paths(
    args: argparse.Namespace,
    data_root: Path,
) -> tuple[str, ...]:
    selected = selected_base_dirs(args)
    if selected:
        return tuple(str(path) for path in selected)
    if args.base_dir:
        return (str(Path(args.base_dir).expanduser().resolve()),)
    return (str(data_root),)


def _staged_selected_regions(draft, requested_regions: Sequence[Sequence[float]]):
    from sers_core.config import build_analysis_plan_draft
    from sers_core.types import SelectedRegion, canonical_sha256

    if draft.candidates is None:
        raise CLIUsageError(
            "Region selection requires discovered candidate evidence."
        )
    if requested_regions:
        selected = []
        for index, values in enumerate(requested_regions, start=1):
            low, high = float(values[0]), float(values[1])
            if not np.isfinite(low) or not np.isfinite(high) or low >= high:
                raise CLIUsageError(
                    f"--region #{index} must be a finite increasing pair."
                )
            candidate_ids = tuple(
                candidate.candidate_id
                for candidate in draft.candidates.candidates
                if low <= candidate.center_cm1 <= high
            )
            region_id = "region-" + canonical_sha256(
                {
                    "bounds_cm1": (low, high),
                    "candidate_ids": candidate_ids,
                    "selection_origin": "cli_plan",
                }
            )[:12]
            selected.append(
                SelectedRegion(
                    region_id=region_id,
                    bounds_cm1=(low, high),
                    candidate_ids=candidate_ids,
                    selection_origin="cli_plan",
                    rationale=f"Explicit CLI region #{index}.",
                )
            )
        selected_regions = tuple(selected)
        suggested_regions = draft.suggested_regions
    else:
        selected_regions = tuple(draft.suggested_regions)
        suggested_regions = ()
    if not selected_regions:
        return None
    return build_analysis_plan_draft(
        lifecycle="regions_selected",
        acquisition_profile=draft.acquisition_profile,
        candidates=draft.candidates,
        suggested_regions=suggested_regions,
        selected_regions=selected_regions,
        preprocessing_provenance=draft.preprocessing_provenance,
    )


def _staged_outcome_exit_code(
    result,
    analysis_plan,
    *,
    discover_only: bool,
) -> int:
    if result is None:
        return (
            3
            if getattr(analysis_plan, "lifecycle", None)
            == "needs_baseline_review"
            else 0
        )
    if result.draft is None:
        return 0
    draft = result.draft
    if discover_only and draft.lifecycle == "discovered":
        return 0
    if draft.lifecycle in {"needs_baseline_review", "awaiting_decisions"}:
        return 3
    if draft.lifecycle == "assessed":
        return 3
    if draft.lifecycle == "discovered":
        return 4
    return 3


def _preflight_decision_mode(args: argparse.Namespace) -> None:
    supplied = any(
        getattr(args, name, None) is not None
        for name in ("decide", "decision_reason", "decided_by")
    )
    if supplied and (
        getattr(args, "gui", False)
        or normalize_analysis_type(getattr(args, "analysis_type", "nir")) == "uvvis"
        or getattr(args, "publication_phase", None) is not None
    ):
        raise CLIUsageError("Decision options require the staged NIR/SERS CLI.")


def _apply_staged_decisions(
    args: argparse.Namespace, plan: ResolvedAnalysisPlan | AnalysisPlanDraft | None,
) -> ResolvedAnalysisPlan | AnalysisPlanDraft | None:
    from sers_core.config import (
        build_analysis_plan_draft, build_decision_reason, validate_analysis_plan_draft,
    )
    from sers_core.types import FinalRegionDecision, ModelChoice

    _preflight_decision_mode(args)
    requests: list[list[str]] | None = getattr(args, "decide", None)
    reason: str | None = getattr(args, "decision_reason", None)
    decided_by: str | None = getattr(args, "decided_by", None)
    if requests is None:
        if reason is not None or decided_by is not None:
            raise CLIUsageError("--decision-reason and --decided-by require --decide.")
        return plan
    for name, value in (("--decision-reason", reason), ("--decided-by", decided_by)):
        if value is not None and not value.strip():
            raise CLIUsageError(f"{name} must be nonblank when supplied.")
    geometry = (
        "region", "search_range", "fallback_region", "region_width", "roi_step",
        "minimum_relative_prominence", "minimum_separation_cm1",
        "minimum_width_cm1", "maximum_width_cm1",
        "aggregation_tolerance_cm1", "minimum_support_fraction",
        "minimum_support_records", "smoothing_window_cm1",
    )
    if getattr(args, "discover_only", False) or any(
        getattr(args, name, None) not in (None, []) for name in geometry
    ):
        raise CLIUsageError("--decide cannot change discovery or region geometry.")
    if not isinstance(plan, AnalysisPlanDraft) or plan.lifecycle not in {
        "assessed", "awaiting_decisions",
    }:
        raise CLIUsageError("--decide requires an authenticated assessed or awaiting-decisions draft.")
    validate_analysis_plan_draft(plan)
    recommendations = {item.region_id: item for item in plan.recommendations}
    decisions = {item.region_id: item for item in plan.partial_decisions}
    seen: set[str] = set()
    reason_consumed = False
    changed = False
    for request in requests:
        if len(request) != 3:
            raise CLIUsageError("--decide requires REGION_ID FAMILY COMPONENT_COUNT.")
        region_id, family, count_text = request
        if region_id in seen:
            raise CLIUsageError(f"Duplicate decision region: {region_id}")
        seen.add(region_id)
        recommendation = recommendations.get(region_id)
        if recommendation is None:
            raise CLIUsageError(f"Unknown assessed region: {region_id}")
        try:
            choice = ModelChoice(family, int(count_text))
        except (TypeError, ValueError) as exc:
            raise CLIUsageError(f"Invalid model choice for {region_id}: {exc}") from exc
        assessment = next(
            (item for item in recommendation.assessments if item.choice == choice), None,
        )
        if (
            recommendation.assessment_operation != "ready"
            or recommendation.assessment_input_sha256 is None
            or assessment is None
            or assessment.fit_status != "fit_success"
        ):
            raise CLIUsageError(
                "유한한 피팅 해가 없습니다. 영역을 다시 지정하세요: "
                f"{region_id} {family} {count_text}"
            )
        existing = decisions.get(region_id)
        if existing is not None:
            if existing.choice != choice:
                raise CLIUsageError(f"A different partial decision already exists for {region_id}.")
            if decided_by is not None and existing.decided_by != decided_by:
                raise CLIUsageError(f"Conflicting --decided-by for {region_id}.")
            if reason is not None:
                if existing.origin != "analyst_override" or existing.override_reason != reason:
                    raise CLIUsageError(f"Conflicting --decision-reason for {region_id}.")
                reason_consumed = True
            continue
        accept = (
            recommendation.status == "recommended"
            and recommendation.recommendation == choice
        )
        if accept:
            origin = "analyst_accept"
            decision_reason = build_decision_reason(
                recommendation, f"{family}_{choice.component_count}", origin,
            )
        else:
            if reason is None:
                raise CLIUsageError(f"Override for {region_id} requires --decision-reason.")
            origin = "analyst_override"
            decision_reason = reason
            reason_consumed = True
        decisions[region_id] = FinalRegionDecision(
            region_id=region_id, choice=choice, origin=origin,
            override_reason=decision_reason, decided_by=decided_by, decided_at=None,
        )
        changed = True
    if reason is not None and not reason_consumed:
        raise CLIUsageError("--decision-reason was not consumed by an analyst override.")
    if not changed:
        return plan
    ordered = tuple(decisions[item.region_id] for item in plan.selected_regions if item.region_id in decisions)
    return build_analysis_plan_draft(
        lifecycle="assessed" if len(ordered) == len(plan.selected_regions) else "awaiting_decisions",
        acquisition_profile=plan.acquisition_profile, candidates=plan.candidates,
        suggested_regions=plan.suggested_regions, selected_regions=plan.selected_regions,
        recommendations=plan.recommendations, partial_decisions=ordered,
        preprocessing_provenance=plan.preprocessing_provenance,
    )


def _preflight_extra_search(args: argparse.Namespace) -> Path | None:
    factor = getattr(args, "extra_search", None)
    if factor is None:
        return None
    if factor < 2:
        raise CLIUsageError("--extra-search FACTOR must be at least 2.")
    if not getattr(args, "analysis_plan", None):
        raise CLIUsageError("--extra-search requires --analysis-plan.")
    if not getattr(args, "write_analysis_plan", None):
        raise CLIUsageError("--extra-search requires --write-analysis-plan.")
    prior_path = Path(args.analysis_plan).expanduser().resolve()
    output_path = Path(args.write_analysis_plan).expanduser().resolve()
    if prior_path == output_path:
        raise CLIUsageError(
            "--extra-search requires --write-analysis-plan distinct from --analysis-plan."
        )
    for name in ("decide", "region", "region_width", "fit_attempts", "fit_maxfev"):
        if getattr(args, name, None) not in (None, []):
            raise CLIUsageError(
                f"--extra-search cannot be combined with --{name.replace('_', '-')}."
            )
    if (
        getattr(args, "gui", False)
        or normalize_analysis_type(getattr(args, "analysis_type", "nir")) != "nir"
        or _is_potential_response_task(args)
        or getattr(args, "publication_phase", None) is not None
        or getattr(args, "discover_only", False)
    ):
        raise CLIUsageError("--extra-search requires the staged NIR/SERS CLI assessment.")
    sidecar_path = output_path.with_suffix(".extra-search.json")
    if sidecar_path.exists():
        raise CLIUsageError(f"--extra-search sidecar already exists: {sidecar_path}")
    return sidecar_path


def _preflight_staged_targets(args: argparse.Namespace) -> None:
    paths = [
        Path(value).expanduser().resolve()
        for name in ("write_analysis_plan", "save_diagnostics", "report_output")
        if (value := getattr(args, name, None))
    ]
    sidecar_path = _preflight_extra_search(args)
    if sidecar_path is not None:
        paths.append(sidecar_path)
    keys = [os.path.normcase(str(path)) for path in paths]
    if len(keys) != len(set(keys)):
        raise CLIUsageError("Analysis plan, diagnostics and report targets must be distinct paths.")
    for path in paths:
        if path.exists():
            raise CLIUsageError(f"Output target already exists; choose a new path: {path}")
        if any(other != path and other in path.parents for other in paths):
            raise CLIUsageError("Output targets must not contain one another.")
        if any(parent.exists() and not parent.is_dir() for parent in path.parents):
            raise CLIUsageError(f"Output target parent is not a directory: {path}")


def _serialize_staged_outputs(
    args: argparse.Namespace,
    outcome: CLIOutcome,
    *,
    cancel_check: CancelCheck | None,
) -> None:
    from sers_core.scenarios import analysis_plan_to_dict

    serialized: list[tuple[Path, str]] = []
    if args.write_analysis_plan:
        if outcome.analysis_plan is None:
            raise CLIUsageError(
                "--write-analysis-plan requested but no analysis plan was produced."
            )
        path = Path(args.write_analysis_plan).expanduser().resolve()
        text = json.dumps(
            analysis_plan_to_dict(outcome.analysis_plan),
            ensure_ascii=False,
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
        serialized.append((path, text))
    if args.save_diagnostics:
        diagnostics = (
            {}
            if outcome.result is None
            else dict(getattr(outcome.result, "diagnostics", {}))
        )
        payload = {
            "analysis_type": "nir",
            "exit_code": outcome.exit_code,
            "run_spec": (
                None
                if outcome.run_spec is None
                else json_safe(asdict(outcome.run_spec))
            ),
            "analysis_plan_sha256": getattr(
                outcome.analysis_plan,
                "content_sha256",
                None,
            ),
            "diagnostics": json_safe(diagnostics),
        }
        text = json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
        serialized.append(
            (Path(args.save_diagnostics).expanduser().resolve(), text)
        )
    if not serialized:
        return
    target_keys = [os.path.normcase(str(path)) for path, _ in serialized]
    if len(target_keys) != len(set(target_keys)):
        raise CLIUsageError(
            "Analysis plan and diagnostics targets must be distinct paths."
        )
    if cancel_check is not None:
        cancel_check()

    temporary_paths: dict[Path, Path] = {}
    backup_paths: dict[Path, Path] = {}
    originally_existed: set[Path] = set()
    published: list[Path] = []
    try:
        for index, (path, text) in enumerate(serialized):
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_name(f".{path.name}.staged.tmp")
            backup = path.with_name(f".{path.name}.staged.{index}.bak")
            temporary.write_text(text, encoding="utf-8")
            temporary_paths[path] = temporary
            backup_paths[path] = backup
        for path, _ in serialized:
            if path.exists():
                originally_existed.add(path)
                shutil.copy2(path, backup_paths[path])
        for path, _ in serialized:
            temporary_paths[path].replace(path)
            published.append(path)
    except BaseException:
        rollback_error: OSError | None = None
        for path in reversed(published):
            try:
                if path in originally_existed:
                    backup_paths[path].replace(path)
                else:
                    path.unlink(missing_ok=True)
            except OSError as exc:
                rollback_error = rollback_error or exc
        for artifact in (*temporary_paths.values(), *backup_paths.values()):
            try:
                artifact.unlink(missing_ok=True)
            except OSError:
                pass
        if rollback_error is not None:
            raise RuntimeError(
                "Analysis publication failed and rollback was incomplete."
            ) from rollback_error
        raise
    for artifact in (*temporary_paths.values(), *backup_paths.values()):
        artifact.unlink(missing_ok=True)


def _print_staged_summary(args: argparse.Namespace, outcome: CLIOutcome) -> None:
    from sers_core.candidate_discovery import decode_baseline_execution

    plan = outcome.analysis_plan
    result = outcome.result
    diagnostics = getattr(result, "diagnostics", {})
    lifecycle = getattr(plan, "lifecycle", "unavailable")
    sources = tuple(getattr(outcome.run_spec, "source_paths", ()))
    regions = tuple(getattr(plan, "selected_regions", ()))
    recommendations = {item.region_id: item for item in getattr(plan, "recommendations", ())}
    decisions = {
        item.region_id: item
        for item in getattr(plan, "final_decisions", getattr(plan, "partial_decisions", ()))
    }
    paths = {
        name: str(Path(value).expanduser().resolve()) if value else None
        for name, value in (
            ("plan_path", getattr(args, "write_analysis_plan", None)),
            ("diagnostics_path", getattr(args, "save_diagnostics", None)),
            ("report_path", getattr(args, "report_output", None)),
        )
    }
    shown = regions[:8] if paths["plan_path"] else regions
    candidates = getattr(plan, "candidates", None)
    warnings = tuple(
        value for value in getattr(candidates, "warnings", ())
        if not value.startswith("baseline_execution:")
    )

    def emit(prefix: str, **fields: object) -> None:
        print(prefix + ": " + json.dumps(fields, ensure_ascii=False, sort_keys=True, allow_nan=False))

    def warning_text(codes: Sequence[str]) -> str:
        from sers_core.rejection_catalog import REJECTION_CATALOG

        supplemental = {
            "aicc_near_tie": "AICc 근소 차이",
            "bic_disagreement": "BIC 판정 불일치",
            "baseline_sensitive": "배경 보정 민감",
            "near_crossing": "성분 교차 근접",
            "chi_square_lack_of_fit": "χ² 적합도 경고",
            "unresolved_residual_peak": "미해결 잔차 피크",
            "residual_flags": "잔차 경고",
            "covariance_unavailable": "불확도 없음",
            "budget_limited_best_finite": "최적화 예산 제한의 최선 유한 해",
        }
        labels = []
        for code in codes:
            entry = REJECTION_CATALOG.get(code)
            labels.append(
                entry.label_ko
                if entry is not None
                else supplemental.get(code, f"알 수 없는 경고 ({code})")
            )
        return "; ".join(labels) if labels else "경고 없음"

    emit(
        "STAGED_SUMMARY", lifecycle=lifecycle, exit_code=outcome.exit_code,
        source_count=len(sources),
        record_count=diagnostics.get("record_count", len(getattr(result, "raw_records", ()))),
        region_count=len(regions), shown_regions=len(shown), total_regions=len(regions),
        omitted_regions=len(regions) - len(shown),
        shown_warnings=min(3, len(warnings)), total_warnings=len(warnings),
        omitted_warnings=max(0, len(warnings) - 3),
        **{f"warning_{index + 1}": value for index, value in enumerate(warnings[:3])},
        **paths,
    )
    for region in shown:
        recommendation = recommendations.get(region.region_id)
        decision = decisions.get(region.region_id)
        choice = getattr(decision, "choice", None)
        emit(
            "STAGED_REGION", row_kind="region", region_id=region.region_id,
            status=getattr(recommendation, "status", lifecycle),
            selected_family=getattr(choice, "family", None),
            selected_component_count=getattr(choice, "component_count", None),
        )
        for assessment in getattr(recommendation, "assessments", ()):
            if assessment.fit_status == "fit_success":
                recommendation_codes = (
                    tuple(getattr(recommendation, "warning_codes", ()))
                    if assessment.choice == getattr(recommendation, "recommendation", None)
                    else ()
                )
                warning_codes = tuple(
                    dict.fromkeys(
                        tuple(getattr(assessment, "warning_codes", ()))
                        + recommendation_codes
                    )
                )
                emit(
                    "STAGED_REGION",
                    row_kind="fitted_choice",
                    region_id=region.region_id,
                    family=assessment.choice.family,
                    component_count=assessment.choice.component_count,
                    fit_status=assessment.fit_status,
                    aicc=assessment.aicc,
                    warning_codes=",".join(warning_codes),
                    warning_text=warning_text(warning_codes),
                )
    profile = getattr(plan, "acquisition_profile", None)
    if profile is not None:
        evidence = decode_baseline_execution(candidates, profile)
        for method in evidence.methods:
            emit(
                "STAGED_BASELINE", role=method.role, method=method.method, state=method.state,
                requested_count=method.requested_count, completed_count=method.completed_count,
                usable_count=method.usable_count, failure_count=method.failure_count,
            )
        if not evidence.challengers:
            emit(
                "STAGED_BASELINE", role="challenger", method=None,
                state=evidence.challenger_state,
                requested_count=0, completed_count=0, usable_count=0, failure_count=0,
            )

    if lifecycle == "awaiting_decisions":
        from sers_core.pipeline import auto_confirm_blocking_codes

        for region in regions:
            recommendation = recommendations.get(region.region_id)
            if recommendation is None:
                continue
            blocking_codes = auto_confirm_blocking_codes(recommendation)
            if not blocking_codes:
                continue
            choice = recommendation.recommendation
            print(
                "STAGED_AUTO_CONFIRM_BLOCKED: "
                + json.dumps(
                    {
                        "region_id": region.region_id,
                        "recommended_family": getattr(choice, "family", None),
                        "recommended_component_count": getattr(
                            choice, "component_count", None
                        ),
                        "blocking_codes": list(blocking_codes),
                    },
                    ensure_ascii=True,
                    separators=(",", ":"),
                )
            )

    def next_action(
        action: str,
        reason: str,
        region_id: str | None = None,
        argv: Sequence[str] | None = None,
        *,
        reason_code: str | None = None,
    ) -> None:
        fields = dict(
            action=action,
            region_id=region_id,
            plan_path=paths["plan_path"],
            reason=reason,
            runnable=argv is not None,
        )
        if reason_code is not None:
            fields["reason_code"] = reason_code
        if argv is not None:
            fields["command"] = "& " + " ".join(
                "'" + str(value).replace("'", "''") + "'" for value in argv
            )
        emit("STAGED_NEXT_ACTION", **fields)

    invalidation = diagnostics.get("assessment_invalidation_reason")
    empty_reason = diagnostics.get("region_suggestion_empty_reason")
    if lifecycle == "resolved":
        next_action("inspect_artifacts", "최종 분석이 완료되었습니다.")
    elif invalidation:
        next_action(
            "refresh_assessment",
            "평가 입력이 변경되었습니다. 현재 영역을 다시 평가하세요.",
            reason_code=str(invalidation),
        )
    elif empty_reason:
        next_action("review_range", "후보 검색 범위를 확인하세요.", reason_code=str(empty_reason))
    elif lifecycle in {"assessed", "awaiting_decisions"}:
        for region in shown:
            recommendation = recommendations.get(region.region_id)
            if recommendation is None or region.region_id in decisions:
                continue
            if recommendation.status == "fit_failed":
                next_action(
                    "reselect_region",
                    "유한한 피팅 해가 없습니다. 영역을 다시 지정하세요.",
                    region.region_id,
                    reason_code="no_finite_solution",
                )
                continue
            if paths["plan_path"] is None:
                next_action(
                    "persist_assessment",
                    "평가 결과를 유지하려면 새 --write-analysis-plan 경로로 다시 실행하세요.",
                    region.region_id,
                )
                continue
            argv = None
            choice = recommendation.recommendation
            reason = "피팅된 모델을 선택하세요. 권장 모델 외 선택에는 --decision-reason이 필요합니다."
            if recommendation.status == "review_required_no_finite_aicc":
                reason = "유한한 AICc가 없습니다. 피팅된 모델을 검토한 뒤 --decision-reason과 함께 선택하세요."
            if (
                recommendation.status == "recommended"
                and choice is not None
                and len(sources) == 1
            ):
                output = Path(paths["plan_path"])
                output = output.with_name(output.stem + ".decided.json")
                if not output.exists():
                    argv = [
                        sys.executable,
                        str(Path(__file__).resolve()),
                        "--base-dir",
                        sources[0],
                        "--analysis-plan",
                        paths["plan_path"],
                        "--decide",
                        region.region_id,
                        choice.family,
                        str(choice.component_count),
                        "--write-analysis-plan",
                        str(output),
                        "--plot-scope",
                        "none",
                    ]
                    reason = "권장 모델을 수락합니다."
            next_action("decide", reason, region.region_id, argv)
    elif lifecycle == "regions_selected":
        argv = None
        if paths["plan_path"] and len(sources) == 1:
            output = Path(paths["plan_path"])
            output = output.with_name(output.stem + ".assessed.json")
            if not output.exists():
                argv = [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--base-dir",
                    sources[0],
                    "--analysis-plan",
                    paths["plan_path"],
                    "--write-analysis-plan",
                    str(output),
                    "--plot-scope",
                    "none",
                ]
        next_action("run_assessment", "선택한 영역을 평가하세요.", argv=argv)
    elif lifecycle == "discovered":
        next_action("review_range", "발견된 후보를 검토하고 영역을 지정하세요.")
    else:
        next_action("review_checkpoint", f"현재 {lifecycle} 점검 지점을 검토하세요.")


def _complete_staged_outcome(
    args: argparse.Namespace,
    *,
    result: Any,
    config: Any,
    run_spec: Any,
    analysis_plan: Any,
    discover_only: bool,
    cancel_check: CancelCheck | None,
) -> CLIOutcome:
    outcome = CLIOutcome(
        exit_code=_staged_outcome_exit_code(
            result,
            analysis_plan,
            discover_only=discover_only,
        ),
        result=result,
        config=config,
        run_spec=run_spec,
        analysis_plan=analysis_plan,
    )
    destination = getattr(args, "report_output", None)
    report_error = None
    if destination and (
        result is None
        or getattr(result, "plan", None) is None
        or getattr(result, "draft", None) is not None
    ):
        report_error = "--report-output requires a resolved final result."

    _preflight_staged_targets(args)
    _serialize_staged_outputs(args, outcome, cancel_check=cancel_check)
    if report_error is not None:
        raise CLIUsageError(report_error)
    if destination:
        from sers_core.reporting import write_report_manifest

        write_report_manifest(result, destination)
        print(f"RESOLVED_REPORT: {Path(destination) / 'summary_manifest.json'}")
    _print_staged_summary(args, outcome)
    return outcome



def _is_potential_response_task(args: argparse.Namespace) -> bool:
    return getattr(args, "task", "staged") == "potential_response"


def _preflight_potential_response_task(args: argparse.Namespace) -> None:
    """Reject staged/publication controls before any potential source is read."""
    if normalize_analysis_type(getattr(args, "analysis_type", "nir")) != "nir":
        raise CLIUsageError(
            "--task potential_response requires NIR/SERS modality; choose ordinary "
            "--analysis-type uvvis without this task."
        )
    conflicts: list[str] = []
    for name in (
        "analysis_plan", "write_analysis_plan", "save_diagnostics", "decide",
        "extra_search",
        "decision_reason", "decided_by", "publication_phase", "publication_output",
        "protocol_input", "frozen_protocol",
    ):
        value = getattr(args, name, None)
        if value not in (None, [], ""):
            conflicts.append(f"--{name.replace('_', '-')}")
    for name, default in (
        ("acquisition_profile", "nir-cn-iarpls-v3"),
        ("speed_profile", "balanced"),
        ("normalization", "none"),
        ("noise_model", "roi-first-diff-mad"),
        ("io_workers", 4),
        ("despike_enabled", True),
        ("endpoint_leveling_enabled", True),
        ("endpoint_leveling_fraction", 0.02),
        ("despike_threshold", 8.0),
        ("despike_max_passes", 3),
        ("despike_max_width_cm1", 2.0),
        ("plot_scope", "none"),
        ("uvvis_wavelength_range", (300.0, 900.0)),
        ("uvvis_normalize", False),
    ):
        value = getattr(args, name, default)
        if value is not None and value != default:
            conflicts.append(f"--{name.replace('_', '-')}")
    for name in (
        "region", "search_range", "fallback_region", "region_width", "roi_step",
        "minimum_separation_cm1", "minimum_width_cm1", "maximum_width_cm1",
        "aggregation_tolerance_cm1", "minimum_support_fraction",
        "minimum_support_records", "smoothing_window_cm1", "baseline_method",
        "baseline_challengers", "fit_attempts", "fit_maxfev", "random_seed",
        "refinement_iterations",
    ):
        value = getattr(args, name, None)
        if value not in (None, []):
            conflicts.append(f"--{name.replace('_', '-')}")
    if conflicts:
        raise CLIUsageError(
            "--task potential_response cannot be combined with staged/publication "
            "options: " + ", ".join(sorted(set(conflicts)))
        )
    bootstrap = getattr(args, "potential_bootstrap", 0)
    block_size = getattr(args, "potential_bootstrap_block_size", 8)
    if type(bootstrap) is not int or bootstrap < 0:
        raise CLIUsageError("--potential-bootstrap must be a non-negative integer.")
    if type(block_size) is not int or block_size < 1:
        raise CLIUsageError("--potential-bootstrap-block-size must be a positive integer.")
    if bootstrap == 0 and any((
        block_size != 8,
        getattr(args, "potential_bootstrap_seed", None) is not None,
        getattr(args, "potential_bootstrap_model", None) is not None,
        bool(getattr(args, "potential_bootstrap_shared", False)),
    )):
        raise CLIUsageError("Bootstrap options require --potential-bootstrap N with N > 0.")

def _preflight_potential_response_targets(args: argparse.Namespace) -> None:
    targets = []
    for name in ("potential_review_output", "report_output"):
        value = getattr(args, name, None)
        if value:
            targets.append((name, Path(value).expanduser().resolve()))
    paths = [path for _name, path in targets]
    keys = [os.path.normcase(str(path)) for path in paths]
    if len(keys) != len(set(keys)):
        raise CLIUsageError("Potential-response review and report targets must be distinct paths.")
    for _name, path in targets:
        if path.exists():
            raise CLIUsageError(f"Output target already exists; choose a new path: {path}")
        if any(parent.exists() and not parent.is_dir() for parent in path.parents):
            raise CLIUsageError(f"Output target parent is not a directory: {path}")
    for first in paths:
        for second in paths:
            if first != second and (first in second.parents or second in first.parents):
                raise CLIUsageError("Potential-response output targets must not contain one another.")


def _potential_settings_window(payload: Mapping[str, object] | None) -> tuple[float, float]:
    if not payload or "window_cm1" not in payload:
        return (1700.0, 2400.0)
    value = payload["window_cm1"]
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise CLIUsageError("potential settings window_cm1 must contain two numbers")
    try:
        low, high = float(value[0]), float(value[1])
    except (TypeError, ValueError) as exc:
        raise CLIUsageError("potential settings window_cm1 must contain two finite numbers") from exc
    if not np.isfinite(low) or not np.isfinite(high) or low >= high:
        raise CLIUsageError("potential settings window_cm1 must be a finite increasing pair")
    return low, high


def _print_potential_response_summary(summary: Mapping[str, object]) -> None:
    # Keep one machine-readable, finite scalar line for shell callers.  The
    # shared helper has already rejected non-finite values and nested arrays.
    print("POTENTIAL_RESPONSE_SUMMARY: " + json.dumps(
        dict(summary), ensure_ascii=False, sort_keys=True, allow_nan=False,
    ))


def run_potential_response_from_args(
    args: argparse.Namespace,
    *,
    progress_callback: Callable[[str, int, int], None] | None = None,
    cancel_check: CancelCheck | None = None,
) -> CLIOutcome:
    """Run or review the direct potential-response task without staged fitting."""
    del progress_callback  # The solver currently exposes cancellation, not progress.
    _preflight_potential_response_task(args)
    _preflight_potential_response_targets(args)
    if (getattr(args, "discover_only", False) or not getattr(args, "potential_settings", None)) and getattr(args, "report_output", None):
        raise CLIUsageError("--report-output requires --potential-settings and a completed potential-response run.")
    if getattr(args, "potential_bootstrap", 0) > 0 and not getattr(args, "potential_settings", None):
        raise CLIUsageError("--potential-bootstrap requires --potential-settings and a completed potential-response run.")
    if getattr(args, "discover_only", False) and getattr(args, "potential_bootstrap", 0) > 0:
        raise CLIUsageError("--potential-bootstrap cannot be combined with --discover-only review mode.")
    ensure_project_on_path()
    from sers_core.potential_response_workflow import (
        attach_potential_response_ancillary_bindings,
        load_potential_response_metadata_with_provenance,
        load_potential_response_settings_with_provenance,
        potential_response_exit_code,
        potential_response_summary,
        review_potential_response_records,
        run_reviewed_potential_response,
        validate_potential_response_result,
        validate_potential_response_settings,
        verify_potential_response_ancillary_bindings,
        verify_potential_response_source_current,
        write_potential_response_review,
    )
    _cancel = cancel_check
    if _cancel is not None:
        _cancel()
    settings_payload: Mapping[str, object] | None = None
    settings = None
    settings_binding = None
    if getattr(args, "potential_settings", None):
        # Parse settings before source admission so the fitting window is
        # frozen before review and all fields use the closed core schema.
        try:
            settings, settings_binding = load_potential_response_settings_with_provenance(
                args.potential_settings
            )
        except (TypeError, ValueError, OSError) as exc:
            raise CLIUsageError(f"Invalid potential-response settings: {exc}") from exc
        settings_payload = settings.to_dict()
        if getattr(args, "potential_bootstrap", 0) > 0:
            bootstrap_model = getattr(args, "potential_bootstrap_model", None)
            if bootstrap_model is None and len(settings.models) > 1:
                raise CLIUsageError("--potential-bootstrap-model is required when fitting multiple models.")
            if bootstrap_model is not None and bootstrap_model not in settings.models:
                raise CLIUsageError("--potential-bootstrap-model must be among the selected fit models.")
    try:
        metadata, metadata_binding = load_potential_response_metadata_with_provenance(
            getattr(args, "potential_metadata", None)
        )
    except (TypeError, ValueError, OSError) as exc:
        raise CLIUsageError(f"Invalid potential-response metadata: {exc}") from exc
    ancillary_bindings = tuple(
        binding for binding in (settings_binding, metadata_binding) if binding is not None
    )
    verify_potential_response_ancillary_bindings(
        ancillary_bindings, cancel_check=_cancel
    )
    source_value = getattr(args, "base_dir", None)
    if not source_value or not str(source_value).strip():
        raise CLIUsageError("--task potential_response requires --base-dir SOURCE.")
    try:
        source = Path(str(source_value).strip()).expanduser().resolve(strict=True)
    except (OSError, ValueError) as exc:
        raise CLIUsageError(f"Invalid potential-response source: {exc}") from exc
    if source.is_file() and source.suffix.lower() != ".asc":
        raise CLIUsageError("Potential-response source must be an ASC file or directory.")
    from sers_core.potential_response_inputs import (
        PotentialResponseInputError,
        load_potential_response_records,
    )
    from sers_core.io import InputAdmissionError

    try:
        records = load_potential_response_records(str(source), metadata, cancel_check=_cancel)
    except (InputAdmissionError, OSError, TypeError, ValueError) as exc:
        raise CLIUsageError(f"Invalid potential-response input: {exc}") from exc
    window = settings.window_cm1 if settings is not None else _potential_settings_window(settings_payload)
    try:
        review = review_potential_response_records(records, window_cm1=window, cancel_check=_cancel)
    except PotentialResponseInputError as exc:
        raise CLIUsageError(f"Invalid potential-response input: {exc}") from exc
    verify_potential_response_ancillary_bindings(
        ancillary_bindings, cancel_check=_cancel
    )
    review = attach_potential_response_ancillary_bindings(review, ancillary_bindings)
    review_only = bool(getattr(args, "discover_only", False)) or settings is None
    review_path = None
    if getattr(args, "potential_review_output", None):
        review_path = write_potential_response_review(
            review, args.potential_review_output, cancel_check=_cancel,
        )
        print(f"POTENTIAL_RESPONSE_REVIEW: {review_path}")
    if review_only:
        summary = potential_response_summary(
            status="reviewed", review=review, review_path=review_path,
        )
        _print_potential_response_summary(summary)
        return CLIOutcome(0, review, None, None, None)

    try:
        validate_potential_response_settings(settings, review)
    except (TypeError, ValueError) as exc:
        raise CLIUsageError(f"Invalid potential-response settings: {exc}") from exc
    verify_potential_response_ancillary_bindings(
        ancillary_bindings, cancel_check=_cancel
    )
    result = run_reviewed_potential_response(
        records, settings, review, cancel_check=_cancel,
    )
    bootstrap = getattr(args, "potential_bootstrap", 0)
    if bootstrap > 0:
        result = validate_potential_response_result(
            result, settings, n_replicates=bootstrap,
            block_size=getattr(args, "potential_bootstrap_block_size", 8),
            seed=getattr(args, "potential_bootstrap_seed", None),
            shared_across_voltages=bool(getattr(args, "potential_bootstrap_shared", False)),
            model_id=getattr(args, "potential_bootstrap_model", None),
            cancel_check=_cancel,
        )
    payload = result.to_payload()
    status = str(payload.get("status", "failed"))
    exit_code = potential_response_exit_code(status)
    if exit_code == 130:
        raise CancelledError("Potential-response run cancelled.")
    report_path = None
    destination = getattr(args, "report_output", None)
    if destination:
        verify_potential_response_source_current(review, cancel_check=_cancel)
        if exit_code == 1:
            raise CLIUsageError("--report-output requires at least one successful potential-response group.")
        from sers_core.potential_response_reporting import save_potential_response_report

        report_path = save_potential_response_report(
            result, destination, cancel_check=_cancel,
        )
        print(f"POTENTIAL_RESPONSE_REPORT: {report_path}")
    summary = potential_response_summary(
        status=status, review=review, result=result,
        review_path=review_path, report_path=report_path,
    )
    _print_potential_response_summary(summary)
    return CLIOutcome(exit_code, result, None, None, None)

def run_from_args(
    args: argparse.Namespace,
    *,
    run_plots: bool = True,
    progress_callback: Callable[[str, int, int], None] | None = None,
    cancel_check: CancelCheck | None = None,
) -> CLIOutcome:
    if cancel_check is not None:
        cancel_check()
    if _is_potential_response_task(args):
        return run_potential_response_from_args(
            args, progress_callback=progress_callback, cancel_check=cancel_check,
        )
    _preflight_decision_mode(args)
    if getattr(args, "decision_reason", None) is not None or getattr(args, "decided_by", None) is not None:
        if getattr(args, "decide", None) is None:
            raise CLIUsageError("--decision-reason and --decided-by require --decide.")
    _preflight_staged_targets(args)
    ensure_project_on_path()
    if getattr(args, "publication_phase", None) == "prepare-validation":
        if normalize_analysis_type(getattr(args, "analysis_type", "nir")) != "nir":
            raise CLIUsageError(
                "--publication-phase prepare-validation requires NIR analysis."
            )
        if not getattr(args, "publication_output", None):
            raise CLIUsageError(
                "--publication-phase prepare-validation requires "
                "--publication-output DIRECTORY."
            )
        if not getattr(args, "frozen_protocol", None):
            raise CLIUsageError(
                "--publication-phase prepare-validation requires "
                "--frozen-protocol JSON."
            )
        from sers_core.nir_publication_corpus import (
            PublicationCorpusError,
            prepare_validation_corpus,
        )

        try:
            result = prepare_validation_corpus(
                Path(args.publication_output),
                Path(args.frozen_protocol),
            )
        except PublicationCorpusError as exc:
            raise CLIUsageError(str(exc)) from exc
        print(f"VALIDATION_CORPUS: {result.output_path}")
        return CLIOutcome(0, result, None, None, None)
    if getattr(args, "publication_phase", None) == "freeze":
        if normalize_analysis_type(getattr(args, "analysis_type", "nir")) != "nir":
            raise CLIUsageError("--publication-phase freeze requires NIR analysis.")
        if not getattr(args, "publication_output", None):
            raise CLIUsageError("--publication-phase freeze requires --publication-output DIRECTORY.")
        if not getattr(args, "protocol_input", None):
            raise CLIUsageError("--publication-phase freeze requires --protocol-input JSON.")
        from sers_core.nir_publication_protocol import PublicationProtocolError, freeze_publication_protocol

        try:
            result = freeze_publication_protocol(Path(args.publication_output), Path(args.protocol_input))
        except PublicationProtocolError as exc:
            raise CLIUsageError(str(exc)) from exc
        print(f"FROZEN_PUBLICATION_PROTOCOL: {result.output_path}")
        return CLIOutcome(0, result, None, None, None)
    if getattr(args, "publication_phase", None) == "diagnose":
        if normalize_analysis_type(getattr(args, "analysis_type", "nir")) != "nir":
            raise CLIUsageError("--publication-phase diagnose requires NIR analysis.")
        if not getattr(args, "publication_output", None):
            raise CLIUsageError(
                "--publication-phase diagnose requires --publication-output DIRECTORY."
            )
        from sers_core.nir_publication_diagnostics import run_publication_diagnosis
        from sers_core.run_spec import nir_run_spec_to_analysis_config

        data_root = Path(args.data_root).expanduser().resolve()
        source_paths = _staged_candidate_source_paths(args, data_root)
        if len(source_paths) != 1:
            raise CLIUsageError(
                "--publication-phase diagnose currently requires exactly one source root."
            )
        run_spec, _ = resolve_staged_nir_request(args, source_paths=source_paths)
        _require_staged_profile_provider(run_spec.acquisition_profile)
        config = nir_run_spec_to_analysis_config(run_spec, base_dir=source_paths[0])
        result = run_publication_diagnosis(
            Path(source_paths[0]),
            Path(args.publication_output),
            config,
            progress_callback=progress_callback,
            cancel_check=cancel_check,
        )
        print(f"PUBLICATION_DIAGNOSTIC: {result.output_path}")
        return CLIOutcome(0, result, config, run_spec, None)
    if normalize_analysis_type(getattr(args, "analysis_type", "nir")) == "uvvis":
        result, config = run_uvvis_from_args(
            args,
            run_plots=run_plots,
            cancel_check=cancel_check,
        )
        return CLIOutcome(0, result, config, None, None)

    from sers_core.config import build_analysis_plan_draft
    from sers_core.pipeline import _staged_preprocessing_provenance, run_analysis_on_records
    from sers_core.run_spec import nir_run_spec_to_analysis_config

    data_root = Path(args.data_root).expanduser().resolve()
    candidate_sources = _staged_candidate_source_paths(args, data_root)
    run_spec, requested_plan = resolve_staged_nir_request(
        args,
        source_paths=candidate_sources,
    )
    requested_plan = _apply_staged_decisions(args, requested_plan)
    config = nir_run_spec_to_analysis_config(
        run_spec,
        base_dir=candidate_sources[0],
    )
    if (
        requested_plan is not None
        and getattr(requested_plan, "lifecycle", None) == "needs_baseline_review"
    ):
        return _complete_staged_outcome(
            args,
            result=None,
            config=config,
            run_spec=run_spec,
            analysis_plan=requested_plan,
            discover_only=False,
            cancel_check=cancel_check,
        )

    _require_staged_profile_provider(run_spec.acquisition_profile)
    if cancel_check is not None:
        cancel_check()
    analysis_dirs = resolve_analysis_dirs(args, data_root)
    actual_sources = tuple(str(path) for path in analysis_dirs)
    if actual_sources != candidate_sources:
        run_spec, requested_plan = resolve_staged_nir_request(
            args,
            source_paths=actual_sources,
        )
        requested_plan = _apply_staged_decisions(args, requested_plan)
        config = nir_run_spec_to_analysis_config(
            run_spec,
            base_dir=actual_sources[0],
        )
    extra_search_factor = getattr(args, "extra_search", None)
    extra_prior: tuple[AnalysisPlanDraft, str, int, int] | None = None
    if extra_search_factor is not None:
        from sers_core.scenarios import analysis_plan_to_dict

        prior_plan = requested_plan
        if not isinstance(prior_plan, AnalysisPlanDraft) or not isinstance(run_spec, NIRRunSpec):
            raise CLIUsageError(
                "--extra-search requires an assessed or awaiting_decisions AnalysisPlanDraft."
            )
        prior_fit_attempts = run_spec.fit_attempts
        prior_fit_maxfev = run_spec.fit_maxfev
        prior_plan_sha256 = hashlib.sha256(
            Path(args.analysis_plan).expanduser().resolve().read_bytes()
        ).hexdigest()
        run_spec = replace(
            run_spec,
            fit_attempts=prior_fit_attempts * extra_search_factor,
            fit_maxfev=prior_fit_maxfev * extra_search_factor,
        )
        config = replace(
            config,
            fit_attempts=run_spec.fit_attempts,
            fit_maxfev=run_spec.fit_maxfev,
            assessment_fit_attempts=run_spec.fit_attempts,
            assessment_fit_maxfev=run_spec.fit_maxfev,
        )
        extra_prior = (prior_plan, prior_plan_sha256, prior_fit_attempts, prior_fit_maxfev)
        provenance = dict(cast(
            Mapping[str, object],
            analysis_plan_to_dict(prior_plan)["preprocessing_provenance"],
        ))
        provenance["fitting"] = _staged_preprocessing_provenance(config)["fitting"]
        requested_plan = build_analysis_plan_draft(
            lifecycle=prior_plan.lifecycle,
            acquisition_profile=prior_plan.acquisition_profile,
            candidates=prior_plan.candidates,
            suggested_regions=prior_plan.suggested_regions,
            selected_regions=prior_plan.selected_regions,
            recommendations=prior_plan.recommendations,
            partial_decisions=prior_plan.partial_decisions,
            preprocessing_provenance=provenance,
        )
    _CLI_LOAD_STATE.admissions = ()
    records, dir_counts = load_records_from_dirs(
        analysis_dirs,
        max_workers=run_spec.io_workers,
        cancel_check=cancel_check,
    )
    cli_input_admission = _merge_cli_admissions(
        getattr(_CLI_LOAD_STATE, "admissions", ()),
        records,
    )
    _CLI_LOAD_STATE.admissions = ()
    if cancel_check is not None:
        cancel_check()
    if not records:
        raise CLIUsageError(
            "No readable .asc files found under selected staged NIR paths."
        )
    print(
        f"STAGED_NIR_SOURCES: {len(analysis_dirs)} | "
        f"loaded records: {len(records)} | counts: {dir_counts}"
    )
    print(
        "STAGED_NIR_SCOPE: "
        + json.dumps(
            _staged_nir_scope_summary(records, actual_sources),
            separators=(",", ":"),
            sort_keys=True,
        )
    )

    active_plan = requested_plan
    if active_plan is None:
        active_plan = build_analysis_plan_draft(
            lifecycle="needs_discovery",
            acquisition_profile=run_spec.acquisition_profile,
            preprocessing_provenance=_staged_provenance_for_spec(run_spec),
        )
    voltage_solver = args.voltage_solver.replace("-", "_")
    if voltage_solver != "lsmr":
        print(f"STAGED_VOLTAGE_SOLVER: {voltage_solver}")
    covariance_conditioning = args.covariance_conditioning.replace("-", "_")
    if covariance_conditioning != "raw":
        print(f"STAGED_COVARIANCE_CONDITIONING: {covariance_conditioning}")
    width_parametrization = args.width_parametrization
    if width_parametrization != "sigma":
        print(f"STAGED_WIDTH_PARAMETRIZATION: {width_parametrization}")
    noise_model = args.noise_model.replace("-", "_")
    if noise_model != "roi_first_diff_mad":
        print(f"STAGED_NOISE_MODEL: {noise_model}")
    run_signature = inspect.signature(run_analysis_on_records)
    accepts_admission = (
        "input_admission" in run_signature.parameters
        or any(
            parameter.kind == inspect.Parameter.VAR_KEYWORD
            for parameter in run_signature.parameters.values()
        )
    )
    admission_kwargs = (
        {"input_admission": cli_input_admission}
        if cli_input_admission is not None and accepts_admission
        else {}
    )
    result = run_analysis_on_records(
        records,
        config,
        active_plan,
        progress_callback=progress_callback,
        cancel_check=cancel_check,
        voltage_solver=voltage_solver,
        covariance_conditioning=covariance_conditioning,
        width_parametrization=width_parametrization,
        noise_model=noise_model,
        assessment_only=extra_prior is not None,
        **admission_kwargs,
    )
    if cancel_check is not None:
        cancel_check()

    if args.discover_only:
        if result.draft is None or result.draft.lifecycle != "discovered":
            raise CLIUsageError(
                "--discover-only requires a discovered draft result."
            )
    elif result.draft is not None and result.draft.lifecycle == "discovered":
        selected = _staged_selected_regions(result.draft, args.region)
        if selected is not None:
            result = run_analysis_on_records(
                records,
                config,
                selected,
                progress_callback=progress_callback,
                cancel_check=cancel_check,
                voltage_solver=voltage_solver,
                covariance_conditioning=covariance_conditioning,
                width_parametrization=width_parametrization,
                noise_model=noise_model,
                **admission_kwargs,
            )
            if cancel_check is not None:
                cancel_check()

    output_plan = result.plan if result.plan is not None else result.draft
    outcome = _complete_staged_outcome(
        args,
        result=result,
        config=config,
        run_spec=run_spec,
        analysis_plan=output_plan,
        discover_only=args.discover_only,
        cancel_check=cancel_check,
    )
    if extra_search_factor is not None and extra_prior is not None:
        from sers_core.extra_search import compare_extra_search

        if not isinstance(output_plan, AnalysisPlanDraft):
            raise CLIUsageError("--extra-search did not produce an assessed draft plan.")
        prior_plan, prior_plan_sha256, prior_fit_attempts, prior_fit_maxfev = extra_prior
        comparison = compare_extra_search(
            prior_plan,
            output_plan,
            factor=extra_search_factor,
            prior_plan_sha256=prior_plan_sha256,
            prior_fit_attempts=prior_fit_attempts,
            prior_fit_maxfev=prior_fit_maxfev,
        )
        sidecar_path = Path(args.write_analysis_plan).expanduser().resolve().with_suffix(
            ".extra-search.json"
        )
        try:
            with sidecar_path.open("x", encoding="utf-8") as stream:
                stream.write(json.dumps(
                    comparison, sort_keys=True, indent=2, allow_nan=False,
                ))
        except OSError as exc:
            raise CLIUsageError(f"Cannot write --extra-search sidecar {sidecar_path}: {exc}") from exc
        print("STAGED_EXTRA_SEARCH: " + json.dumps(
            {
                "factor": extra_search_factor,
                "fit_attempts": prior_fit_attempts * extra_search_factor,
                "fit_maxfev": prior_fit_maxfev * extra_search_factor,
                "summary": comparison["summary"],
                "sidecar_path": str(sidecar_path),
            },
            sort_keys=True, separators=(",", ":"), allow_nan=False,
        ))
    return outcome


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(argv)
    if not argv:
        args.gui = True
    try:
        _preflight_extra_search(args)
        _preflight_decision_mode(args)
        if args.matplotlib_backend:
            try:
                backend = matplotlib.rcsetup.validate_backend(args.matplotlib_backend)
            except ValueError as exc:
                raise CLIUsageError(f"Invalid --matplotlib-backend: {exc}") from exc
            if args.gui and args.legacy_tk and backend.casefold() != "tkagg":
                raise CLIUsageError("--gui --legacy-tk requires --matplotlib-backend TkAgg.")
        if args.gui:
            if _is_potential_response_task(args):
                _preflight_potential_response_task(args)
                initial_task = "potential_response"
            else:
                initial_task = "peak"
            return run_gui(initial_task=initial_task, legacy_tk=bool(args.legacy_tk))
        if args.matplotlib_backend:
            matplotlib.use(backend)
        elif args.plot_scope == "none":
            matplotlib.use("Agg")
        outcome = run_from_args(args)
    except (CancelledError, KeyboardInterrupt) as exc:
        sys.stdout.flush()
        print(f"CANCELLED: {exc}", file=sys.stderr)
        return 130
    except MissingProviderError as exc:
        sys.stdout.flush()
        print(f"ERROR: {exc}", file=sys.stderr)
        return 5
    except CLIUsageError as exc:
        sys.stdout.flush()
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        sys.stdout.flush()
        print(f"ERROR: Unexpected {type(exc).__name__}: {exc}", file=sys.stderr)
        if args.debug:
            traceback.print_exc()
        return 1
    return outcome.exit_code


def run_gui(*, initial_task: str = "peak", legacy_tk: bool = False) -> int:
    ensure_project_on_path()
    if not legacy_tk:
        if initial_task == "potential_response":
            print(
                "Note: Interactive potential response review is integrated as Step 5 of the Panel console.",
                file=sys.stderr,
            )
        from sers_panel.launcher import main as run_panel_main

        return int(run_panel_main([]))

    warnings.warn(
        "Tk desktop GUI (sers_local_gui) is legacy and frozen; Panel (sers_panel) is the unified interactive UI.",
        DeprecationWarning,
        stacklevel=2,
    )
    from sers_local_gui import run_gui as run_gui_impl

    return run_gui_impl(sys.modules[__name__], initial_task=initial_task)


if __name__ == "__main__":
    raise SystemExit(main())
