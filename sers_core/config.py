from __future__ import annotations

from dataclasses import dataclass, field, fields, is_dataclass, replace
from math import isfinite
from numbers import Real
from typing import Any, Iterable, Literal, Mapping, Sequence, Tuple

import numpy as np
from scipy.special import gammaincc

from .ui_text import tr
from .models import MODEL_FAMILIES
from .types import (
    AcquisitionProfile,
    AcquisitionProfileSourceKind,
    ANALYSIS_PLAN_SCHEMA_VERSION,
    AnalysisPlanDraft,
    BaselineChallengeSpec,
    BaselineSpec,
    CandidateDiscoveryConfig,
    CandidateSet,
    ComponentRecommendation,
    DraftLifecycle,
    FinalRegionDecision,
    FrozenJsonMap,
    ModelChoice,
    PeakCandidate,
    RegionSearchConfig,
    ResolvedAnalysisPlan,
    SelectedRegion,
    canonical_sha256,
    freeze_json_mapping,
    peak_candidate_content_key,
    _canonical_json_value,
    _FrozenJsonArray,
    _is_frozen_json_mapping,
)


BUILT_IN_ACQUISITION_PROFILE_ID = "nir-cn-v1"
STABLE_ACQUISITION_PROFILE_ID = "nir-cn-stable-v2"
RECOMMENDED_ACQUISITION_PROFILE_ID = "nir-cn-iarpls-v3"
_CURRENT_PLAN_SCHEMA_VERSION = ANALYSIS_PLAN_SCHEMA_VERSION
_ASSESSMENT_ORDER = (
    ("pseudo_voigt", 1),
    ("asymmetric_pseudo_voigt", 1),
    ("pseudo_voigt", 2),
    ("asymmetric_pseudo_voigt", 2),
)


@dataclass(frozen=True, slots=True)
class RegionProposal:
    kind: Literal["candidates", "manual", "padded"]
    candidate_ids: tuple[str, ...] = ()
    merge: bool = False
    bounds_cm1: tuple[float, float] | None = None
    padding_cm1: float | None = None


class RegionSelectionConflict(ValueError):
    def __init__(
        self,
        reason_code: Literal["duplicate", "overlap"],
        *,
        proposal: RegionProposal | None = None,
        candidate_ids: tuple[str, ...] = (),
        region_ids: tuple[str, ...] = (),
        overlap_scope: Literal["retained", "proposed"] | None = None,
    ) -> None:
        self.reason_code = reason_code
        self.proposal = proposal
        self.candidate_ids = candidate_ids
        self.region_ids = region_ids
        self.overlap_scope = overlap_scope
        if reason_code == "duplicate":
            message = tr(
                "The selected candidate is already in a fitting region.",
                "선택한 후보는 이미 피팅 영역에 들어 있습니다.",
            )
        elif overlap_scope == "proposed":
            message = tr(
                "The new fitting regions overlap each other. Check 'Group selected "
                "candidates into one multi-peak region' and assign again.",
                "새로 지정하려는 피팅 영역끼리 겹칩니다. "
                "선택한 후보를 하나의 다중 피크 영역으로 묶기를 체크한 뒤 다시 지정하세요.",
            )
        elif proposal is not None:
            message = tr(
                "The new fitting region overlaps an existing fitting region. "
                "Choose to merge them into one region.",
                "새 피팅 영역이 기존 피팅 영역과 겹칩니다. 한 영역으로 묶기를 선택하세요.",
            )
        else:
            message = tr(
                "The new fitting region overlaps an existing fitting region. "
                "Set the region bounds again.",
                "새 피팅 영역이 기존 피팅 영역과 겹칩니다. 영역 경계를 다시 지정하세요.",
            )
        super().__init__(message)


def region_candidate_membership(
    regions: Sequence[SelectedRegion], candidates: Iterable[PeakCandidate],
) -> dict[str, tuple[str, ...]]:
    """Map discovered candidates to selected regions by explicit ID or closed center."""
    by_id = {candidate.candidate_id: candidate for candidate in candidates}
    for region in regions:
        for candidate_id in region.candidate_ids:
            by_id.setdefault(candidate_id, None)
    return {
        candidate_id: tuple(
            region.region_id for region in regions
            if candidate_id in region.candidate_ids
            or (candidate is not None
                and region.bounds_cm1[0] <= candidate.center_cm1 <= region.bounds_cm1[1])
        )
        for candidate_id, candidate in by_id.items()
    }


def _regions_touch(left: SelectedRegion, right: SelectedRegion) -> bool:
    return (left.bounds_cm1[0] <= right.bounds_cm1[1]
            and right.bounds_cm1[0] <= left.bounds_cm1[1])


def assert_region_selection_allowed(
    retained: Sequence[SelectedRegion], proposed: Sequence[SelectedRegion], *,
    candidates: Iterable[PeakCandidate] = (),
    proposal: RegionProposal | None = None,
) -> None:
    """Reject new duplicate candidate membership before closed-interval conflicts."""
    membership = region_candidate_membership(retained, candidates)
    seen: dict[str, str] = {}
    duplicate_ids: list[str] = []
    duplicate_regions: list[str] = []
    for region in proposed:
        for candidate_id in region.candidate_ids:
            owners = (*membership.get(candidate_id, ()),)
            if candidate_id in seen:
                owners += (seen[candidate_id],)
            if owners:
                if candidate_id not in duplicate_ids:
                    duplicate_ids.append(candidate_id)
                for owner in (*owners, *((region.region_id,) if candidate_id in seen else ())):
                    if owner not in duplicate_regions:
                        duplicate_regions.append(owner)
            else:
                seen[candidate_id] = region.region_id
    if duplicate_ids:
        raise RegionSelectionConflict(
            "duplicate", proposal=proposal, candidate_ids=tuple(duplicate_ids),
            region_ids=tuple(duplicate_regions),
        )
    for index, region in enumerate(proposed):
        for other in (*retained, *proposed[:index]):
            if _regions_touch(region, other):
                raise RegionSelectionConflict(
                    "overlap", proposal=proposal,
                    overlap_scope="retained" if other in retained else "proposed",
                    region_ids=((other.region_id,) if other in retained
                                else (other.region_id, region.region_id)),
                )


def _thaw_frozen_json(value: object) -> object:
    return _canonical_json_value(value)


def _semantic_value(
    value: object, *, omit_plan_hash: bool = False, legacy_v1: bool = False,
) -> object:
    if isinstance(value, np.ndarray):
        return _semantic_value(value.tolist(), omit_plan_hash=omit_plan_hash, legacy_v1=legacy_v1)
    if is_dataclass(value):
        result: dict[str, object] = {}
        for item in fields(value):
            if item.name == "candidate_filter_cm1" and getattr(value, item.name) is None:
                continue
            if omit_plan_hash and item.name in {"content_sha256", "decided_at"}:
                continue
            # Schema-1 plans predate warning_codes and must keep their historical
            # content hashes; their validators already require the field empty.
            if legacy_v1 and item.name == "warning_codes" and not getattr(value, item.name):
                continue
            # Plans assessed before warning evidence existed keep their hashes.
            if item.name == "warning_evidence" and not getattr(value, item.name):
                continue
            if item.name == "peak_names" and not getattr(value, item.name):
                continue
            if (
                omit_plan_hash
                and item.name
                in {
                    "chi2",
                    "chi2_dof",
                    "reduced_chi2",
                    "chi2_p_value",
                }
                and getattr(value, item.name) is None
            ):
                continue
            result[item.name] = _semantic_value(
                getattr(value, item.name),
                omit_plan_hash=omit_plan_hash,
                legacy_v1=legacy_v1,
            )
        return result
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
            return {
                item[0]: _semantic_value(item[1], omit_plan_hash=omit_plan_hash, legacy_v1=legacy_v1)
                for item in value
            }
        return [_semantic_value(item, omit_plan_hash=omit_plan_hash, legacy_v1=legacy_v1) for item in value]
    if isinstance(value, list):
        return [_semantic_value(item, omit_plan_hash=omit_plan_hash, legacy_v1=legacy_v1) for item in value]
    if isinstance(value, Mapping):
        return {
            str(key): _semantic_value(item, omit_plan_hash=omit_plan_hash, legacy_v1=legacy_v1)
            for key, item in value.items()
        }
    return value


def _profile_hash_payload(profile: AcquisitionProfile) -> dict[str, object]:
    payload = _semantic_value(profile)
    assert isinstance(payload, dict)
    payload.pop("profile_id", None)
    return payload


def acquisition_profile_sha256(profile: AcquisitionProfile) -> str:
    return canonical_sha256(_profile_hash_payload(profile))


def built_in_acquisition_profile(
    profile_id: str = BUILT_IN_ACQUISITION_PROFILE_ID,
) -> AcquisitionProfile:
    if profile_id not in {
        BUILT_IN_ACQUISITION_PROFILE_ID,
        STABLE_ACQUISITION_PROFILE_ID,
        RECOMMENDED_ACQUISITION_PROFILE_ID,
    }:
        raise ValueError(f"Unknown acquisition profile: {profile_id!r}.")
    baseline_parameters: dict[str, object] = {
        "lam": 1e5,
        "tol": 1e-6,
        "max_iter": 50,
        "diff_order": 2,
    }
    if profile_id == STABLE_ACQUISITION_PROFILE_ID:
        baseline_parameters.update({
            "max_iter": 200,
            "stability_comparison_max_iter": 400,
            "stability_max_difference_noise_ratio": 0.1,
        })
    elif profile_id == RECOMMENDED_ACQUISITION_PROFILE_ID:
        baseline_parameters.update({
            "max_iter": 200,
            "reference_dx_cm1": 0.63,
        })
    baseline = BaselineSpec(
        method="iarpls" if profile_id == RECOMMENDED_ACQUISITION_PROFILE_ID else "arpls",
        parameters=freeze_json_mapping(baseline_parameters),
        context_pad_cm1=25.0,
        provider="pybaselines",
        provider_version="1.2.1",
        irregular_grid_policy="uniform_baseline_interpolation",
    )
    challengers = BaselineChallengeSpec(
        enabled=False,
        methods=(),
        center_drift_cm1=1.0,
        width_relative_drift=0.25,
        count_mismatch_is_sensitive=True,
    )
    profile = AcquisitionProfile(
        schema_version=1,
        profile_id=profile_id,
        region_search=RegionSearchConfig(
            search_range_cm1=(2200.0, 2280.0),
            fallback_region_cm1=(2180.0, 2280.0),
            suggested_region_width_cm1=40.0,
            step_cm1=5.0,
            minimum_region_points=6,
            optimization_iterations=2,
            minimum_points_for_score=3,
            selection_policy="automatic",
        ),
        discovery=CandidateDiscoveryConfig(
            minimum_prominence_noise_ratio=3.0,
            minimum_relative_prominence=0.2,
            minimum_separation_cm1=5.0,
            minimum_width_cm1=0.5,
            maximum_width_cm1=40.0,
            maximum_candidates=50,
            baseline=baseline,
            challengers=challengers,
            smoothing_window_cm1=None,
            aggregation_tolerance_cm1=2.5,
            minimum_support_fraction=0.25,
            minimum_support_records=2,
            maximum_spacing_ratio=1.05,
            plateau_minimum_samples=3,
            saturation_relative_tolerance=0.001,
            instrument_ceiling_fraction=0.995,
        ),
    )
    return validate_acquisition_profile(profile)


def _finite_positive(name: str, value: object, *, allow_zero: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value):
        raise ValueError(f"{name} must be finite.")
    number = float(value)
    invalid = number < 0 if allow_zero else number <= 0
    if invalid:
        raise ValueError(f"{name} must be {'non-negative' if allow_zero else 'positive'}.")
    return number


def _baseline_parameter_map(baseline: BaselineSpec) -> dict[str, object]:
    if not _is_frozen_json_mapping(baseline.parameters):
        raise ValueError(
            "BaselineSpec.parameters must be a canonical immutable FrozenJsonMap."
        )
    parameters = _thaw_frozen_json(baseline.parameters)
    assert isinstance(parameters, dict)
    return parameters


def _validate_numeric_parameter(
    method: str,
    parameters: Mapping[str, object],
    name: str,
    *,
    positive: bool = True,
    probability: bool = False,
    integer: bool = False,
) -> None:
    value = parameters[name]
    if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value):
        raise ValueError(f"{method} parameter {name} must be finite.")
    if integer and (not isinstance(value, int) or value <= 0):
        raise ValueError(f"{method} parameter {name} must be a positive integer.")
    if probability and not 0 < float(value) < 1:
        raise ValueError(f"{method} parameter {name} must be between zero and one.")
    if positive and not integer and not probability and float(value) <= 0:
        raise ValueError(f"{method} parameter {name} must be positive.")


def _validate_baseline_parameters(baseline: BaselineSpec) -> None:
    parameters = _baseline_parameter_map(baseline)
    keys = set(parameters)
    if baseline.method == "endpoint":
        if keys:
            raise ValueError("endpoint baseline parameters must be empty.")
        return
    if baseline.method in {"arpls", "iarpls"}:
        required = {"lam", "tol", "max_iter", "diff_order"}
        optional_dx = {"reference_dx_cm1"}
        stability = {
            "stability_comparison_max_iter",
            "stability_max_difference_noise_ratio",
        }
        allowed_sets = {
            frozenset(required),
            frozenset(required | optional_dx),
            frozenset(required | stability),
            frozenset(required | optional_dx | stability),
        }
        if keys not in allowed_sets:
            raise ValueError(
                f"{baseline.method} baseline parameters must be lam/tol/max_iter/diff_order "
                "with optional reference_dx_cm1 and stability policy parameters."
            )
        _validate_numeric_parameter(baseline.method, parameters, "lam")
        _validate_numeric_parameter(baseline.method, parameters, "tol")
        if "reference_dx_cm1" in parameters:
            _validate_numeric_parameter(baseline.method, parameters, "reference_dx_cm1")
        if stability.issubset(keys):
            _validate_numeric_parameter(
                baseline.method, parameters, "stability_comparison_max_iter", integer=True,
            )
            _validate_numeric_parameter(
                baseline.method, parameters, "stability_max_difference_noise_ratio",
            )
            if (
                int(parameters["stability_comparison_max_iter"]) <= int(parameters["max_iter"])
                or float(parameters["stability_max_difference_noise_ratio"]) <= 0.0
            ):
                raise ValueError(
                    f"{baseline.method} output stability policy requires stability_comparison_max_iter > max_iter "
                    "and a positive stability_max_difference_noise_ratio."
                )
    else:
        full = {"lam", "p", "max_iter", "tol", "diff_order"}
        legacy_review = {"lam", "tol", "max_iter", "diff_order"}
        allowed_asls = {
            frozenset(full),
            frozenset(legacy_review),
            frozenset(full | {"reference_dx_cm1"}),
            frozenset(legacy_review | {"reference_dx_cm1"}),
        }
        if frozenset(keys) not in allowed_asls:
            raise ValueError("asls baseline parameters are incomplete.")
        _validate_numeric_parameter("asls", parameters, "lam")
        if "p" in parameters:
            _validate_numeric_parameter("asls", parameters, "p", probability=True)
        if "reference_dx_cm1" in parameters:
            _validate_numeric_parameter("asls", parameters, "reference_dx_cm1")
        _validate_numeric_parameter("asls", parameters, "tol", positive=False)
        if float(parameters["tol"]) < 0:
            raise ValueError("asls parameter tol must be non-negative.")
    _validate_numeric_parameter(
        baseline.method, parameters, "max_iter", integer=True
    )
    _validate_numeric_parameter(
        baseline.method, parameters, "diff_order", integer=True
    )


def validate_acquisition_profile(profile: AcquisitionProfile) -> AcquisitionProfile:
    if profile.schema_version != 1:
        raise ValueError("AcquisitionProfile.schema_version must be 1.")
    if not isinstance(profile.profile_id, str) or not profile.profile_id.strip():
        raise ValueError("AcquisitionProfile.profile_id must be non-empty.")

    search = profile.region_search
    if search.candidate_filter_cm1 is not None:
        bounds = search.candidate_filter_cm1
        if (
            not isinstance(bounds, tuple)
            or len(bounds) != 2
            or not all(
                not isinstance(value, bool) and isinstance(value, Real) and isfinite(value)
                for value in bounds
            )
            or bounds[0] >= bounds[1]
        ):
            raise ValueError("RegionSearchConfig.candidate_filter_cm1 must be a finite increasing pair.")
    for name, bounds in (
        ("search_range_cm1", search.search_range_cm1),
        ("fallback_region_cm1", search.fallback_region_cm1),
    ):
        if (
            len(bounds) != 2
            or not all(isfinite(value) for value in bounds)
            or bounds[0] >= bounds[1]
        ):
            raise ValueError(f"RegionSearchConfig.{name} must be a finite increasing pair.")
    _finite_positive("RegionSearchConfig.suggested_region_width_cm1", search.suggested_region_width_cm1)
    _finite_positive("RegionSearchConfig.step_cm1", search.step_cm1)
    integer_fields = (
        ("minimum_region_points", search.minimum_region_points, 2),
        ("optimization_iterations", search.optimization_iterations, 1),
        ("minimum_points_for_score", search.minimum_points_for_score, 2),
    )
    for name, value, minimum in integer_fields:
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise ValueError(f"RegionSearchConfig.{name} must be at least {minimum}.")
    if search.selection_policy not in {"automatic", "explicit"}:
        raise ValueError("RegionSearchConfig.selection_policy is invalid.")

    discovery = profile.discovery
    for name in (
        "minimum_prominence_noise_ratio",
        "minimum_separation_cm1",
        "minimum_width_cm1",
        "aggregation_tolerance_cm1",
        "maximum_spacing_ratio",
        "saturation_relative_tolerance",
        "instrument_ceiling_fraction",
    ):
        _finite_positive(f"CandidateDiscoveryConfig.{name}", getattr(discovery, name))
    if discovery.maximum_width_cm1 is not None:
        _finite_positive("CandidateDiscoveryConfig.maximum_width_cm1", discovery.maximum_width_cm1)
        if discovery.maximum_width_cm1 < discovery.minimum_width_cm1:
            raise ValueError("CandidateDiscoveryConfig width bounds are not ordered.")
    # Legacy/deprecated for primary native-grid detection; validate only when present in schema-v1 profiles.
    if discovery.smoothing_window_cm1 is not None:
        _finite_positive("CandidateDiscoveryConfig.smoothing_window_cm1", discovery.smoothing_window_cm1)
    for name, value in (
        ("maximum_candidates", discovery.maximum_candidates),
        ("minimum_support_records", discovery.minimum_support_records),
        ("plateau_minimum_samples", discovery.plateau_minimum_samples),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"CandidateDiscoveryConfig.{name} must be a positive integer.")
    if not 0 <= discovery.minimum_support_fraction <= 1:
        raise ValueError("CandidateDiscoveryConfig.minimum_support_fraction must be in [0, 1].")
    if not 0 <= discovery.minimum_relative_prominence <= 1:
        raise ValueError(
            "CandidateDiscoveryConfig.minimum_relative_prominence must be in [0, 1]."
        )
    if discovery.maximum_spacing_ratio < 1:
        raise ValueError("CandidateDiscoveryConfig.maximum_spacing_ratio must be at least one.")
    if discovery.plateau_minimum_samples < 1:
        raise ValueError("CandidateDiscoveryConfig.plateau_minimum_samples must be positive.")
    if not 0 < discovery.instrument_ceiling_fraction <= 1:
        raise ValueError("CandidateDiscoveryConfig.instrument_ceiling_fraction must be in (0, 1].")

    baseline = discovery.baseline
    _finite_positive("BaselineSpec.context_pad_cm1", baseline.context_pad_cm1, allow_zero=True)
    if baseline.irregular_grid_policy != "uniform_baseline_interpolation":
        raise ValueError("BaselineSpec.irregular_grid_policy is invalid.")
    if baseline.method == "endpoint":
        if (
            baseline.provider != "project_endpoint"
            or baseline.provider_version != "project-endpoint/v1"
        ):
            raise ValueError("endpoint baseline requires project_endpoint/v1 provider.")
    elif baseline.method in {"arpls", "iarpls", "asls"}:
        if baseline.provider != "pybaselines" or baseline.provider_version != "1.2.1":
            raise ValueError(f"{baseline.method} baseline requires pybaselines 1.2.1 provider.")
    else:
        raise ValueError(f"Unsupported baseline method: {baseline.method!r}.")

    challengers = discovery.challengers
    if not isinstance(challengers.enabled, bool):
        raise ValueError("BaselineChallengeSpec.enabled must be bool.")
    if not isinstance(challengers.count_mismatch_is_sensitive, bool):
        raise ValueError(
            "BaselineChallengeSpec.count_mismatch_is_sensitive must be bool."
        )
    allowed_challengers = {"iarpls", "rolling_ball", "snip"}
    if any(method not in allowed_challengers for method in challengers.methods):
        raise ValueError("Unsupported baseline challenger method.")
    _finite_positive("BaselineChallengeSpec.center_drift_cm1", challengers.center_drift_cm1)
    _finite_positive("BaselineChallengeSpec.width_relative_drift", challengers.width_relative_drift)
    if len(set(challengers.methods)) != len(challengers.methods):
        raise ValueError("Baseline challenger methods must be unique.")
    if challengers.enabled and not challengers.methods:
        raise ValueError("Enabled baseline challengers require at least one method.")
    if not challengers.enabled and challengers.methods:
        raise ValueError("Disabled baseline challengers must be empty.")
    if challengers.enabled and baseline.method not in {"arpls", "iarpls"}:
        raise ValueError(f"{baseline.method} baseline cannot enable challengers.")
    if challengers.enabled and baseline.method in challengers.methods:
        raise ValueError(
            f"{baseline.method} baseline cannot use {baseline.method} as a challenger."
        )
    _validate_baseline_parameters(baseline)
    return profile


def derive_acquisition_profile(
    base: AcquisitionProfile,
    *,
    region_search: RegionSearchConfig | None = None,
    discovery: CandidateDiscoveryConfig | None = None,
) -> AcquisitionProfile:
    base = validate_acquisition_profile(base)
    base_id = base.profile_id.split("@", 1)[0]
    provisional = replace(
        base,
        profile_id=base_id,
        region_search=region_search or base.region_search,
        discovery=discovery or base.discovery,
    )
    validate_acquisition_profile(provisional)
    derived_id = f"{base_id}@{acquisition_profile_sha256(provisional)[:12]}"
    return validate_acquisition_profile(replace(provisional, profile_id=derived_id))


@dataclass(frozen=True, slots=True)
class AnalysisConfig:
    base_dir: str
    acquisition_profile: AcquisitionProfile
    acquisition_profile_sha256: str
    profile_source_kind: AcquisitionProfileSourceKind
    profile_base_id: str
    fit_maxfev: int = 6000
    assessment_fit_maxfev: int = 1200
    assessment_fit_attempts: int = 2
    assessment_fit_tolerance: float = 1e-8
    fit_attempts: int = 6
    refinement_iterations: int = 3
    center_max_deviation: float = 5.0
    spectrum_normalization: Literal["none", "minmax", "background_match"] = "none"
    endpoint_leveling_enabled: bool = True
    endpoint_leveling_fraction: float = 0.02
    despike_enabled: bool = True
    despike_threshold: float = 8.0
    despike_max_passes: int = 3
    despike_max_width_cm1: float = 2.0
    plot_scope: Literal["dashboard", "core", "extended"] = "core"
    group_kinds: tuple[Literal["folder", "letter", "all"], ...] = (
        "folder",
        "letter",
        "all",
    )
    verbose: bool = True
    max_plots: int = 12
    random_seed: int = 0
    io_workers: int = 1

    def __post_init__(self) -> None:
        validate_acquisition_profile(self.acquisition_profile)
        if self.acquisition_profile_sha256 != acquisition_profile_sha256(self.acquisition_profile):
            raise ValueError("AnalysisConfig acquisition profile hash mismatch.")
        if not self.base_dir or not self.profile_base_id:
            raise ValueError("AnalysisConfig base_dir/profile_base_id must be non-empty.")
        if self.profile_source_kind not in {
            "built_in", "file", "workspace", "cli_override", "ui_override"
        }:
            raise ValueError("AnalysisConfig.profile_source_kind is invalid.")
        for name in (
            "fit_maxfev",
            "assessment_fit_maxfev",
            "assessment_fit_attempts",
            "fit_attempts",
            "refinement_iterations",
            "despike_max_passes",
            "max_plots",
            "io_workers",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(
                    f"AnalysisConfig.{name} must be a positive integer."
                )
        if (
            isinstance(self.random_seed, bool)
            or not isinstance(self.random_seed, int)
            or self.random_seed < 0
        ):
            raise ValueError(
                "AnalysisConfig.random_seed must be a non-negative integer."
            )
        for name in (
            "assessment_fit_tolerance",
            "center_max_deviation",
            "despike_threshold",
            "despike_max_width_cm1",
        ):
            _finite_positive(f"AnalysisConfig.{name}", getattr(self, name))
        if not isinstance(self.endpoint_leveling_enabled, bool):
            raise ValueError("AnalysisConfig.endpoint_leveling_enabled must be a boolean.")
        _finite_positive("AnalysisConfig.endpoint_leveling_fraction", self.endpoint_leveling_fraction)
        if self.endpoint_leveling_fraction > 0.25:
            raise ValueError("AnalysisConfig.endpoint_leveling_fraction must be at most 0.25.")
        if self.spectrum_normalization not in {"none", "minmax", "background_match"}:
            raise ValueError("AnalysisConfig.spectrum_normalization is invalid.")
        if self.plot_scope not in {"dashboard", "core", "extended"}:
            raise ValueError("AnalysisConfig.plot_scope is invalid.")
        if any(item not in {"folder", "letter", "all"} for item in self.group_kinds):
            raise ValueError("AnalysisConfig.group_kinds is invalid.")


def analysis_plan_content_sha256(
    plan: AnalysisPlanDraft | ResolvedAnalysisPlan,
) -> str:
    artifact_type = (
        "analysis_plan_draft"
        if isinstance(plan, AnalysisPlanDraft)
        else "resolved_analysis_plan"
    )
    payload = _semantic_value(plan, omit_plan_hash=True, legacy_v1=plan.schema_version == 1)
    assert isinstance(payload, dict)
    return canonical_sha256({"artifact_type": artifact_type, **payload})


def _validate_unique(name: str, values: list[str]) -> None:
    if len(values) != len(set(values)):
        raise ValueError(f"duplicate {name} ID.")

_CANDIDATE_FLAGS = {
    "edge",
    "plateau",
    "broad_unresolved",
    "suspected_overlap",
    "possible_saturation",
    "baseline_sensitive",
    "width_unavailable",
    "irregular_grid",
}
_SELECTION_ORIGINS = {"automatic", "manual", "cli_plan", "migrated"}
_DECISION_ORIGINS = {
    "analyst_accept",
    "analyst_override",
    "cli_auto_unambiguous",
    "cli_plan",
    "migrated",
}


def build_decision_reason(
    recommendation: ComponentRecommendation,
    chosen_choice_id: str,
    provenance: str,
) -> str:
    """Record deterministic chosen-assessment evidence, not analyst testimony."""
    if provenance not in _DECISION_ORIGINS:
        raise ValueError(f"Invalid decision origin: {provenance!r}.")
    chosen = next(
        (item for item in recommendation.assessments
         if f"{item.choice.family}_{item.choice.component_count}" == chosen_choice_id),
        None,
    )
    if chosen is None or chosen.fit_status == "fit_failed" or not chosen.eligible:
        raise ValueError(f"Choice {chosen_choice_id!r} must have a finite fitted solution.")
    alternatives = tuple(
        item.aicc for item in recommendation.assessments
        if item.choice != chosen.choice and item.eligible
        and item.aicc is not None and isfinite(item.aicc)
    )
    delta = "unavailable"
    if chosen.aicc is not None and isfinite(chosen.aicc) and alternatives:
        difference = round(chosen.aicc - min(alternatives), 2)
        delta = f"{difference if difference else 0.0:+.2f}"
    flags = set(chosen.warning_codes)
    if chosen.fit_status not in {None, "fit_success"}:
        flags.add(f"fit_status={chosen.fit_status}")
    flag_text = ",".join(sorted(flags)) or "none"
    digest = recommendation.assessment_input_sha256
    hash8 = digest[:8] if digest is not None else "unavailable"
    return (
        f"auto-v2; {provenance}; chosen {chosen_choice_id} ({recommendation.status}); "
        f"delta_AICc_vs_best_other {delta}; flags: {flag_text}; assessed {hash8}"
    )


def _validate_candidate_observations(candidates: CandidateSet) -> None:
    record_ids = set(candidates.record_ids)
    for candidate in candidates.candidates:
        if set(candidate.flags) - _CANDIDATE_FLAGS:
            raise ValueError(
                f"Candidate {candidate.candidate_id!r} has an invalid flag."
            )
        for observation in candidate.observations:
            if observation.record_id not in record_ids:
                raise ValueError(
                    f"Candidate {candidate.candidate_id!r} observation "
                    "references an unknown record ID."
                )
            if set(observation.flags) - _CANDIDATE_FLAGS:
                raise ValueError(
                    f"Candidate {candidate.candidate_id!r} observation "
                    "has an invalid flag."
                )


def _validate_region_origin(region: SelectedRegion) -> None:
    if region.selection_origin not in _SELECTION_ORIGINS:
        raise ValueError(
            f"Region {region.region_id!r} has an invalid selection origin."
        )

def _validate_region_candidate_bounds(
    region: SelectedRegion,
    candidates: Mapping[str, PeakCandidate],
) -> None:
    for candidate_id in region.candidate_ids:
        candidate = candidates[candidate_id]
        if not (
            region.bounds_cm1[0]
            <= candidate.center_cm1
            <= region.bounds_cm1[1]
        ):
            raise ValueError(
                f"Region {region.region_id!r} bounds do not contain candidate "
                f"center {candidate_id!r}."
            )


def _validate_decision_origin(decision: FinalRegionDecision) -> None:
    if decision.origin not in _DECISION_ORIGINS:
        raise ValueError(
            f"Decision for region {decision.region_id!r} has an invalid origin."
        )


def _is_manual_bounds_only_region(region: SelectedRegion) -> bool:
    return region.selection_origin == "manual" and len(region.candidate_ids) == 0


def _decision_is_supported(
    decision: FinalRegionDecision,
    recommendation: ComponentRecommendation,
    *,
    selected_peak_count: int,
    schema_version: int = 2,
    manual_bounds_only: bool = False,
) -> bool:
    assessment = next(
        (
            item
            for item in recommendation.assessments
            if item.choice == decision.choice
        ),
        None,
    )
    if assessment is None:
        return False
    if schema_version == 2:
        effective_peak_count = (
            1 if (selected_peak_count == 0 and manual_bounds_only) else selected_peak_count
        )
        if (
            recommendation.assessment_operation != "ready"
            or recommendation.assessment_input_sha256 is None
            or not 1 <= decision.choice.component_count <= effective_peak_count
            or assessment.fit_status != "fit_success"
            or not assessment.eligible
        ):
            return False
        if decision.choice == recommendation.recommendation:
            return True
        return decision.origin in {"analyst_override", "migrated"} and bool((decision.override_reason or "").strip())
    if selected_peak_count == 0 and recommendation.assessment_input_sha256 is None:
        return assessment.eligible or (
            decision.origin == "analyst_override"
            and bool((decision.override_reason or "").strip())
        )
    if (
        recommendation.assessment_operation != "ready"
        or recommendation.assessment_input_sha256 is None
        or selected_peak_count < 1
        or not 1 <= decision.choice.component_count <= selected_peak_count
        or not assessment.eligible
        or assessment.fit_status != "fit_success"
    ):
        return False
    if recommendation.status == "ambiguous":
        return bool((decision.override_reason or "").strip())
    if recommendation.status != "recommended":
        return False
    if decision.choice == recommendation.recommendation:
        return True
    return (
        decision.origin == "analyst_override"
        and bool((decision.override_reason or "").strip())
    )


def _legacy_requested_component_count(provenance: FrozenJsonMap) -> int | None:
    values = _thaw_frozen_json(provenance)
    requested = values.get("legacy_requested_choice") if isinstance(values, dict) else None
    count = requested.get("component_count") if isinstance(requested, dict) else None
    return count if type(count) is int else None


def _uses_outdated_fixed_count_assessment(
    recommendation: ComponentRecommendation,
    candidate_pool_count: int,
) -> bool:
    return candidate_pool_count > 1 and tuple(
        (item.choice.family, item.choice.component_count)
        for item in recommendation.assessments
    ) == (
        ("pseudo_voigt", candidate_pool_count),
        ("asymmetric_pseudo_voigt", candidate_pool_count),
    )


def _validate_recommendation(
    recommendation: ComponentRecommendation,
    *,
    selected_peak_count: int,
    legacy_component_count: int | None = None,
    schema_version: int = 2,
    manual_bounds_only: bool = False,
) -> None:
    actual = tuple(
        (assessment.choice.family, assessment.choice.component_count)
        for assessment in recommendation.assessments
    )
    valid_statuses = (
        {"recommended", "review_required_no_finite_aicc", "fit_failed"}
        if schema_version == 2 else {"recommended", "ambiguous", "no_eligible_model"}
    )
    if recommendation.status not in valid_statuses:
        raise ValueError(f"Unsupported recommendation status: {recommendation.status!r}.")
    if schema_version == 1 and recommendation.warning_codes:
        raise ValueError("Legacy recommendation cannot carry v2 warnings.")
    if (
        selected_peak_count == 0
        and recommendation.assessment_input_sha256 is None
        and recommendation.assessment_operation == "ready"
    ):
        expected = _ASSESSMENT_ORDER
    elif recommendation.assessment_operation != "ready":
        if recommendation.assessment_input_sha256 is not None:
            raise ValueError(
                "A blocked assessment operation must not carry an assessment hash."
            )
        expected = ()
    else:
        effective_peak_count = (
            1
            if selected_peak_count == 0 and manual_bounds_only and schema_version == 2
            else selected_peak_count
        )
        if effective_peak_count < 1:
            raise ValueError(
                "Peak selection must contain at least one candidate before assessment."
            )
        if recommendation.assessment_input_sha256 is None:
            raise ValueError(
                "A ready peak-first recommendation requires an exact assessment hash."
            )
        if legacy_component_count is not None and not (
            1 <= legacy_component_count <= effective_peak_count
        ):
            raise ValueError("Requested component count exceeds the selected candidate pool.")
        counts = (
            range(1, effective_peak_count + 1)
            if legacy_component_count is None or schema_version == 2
            else (legacy_component_count,)
        )
        legacy_expected = tuple(
            (family, count)
            for count in counts
            for family in ("pseudo_voigt", "asymmetric_pseudo_voigt")
        )
        expanded_expected = tuple(
            (family, count) for count in counts for family in MODEL_FAMILIES
        )
        # Archived two-family evidence stays exactly as stored. New producers
        # compare all four; do not fabricate missing historical assessments.
        expected = (
            expanded_expected if schema_version == 2 and actual == expanded_expected
            else legacy_expected
        )
    if actual != expected:
        raise ValueError(
            "Recommendation assessments must compare every supported component count "
            "in the selected candidate pool and the complete model-family set. Reassess the selected region."
        )
    for assessment in recommendation.assessments:
        if schema_version == 1 and (assessment.warning_codes or assessment.warning_evidence):
            raise ValueError("Legacy assessment cannot carry v2 warnings.")
        reported = {
            *assessment.warning_codes,
            *(flag for residual in assessment.residuals for flag in residual.flags),
        }
        if any(item.code not in reported for item in assessment.warning_evidence):
            raise ValueError("Warning evidence must belong to a reported warning.")
        if schema_version == 2 and (
            assessment.fit_status not in {"fit_success", "fit_failed"}
            or assessment.eligible != (assessment.fit_status == "fit_success")
            or assessment.rejection_reasons
        ):
            raise ValueError("V2 fitted assessments require warning-only quality evidence.")
        for field_name in (
            "neg2_log_likelihood",
            "aic",
            "aicc",
            "bic",
            "covariance_condition",
        ):
            value = getattr(assessment, field_name)
            if value is not None and not isfinite(value):
                raise ValueError(
                    f"ModelAssessment.{field_name} must be finite or None."
                )
        chi_square_values = (
            assessment.chi2,
            assessment.chi2_dof,
            assessment.reduced_chi2,
        )
        present = tuple(value is not None for value in chi_square_values)
        if any(present) and not all(present):
            raise ValueError(
                "ModelAssessment descriptive chi-square fields must be all "
                "populated or all None."
            )
        if all(present):
            assert assessment.chi2 is not None
            assert assessment.chi2_dof is not None
            assert assessment.reduced_chi2 is not None
            if (
                not isfinite(assessment.chi2)
                or assessment.chi2 < 0.0
                or isinstance(assessment.chi2_dof, bool)
                or not isinstance(assessment.chi2_dof, int)
                or assessment.chi2_dof <= 0
                or assessment.chi2_dof
                != assessment.n_points - assessment.n_parameters
                or not isfinite(assessment.reduced_chi2)
                or assessment.reduced_chi2 < 0.0
            ):
                raise ValueError(
                    "ModelAssessment chi-square fields are invalid."
                )
            expected_reduced = assessment.chi2 / assessment.chi2_dof
            if abs(assessment.reduced_chi2 - expected_reduced) > (
                1e-12 * max(1.0, abs(expected_reduced))
            ):
                raise ValueError(
                    "ModelAssessment.reduced_chi2 does not match chi2/dof."
                )
            if assessment.chi2_p_value is not None:
                if (
                    not isfinite(assessment.chi2_p_value)
                    or not 0.0 <= assessment.chi2_p_value <= 1.0
                ):
                    raise ValueError(
                        "ModelAssessment.chi2_p_value is invalid."
                    )
                expected_p_value = float(
                    gammaincc(
                        assessment.chi2_dof / 2.0,
                        assessment.chi2 / 2.0,
                    )
                )
                if abs(
                    assessment.chi2_p_value - expected_p_value
                ) > 1e-12:
                    raise ValueError(
                        "ModelAssessment.chi2_p_value does not match chi2/dof."
                    )
        elif assessment.chi2_p_value is not None:
            raise ValueError(
                "ModelAssessment.chi2_p_value requires descriptive chi-square "
                "fields."
            )
    eligible_assessments = tuple(
        assessment
        for assessment in recommendation.assessments
        if assessment.eligible
    )
    if schema_version == 2:
        ranked = sorted(
            (item for item in eligible_assessments if item.aicc is not None and isfinite(item.aicc)),
            key=lambda item: (item.aicc, item.n_parameters, item.choice.family, item.choice.component_count),
        )
        expected_status = (
            "recommended" if ranked else
            "review_required_no_finite_aicc" if eligible_assessments else "fit_failed"
        )
        expected_choice = ranked[0].choice if ranked else None
        if recommendation.status != expected_status or recommendation.recommendation != expected_choice:
            raise ValueError("V2 recommendation must select the minimum finite AICc fitted model.")
        return
    if recommendation.assessment_input_sha256 is not None and any(
        assessment.eligible and assessment.fit_status != "fit_success"
        for assessment in recommendation.assessments
    ):
        raise ValueError(
            "Globally eligible assessments require fit_success for the exact assessment hash."
        )
    if recommendation.status == "no_eligible_model":
        if recommendation.recommendation is not None:
            raise ValueError("no_eligible_model must not carry a recommendation.")
        if eligible_assessments:
            raise ValueError("no_eligible_model requires every assessment to be ineligible.")
    elif recommendation.status == "recommended":
        if recommendation.recommendation is None:
            raise ValueError("recommended requires a recommendation.")
    elif not eligible_assessments:
        raise ValueError("ambiguous requires at least one eligible assessment.")
    if recommendation.recommendation is not None and not any(
        assessment.choice == recommendation.recommendation
        for assessment in eligible_assessments
    ):
        raise ValueError("Recommendation must reference an eligible assessment.")


def _validate_draft_structure(
    draft: AnalysisPlanDraft,
    *,
    check_hash: bool,
    allow_outdated_assessment_policy: bool = False,
) -> AnalysisPlanDraft:
    if not _is_frozen_json_mapping(draft.preprocessing_provenance):
        raise ValueError(
            "AnalysisPlanDraft.preprocessing_provenance must be a canonical FrozenJsonMap."
        )
    if draft.schema_version != (1 if allow_outdated_assessment_policy else _CURRENT_PLAN_SCHEMA_VERSION):
        raise ValueError("AnalysisPlanDraft schema version does not match its assessment policy.")
    if check_hash and draft.content_sha256 != analysis_plan_content_sha256(draft):
        raise ValueError("AnalysisPlanDraft content_sha256 mismatch.")
    validate_acquisition_profile(draft.acquisition_profile)

    empty_evidence = (
        draft.candidates is None
        and not draft.suggested_regions
        and not draft.selected_regions
        and not draft.recommendations
        and not draft.partial_decisions
    )
    method = draft.acquisition_profile.discovery.baseline.method
    if draft.lifecycle == "needs_baseline_review":
        if method != "asls":
            raise ValueError("needs_baseline_review requires an AsLS baseline.")
        if not empty_evidence:
            raise ValueError("needs_baseline_review requires empty evidence.")
    elif method == "asls":
        raise ValueError("AsLS drafts must use needs_baseline_review lifecycle.")
    if draft.lifecycle == "needs_discovery" and not empty_evidence:
        raise ValueError("needs_discovery requires empty evidence.")
    if draft.lifecycle in {"discovered", "regions_selected", "assessed", "awaiting_decisions"} and draft.candidates is None:
        raise ValueError(f"{draft.lifecycle} requires a CandidateSet.")
    if draft.lifecycle == "discovered" and (
        draft.selected_regions or draft.recommendations or draft.partial_decisions
    ):
        raise ValueError("discovered forbids selected regions, recommendations, and decisions.")
    if draft.lifecycle == "regions_selected" and (
        not draft.selected_regions or draft.recommendations or draft.partial_decisions
    ):
        raise ValueError("regions_selected requires regions and forbids recommendations/decisions.")
    if draft.lifecycle in {"assessed", "awaiting_decisions"} and not draft.selected_regions:
        raise ValueError(f"{draft.lifecycle} requires selected regions.")

    candidate_ids: set[str] = set()
    candidates_by_id: dict[str, PeakCandidate] = {}
    if draft.candidates is not None:
        candidate_values = [item.candidate_id for item in draft.candidates.candidates]
        _validate_unique("candidate", candidate_values)
        candidate_ids = set(candidate_values)
        candidates_by_id = {
            item.candidate_id: item
            for item in draft.candidates.candidates
        }
        if draft.candidates.config != draft.acquisition_profile.discovery:
            raise ValueError("CandidateSet config must match the acquisition profile.")
        _validate_unique("record", list(draft.candidates.record_ids))
        _validate_candidate_observations(draft.candidates)
    _validate_unique(
        "suggested region",
        [item.region_id for item in draft.suggested_regions],
    )
    _validate_unique(
        "selected region",
        [item.region_id for item in draft.selected_regions],
    )
    regions = (*draft.suggested_regions, *draft.selected_regions)
    for item in regions:
        _validate_region_origin(item)
        if item.bounds_cm1[0] >= item.bounds_cm1[1]:
            raise ValueError(f"Region {item.region_id!r} has invalid bounds.")
        if len(item.candidate_ids) != len(set(item.candidate_ids)):
            raise ValueError(f"Region {item.region_id!r} has duplicate candidate references.")
        dangling = set(item.candidate_ids) - candidate_ids
        if dangling:
            raise ValueError(
                f"Region {item.region_id!r} references unknown candidate IDs."
            )
        _validate_region_candidate_bounds(item, candidates_by_id)

    selected_ids = [item.region_id for item in draft.selected_regions]
    recommendation_ids = [item.region_id for item in draft.recommendations]
    decision_ids = [item.region_id for item in draft.partial_decisions]
    _validate_unique("recommendation region", recommendation_ids)
    _validate_unique("decision region", decision_ids)
    regions_by_id = {item.region_id: item for item in draft.selected_regions}
    for item in draft.recommendations:
        _validate_recommendation(
            item,
            selected_peak_count=len(regions_by_id[item.region_id].candidate_ids),
            schema_version=draft.schema_version,
            manual_bounds_only=_is_manual_bounds_only_region(regions_by_id[item.region_id]),
            legacy_component_count=(
                len(regions_by_id[item.region_id].candidate_ids)
                if allow_outdated_assessment_policy and _uses_outdated_fixed_count_assessment(
                    item, len(regions_by_id[item.region_id].candidate_ids)
                )
                else _legacy_requested_component_count(draft.preprocessing_provenance)
            ),
        )
    if draft.lifecycle in {"assessed", "awaiting_decisions"}:
        if set(recommendation_ids) != set(selected_ids) or len(recommendation_ids) != len(selected_ids):
            raise ValueError("assessed drafts require exactly one recommendation per selected region.")
    elif draft.recommendations:
        raise ValueError(f"{draft.lifecycle} forbids recommendations.")
    if set(decision_ids) - set(selected_ids):
        raise ValueError("Decision references an unknown selected region.")

    recommendations = {item.region_id: item for item in draft.recommendations}
    for item in draft.partial_decisions:
        _validate_decision_origin(item)
        recommendation = recommendations.get(item.region_id)
        if recommendation is None or not _decision_is_supported(
            item,
            recommendation,
            selected_peak_count=len(regions_by_id[item.region_id].candidate_ids),
            schema_version=draft.schema_version,
            manual_bounds_only=_is_manual_bounds_only_region(regions_by_id[item.region_id]),
        ):
            raise ValueError(
                "Every partial decision must select an exact-hash fitted "
                "assessment within the selected candidate pool; overrides require a reason."
            )
    if draft.lifecycle == "awaiting_decisions":
        if len(draft.partial_decisions) >= len(draft.selected_regions):
            raise ValueError(
                "awaiting_decisions requires zero to N-1 decisions."
            )
    elif draft.lifecycle != "assessed" and draft.partial_decisions:
        raise ValueError(f"{draft.lifecycle} forbids partial decisions.")
    return draft


def validate_analysis_plan_draft(draft: AnalysisPlanDraft) -> AnalysisPlanDraft:
    return _validate_draft_structure(draft, check_hash=True)


_EMPTY_PLAN_PROVENANCE = freeze_json_mapping({})


def build_analysis_plan_draft(
    *,
    lifecycle: DraftLifecycle,
    acquisition_profile: AcquisitionProfile,
    candidates: CandidateSet | None = None,
    suggested_regions: tuple[SelectedRegion, ...] = (),
    selected_regions: tuple[SelectedRegion, ...] = (),
    recommendations: tuple[ComponentRecommendation, ...] = (),
    partial_decisions: tuple[FinalRegionDecision, ...] = (),
    preprocessing_provenance: Mapping[str, object] | FrozenJsonMap = _EMPTY_PLAN_PROVENANCE,
    schema_version: int = _CURRENT_PLAN_SCHEMA_VERSION,
) -> AnalysisPlanDraft:
    frozen_provenance = (
        preprocessing_provenance
        if isinstance(preprocessing_provenance, tuple)
        else freeze_json_mapping(preprocessing_provenance)
    )
    draft = AnalysisPlanDraft(
        schema_version=schema_version,
        lifecycle=lifecycle,
        acquisition_profile=acquisition_profile,
        candidates=candidates,
        suggested_regions=tuple(suggested_regions),
        selected_regions=tuple(selected_regions),
        recommendations=tuple(recommendations),
        partial_decisions=tuple(partial_decisions),
        preprocessing_provenance=frozen_provenance,
        content_sha256="",
    )
    draft = replace(draft, content_sha256=analysis_plan_content_sha256(draft))
    return validate_archived_analysis_plan(draft) if schema_version == 1 else validate_analysis_plan_draft(draft)


def candidate_region_bounds(
    profile: AcquisitionProfile,
    candidates: tuple[PeakCandidate, ...],
    search_range_cm1: tuple[float, float],
) -> tuple[float, float]:
    if not candidates:
        raise ValueError("Candidate region bounds require at least one peak candidate.")
    default_half_width = profile.region_search.suggested_region_width_cm1 / 2.0
    windows: list[tuple[float, float]] = []
    for candidate in candidates:
        half_width = default_half_width
        if "suspected_overlap" in candidate.flags and candidate.width_cm1 is not None:
            # Overlap discovery records half the parent FWHM as its component
            # width estimate. Include the parent envelope on both sides instead
            # of clipping a broad band to the default narrow-peak window.
            half_width = max(half_width, 2.0 * candidate.width_cm1)
        if "broad_unresolved" in candidate.flags and candidate.width_cm1 is not None:
            # Unsplit broad maxima carry the full measured parent FWHM.
            # Curvature children inherit this source-envelope flag but keep
            # their component width estimates; the overlap window above applies.
            # Include the band and its flanks instead of a narrow default crop.
            half_width = max(half_width, candidate.width_cm1)
        windows.append(
            (candidate.center_cm1 - half_width, candidate.center_cm1 + half_width)
        )
    low = min(window[0] for window in windows)
    high = max(window[1] for window in windows)
    search_low, search_high = search_range_cm1
    if low < search_low:
        high += search_low - low
        low = search_low
    if high > search_high:
        low -= high - search_high
        high = search_high
    return max(search_low, low), min(search_high, high)


def group_candidates_for_regions(
    profile: AcquisitionProfile,
    candidates: Sequence[PeakCandidate],
    search_range_cm1: tuple[float, float],
) -> tuple[tuple[str, ...], ...]:
    """Every candidate in a region; candidates whose windows touch share one region.

    Groups follow ascending centre. A candidate joins the previous group when the
    two closed region windows from ``candidate_region_bounds`` touch, so the
    resulting regions never touch each other (the rule region selection
    enforces). A group of N candidates is assessed at 1..N components.
    """
    groups: list[list[PeakCandidate]] = []
    # Ids carry record paths, so candidate content breaks exact centre ties.
    for candidate in sorted(
        candidates,
        key=lambda item: (
            item.center_cm1,
            peak_candidate_content_key(item),
            item.candidate_id,
        ),
    ):
        groups.append([candidate])
        while len(groups) > 1:
            low, high = candidate_region_bounds(profile, tuple(groups[-1]), search_range_cm1)
            previous_low, previous_high = candidate_region_bounds(
                profile, tuple(groups[-2]), search_range_cm1,
            )
            if low > previous_high or previous_low > high:
                break
            groups[-2].extend(groups.pop())
    return tuple(tuple(item.candidate_id for item in group) for group in groups)


def can_accept_recommended_decisions(draft: AnalysisPlanDraft) -> bool:
    try:
        validate_analysis_plan_draft(draft)
    except (TypeError, ValueError):
        return False
    decided = {item.region_id for item in draft.partial_decisions}
    return (
        draft.lifecycle in {"assessed", "awaiting_decisions"}
        and bool(draft.selected_regions)
        and len(draft.recommendations) == len(draft.selected_regions)
        and all(
            recommendation.recommendation is not None
            for recommendation in draft.recommendations
            if recommendation.region_id not in decided
        )
    )


def accept_recommended_decisions(
    draft: AnalysisPlanDraft,
    *,
    decided_by: str | None,
) -> AnalysisPlanDraft:
    validate_analysis_plan_draft(draft)
    if not can_accept_recommended_decisions(draft):
        raise ValueError("Remaining regions require a fitted recommendation.")
    if len(draft.partial_decisions) == len(draft.selected_regions):
        return draft
    recommendations = {
        recommendation.region_id: recommendation
        for recommendation in draft.recommendations
    }
    preserved = {item.region_id: item for item in draft.partial_decisions}
    decisions_list: list[FinalRegionDecision] = []
    for region in draft.selected_regions:
        if region.region_id in preserved:
            decisions_list.append(preserved[region.region_id])
            continue
        choice = recommendations[region.region_id].recommendation
        assert choice is not None
        decisions_list.append(
            FinalRegionDecision(
                region_id=region.region_id,
                choice=choice,
                origin="analyst_accept",
                override_reason=build_decision_reason(
                    recommendations[region.region_id],
                    f"{choice.family}_{choice.component_count}",
                    "analyst_accept",
                ),
                decided_by=decided_by,
                decided_at=None,
            )
        )
    decisions = tuple(decisions_list)
    return build_analysis_plan_draft(
        lifecycle="assessed",
        acquisition_profile=draft.acquisition_profile,
        candidates=draft.candidates,
        suggested_regions=draft.suggested_regions,
        selected_regions=draft.selected_regions,
        recommendations=draft.recommendations,
        partial_decisions=decisions,
        preprocessing_provenance=draft.preprocessing_provenance,
    )


def _validate_resolved_plan_structure(
    plan: ResolvedAnalysisPlan,
    *,
    allow_outdated_assessment_policy: bool = False,
) -> ResolvedAnalysisPlan:
    if plan.schema_version != (1 if allow_outdated_assessment_policy else _CURRENT_PLAN_SCHEMA_VERSION):
        raise ValueError("ResolvedAnalysisPlan schema version does not match its assessment policy.")
    if not _is_frozen_json_mapping(plan.preprocessing_provenance):
        raise ValueError(
            "ResolvedAnalysisPlan.preprocessing_provenance must be a canonical FrozenJsonMap."
        )
    validate_acquisition_profile(plan.acquisition_profile)
    if plan.acquisition_profile.discovery.baseline.method == "asls":
        raise ValueError("ResolvedAnalysisPlan cannot use migration-only AsLS.")
    if plan.content_sha256 != analysis_plan_content_sha256(plan):
        raise ValueError("ResolvedAnalysisPlan content_sha256 mismatch.")
    if plan.candidates.config != plan.acquisition_profile.discovery:
        raise ValueError("CandidateSet config must match the acquisition profile.")

    candidate_values = [item.candidate_id for item in plan.candidates.candidates]
    _validate_unique("candidate", candidate_values)
    _validate_unique("record", list(plan.candidates.record_ids))
    _validate_candidate_observations(plan.candidates)
    candidate_ids = set(candidate_values)
    candidates_by_id = {
        item.candidate_id: item
        for item in plan.candidates.candidates
    }

    if not plan.selected_regions:
        raise ValueError("ResolvedAnalysisPlan requires selected regions.")
    selected_ids = [item.region_id for item in plan.selected_regions]
    recommendation_ids = [item.region_id for item in plan.recommendations]
    decision_ids = [item.region_id for item in plan.final_decisions]
    _validate_unique("selected region", selected_ids)
    _validate_unique("recommendation region", recommendation_ids)
    _validate_unique("decision region", decision_ids)

    for region in plan.selected_regions:
        _validate_region_origin(region)
        if region.bounds_cm1[0] >= region.bounds_cm1[1]:
            raise ValueError(f"Region {region.region_id!r} has invalid bounds.")
        if len(region.candidate_ids) != len(set(region.candidate_ids)):
            raise ValueError(
                f"Region {region.region_id!r} has duplicate candidate references."
            )
        if set(region.candidate_ids) - candidate_ids:
            raise ValueError(
                f"Region {region.region_id!r} references unknown candidate IDs."
            )
        _validate_region_candidate_bounds(region, candidates_by_id)

    if set(recommendation_ids) != set(selected_ids) or len(recommendation_ids) != len(selected_ids):
        raise ValueError(
            "ResolvedAnalysisPlan requires exactly one recommendation per selected region."
        )
    if set(decision_ids) != set(selected_ids) or len(decision_ids) != len(selected_ids):
        raise ValueError(
            "ResolvedAnalysisPlan requires exactly one final decision per selected region."
        )

    recommendations = {item.region_id: item for item in plan.recommendations}
    regions_by_id = {item.region_id: item for item in plan.selected_regions}
    for item in plan.recommendations:
        _validate_recommendation(
            item,
            selected_peak_count=len(regions_by_id[item.region_id].candidate_ids),
            schema_version=plan.schema_version,
            manual_bounds_only=_is_manual_bounds_only_region(regions_by_id[item.region_id]),
            legacy_component_count=(
                len(regions_by_id[item.region_id].candidate_ids)
                if allow_outdated_assessment_policy and _uses_outdated_fixed_count_assessment(
                    item, len(regions_by_id[item.region_id].candidate_ids)
                )
                else _legacy_requested_component_count(plan.preprocessing_provenance)
            ),
        )
    for decision in plan.final_decisions:
        _validate_decision_origin(decision)
        recommendation = recommendations[decision.region_id]
        if not _decision_is_supported(
            decision,
            recommendation,
            selected_peak_count=len(regions_by_id[decision.region_id].candidate_ids),
            schema_version=plan.schema_version,
            manual_bounds_only=_is_manual_bounds_only_region(regions_by_id[decision.region_id]),
        ):
            raise ValueError(
                "Final decision must select an exact-hash fitted assessment "
                "within the selected candidate pool; overrides require a reason."
            )
    return plan


def validate_resolved_analysis_plan(plan: ResolvedAnalysisPlan) -> ResolvedAnalysisPlan:
    return _validate_resolved_plan_structure(plan)


def validate_archived_analysis_plan(
    plan: AnalysisPlanDraft | ResolvedAnalysisPlan,
) -> AnalysisPlanDraft | ResolvedAnalysisPlan:
    """Authenticate an immutable archive without migrating its assessment policy."""
    legacy = plan.schema_version == 1
    if isinstance(plan, AnalysisPlanDraft):
        return _validate_draft_structure(
            plan, check_hash=True, allow_outdated_assessment_policy=legacy,
        )
    return _validate_resolved_plan_structure(
        plan, allow_outdated_assessment_policy=legacy,
    )


def _reset_outdated_assessment_policy(
    plan: AnalysisPlanDraft | ResolvedAnalysisPlan,
) -> AnalysisPlanDraft | ResolvedAnalysisPlan:
    """Authenticate old fixed-count artifacts before requiring a fresh assessment."""
    validate_archived_analysis_plan(plan)
    if plan.schema_version == 1:
        if isinstance(plan, AnalysisPlanDraft) and plan.lifecycle in {"needs_discovery", "needs_baseline_review", "discovered"}:
            return build_analysis_plan_draft(
                lifecycle=plan.lifecycle, acquisition_profile=plan.acquisition_profile,
                candidates=plan.candidates, suggested_regions=plan.suggested_regions,
                preprocessing_provenance=plan.preprocessing_provenance,
            )
        return build_analysis_plan_draft(
            lifecycle="regions_selected", acquisition_profile=plan.acquisition_profile,
            candidates=plan.candidates, selected_regions=plan.selected_regions,
            suggested_regions=plan.suggested_regions if isinstance(plan, AnalysisPlanDraft) else (),
            preprocessing_provenance=plan.preprocessing_provenance,
        )
    regions = {region.region_id: region for region in plan.selected_regions}
    if not any(
        recommendation.region_id in regions
        and _uses_outdated_fixed_count_assessment(
            recommendation, len(regions[recommendation.region_id].candidate_ids)
        )
        for recommendation in plan.recommendations
    ):
        return plan
    if isinstance(plan, AnalysisPlanDraft):
        _validate_draft_structure(
            plan, check_hash=True, allow_outdated_assessment_policy=True,
        )
        suggestions = plan.suggested_regions
    else:
        _validate_resolved_plan_structure(plan, allow_outdated_assessment_policy=True)
        suggestions = ()
    return build_analysis_plan_draft(
        lifecycle="regions_selected",
        acquisition_profile=plan.acquisition_profile,
        candidates=plan.candidates,
        suggested_regions=suggestions,
        selected_regions=plan.selected_regions,
        preprocessing_provenance=plan.preprocessing_provenance,
    )




def resolve_analysis_plan(draft: AnalysisPlanDraft) -> ResolvedAnalysisPlan:
    _validate_draft_structure(
        draft, check_hash=True, allow_outdated_assessment_policy=draft.schema_version == 1,
    )
    if draft.lifecycle not in {"assessed", "awaiting_decisions"}:
        raise ValueError("Draft lifecycle is not eligible for promotion.")
    if not draft.selected_regions:
        raise ValueError("Promotion requires selected regions.")
    if len(draft.partial_decisions) != len(draft.selected_regions):
        raise ValueError("Promotion requires exactly one final decision per selected region.")
    resolved = ResolvedAnalysisPlan(
        schema_version=draft.schema_version,
        acquisition_profile=draft.acquisition_profile,
        candidates=draft.candidates,
        selected_regions=draft.selected_regions,
        recommendations=draft.recommendations,
        final_decisions=draft.partial_decisions,
        preprocessing_provenance=draft.preprocessing_provenance,
        content_sha256="",
    )
    resolved = replace(resolved, content_sha256=analysis_plan_content_sha256(resolved))
    return validate_archived_analysis_plan(resolved) if draft.schema_version == 1 else validate_resolved_analysis_plan(resolved)


def replace_migration_baseline(
    draft: AnalysisPlanDraft,
    baseline: BaselineSpec,
    *,
    challengers: BaselineChallengeSpec | None = None,
) -> AnalysisPlanDraft:
    validate_analysis_plan_draft(draft)
    if draft.lifecycle != "needs_baseline_review":
        raise ValueError("Baseline replacement requires needs_baseline_review lifecycle.")
    if baseline.method == "endpoint" and baseline.parameters == ():
        baseline = replace(baseline, parameters=freeze_json_mapping({}))
    if baseline.method not in {"iarpls", "arpls", "endpoint"}:
        raise ValueError("Reviewed baseline must be iarpls, arpls, or endpoint.")
    if challengers is None:
        challengers = BaselineChallengeSpec(
            enabled=False,
            methods=(),
            center_drift_cm1=1.0,
            width_relative_drift=0.25,
            count_mismatch_is_sensitive=True,
        )
    replacement_discovery = replace(
        draft.acquisition_profile.discovery,
        baseline=baseline,
        challengers=challengers,
    )
    replacement_profile = derive_acquisition_profile(
        draft.acquisition_profile,
        discovery=replacement_discovery,
    )
    provenance = _thaw_frozen_json(draft.preprocessing_provenance)
    assert isinstance(provenance, dict)
    provenance["baseline_review"] = {
        "from": "asls",
        "to": baseline.method,
        "profile_sha256": acquisition_profile_sha256(replacement_profile),
    }
    return build_analysis_plan_draft(
        lifecycle="needs_discovery",
        acquisition_profile=replacement_profile,
        preprocessing_provenance=provenance,
    )
