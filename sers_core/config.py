from __future__ import annotations

from dataclasses import dataclass, field, fields, is_dataclass, replace
from math import isfinite
from numbers import Real
from typing import Any, Iterable, Literal, Mapping, Sequence, Tuple

import numpy as np
from scipy.special import gammaincc

from .types import (
    ANALYSIS_PLAN_SCHEMA_VERSION,
    AcquisitionProfile,
    AcquisitionProfileSourceKind,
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
    _canonical_json_value,
    _FrozenJsonArray,
    _is_frozen_json_mapping,
    is_numerically_recoverable,
)


BUILT_IN_ACQUISITION_PROFILE_ID = "nir-cn-v1"
STABLE_ACQUISITION_PROFILE_ID = "nir-cn-stable-v2"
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
    ) -> None:
        self.reason_code = reason_code
        self.proposal = proposal
        self.candidate_ids = candidate_ids
        self.region_ids = region_ids
        message = (
            "선택한 후보는 이미 피팅 영역에 들어 있습니다."
            if reason_code == "duplicate"
            else "새 피팅 영역이 기존 피팅 영역과 겹칩니다. 한 영역으로 묶기를 선택하세요."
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
                    region_ids=((other.region_id,) if other in retained
                                else (other.region_id, region.region_id)),
                )


def _thaw_frozen_json(value: object) -> object:
    return _canonical_json_value(value)


def _semantic_value(value: object, *, omit_plan_hash: bool = False) -> object:
    if isinstance(value, np.ndarray):
        return _semantic_value(value.tolist(), omit_plan_hash=omit_plan_hash)
    if is_dataclass(value):
        result: dict[str, object] = {}
        for item in fields(value):
            if item.name == "candidate_filter_cm1" and getattr(value, item.name) is None:
                continue
            if omit_plan_hash and item.name in {"content_sha256", "decided_at"}:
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
                item[0]: _semantic_value(item[1], omit_plan_hash=omit_plan_hash)
                for item in value
            }
        return [_semantic_value(item, omit_plan_hash=omit_plan_hash) for item in value]
    if isinstance(value, list):
        return [_semantic_value(item, omit_plan_hash=omit_plan_hash) for item in value]
    if isinstance(value, Mapping):
        return {
            str(key): _semantic_value(item, omit_plan_hash=omit_plan_hash)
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
    baseline = BaselineSpec(
        method="arpls",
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
    if baseline.method == "arpls":
        required = {"lam", "tol", "max_iter", "diff_order"}
        stability = {
            "stability_comparison_max_iter",
            "stability_max_difference_noise_ratio",
        }
        if keys not in {frozenset(required), frozenset(required | stability)}:
            raise ValueError(
                "arpls baseline parameters must be lam/tol/max_iter/diff_order "
                "with both optional stability policy parameters."
            )
        _validate_numeric_parameter("arpls", parameters, "lam")
        _validate_numeric_parameter("arpls", parameters, "tol")
        if stability.issubset(keys):
            _validate_numeric_parameter(
                "arpls", parameters, "stability_comparison_max_iter", integer=True,
            )
            _validate_numeric_parameter(
                "arpls", parameters, "stability_max_difference_noise_ratio",
            )
            if (
                parameters["max_iter"] != 200
                or parameters["stability_comparison_max_iter"] != 400
                or float(parameters["stability_max_difference_noise_ratio"]) != 0.1
            ):
                raise ValueError(
                    "arpls output stability policy requires fixed 200/400 iterations "
                    "and a 0.1 noise-sigma maximum difference."
                )
    else:
        full = {"lam", "p", "max_iter", "tol", "diff_order"}
        legacy_review = {"lam", "tol", "max_iter", "diff_order"}
        if frozenset(keys) not in {frozenset(full), frozenset(legacy_review)}:
            raise ValueError("asls baseline parameters are incomplete.")
        _validate_numeric_parameter("asls", parameters, "lam")
        if "p" in parameters:
            _validate_numeric_parameter("asls", parameters, "p", probability=True)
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
    elif baseline.method in {"arpls", "asls"}:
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
    if challengers.enabled and baseline.method != "arpls":
        raise ValueError(f"{baseline.method} baseline cannot enable challengers.")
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
    payload = _semantic_value(plan, omit_plan_hash=True)
    assert isinstance(payload, dict)
    return canonical_sha256({"artifact_type": artifact_type, **payload})


def _validate_unique(name: str, values: list[str]) -> None:
    if len(values) != len(set(values)):
        raise ValueError(f"duplicate {name} ID.")

_CANDIDATE_FLAGS = {
    "edge",
    "plateau",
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
    if chosen is None or not chosen.eligible:
        raise ValueError(f"Choice {chosen_choice_id!r} must be assessed and eligible.")
    alternatives = tuple(
        item.aicc for item in recommendation.assessments
        if item.choice != chosen.choice and item.eligible
        and item.aicc is not None and isfinite(item.aicc)
    )
    delta = "unavailable"
    if chosen.aicc is not None and isfinite(chosen.aicc) and alternatives:
        difference = round(chosen.aicc - min(alternatives), 2)
        delta = f"{difference if difference else 0.0:+.2f}"
    flags = set(chosen.rejection_reasons)
    if chosen.fit_status not in {None, "fit_success"}:
        flags.add(f"fit_status={chosen.fit_status}")
    flag_text = ",".join(sorted(flags)) or "none"
    digest = recommendation.assessment_input_sha256
    hash8 = digest[:8] if digest is not None else "unavailable"
    return (
        f"auto-v1; {provenance}; chosen {chosen_choice_id} ({recommendation.status}); "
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


def _decision_is_supported(
    decision: FinalRegionDecision,
    recommendation: ComponentRecommendation,
    *,
    selected_peak_count: int,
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
) -> None:
    actual = tuple(
        (assessment.choice.family, assessment.choice.component_count)
        for assessment in recommendation.assessments
    )
    if recommendation.status not in {"recommended", "ambiguous", "no_eligible_model"}:
        raise ValueError(f"Unsupported recommendation status: {recommendation.status!r}.")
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
        if selected_peak_count < 1:
            raise ValueError(
                "Peak selection must contain at least one candidate before assessment."
            )
        if recommendation.assessment_input_sha256 is None:
            raise ValueError(
                "A ready peak-first recommendation requires an exact assessment hash."
            )
        if legacy_component_count is not None and not (
            1 <= legacy_component_count <= selected_peak_count
        ):
            raise ValueError("Requested component count exceeds the selected candidate pool.")
        counts = (
            range(1, selected_peak_count + 1)
            if legacy_component_count is None
            else (legacy_component_count,)
        )
        expected = tuple(
            (family, count)
            for count in counts
            for family in ("pseudo_voigt", "asymmetric_pseudo_voigt")
        )
    if actual != expected:
        raise ValueError(
            "Recommendation assessments must compare every supported component count "
            "in the selected candidate pool and both model families. Reassess the selected region."
        )
    for assessment in recommendation.assessments:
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
    if draft.schema_version != ANALYSIS_PLAN_SCHEMA_VERSION:
        raise ValueError("AnalysisPlanDraft.schema_version must be 1.")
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
        ):
            raise ValueError(
                "Every partial decision must select an exact-hash globally eligible "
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
) -> AnalysisPlanDraft:
    frozen_provenance = (
        preprocessing_provenance
        if isinstance(preprocessing_provenance, tuple)
        else freeze_json_mapping(preprocessing_provenance)
    )
    draft = AnalysisPlanDraft(
        schema_version=1,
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
    return validate_analysis_plan_draft(draft)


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


def _widened_no_eligible_region_bounds(
    draft: AnalysisPlanDraft,
    region: SelectedRegion,
) -> tuple[float, float] | None:
    assert draft.candidates is not None
    domain_low, domain_high = draft.candidates.search_range_cm1
    low, high = region.bounds_cm1
    step = draft.acquisition_profile.region_search.step_cm1
    widened_low = low - step
    widened_high = high + step
    if widened_low < domain_low or widened_high > domain_high:
        return None
    return widened_low, widened_high


def _iterative_refit_requests(
    provenance: FrozenJsonMap | Mapping[str, object],
    region_id: str,
) -> list[dict[str, object]]:
    values = _thaw_frozen_json(provenance)
    if not isinstance(values, dict):
        return []
    iterative = values.get("iterative_refit")
    regions = iterative.get("regions") if isinstance(iterative, dict) else None
    requests = regions.get(region_id) if isinstance(regions, dict) else None
    if not isinstance(requests, list):
        return []
    return [item for item in requests if isinstance(item, dict)]


def iterative_refit_request(
    draft: AnalysisPlanDraft,
    region_id: str,
) -> dict[str, object] | None:
    region = next(
        (item for item in draft.selected_regions if item.region_id == region_id),
        None,
    )
    if region is None:
        return None
    expected_bounds = list(region.bounds_cm1)
    expected_candidates = list(region.candidate_ids)
    return next(
        (
            request
            for request in reversed(
                _iterative_refit_requests(draft.preprocessing_provenance, region_id)
            )
            if request.get("bounds_cm1") == expected_bounds
            and request.get("candidate_ids") == expected_candidates
        ),
        None,
    )


def iterative_refit_max_rounds(
    provenance: FrozenJsonMap | Mapping[str, object],
    region: SelectedRegion,
) -> int:
    requests = _iterative_refit_requests(provenance, region.region_id)
    expected_bounds = list(region.bounds_cm1)
    expected_candidates = list(region.candidate_ids)
    return 6 if any(
        request.get("bounds_cm1") == expected_bounds
        and request.get("candidate_ids") == expected_candidates
        and request.get("requested_max_rounds") == 6
        for request in requests
    ) else 3


def can_iterative_refit_region(
    draft: AnalysisPlanDraft,
    region_id: str,
) -> bool:
    if draft.lifecycle not in {"assessed", "awaiting_decisions"}:
        return False
    region = next(
        (item for item in draft.selected_regions if item.region_id == region_id),
        None,
    )
    recommendation = next(
        (item for item in draft.recommendations if item.region_id == region_id),
        None,
    )
    if region is None or not region.candidate_ids or recommendation is None:
        return False
    request = iterative_refit_request(draft, region_id)
    return (
        recommendation.status == "no_eligible_model"
        and recommendation.assessment_operation == "ready"
        and recommendation.assessment_input_sha256 is not None
        and any(is_numerically_recoverable(item) for item in recommendation.assessments)
        and not (request is not None and bool(request.get("attempts")))
    )


def iterative_refit_region(
    draft: AnalysisPlanDraft,
    region_id: str,
) -> AnalysisPlanDraft:
    validate_analysis_plan_draft(draft)
    if draft.lifecycle not in {"assessed", "awaiting_decisions"}:
        raise ValueError("Assess models before requesting an iterative refit.")
    region = next(
        (item for item in draft.selected_regions if item.region_id == region_id),
        None,
    )
    if region is None:
        raise ValueError("Choose a region present in the assessment.")
    recommendation = next(
        (item for item in draft.recommendations if item.region_id == region_id),
        None,
    )
    if recommendation is None or recommendation.status != "no_eligible_model":
        raise ValueError("Choose a region with no eligible model before iterative refit.")
    if not region.candidate_ids:
        raise ValueError("Iterative refit requires selected peak candidates.")
    if recommendation.assessment_operation != "ready" or recommendation.assessment_input_sha256 is None:
        raise ValueError("Iterative refit requires a completed exact-input assessment.")
    if not any(is_numerically_recoverable(item) for item in recommendation.assessments):
        raise ValueError("Iterative refit requires a numerical rejection.")
    matching = iterative_refit_request(draft, region_id)
    if matching is not None and matching.get("attempts"):
        raise ValueError("A completed iterative refit already exists for this region scope.")

    provenance = _thaw_frozen_json(draft.preprocessing_provenance)
    assert isinstance(provenance, dict)
    iterative = provenance.setdefault("iterative_refit", {
        "schema": "sers-iterative-refit/v1",
        "policy": "same_range_rounds_4_to_6/v1",
        "regions": {},
    })
    regions = iterative.setdefault("regions", {})
    requests = regions.setdefault(region_id, [])
    requests.append({
        "bounds_cm1": region.bounds_cm1,
        "candidate_ids": region.candidate_ids,
        "requested_max_rounds": 6,
        "requested_from": {
            "assessment_input_sha256": recommendation.assessment_input_sha256,
            "rejection_reasons": {
                f"{item.choice.family}_{item.choice.component_count}": item.rejection_reasons
                for item in recommendation.assessments
            },
        },
        "attempts": [],
    })
    return build_analysis_plan_draft(
        lifecycle="regions_selected",
        acquisition_profile=draft.acquisition_profile,
        candidates=draft.candidates,
        suggested_regions=draft.suggested_regions,
        selected_regions=draft.selected_regions,
        preprocessing_provenance=provenance,
    )


def can_widen_no_eligible_region(
    draft: AnalysisPlanDraft,
    region_id: str,
) -> bool:
    if (
        draft.lifecycle not in {"assessed", "awaiting_decisions"}
        or draft.candidates is None
    ):
        return False
    recommendation = next(
        (item for item in draft.recommendations if item.region_id == region_id),
        None,
    )
    region = next(
        (item for item in draft.selected_regions if item.region_id == region_id),
        None,
    )
    return (
        recommendation is not None
        and recommendation.status == "no_eligible_model"
        and region is not None
        and _widened_no_eligible_region_bounds(draft, region) is not None
    )


def widen_no_eligible_region(
    draft: AnalysisPlanDraft,
    region_id: str,
) -> AnalysisPlanDraft:
    validate_analysis_plan_draft(draft)
    if draft.lifecycle not in {"assessed", "awaiting_decisions"}:
        raise ValueError("Assess models before widening an ineligible region.")
    if draft.candidates is None:
        raise ValueError("Candidate evidence is required before widening a region.")
    recommendation = next(
        (item for item in draft.recommendations if item.region_id == region_id),
        None,
    )
    if recommendation is None or recommendation.status != "no_eligible_model":
        raise ValueError("Choose a region with no eligible model before widening it.")
    region = next(
        (item for item in draft.selected_regions if item.region_id == region_id),
        None,
    )
    if region is None:
        raise ValueError("Choose a region present in the assessment.")
    widened_bounds = _widened_no_eligible_region_bounds(draft, region)
    if widened_bounds is None:
        raise ValueError(
            "The selected region cannot be widened on both sides within the "
            "discovered data range."
        )
    rationale_suffix = " Range widened after no eligible model."
    widened_region = replace(
        region,
        bounds_cm1=widened_bounds,
        rationale=(
            region.rationale
            if rationale_suffix.strip() in region.rationale
            else f"{region.rationale}{rationale_suffix}"
        ),
    )
    selected_regions = tuple(
        widened_region if item.region_id == region_id else item
        for item in draft.selected_regions
    )
    return build_analysis_plan_draft(
        lifecycle="regions_selected",
        acquisition_profile=draft.acquisition_profile,
        candidates=draft.candidates,
        suggested_regions=draft.suggested_regions,
        selected_regions=selected_regions,
        preprocessing_provenance=draft.preprocessing_provenance,
    )


def can_accept_recommended_decisions(draft: AnalysisPlanDraft) -> bool:
    return (
        draft.lifecycle == "assessed"
        and bool(draft.selected_regions)
        and not draft.partial_decisions
        and draft.acquisition_profile.region_search.selection_policy == "automatic"
        and len(draft.recommendations) == len(draft.selected_regions)
        and all(
            recommendation.status == "recommended"
            and recommendation.recommendation is not None
            for recommendation in draft.recommendations
        )
    )


def accept_recommended_decisions(
    draft: AnalysisPlanDraft,
    *,
    decided_by: str | None,
) -> AnalysisPlanDraft:
    validate_analysis_plan_draft(draft)
    if not can_accept_recommended_decisions(draft):
        raise ValueError(
            "Automatic acceptance requires an assessed automatic draft with "
            "one unambiguous recommendation per selected region and no saved decisions."
        )
    recommendations = {
        recommendation.region_id: recommendation
        for recommendation in draft.recommendations
    }
    decisions_list: list[FinalRegionDecision] = []
    for region in draft.selected_regions:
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
    if plan.schema_version != ANALYSIS_PLAN_SCHEMA_VERSION:
        raise ValueError("ResolvedAnalysisPlan.schema_version must be 1.")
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
        ):
            raise ValueError(
                "Final decision must select an exact-hash globally eligible assessment "
                "within the selected candidate pool; overrides require a reason."
            )
    return plan


def validate_resolved_analysis_plan(plan: ResolvedAnalysisPlan) -> ResolvedAnalysisPlan:
    return _validate_resolved_plan_structure(plan)


def validate_archived_analysis_plan(
    plan: AnalysisPlanDraft | ResolvedAnalysisPlan,
) -> AnalysisPlanDraft | ResolvedAnalysisPlan:
    """Authenticate an immutable archive without migrating its assessment policy."""
    if isinstance(plan, AnalysisPlanDraft):
        return _validate_draft_structure(
            plan, check_hash=True, allow_outdated_assessment_policy=True,
        )
    return _validate_resolved_plan_structure(
        plan, allow_outdated_assessment_policy=True,
    )


def _reset_outdated_assessment_policy(
    plan: AnalysisPlanDraft | ResolvedAnalysisPlan,
) -> AnalysisPlanDraft | ResolvedAnalysisPlan:
    """Authenticate old fixed-count artifacts before requiring a fresh assessment."""
    if _legacy_requested_component_count(plan.preprocessing_provenance) is not None:
        return plan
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
    _validate_draft_structure(draft, check_hash=True)
    if draft.lifecycle not in {"assessed", "awaiting_decisions"}:
        raise ValueError("Draft lifecycle is not eligible for promotion.")
    if not draft.selected_regions:
        raise ValueError("Promotion requires selected regions.")
    if len(draft.partial_decisions) != len(draft.selected_regions):
        raise ValueError("Promotion requires exactly one final decision per selected region.")
    resolved = ResolvedAnalysisPlan(
        schema_version=1,
        acquisition_profile=draft.acquisition_profile,
        candidates=draft.candidates,
        selected_regions=draft.selected_regions,
        recommendations=draft.recommendations,
        final_decisions=draft.partial_decisions,
        preprocessing_provenance=draft.preprocessing_provenance,
        content_sha256="",
    )
    resolved = replace(resolved, content_sha256=analysis_plan_content_sha256(resolved))
    return validate_resolved_analysis_plan(resolved)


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
    if baseline.method not in {"arpls", "endpoint"}:
        raise ValueError("Reviewed baseline must be arpls or endpoint.")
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
