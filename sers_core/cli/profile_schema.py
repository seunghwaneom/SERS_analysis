"""Decode the complete, versioned acquisition-profile schema."""
from __future__ import annotations

from typing import Literal, cast

from sers_core.types import AcquisitionProfile

from .contracts import CLIUsageError
from .profile_json import (
    _staged_boolean,
    _staged_closed_object,
    _staged_integer,
    _staged_json_object,
    _staged_number,
    _staged_optional_number,
    _staged_pair,
    _staged_required,
    _staged_sequence,
    _staged_string,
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
            schema_version=cast(
                Literal[1],
                _staged_integer(
                    _staged_required(profile_data, "schema_version", "acquisition profile"),
                    "acquisition_profile.schema_version",
                ),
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
                selection_policy=cast(
                    Literal["automatic", "explicit"],
                    _staged_string(
                        _staged_required(search_data, "selection_policy", "region_search"),
                        "region_search.selection_policy",
                    ),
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
                    method=cast(
                        Literal["arpls", "endpoint", "asls", "iarpls", "rolling_ball", "snip"],
                        _staged_string(_staged_required(baseline_data, "method", "baseline"), "baseline.method"),
                    ),
                    parameters=freeze_json_mapping(parameters),
                    context_pad_cm1=_staged_number(_staged_required(baseline_data, "context_pad_cm1", "baseline"), "baseline.context_pad_cm1"),
                    provider=cast(
                        Literal["pybaselines", "project_endpoint"],
                        _staged_string(_staged_required(baseline_data, "provider", "baseline"), "baseline.provider"),
                    ),
                    provider_version=_staged_string(_staged_required(baseline_data, "provider_version", "baseline"), "baseline.provider_version"),
                    irregular_grid_policy=cast(
                        Literal["uniform_baseline_interpolation"],
                        _staged_string(_staged_required(baseline_data, "irregular_grid_policy", "baseline"), "baseline.irregular_grid_policy"),
                    ),
                ),
                challengers=BaselineChallengeSpec(
                    enabled=_staged_boolean(_staged_required(challenger_data, "enabled", "challengers"), "challengers.enabled"),
                    methods=cast(
                        tuple[Literal["iarpls", "rolling_ball", "snip"], ...],
                        challenger_methods,
                    ),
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
