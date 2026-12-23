"""Resolve baseline alternatives and command-line profile overrides."""
from __future__ import annotations

import argparse
import importlib
from dataclasses import replace
from typing import Literal, cast

from sers_core.types import AcquisitionProfile, AcquisitionProfileSourceKind

from .contracts import NIR_SPEED_PROFILES, CLIUsageError, MissingProviderError
from .profile_loader import _load_staged_acquisition_profile, _thaw_staged_json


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
    allowed_order: tuple[Literal["iarpls", "rolling_ball", "snip"], ...] = (
        "iarpls",
        "rolling_ball",
        "snip",
    )
    unknown = sorted(set(requested) - set(allowed_order))
    if unknown:
        raise CLIUsageError(
            f"Unsupported baseline challengers: {', '.join(unknown)}."
        )
    if len(requested) != len(set(requested)):
        raise CLIUsageError("Baseline challengers must be unique.")
    methods = cast(
        tuple[Literal["iarpls", "rolling_ball", "snip"], ...],
        tuple(method for method in allowed_order if method in requested),
    )
    return BaselineChallengeSpec(
        enabled=bool(methods),
        methods=methods,
        center_drift_cm1=current.center_drift_cm1,
        width_relative_drift=current.width_relative_drift,
        count_mismatch_is_sensitive=current.count_mismatch_is_sensitive,
    )


def _resolve_new_staged_profile(
    args: argparse.Namespace,
) -> tuple[AcquisitionProfile, AcquisitionProfileSourceKind, str]:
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
