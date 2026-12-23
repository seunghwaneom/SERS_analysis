"""Bind NIR inputs and overrides to the requested analysis plan."""
from __future__ import annotations

import argparse
import json
from typing import Sequence, cast

from sers_core.run_spec import NIRRunSpec
from sers_core.types import AcquisitionProfileSourceKind, AnalysisPlanDraft, ResolvedAnalysisPlan

from .contracts import NIR_SPEED_PROFILES, CLIUsageError
from .plan_runtime import (
    _build_staged_spec,
    _staged_plan_fitting_value,
    _staged_plan_provenance,
    _staged_plan_runtime_settings,
    _staged_provenance_for_spec,
)
from .profile_options import (
    _parse_staged_challengers,
    _resolve_new_staged_profile,
    _staged_baseline_for_method,
)


def resolve_staged_nir_request(
    args: argparse.Namespace,
    *,
    source_paths: Sequence[str],
) -> tuple[NIRRunSpec, AnalysisPlanDraft | ResolvedAnalysisPlan | None]:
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

    if isinstance(plan, AnalysisPlanDraft) and plan.lifecycle == "needs_baseline_review":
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
            profile_source_kind=cast(
                AcquisitionProfileSourceKind,
                str(settings["profile_source_kind"]),
            ),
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
