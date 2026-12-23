"""Reconstruct runtime settings from stored preprocessing provenance."""
from __future__ import annotations

import argparse
from typing import Mapping, Sequence, TypedDict, cast

from sers_core.run_spec import NIRRunSpec, RunSpec
from sers_core.types import AcquisitionProfileSourceKind

from .contracts import CLIUsageError
from .profile_json import _staged_json_object
from .profile_loader import _thaw_staged_json


def _staged_plan_provenance(plan) -> dict[str, object]:
    provenance = _thaw_staged_json(plan.preprocessing_provenance)
    if not isinstance(provenance, dict):
        raise CLIUsageError("Analysis plan provenance is invalid.")
    return provenance


class _StagedRuntimeSettings(TypedDict):
    profile_source_kind: AcquisitionProfileSourceKind
    profile_base_id: str
    speed_profile: str
    fit_maxfev: int
    fit_attempts: int
    refinement_iterations: int
    random_seed: int
    normalization: str
    despike_enabled: bool
    despike_threshold: float
    despike_max_passes: int
    despike_max_width_cm1: float
    endpoint_leveling_enabled: bool
    endpoint_leveling_fraction: float


def _staged_plan_runtime_settings(plan) -> _StagedRuntimeSettings:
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
    return cast(_StagedRuntimeSettings, {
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
    })

def _staged_plan_fitting_value(
    plan,
    field: str,
    default: int,
) -> int:
    provenance = _staged_plan_provenance(plan)
    fitting = provenance.get("fitting")
    if not isinstance(fitting, Mapping):
        return default
    value = fitting.get(field)
    return default if value is None else cast(int, value)


def _build_staged_spec(
    args: argparse.Namespace,
    source_paths: Sequence[str],
    profile,
    *,
    profile_source_kind: AcquisitionProfileSourceKind,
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
) -> NIRRunSpec:
    from sers_core.run_spec import (
        NIRRunInputs,
        RunSpecValidationError,
        build_run_spec,
    )

    try:
        return cast(
            NIRRunSpec,
            build_run_spec("nir",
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
            ),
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
