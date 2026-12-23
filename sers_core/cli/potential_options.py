"""Validate potential-response input choices and destinations."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Mapping

import numpy as np

from .contracts import CLIUsageError
from .source_scope import normalize_analysis_type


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
        ("voltage_solver", "dense-exact"),
        ("covariance_conditioning", "column-scaled"),
        ("noise_model", "roi-first-diff-mad"),
        ("width_parametrization", "sigma"),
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
        "minimum_relative_prominence",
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
