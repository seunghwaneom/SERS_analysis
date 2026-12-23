"""Report admitted input counts and select solver options for the NIR pipeline."""
from __future__ import annotations

import argparse
import inspect
import json
from typing import Any, Callable, Mapping, Sequence

from .admission import _staged_nir_scope_summary
from .contracts import CLIUsageError


def report_scope(records: Sequence[Any], actual_sources: tuple[str, ...], dir_counts: Mapping[str, int]) -> None:
    if not records:
        raise CLIUsageError(
            "No readable .asc files found under selected staged NIR paths."
        )
    print(
        f"STAGED_NIR_SOURCES: {len(actual_sources)} | "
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


def solver_options(args: argparse.Namespace, run_analysis_on_records: Callable[..., Any],
                   cli_input_admission: Any) -> dict[str, Any]:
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
    return dict(
        voltage_solver=voltage_solver, covariance_conditioning=covariance_conditioning,
        width_parametrization=width_parametrization, noise_model=noise_model, **admission_kwargs,
    )
