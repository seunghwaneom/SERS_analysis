"""Local SERS launcher for interactive, staged and potential-response analysis."""
from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
import traceback
from concurrent.futures import CancelledError
from pathlib import Path
from typing import Any, Callable, Sequence

import matplotlib

from sers_core.cli import (
    _CLI_LOAD_STATE,
    NIR_SPEED_PROFILES, PROJECT_DIR, UVVIS_FILE_EXTENSIONS, CLIOutcome, CLIUsageError,
    MissingProviderError, NIRSpeedProfile, UVVisRunConfig, UVVisRunResult, _apply_staged_decisions,
    _build_staged_spec, _is_potential_response_task, _load_staged_acquisition_profile,
    _merge_cli_admissions, _parse_staged_challengers, _potential_settings_window,
    _preflight_decision_mode, _preflight_extra_search, _preflight_potential_response_targets,
    _preflight_potential_response_task, _preflight_staged_targets,
    _print_potential_response_summary, _print_staged_summary, _profile_from_staged_json,
    _raise_for_implicit_nested_asc_scope, _require_staged_profile_provider,
    _resolve_new_staged_profile, _serialize_staged_outputs, _staged_arpls_baseline,
    _staged_baseline_for_method, _staged_boolean, _staged_candidate_source_paths,
    _staged_closed_object, _staged_iarpls_baseline, _staged_integer, _staged_json_object,
    _staged_nir_scope_summary, _staged_number, _staged_optional_number, _staged_outcome_exit_code,
    _staged_pair, _staged_plan_fitting_value, _staged_plan_provenance,
    _staged_plan_runtime_settings, _staged_profile_requires_pybaselines,
    _staged_provenance_for_spec, _staged_required, _staged_selected_regions, _staged_sequence,
    _staged_string, _StagedRuntimeSettings, _thaw_staged_json, dedupe_paths,
    ensure_project_on_path, find_asc_parent_counts, find_first_asc_parent, is_uvvis_file, json_safe,
    load_records_from_dirs, load_staged_acquisition_profile, load_uvvis_records_from_paths,
    make_dir_label, normalize_analysis_type, normalize_dir_path, resolve_analysis_dirs,
    resolve_analysis_paths, resolve_base_dir, resolve_staged_nir_request, run_cc_comparison,
    run_potential_response_from_args, run_uvvis_from_args, selected_base_dirs,
)
from sers_core.cli.arguments import parser_for_root
from sers_core.folder_defaults import default_data_root
from sers_core.cli.extra_search import expand_search, write_search_comparison
from sers_core.cli.fit_options import report_scope, solver_options
from sers_core.cli.launch_options import gui_arguments, launch_gui, validate_launch
from sers_core.cli.outputs import publish_report
from sers_core.cli.publication import run_publication
from sers_core.types import CancelCheck


DEFAULT_DATA_ROOT = default_data_root()
DEFAULT_NIR_DATA_ROOT = DEFAULT_DATA_ROOT
DEFAULT_UVVIS_DATA_ROOT = Path(
    os.environ.get("SERS_UVVIS_DATA_ROOT", str(DEFAULT_NIR_DATA_ROOT))
)


def build_parser() -> argparse.ArgumentParser:
    return parser_for_root(DEFAULT_DATA_ROOT)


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
    _preflight_staged_targets(args)
    _serialize_staged_outputs(args, outcome, cancel_check=cancel_check)
    publish_report(getattr(args, "report_output", None), result)
    _print_staged_summary(args, outcome)
    return outcome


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
    publication = run_publication(args, progress_callback, cancel_check)
    if publication is not None:
        return publication
    if normalize_analysis_type(getattr(args, "analysis_type", "nir")) == "uvvis":
        result, config = run_uvvis_from_args(
            args,
            run_plots=run_plots,
            cancel_check=cancel_check,
        )
        return CLIOutcome(0, result, config, None, None)

    from sers_core.config import build_analysis_plan_draft
    from sers_core.pipeline import run_analysis_on_records
    from sers_core.run_spec import nir_run_spec_to_analysis_config

    data_root = Path(args.data_root).expanduser().resolve()
    candidate_sources = _staged_candidate_source_paths(args, data_root)

    def resolve_sources(paths: tuple[str, ...]):
        spec, plan = resolve_staged_nir_request(args, source_paths=paths)
        plan = _apply_staged_decisions(args, plan)
        return spec, plan, nir_run_spec_to_analysis_config(spec, base_dir=paths[0])

    run_spec, requested_plan, config = resolve_sources(candidate_sources)
    if (
        requested_plan is not None
        and getattr(requested_plan, "lifecycle", None) == "needs_baseline_review"
    ):
        return _complete_staged_outcome(
            args, result=None, config=config, run_spec=run_spec, analysis_plan=requested_plan,
            discover_only=False, cancel_check=cancel_check,
        )

    _require_staged_profile_provider(run_spec.acquisition_profile)
    if cancel_check is not None:
        cancel_check()
    analysis_dirs = resolve_analysis_dirs(args, data_root)
    actual_sources = tuple(str(path) for path in analysis_dirs)
    if actual_sources != candidate_sources:
        run_spec, requested_plan, config = resolve_sources(actual_sources)
    run_spec, config, requested_plan, extra_prior = expand_search(args, run_spec, config, requested_plan)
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
    report_scope(records, actual_sources, dir_counts)

    active_plan = requested_plan
    if active_plan is None:
        active_plan = build_analysis_plan_draft(
            lifecycle="needs_discovery",
            acquisition_profile=run_spec.acquisition_profile,
            preprocessing_provenance=_staged_provenance_for_spec(run_spec),
        )
    options = solver_options(args, run_analysis_on_records, cli_input_admission)
    result = run_analysis_on_records(
        records,
        config,
        active_plan,
        progress_callback=progress_callback,
        cancel_check=cancel_check,
        assessment_only=extra_prior is not None,
        **options,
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
                **options,
            )
            if cancel_check is not None:
                cancel_check()

    output_plan = result.plan if result.plan is not None else result.draft
    outcome = _complete_staged_outcome(
        args, result=result, config=config, run_spec=run_spec, analysis_plan=output_plan,
        discover_only=args.discover_only, cancel_check=cancel_check,
    )
    if extra_prior is not None:
        write_search_comparison(args, output_plan, extra_prior)
    return outcome


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(argv)
    if not argv:
        args.gui = True
    try:
        backend = validate_launch(args)
        if args.gui:
            initial_task, panel_argv = gui_arguments(args)
            if panel_argv:
                return run_gui(
                    initial_task=initial_task,
                    legacy_tk=bool(args.legacy_tk),
                    panel_argv=tuple(panel_argv),
                )
            return run_gui(initial_task=initial_task, legacy_tk=bool(args.legacy_tk))
        if args.matplotlib_backend and backend is not None:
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


def run_gui(
    *,
    initial_task: str = "peak",
    legacy_tk: bool = False,
    panel_argv: Sequence[str] = (),
) -> int:
    return launch_gui(
        __name__, initial_task=initial_task, legacy_tk=legacy_tk, panel_argv=panel_argv,
    )


if __name__ == "__main__":
    raise SystemExit(main())
