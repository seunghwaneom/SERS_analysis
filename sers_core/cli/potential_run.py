"""Dispatch reviewed potential-response runs and exports."""
from __future__ import annotations

import argparse
from concurrent.futures import CancelledError
from pathlib import Path
from typing import Callable, Mapping

from sers_core.types import CancelCheck

from .contracts import CLIOutcome, CLIUsageError, ensure_project_on_path
from .potential_options import (
    _potential_settings_window,
    _preflight_potential_response_targets,
    _preflight_potential_response_task,
    _print_potential_response_summary,
)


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
    from sers_core.io import InputAdmissionError
    from sers_core.potential_response_inputs import (
        PotentialResponseInputError,
        load_potential_response_records,
    )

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
    assert settings is not None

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
