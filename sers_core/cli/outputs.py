"""Check staged destinations and publish the plan and diagnostics together."""
from __future__ import annotations

import argparse
import json
import os
import shutil
from dataclasses import asdict
from pathlib import Path
from typing import Any, cast

from sers_core.types import AnalysisResult, CancelCheck

from .contracts import CLIOutcome, CLIUsageError, json_safe
from .extra_search import _preflight_extra_search


def _staged_outcome_exit_code(
    result,
    analysis_plan,
    *,
    discover_only: bool,
) -> int:
    if result is None:
        return (
            3
            if getattr(analysis_plan, "lifecycle", None)
            == "needs_baseline_review"
            else 0
        )
    if result.draft is None:
        return 0
    draft = result.draft
    if discover_only and draft.lifecycle == "discovered":
        return 0
    if draft.lifecycle in {"needs_baseline_review", "awaiting_decisions"}:
        return 3
    if draft.lifecycle == "assessed":
        return 3
    if draft.lifecycle == "discovered":
        return 4
    return 3


def _preflight_staged_targets(args: argparse.Namespace) -> None:
    paths = [
        Path(value).expanduser().resolve()
        for name in ("write_analysis_plan", "save_diagnostics", "report_output")
        if (value := getattr(args, name, None))
    ]
    sidecar_path = _preflight_extra_search(args)
    if sidecar_path is not None:
        paths.append(sidecar_path)
    keys = [os.path.normcase(str(path)) for path in paths]
    if len(keys) != len(set(keys)):
        raise CLIUsageError("Analysis plan, diagnostics and report targets must be distinct paths.")
    for path in paths:
        if path.exists():
            raise CLIUsageError(f"Output target already exists; choose a new path: {path}")
        if any(other != path and other in path.parents for other in paths):
            raise CLIUsageError("Output targets must not contain one another.")
        if any(parent.exists() and not parent.is_dir() for parent in path.parents):
            raise CLIUsageError(f"Output target parent is not a directory: {path}")


def _serialize_staged_outputs(
    args: argparse.Namespace,
    outcome: CLIOutcome,
    *,
    cancel_check: CancelCheck | None,
) -> None:
    from sers_core.scenarios import analysis_plan_to_dict

    serialized: list[tuple[Path, str]] = []
    if args.write_analysis_plan:
        if outcome.analysis_plan is None:
            raise CLIUsageError(
                "--write-analysis-plan requested but no analysis plan was produced."
            )
        path = Path(args.write_analysis_plan).expanduser().resolve()
        text = json.dumps(
            analysis_plan_to_dict(outcome.analysis_plan),
            ensure_ascii=False,
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
        serialized.append((path, text))
    if args.save_diagnostics:
        diagnostics = (
            {}
            if outcome.result is None
            else dict(getattr(outcome.result, "diagnostics", {}))
        )
        payload = {
            "analysis_type": "nir",
            "exit_code": outcome.exit_code,
            "run_spec": (
                None
                if outcome.run_spec is None
                else json_safe(asdict(outcome.run_spec))
            ),
            "analysis_plan_sha256": getattr(
                outcome.analysis_plan,
                "content_sha256",
                None,
            ),
            "diagnostics": json_safe(diagnostics),
        }
        text = json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
        serialized.append(
            (Path(args.save_diagnostics).expanduser().resolve(), text)
        )
    if not serialized:
        return
    target_keys = [os.path.normcase(str(path)) for path, _ in serialized]
    if len(target_keys) != len(set(target_keys)):
        raise CLIUsageError(
            "Analysis plan and diagnostics targets must be distinct paths."
        )
    if cancel_check is not None:
        cancel_check()

    temporary_paths: dict[Path, Path] = {}
    backup_paths: dict[Path, Path] = {}
    originally_existed: set[Path] = set()
    published: list[Path] = []
    try:
        for index, (path, text) in enumerate(serialized):
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_name(f".{path.name}.staged.tmp")
            backup = path.with_name(f".{path.name}.staged.{index}.bak")
            temporary.write_text(text, encoding="utf-8")
            temporary_paths[path] = temporary
            backup_paths[path] = backup
        for path, _ in serialized:
            if path.exists():
                originally_existed.add(path)
                shutil.copy2(path, backup_paths[path])
        for path, _ in serialized:
            temporary_paths[path].replace(path)
            published.append(path)
    except BaseException:
        rollback_error: OSError | None = None
        for path in reversed(published):
            try:
                if path in originally_existed:
                    backup_paths[path].replace(path)
                else:
                    path.unlink(missing_ok=True)
            except OSError as exc:
                rollback_error = rollback_error or exc
        for artifact in (*temporary_paths.values(), *backup_paths.values()):
            try:
                artifact.unlink(missing_ok=True)
            except OSError:
                pass
        if rollback_error is not None:
            raise RuntimeError(
                "Analysis publication failed and rollback was incomplete."
            ) from rollback_error
        raise
    for artifact in (*temporary_paths.values(), *backup_paths.values()):
        artifact.unlink(missing_ok=True)


def publish_report(destination: str | None, result: Any) -> None:
    if not destination:
        return
    if result is None or getattr(result, "plan", None) is None or getattr(result, "draft", None) is not None:
        raise CLIUsageError("--report-output requires a resolved final result.")
    from sers_core.reporting import write_report_manifest

    write_report_manifest(cast(AnalysisResult, result), destination)
    print(f"RESOLVED_REPORT: {Path(destination) / 'summary_manifest.json'}")
