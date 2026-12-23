"""Preflight an expanded search, retain its prior plan and record the comparison."""
from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping, cast

from sers_core.run_spec import NIRRunSpec
from sers_core.types import AnalysisPlanDraft

from .contracts import CLIUsageError
from .potential_options import _is_potential_response_task
from .source_scope import normalize_analysis_type


def _preflight_extra_search(args: argparse.Namespace) -> Path | None:
    factor = getattr(args, "extra_search", None)
    if factor is None:
        return None
    if factor < 2:
        raise CLIUsageError("--extra-search FACTOR must be at least 2.")
    if not getattr(args, "analysis_plan", None):
        raise CLIUsageError("--extra-search requires --analysis-plan.")
    if not getattr(args, "write_analysis_plan", None):
        raise CLIUsageError("--extra-search requires --write-analysis-plan.")
    prior_path = Path(args.analysis_plan).expanduser().resolve()
    output_path = Path(args.write_analysis_plan).expanduser().resolve()
    if prior_path == output_path:
        raise CLIUsageError(
            "--extra-search requires --write-analysis-plan distinct from --analysis-plan."
        )
    for name in ("decide", "region", "region_width", "fit_attempts", "fit_maxfev"):
        if getattr(args, name, None) not in (None, []):
            raise CLIUsageError(
                f"--extra-search cannot be combined with --{name.replace('_', '-')}."
            )
    if (
        getattr(args, "gui", False)
        or normalize_analysis_type(getattr(args, "analysis_type", "nir")) != "nir"
        or _is_potential_response_task(args)
        or getattr(args, "publication_phase", None) is not None
        or getattr(args, "discover_only", False)
    ):
        raise CLIUsageError("--extra-search requires the staged NIR/SERS CLI assessment.")
    sidecar_path = output_path.with_suffix(".extra-search.json")
    if sidecar_path.exists():
        raise CLIUsageError(f"--extra-search sidecar already exists: {sidecar_path}")
    return sidecar_path


def expand_search(args: argparse.Namespace, run_spec: NIRRunSpec, config: Any, requested_plan: Any):
    from sers_core.config import build_analysis_plan_draft
    from sers_core.pipeline import _staged_preprocessing_provenance

    extra_search_factor = getattr(args, "extra_search", None)
    extra_prior: tuple[AnalysisPlanDraft, str, int, int] | None = None
    if extra_search_factor is not None:
        from sers_core.scenarios import analysis_plan_to_dict

        prior_plan = requested_plan
        if not isinstance(prior_plan, AnalysisPlanDraft) or not isinstance(run_spec, NIRRunSpec):
            raise CLIUsageError(
                "--extra-search requires an assessed or awaiting_decisions AnalysisPlanDraft."
            )
        prior_fit_attempts = run_spec.fit_attempts
        prior_fit_maxfev = run_spec.fit_maxfev
        prior_plan_sha256 = hashlib.sha256(
            Path(args.analysis_plan).expanduser().resolve().read_bytes()
        ).hexdigest()
        run_spec = replace(
            run_spec,
            fit_attempts=prior_fit_attempts * extra_search_factor,
            fit_maxfev=prior_fit_maxfev * extra_search_factor,
        )
        config = replace(
            config,
            fit_attempts=run_spec.fit_attempts,
            fit_maxfev=run_spec.fit_maxfev,
            assessment_fit_attempts=run_spec.fit_attempts,
            assessment_fit_maxfev=run_spec.fit_maxfev,
        )
        extra_prior = (prior_plan, prior_plan_sha256, prior_fit_attempts, prior_fit_maxfev)
        provenance = dict(cast(
            Mapping[str, object],
            analysis_plan_to_dict(prior_plan)["preprocessing_provenance"],
        ))
        provenance["fitting"] = _staged_preprocessing_provenance(config)["fitting"]
        requested_plan = build_analysis_plan_draft(
            lifecycle=prior_plan.lifecycle,
            acquisition_profile=prior_plan.acquisition_profile,
            candidates=prior_plan.candidates,
            suggested_regions=prior_plan.suggested_regions,
            selected_regions=prior_plan.selected_regions,
            recommendations=prior_plan.recommendations,
            partial_decisions=prior_plan.partial_decisions,
            preprocessing_provenance=provenance,
        )
    return run_spec, config, requested_plan, extra_prior


def write_search_comparison(
    args: argparse.Namespace, output_plan: Any,
    extra_prior: tuple[AnalysisPlanDraft, str, int, int],
) -> None:
    extra_search_factor = args.extra_search
    from sers_core.extra_search import compare_extra_search

    if not isinstance(output_plan, AnalysisPlanDraft):
        raise CLIUsageError("--extra-search did not produce an assessed draft plan.")
    prior_plan, prior_plan_sha256, prior_fit_attempts, prior_fit_maxfev = extra_prior
    comparison = compare_extra_search(
        prior_plan,
        output_plan,
        factor=extra_search_factor,
        prior_plan_sha256=prior_plan_sha256,
        prior_fit_attempts=prior_fit_attempts,
        prior_fit_maxfev=prior_fit_maxfev,
    )
    sidecar_path = Path(args.write_analysis_plan).expanduser().resolve().with_suffix(
        ".extra-search.json"
    )
    try:
        with sidecar_path.open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(
                comparison, sort_keys=True, indent=2, allow_nan=False,
            ))
    except OSError as exc:
        raise CLIUsageError(f"Cannot write --extra-search sidecar {sidecar_path}: {exc}") from exc
    print("STAGED_EXTRA_SEARCH: " + json.dumps(
        {
            "factor": extra_search_factor,
            "fit_attempts": prior_fit_attempts * extra_search_factor,
            "fit_maxfev": prior_fit_maxfev * extra_search_factor,
            "summary": comparison["summary"],
            "sidecar_path": str(sidecar_path),
        },
        sort_keys=True, separators=(",", ":"), allow_nan=False,
    ))
