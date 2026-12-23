"""Print the staged analysis status and reproducible next action."""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path
from typing import Sequence

from .contracts import PROJECT_DIR, CLIOutcome
from .summary_labels import warning_text


def _print_staged_summary(args: argparse.Namespace, outcome: CLIOutcome) -> None:
    from sers_core.candidate_discovery import decode_baseline_execution

    plan = outcome.analysis_plan
    result = outcome.result
    diagnostics = getattr(result, "diagnostics", {})
    lifecycle = getattr(plan, "lifecycle", "unavailable")
    sources = tuple(getattr(outcome.run_spec, "source_paths", ()))
    regions = tuple(getattr(plan, "selected_regions", ()))
    recommendations = {item.region_id: item for item in getattr(plan, "recommendations", ())}
    decisions = {
        item.region_id: item
        for item in getattr(plan, "final_decisions", getattr(plan, "partial_decisions", ()))
    }
    paths = {
        name: str(Path(value).expanduser().resolve()) if value else None
        for name, value in (
            ("plan_path", getattr(args, "write_analysis_plan", None)),
            ("diagnostics_path", getattr(args, "save_diagnostics", None)),
            ("report_path", getattr(args, "report_output", None)),
        )
    }
    shown = regions[:8] if paths["plan_path"] else regions
    candidates = getattr(plan, "candidates", None)
    warnings = tuple(
        value for value in getattr(candidates, "warnings", ())
        if not value.startswith("baseline_execution:")
    )

    def emit(prefix: str, **fields: object) -> None:
        print(prefix + ": " + json.dumps(fields, ensure_ascii=False, sort_keys=True, allow_nan=False))
    emit(
        "STAGED_SUMMARY", lifecycle=lifecycle, exit_code=outcome.exit_code,
        source_count=len(sources),
        record_count=diagnostics.get("record_count", len(getattr(result, "raw_records", ()))),
        region_count=len(regions), shown_regions=len(shown), total_regions=len(regions),
        omitted_regions=len(regions) - len(shown),
        shown_warnings=min(3, len(warnings)), total_warnings=len(warnings),
        omitted_warnings=max(0, len(warnings) - 3),
        **{f"warning_{index + 1}": value for index, value in enumerate(warnings[:3])},
        **paths,
    )
    for region in shown:
        recommendation = recommendations.get(region.region_id)
        decision = decisions.get(region.region_id)
        choice = getattr(decision, "choice", None)
        emit(
            "STAGED_REGION", row_kind="region", region_id=region.region_id,
            status=getattr(recommendation, "status", lifecycle),
            selected_family=getattr(choice, "family", None),
            selected_component_count=getattr(choice, "component_count", None),
        )
        for assessment in getattr(recommendation, "assessments", ()):
            if assessment.fit_status == "fit_success":
                recommendation_codes = (
                    tuple(getattr(recommendation, "warning_codes", ()))
                    if assessment.choice == getattr(recommendation, "recommendation", None)
                    else ()
                )
                warning_codes = tuple(
                    dict.fromkeys(
                        tuple(getattr(assessment, "warning_codes", ()))
                        + recommendation_codes
                    )
                )
                emit(
                    "STAGED_REGION",
                    row_kind="fitted_choice",
                    region_id=region.region_id,
                    family=assessment.choice.family,
                    component_count=assessment.choice.component_count,
                    fit_status=assessment.fit_status,
                    aicc=assessment.aicc,
                    warning_codes=",".join(warning_codes),
                    warning_text=warning_text(warning_codes),
                )
    profile = getattr(plan, "acquisition_profile", None)
    if profile is not None:
        evidence = decode_baseline_execution(candidates, profile)
        for method in evidence.methods:
            emit(
                "STAGED_BASELINE", role=method.role, method=method.method, state=method.state,
                requested_count=method.requested_count, completed_count=method.completed_count,
                usable_count=method.usable_count, failure_count=method.failure_count,
            )
        if not evidence.challengers:
            emit(
                "STAGED_BASELINE", role="challenger", method=None,
                state=evidence.challenger_state,
                requested_count=0, completed_count=0, usable_count=0, failure_count=0,
            )

    if lifecycle == "awaiting_decisions":
        from sers_core.pipeline import auto_confirm_blocking_codes

        for region in regions:
            recommendation = recommendations.get(region.region_id)
            if recommendation is None:
                continue
            blocking_codes = auto_confirm_blocking_codes(recommendation)
            if not blocking_codes:
                continue
            choice = recommendation.recommendation
            print(
                "STAGED_AUTO_CONFIRM_BLOCKED: "
                + json.dumps(
                    {
                        "region_id": region.region_id,
                        "recommended_family": getattr(choice, "family", None),
                        "recommended_component_count": getattr(
                            choice, "component_count", None
                        ),
                        "blocking_codes": list(blocking_codes),
                    },
                    ensure_ascii=True,
                    separators=(",", ":"),
                )
            )

    def next_action(
        action: str,
        reason: str,
        region_id: str | None = None,
        argv: Sequence[str] | None = None,
        *,
        reason_code: str | None = None,
    ) -> None:
        fields = dict(
            action=action,
            region_id=region_id,
            plan_path=paths["plan_path"],
            reason=reason,
            runnable=argv is not None,
        )
        if reason_code is not None:
            fields["reason_code"] = reason_code
        if argv is not None:
            fields["command"] = "& " + " ".join(
                "'" + str(value).replace("'", "''") + "'" for value in argv
            )
        emit("STAGED_NEXT_ACTION", **fields)

    invalidation = diagnostics.get("assessment_invalidation_reason")
    empty_reason = diagnostics.get("region_suggestion_empty_reason")
    if lifecycle == "resolved":
        next_action("inspect_artifacts", "최종 분석이 완료되었습니다.")
    elif invalidation:
        next_action(
            "refresh_assessment",
            "평가 입력이 변경되었습니다. 현재 영역을 다시 평가하세요.",
            reason_code=str(invalidation),
        )
    elif empty_reason:
        next_action("review_range", "후보 검색 범위를 확인하세요.", reason_code=str(empty_reason))
    elif lifecycle in {"assessed", "awaiting_decisions"}:
        for region in shown:
            recommendation = recommendations.get(region.region_id)
            if recommendation is None or region.region_id in decisions:
                continue
            if recommendation.status == "fit_failed":
                next_action(
                    "reselect_region",
                    "유한한 피팅 해가 없습니다. 영역을 다시 지정하세요.",
                    region.region_id,
                    reason_code="no_finite_solution",
                )
                continue
            if paths["plan_path"] is None:
                next_action(
                    "persist_assessment",
                    "평가 결과를 유지하려면 새 --write-analysis-plan 경로로 다시 실행하세요.",
                    region.region_id,
                )
                continue
            argv = None
            choice = recommendation.recommendation
            reason = "피팅된 모델을 선택하세요. 권장 모델 외 선택에는 --decision-reason이 필요합니다."
            if recommendation.status == "review_required_no_finite_aicc":
                reason = "유한한 AICc가 없습니다. 피팅된 모델을 검토한 뒤 --decision-reason과 함께 선택하세요."
            if (
                recommendation.status == "recommended"
                and choice is not None
                and len(sources) == 1
            ):
                output = Path(paths["plan_path"])
                output = output.with_name(output.stem + ".decided.json")
                if not output.exists():
                    argv = [
                        sys.executable,
                        str(PROJECT_DIR / "SERS data analysis local.py"),
                        "--base-dir",
                        sources[0],
                        "--analysis-plan",
                        paths["plan_path"],
                        "--decide",
                        region.region_id,
                        choice.family,
                        str(choice.component_count),
                        "--write-analysis-plan",
                        str(output),
                        "--plot-scope",
                        "none",
                    ]
                    reason = "권장 모델을 수락합니다."
            next_action("decide", reason, region.region_id, argv)
    elif lifecycle == "regions_selected":
        argv = None
        if paths["plan_path"] and len(sources) == 1:
            output = Path(paths["plan_path"])
            output = output.with_name(output.stem + ".assessed.json")
            if not output.exists():
                argv = [
                    sys.executable,
                    str(PROJECT_DIR / "SERS data analysis local.py"),
                    "--base-dir",
                    sources[0],
                    "--analysis-plan",
                    paths["plan_path"],
                    "--write-analysis-plan",
                    str(output),
                    "--plot-scope",
                    "none",
                ]
        next_action("run_assessment", "선택한 영역을 평가하세요.", argv=argv)
    elif lifecycle == "discovered":
        next_action("review_range", "발견된 후보를 검토하고 영역을 지정하세요.")
    else:
        next_action("review_checkpoint", f"현재 {lifecycle} 점검 지점을 검토하세요.")
