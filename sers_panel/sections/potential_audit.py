"""HTML rendering of stored optimizer, noise and record histories."""
from __future__ import annotations

import json
from html import escape
from typing import Any

from sers_core.ui_text import tr


def _audit_text(value: Any, *, missing: str = "unavailable") -> str:
    """Render stored evidence without changing or deriving its value."""
    if value is None:
        return missing
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(
            value, ensure_ascii=False, sort_keys=False, allow_nan=False, default=str,
        )
    return str(value)


def _audit_entry_fields(entry: Any, *, final_solution: bool = False) -> dict[str, Any]:
    """Select producer fields for a compact, ordered attempt table."""
    raw = entry if isinstance(entry, dict) else {}
    if final_solution:
        evidence = raw.get("evidence")
        evidence = evidence if isinstance(evidence, dict) else {}
        source = {**raw, **evidence}
    else:
        source = raw
    return {
        "label": source.get("start", "not recorded"),
        "noise_iteration": source.get("noise_iteration", "not recorded"),
        "noise_rho": source.get("noise_rho", "not recorded"),
        "noise_sigma": source.get("noise_sigma", "not recorded"),
        "final_noise_pass": source.get("final_noise_pass", "not recorded"),
        "success": source.get("success", "not recorded"),
        "message": source.get("optimizer_message", "not recorded"),
        "nfev": source.get("nfev", "not recorded"),
        "objective": raw.get("objective", "not recorded"),
    }


def _audit_sequence_html(
    title: str,
    values: Any,
    *,
    final_solution: bool = False,
) -> str:
    """Render one producer sequence, preserving its stored order."""
    not_recorded = tr("not recorded", "기록 없음")
    if values == "not recorded":
        return f"<p><b>{escape(title)}</b>: {escape(not_recorded)}</p>"
    if not isinstance(values, (list, tuple)):
        return (
            f"<p><b>{escape(title)}</b>: "
            f"{escape(_audit_text(values))}</p>"
        )
    if not values:
        return f"<p><b>{escape(title)}</b>: {escape(tr('recorded empty', '비어 있음으로 기록됨'))}</p>"
    rows: list[str] = []
    for entry in values:
        fields = _audit_entry_fields(entry, final_solution=final_solution)
        rows.append(
            "<tr>"
            + "".join(
                f"<td>{escape(_audit_text(fields[key], missing=not_recorded))}</td>"
                for key in (
                    "label", "noise_iteration", "noise_rho", "noise_sigma",
                    "final_noise_pass", "success",
                    "message", "nfev", "objective",
                )
            )
            + "</tr>"
        )
    headings = (
        tr("label/start", "레이블/시작점"), "noise_iteration", "noise_rho", "noise_sigma",
        "final_noise_pass", tr("success", "성공"),
        tr("message", "메시지"), "nfev", tr("stored objective", "저장 목적함수"),
    )
    header = "".join(f"<th>{escape(item)}</th>" for item in headings)
    raw = "".join(
        f"<details><summary>{escape(tr(f'producer record {index + 1}', f'생성기 기록 {index + 1}'))}</summary>"
        f"<pre>{escape(_audit_text(entry, missing=not_recorded))}</pre></details>"
        for index, entry in enumerate(values)
    )
    return (
        f"<p><b>{escape(title)}</b> · "
        + escape(tr("producer order; no ranking or counts inferred", "생성 순서 그대로 · 순위나 횟수 추론 없음"))
        + '</p><table class="sers-evidence"><thead><tr>'
        f"{header}</tr></thead><tbody>{''.join(rows)}</tbody></table>"
        f"{raw}"
    )


def _noise_history_html(values: Any) -> str:
    """Render noise updates and consistency checks, never as solve counts."""
    not_recorded = tr("not recorded", "기록 없음")
    if values == "not recorded":
        return f"<p><b>noise.history</b>: {escape(not_recorded)}</p>"
    if not isinstance(values, (list, tuple)):
        return f"<p><b>noise.history</b>: {escape(_audit_text(values))}</p>"
    if not values:
        return f"<p><b>noise.history</b>: {escape(tr('recorded empty', '비어 있음으로 기록됨'))}</p>"
    rows: list[str] = []
    raw: list[str] = []
    for entry in values:
        item = entry if isinstance(entry, dict) else {}
        iteration = item.get("iteration", not_recorded)
        kind = (
            tr("consistency check · not an independent start", "일관성 확인 · 독립 시작점 아님")
            if str(iteration).startswith("final_consistency_check_")
            else tr("noise update · not a solve count", "잡음 갱신 · 풀이 횟수 아님")
        )
        rows.append(
            "<tr>"
            + "".join(
                f"<td>{escape(_audit_text(item.get(key), missing=not_recorded))}</td>"
                for key in (
                    "iteration", "rho", "sigma", "updated_rho",
                    "updated_sigma", "delta",
                )
            )
            + f"<td>{escape(kind)}</td></tr>"
        )
        raw.append(
            f"<details><summary>{escape(tr(f'producer noise record {len(raw) + 1}', f'생성기 잡음 기록 {len(raw) + 1}'))}</summary>"
            f"<pre>{escape(_audit_text(entry, missing=not_recorded))}</pre></details>"
        )
    header = "".join(
        f"<th>{escape(item)}</th>"
        for item in (
            "iteration", "rho", "sigma", "updated_rho", "updated_sigma",
            "delta", tr("classification", "분류"),
        )
    )
    return (
        "<p><b>noise.history</b> · "
        + escape(tr("producer order; a noise iteration is not a solve count",
                    "생성 순서 그대로 · 잡음 반복은 풀이 횟수가 아닙니다"))
        + '</p><table class="sers-evidence"><thead><tr>'
        f"{header}</tr></thead><tbody>{''.join(rows)}</tbody></table>"
        + "".join(raw)
    )


def _record_context_html(row: dict[str, Any]) -> str:
    not_recorded = tr("not recorded", "기록 없음")
    context = row.get("record_context")
    ctx_title = tr("residual/native context", "잔차·원자료 문맥")
    if context == "not recorded":
        return f"<p><b>{escape(ctx_title)}</b>: {escape(not_recorded)}</p>"
    if not isinstance(context, (list, tuple)) or not context:
        return (
            f"<p><b>{escape(ctx_title)}</b>: "
            f"{escape(_audit_text(context))}</p>"
        )
    rows = []
    for item in context:
        item = item if isinstance(item, dict) else {}
        rows.append(
            "<tr>"
            + "".join(
                f"<td>{escape(_audit_text(item.get(key), missing=not_recorded))}</td>"
                for key in (
                    "record_id", "native_indices", "raw_residual",
                    "whitened_residual", "lag_pairs", "pair_diagnostics",
                )
            )
            + "</tr>"
        )
    header = "".join(
        f"<th>{escape(item)}</th>"
        for item in (
            tr("native record_id", "원자료 record_id"), "native_indices",
            tr("raw residual", "원 잔차"), tr("whitened residual", "백색화 잔차"),
            tr("lag pairs", "시차 쌍"), tr("pair diagnostics", "쌍 진단"),
        )
    )
    return (
        f"<p><b>{escape(ctx_title)}</b> · "
        + escape(tr("raw and whitened values are separate stored fields; no lag/pair diagnostics are computed",
                    "원 잔차와 백색화 값은 별도 저장 필드이며 시차·쌍 진단은 계산하지 않습니다"))
        + '</p><table class="sers-evidence"><thead><tr>'
        f"{header}</tr></thead><tbody>{''.join(rows)}</tbody></table>"
    )


def _audit_rows(row: dict[str, Any], fields: tuple[str, ...], missing: str) -> str:
    return "".join(
        f"<tr><td>{escape(field)}</td>"
        f"<td>{escape(_audit_text(row.get(field), missing=missing))}</td></tr>"
        for field in fields
    )


def _model_audit_html(rows: Any) -> str:
    """Build collapsed retained-evidence details for each model row."""
    unavailable = tr("unavailable", "없음")
    if not rows:
        return (
            '<p class="sers-muted-note">'
            + escape(tr("retained model audit: unavailable", "보존 모형 감사: 없음"))
            + "</p>"
        )
    parts: list[str] = [
        "<p><b>" + escape(tr("Stored comparison formulas", "저장된 비교 식")) + "</b>: "
        "objective = WRSS + penalty; "
        "neg2_log_likelihood = objective - penalty + logdet + n * log(2*pi). "
        + escape(tr(
            "Stored producer numbers are authoritative; this pane does not recompute scores or rank noise contexts.",
            "저장된 생성 수치가 기준이며 이 창은 점수를 재계산하거나 잡음 문맥 순위를 매기지 않습니다.",
        )) + "</p>",
        '<p class="sers-muted-note">' + escape(tr(
            "A noise iteration is not a solve count. final_consistency_check_* history entries are checks, not independent starts. Missing evidence is shown as unavailable or not recorded.",
            "잡음 반복은 풀이 횟수가 아닙니다. final_consistency_check_* 기록은 확인 단계이며 독립 시작점이 아닙니다. 누락된 근거는 없음 또는 기록 없음으로 표시합니다.",
        )) + "</p>",
    ]
    for row in rows:
        group_id = _audit_text(row.get("group_id"), missing=unavailable)
        model_id = _audit_text(row.get("model_id"), missing=unavailable)
        score_fields = (
            "wrss", "penalty", "objective", "logdet", "neg2_log_likelihood",
            "aicc", "bic", "n_points", "n_parameters",
            "information_criterion_scope",
        )
        context_fields = (
            "record_ids", "declared_window_cm1", "profile_id",
            "background", "background_method", "noise_model", "noise_rho",
            "noise_sigma", "noise_status", "noise_converged",
            "declared_noise_max_iterations", "optimizer_status", "optimizer_converged",
            "optimizer_starts_requested", "optimizer_starts_evaluated",
            "optimizer_final_noise_starts", "optimizer_continuations",
            "optimizer_total_nfev", "declared_max_nfev",
        )
        score_rows = _audit_rows(row, score_fields, unavailable)
        context_rows = _audit_rows(row, context_fields, unavailable)
        parts.append(
            f"<details><summary>{escape(group_id)} / {escape(model_id)} · "
            + escape(tr("stored model/noise/optimizer audit", "저장된 모형·잡음·최적화기 감사"))
            + "</summary>"
            '<p class="sers-muted-note">'
            + escape(tr(
                "Values below are read from this one group/model record; unrelated noise contexts are not mixed.",
                "아래 값은 이 그룹/모형 기록 하나에서 읽은 것이며 무관한 잡음 문맥을 섞지 않습니다.",
            )) + "</p>"
            f'<table class="sers-evidence"><caption>{escape(tr("stored scores and counts", "저장된 점수와 횟수"))}'
            "</caption><tbody>" + score_rows + "</tbody></table>"
            f'<table class="sers-evidence"><caption>{escape(tr("native/window/model/noise/optimizer context", "원자료·창·모형·잡음·최적화기 문맥"))}'
            "</caption><tbody>" + context_rows + "</tbody></table>"
            + _record_context_html(row)
            + _audit_sequence_html(tr("starts", "시작점 (starts)"), row.get("starts"))
            + _audit_sequence_html(tr("continuations", "연속 탐색 (continuations)"), row.get("continuations"))
            + _audit_sequence_html(
                "final_start_solutions", row.get("final_start_solutions"),
                final_solution=True,
            )
            + _noise_history_html(row.get("noise_history"))
            + "</details>"
        )
    return "".join(parts)
