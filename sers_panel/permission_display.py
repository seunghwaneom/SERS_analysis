"""Presentation of the approved, per-sweep residual permission policy."""

from html import escape
from pathlib import PurePosixPath
from typing import assert_never

from sers_core.center_permissions import CenterTrendPermission
from sers_core.ui_text import tr


def center_permission_html(permissions: tuple[CenterTrendPermission, ...]) -> str:
    """Keep each component's diagnostics visible beside its trend decision."""
    if not permissions:
        return ""
    counts = {
        state: sum(item.trend_quantification == state for item in permissions)
        for state in ("allowed", "withheld", "not_assessed")
    }
    summary = tr(
        f"Trend use: {counts['allowed']} allowed · {counts['withheld']} withheld"
        f" · {counts['not_assessed']} not assessed",
        f"추세 사용: 허용 {counts['allowed']} · 보류 {counts['withheld']}"
        f" · 미평가 {counts['not_assessed']}",
    )
    rows = []
    for item in permissions:
        match item.trend_quantification:
            case "allowed":
                trend = tr("allowed", "허용")
            case "withheld":
                trend = tr("withheld", "보류")
            case "not_assessed":
                trend = tr("not assessed", "미평가")
            case unreachable:
                assert_never(unreachable)
        center = (tr("descriptive centers allowed", "진단용 중심 사용 허용")
                  if item.center_quantification == "allowed"
                  else tr("center use withheld", "중심 사용 보류"))
        sweep = PurePosixPath(item.sweep_id.replace("\\", "/")).name
        rmse = "—" if item.residual_rmse_cm1 is None else f"{item.residual_rmse_cm1:.3g}"
        p_value = "—" if item.residual_p_value is None else f"{item.residual_p_value:.3g}"
        unit = item.spot_id if sweep == item.spot_id else f"{item.spot_id} / {sweep}"
        component_label = item.component_id.split("-peak-", 1)[0]
        label = f"{unit} · {component_label}"
        details = tr(
            f"{center} · trend {trend} · {item.distinct_voltage_count} potentials",
            f"{center} · 추세 {trend} · 전위 {item.distinct_voltage_count}개",
        ) + f" · RMSE {rmse} cm⁻¹ · p {p_value}"
        rows.append(
            '<li style="overflow-wrap:anywhere" '
            f'data-center-quantification="{item.center_quantification}" '
            f'data-trend-quantification="{item.trend_quantification}" '
            f'data-component-id="{escape(item.component_id, quote=True)}" '
            f'data-sweep-id="{escape(item.sweep_id, quote=True)}">'
            f'<strong title="{escape(item.sweep_id, quote=True)}">{escape(label)}</strong>'
            f"<br/>{escape(details)}"
            + (f"<br/>{escape(', '.join(item.reasons))}" if item.reasons else "")
            + "</li>"
        )
    rule = tr(
        "Global fit · separate SPOT/sweep/component · at least 5 applied potentials. "
        "Severe only when RMSE > 1.0 cm⁻¹ AND conditional p < 0.001. "
        "Missing covariance is not assessed; no calibrated slope approval. "
        "Diagnostics remain visible. Reviewed export keeps its own acceptance rules.",
        "Global fit · SPOT/sweep/성분별 · 인가 전위 5개 이상. "
        "RMSE > 1.0 cm⁻¹ 및 조건부 p < 0.001일 때만 심각한 이탈로 판정합니다. "
        "공분산이 없으면 미평가이며, 검증된 기울기 승인이 아닙니다. "
        "진단값은 유지하며, 검토된 내보내기에는 별도 승인 규칙을 적용합니다.",
    )
    return (
        '<div class="sers-evidence" data-center-permission-policy="residual-v1">'
        f"<p>{escape(summary)}</p><p>{escape(rule)}</p>"
        '<details open="open"><summary>'
        + escape(tr("Component and sweep diagnostics", "성분·sweep별 진단"))
        + "</summary><ul>" + "".join(rows) + "</ul></details></div>"
    )
