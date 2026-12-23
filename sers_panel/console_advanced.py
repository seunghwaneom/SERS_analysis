"""Step-specific advanced settings and change counts for existing form widgets."""
from __future__ import annotations

from html import escape
from typing import Any

import panel as pn

from sers_core.ui_text import tr

from .console_joint import joint_controls


def _advanced_title(changed: int) -> str:
    if not changed:
        return tr("Advanced settings · all defaults", "고급 설정 · 모두 기본값")
    return tr(
        f"Advanced settings · {changed} changed from default",
        f"고급 설정 · 기본값에서 {changed}개 변경",
    )


def attach_advanced_settings(
    sections: dict[str, Any], steps: dict[str, pn.Column], css: list[str],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    def heading(label: str) -> pn.pane.HTML:
        return pn.pane.HTML(
            f'<h2 class="sers-heading">{escape(label)}</h2>', stylesheets=css
        )

    # Each existing widget has one parent. The submit/action buttons remain in
    # their numbered steps; editing an advanced input still uses its original
    # SubmitForm snapshot and workflow gate.
    advanced_rows: list[dict[str, Any]] = []
    advanced: dict[str, Any] = {}
    #: The step that owns rows built now; rows built later belong to step 5.
    owner = {"step": "source"}

    def refresh_advanced_titles() -> None:
        for key, card in advanced.items():
            # Role rows are rebuilt with their section, so count widgets once.
            changed = len({
                id(row["widget"]) for row in advanced_rows
                if row["step"] == key and row["changed"]
            })
            card.title = _advanced_title(changed)

    def advanced_row(widget: Any, description: str, default: Any, unit: str,
                     label: str | None = None) -> pn.Column:
        if label is not None:
            widget.label = label
        pane = pn.pane.HTML(stylesheets=css)
        data = {"widget": widget, "default": default, "unit": unit,
                "changed": False, "pane": pane, "step": owner["step"]}
        advanced_rows.append(data)

        def update(_event: Any = None) -> None:
            current = widget.value
            data["changed"] = (list(current) != list(default)
                               if isinstance(default, (tuple, list)) else current != default)
            shown = tr("empty", "비움") if default is None or default == "" else (
                ", ".join(map(str, default)) if isinstance(default, (list, tuple))
                else tr("yes", "예") if default is True
                else tr("no", "아니오") if default is False
                else str(default))
            pane.object = (
                f'<p class="sers-muted-note">{escape(description)} '
                f'{escape(tr("Default", "기본값"))}: {escape(shown)} · '
                f'{escape(tr("Unit", "단위"))}: {escape(unit)}'
                + (f' · {escape(tr("changed from default", "기본값에서 변경됨"))}'
                   if data["changed"] else '') + '</p>'
            )
            refresh_advanced_titles()

        widget.param.watch(update, "value")
        update()
        return pn.Column(widget, pane, stylesheets=css)

    none_unit = tr("none", "없음")
    source = sections["source"]
    summary = sections["summary"]
    potential = sections["potential"]
    source_widgets = source.form.widgets
    form_widgets = potential.form.widgets

    owner["step"] = "source"
    stage_source = pn.Column(
        advanced_row(source_widgets["relative_prominence_percent"],
                     tr("Lower values admit weaker peak candidates. Applied with Apply settings; "
                        "noise, width and repeat-detection requirements still apply.",
                        "낮추면 약한 피크 후보를 더 허용합니다. 설정 적용 시 반영되며 "
                        "잡음·폭·반복 검출 조건은 유지됩니다."),
                     5.0, "%"),
        advanced_row(source_widgets["endpoint_leveling"],
                     tr("Removes the straight endpoint slope; does not normalize intensity.",
                        "끝점 직선 기울기를 제거하며 강도 정규화는 하지 않습니다."),
                     False, none_unit),
        stylesheets=css)
    stage_fit = pn.Column(
        advanced_row(source_widgets["assessment_fit_attempts"],
                     tr("Number of optimizer starts in the screening assessment.",
                        "선별 평가의 최적화 시작점 수입니다."),
                     2, tr("starts", "시작점")),
        advanced_row(source_widgets["assessment_fit_maxfev"],
                     tr("Function-evaluation limit of the screening assessment.",
                        "선별 평가의 함수 평가 상한입니다."),
                     1200, tr("function evaluations", "함수 평가")),
        stylesheets=css)

    # Step 3 keeps the wide-region margin and the manual bounds in its region
    # builder, beside the choice that uses them, so it has no advanced card.
    cm1 = "cm⁻¹"

    owner["step"] = "potential"
    stage_joint = joint_controls(potential, form_widgets, advanced_row, css, none_unit, cm1)

    owner["step"] = "background"
    counts = tr("counts", "counts")
    stage_display = pn.Column(
        advanced_row(summary.display_select,
                     tr("Changes only how the SPOT mean is displayed.", "SPOT 평균의 표시 방식만 바꿉니다."),
                     "baseline", tr("display mode", "표시 모드")),
        advanced_row(summary.low_target,
                     tr("Target intensity at the low-wavenumber endpoint.", "낮은 파수 끝점 목표 강도입니다."),
                     300.0, counts),
        advanced_row(summary.high_target,
                     tr("Target intensity at the high-wavenumber endpoint.", "높은 파수 끝점 목표 강도입니다."),
                     150.0, counts),
        advanced_row(summary.edge_width,
                     tr("Window averaged for the endpoint targets; 0 uses one point.",
                        "끝점 목표를 평균할 창 폭이며 0은 한 점입니다."),
                     5.0, cm1),
        stylesheets=css)
    # Role rows the joint-fit section builds later belong to step 5.
    owner["step"] = "potential"

    # Each step carries its own advanced settings, collapsed. The screening
    # limits belong to the intake form, so they apply with "Apply settings".
    parts_by_step = {
        "source": (stage_source,
                   heading(tr("Model assessment limits (applied with Apply settings)",
                              "모델 피팅 평가 한도 (설정 적용 시 반영)")),
                   stage_fit),
        "background": (stage_display,),
        "potential": (stage_joint,),
    }
    for key, parts in parts_by_step.items():
        card = pn.Card(
            pn.Column(*parts, stylesheets=css),
            title=_advanced_title(0), collapsed=True,
            sizing_mode="stretch_width", stylesheets=css,
        )
        steps[key].append(card)
        advanced[key] = card
    refresh_advanced_titles()
    return advanced_rows, advanced
