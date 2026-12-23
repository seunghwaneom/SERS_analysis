"""Role editors for catalogue, manual and confirmed-region bands."""
from __future__ import annotations

from html import escape
from typing import Any

import panel as pn

from sers_core import workspace_ux as ux
from sers_core.ui_text import tr

from .. import theme
from ..widgets import AccessibleCheckbox
from .potential_labels import _not_selected


class RoleRow:
    """The guided controls for one catalogue role.

    Manual identity lives here, not behind JSON: a band the candidate engine
    did not discover is named with origin=manual, its own candidate_id, its
    own bounds and a rationale. Nothing is borrowed from a nearby candidate.
    """

    def __init__(self, role: str, meaning: str, css: list[str]) -> None:
        self.role = role
        self.meaning = meaning
        self.use = AccessibleCheckbox(label=tr(f"Use {role}", f"{role} 사용"), value=False,
                                      stylesheets=css)
        # Wide enough to read "peak-<hash> · 1949.96 cm⁻¹": the reviewed
        # identity is the evidence the analyst confirms.
        self.candidate = pn.widgets.Select(
            label=tr("Candidate (ID · center cm⁻¹)", "후보 (ID · 중심 cm⁻¹)"),
            options={_not_selected(): None}, value=None,
            width=420, stylesheets=css)
        self.use_candidate_bounds = AccessibleCheckbox(
            label=tr("Use reviewed candidate bounds", "검토된 후보 bounds 사용"), value=False,
            stylesheets=css)
        self.low = pn.widgets.FloatInput(
            label=tr("Lower bound (cm⁻¹)", "하한 (cm⁻¹)"), value=None, stylesheets=css)
        self.high = pn.widgets.FloatInput(
            label=tr("Upper bound (cm⁻¹)", "상한 (cm⁻¹)"), value=None, stylesheets=css)
        self.confirmed_by = pn.widgets.TextInput(
            label=tr("Reviewer (confirmed_by)", "검토자 (confirmed_by)"), value="",
            stylesheets=css)
        self.origin = pn.widgets.Select(
            label=tr("origin", "출처 (origin)"), options=list(ux.ORIGINS), value="automatic", stylesheets=css)
        self.manual_candidate = pn.widgets.TextInput(
            label=tr("manual candidate_id (for undetected bands)",
                     "manual candidate_id (미검출 밴드용)"), value="",
            sizing_mode="stretch_width", stylesheets=css)
        self.rationale = pn.widgets.TextInput(
            label=tr("manual rationale (review rationale · required)",
                     "manual rationale (검토 근거 · 필수)"), value="",
            sizing_mode="stretch_width", stylesheets=css)
        self.center_mode = pn.widgets.Select(
            label=tr("center_mode", "중심 모드 (center_mode)"), options=list(ux.CENTER_MODES), value="linear",
            stylesheets=css)
        self.width_mode = pn.widgets.Select(
            label=tr("width_mode", "선폭 모드 (width_mode)"), options=list(ux.WIDTH_MODES), value="constant",
            stylesheets=css)

    def set_candidates(self, labels: dict[str, str]) -> None:
        options = {_not_selected(): None, **labels}
        current = self.candidate.value
        self.candidate.options = options
        self.candidate.value = current if current in options.values() else None

    def hydrate(self, values: dict[str, Any]) -> None:
        self.use.value = bool(values["use"])
        self.candidate.value = (
            values["candidate"] if values["candidate"] in self.candidate.options.values()
            else None
        )
        self.use_candidate_bounds.value = bool(values["use_candidate_bounds"])
        self.low.value = values["low"]
        self.high.value = values["high"]
        self.confirmed_by.value = str(values["confirmed_by"])
        self.origin.value = str(values["origin"])
        self.manual_candidate.value = str(values["manual_candidate"])
        self.rationale.value = str(values["rationale"])
        self.center_mode.value = str(values["center_mode"])
        self.width_mode.value = str(values["width_mode"])

    def payload(self, candidate_bounds: dict[str, Any]) -> dict[str, Any]:
        return ux.guided_band_row(
            role=self.role,
            candidate_value=self.candidate.value,
            manual_candidate=self.manual_candidate.value,
            origin=self.origin.value,
            rationale=str(self.rationale.value),
            use_candidate_bounds=bool(self.use_candidate_bounds.value),
            candidate_bounds=candidate_bounds,
            low=self.low.value, high=self.high.value,
            confirmed_by=str(self.confirmed_by.value),
            center_mode=self.center_mode.value,
            width_mode=self.width_mode.value,
        )

    def basic_layout(self, css: list[str], factory: Any = None) -> pn.Column:
        def control(widget: Any, description: str, default: Any, unit: str,
                    label: str) -> Any:
            return factory(widget, description, default, unit, label) if factory else widget

        return pn.Column(
            pn.pane.HTML(f'<p class="sers-muted-note"><b>{escape(self.role)}</b> · '
                         f'{escape(self.meaning)}</p>', stylesheets=css),
            theme.responsive_row(
                control(self.use,
                        tr("Whether to include this role.", "해당 역할을 포함할지 결정합니다."),
                        False, tr("none", "없음"), tr("Use role", "역할 사용")),
                control(self.candidate,
                        tr("Choose the ID of a reviewed candidate.",
                           "검토된 후보의 ID를 선택합니다."),
                        None, tr("candidate ID", "후보 ID"),
                        tr("Reviewed candidate", "검토 후보")),
                control(self.use_candidate_bounds,
                        tr("Use the candidate's reviewed bounds.",
                           "후보의 검토된 경계를 사용합니다."),
                        False, tr("none", "없음"),
                        tr("Use reviewed candidate bounds", "검토 후보 경계 사용")),
                sizing_mode="stretch_width", stylesheets=css,
            ),
            theme.responsive_row(
                control(self.low,
                        tr("Lower observed bound of the role.", "역할 관측 하한입니다."),
                        None, "cm⁻¹", tr("Role lower bound", "역할 하한")),
                control(self.high,
                        tr("Upper observed bound of the role.", "역할 관측 상한입니다."),
                        None, "cm⁻¹", tr("Role upper bound", "역할 상한")),
                control(self.confirmed_by, tr("Reviewer of the role.", "역할 검토자입니다."),
                        "", tr("name", "이름"), tr("Reviewer", "검토자")),
                sizing_mode="stretch_width", stylesheets=css,
            ),
            theme.responsive_row(
                control(self.origin, tr("Choose the candidate origin.", "후보 출처를 고릅니다."),
                        "automatic", tr("origin", "출처"), tr("Candidate origin", "후보 출처")),
                control(self.manual_candidate,
                        tr("Manual candidate identifier.", "수동 후보 식별자입니다."), "",
                        tr("candidate ID", "후보 ID"), tr("Manual candidate ID", "수동 후보 ID")),
                control(self.rationale,
                        tr("Review rationale for a manual assignment.",
                           "수동 지정의 검토 근거입니다."),
                        "", tr("text", "텍스트"), tr("Manual rationale", "수동 근거")),
                sizing_mode="stretch_width", stylesheets=css,
            ),
            sizing_mode="stretch_width", stylesheets=css,
        )

    def advanced_layout(self, css: list[str]) -> pn.Row:
        return theme.responsive_row(
            pn.pane.HTML(f'<p class="sers-muted-note"><b>{escape(self.role)}</b></p>',
                         stylesheets=css),
            self.center_mode, self.width_mode, stylesheets=css,
        )

    def fields(self) -> tuple[Any, ...]:
        """The controls whose values make up this role's payload."""
        return (self.use, self.candidate, self.use_candidate_bounds, self.low,
                self.high, self.confirmed_by, self.origin, self.manual_candidate,
                self.rationale)

    def joint_layout(self, css: list[str], title: str) -> pn.Column:
        """One joint-fit role as a card: its name, origin and what a reviewer sets.

        Every field stays visible whatever the origin, so no hidden value can
        reach the payload unseen.
        """
        self.use.label = tr("Include in the joint fit", "결합 피팅에 포함")
        self.origin.label = tr("Candidate origin", "후보 출처")
        self.candidate.label = tr("Reviewed candidate (ID · center cm⁻¹)",
                                  "검토 후보 (ID · 중심 cm⁻¹)")
        self.manual_candidate.label = tr("Manual candidate ID (manual origin only)",
                                         "수동 후보 ID (수동 출처일 때만)")
        self.use_candidate_bounds.label = tr("Use the candidate's reviewed bounds",
                                             "후보의 검토된 경계 사용")
        self.confirmed_by.label = tr("Reviewer (required)", "검토자 (필수)")
        self.rationale.label = tr("Rationale (required for a manual role)",
                                  "근거 (수동 역할은 필수)")
        header = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)

        def sync(_event: Any = None) -> None:
            manual = str(self.origin.value).strip().casefold() == "manual"
            origin = (tr("Manual role", "수동 역할") if manual
                      else tr("Reviewed candidate", "검토 후보"))
            header.object = (
                '<div class="sers-role-card__head">'
                f'<span class="sers-role-card__name">{escape(title)}</span>'
                f'<span class="sers-role-card__origin" '
                f'data-origin="{"manual" if manual else "automatic"}">{escape(origin)}</span>'
                f'<span class="sers-role-card__id">{escape(self.role)}</span></div>'
            )

        self.origin.param.watch(sync, "value")
        sync()
        return pn.Column(
            header,
            theme.responsive_row(self.use, self.origin, self.confirmed_by,
                   sizing_mode="stretch_width", stylesheets=css),
            theme.responsive_row(self.candidate, self.manual_candidate,
                   sizing_mode="stretch_width", stylesheets=css),
            theme.responsive_row(self.low, self.high, self.use_candidate_bounds,
                   sizing_mode="stretch_width", stylesheets=css),
            self.rationale,
            styles={
                "background": theme.COLORS["surface"],
                "border": f"1px solid {theme.COLORS['border']}",
                "border-radius": "8px",
                "padding": theme.SPACE["space-3"],
                "margin-bottom": theme.SPACE["space-2"],
                "box-sizing": "border-box",
            },
            sizing_mode="stretch_width", stylesheets=css,
        )


class CustomRoleRow(RoleRow):
    """Repeatable typed role with the same validated guided payload."""

    def __init__(self, css: list[str]) -> None:
        super().__init__("", tr("Custom role", "사용자 정의 역할"), css)
        self.role_input = pn.widgets.TextInput(
            label=tr("Role name", "역할 이름"), value="", stylesheets=css)
        self.remove_button = pn.widgets.Button(
            label=tr("Remove role", "역할 삭제"), stylesheets=css)
        self._advanced_layout: Any = None

    def basic_layout(self, css: list[str], factory: Any = None) -> pn.Column:
        layout = super().basic_layout(css, factory)
        layout.insert(0, factory(
            self.role_input, tr("Name of the custom role.", "사용자 정의 역할 이름입니다."), "",
            tr("text", "텍스트"), tr("Role name", "역할 이름"),
        ) if factory else self.role_input)
        layout.append(self.remove_button)
        return layout

    def payload(self, candidate_bounds: dict[str, Any]) -> dict[str, Any]:
        self.role = self.role_input.value
        return super().payload(candidate_bounds)

    def hydrate_band(self, band: dict[str, Any]) -> None:
        self.role_input.value = band["role"]
        candidate_id = band["candidate_id"]
        if band["origin"] != "manual" and candidate_id not in self.candidate.options.values():
            self.candidate.options = {**self.candidate.options, candidate_id: candidate_id}
        self.hydrate({
            "use": True, "candidate": candidate_id if band["origin"] != "manual" else None,
            "use_candidate_bounds": False,
            "low": band["bounds_cm1"][0], "high": band["bounds_cm1"][1],
            "confirmed_by": band["confirmed_by"], "origin": band["origin"],
            "manual_candidate": candidate_id if band["origin"] == "manual" else "",
            "rationale": band["rationale"], "center_mode": band["center_mode"],
            "width_mode": band["width_mode"],
        })
