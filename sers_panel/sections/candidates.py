"""Step 3: candidate review and the fitting regions built from it.

Selection travels as candidate ids, not row numbers. The table is rebuilt on
every published change, and a positional selection would then point at whatever
now occupies that row. The desktop surface carried exactly that defect until it
was fixed; this keeps the browser surface from repeating it.
"""

from __future__ import annotations

from html import escape
import json
from typing import Any

import pandas as pd
import panel as pn

from sers_core.config import region_candidate_membership
from sers_core import workspace_ux as ux
from sers_core.ui_text import count_noun, is_korean, tr

from .. import theme
from ..state import SelectionTracker, SessionState, SubmitForm
from ..widgets import AccessibleCheckbox


#: Stable column keys. Logic reads "Region"; Korean titles are display only.
CANDIDATE_COLUMNS = [
    "candidate_id", "Candidate", "Center (cm⁻¹)", "Width (cm⁻¹)",
    "Detected in", "Total records", "Region", "Warnings",
]
_CANDIDATE_TITLES_KO = {
    "Candidate": "후보", "Center (cm⁻¹)": "중심 (cm⁻¹)", "Width (cm⁻¹)": "폭 (cm⁻¹)",
    "Detected in": "검출 기록 수", "Total records": "전체 기록 수",
    "Region": "영역", "Warnings": "경고",
}


def _select_one_reason() -> str:
    return tr("Select at least one candidate.", "후보를 하나 이상 선택해야 합니다.")


class CandidateSection:
    """Candidate table, region selection, padded window and manual bounds."""

    def __init__(self, state: SessionState) -> None:
        self.state = state
        self.tracker = SelectionTracker("candidate_id")
        self._rows: list[dict[str, Any]] = []
        self._updating_table = False
        css = [theme.component_css()]

        self.table = pn.widgets.Tabulator(
            pd.DataFrame(columns=CANDIDATE_COLUMNS),
            selectable="checkbox-single",
            selectable_rows=lambda frame: [
                index for index, row in frame.iterrows() if not row["Region"]
            ],
            hidden_columns=["candidate_id"],
            frozen_columns=["Candidate"],
            formatters={"Region": "textarea"},
            titles=_CANDIDATE_TITLES_KO if is_korean() else {},
            show_index=False,
            page_size=10,
            disabled=True,
            sizing_mode="stretch_width",
            stylesheets=css,
        )
        self.table.param.watch(self._on_selection, "selection")

        self.merge_checkbox = AccessibleCheckbox(
            label=tr("Group the selected candidates into one multi-peak region",
                     "선택한 후보를 하나의 다중 피크 영역으로 묶기"),
            stylesheets=css)

        self.add_button = pn.widgets.Button(
            label=tr("Add the selected candidates as new regions",
                     "선택 후보를 기존 피팅 영역에 추가"),
            color="primary", disabled=True,
            stylesheets=css, description=_select_one_reason())
        self.add_button.on_click(self._on_add)
        self.select_button = pn.widgets.Button(
            label=tr("Start over · replace all regions with the selection",
                     "선택 후보로 영역 지정"),
            disabled=True, stylesheets=css,
            description=_select_one_reason())
        self.select_button.on_click(self._on_select)

        self.padding_input = pn.widgets.FloatInput(
            label=tr("Margin outside the selected peaks (cm⁻¹)", "선택 피크 바깥 여유 (cm⁻¹)"),
            value=200.0, start=0.0, stylesheets=css)
        self.padded_button = pn.widgets.Button(
            label=tr("Add a wide region · selected peaks + margin (global fitting)",
                     "선택 피크 + 여유 범위로 global fitting 영역 준비"),
            disabled=True, stylesheets=css,
            description=_select_one_reason())
        self.padded_button.on_click(self._on_padded)

        self.manual_form = SubmitForm(
            {
                "low": pn.widgets.FloatInput(
                    label=tr("Region start (cm⁻¹)", "영역 시작 (cm⁻¹)"), value=2200.0,
                    stylesheets=css),
                "high": pn.widgets.FloatInput(
                    label=tr("Region end (cm⁻¹)", "영역 끝 (cm⁻¹)"), value=2240.0,
                    stylesheets=css),
            },
            submit_label=tr("Prepare manual range", "수동 범위 준비"),
            stylesheets=css,
        )
        self.manual_form.subscribe(self.render)
        self.manual_button = pn.widgets.Button(
            label=tr("Add manual region", "수동 영역 적용"), disabled=True, stylesheets=css,
            description=tr("Enabled after a range is prepared.", "범위를 준비해야 활성화됩니다."))
        self.manual_button.on_click(self._on_manual)

        self.regions = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
        self.warning_details = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
        self.region_feedback = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
        # Region edits retire the A result; SessionState asks before an unsaved one.
        self.region_discard_notice = state.register_discard_notice(
            pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css))
        self.padded_discard_notice = state.register_discard_notice(
            pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css))
        self.manual_discard_notice = state.register_discard_notice(
            pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css))
        self.merge_overlap_button = pn.widgets.Button(
            label=tr("Merge into one region", "한 영역으로 묶기"), disabled=True, stylesheets=css,
            description=tr("Merges the overlapping new region with the existing one.",
                           "겹친 새 영역을 기존 영역과 합칩니다."))
        self.merge_overlap_button.on_click(self._on_merge_overlap)
        self.merge_discard_notice = state.register_discard_notice(
            pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css))

        self.state.subscribe(self.render)
        self.render()

    # -- selection identity --------------------------------------------

    def _on_selection(self, _event: Any) -> None:
        if self._updating_table:
            return
        self.tracker.remember(self._rows, [
            index for index in self.table.selection or ()
            if 0 <= index < len(self._rows) and not self._rows[index].get("Region")
        ])
        self._sync_buttons()

    def selected_ids(self) -> tuple[str, ...]:
        return self.tracker.selected_ids(self._rows)

    # -- actions -------------------------------------------------------

    def _on_select(self, _event: Any) -> None:
        ids = self.selected_ids()
        if not ids:
            return
        merge = bool(self.merge_checkbox.value)
        if not self.state.confirm_discard(
            ("select", ids, merge), self.region_discard_notice
        ):
            return
        self.state.execute(
            lambda: self.state.workflow.select_candidates(ids, merge=merge),
            tr("Region selection", "영역 선택"), background=False,
        )

    def _on_add(self, _event: Any) -> None:
        ids = self.selected_ids()
        if not ids:
            return
        merge = bool(self.merge_checkbox.value)
        if not self.state.confirm_discard(
            ("add", ids, merge), self.region_discard_notice
        ):
            return
        self.state.execute(
            lambda: self.state.workflow.add_candidate_regions(ids, merge=merge),
            tr("Region addition", "영역 추가"), background=False,
        )

    def _on_padded(self, _event: Any) -> None:
        ids = self.selected_ids()
        if not ids:
            return
        padding = float(self.padding_input.value)
        if not self.state.confirm_discard(
            ("padded", ids, padding), self.padded_discard_notice
        ):
            return
        self.state.execute(
            lambda: self.state.workflow.select_padded_candidates(ids, padding),
            tr("Wide fitting region", "넓은 피팅 영역 선택"), background=False,
        )

    def _on_manual(self, _event: Any) -> None:
        bounds = self.manual_form.value
        if bounds is None:
            return
        if not self.state.confirm_discard(
            ("manual", tuple(sorted(bounds.items()))), self.manual_discard_notice
        ):
            return
        self.state.execute(
            lambda: self.state.workflow.select_manual_region(**bounds),
            tr("Manual region", "수동 영역"), background=False,
        )

    def _on_merge_overlap(self, _event: Any) -> None:
        conflict = self.state.overlap_conflict
        if conflict is None or conflict.overlap_scope != "retained":
            return
        proposal = conflict.proposal
        if not self.state.confirm_discard(
            ("merge-overlap", proposal), self.merge_discard_notice
        ):
            return
        if self.state.overlap_conflict is conflict:
            self.state.execute(
                lambda: self.state.workflow.merge_overlapping_region(proposal),
                tr("Region merge", "영역 병합"), background=False,
            )

    # -- rendering -----------------------------------------------------

    def _candidate_rows(self) -> list[dict[str, Any]]:
        from sers_core.explorer_redesign import build_staged_candidate_cards

        draft = self.state.workflow.draft
        if draft is None:
            return []
        cards = build_staged_candidate_cards(draft)
        membership = region_candidate_membership(
            draft.selected_regions,
            draft.candidates.candidates if draft.candidates is not None else (),
        )
        ordinals = {
            region.region_id: index + 1
            for index, region in enumerate(draft.selected_regions)
        }
        return [
            {
                "candidate_id": card.candidate_id,
                "Candidate": tr(f"Candidate {index + 1}", f"후보 {index + 1}"),
                "Center (cm⁻¹)": round(card.center_cm1, 3),
                "Width (cm⁻¹)": round(card.width_cm1, 3) if card.width_cm1 is not None else None,
                "Detected in": card.support_record_count,
                "Total records": card.total_record_count,
                "Region": ", ".join(
                    tr(f"in region R{ordinals[region_id]}", f"영역 R{ordinals[region_id]}에 포함")
                    for region_id in membership.get(card.candidate_id, ())
                ),
                "Warnings": (
                    tr(count_noun(len(card.flags), "warning"), f"경고 {len(card.flags)}개")
                    if card.flags else tr("none", "없음")
                ),
            }
            for index, card in enumerate(cards)
        ]

    def render(self) -> None:
        rows = self._candidate_rows()
        draft_for_flags = self.state.workflow.draft
        flags = (draft_for_flags.candidates.candidates if draft_for_flags is not None
                 and draft_for_flags.candidates is not None else ())
        self.warning_details.object = (
            f'<details><summary>{escape(tr("Details · candidates and regions", "상세 · 후보와 영역 정보"))}</summary>'
            + "".join(
                f'<details data-candidate-id="{escape(candidate.candidate_id)}">'
                f'<summary>{escape(row["Candidate"])} · '
                f'{escape(row["Region"] or tr("unassigned", "미지정"))}</summary>'
                '<pre class="sers-evidence">'
                + escape(json.dumps({
                    **row,
                    "center_cm1": candidate.center_cm1,
                    "flags": candidate.flags,
                    "warning_details": [
                        ux.format_warning_ko(flag).detail_ko if ":" in flag
                        else ux.format_candidate_flag_ko(flag)
                        for flag in candidate.flags
                    ],
                }, ensure_ascii=False, indent=2)) + '</pre></details>'
                for row, candidate in zip(rows, flags)
            ) + '</details>' if flags else "")
        if rows != self._rows:
            self.tracker.discard([row["candidate_id"] for row in rows if row["Region"]])
            self._updating_table = True
            try:
                self._rows = rows
                self.table.value = pd.DataFrame(rows) if rows else pd.DataFrame(
                    columns=CANDIDATE_COLUMNS)
                # Re-derive positions only after dropping newly assigned IDs.
                self.table.selection = self.tracker.indices_for(rows)
            finally:
                self._updating_table = False

        draft = self.state.workflow.draft
        regions = draft.selected_regions if draft is not None else ()
        if regions:
            body = "".join(
                f'<tr><td>R{index} <span class="sers-muted-note">'
                f'({escape(region.region_id)})</span></td>'
                f"<td>{region.bounds_cm1[0]:g}</td>"
                f"<td>{region.bounds_cm1[1]:g}</td>"
                f"<td>{len(region.candidate_ids)}</td></tr>"
                for index, region in enumerate(regions, 1)
            )
            self.regions.object = (
                '<table class="sers-evidence"><caption>'
                f'{escape(tr("Current fitting regions", "현재 피팅 영역"))}</caption>'
                f"<thead><tr><th>{escape(tr('Region', '영역'))}</th>"
                f"<th>{escape(tr('Start (cm⁻¹)', '시작 (cm⁻¹)'))}</th>"
                f"<th>{escape(tr('End (cm⁻¹)', '끝 (cm⁻¹)'))}</th>"
                f"<th>{escape(tr('Candidates', '후보 수'))}</th></tr></thead>"
                f"<tbody>{body}</tbody></table>"
            )
        else:
            self.regions.object = (
                '<p class="sers-muted-note">'
                + escape(tr("No fitting region yet.", "아직 지정된 피팅 영역이 없습니다."))
                + "</p>"
            )
        self._sync_buttons()

    def _sync_buttons(self) -> None:
        workflow = self.state.workflow
        has_ids = bool(self.selected_ids())
        self.add_button.disabled = workflow.busy or not has_ids
        self.select_button.disabled = workflow.busy or not has_ids
        self.padded_button.disabled = workflow.busy or not has_ids
        self.manual_button.disabled = (
            self.manual_form.value is None or workflow.busy or workflow.draft is None
        )
        conflict = self.state.last_conflict
        merge_conflict = self.state.overlap_conflict
        self.merge_checkbox.disabled = workflow.busy
        self.merge_overlap_button.disabled = (
            workflow.busy or merge_conflict is None
            or merge_conflict.overlap_scope != "retained"
        )
        if conflict is None:
            self.region_feedback.object = ""
        else:
            recovery, hint = "", ""
            if conflict.reason_code == "overlap" and conflict.overlap_scope == "proposed":
                recovery = "group-selected"
                action = self.add_button if conflict.proposal is not None else self.select_button
                hint = tr(
                    f'Check "{self.merge_checkbox.label}", then press "{action.label}" again.',
                    f'"{self.merge_checkbox.label}" 체크 후 "{action.label}"를 다시 누르세요.',
                )
            elif not self.merge_overlap_button.disabled:
                recovery = "merge-overlap"
                hint = tr(
                    f'"{self.merge_overlap_button.label}" merges the overlapping regions explicitly.',
                    f'"{self.merge_overlap_button.label}"로 겹친 영역을 명시적으로 합칠 수 있습니다.',
                )
            self.region_feedback.object = (
                '<div class="sers-error" role="alert" '
                f'data-conflict="{escape(conflict.reason_code)}" '
                f'data-recovery="{recovery}">{escape(str(conflict))}'
                + (f'<p>{escape(hint)}</p>' if hint else "") + '</div>'
            )

    def layout(self) -> pn.Column:
        css = [theme.component_css()]
        return pn.Column(
            pn.pane.HTML(
                f'<h3 class="sers-heading">{escape(tr("Candidates and fitting regions", "후보와 피팅 영역"))}</h3>',
                stylesheets=css),
            self.table,
            self.warning_details,
            self.merge_checkbox,
            pn.Row(self.select_button, self.add_button, stylesheets=css),
            self.region_discard_notice,
            self.region_feedback,
            pn.pane.HTML(
                '<p class="sers-muted-note">' + escape(tr(
                    f'"{self.add_button.label}", the wide region and the manual region '
                    "are added next to the existing regions and refused if they overlap. "
                    f'"{self.select_button.label}" builds the regions again from the '
                    "candidates checked now and replaces the existing ones.",
                    '영역 지정은 지금 체크한 후보로 영역을 새로 만듭니다(기존 '
                    '영역 대체). "기존 피팅 영역에 추가", 넓은 영역, 수동 영역은 기존 영역에 '
                    '추가되며 겹치면 거절됩니다.',
                )) + "</p>",
                stylesheets=css),
            self.regions,
            self.merge_overlap_button,
            self.merge_discard_notice,
            self.padded_button,
            self.padded_discard_notice,
            pn.pane.HTML(
                '<p class="sers-muted-note">' + escape(tr(
                    "The margin is added to the observed FWHM interval and clipped to "
                    "the measured range; neighbouring peaks that fall inside are "
                    "assessed too. ±200 cm⁻¹ is a starting suggestion; do not rank "
                    "AICc values across different ranges.",
                    "관측된 FWHM 구간에 여유를 더하고 측정 범위에서 자릅니다. 들어온 "
                    "이웃 피크도 함께 평가합니다. ±200 cm⁻¹는 시작 제안이며 서로 다른 "
                    "범위의 AICc를 직접 순위화하지 마세요.",
                )) + "</p>", stylesheets=css),
            self.manual_form.submit_button,
            self.manual_button,
            self.manual_discard_notice,
            sizing_mode="stretch_width",
            stylesheets=css,
        )
