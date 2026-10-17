"""Step 3: candidate review and the fitting regions built from it.

Selection travels as candidate ids, not row numbers. The table is rebuilt on
every published change, and a positional selection would then point at whatever
now occupies that row. The desktop surface carried exactly that defect until it
was fixed; this keeps the browser surface from repeating it.

Regions are made in one place: the analyst picks how (new regions, one wide
region, a manual range, or starting over), sees the regions that choice would
create and whether the workflow would refuse them, and presses one button. The
preview is the workflow's own read-only check, so it never promises a region
the selection would refuse; the selection itself stays the only authority.
"""

from __future__ import annotations

import base64
from html import escape
import json
from typing import Any

import pandas as pd
import panel as pn

from sers_core.config import RegionProposal, region_candidate_membership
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

#: How a region is made. Every mode but "manual" acts on the checked candidates.
MODES = ("add", "wide", "manual", "replace")


def mode_options() -> dict[str, str]:
    return {
        tr("Add as new regions", "새 영역으로 추가"): "add",
        tr("Add one wide region · selected peaks + margin",
           "넓은 영역 하나로 추가 · 선택 피크 + 여유"): "wide",
        tr("Add a manual range (no candidates)", "직접 범위로 추가 (후보 없이)"): "manual",
        tr("Start over · replace all regions", "처음부터 다시 · 모든 영역 교체"): "replace",
    }


def _mode_note(mode: str) -> str:
    return {
        "add": tr(
            "Existing regions stay. Each checked candidate becomes its own region "
            "unless you group them; regions that would overlap are refused.",
            "기존 영역은 그대로 둡니다. 묶지 않으면 체크한 후보마다 영역이 하나씩 "
            "생기며, 겹치는 영역은 거절됩니다.",
        ),
        "wide": tr(
            "One global-fitting region: the observed FWHM interval of the checked "
            "peaks plus the margin, clipped to the measured range. Neighbouring "
            "peaks that fall inside are assessed too. ±200 cm⁻¹ is a starting "
            "suggestion; do not rank AICc values across different ranges.",
            "체크한 피크의 관측 FWHM 구간에 여유를 더하고 측정 범위에서 자른 global "
            "fitting 영역 하나를 만듭니다. 들어온 이웃 피크도 함께 평가합니다. "
            "±200 cm⁻¹는 시작 제안이며 서로 다른 범위의 AICc를 직접 순위화하지 마세요.",
        ),
        "manual": tr(
            "A region set by its bounds, without candidates. It must lie inside "
            "the discovered candidate range.",
            "후보 없이 경계로 정하는 영역입니다. 탐색한 후보 범위 안에 있어야 합니다.",
        ),
        "replace": tr(
            "Removes every current region and builds new ones from the checked "
            "candidates. You are asked to confirm before anything is removed.",
            "현재 영역을 모두 지우고 체크한 후보로 새로 만듭니다. 지우기 전에 한 번 "
            "더 확인합니다.",
        ),
    }[mode]


def _select_one_reason() -> str:
    return tr("Select at least one candidate.", "후보를 하나 이상 선택해야 합니다.")


def _range(bounds: tuple[float, float]) -> str:
    return f"{bounds[0]:g}–{bounds[1]:g} cm⁻¹"


class CandidateSection:
    """Candidate table, the region builder with its preview, and the regions."""

    def __init__(self, state: SessionState) -> None:
        self.state = state
        self.tracker = SelectionTracker("candidate_id")
        self._rows: list[dict[str, Any]] = []
        self._updating_table = False
        #: The replacement armed by a first press: (ids, merge, retained ids, draft).
        self._replace_armed: tuple[Any, ...] | None = None
        css = [theme.component_css()]
        action_css = [*css, theme.ACTION_BUTTON_CSS]

        def notice() -> pn.pane.HTML:
            # Empty until it has something to say, so it takes no room.
            return pn.pane.HTML(sizing_mode="stretch_width", margin=0, stylesheets=css)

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

        self.selection_summary = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
        self.mode = pn.widgets.RadioBoxGroup(
            label=tr("How to make the regions", "만드는 방법"),
            options=mode_options(), value="add", inline=False, stylesheets=css,
        )
        self.mode_note = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)

        self.merge_checkbox = AccessibleCheckbox(
            label=tr("Group the selected candidates into one multi-peak region",
                     "선택한 후보를 하나의 다중 피크 영역으로 묶기"),
            stylesheets=css)
        self.padding_input = pn.widgets.FloatInput(
            label=tr("Margin outside the selected peaks (cm⁻¹)", "선택 피크 바깥 여유 (cm⁻¹)"),
            value=200.0, start=0.0, stylesheets=css)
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
        self.manual_bounds = theme.responsive_row(
            *self.manual_form.widgets.values(), stylesheets=css,
        )

        self.preview = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
        self.candidate_plot = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
        self._plot_key: Any = None
        self.create_button = pn.widgets.Button(
            label=tr("Create region", "영역 만들기"), color="primary", disabled=True,
            stylesheets=action_css, description=_select_one_reason())
        self.create_button.on_click(self._on_create)
        self.create_reason = notice()
        # When offered, the recovery is the step's next action.
        self.group_button = pn.widgets.Button(
            label=tr("Group the selected candidates into one region and create",
                     "선택 후보를 한 영역으로 묶어 만들기"),
            color="primary", disabled=True, visible=False, stylesheets=action_css,
            description=tr("Available when the selected candidates would overlap each other.",
                           "선택 후보끼리 겹칠 때 쓸 수 있습니다."))
        self.group_button.on_click(self._on_group)
        self.merge_overlap_button = pn.widgets.Button(
            label=tr("Merge into one region", "한 영역으로 묶기"), color="primary",
            disabled=True, stylesheets=action_css,
            description=tr("Merges the overlapping new region with the existing one.",
                           "겹친 새 영역을 기존 영역과 합칩니다."))
        self.merge_overlap_button.on_click(self._on_merge_overlap)
        # Every candidate at once: touching windows share one multi-peak region.
        self.all_button = pn.widgets.Button(
            label=tr("Make regions for all candidates", "모든 후보로 영역 만들기"),
            color="primary", button_style="outline", disabled=True, stylesheets=action_css,
            description=tr("Replaces the regions: one region per peak; close peaks share one "
                           "multi-peak region; "
                           "step 4 compares 1..N components in a group of N.",
                           "영역을 바꿉니다: 피크마다 한 영역, 가까운 피크는 한 다중 피크 영역; "
                           "4단계에서 N개 묶음은 1..N 성분을 비교합니다."))
        self.all_button.on_click(self._on_select_all)
        self._all_armed: Any = None
        self.replace_notice = notice()

        self.regions = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
        self.remove_region_select = pn.widgets.Select(
            label=tr("Region to remove", "삭제할 영역"), options={}, stylesheets=css)
        self.remove_region_button = pn.widgets.Button(
            # Outlined: a secondary, destructive action must not be the loudest control.
            label=tr("Remove region", "영역 삭제"), color="danger", button_style="outline",
            disabled=True, stylesheets=css)
        self.remove_region_button.on_click(self._on_remove_region)
        self.remove_region_reason = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
        self.warning_details = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
        self.region_feedback = notice()
        # Region edits retire the A result; SessionState asks before an unsaved one.
        self.region_discard_notice = state.register_discard_notice(notice())
        self.padded_discard_notice = state.register_discard_notice(notice())
        self.manual_discard_notice = state.register_discard_notice(notice())
        self.merge_discard_notice = state.register_discard_notice(notice())
        self.remove_discard_notice = state.register_discard_notice(notice())

        for widget in (self.mode, self.merge_checkbox, self.padding_input,
                       *self.manual_form.widgets.values()):
            widget.param.watch(lambda _event: self._sync_buttons(), "value")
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

    # -- the region preview --------------------------------------------

    def _proposal(self) -> RegionProposal | None:
        """The proposal the chosen mode would submit, from the current inputs."""
        mode, ids = self.mode.value, self.selected_ids()
        if mode == "manual":
            low = self.manual_form.widgets["low"].value
            high = self.manual_form.widgets["high"].value
            if low is None or high is None:
                return None
            return RegionProposal("manual", bounds_cm1=(float(low), float(high)))
        if not ids:
            return None
        if mode == "wide":
            padding = self.padding_input.value
            return RegionProposal(
                "padded", ids, padding_cm1=float(padding) if padding is not None else None,
            )
        return RegionProposal("candidates", ids, merge=bool(self.merge_checkbox.value))

    def region_preview(self) -> Any:
        """The workflow's read-only preview of the current proposal, if any."""
        proposal = self._proposal()
        if proposal is None:
            return None
        return self.state.workflow.preview_region_proposal(
            proposal, replace_existing=self.mode.value == "replace",
        )

    def _candidate_names(self) -> dict[str, str]:
        return {row["candidate_id"]: row["Candidate"] for row in self._rows}

    def _preview_markup(self, preview: Any) -> str:
        names = self._candidate_names()
        mode = self.mode.value
        if preview is None:
            return ""
        offset = 0 if mode == "replace" else len(preview.retained)
        new_names = [f"R{offset + index}" for index in range(1, len(preview.proposed) + 1)]
        items = "".join(
            f"<li><strong>{name}</strong> · {escape(_range(region.bounds_cm1))}"
            + (
                " · " + escape(", ".join(names.get(item, item) for item in region.candidate_ids))
                + (f" · {escape(tr('multi-peak', '다중 피크'))}"
                   if len(region.candidate_ids) > 1 else "")
                if region.candidate_ids
                else f" · {escape(tr('manual range', '직접 범위'))}"
            )
            + "</li>"
            for name, region in zip(new_names, preview.proposed)
        )
        if preview.allowed:
            if mode == "replace" and preview.proposed and self._retained():
                head = tr(
                    f"Replaces {', '.join(self._retained_names())} with:",
                    f"{', '.join(self._retained_names())}을(를) 다음으로 바꿉니다:",
                )
            else:
                head = tr("Will create:", "만들어질 영역:")
            check = (
                f'<p class="sers-preview__check">✓ '
                f'{escape(tr("No overlap with the existing regions", "기존 영역과 겹치지 않음"))}</p>'
                if preview.retained and mode != "replace" else ""
            )
            return (
                '<div class="sers-preview" data-preview="allowed">'
                f"<p>{escape(head)}</p><ul>{items}</ul>{check}</div>"
            )
        conflict = preview.conflict
        if conflict is not None and conflict.reason_code == "overlap":
            if conflict.overlap_scope == "proposed":
                reason = tr(
                    "The checked candidates' regions would overlap each other, so they "
                    "cannot be separate regions. Group them into one multi-peak region.",
                    "체크한 후보들의 영역이 서로 겹쳐 따로 만들 수 없습니다. 하나의 다중 "
                    "피크 영역으로 묶으세요.",
                )
            else:
                existing = ", ".join(
                    self._region_name(region_id) for region_id in conflict.region_ids
                )
                reason = tr(
                    f"The new region would overlap {existing}. Merge them into one "
                    "region, or change the selection.",
                    f"새 영역이 {existing}과(와) 겹칩니다. 한 영역으로 묶거나 선택을 "
                    "바꾸세요.",
                )
            scope = conflict.overlap_scope or ""
        else:
            reason = str(conflict) if conflict is not None else str(preview.error)
            scope = ""
        code = conflict.reason_code if conflict is not None else "error"
        return (
            f'<div class="sers-preview" data-preview="blocked" data-conflict="{escape(code)}" '
            f'data-scope="{escape(scope)}">'
            f'<p><strong>{escape(tr("Would not be created.", "만들 수 없습니다."))}</strong> '
            f"{escape(reason)}</p>"
            + (f"<ul>{items}</ul>" if items else "") + "</div>"
        )

    def _retained(self) -> tuple[Any, ...]:
        draft = self.state.workflow.draft
        # Only selected regions survive an addition (as in the workflow).
        if getattr(draft, "lifecycle", None) != "regions_selected":
            return ()
        return tuple(draft.selected_regions)

    def _region_name(self, region_id: str) -> str:
        draft = self.state.workflow.draft
        regions = draft.selected_regions if draft is not None else ()
        for index, region in enumerate(regions, 1):
            if region.region_id == region_id:
                return f"R{index}"
        return region_id

    def _retained_names(self) -> list[str]:
        return [f"R{index}" for index in range(1, len(self._retained()) + 1)]

    def _create_label(self, preview: Any) -> str:
        mode = self.mode.value
        count = len(preview.proposed) if preview is not None and preview.allowed else 0
        first = 1 if mode == "replace" else len(self._retained()) + 1
        names = (f"R{first}" if count == 1
                 else f"R{first}–R{first + count - 1}" if count > 1 else "")
        if mode == "replace" and self._retained():
            return tr("Replace all regions", "모든 영역 교체")
        if mode == "wide":
            return tr(f"Add wide region {names}" if names else "Add wide region",
                      f"넓은 영역 {names} 추가" if names else "넓은 영역 추가")
        if mode == "manual":
            return tr(f"Add manual region {names}" if names else "Add manual region",
                      f"직접 범위 {names} 추가" if names else "직접 범위 추가")
        return tr(f"Create {names}" if names else "Create region",
                  f"{names} 만들기" if names else "영역 만들기")

    def create_blocked_reason(self, preview: Any = None) -> str | None:
        workflow = self.state.workflow
        if workflow.busy:
            return tr("Available after the running operation finishes.",
                      "계산이 끝난 뒤 사용할 수 있습니다.")
        draft = workflow.draft
        if draft is None or draft.candidates is None:
            return tr("Find candidates first.", "먼저 후보를 탐색하세요.")
        if self.mode.value != "manual" and not self.selected_ids():
            return tr(
                "Check at least one candidate in the table, or choose the manual range.",
                "표에서 후보를 하나 이상 체크하거나 직접 범위를 고르세요.",
            )
        if preview is not None and not preview.allowed:
            return tr("The preview shows why this would not be created.",
                      "만들 수 없는 이유가 미리보기에 있습니다.")
        return None

    # -- actions -------------------------------------------------------

    def _on_create(self, _event: Any) -> None:
        """Run the chosen mode once its preview says it would be accepted."""
        preview = self.region_preview()
        if self.create_blocked_reason(preview) is not None:
            return
        mode = self.mode.value
        if mode == "add":
            self._on_add(None)
        elif mode == "wide":
            self._on_padded(None)
        elif mode == "manual":
            self.manual_form.submit()
            self._on_manual(None)
        elif mode == "replace":
            retained = self._retained()
            key = (self.selected_ids(), bool(self.merge_checkbox.value),
                   tuple(region.region_id for region in retained))
            draft = self.state.workflow.draft
            armed = self._replace_armed
            if retained and not (armed is not None and armed[:3] == key and armed[3] is draft):
                self._replace_armed = (*key, draft)
                self.replace_notice.object = (
                    '<div class="sers-error" role="alert">' + escape(tr(
                        f"This removes {', '.join(self._retained_names())} and builds new "
                        "regions from the checked candidates. Press "
                        f"\"{self.create_button.label}\" again to replace them.",
                        f"{', '.join(self._retained_names())}을(를) 지우고 체크한 후보로 "
                        f"새 영역을 만듭니다. 바꾸려면 \"{self.create_button.label}\"을(를) "
                        "한 번 더 누르세요.",
                    )) + "</div>"
                )
                return
            self._clear_replace()
            self._on_select(None)
        self._sync_buttons()

    def _on_remove_region(self, _event: Any) -> None:
        region_id = self.remove_region_select.value
        if not region_id or self.remove_region_button.disabled:
            return
        if not self.state.confirm_discard(("remove", region_id), self.remove_discard_notice):
            return
        self.state.execute(
            lambda: self.state.workflow.remove_region(region_id),
            tr("Region removal", "영역 삭제"), background=False,
        )

    def _clear_replace(self) -> None:
        self._replace_armed = None
        self.replace_notice.object = ""

    def _on_group(self, _event: Any) -> None:
        """Recovery for a self-overlapping selection: group, then create."""
        if self.mode.value not in {"add", "replace"} or len(self.selected_ids()) < 2:
            return
        self.merge_checkbox.value = True
        self._on_create(None)

    def _on_select_all(self, _event: Any) -> None:
        """Replace the regions with every candidate; ask once more if regions exist."""
        workflow = self.state.workflow
        retained = self._retained()
        if retained and self._all_armed is not workflow.draft:
            self._all_armed = workflow.draft
            self.replace_notice.object = (
                '<div class="sers-error" role="alert">' + escape(tr(
                    f"This removes {', '.join(self._retained_names())} and makes regions for "
                    f"every candidate. Press \"{self.all_button.label}\" again to replace them.",
                    f"{', '.join(self._retained_names())}을(를) 지우고 모든 후보로 영역을 "
                    f"만듭니다. 바꾸려면 \"{self.all_button.label}\"을(를) 한 번 더 누르세요.",
                )) + "</div>"
            )
            return
        self._all_armed = None
        self.replace_notice.object = ""
        if not self.state.confirm_discard(("select-all",), self.region_discard_notice):
            return
        self.state.execute(
            workflow.select_all_candidates, tr("Regions for all candidates", "모든 후보 영역"),
            background=False,
        )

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

    def _merge_proposal(self, preview: Any = None) -> tuple[RegionProposal | None, Any]:
        """The proposal a merge may use, and how to tell it is still current.

        A refused addition records its conflict; before any refusal, the preview
        of an additive mode predicts the same retained overlap. A proposed-scope
        overlap is never merged here: grouping the selection is its recovery.
        """
        conflict = self.state.overlap_conflict
        if conflict is not None and conflict.overlap_scope == "retained":
            return conflict.proposal, lambda: self.state.overlap_conflict is conflict
        if self.mode.value == "replace":
            return None, None
        if preview is None:
            preview = self.region_preview()
        predicted = preview.conflict if preview is not None else None
        if (predicted is None or predicted.reason_code != "overlap"
                or predicted.overlap_scope != "retained"):
            return None, None
        proposal = predicted.proposal

        def still_current() -> bool:
            again = self.region_preview()
            return (again is not None and again.conflict is not None
                    and again.conflict.proposal == proposal)

        return proposal, still_current

    def _on_merge_overlap(self, _event: Any) -> None:
        proposal, still_current = self._merge_proposal()
        if proposal is None:
            return
        if not self.state.confirm_discard(
            ("merge-overlap", proposal), self.merge_discard_notice
        ):
            return
        if still_current():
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
        self._render_regions()
        self._sync_buttons()

    def _render_regions(self) -> None:
        draft = self.state.workflow.draft
        regions = draft.selected_regions if draft is not None else ()
        options = {f"R{index} · {_range(region.bounds_cm1)}": region.region_id
                   for index, region in enumerate(regions, 1)}
        if options != self.remove_region_select.options:
            self.remove_region_select.options = options
        if self.remove_region_select.value not in options.values():
            self.remove_region_select.value = next(iter(options.values()), None)
        removable = (bool(regions) and getattr(draft, "lifecycle", None) == "regions_selected"
                     and not self.state.workflow.busy)
        self.remove_region_button.disabled = not removable
        self.remove_region_reason.object = "" if removable or not regions else (
            '<p class="sers-muted-note">' + escape(tr(
                "Regions can be removed only before the step 4 assessment. After it, run "
                "candidate discovery again to change the regions.",
                "영역 삭제는 4단계 평가 전에만 할 수 있습니다. 평가 후에는 후보 탐색을 다시 "
                "실행해야 영역을 바꿀 수 있습니다.",
            )) + "</p>")
        if not regions:
            self.regions.object = (
                '<p class="sers-muted-note">'
                + escape(tr("No fitting region yet.", "아직 지정된 피팅 영역이 없습니다."))
                + "</p>"
            )
            return
        names = self._candidate_names()
        cards = []
        for index, region in enumerate(regions, 1):
            members = ", ".join(names.get(item, item) for item in region.candidate_ids)
            if not region.candidate_ids:
                kind = tr("manual range", "직접 범위")
            elif len(region.candidate_ids) > 1:
                kind = tr("multi-peak region", "다중 피크 영역")
            else:
                kind = tr("single-peak region", "단일 피크 영역")
            cards.append(
                f'<li class="sers-region-card" data-region-id="{escape(region.region_id)}">'
                f'<span class="sers-region-card__name">R{index}</span>'
                f'<span class="sers-region-card__body">'
                f'<span class="sers-region-card__range">{escape(_range(region.bounds_cm1))}</span>'
                f"<span>{escape(kind)}"
                + (f" · {escape(members)}" if members else "")
                + f'</span><span class="sers-region-card__id">{escape(region.region_id)}</span>'
                "</span></li>"
            )
        self.regions.object = (
            f'<ul class="sers-region-list" aria-label="{escape(tr("Current fitting regions", "현재 피팅 영역"))}">'
            + "".join(cards) + "</ul>"
        )

    def _render_candidate_plot(self, preview: Any, ids: tuple[str, ...], names: dict[str, str]) -> None:
        workflow = self.state.workflow
        draft, background = workflow.draft, workflow.background
        candidates = (draft.candidates.candidates
                      if draft is not None and draft.candidates is not None else ())
        if draft is None or background is None or not candidates:
            self.candidate_plot.object = ""
            self._plot_key = None
            return
        regions = tuple((f"R{index}", region.bounds_cm1)
                        for index, region in enumerate(draft.selected_regions, 1))
        proposed = tuple(region.bounds_cm1 for region in preview.proposed) if preview is not None else ()
        refused = preview is not None and (preview.error is not None or preview.conflict is not None)
        key = (id(background), tuple(candidates), tuple(sorted(names.items())), ids, regions,
               proposed, refused)
        if key == self._plot_key:
            return
        from sers_core.preview_views import candidate_decision_preview

        filepaths = tuple(trace.filepath for trace in background.traces)
        units = ux.result_intensity_unit(background.working_records, filepaths)
        if background.config is not None and background.config.spectrum_normalization != "none":
            units = "normalized units"
        elif units == "단위 미상":
            units = "units unknown"
        png = candidate_decision_preview(
            background.traces, search_range_cm1=background.display_window_cm1,
            candidates=candidates, names=names, selected_ids=ids, regions=regions,
            proposed=proposed, proposed_refused=refused, intensity_units=units,
        )
        self.candidate_plot.object = (
            f'<img src="data:image/png;base64,{base64.b64encode(png).decode("ascii")}" '
            f'alt="{escape(tr("Background-removed spectra with candidates and regions", "배경 제거 스펙트럼과 후보·영역"))}" '
            'style="width:100%;height:auto;">'
        )
        self._plot_key = key

    def _sync_buttons(self) -> None:
        workflow = self.state.workflow
        busy = workflow.busy
        mode = self.mode.value
        ids = self.selected_ids()
        names = self._candidate_names()

        # What the analyst has selected, in their own words.
        centers = {row["candidate_id"]: row["Center (cm⁻¹)"] for row in self._rows}
        if mode == "manual":
            selection = tr("Bounds below · no candidates", "아래 경계 · 후보 없이")
        elif ids:
            selection = ", ".join(
                f"{names.get(item, item)} ({centers.get(item, '')} cm⁻¹)" for item in ids
            )
        else:
            selection = tr("none · check candidates in the table", "없음 · 표에서 후보를 체크하세요")
        self.selection_summary.object = (
            f'<p class="sers-muted-note"><strong>{escape(tr("Selected", "선택"))}:</strong> '
            f"{escape(selection)}</p>"
        )
        self.mode_note.object = f'<p class="sers-muted-note">{escape(_mode_note(mode))}</p>'

        # Only the inputs the chosen mode uses are shown.
        self.padding_input.visible = mode == "wide"
        self.manual_bounds.visible = mode == "manual"
        self.merge_checkbox.visible = mode in {"add", "replace"}
        self.merge_checkbox.disabled = busy

        preview = None if busy else self.region_preview()
        self.preview.object = self._preview_markup(preview)
        self._render_candidate_plot(preview, ids, names)
        reason = self.create_blocked_reason(preview)
        self.create_button.label = self._create_label(preview)
        self.create_button.disabled = reason is not None
        if reason:
            self.create_button.description = reason
        self.create_reason.object = (
            f'<p class="sers-gate-note">{escape(reason)}</p>' if reason else ""
        )

        predicted = preview.conflict if preview is not None else None
        recorded = self.state.last_conflict
        self_overlap = any(
            item is not None and item.reason_code == "overlap"
            and item.overlap_scope == "proposed"
            for item in (predicted, recorded)
        )
        self.group_button.visible = self_overlap and mode in {"add", "replace"} and len(ids) > 1
        self.group_button.disabled = busy or not self.group_button.visible
        merge_proposal, _still_current = (
            (None, None) if busy else self._merge_proposal(preview)
        )
        self.merge_overlap_button.disabled = merge_proposal is None
        self.merge_overlap_button.visible = merge_proposal is not None
        draft = workflow.draft
        self.all_button.disabled = busy or not (
            draft is not None and draft.candidates is not None
            and bool(draft.candidates.candidates)
            and getattr(draft, "lifecycle", None) in {"discovered", "regions_selected"}
        )
        if self._all_armed is not None and self._all_armed is not draft:
            self._all_armed = None

        # A first "replace" press is forgotten when anything it named changes.
        armed = self._replace_armed
        if armed is not None and (
            mode != "replace"
            or armed[:3] != (ids, bool(self.merge_checkbox.value),
                             tuple(region.region_id for region in self._retained()))
            or armed[3] is not workflow.draft
        ):
            self._clear_replace()

        conflict = recorded
        if conflict is None:
            self.region_feedback.object = ""
        else:
            recovery, hint = "", ""
            if conflict.reason_code == "overlap" and conflict.overlap_scope == "proposed":
                recovery = "group-selected"
                hint = tr(
                    f'Check "{self.merge_checkbox.label}", then press '
                    f'"{self.create_button.label}" again, or use "{self.group_button.label}".',
                    f'"{self.merge_checkbox.label}" 체크 후 "{self.create_button.label}"를 '
                    f'다시 누르거나 "{self.group_button.label}"을(를) 누르세요.',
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

        def heading(text: str, level: int = 3) -> pn.pane.HTML:
            return pn.pane.HTML(
                f'<h{level} class="sers-heading">{escape(text)}</h{level}>', stylesheets=css,
            )

        builder = pn.Column(
            heading(tr("Make regions", "영역 만들기"), 4),
            self.selection_summary,
            self.mode,
            self.mode_note,
            self.padding_input,
            self.manual_bounds,
            self.merge_checkbox,
            self.preview,
            pn.FlexBox(
                self.create_button, self.group_button, self.merge_overlap_button,
                self.all_button, flex_wrap="wrap", gap="8px", align_items="center", stylesheets=css,
            ),
            self.create_reason,
            self.replace_notice,
            self.region_discard_notice,
            self.padded_discard_notice,
            self.manual_discard_notice,
            self.merge_discard_notice,
            self.region_feedback,
            styles={
                "flex": "1.3 1 460px", "min-width": "0",
                "background": theme.COLORS["white"],
                "border": f"2px solid {theme.COLORS['signal']}",
                "border-radius": "8px",
                "padding": theme.SPACE["space-4"],
                "box-sizing": "border-box",
            },
            stylesheets=css,
        )
        regions = pn.Column(
            heading(tr("Fitting regions", "피팅 영역"), 4),
            self.regions,
            theme.responsive_row(self.remove_region_select, self.remove_region_button,
                   align="end", stylesheets=css),
            self.remove_region_reason,
            self.remove_discard_notice,
            pn.pane.HTML(
                '<p class="sers-muted-note">' + escape(tr(
                    "Do not compare AICc across regions with different ranges; "
                    "models are compared within each region in step 4.",
                    "서로 다른 범위의 영역끼리 AICc를 직접 비교하지 마세요. 모델 비교는 "
                    "4단계에서 영역마다 따로 합니다.",
                )) + "</p>", stylesheets=css),
            styles={"flex": "1 1 300px", "min-width": "0"},
            stylesheets=css,
        )
        return pn.Column(
            heading(tr("Candidates and fitting regions", "후보와 피팅 영역")),
            self.candidate_plot,
            self.table,
            self.warning_details,
            pn.FlexBox(
                builder, regions,
                flex_wrap="wrap", gap=theme.SPACE["space-5"], align_items="flex-start",
                sizing_mode="stretch_width", stylesheets=css,
            ),
            sizing_mode="stretch_width",
            stylesheets=css,
        )
