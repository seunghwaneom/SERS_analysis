"""Analyst step labels, published completion flags, and review and save lanes."""
from __future__ import annotations

from html import escape
from typing import Any

import panel as pn

from sers_core.ui_text import tr

from . import theme
from .display import progress_items, substeps_html
from .state import SessionState


#: Step keys in analyst order. Titles and purposes are looked up at call time
#: so a changed interface language is honoured.
STEP_KEYS = ("source", "background", "discovery", "review", "potential", "save")


def step_titles(multiple: bool = False) -> dict[str, str]:
    titles = {
        "source": tr("Data & cohort", "자료·코호트"),
        "background": tr("Background & SPOT mean", "배경 제거·SPOT 평균"),
        "discovery": tr("Candidates & regions", "후보·영역"),
        "review": tr("Model fitting & review", "모델 피팅·결과 검토"),
        "potential": tr("Potential summary (+ optional joint fit)",
                        "전위별 정리 (+ 선택 결합 피팅)"),
        "save": tr("Approve & save figure and data", "그림·데이터 승인·저장"),
    }
    if multiple:
        titles["potential"] = tr("Comparison results", "비교 결과")
    return titles


def step_purposes(multiple: bool = False) -> dict[str, str]:
    purposes = {
        "source": tr(
            "Choose single-dataset analysis or add separate datasets for comparison. "
            "Different cohorts are never merged automatically.",
            "단일 자료 분석 또는 여러 자료 비교를 선택하고 실험 폴더를 추가합니다. "
            "서로 다른 코호트는 자동으로 합치지 않습니다.",
        ),
        "background": tr(
            "Check the background-corrected records and the descriptive mean of "
            "the selected SPOTs. Nothing on this step changes the fitting input.",
            "배경 보정된 개별 기록과 선택한 SPOT의 기술 통계 평균을 확인합니다. "
            "이 단계의 어떤 조작도 피팅 입력을 바꾸지 않습니다.",
        ),
        "discovery": tr(
            "Find candidate peaks and build fitting regions (R1, R2 …) from "
            "them. Regions may not overlap, and a candidate belongs to one "
            "region only.",
            "후보 피크를 찾아 피팅 영역(R1, R2 …)을 만듭니다. 영역끼리는 겹칠 수 "
            "없고, 한 후보는 한 영역에만 들어갑니다.",
        ),
        "review": tr(
            "Compare the fitted models of each region and confirm one, run the "
            "final analysis on every record, then review the result and its "
            "evidence.",
            "영역마다 피팅된 모델을 비교해 하나를 확정하고, 모든 기록에 최종 "
            "분석을 실행한 뒤 결과와 근거를 검토합니다.",
        ),
        "potential": tr(
            "Summarize the confirmed result by applied potential. This view "
            "never refits; a joint fit is optional.",
            "확정된 결과를 인가 전위별로 정리합니다. 이 화면은 다시 피팅하지 "
            "않으며 결합 피팅은 선택 사항입니다.",
        ),
        "save": tr(
            "Prepare the figure and its exact CSV, approve them together with a "
            "new output folder, then save. Saving never refits or re-renders.",
            "그림과 정확한 CSV를 준비하고 새 저장 폴더와 함께 승인한 뒤 "
            "저장합니다. 저장은 다시 피팅하거나 그림을 다시 그리지 않습니다.",
        ),
    }
    if multiple:
        purposes["review"] = tr(
            "Confirm one model per region for every cohort, then fit the reviewed "
            "cohorts independently into a new output folder.",
            "코호트마다 영역별 모델을 하나씩 확정한 뒤, 검토한 코호트를 새 저장 폴더에 "
            "각각 독립적으로 피팅합니다.",
        )
        purposes["potential"] = tr(
            "Review the descriptive comparison: each cohort's state, the shared C/A "
            "window audit, figures and references. Nothing here refits or pools cohorts.",
            "기술적 비교 결과를 검토합니다: 코호트별 상태, 공통 C/A 창 감사, 그림과 참조. "
            "이 화면은 다시 피팅하거나 코호트를 합치지 않습니다.",
        )
    return purposes


def step_label(key: str, multiple: bool = False) -> str:
    """``"3 · Candidates & regions"``: the number and title of one step."""
    return f"{STEP_KEYS.index(key) + 1} · {step_titles(multiple)[key]}"


def step_ready_note(key: str, multiple: bool = False) -> str:
    """What an open, unfinished step is ready for: the step rail's note."""
    notes = {
        "source": (tr("Ready to add cohorts", "코호트 추가 가능") if multiple
                   else tr("Ready to load data", "자료 불러오기 가능")),
        "background": tr("Ready to check background", "배경 확인 가능"),
        "discovery": tr("Ready to find candidates", "후보 탐색 가능"),
        "review": tr("Ready to review models", "모델 검토 가능"),
        "potential": (tr("Ready to review results", "결과 검토 가능") if multiple
                      else tr("Ready to review the summary", "정리 검토 가능")),
        "save": tr("Ready to approve and save", "승인·저장 가능"),
    }
    return notes[key]


def unified_progress_flags(workflow: Any) -> tuple[bool, bool, bool, bool, bool, bool]:
    """Project published workflow state onto the six visible steps.

    This reads state only. It deliberately does not navigate, configure, fit,
    approve, or otherwise change the workflow.
    """
    source_ready = bool(
        getattr(workflow, "records", ()) and getattr(workflow, "native_cohort_id", None)
    )
    background_ready = source_ready and getattr(workflow, "background", None) is not None
    draft = getattr(workflow, "draft", None)
    regions_ready = bool(
        background_ready
        and draft is not None
        and getattr(draft, "candidates", None) is not None
        and getattr(draft, "selected_regions", ())
    )
    result = getattr(workflow, "result", None)
    resolved = bool(
        result is not None
        and getattr(result, "plan", None) is not None
        and getattr(result, "draft", None) is None
    )
    review_ready = resolved and getattr(workflow, "a_result_review", None) is not None
    potential_ready = resolved
    save_ready = (
        getattr(workflow, "a_figure_review", None) is not None
        or getattr(workflow, "a_reviewed_export", None) is not None
    )
    return (
        source_ready,
        background_ready,
        regions_ready,
        review_ready,
        potential_ready,
        save_ready,
    )


class UnifiedProgress:
    """Passive six-step progress line backed only by published state."""

    def __init__(self, state: SessionState) -> None:
        self.state = state
        self.flags = unified_progress_flags(state.workflow)
        self.pane = pn.pane.HTML(
            sizing_mode="stretch_width", stylesheets=[theme.component_css()]
        )
        self.state.subscribe(self.render)
        self.render()

    def render(self) -> None:
        self.flags = unified_progress_flags(self.state.workflow)
        items = " · ".join(
            f'<span data-step="{key}" data-complete="{str(complete).lower()}">'
            f"{escape(step_label(key))} "
            f"{tr('done', '완료') if complete else tr('waiting', '대기')}</span>"
            for key, complete in zip(STEP_KEYS, self.flags, strict=True)
        )
        self.pane.object = (
            f'<p class="sers-evidence">{tr("Progress", "진행 상태")}: {items}</p>'
        )

    def layout(self) -> pn.pane.HTML:
        return self.pane


def review_substeps(workflow: Any) -> list[dict[str, Any]]:
    """Step 4's four parts and their state, read from published state only."""
    flags = unified_progress_flags(workflow)
    final_done, review_done = flags[4], flags[3]
    draft = getattr(workflow, "draft", None)
    regions = tuple(getattr(draft, "selected_regions", ()) or ())
    decided = len(tuple(getattr(draft, "partial_decisions", ()) or ()))
    assessed = final_done or bool(tuple(getattr(draft, "recommendations", ()) or ()))
    confirmed = final_done or (bool(regions) and decided >= len(regions))
    return progress_items([
        ("4.1", tr("Assess models", "모델 평가"), assessed, ""),
        ("4.2", tr("Confirm a model per region", "영역별 모델 확정"), confirmed,
         tr(f"{decided} of {len(regions)} confirmed", f"{decided}/{len(regions)} 확정")
         if regions and not confirmed else ""),
        ("4.3", tr("Run the final analysis", "최종 분석"), final_done, ""),
        ("4.4", tr("Approve result and evidence review", "결과·근거 검토 승인"),
         review_done, ""),
    ])


class ReviewProgress:
    """Step 4's own four-part progress, so the analyst sees what comes next."""

    def __init__(self, state: SessionState) -> None:
        self.state = state
        self.pane = pn.pane.HTML(sizing_mode="stretch_width",
                                 stylesheets=[theme.component_css()])
        self.state.subscribe(self.render)
        self.render()

    def render(self) -> None:
        self.pane.object = substeps_html(
            review_substeps(self.state.workflow), tr("Step 4 progress", "4단계 진행"))

    def layout(self) -> pn.pane.HTML:
        return self.pane


class SaveLanes:
    """Step 6's A and joint save lanes, one shown at a time. Presentation only.

    The joint lane keeps its own availability (a linked joint result); the
    switch only chooses which available lane is on screen.
    """

    def __init__(self, state: SessionState, a_lane: Any, c_lane: Any) -> None:
        self.state = state
        css = [theme.component_css()]
        self.switch = pn.widgets.RadioButtonGroup(
            options={tr("A result", "A 결과"): "a", tr("Joint fit", "결합 피팅"): "c"},
            value="a", color="primary", variant="outline",
            stylesheets=css)
        self.note = pn.pane.HTML(stylesheets=css)
        self.a = pn.Column(a_lane, sizing_mode="stretch_width", stylesheets=css)
        self.c = pn.Column(c_lane, sizing_mode="stretch_width", stylesheets=css)
        self.switch.param.watch(lambda _event: self.render(), "value")
        state.subscribe(self.render)
        self.render()

    def joint_available(self) -> bool:
        workflow = self.state.workflow
        return (getattr(workflow, "potential_result", None) is not None
                and bool(getattr(workflow, "joint_role_proposals", ())))

    def render(self) -> None:
        available = self.joint_available()
        if not available and self.switch.value == "c":
            self.switch.value = "a"
            return
        self.switch.visible = available
        self.note.object = (
            '<p class="sers-gate-note">' + escape(tr(
                "Each result is approved and saved on its own; the A approval never "
                "covers the joint fit.",
                "결과마다 따로 승인하고 저장합니다. A 승인이 결합 피팅을 대신하지 않습니다."))
            + "</p>" if available else
            '<p class="sers-gate-note">' + escape(tr(
                "Saving the A result. Joint fit: no result to save.",
                "A 결과를 저장합니다. 결합 피팅: 저장할 결과가 없습니다.")) + "</p>"
        )
        self.a.visible = self.switch.value == "a"
        self.c.visible = self.switch.value == "c"

    def layout(self) -> pn.Column:
        css = [theme.component_css()]
        return pn.Column(
            pn.FlexBox(self.switch, self.note, flex_wrap="wrap", gap="12px",
                       align_items="center", stylesheets=css),
            self.a, self.c, sizing_mode="stretch_width", stylesheets=css,
        )
