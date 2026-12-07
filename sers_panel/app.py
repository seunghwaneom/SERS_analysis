"""The browser console shell: header band, step list and the step frame.

The shell carries the busy, cancel, reset and error contract every section
depends on, and frames one analysis step at a time: a dark header band with
the status and lifecycle controls, a step list on the left, and the current
step with its title, purpose and previous/next controls on the right.

Accessibility notes, from DESIGN.md section 8 and a WCAG 2.2 AA review:

* The status line is the single polite live region.  Async status belongs in
  one atomic message rather than several competing regions, so nothing else on
  this surface announces itself.
* Errors use ``role="alert"`` so a failure is announced rather than only
  shown, and the text is never truncated.
* Colour never carries state alone: the status dot is paired with a text state
  word, and every step in the step list names its state in words.
* The step list is a ``<nav>`` of real buttons; the viewed step carries
  ``aria-current="step"``.
* Cancel is enabled only during an uncancelled operation; Reset is disabled
  while busy.  A disabled control states why in its tooltip, and a locked next
  step states why in visible text beside the button.
"""

from __future__ import annotations

import re
from html import escape
from pathlib import Path
from typing import Any

import panel as pn
import param
from panel.custom import JSComponent

from sers_core import workspace_ux as ux
from sers_core.ui_text import count_noun, tr

from . import theme
from .display import baseline_label, comparison_progress_lines, format_status_text, progress_items, substeps_html
from .state import SessionState

#: DESIGN.md section 6: no decorative animation, deterministic redraws.
#: ``Native`` is the only bundled design without transitions of its own.
DESIGN = pn.theme.Native


def _state_word(workflow: Any, pending: bool = False) -> str:
    if workflow.error:
        return tr("Error", "오류")
    return (tr("Busy", "계산 중") if workflow.busy or pending
            else tr("Nothing running", "실행 중인 작업 없음"))


def _dot_color(workflow: Any, pending: bool = False) -> str:
    if workflow.error:
        return theme.COLORS["danger"]
    return theme.COLORS["signal"] if workflow.busy or pending else theme.COLORS["accent"]


def _session_text(workflow: Any) -> str:
    """One line naming what the session holds, for the header band."""
    cohort = getattr(workflow, "native_cohort_id", None)
    records = getattr(workflow, "records", ()) or ()
    if cohort:
        name = Path(str(cohort)).name or str(cohort)
        return tr(
            f"Cohort · {name} · {count_noun(len(records), 'record')}",
            f"코호트 · {name} · 기록 {len(records)}개",
        )
    if getattr(workflow, "native_admission", None) is not None:
        return tr("Data loaded · choose a cohort", "자료 불러옴 · 코호트를 고르세요")
    return tr("No data loaded", "불러온 자료 없음")


def _error_summary(message: str) -> str:
    """Keep the failure reason visible, ahead of multiline recovery hints.

    Workers publish ``ExceptionType: message``; refused actions publish the
    message alone. For a traceback, use the exception after the final stack
    rather than a frame, an earlier chained exception, or a trailing note.
    The complete message remains available in the details below the summary.
    """
    lines = str(message).splitlines()
    traceback_starts = [
        index for index, line in enumerate(lines)
        if line.strip() == "Traceback (most recent call last):"
    ]
    start = traceback_starts[-1] + 1 if traceback_starts else 0
    reason_index = next(
        (index for index in range(start, len(lines))
         if lines[index].strip() and (not traceback_starts or not lines[index][0].isspace())),
        None,
    )
    if reason_index is None:
        return ""
    reason = re.sub(r"^[\w.]*(?:Error|Exception):\s*", "", lines[reason_index].strip())
    if reason == "SIF 자동 변환이 중단되어 분석하지 않았습니다.":
        # The SIF adapter puts its context wrapper before per-file causes.
        # Keep the first cause visible; the full path and other failures remain
        # in Details, without repeating a long acquisition filename here.
        cause = next((line.strip() for line in lines[reason_index + 1:] if line.strip()), "")
        if cause:
            return re.sub(r"^.+?\.sif:\s*", "", cause, flags=re.IGNORECASE)
    return reason


class ConsoleShell:
    """Header band: title, session line, status, Cancel and Reset."""

    def __init__(self, state: SessionState) -> None:
        self.state = state
        css = [theme.component_css()]
        button_css = [theme.component_css(), theme.HEADER_BUTTON_CSS]

        self.header = pn.pane.HTML(
            '<div class="sers-title">SERS Lab Console</div>'
            '<div class="sers-overline">'
            "STAGED &nbsp;/&nbsp; REPRODUCIBLE &nbsp;/&nbsp; REVIEWABLE</div>",
            stylesheets=css,
        )
        self.session_info = pn.pane.HTML(stylesheets=css)

        # One polite live region for the whole surface.
        # The status takes the spare width and wraps its message there, so a long
        # message never pushes Cancel and Reset onto a second header row.
        self.status = pn.pane.HTML(stylesheets=css, styles=dict(theme.HEADER_STATUS_STYLES))

        # Assertive, and only present when there is something to report.
        self.error = pn.pane.HTML(
            stylesheets=css, sizing_mode="stretch_width", visible=False
        )

        self.new_window_button = pn.widgets.Button(
            label=tr("New analysis window", "새 분석 창"), color="default",
            description=tr(
                "Open an independent analysis while this one keeps running.",
                "현재 분석을 유지하면서 별도 창에서 새 분석을 시작합니다.",
            ),
            stylesheets=button_css,
        )
        # Run in the click event so opening a window needs no server round trip.
        # Drop the query/hash: a copied Bokeh session ID must never be reused.
        self.new_window_button.js_on_click(code=(
            'window.open(window.location.origin + window.location.pathname, '
            '"_blank", "noopener");'
        ))

        self.update_button = pn.widgets.Button(
            label=tr("Update / refresh", "업데이트 · 새로고침"),
            description=tr(
                "Apply screen and plot patches while keeping this analysis.",
                "현재 분석 결과를 유지하며 화면·그래프 패치를 적용합니다.",
            ),
            stylesheets=button_css,
        )
        self.update_notice = pn.pane.HTML(
            sizing_mode="stretch_width", stylesheets=css, visible=False,
        )

        self.cancel_button = pn.widgets.Button(
            label=tr("Cancel", "취소"), color="default", disabled=True,
            description=tr(
                "Enabled while an operation is running.",
                "계산 중일 때만 누를 수 있습니다.",
            ),
            stylesheets=button_css,
        )
        self.cancel_button.on_click(self._on_cancel)

        self.reset_button = pn.widgets.Button(
            label=tr("Reset…", "초기화…"), color="default",
            description=tr(
                "Clears the draft and every unpublished result.",
                "초안과 저장하지 않은 모든 결과를 지웁니다.",
            ),
            stylesheets=button_css,
        )
        self.reset_button.on_click(self._on_reset)
        self.reset_discard_notice = self.state.register_discard_notice(
            pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
        )
        #: Another surface that owns the header while it is shown, with its
        #: own ``render`` and ``cancel``; ``None`` keeps the single session.
        self.delegate: Any = None

        self.state.subscribe(self.render)
        self.render()

    # -- handlers ------------------------------------------------------

    def _on_cancel(self, _event: Any) -> None:
        if self.delegate is not None:
            self.delegate.cancel()
            return
        self.state.workflow.cancel()
        self.state.refresh(force=True)

    def _on_reset(self, _event: Any) -> None:
        if not self.state.confirm_discard(("reset",), self.reset_discard_notice):
            return
        self.state.execute(
            self.state.workflow.reset, tr("Reset", "초기화"), background=False
        )

    # -- rendering -----------------------------------------------------

    def render(self) -> None:
        if self.delegate is not None:
            self.delegate.render()
            return
        workflow = self.state.workflow
        notice = self.state.notice
        pending = self.state.pending_label
        word = _state_word(workflow, bool(pending))
        status_text = (
            tr("Calculation error · see the details below.",
               "계산 오류 · 상세에서 이유를 확인하세요.")
            if workflow.error else
            tr(f"{pending} in progress… please wait until it finishes.",
               f"{pending} 처리 중… 끝날 때까지 기다려 주세요.") if pending
            else format_status_text(workflow.status)
        )
        self.status.object = (
            '<div class="sers-status" role="status" aria-live="polite" '
            'aria-atomic="true">'
            '<span class="sers-status-dot" aria-hidden="true" '
            f'style="background:{_dot_color(workflow, bool(pending))};"></span>'
            f'<span class="sers-state-word">{word}</span>'
            f'<span class="sers-status__message" title="{escape(status_text)}">'
            f'{escape(status_text)}</span></div>'
        )
        self.session_info.object = (
            f'<div class="sers-session">{escape(_session_text(workflow))}</div>'
        )

        # A refused action is independent of the accepted worker's outcome.
        messages = (
            (workflow.error, tr("Calculation error", "계산 오류")),
            (notice, tr(f"Action refused · {self.state.notice_label}",
                        f"{self.state.notice_label} 작업 거부")),
        )
        self.error.visible = any(message for message, _label in messages)
        self.error.object = "".join(
            '<div class="sers-error" role="alert">' + escape(label)
            + '<p class="sers-error__reason">'
            + escape(_error_summary(str(message))) + "</p>"
            + f'<details><summary>{escape(tr("Details", "상세"))}</summary>'
            '<pre class="sers-evidence">'
            + escape(str(message)) + '</pre></details></div>'
            for message, label in messages if message
        )

        self.cancel_button.disabled = not workflow.busy
        self.reset_button.disabled = self.state.busy

    # -- layout --------------------------------------------------------

    def layout(self) -> pn.Column:
        css = [theme.component_css()]
        header_band = pn.FlexBox(
            self.header,
            self.session_info,
            self.status,
            self.new_window_button,
            self.update_button,
            self.cancel_button,
            self.reset_button,
            flex_wrap="wrap",
            align_items="center",
            gap="12px 24px",
            styles={
                "background": theme.COLORS["header"],
                "padding": f"{theme.SPACE['space-3']} {theme.SPACE['space-6']}",
                "border-bottom": f"2px solid {theme.COLORS['header_accent']}",
                "box-sizing": "border-box",
            },
            sizing_mode="stretch_width",
            stylesheets=css,
        )
        notices = pn.Column(
            self.error,
            self.update_notice,
            self.reset_discard_notice,
            styles={"padding": f"0 {theme.SPACE['space-6']}"},
            sizing_mode="stretch_width",
            stylesheets=css,
        )
        return pn.Column(
            header_band, notices, sizing_mode="stretch_width", stylesheets=css,
        )


class ComparisonHeader:
    """The header contract while the multi-dataset comparison is shown.

    Cancel reaches the folder intake, the comparison run and every independent
    cohort review, and never the single-dataset session. Reset stays hidden: the
    comparison and each cohort review keep their own lifecycle. Presentation only.
    """

    def __init__(self, shell: ConsoleShell, intake: Any) -> None:
        self.shell = shell
        self.intake = intake

    def cancellable(self) -> bool:
        return bool(self.intake.intake_busy or self.intake.comparison.busy or any(
            review.state.busy for review in self.intake.reviews.values()
        ))

    def cancel(self) -> None:
        self.intake.cancel_intake()
        self.intake.comparison.cancel()
        for review in self.intake.reviews.values():
            review.state.workflow.cancel()

    def render(self) -> None:
        shell, intake = self.shell, self.intake
        busy = self.cancellable()
        comparison = intake.comparison
        saved = (
            tr(f"Saved comparison · read-only · {comparison.root.name}",
               f"저장된 비교 · 읽기 전용 · {comparison.root.name}")
            if comparison.saved and comparison.stored is not None and comparison.root is not None
            else ""
        )
        if saved and not intake.items:
            session = saved
        elif intake.membership_current:
            session = tr(
                f"Comparison · {len(intake.confirmed)} confirmed items",
                f"비교 · 확정 항목 {len(intake.confirmed)}개",
            )
        else:
            # An edit after confirming retires that confirmation; say so.
            selected = len(intake.selection.value)
            session = tr(
                f"Comparison · membership not confirmed ({selected} selected)",
                f"비교 · 구성 미확정 (선택 {selected}개)",
            )
        if saved and session != saved:
            # A new comparison is being set up while the saved one is shown.
            session = f"{saved} · {tr('new', '새 비교')}: {session.split(' · ', 1)[1]}"
        shell.session_info.object = '<div class="sers-session">' + escape(session) + "</div>"
        progress = comparison_progress_lines(comparison.workflow.snapshot, comparison.request)
        if intake.intake_busy:
            progress.append(format_status_text(intake.loader.workflow.status))
        for key, review in intake.reviews.items():
            if review.state.busy:
                label = intake._label(key) if key in intake.items else key
                progress.append(f"{label} · {format_status_text(review.state.workflow.status)}")
        status = "<br>".join(escape(line) for line in progress) if progress else escape(
            tr("Busy", "계산 중") if busy else tr("Nothing running", "실행 중인 작업 없음")
        )
        shell.status.object = (
            '<div class="sers-status" role="status" aria-live="polite">'
            + status
            + "</div>"
        )
        # Run and load refusals happen in steps 1 and 4, before step 5 opens.
        notice = intake.comparison.notice
        shell.error.visible = bool(notice)
        shell.error.object = (
            '<div class="sers-error" role="alert">' + escape(tr("Comparison error", "비교 오류"))
            + f'<details><summary>{escape(tr("Details", "상세"))}</summary>'
            '<pre class="sers-evidence">' + escape(str(notice)) + "</pre></details></div>"
            if notice else ""
        )
        shell.cancel_button.visible = True
        shell.cancel_button.disabled = not self.cancellable()
        shell.reset_button.visible = False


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


#: Which published flag opens each step. ``None`` is always open; the index
#: points into ``unified_progress_flags``. Steps 5 and 6 open with a resolved
#: final A result, which is what flag 4 reports.
_STEP_PREREQUISITE = {
    "source": None,
    "background": 0,
    "discovery": 1,
    "review": 2,
    "potential": 4,
    "save": 4,
}


#: Steps whose completion moves the view on by itself. Only the steps that
#: finish with one decisive analyst action: applying a cohort, and approving
#: the A result. Region selection can take several actions and the SPOT view is
#: completed automatically, so those wait for the next-step button.
_AUTO_ADVANCE_FROM = frozenset({"source", "review"})


_RAIL_ESM = """
export function render({ model, el }) {
  // The served page has no viewport tag; without it phones lay out at 980 px.
  if (!document.querySelector('meta[name="viewport"]')) {
    const meta = document.createElement("meta");
    meta.name = "viewport";
    meta.content = "width=device-width, initial-scale=1";
    document.head.append(meta);
  }
  const nav = document.createElement("nav");
  nav.className = "sers-rail";
  const heading = document.createElement("div");
  heading.className = "sers-rail__heading";
  const title = document.createElement("span");
  const count = document.createElement("span");
  count.className = "sers-rail__count";
  heading.append(title, count);
  // Narrow screens show only the current step; the full list opens on demand.
  const toggle = document.createElement("button");
  toggle.type = "button";
  toggle.className = "sers-rail__toggle";
  toggle.setAttribute("aria-expanded", "false");
  toggle.addEventListener("click", () => {
    const open = nav.dataset.open !== "true";
    nav.dataset.open = String(open);
    toggle.setAttribute("aria-expanded", String(open));
  });
  const list = document.createElement("ol");
  list.className = "sers-rail__list";
  nav.append(heading, toggle, list);

  function draw() {
    const root = el.getRootNode();
    const active = root && root.activeElement;
    const focused = active && active.dataset ? active.dataset.step : null;
    nav.setAttribute("aria-label", model.label);
    title.textContent = model.label;
    count.textContent = model.progress_text;
    const viewed = model.steps.find((step) => step.key === model.value);
    toggle.textContent =
      (viewed ? viewed.number + " \u00b7 " + viewed.title : model.label) +
      " \u00b7 " + model.progress_text + " \u25be";
    list.replaceChildren();
    for (const step of model.steps) {
      const item = document.createElement("li");
      const button = document.createElement("button");
      button.type = "button";
      button.className = "sers-rail__step";
      button.dataset.step = step.key;
      button.dataset.status = step.status;
      const current = step.key === model.value;
      if (current) {
        button.setAttribute("aria-current", "step");
      }
      const marker = document.createElement("span");
      marker.className = "sers-rail__marker";
      marker.setAttribute("aria-hidden", "true");
      marker.textContent =
        step.status === "done" && !current ? "\\u2713" : String(step.number);
      const text = document.createElement("span");
      text.className = "sers-rail__text";
      const name = document.createElement("span");
      name.className = "sers-rail__name";
      name.textContent = step.number + " \\u00b7 " + step.title;
      const note = document.createElement("span");
      note.className = "sers-rail__note";
      note.textContent = step.note;
      text.append(name, note);
      button.append(marker, text);
      button.addEventListener("click", () => {
        model.value = step.key;
        nav.dataset.open = "false";
        toggle.setAttribute("aria-expanded", "false");
      });
      item.append(button);
      list.append(item);
      if (focused === step.key) {
        button.focus();
      }
    }
  }

  draw();
  model.on("steps", draw);
  model.on("value", draw);
  model.on("label", draw);
  model.on("progress_text", draw);
  return nav;
}
"""


class StepRail(JSComponent):
    """The step list: one button per step, its state named in words.

    ``value`` is the viewed step key; a click sets it. ``steps`` carries one
    mapping per step with ``key``, ``number``, ``title``, ``status`` (``done``,
    ``open`` or ``locked``) and ``note``.
    """

    value = param.String(default="")
    steps = param.List(default=[])
    label = param.String(default="")
    progress_text = param.String(default="")

    _esm = _RAIL_ESM


class StepNavigator:
    """Shows one step at a time; switching steps never touches the workflow.

    Every step stays built, so entered values and widget state survive a
    switch. A step whose prerequisite is not yet published shows a one-line
    reason instead of its disabled controls. When the viewed step is one that
    ends with a single decisive action and a newly published state completes
    it, the view moves on to the next step; the analyst can always go back.
    """

    def __init__(
        self, state: SessionState, steps: dict[str, pn.Column], comparison_intake: Any = None,
        comparison: Any = None,
    ) -> None:
        css = [theme.component_css()]
        self.state = state
        self.steps = steps
        self.comparison_intake = comparison_intake
        #: The comparison view; its stale marker keeps step 5 from reading done.
        self.comparison = comparison
        self.keys = tuple(steps)
        self.current = self.keys[0]
        self.flags = unified_progress_flags(state.workflow)
        #: The mode of the last render; a mode switch never finishes a step.
        self._rendered_multiple = self.multiple
        #: The comparison result last seen; a new one moves the view to step 5.
        self._stored = (
            comparison_intake.comparison.stored if comparison_intake is not None else None
        )
        self.selector = StepRail(
            value=self.current,
            label=tr("Analysis steps", "분석 단계"),
            sizing_mode="stretch_width",
            stylesheets=[theme.component_css(), theme.RAIL_CSS],
        )
        self.selector.param.watch(self._on_select, "value")
        self.header = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
        self.locked_notice = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
        self.gate_note = pn.pane.HTML(stylesheets=css)
        footer_css = [*css, theme.ACTION_BUTTON_CSS]
        self.previous_button = pn.widgets.Button(
            label=tr("← Previous step", "← 이전 단계"), stylesheets=footer_css)
        # Secondary on purpose: each step's own main action is its one primary.
        self.next_button = pn.widgets.Button(
            label=tr("Next step →", "다음 단계 →"), stylesheets=footer_css)
        self.previous_button.on_click(lambda _e: self.show(self._neighbour(-1)))
        self.next_button.on_click(lambda _e: self.show(self._neighbour(+1)))
        self.state.subscribe(self.render)
        self.render()

    # -- state ---------------------------------------------------------

    @property
    def multiple(self) -> bool:
        """Whether the multi-dataset comparison steps are shown."""
        return self.comparison_intake is not None and self.comparison_intake.multiple

    @property
    def labels(self) -> dict[str, str]:
        """Each step's number and title, in the active language."""
        return {key: step_label(key, self.multiple) for key in self.keys}

    @property
    def results_stale(self) -> bool:
        """Step 5 shows comparison results from before a step 2-4 change."""
        return bool(self.multiple and self.comparison is not None
                    and self.comparison.results_stale)

    def is_open(self, key: str) -> bool:
        intake = self.comparison_intake
        if intake is not None and intake.multiple:
            if key == "source":
                return True
            if key in {"background", "discovery"}:
                return intake.membership_current
            if key == "review":
                # Model decisions and the run follow every cohort's regions.
                return intake.membership_current and self.flags[2]
            if key == "potential":
                # A finished run or a loaded saved comparison, never a draft.
                return intake.comparison.stored is not None
            return False
        index = _STEP_PREREQUISITE[key]
        return index is None or self.flags[index]

    def _neighbour(self, offset: int) -> str:
        index = self.keys.index(self.current) + offset
        return self.keys[max(0, min(index, len(self.keys) - 1))]

    def _prerequisite_label(self, key: str) -> str:
        """The step that must finish first; flag 4 is the final analysis."""
        index = _STEP_PREREQUISITE[key]
        assert index is not None
        return self.labels["review" if index == 4 else self.keys[index]]

    def _unlock_hint(self, key: str) -> str:
        if self.multiple and key == "potential":
            return tr(
                "Run the comparison in step 4, or load a saved comparison in step 1.",
                "4단계에서 비교를 실행하거나 1단계에서 저장된 비교를 불러오세요.",
            )
        if self.multiple and key == "save":
            return tr(
                "Comparison packages are saved in step 4. Switch to Single dataset for "
                "optional joint fitting and reviewed publication.",
                "비교 패키지는 4단계에서 저장합니다. 선택적 결합 피팅과 검토된 출판은 "
                "단일 자료 모드에서 진행하세요.",
            )
        needed = self._prerequisite_label(key)
        if _STEP_PREREQUISITE[key] == 4:
            return tr(
                f"Run the final analysis in {needed} first.",
                f"먼저 {needed}의 최종 분석을 실행하세요.",
            )
        return tr(f"Finish {needed} first.", f"먼저 {needed}을(를) 마치세요.")

    def _waiting_note(self, key: str) -> str:
        """An open step held by the step-4 review approval says so, not "Ready".

        After the final analysis step 4 is not done until its result review is
        approved, and step 6 opens but cannot prepare anything before that.
        """
        if self.multiple or not self.flags[4] or self.flags[3]:
            return ""
        if key == "review":
            return tr("Final analysis done · approve the review (4.4)",
                      "최종 분석 완료 · 검토 승인(4.4) 필요")
        if key == "save":
            return tr("After the step-4 review approval", "4단계 검토 승인 후")
        return ""

    def _done_note(self, key: str) -> str:
        """A short, factual summary of a finished step from published state."""
        workflow = self.state.workflow
        # Each finished step names what finished; the bare word says nothing.
        done = {
            "source": tr("Data loaded", "자료 불러옴"),
            "background": tr("Background done", "배경 완료"),
            "discovery": tr("Regions chosen", "영역 선택됨"),
            "review": tr("Final analysis done", "최종 분석 완료"),
            "potential": tr("Summary available", "정리 확인 가능"),
        }.get(key) or tr("Step done", "단계 완료")
        intake = self.comparison_intake
        if intake is not None and intake.multiple:
            stored = intake.comparison.stored
            items, cohorts = len(intake.confirmed), len(intake.reviews)
            if key == "potential" and stored is not None:
                return tr(f"Result ready to review · {len(stored.statuses)} items",
                          f"결과 검토 가능 · 항목 {len(stored.statuses)}개")
            if key == "source":
                return tr(f"Members confirmed · {items} comparison items",
                          f"구성 확정 · 비교 항목 {items}개")
            if key == "review":
                return tr(f"Comparison fitted · {items} comparison items",
                          f"비교 피팅 완료 · 비교 항목 {items}개")
            return tr(f"All {cohorts} cohorts done", f"코호트 {cohorts}개 모두 완료")
        try:
            if key == "source":
                from sers_core.spot_combination import spot_record_id

                records = tuple(workflow.records)
                spots = len(ux.spot_rows(records, spot_record_id))
                return tr(
                    f"{done} · {count_noun(len(records), 'record')} · "
                    f"{count_noun(spots, 'SPOT')}",
                    f"{done} · 기록 {len(records)} · SPOT {spots}",
                )
            if key == "background":
                background = workflow.background
                method = baseline_label(background.method)
                unconverged = sum(
                    1 for trace in background.traces if trace.converged is False
                )
                if unconverged:
                    return tr(
                        f"{done} · {method} · {unconverged} not converged",
                        f"{done} · {method} · 수렴 경고 {unconverged}건",
                    )
                return f"{done} · {method}"
            if key == "discovery":
                draft = workflow.draft
                candidates = len(draft.candidates.candidates)
                regions = len(draft.selected_regions)
                return tr(
                    f"{done} · {count_noun(candidates, 'candidate')} · "
                    f"{count_noun(regions, 'region')}",
                    f"{done} · 후보 {candidates} · 영역 {regions}",
                )
            if key == "potential":
                rows = tuple(workflow.potential_summary_rows)
                potentials = len({row.potential_v for row in rows
                                  if row.potential_v is not None})
                joint = (
                    tr("joint fit reviewed", "결합 피팅 검토됨")
                    if workflow.potential_result_review is not None else
                    tr("joint fit run", "결합 피팅 실행됨")
                    if workflow.potential_result is not None else
                    tr("joint fit started", "결합 피팅 시작됨")
                    if workflow.joint_role_proposals else
                    tr("no joint fit", "결합 피팅 안 함")
                )
                return tr(f"{done} · {count_noun(potentials, 'potential')} · {joint}",
                          f"{done} · 전위 {potentials} · {joint}")
            if key == "save":
                saved = workflow.a_reviewed_export
                # The workflow publishes the manifest path; name its folder.
                folder = Path(str(saved)).parent.name if saved is not None else ""
                return (
                    tr(f"Saved to {folder}", f"저장됨: {folder}")
                    if saved is not None else
                    tr("Approved · not saved yet", "승인됨 · 저장 전")
                )
        except (AttributeError, TypeError, ValueError):
            # Partially published or placeholder state: the plain word is true.
            return done
        return done

    @property
    def showing_saved(self) -> bool:
        """Step 5 shows a comparison loaded from disk, read-only."""
        intake = self.comparison_intake
        return bool(self.multiple and intake is not None and intake.comparison.saved
                    and intake.comparison.stored is not None)

    def cohort_progress(self, key: str) -> tuple[int, int] | None:
        """How many confirmed cohorts finished a per-cohort step (2-4), of all."""
        intake = self.comparison_intake
        if not self.multiple or intake is None or key not in {"background", "discovery", "review"}:
            return None
        reviews = tuple(intake.reviews.values())
        if not reviews:
            return None

        def finished(workflow: Any) -> bool:
            if key == "background":
                return workflow.background is not None
            draft = workflow.draft
            if draft is None or not draft.selected_regions:
                return False
            if key == "discovery":
                return True
            decided = {item.region_id for item in draft.partial_decisions}
            return all(region.region_id in decided for region in draft.selected_regions)

        return sum(1 for review in reviews if finished(review.state.workflow)), len(reviews)

    def _items(self) -> list[dict[str, Any]]:
        items = []
        saved = self.showing_saved
        for position, key in enumerate(self.keys):
            open_ = self.is_open(key)
            done = self.flags[position] and open_
            status = "done" if done else "open" if open_ else "locked"
            stale = key == "potential" and open_ and self.results_stale
            progress = self.cohort_progress(key) if open_ and not done else None
            cohorts = (
                tr(f"{progress[0]} of {progress[1]} cohorts done",
                   f"코호트 {progress[1]}개 중 {progress[0]}개 완료")
                if progress is not None else ""
            )
            if key == self.current:
                note = tr("Current step", "현재 단계") + (
                    " · " + tr("saved result · read-only", "저장된 결과 · 읽기 전용")
                    if saved and key == "potential"
                    else " · " + tr("step done", "단계 완료") if done
                    else " · " + tr("stale · fit again", "최신 아님 · 다시 피팅") if stale
                    else " · " + cohorts if cohorts
                    else ""
                )
            elif stale:
                note = tr("Stale · fit again", "최신 아님 · 다시 피팅")
            elif saved and key == "potential":
                note = tr("Saved result · read-only", "저장된 결과 · 읽기 전용")
            elif done:
                note = self._done_note(key)
            elif cohorts:
                note = cohorts
            elif open_:
                note = self._waiting_note(key) or step_ready_note(key, self.multiple)
            elif (saved and key in {"background", "discovery", "review"}
                  and not self.comparison_intake.membership_current):
                note = tr("Not used by a saved result", "저장된 결과 보기에는 필요 없음")
            elif self.multiple and key == "save":
                # Multi mode never unlocks step 6; say where comparisons are saved.
                note = tr("Single dataset only · comparisons save in step 4",
                          "단일 자료 전용 · 비교는 4단계에서 저장")
            else:
                needed = self._prerequisite_label(key).split(" · ", 1)[0]
                note = tr(f"Locked · after step {needed}", f"잠김 · {needed}단계 후")
            items.append({
                "key": key,
                "number": position + 1,
                "title": step_titles(self.multiple)[key],
                "status": status,
                "note": note,
            })
        return items

    # -- navigation ----------------------------------------------------

    def _on_select(self, event: Any) -> None:
        if event.new and event.new != self.current:
            self.show(event.new)

    def show(self, key: str) -> None:
        """Change the visible step. This is presentation only."""
        self.current = key
        self._apply()

    def render(self) -> None:
        previous = self.flags
        intake = self.comparison_intake
        if intake is not None and intake.multiple:
            reviews = tuple(intake.reviews.values())
            published = intake.comparison.stored is not None
            self.flags = (
                intake.membership_current,
                bool(reviews) and all(review.state.workflow.background is not None for review in reviews),
                bool(reviews) and all(
                    review.state.workflow.draft is not None
                    and bool(review.state.workflow.draft.selected_regions) for review in reviews
                ),
                # Results from before a step 2-4 change stay shown, not done.
                published, published and not self.results_stale, False,
            )
        else:
            self.flags = unified_progress_flags(self.state.workflow)
        # A mode switch publishes nothing: the other mode's flags never make
        # the viewed step one that was finished just now.
        mode_changed = self.multiple != self._rendered_multiple
        self._rendered_multiple = self.multiple
        position = self.keys.index(self.current)
        completed_now = (self.flags[position] and not previous[position]
                         and not mode_changed)
        if (completed_now and self.current in _AUTO_ADVANCE_FROM
                and position + 1 < len(self.keys)):
            following = self.keys[position + 1]
            if self.is_open(following):
                self.current = following
        stored = intake.comparison.stored if intake is not None else None
        if stored is not None and stored is not self._stored and self.multiple:
            # A run has just finished or a saved comparison was loaded.
            self.current = "potential"
        self._stored = stored
        # A reset or an upstream change can close the viewed step.
        while not self.is_open(self.current):
            self.current = self.keys[self.keys.index(self.current) - 1]
        self._apply()

    def _apply(self) -> None:
        open_ = self.is_open(self.current)
        for key, step in self.steps.items():
            step.visible = key == self.current and open_
        position = self.keys.index(self.current)
        done_count = sum(
            1 for index, key in enumerate(self.keys)
            if self.flags[index] and self.is_open(key)
        )
        intake = self.comparison_intake
        self.selector.param.update(
            steps=self._items(),
            progress_text=(
                tr("Saved result", "저장된 결과")
                if self.showing_saved and intake is not None and not intake.membership_current
                else tr(f"{done_count} of {len(self.keys)} steps done",
                        f"{len(self.keys)}단계 중 {done_count}단계 완료")
            ),
        )
        if self.selector.value != self.current:
            self.selector.value = self.current
        self.header.object = (
            '<div class="sers-step-head">'
            f'<p class="sers-step-overline">'
            f'{escape(tr(f"Step {position + 1} of {len(self.keys)}", f"{position + 1}단계 / {len(self.keys)}"))}'
            '</p>'
            f'<h1 class="sers-step-title">{escape(step_titles(self.multiple)[self.current])}</h1>'
            f'<p class="sers-step-purpose">{escape(step_purposes(self.multiple)[self.current])}</p>'
            '</div>'
        )
        if open_:
            self.locked_notice.object = ""
        else:
            self.locked_notice.object = (
                '<p class="sers-blocked-step" role="status">'
                + escape(tr("This step is not open yet. ", "이 단계는 아직 열리지 않았습니다. "))
                + escape(self._unlock_hint(self.current)) + "</p>"
            )
        labels = self.labels
        self.previous_button.disabled = position == 0
        self.previous_button.label = (
            f"← {labels[self.keys[position - 1]]}" if position
            else tr("← Previous step", "← 이전 단계")
        )
        following = self.keys[position + 1] if position + 1 < len(self.keys) else None
        self.next_button.disabled = following is None or not self.is_open(following)
        self.next_button.label = (
            tr(f"Next: {labels[following]} →", f"다음 단계: {labels[following]} →")
            if following else tr("This is the last step", "마지막 단계입니다")
        )
        if following is not None and not self.is_open(following):
            if self._prerequisite_label(following) == labels[self.current]:
                gate = tr(
                    f"Finish this step to open {labels[following]}.",
                    f"이 단계를 마치면 {labels[following]}이(가) 열립니다.",
                )
            else:
                gate = tr(
                    f"{labels[following]} is locked. ",
                    f"{labels[following]}은(는) 아직 잠겨 있습니다. ",
                ) + self._unlock_hint(following)
        elif following is None:
            gate = tr("This is the last step. After saving, the status bar shows where "
                      "the package was saved.",
                      "마지막 단계입니다. 저장하면 상태줄에 저장 위치가 표시됩니다.")
        else:
            gate = ""
        self.gate_note.object = (
            f'<p class="sers-gate-note">{escape(gate)}</p>' if gate else ""
        )

    def layout(self) -> pn.Column:
        css = [theme.component_css()]
        return pn.Column(
            self.selector, sizing_mode="stretch_width", stylesheets=css,
        )

    def footer(self) -> pn.FlexBox:
        return pn.FlexBox(
            self.previous_button, self.gate_note, self.next_button,
            flex_wrap="wrap",
            align_items="center",
            justify_content="space-between",
            gap="12px",
            styles={
                "background": theme.COLORS["surface"],
                "border": f"1px solid {theme.COLORS['border']}",
                "border-radius": "8px",
                "padding": f"{theme.SPACE['space-3']} {theme.SPACE['space-4']}",
                "margin-top": theme.SPACE["space-4"],
                "box-sizing": "border-box",
            },
            sizing_mode="stretch_width",
            stylesheets=[theme.component_css()],
        )


def _advanced_title(changed: int) -> str:
    if not changed:
        return tr("Advanced settings · all defaults", "고급 설정 · 모두 기본값")
    return tr(
        f"Advanced settings · {changed} changed from default",
        f"고급 설정 · 기본값에서 {changed}개 변경",
    )


def build_app(
    state: SessionState | None = None, *, comparison_intake: Any = None,
    live_update: bool = True,
) -> pn.Column:
    """Build views around retained workflows; updates never create new analyses."""
    from .comparison_state import ComparisonState
    from .sections.comparison_intake import ComparisonIntake
    from .live_update import LiveUpdate, ViewBindings

    session = state if state is not None else SessionState()
    intake = comparison_intake if comparison_intake is not None else ComparisonIntake(ComparisonState())
    bindings = ViewBindings(session, intake)
    try:
        layout = _build_app(session, intake, start_polling=live_update)
    except Exception:
        bindings.capture()
        bindings.detach()
        raise
    bindings.capture()
    layout.view_bindings = bindings
    if live_update:
        layout.live_update = LiveUpdate(layout)
    return layout


def _build_app(session: SessionState, comparison_intake: Any, *, start_polling: bool) -> pn.Column:
    from .sections.candidates import CandidateSection
    from .sections.comparison import ComparisonSection
    from .sections.models import ModelSection
    from .sections.potential import PotentialResponseSection
    from .sections.results import ResultSection
    from .sections.saved_fits import SavedFitsSection
    from .sections.source import SourceSection
    from .sections.summary import SummarySection

    root_css = theme.root_css()
    if root_css not in pn.config.raw_css:
        pn.config.raw_css = [*pn.config.raw_css, root_css]
    shell = ConsoleShell(session)

    saved_fits = SavedFitsSection(session, comparison_intake.comparison)
    # Analyst order. Each section subscribes itself to the session, so a poll
    # that publishes new state re-renders all of them from one tick.
    sections = {
        "source": SourceSection(session),
        "candidates": CandidateSection(session),
        "models": ModelSection(session),
        "results": ResultSection(session),
        "saved_fits": saved_fits,
        # Descriptive only: shares intake and cohort with A, never a fit.
        "summary": SummarySection(session),
        # Opt-in and last: it shares only the worker lifecycle with the staged
        # path, never its records, review, result or exporter.
        "potential": PotentialResponseSection(session),
    }
    theme.bind_disabled_descriptions(shell, *sections.values())
    css = [theme.component_css()]

    def heading(label: str) -> pn.pane.HTML:
        return pn.pane.HTML(
            f'<h2 class="sers-heading">{escape(label)}</h2>', stylesheets=css
        )

    review_progress = ReviewProgress(session)
    save_lanes = SaveLanes(session, sections["results"].save_layout(),
                           sections["potential"].save_layout())
    comparison = ComparisonSection(
        comparison_intake.comparison, request_builder=comparison_intake.build_request,
        blocked_reason=comparison_intake.blocked_reason, model_reviews=comparison_intake.models,
        current_plan_digests=comparison_intake.plan_digests,
    )
    current_review = sections["results"].review_layout()
    current_review.insert(4, saved_fits.save_layout())
    # Dynamic: only the shown tab is rendered. Bokeh keeps every tab in one grid
    # cell, so the tall hidden comparison otherwise left an empty band under the
    # short current-cohort review.
    review_tabs = pn.Tabs(
        (tr("Current cohort", "현재 코호트"), current_review),
        (tr("Compare cohorts", "코호트 비교"), comparison.layout()),
        dynamic=True, sizing_mode="stretch_width", stylesheets=css,
    )

    # The section entry points are composed once in analyst order. Every step
    # stays in the document; no presentation control changes workflow state.
    # The shell prints each step's title, so sections bring sub-headings only.
    steps = {
        "source": pn.Column(
            comparison_intake.mode, sections["source"].layout(), comparison_intake.layout(),
            saved_fits.load_layout(),
            sizing_mode="stretch_width", stylesheets=css,
        ),
        "background": pn.Column(
            sections["summary"].layout(), comparison_intake.background,
            sizing_mode="stretch_width", stylesheets=css,
        ),
        "discovery": pn.Column(
            sections["source"].discovery_layout(),
            sections["candidates"].layout(),
            comparison_intake.discovery,
            sizing_mode="stretch_width",
            stylesheets=css,
        ),
        "review": pn.Column(
            review_progress.layout(),
            sections["models"].layout(),
            review_tabs,
            sizing_mode="stretch_width",
            stylesheets=css,
        ),
        "potential": pn.Column(
            sections["potential"].summary_layout(),
            sizing_mode="stretch_width",
            stylesheets=css,
        ),
        "save": pn.Column(
            save_lanes.layout(),
            sizing_mode="stretch_width",
            stylesheets=css,
        ),
    }

    def review_context(_event: Any = None) -> None:
        single = not comparison_intake.multiple
        for item in steps["review"].objects[:2]:
            item.visible = single and review_tabs.active == 0

    review_tabs.param.watch(review_context, "active")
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
    defaults = ux.settings_form_values(None)
    model_unit = tr("model", "모형")
    starts_unit = tr("starts", "시작점")
    evaluations_unit = tr("function evaluations", "함수 평가")
    dimensionless = tr("dimensionless", "무차원")
    integer_unit = tr("integer", "정수")
    potential_descriptions = {
        "models": (tr("Joint-fit models to compare.", "비교할 결합 피팅 모형을 선택합니다."),
                   tr("model list", "모형 목록"), tr("Models to compare", "비교할 모형")),
        "background": (tr("Background model of the joint fit.", "결합 피팅의 배경 모형입니다."),
                       model_unit, tr("Background model", "배경 모형")),
        "knot_spacing_cm1": (tr("Knot spacing of the spline background.", "스플라인 배경의 knot 간격입니다."),
                             cm1, tr("Knot spacing", "knot 간격")),
        "baseline_penalty": (tr("Strength of the background curvature penalty.", "배경 곡률 억제 강도입니다."),
                             dimensionless, tr("Background curvature penalty", "배경 곡률 패널티")),
        "noise_model": (tr("Residual noise model.", "잔차 잡음 모형입니다."),
                        model_unit, tr("Noise model", "잡음 모형")),
        "starts": (tr("Number of 결합 최적화기 starts.", "결합 최적화기 시작점 수입니다."),
                   starts_unit, tr("Optimizer starts", "최적화 시작점 수")),
        "max_nfev": (tr("Function-evaluation limit of the 결합 최적화기.", "결합 최적화기 함수 평가 상한입니다."),
                     evaluations_unit, tr("Optimizer evaluation limit", "최적화 평가 한도")),
        "seed": (tr("Random seed for a reproducible initialization.", "재현 가능한 초기화 난수 시드입니다."),
                 integer_unit, tr("Random seed", "난수 시드")),
        "noise_max_iterations": (tr("Maximum iterations of the noise update.", "잡음 갱신의 최대 반복 횟수입니다."),
                                 tr("iterations", "반복"), tr("Noise iteration limit", "잡음 반복 한도")),
        "noise_tolerance": (tr("Convergence tolerance of the noise update.", "잡음 갱신 수렴 허용오차입니다."),
                            dimensionless, tr("Noise convergence tolerance", "잡음 수렴 허용오차")),
        "minimum_points": (tr("Minimum number of observed points a fit needs.", "피팅에 필요한 최소 관측점 수입니다."),
                           tr("points", "관측점"), tr("Minimum points", "최소 관측점 수")),
        "eta": (tr("Initial eta.", "eta 초기값입니다."), dimensionless, tr("Initial eta", "eta 초기값")),
        "fit_eta": (tr("Whether eta is fitted freely.", "eta를 자유롭게 피팅할지 선택합니다."),
                    none_unit, tr("Fit eta", "eta 피팅")),
        "asymmetry": (tr("Initial asymmetry.", "비대칭 초기값입니다."),
                      dimensionless, tr("Initial asymmetry", "비대칭 초기값")),
        "fit_asymmetry": (tr("Whether asymmetry is fitted freely.", "비대칭을 자유롭게 피팅할지 선택합니다."),
                          none_unit, tr("Fit asymmetry", "비대칭 피팅")),
        "u0": (tr("Reference potential offset; may be left empty.", "기준 전위 offset이며 비워 둘 수 있습니다."),
               "V", tr("Reference potential u0", "기준 전위 u0")),
        "reference_record_id": (tr("Reference record ID; may be left empty.", "기준 기록 ID이며 비워 둘 수 있습니다."),
                                tr("record ID", "기록 ID"), tr("Reference record ID", "기준 기록 ID")),
    }
    inherited_reason = tr(
        "The joint observation window and acquisition metadata come from the confirmed A raw cohort.",
        "결합 피팅 관측 창과 획득 메타데이터는 확인된 A 원자료 코호트에서 가져옵니다.",
    )
    path_unit = tr("file path", "파일 경로")
    for key, widget in form_widgets.items():
        if key in {"window_low", "window_high", "metadata_path"} or key.startswith("meta_"):
            widget.disabled = True
    stage_joint = pn.Column(
        advanced_row(form_widgets["window_low"], inherited_reason, 1700.0, cm1),
        advanced_row(form_widgets["window_high"], inherited_reason, 2400.0, cm1),
        advanced_row(form_widgets["settings_path"],
                     tr("Path of the settings file already bound.", "기존에 바인딩된 설정 파일 경로입니다."),
                     "", path_unit),
        advanced_row(form_widgets["metadata_path"], inherited_reason, "", path_unit),
        stylesheets=css)
    metadata_labels = {
        "electrode_id": tr("Electrode ID", "전극 ID"),
        "reference_electrode": tr("Reference electrode", "기준 전극"),
        "laser_power_mw": tr("Laser power", "레이저 출력"),
        "integration_time_s": tr("Integration time", "적분 시간"),
        "intensity_units": tr("Intensity units", "강도 단위"),
        "sam_compound": tr("SAM compound", "SAM 화합물"),
        "batch_id": tr("Batch ID", "배치 ID"),
        "sweep_id": tr("Sweep ID", "스윕 ID"),
        "acquisition_cohort": tr("Acquisition cohort", "획득 코호트"),
    }
    for key, widget in form_widgets.items():
        if key.startswith("meta_"):
            field = key[5:]
            stage_joint.append(advanced_row(
                widget, inherited_reason, "",
                tr("number", "숫자") if field in {"laser_power_mw", "integration_time_s"}
                else tr("text", "텍스트"),
                metadata_labels[field]))
    for key, widget in potential.settings_controls.items():
        description, unit, label = potential_descriptions[key]
        stage_joint.append(advanced_row(widget, description, defaults[key], unit, label))

    def role_modes(row: Any) -> pn.Column:
        return pn.Column(
            advanced_row(row.center_mode,
                         tr("How the role center depends on potential.", "역할 중심의 전위 의존 형태입니다."),
                         "linear", tr("mode", "모드"),
                         tr(f"{row.role} center mode", f"{row.role} 중심 변화 방식")),
            advanced_row(row.width_mode,
                         tr("How the role width depends on potential.", "역할 폭의 전위 의존 형태입니다."),
                         "constant", tr("mode", "모드"),
                         tr(f"{row.role} width mode", f"{row.role} 폭 변화 방식")),
            stylesheets=css)

    potential.advanced_row_factory = role_modes
    potential.advanced_control_factory = advanced_row
    if potential.joint_roles:
        potential._joint_proposals_key = None
        potential._render_joint_roles()
    else:
        potential.advanced_role_rows.objects = [
            row.basic_layout(css, advanced_row)
            for row in potential.shown_guided_roles().values()
        ]
        potential.advanced_role_modes.objects = [
            role_modes(row) for row in potential.shown_guided_roles().values()
        ]
    stage_joint.extend((
        potential.advanced_role_rows, potential.advanced_role_modes,
        pn.pane.HTML(f'<h4>{escape(tr("Additional roles", "추가 역할"))}</h4>',
                     stylesheets=css),
        potential.custom_role_layout, potential.add_role_button))
    # The settings-file path sits with its apply button in step 5's
    # "Settings files" fold, not here.
    for widget, description, default, unit in (
        (potential.replicates,
         tr("Bootstrap replicates; 0 turns it off.", "bootstrap 반복 수이며 0은 사용 안 함입니다."),
         0, tr("replicates", "반복")),
        (potential.block_size, tr("Moving-block size.", "이동 블록 크기입니다."),
         8, tr("blocks", "블록")),
        (potential.seed, tr("Bootstrap random seed.", "bootstrap 재현 시드입니다."),
         1337, integer_unit),
        (potential.model, tr("Fitted model to validate.", "검증할 피팅 모형을 선택합니다."),
         None, model_unit),
        (potential.shared,
         tr("Whether blocks are shared across compatible native grids.",
            "호환 native grid의 블록 공유 여부입니다."),
         False, none_unit),
    ):
        stage_joint.append(advanced_row(widget, description, default, unit))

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
    progress = UnifiedProgress(session)
    navigator = StepNavigator(session, steps, comparison_intake, comparison=comparison)

    def open_saved_comparison() -> None:
        comparison_intake.mode.value = "multiple"
        review_tabs.active = 1
        navigator.show("potential")

    saved_fits.open_comparison = open_saved_comparison
    comparison_host = pn.Column(sizing_mode="stretch_width", visible=False, stylesheets=css)

    def place_comparison(_event: Any = None) -> None:
        # Replay is independent of the current-cohort prerequisite. Keep every
        # gated step hidden, and move the one tab widget into the locked-step
        # notice area rather than duplicating it or opening a workflow gate.
        locked_review = (not comparison_intake.multiple and navigator.current == "review"
                         and not navigator.is_open("review"))
        if locked_review:
            steps["review"].objects = [item for item in steps["review"] if item is not review_tabs]
            comparison_host.objects = [review_tabs]
        else:
            comparison_host.clear()
            if review_tabs not in steps["review"].objects:
                steps["review"].append(review_tabs)
        current_review.visible = not locked_review
        comparison_host.visible = locked_review

    navigator.selector.param.watch(place_comparison, "value")
    session.subscribe(place_comparison)
    place_comparison()

    header = ComparisonHeader(shell, comparison_intake)
    # Folder loads publish on the intake's own loader, so the header shows them
    # as busy and cancellable as they start and finish.
    comparison_intake.loader.subscribe(shell.render)
    potential_summary = steps["potential"][0]
    run_layout, results_layout = comparison.run_layout(), comparison.results_layout()
    placed = {"multiple": False}

    def place_comparison_parts(multiple: bool) -> None:
        # One parent per widget. Multi-dataset mode moves the saved-comparison
        # loader to step 1, the run controls to step 4 and the results to
        # step 5; single-dataset mode keeps them together in the compare tab.
        if multiple == placed["multiple"]:
            return
        placed["multiple"] = multiple
        source, combined = steps["source"], comparison.layout()
        loaders = [comparison.load_path, comparison.load_button]
        if multiple:
            combined.clear()
            anchor = source.objects.index(comparison_intake.layout()) + 1
            source.objects = [*source.objects[:anchor], *loaders, *source.objects[anchor:]]
            steps["review"].append(run_layout)
            steps["potential"].insert(0, results_layout)
        else:
            source.objects = [item for item in source.objects if item not in loaders]
            steps["review"].remove(run_layout)
            steps["potential"].remove(results_layout)
            combined.objects = [*loaders, run_layout, results_layout]

    def comparison_context() -> None:
        multiple = comparison_intake.multiple
        shell.delegate = header if multiple else None
        shell.reset_button.visible = not multiple
        shell.render()
        steps["source"][1].visible = not multiple
        comparison_intake.layout().visible = multiple
        steps["background"][0].visible = not multiple
        comparison_intake.background.visible = multiple
        for item in steps["discovery"].objects[:2]:
            item.visible = not multiple
        comparison_intake.discovery.visible = multiple
        advanced["source"].visible = not multiple
        advanced["background"].visible = not multiple
        advanced["potential"].visible = not multiple
        potential_summary.visible = not multiple
        review_tabs.visible = not multiple
        leaving = placed["multiple"] and not multiple
        place_comparison_parts(multiple)
        if multiple:
            review_tabs.active = 1
        elif leaving:
            # Back in single-dataset mode, step 4 opens on this cohort's review.
            review_tabs.active = 0
        review_context()
        comparison.render()
        navigator.render()
        place_comparison()

    comparison_intake.subscribe(comparison_context)
    comparison_context()

    layout = shell.layout()
    rail = navigator.layout()
    rail.styles = {"flex": "1 1 240px", "max-width": "320px"}
    rail.css_classes = ["sers-rail-host"]
    main = pn.Column(
        navigator.header,
        navigator.locked_notice,
        *steps.values(),
        comparison_host,
        navigator.footer(),
        styles={"flex": "999 1 640px", "min-width": "0"},
        stylesheets=css,
    )
    body = pn.FlexBox(
        rail, main,
        flex_wrap="wrap",
        align_items="flex-start",
        gap=theme.SPACE["space-6"],
        styles={"padding": theme.SPACE["space-6"], "box-sizing": "border-box"},
        sizing_mode="stretch_width",
        stylesheets=[*css, theme.RESPONSIVE_CSS],
    )
    layout.append(body)
    layout.min_width = theme.MIN_VIEWPORT[0]
    if start_polling:
        session.start_polling()
        comparison.state.start_polling()
    document = pn.state.curdoc
    if start_polling and document is not None and document.session_context is not None:
        pn.state.on_session_destroyed(lambda _context: comparison_intake.close())
    # Kept so a caller and the tests can reach the parts without rebuilding.
    layout.shell = shell  # type: ignore[attr-defined]
    layout.session = session  # type: ignore[attr-defined]
    layout.sections = sections  # type: ignore[attr-defined]
    layout.steps = steps  # type: ignore[attr-defined]
    layout.progress = progress  # type: ignore[attr-defined]
    layout.review_progress = review_progress  # type: ignore[attr-defined]
    layout.save_lanes = save_lanes  # type: ignore[attr-defined]
    layout.navigator = navigator  # type: ignore[attr-defined]
    layout.advanced_rows = advanced_rows  # type: ignore[attr-defined]
    layout.advanced = advanced  # type: ignore[attr-defined]
    layout.comparison = comparison  # type: ignore[attr-defined]
    setattr(layout, "comparison_intake", comparison_intake)
    layout.review_tabs = review_tabs  # type: ignore[attr-defined]
    layout.comparison_host = comparison_host  # type: ignore[attr-defined]
    return layout


def serve() -> None:
    """Entry point for ``panel serve`` and for the Windows launcher."""
    # Callbacks stay on the document owner thread. Each session's workflow
    # runs analysis in its own worker; Matplotlib rendering keeps its lock.
    pn.config.nthreads = None
    pn.config.reuse_sessions = False
    pn.extension(design=DESIGN)
    build_app().servable(title="SERS Lab Console")
