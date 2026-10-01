"""The browser console shell: header, status, and the lifecycle controls.

Phase 1 deliberately wires no analysis.  It carries the whole busy, cancel,
reset and error contract, which is the part that is hard to get right and the
part every later section depends on.

Accessibility notes, from DESIGN.md section 8 and a WCAG 2.2 AA review:

* The status line is the single polite live region.  Async status belongs in
  one atomic message rather than several competing regions, so nothing else on
  this surface announces itself.
* Errors use ``role="alert"`` so a failure is announced rather than only
  shown, and the text is never truncated.
* Colour never carries state alone: the status dot is paired with a text state
  word, matching the Tk status footer contract.
* Cancel is enabled only during an uncancelled operation; Reset is disabled
  while busy.  A disabled control states why in its tooltip.
"""

from __future__ import annotations

from typing import Any
from html import escape

from sers_core import workspace_ux as ux

import panel as pn

from . import theme
from .display import format_status_text
from .state import SessionState

#: DESIGN.md section 6: no decorative animation, deterministic redraws.
#: ``Native`` is the only bundled design without transitions of its own.
DESIGN = pn.theme.Native

_STATE_WORDS = {
    "busy": "계산 중",
    "failed": "오류",
    "ready": "준비됨",
}


def _state_word(workflow: Any, pending: bool = False) -> str:
    if workflow.error:
        return _STATE_WORDS["failed"]
    return _STATE_WORDS["busy"] if workflow.busy or pending else _STATE_WORDS["ready"]


def _dot_color(workflow: Any, pending: bool = False) -> str:
    if workflow.error:
        return theme.COLORS["danger"]
    return theme.COLORS["signal"] if workflow.busy or pending else theme.COLORS["accent"]


class ConsoleShell:
    """Header, status line, error alert and the lifecycle buttons."""

    def __init__(self, state: SessionState) -> None:
        self.state = state
        css = [theme.component_css()]

        self.header = pn.pane.HTML(
            '<div class="sers-title">SERS Lab Console</div>'
            '<div class="sers-overline">'
            "STAGED &nbsp;/&nbsp; REPRODUCIBLE &nbsp;/&nbsp; REVIEWABLE</div>",
            stylesheets=css,
            sizing_mode="stretch_width",
        )

        # One polite live region for the whole surface.
        self.status = pn.pane.HTML(stylesheets=css, sizing_mode="stretch_width")

        # Assertive, and only present when there is something to report.
        self.error = pn.pane.HTML(
            stylesheets=css, sizing_mode="stretch_width", visible=False
        )

        self.cancel_button = pn.widgets.Button(
            label="Cancel", color="default", disabled=True,
            description="Enabled while an operation is running.",
            stylesheets=css,
        )
        self.cancel_button.on_click(self._on_cancel)

        self.reset_button = pn.widgets.Button(
            label="Reset", color="default",
            description="Clears the draft and every unpublished result.",
            stylesheets=css,
        )
        self.reset_button.on_click(self._on_reset)
        self.reset_discard_notice = self.state.register_discard_notice(
            pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
        )

        self.state.subscribe(self.render)
        self.render()

    # -- handlers ------------------------------------------------------

    def _on_cancel(self, _event: Any) -> None:
        self.state.workflow.cancel()
        self.state.refresh(force=True)

    def _on_reset(self, _event: Any) -> None:
        if not self.state.confirm_discard(("reset",), self.reset_discard_notice):
            return
        self.state.execute(self.state.workflow.reset, "Reset", background=False)

    # -- rendering -----------------------------------------------------

    def render(self) -> None:
        workflow = self.state.workflow
        notice = self.state.notice
        pending = self.state.pending_label
        word = _state_word(workflow, bool(pending))
        status_text = (
            "계산 오류 · 상세에서 이유를 확인하세요."
            if workflow.error else
            f"{pending} 처리 중… 끝날 때까지 기다려 주세요." if pending
            else format_status_text(workflow.status)
        )
        self.status.object = (
            '<div class="sers-status" role="status" aria-live="polite" '
            'aria-atomic="true">'
            '<span class="sers-status-dot" aria-hidden="true" '
            f'style="background:{_dot_color(workflow, bool(pending))};"></span>'
            f'<span class="sers-state-word">{word}</span>'
            f"<span>{escape(status_text)}</span></div>"
        )

        # A refused action is independent of the accepted worker's outcome.
        messages = (
            (workflow.error, "계산 오류"),
            (notice, f"{self.state.notice_label} 작업 거부"),
        )
        self.error.visible = any(message for message, _label in messages)
        self.error.object = "".join(
            '<div class="sers-error" role="alert">' + escape(label)
            + '<details><summary>상세</summary><pre class="sers-evidence">'
            + escape(str(message)) + '</pre></details></div>'
            for message, label in messages if message
        )

        self.cancel_button.disabled = not workflow.busy
        self.reset_button.disabled = self.state.busy

    # -- layout --------------------------------------------------------

    def layout(self) -> pn.Column:
        css = [theme.component_css()]
        header_band = pn.Column(
            self.header,
            styles={
                "background": theme.COLORS["header"],
                "padding": theme.SPACE["space-4"],
                "border-bottom": f"2px solid {theme.COLORS['header_accent']}",
            },
            sizing_mode="stretch_width",
            stylesheets=css,
        )
        action_strip = pn.Row(
            self.cancel_button, self.reset_button,
            sizing_mode="stretch_width", stylesheets=css,
        )
        return pn.Column(
            header_band,
            pn.Column(
                self.status,
                self.error,
                action_strip,
                self.reset_discard_notice,
                styles={"padding": theme.SPACE["space-4"]},
                sizing_mode="stretch_width",
                stylesheets=css,
            ),
            sizing_mode="stretch_width",
            stylesheets=css,
        )


_FLOW_STEPS = (
    ("source", "1 · 자료·코호트"),
    ("background", "2 · 배경 제거·SPOT 평균"),
    ("discovery", "3 · 후보·영역"),
    ("review", "4 · 모델 피팅·결과 검토"),
    ("potential", "5 · 전위별 정리 (+ 선택 joint 피팅)"),
    ("save", "6 · 그림·데이터 승인·저장"),
)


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
            f"{label} {'완료' if complete else '대기'}</span>"
            for (key, label), complete in zip(_FLOW_STEPS, self.flags, strict=True)
        )
        self.pane.object = f'<p class="sers-evidence">진행 상태: {items}</p>'

    def layout(self) -> pn.pane.HTML:
        return self.pane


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
#: completed automatically, so those wait for "다음 단계".
_AUTO_ADVANCE_FROM = frozenset({"source", "review"})


class StepNavigator:
    """Shows one step at a time; switching steps never touches the workflow.

    Every step stays built, so entered values and widget state survive a
    switch. A step whose prerequisite is not yet published shows a one-line
    reason instead of its disabled controls. When the viewed step is one that
    ends with a single decisive action and a newly published state completes
    it, the view moves on to the next step; the analyst can always go back.
    """

    def __init__(self, state: SessionState, steps: dict[str, pn.Column]) -> None:
        css = [theme.component_css()]
        self.state = state
        self.steps = steps
        self.keys = tuple(steps)
        self.labels = dict(_FLOW_STEPS)
        self.current = self.keys[0]
        self.flags = unified_progress_flags(state.workflow)
        self.selector = pn.widgets.RadioButtonGroup(
            name="분석 단계", options=self._options(), value=self.current,
            button_type="default", sizing_mode="stretch_width", stylesheets=css,
        )
        self.selector.param.watch(self._on_select, "value")
        self.locked_notice = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
        self.previous_button = pn.widgets.Button(
            label="← 이전 단계", stylesheets=css)
        self.next_button = pn.widgets.Button(
            label="다음 단계 →", color="primary", stylesheets=css)
        self.previous_button.on_click(lambda _e: self.show(self._neighbour(-1)))
        self.next_button.on_click(lambda _e: self.show(self._neighbour(+1)))
        self.state.subscribe(self.render)
        self.render()

    # -- state ---------------------------------------------------------

    def is_open(self, key: str) -> bool:
        index = _STEP_PREREQUISITE[key]
        return index is None or self.flags[index]

    def _neighbour(self, offset: int) -> str:
        index = self.keys.index(self.current) + offset
        return self.keys[max(0, min(index, len(self.keys) - 1))]

    def _options(self) -> dict[str, str]:
        options = {}
        for position, key in enumerate(self.keys):
            mark = (
                " ✓" if self.flags[position] and self.is_open(key)
                else "" if self.is_open(key) else " (잠김)"
            )
            options[f"{self.labels[key]}{mark}"] = key
        return options

    # -- navigation ----------------------------------------------------

    def _on_select(self, event: Any) -> None:
        if event.new is not None and event.new != self.current:
            self.show(event.new)

    def show(self, key: str) -> None:
        """Change the visible step. This is presentation only."""
        self.current = key
        self._apply()

    def render(self) -> None:
        previous = self.flags
        self.flags = unified_progress_flags(self.state.workflow)
        position = self.keys.index(self.current)
        completed_now = self.flags[position] and not previous[position]
        if (completed_now and self.current in _AUTO_ADVANCE_FROM
                and position + 1 < len(self.keys)):
            following = self.keys[position + 1]
            if self.is_open(following):
                self.current = following
        # A reset or an upstream change can close the viewed step.
        while not self.is_open(self.current):
            self.current = self.keys[self.keys.index(self.current) - 1]
        self._apply()

    def _apply(self) -> None:
        open_ = self.is_open(self.current)
        for key, step in self.steps.items():
            step.visible = key == self.current and open_
        self.selector.options = self._options()
        if self.selector.value != self.current:
            self.selector.value = self.current
        if open_:
            self.locked_notice.object = ""
        else:
            index = _STEP_PREREQUISITE[self.current]
            needed = self.labels[self.keys[index]] if index < 4 else "4 · 모델 피팅·결과 검토"
            self.locked_notice.object = (
                '<p class="sers-muted-note">'
                f"이 단계는 아직 열리지 않았습니다. 먼저 {escape(needed)}"
                f"{'의 최종 분석을 실행' if index == 4 else '을(를) 마치'}세요.</p>"
            )
        position = self.keys.index(self.current)
        self.previous_button.disabled = position == 0
        following = self.keys[position + 1] if position + 1 < len(self.keys) else None
        self.next_button.disabled = following is None or not self.is_open(following)
        self.next_button.label = (
            f"다음 단계: {self.labels[following]} →" if following else "마지막 단계입니다"
        )

    def layout(self) -> pn.Column:
        css = [theme.component_css()]
        return pn.Column(
            self.selector, self.locked_notice,
            sizing_mode="stretch_width", stylesheets=css,
        )

    def footer(self) -> pn.Row:
        return pn.Row(
            self.previous_button, self.next_button,
            sizing_mode="stretch_width", stylesheets=[theme.component_css()],
        )


def build_app(state: SessionState | None = None) -> pn.Column:
    """Build the console. Pass a state to drive it from a test."""
    from .sections.candidates import CandidateSection
    from .sections.models import ModelSection
    from .sections.potential import PotentialResponseSection
    from .sections.results import ResultSection
    from .sections.source import SourceSection
    from .sections.summary import SummarySection

    pn.config.raw_css = [*pn.config.raw_css, theme.root_css()]
    session = state if state is not None else SessionState()
    shell = ConsoleShell(session)

    # Analyst order. Each section subscribes itself to the session, so a poll
    # that publishes new state re-renders all of them from one tick.
    sections = {
        "source": SourceSection(session),
        "candidates": CandidateSection(session),
        "models": ModelSection(session),
        "results": ResultSection(session),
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
            f'<h2 class="sers-heading">{label}</h2>', stylesheets=css
        )

    # The section entry points are composed once in analyst order. Every step
    # stays in the document; no presentation control changes workflow state.
    steps = {
        "source": pn.Column(
            sections["source"].layout(), sizing_mode="stretch_width", stylesheets=css,
        ),
        "background": pn.Column(
            sections["summary"].layout(), sizing_mode="stretch_width", stylesheets=css,
        ),
        "discovery": pn.Column(
            heading("3 · 후보·영역"),
            sections["source"].discovery_layout(),
            sections["candidates"].layout(),
            sizing_mode="stretch_width",
            stylesheets=css,
        ),
        "review": pn.Column(
            heading("4 · 모델 피팅·결과 검토"),
            sections["models"].layout(),
            sections["results"].review_layout(),
            sizing_mode="stretch_width",
            stylesheets=css,
        ),
        "potential": pn.Column(
            sections["potential"].summary_layout(),
            sizing_mode="stretch_width",
            stylesheets=css,
        ),
        "save": pn.Column(
            heading("6 · 그림·데이터 승인·저장"),
            sections["results"].save_layout(),
            sections["potential"].save_layout(),
            sizing_mode="stretch_width",
            stylesheets=css,
        ),
    }
    # Each existing widget has one parent. The submit/action buttons remain in
    # their numbered steps; editing an advanced input still uses its original
    # SubmitForm snapshot and workflow gate.
    advanced_rows: list[dict[str, Any]] = []

    def advanced_row(widget: Any, description: str, default: Any, unit: str,
                     label: str | None = None) -> pn.Column:
        if label is not None:
            widget.label = label
        pane = pn.pane.HTML(stylesheets=css)
        data = {"widget": widget, "default": default, "unit": unit,
                "changed": False, "pane": pane}
        advanced_rows.append(data)

        def update(_event: Any = None) -> None:
            current = widget.value
            data["changed"] = (list(current) != list(default)
                               if isinstance(default, (tuple, list)) else current != default)
            shown = "비움" if default is None or default == "" else (
                ", ".join(map(str, default)) if isinstance(default, (list, tuple))
                else "예" if default is True else "아니오" if default is False
                else str(default))
            pane.object = (
                f'<p class="sers-muted-note">{escape(description)} '
                f'기본값: {escape(shown)} · 단위: {escape(unit)}'
                + (' · 기본값에서 변경됨' if data["changed"] else '') + '</p>'
            )

        widget.param.watch(update, "value")
        update()
        return pn.Column(widget, pane, stylesheets=css)

    source = sections["source"]
    candidate = sections["candidates"]
    summary = sections["summary"]
    potential = sections["potential"]
    source_widgets = source.form.widgets
    form_widgets = potential.form.widgets
    stage_source = pn.Column(
        advanced_row(source_widgets["endpoint_leveling"],
                     "끝점 직선 기울기를 제거하며 강도 정규화는 하지 않습니다.", False, "없음"),
        stylesheets=css)
    stage_regions = pn.Column(
        advanced_row(candidate.manual_form.widgets["low"],
                     "후보 대신 직접 지정할 영역 시작 파수입니다.", 2200.0, "cm⁻¹"),
        advanced_row(candidate.manual_form.widgets["high"],
                     "후보 대신 직접 지정할 영역 끝 파수입니다.", 2240.0, "cm⁻¹"),
        advanced_row(candidate.padding_input,
                     "선택 피크 양쪽에 더할 피팅 여유 폭입니다.", 200.0, "cm⁻¹"),
        stylesheets=css)
    stage_fit = pn.Column(
        advanced_row(source_widgets["assessment_fit_attempts"],
                     "선별 평가의 최적화 시작점 수입니다.", 2, "시작점"),
        advanced_row(source_widgets["assessment_fit_maxfev"],
                     "선별 평가의 함수 평가 상한입니다.", 1200, "함수 평가"),
        stylesheets=css)
    defaults = ux.settings_form_values(None)
    potential_descriptions = {
        "models": ("비교할 joint-fit 모형을 선택합니다.", "모형 목록", "비교할 모형"),
        "cc_window_low": ("CC 공통 창의 시작 파수입니다.", "cm⁻¹", "CC 창 시작"),
        "cc_window_high": ("CC 공통 창의 끝 파수입니다.", "cm⁻¹", "CC 창 끝"),
        "background": ("joint 피팅의 배경 모형입니다.", "모형", "배경 모형"),
        "knot_spacing_cm1": ("스플라인 배경의 knot 간격입니다.", "cm⁻¹", "knot 간격"),
        "baseline_penalty": ("배경 곡률 억제 강도입니다.", "무차원", "배경 곡률 패널티"),
        "noise_model": ("잔차 잡음 모형입니다.", "모형", "잡음 모형"),
        "starts": ("joint optimizer 시작점 수입니다.", "시작점", "최적화 시작점 수"),
        "max_nfev": ("joint optimizer 함수 평가 상한입니다.", "함수 평가", "최적화 평가 한도"),
        "seed": ("재현 가능한 초기화 난수 시드입니다.", "정수", "난수 시드"),
        "noise_max_iterations": ("잡음 갱신의 최대 반복 횟수입니다.", "반복", "잡음 반복 한도"),
        "noise_tolerance": ("잡음 갱신 수렴 허용오차입니다.", "무차원", "잡음 수렴 허용오차"),
        "minimum_points": ("피팅에 필요한 최소 관측점 수입니다.", "관측점", "최소 관측점 수"),
        "eta": ("eta 초기값입니다.", "무차원", "eta 초기값"),
        "fit_eta": ("eta를 자유롭게 피팅할지 선택합니다.", "없음", "eta 피팅"),
        "asymmetry": ("비대칭 초기값입니다.", "무차원", "비대칭 초기값"),
        "fit_asymmetry": ("비대칭을 자유롭게 피팅할지 선택합니다.", "없음", "비대칭 피팅"),
        "u0": ("기준 전위 offset이며 비워 둘 수 있습니다.", "V", "기준 전위 u0"),
        "reference_record_id": ("기준 기록 ID이며 비워 둘 수 있습니다.", "기록 ID", "기준 기록 ID"),
    }
    inherited_reason = "joint 관측 창과 획득 메타데이터는 확인된 A 원자료 코호트에서 가져옵니다."
    for key, widget in form_widgets.items():
        if key in {"window_low", "window_high", "metadata_path"} or key.startswith("meta_"):
            widget.disabled = True
    stage_joint = pn.Column(
        advanced_row(form_widgets["window_low"], inherited_reason,
                     1700.0, "cm⁻¹"),
        advanced_row(form_widgets["window_high"], inherited_reason,
                     2400.0, "cm⁻¹"),
        advanced_row(form_widgets["settings_path"],
                     "기존에 바인딩된 설정 파일 경로입니다.", "", "파일 경로"),
        advanced_row(form_widgets["metadata_path"], inherited_reason, "", "파일 경로"),
        stylesheets=css)
    metadata_labels = {
        "electrode_id": "전극 ID", "reference_electrode": "기준 전극",
        "laser_power_mw": "레이저 출력", "integration_time_s": "적분 시간",
        "intensity_units": "강도 단위", "sam_compound": "SAM 화합물",
        "batch_id": "배치 ID", "sweep_id": "스윕 ID",
        "acquisition_cohort": "획득 코호트",
    }
    for key, widget in form_widgets.items():
        if key.startswith("meta_"):
            field = key[5:]
            stage_joint.append(advanced_row(widget, inherited_reason,
                                            "", "숫자" if field in {
                                                "laser_power_mw", "integration_time_s"
                                            } else "텍스트", metadata_labels[field]))
    for key, widget in potential.settings_controls.items():
        description, unit, label = potential_descriptions[key]
        stage_joint.append(advanced_row(widget, description, defaults[key], unit, label))

    def role_modes(row: Any) -> pn.Column:
        return pn.Column(
            advanced_row(row.center_mode, "역할 중심의 전위 의존 형태입니다.",
                         "linear", "모드", f"{row.role} 중심 변화 방식"),
            advanced_row(row.width_mode, "역할 폭의 전위 의존 형태입니다.",
                         "constant", "모드", f"{row.role} 폭 변화 방식"),
            stylesheets=css)

    potential.advanced_row_factory = role_modes
    potential.advanced_control_factory = advanced_row
    if potential.joint_roles:
        potential._joint_proposals_key = None
        potential._render_joint_roles()
    else:
        potential.advanced_role_rows.objects = [
            row.basic_layout(css, advanced_row) for row in potential.roles.values()
        ]
        potential.advanced_role_modes.objects = [
            role_modes(row) for row in potential.roles.values()
        ]
    stage_joint.extend((potential.advanced_role_rows, potential.advanced_role_modes,
                        pn.pane.HTML('<h4>추가 역할</h4>', stylesheets=css),
                        potential.custom_role_layout, potential.add_role_button,
                        advanced_row(potential.settings_import_path,
                                     "UTF-8 설정 파일의 settings 또는 form/v1을 검증합니다.",
                                     "", "파일 경로")))
    for widget, description, default, unit in (
        (potential.replicates, "bootstrap 반복 수이며 0은 사용 안 함입니다.", 0, "반복"),
        (potential.block_size, "이동 블록 크기입니다.", 8, "블록"),
        (potential.seed, "bootstrap 재현 시드입니다.", 1337, "정수"),
        (potential.model, "검증할 피팅 모형을 선택합니다.", None, "모형"),
        (potential.shared, "호환 native grid의 블록 공유 여부입니다.", False, "없음"),
    ):
        stage_joint.append(advanced_row(widget, description, default, unit))
    stage_display = pn.Column(
        advanced_row(summary.display_select, "SPOT 평균의 표시 방식만 바꿉니다.",
                     "baseline", "표시 모드"),
        advanced_row(summary.low_target, "낮은 파수 끝점 목표 강도입니다.", 300.0, "counts"),
        advanced_row(summary.high_target, "높은 파수 끝점 목표 강도입니다.", 150.0, "counts"),
        advanced_row(summary.edge_width, "끝점 목표를 평균할 창 폭이며 0은 한 점입니다.",
                     5.0, "cm⁻¹"), stylesheets=css)
    # Each step carries its own advanced settings, collapsed. The screening
    # limits belong to the intake form, so they apply with "설정 적용".
    advanced = {
        "source": (stage_source, heading("모델 피팅 평가 한도 (설정 적용 시 반영)"), stage_fit),
        "background": (stage_display,),
        "discovery": (stage_regions,),
        "potential": (stage_joint,),
    }
    for key, parts in advanced.items():
        panel = pn.Accordion(
            ("고급 설정", pn.Column(*parts, stylesheets=css)),
            stylesheets=css, sizing_mode="stretch_width")
        steps[key].append(panel)
        advanced[key] = panel
    progress = UnifiedProgress(session)
    navigator = StepNavigator(session, steps)

    layout = shell.layout()
    body = pn.Column(
        navigator.layout(),
        *steps.values(),
        navigator.footer(),
        styles={"padding": theme.SPACE["space-4"]},
        sizing_mode="stretch_width",
        stylesheets=css,
    )
    layout.append(body)
    layout.min_width = theme.MIN_VIEWPORT[0]
    session.start_polling()
    # Kept so a caller and the tests can reach the parts without rebuilding.
    layout.shell = shell  # type: ignore[attr-defined]
    layout.session = session  # type: ignore[attr-defined]
    layout.sections = sections  # type: ignore[attr-defined]
    layout.steps = steps  # type: ignore[attr-defined]
    layout.progress = progress  # type: ignore[attr-defined]
    layout.navigator = navigator  # type: ignore[attr-defined]
    layout.advanced_rows = advanced_rows  # type: ignore[attr-defined]
    layout.advanced = advanced  # type: ignore[attr-defined]
    return layout


def serve() -> None:
    """Entry point for ``panel serve`` and for the Windows launcher."""
    # The workflow owns its own worker thread and the shared matplotlib lock is
    # not re-entrant across threads, so the server stays single-threaded.
    pn.config.nthreads = None
    pn.extension(design=DESIGN)
    build_app().servable(title="SERS Lab Console")
