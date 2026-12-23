"""Single-session controls, status, and error details."""
from __future__ import annotations

import re
from html import escape
from pathlib import Path
from typing import Any

import panel as pn

from sers_core.ui_text import count_noun, tr

from . import theme
from .display import format_status_text
from .state import SessionState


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
        shrink_css = [*css, theme.CONTAINER_SHRINK_CSS]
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
            stylesheets=shrink_css,
        )
        notices = pn.Column(
            self.error,
            self.update_notice,
            self.reset_discard_notice,
            styles={"padding": f"0 {theme.SPACE['space-6']}"},
            sizing_mode="stretch_width",
            stylesheets=shrink_css,
        )
        return pn.Column(
            header_band, notices, sizing_mode="stretch_width", stylesheets=shrink_css,
        )
