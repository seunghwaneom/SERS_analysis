"""Comparison submissions, replay, progress and freshness of the published result."""

from __future__ import annotations

from dataclasses import replace
from html import escape
from typing import Any, Callable

import panel as pn

from sers_core import multicohort
from sers_core.multicohort_store import StoredComparison
from sers_core.multicohort_types import ComparisonRequest
from sers_core.ui_text import tr

from .. import theme
from ..comparison_state import ComparisonState
from ..display import comparison_progress_lines
from ..state import SubmitForm
from .comparison_intake import IntakeItem, display_label


def summary_counts(stored: StoredComparison | None) -> str:
    counts = ""
    if stored is not None:
        shown = sum(entry.cohort_id in stored.cohorts for entry in stored.request.cohorts)
        not_shown = len(stored.request.cohorts) - shown
        reference_rows = sum(len(rows) for rows in stored.references.values())
        counts = (
            '<ul class="sers-facts" aria-label="'
            + escape(tr("Comparison counts", "비교 개수"), quote=True)
            + f'" data-shown="{shown}" data-not-shown="{not_shown}" '
            f'data-reference-rows="{reference_rows}">' + "".join(
                f'<li class="sers-fact"><span class="sers-fact__value">{value}</span> '
                + escape(label) + "</li>" for value, label in (
                    (shown, tr("cohorts with results shown", "결과를 표시하는 코호트")),
                    (not_shown, tr("cohorts without results (reason in the table)",
                                   "결과가 없는 코호트 (이유는 표에)")),
                    (reference_rows, tr("reference rows, no applied potential",
                                        "참조 기록, 인가 전위 없음")),
                )
            ) + "</ul>"
        )
    return counts


class ComparisonRun:
    """Keep the run controls and the submitted review snapshot together."""

    def __init__(
        self, state: ComparisonState, *,
        request_builder: Callable[[], ComparisonRequest] | None = None,
        blocked_reason: Callable[[], str | None] | None = None,
        current_plan_digests: Callable[[], dict[str, str | None]] | None = None,
        current_membership: Callable[[], dict[str, IntakeItem]] | None = None,
    ) -> None:
        from .comparison import default_output_folder

        self.state = state
        self.request_builder = request_builder
        self.blocked_reason = blocked_reason
        #: Current reviewed plan digest by cohort id; None or absent when unresolved.
        self.current_plan_digests = current_plan_digests
        self.current_membership = current_membership
        css = [theme.component_css()]
        self.output = pn.widgets.TextInput(
            label=tr("New comparison output folder", "새 비교 저장 폴더"),
            value=default_output_folder(), sizing_mode="stretch_width", stylesheets=css,
        )
        # Live view patches retain the running engine, which may predate this option.
        self._worker_count = getattr(multicohort, "comparison_worker_count", None)
        self.workers = pn.widgets.Select(
            label=tr("Concurrent fitting datasets", "동시 피팅 데이터셋 수"),
            options={
                tr("Automatic (up to 4)", "자동 (최대 4개)"): 0,
                tr("1 (sequential)", "1개 (순차 실행)"): 1,
                "2": 2, "4": 4, "8": 8,
            },
            value=0, visible=self._worker_count is not None,
            sizing_mode="stretch_width", stylesheets=css,
        )
        #: The folder of the started run, until that run has finished.
        self._run_output: str | None = None
        self.form = SubmitForm(
            {"output": self.output, "workers": self.workers},
            submit_label=tr("Fit reviewed cohorts independently", "검토한 코호트 독립 피팅"),
            on_submit=self._run, stylesheets=css,
        )
        self.cancel_button = pn.widgets.Button(
            label=tr("Cancel comparison", "비교 취소"), stylesheets=css,
        )
        self.cancel_button.on_click(lambda _event: state.cancel())
        self.load_path = pn.widgets.TextInput(
            label=tr("Saved comparison folder", "저장된 비교 폴더"),
            placeholder=tr("Saved comparison folder", "저장된 비교 폴더"),
            sizing_mode="stretch_width", stylesheets=css,
        )
        self.load_button = pn.widgets.Button(
            label=tr("Load saved comparison", "저장된 비교 불러오기"), stylesheets=css,
        )
        self.load_button.on_click(self._load)
        self.notice = pn.pane.HTML(stylesheets=css, sizing_mode="stretch_width")
        self.stale_banner = pn.pane.HTML(stylesheets=css, sizing_mode="stretch_width")
        self.saved_banner = pn.pane.HTML(stylesheets=css, sizing_mode="stretch_width")
        self.run_reason = theme.wrapping_prose(sizing_mode="stretch_width", stylesheets=css)
        self._css = css

    def _build_run_layout(self, model_reviews: Any) -> None:
        css = self._css
        self._run_layout = pn.Column(
            pn.pane.HTML('<h3 class="sers-heading">'
                         + escape(tr("Per-cohort model decisions", "코호트별 모델 확정")) + "</h3>",
                         stylesheets=css),
            model_reviews if model_reviews is not None else pn.Column(),
            theme.wrapping_prose(tr(
                "Applied cohorts require confirmed model decisions. Standalone references use the "
                "existing unambiguous automatic policy; unresolved references remain unavailable.",
                "인가 전위 코호트는 모델 확정이 필요합니다. 독립 참조는 기존의 명확한 자동 정책을 "
                "사용하며 미해결 참조는 비교값을 제공하지 않습니다.",
            ), sizing_mode="stretch_width", stylesheets=css),
            self.output, self.workers,
            theme.wrapping_prose(tr(
                "Fit datasets in separate processes. Automatic uses up to 4, limited by "
                "the available CPUs and number of datasets. More workers use more memory.",
                "데이터셋을 별도 프로세스에서 동시에 피팅합니다. 자동은 CPU와 데이터셋 수에 "
                "맞춰 최대 4개를 실행합니다. 동시 실행 수가 많을수록 메모리를 더 사용합니다.",
            ) if self._worker_count is not None else tr(
                "This server keeps its existing fitting settings. Save results and restart "
                "the server to change concurrent fitting settings.",
                "현재 서버의 기존 피팅 설정을 유지합니다. 동시 피팅 설정을 변경하려면 "
                "결과를 저장한 뒤 서버를 다시 실행하세요.",
            ), sizing_mode="stretch_width", stylesheets=css),
            self.form.submit_button, self.run_reason, self.cancel_button,
            sizing_mode="stretch_width", stylesheets=css,
        )

    def _run(self, submitted: dict[str, Any]) -> None:
        try:
            if not submitted["output"].strip():
                raise ValueError(tr("Choose a new output folder.", "새 저장 폴더를 선택하세요."))
            if self.request_builder is None:
                raise ValueError(tr(
                    "Select and review comparison cohorts in steps 1-3.",
                    "1~3단계에서 비교 코호트를 선택하고 검토하세요.",
                ))
            request = self.request_builder()
            if self._worker_count is not None:
                request = replace(request, workers=self._worker_count(
                    len(request.cohorts), submitted["workers"],
                ))
            membership = self.current_membership() if self.current_membership is not None else {}
            self.state.run(request, submitted["output"])
            self.state.run_membership = membership
            self._run_output = submitted["output"].strip()
        except (ValueError, TypeError, KeyError, OSError, RuntimeError) as exc:
            self.state.notice = str(exc)
            # Every view of this state, a console header included, shows it.
            self.state._notify()

    def _load(self, _event: Any = None) -> None:
        try:
            self.state.load(self.load_path.value)
        except (ValueError, TypeError, KeyError, OSError) as exc:
            self.state.notice = str(exc)
            self.state._notify()

    def _changed_items(self) -> list[str]:
        """Compare submitted membership and plans, never unconfirmed checkbox edits."""
        request = self.state.request
        submitted = getattr(self.state, "run_membership", None)
        if request is None or self.state.saved or submitted is None:
            return []
        changed: dict[str, str] = {}
        if self.current_membership is not None:
            current_items = self.current_membership()
            for key, item in (submitted | current_items).items():
                if current_items.get(key) != submitted.get(key):
                    changed[key] = display_label(item.entry)
        if self.current_plan_digests is not None:
            current = self.current_plan_digests()
            for entry in request.cohorts:
                key = entry.cohort_id
                if key not in current or current[key] != entry.plan_sha256:
                    changed[key] = display_label(entry)
            recorded = {entry.cohort_id for entry in request.cohorts}
            for key in current:
                if key not in recorded:
                    changed.setdefault(key, key)
        return list(changed.values())

    @property
    def results_stale(self) -> bool:
        """The shown run predates a change to confirmed membership or reviewed plans."""
        return bool(self._changed_items())

    def _render_run_status(self) -> None:
        reason = self.blocked_reason() if self.blocked_reason is not None else (
            None if self.request_builder is not None else
            tr("Select and review comparison cohorts in steps 1-3.",
               "1~3단계에서 비교 코호트를 선택하고 검토하세요.")
        )
        running = tr(
            f"Running comparison · up to {self.state.request.workers} datasets at once",
            f"비교 실행 중 · 최대 {self.state.request.workers}개 데이터셋 동시 피팅",
        ) if self.state.busy and self.state.request is not None else ""
        running_html = '<p role="status">' + escape(running) + "</p>" if running else ""
        progress = comparison_progress_lines(self.state.workflow.snapshot, self.state.request)
        if progress:
            running_html += "<p>" + "<br>".join(escape(line) for line in progress) + "</p>"
        self.run_reason.object = theme.prose_html(reason or "") + running_html
        changed = ", ".join(self._changed_items())
        self.stale_banner.object = (
            '<div class="sers-error" role="alert">' + escape(tr(
                f"These results predate changes in steps 1–4 ({changed}). "
                "Fit the reviewed cohorts again to update them.",
                f"1~4단계에서 비교 구성이나 분석 계획을 변경하기 전의 결과입니다 ({changed}). "
                "검토한 코호트를 다시 피팅해 갱신하세요.",
            )) + "</div>" if changed else ""
        )
        root = self.state.root
        self.saved_banner.object = (
            '<p class="sers-muted-note" role="status"><b>' + escape(tr(
                "Saved comparison · read-only.", "저장된 비교 · 읽기 전용.",
            )) + "</b> " + escape(tr(
                f"Shows the cohorts, model decisions and common windows recorded in {root}. "
                "Nothing here refits or reloads spectra; to change anything, set up a new "
                "comparison in steps 1-4.",
                f"{root}에 기록된 코호트·모델 결정·공통 창을 보여 줍니다. 여기서는 다시 피팅하거나 "
                "스펙트럼을 다시 읽지 않습니다. 바꾸려면 1~4단계에서 새 비교를 구성하세요.",
            )) + "</p>"
            if self.state.saved and self.state.stored is not None and root is not None else ""
        )
        saved_fits = getattr(self.state, "saved_fit_paths", ())
        if self.state.saved and self.state.stored is not None and root is None and saved_fits:
            dataset_count = len(self.state.stored.request.cohorts)
            self.saved_banner.object = '<p class="sers-muted-note" role="status">' + escape(tr(
                f"Comparing {dataset_count} datasets from {len(saved_fits)} saved folders. "
                "Original curves, fitting windows, references and warnings are retained; "
                "no spectra are reloaded or refitted.",
                f"저장 폴더 {len(saved_fits)}개의 데이터셋 {dataset_count}개를 비교합니다. "
                "원래 곡선·피팅 영역·참조·경고를 유지하며 원본 스펙트럼을 다시 읽거나 재피팅하지 않습니다.",
            )) + "</p><ol>" + "".join("<li>" + escape(str(path)) + "</li>" for path in saved_fits) + "</ol>"
        self.form.submit_button.disabled = self.state.busy or reason is not None
        self.workers.disabled = self.state.busy
        self.cancel_button.disabled = not self.state.busy
        self.load_button.disabled = self.state.busy
        self.notice.object = (
            '<div class="sers-error" role="alert">' + escape(self.state.notice) + "</div>"
            if self.state.notice else
            running_html
        )

    def run_layout(self) -> pn.Column:
        """Per-cohort model decisions, the new output folder, run and cancel."""
        return self._run_layout
