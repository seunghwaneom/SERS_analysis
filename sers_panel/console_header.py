"""Route header status and cancellation to the active comparison."""
from __future__ import annotations

from html import escape
from typing import Any

from sers_core.ui_text import count_noun, tr

from . import theme
from .console_shell import ConsoleShell, _error_summary
from .display import comparison_progress_lines, format_status_text


class ComparisonHeader:
    """The header contract while the multi-dataset comparison is shown.

    Cancel reaches the folder intake, the comparison run and every independent
    cohort review, and never the single-dataset session. Reset stays hidden: the
    comparison and each cohort review keep their own lifecycle. Presentation only.
    """

    def __init__(self, shell: ConsoleShell, intake: Any, section: Any) -> None:
        self.shell = shell
        self.intake = intake
        self.section = section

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
        if comparison.saved and comparison.stored is not None:
            if comparison.root is not None:
                saved = tr(
                    f"Saved comparison · read-only · {comparison.root.name}",
                    f"저장된 비교 · 읽기 전용 · {comparison.root.name}",
                )
            else:
                saved_count = len(comparison.stored.request.cohorts)
                saved = tr(
                    f"Saved comparison · read-only · {count_noun(saved_count, 'dataset')}",
                    f"저장된 비교 · 읽기 전용 · 데이터셋 {saved_count}개",
                )
        else:
            saved = ""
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
        notice = intake.comparison.notice
        if notice:
            fallback_text = tr(
                "See the comparison error details below.",
                "아래 비교 오류 상세를 확인하세요.",
            )
        elif busy:
            fallback_text = tr(
                "Comparison operation in progress…",
                "비교 작업 진행 중…",
            )
        elif comparison.saved and comparison.stored is not None and not intake.items:
            fallback_text = tr(
                "Saved comparison loaded (read-only).",
                "저장된 비교 결과를 불러왔습니다 (읽기 전용).",
            )
        elif comparison.stored is not None and self.section.results_stale:
            fallback_text = tr(
                "Comparison out of date. Review steps 1–4 and fit again.",
                "이전 비교 결과입니다. 1~4단계를 검토한 뒤 다시 피팅하세요.",
            )
        elif comparison.stored is not None:
            fallback_text = tr(
                "Comparison complete; review results in step 5.",
                "비교 완료 · 5단계에서 결과를 검토하세요.",
            )
        elif intake.membership_current:
            fallback_text = tr(
                "Cohorts confirmed; review steps 2–4 to run comparison.",
                "코호트 확정됨 · 2~4단계를 검토하고 비교를 실행하세요.",
            )
        elif intake.items:
            fallback_text = tr(
                "Select cohorts and confirm comparison membership.",
                "비교할 코호트를 선택하고 구성을 확정하세요.",
            )
        else:
            fallback_text = tr(
                "Add dataset folders or compare saved data.",
                "자료 폴더를 추가하거나 저장 데이터를 비교하세요.",
            )
        status_title = "; ".join(progress) if progress else fallback_text
        status = "<br>".join(escape(line) for line in progress) if progress else escape(fallback_text)
        word = (
            tr("Error", "오류") if notice
            else tr("Busy", "계산 중") if busy
            else tr("Nothing running", "실행 중인 작업 없음")
        )
        dot_color = (
            theme.COLORS["danger"] if notice
            else theme.COLORS["signal"] if busy
            else theme.COLORS["accent"]
        )
        shell.status.object = (
            '<div class="sers-status" role="status" aria-live="polite" aria-atomic="true">'
            f'<span class="sers-status-dot" aria-hidden="true" style="background:{dot_color};"></span>'
            f'<span class="sers-state-word">{escape(word)}</span>'
            f'<span class="sers-status__message" title="{escape(status_title)}">{status}</span>'
            "</div>"
        )
        # Run and load refusals happen in steps 1 and 4, before step 5 opens.
        shell.error.visible = bool(notice)
        shell.error.object = (
            '<div class="sers-error" role="alert">' + escape(tr("Comparison error", "비교 오류"))
            + '<p class="sers-error__reason">' + escape(_error_summary(str(notice))) + "</p>"
            + f'<details><summary>{escape(tr("Details", "상세"))}</summary>'
            '<pre class="sers-evidence">' + escape(str(notice)) + "</pre></details></div>"
            if notice else ""
        )
        shell.cancel_button.visible = True
        shell.cancel_button.disabled = not self.cancellable()
        shell.reset_button.visible = False
