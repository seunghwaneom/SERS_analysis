"""Owner-thread actions for saving single fits and opening their comparison."""

from __future__ import annotations

from sers_core.fitted_result_store import load_fitted_results, save_fitted_result
from sers_core.multicohort_workflow import MultiCohortWorkflow
from sers_core.ui_text import tr


class SavedFitLibrary:
    def __init__(self, session, comparison) -> None:
        self.session = session
        self.comparison = comparison
        self.paths: tuple[str, ...] = ()
        self.last_saved = ""

    def save(self, path: str) -> None:
        if self.session.workflow.busy:
            raise ValueError(tr("Wait for fitting to finish.", "피팅이 끝난 뒤 저장하세요."))
        result = self.session.workflow.result
        if result is None or result.plan is None or result.draft is not None:
            raise ValueError(tr("Finish the single fit first.", "단일 피팅을 먼저 완료하세요."))
        if not path.strip():
            raise ValueError(tr("Enter a new saved-fit folder.", "새 피팅 결과 저장 폴더를 입력하세요."))
        self.last_saved = str(save_fitted_result(result, path.strip()))
        if self.last_saved not in self.paths:
            self.paths = (*self.paths, self.last_saved)

    def compare(self, paths: tuple[str, ...]) -> None:
        if self.comparison.busy:
            raise ValueError(tr("Wait for the comparison run to finish.", "실행 중인 비교가 끝난 뒤 불러오세요."))
        # Validation failure keeps the previous comparison and single fit intact.
        stored = load_fitted_results(paths)
        self.comparison.workflow.close()
        self.comparison.workflow = MultiCohortWorkflow()
        self.comparison.stored = stored
        self.comparison.request = stored.request
        self.comparison.root = None
        self.comparison.saved = True
        self.comparison.notice = ""
        self.comparison.saved_fit_paths = paths
        self.paths = paths
        self.comparison._notify()
