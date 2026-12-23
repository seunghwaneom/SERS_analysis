"""Owner-thread actions for saving single fits and opening their comparison."""

from __future__ import annotations

from sers_core.fitted_result_store import load_fitted_results, save_fitted_result
from sers_core.ui_text import tr


class SavedFitLibrary:
    def __init__(self, session, comparison) -> None:
        self.session = session
        self.comparison = comparison
        self.paths: tuple[str, ...] = ()
        self._saved_result = None
        self._saved_path = ""

    @property
    def last_saved(self) -> str:
        """Report a save only for this exact fit, even across same-plan reruns."""
        if self._saved_result is not self.session.workflow.result:
            self._saved_result = None
            self._saved_path = ""
        return self._saved_path

    def save(self, path: str) -> None:
        if self.session.workflow.busy:
            raise ValueError(tr("Wait for fitting to finish.", "피팅이 끝난 뒤 저장하세요."))
        result = self.session.workflow.result
        if result is None or result.plan is None or result.draft is not None:
            raise ValueError(tr("Finish the single fit first.", "단일 피팅을 먼저 완료하세요."))
        path = path.strip()
        if not path:
            raise ValueError(tr("Enter a new saved-fit folder.", "새 피팅 결과 저장 폴더를 입력하세요."))
        saved = str(save_fitted_result(result, path))
        self._saved_result = result
        self._saved_path = saved
        if saved not in self.paths:
            self.paths = (*self.paths, saved)

    def compare(self, paths: tuple[str, ...]) -> None:
        if self.comparison.busy:
            raise ValueError(tr("Wait for the comparison run to finish.", "실행 중인 비교가 끝난 뒤 불러오세요."))
        # Validation failure keeps the previous comparison and single fit intact.
        stored = load_fitted_results(paths)
        self.comparison.adopt_saved_fits(stored, paths)
        self.paths = paths
