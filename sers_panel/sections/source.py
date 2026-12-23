"""Common native intake and explicit cohort selection, then candidate search."""

from __future__ import annotations

import os
from html import escape
from pathlib import Path
from typing import Any

import pandas as pd
import panel as pn

from sers_core import workspace_ux as ux
from sers_core.spot_combination import spot_record_id
from sers_core.spot_summary import summary_cohort_id
from ..spot_selection import SpotSelection
from sers_core.ui_text import count_noun, is_korean, tr

from .. import theme, workspace_root
from ..display import baseline_label, potential_sort_value, spot_column_titles
from ..folder_preferences import FolderShortcuts, default_folder
from ..state import SessionState, SubmitForm
from ..widgets import AccessibleCheckbox

def baselines() -> dict[str, str]:
    return {
        tr("arPLS (default)", "arPLS (기본)"): "arpls",
        tr("arPLS (stable · nir-cn-stable-v2)", "arPLS (안정화 · nir-cn-stable-v2)"): "arpls_stable",
        tr("iarPLS (recommended · nir-cn-iarpls-v3)", "iarPLS (권장 · nir-cn-iarpls-v3)"): "iarpls",
        "Endpoint": "endpoint",
    }


#: Stable column keys; the Korean interface shows ``_LEDGER_TITLES_KO``.
LEDGER_COLUMNS = [
    "File",
    "Status",
    "Cohort",
    "SPOT",
    "Potential (V)",
    "Observed range (cm⁻¹)",
    "Measurement",
    "Exclusion reason",
    "path",
]
_LEDGER_TITLES_KO = {
    "File": "파일",
    "Status": "상태",
    "Cohort": "코호트",
    "Potential (V)": "전위 (V)",
    "Observed range (cm⁻¹)": "관측 범위 (cm⁻¹)",
    "Measurement": "측정 정보",
    "Exclusion reason": "제외 사유",
}
SPOT_COLUMNS = ["spot_id", "SPOT", "원 스펙트럼 수", "전위 수"]
PROCESSING_RECORD_PREFIXES = (
    "baseline_execution:",
    "full_shared_spectral_range:",
    "relative_prominence_filter_applied:",
)


def default_source() -> str:
    return default_folder()


def browse_root() -> str:
    """Where the server-local picker opens: the data root when it exists."""
    root = Path(default_source())
    return str(root if root.is_dir() else workspace_root())


def browse_roots() -> list[str]:
    """Roots the picker may be bound to: the default one, then SERS_BROWSE_ROOTS.

    The picker never opens the whole disk; extra roots are listed explicitly
    in SERS_BROWSE_ROOTS (os.pathsep-separated) and must be existing folders.
    """
    candidates = [browse_root(), str(workspace_root())]
    candidates += [
        p for p in os.environ.get("SERS_BROWSE_ROOTS", "").split(os.pathsep) if p
    ]
    roots: list[str] = []
    for candidate in candidates:
        path = os.path.abspath(os.path.expanduser(candidate))
        if os.path.isdir(path) and path not in roots:
            roots.append(path)
    return roots


def show_browse_root(browser: Any, root: str) -> None:
    """Bind the picker to ``root`` and list that root's folders at once.

    FileSelector relists only when its own navigation runs (Enter in its
    Directory field, its arrow or reload button, a double-click); assigning
    ``directory`` alone leaves the previous root's entries on screen. Enter is
    what the analyst would press, so the same event lists the new root.
    """
    browser.root_directory = root
    browser.directory = root
    browser._directory.param.trigger("enter_pressed")


def navigate_browse_folder(select: Any, browser: Any, path: str) -> None:
    """Ensure ``path`` is listed as a browse root, select it, and display it."""
    if path not in select.options:
        select.options = [*select.options, path]
    select.value = path
    show_browse_root(browser, path)


def apply_typed_browse_path(select: Any, browser: Any, raw: Any) -> tuple[bool, str | None]:
    """Validate a typed FileSelector directory and re-root when outside current root."""
    path = os.path.abspath(os.path.expanduser(str(raw or "")))
    root = browser.root_directory
    inside = root is not None and (
        os.path.normcase(path) == os.path.normcase(str(root))
        or os.path.normcase(path).startswith(os.path.normcase(os.path.join(str(root), "")))
    )
    if not os.path.isdir(path):
        return False, tr(
            f"Not moved: the folder does not exist: {path}",
            f"존재하지 않는 폴더라 이동하지 않았습니다: {path}",
        )
    if not inside:
        # This server only listens on loopback and a typed path can already read
        # any local folder, so an explicitly typed existing folder becomes a
        # browse root instead of being refused.
        if path not in select.options:
            select.options = [*select.options, path]
        select.value = path
        return True, None
    return False, None


def localize_file_selector(browser: Any) -> None:
    """Translate the picker's built-in list headings and hints in Korean mode.

    FileSelector creates these labels internally without parameters, so the
    Korean interface sets them on its own sub-widgets after construction.
    """
    if not is_korean():
        return
    selector = browser._selector
    for column, heading in ((selector._unselected, "폴더 목록"), (selector._selected, "선택한 폴더")):
        first = column[0]
        if isinstance(first, pn.pane.Markdown):
            first.object = f"#### {heading}"
    selector._search[False].placeholder = "목록에서 찾기"
    selector._search[True].placeholder = "선택한 폴더에서 찾기"
    selector._placeholder.placeholder = "왼쪽 목록에서 폴더를 고른 뒤 화살표 버튼으로 오른쪽에 옮기세요."


def column_titles(korean: dict[str, str]) -> dict[str, str]:
    """Korean column titles for stable column keys; English shows the keys."""
    return dict(korean) if is_korean() else {}


def _frame(rows: list[dict[str, Any]], columns: list[str]) -> pd.DataFrame:
    return (
        pd.DataFrame(rows, columns=columns) if rows else pd.DataFrame(columns=columns)
    )


def _load_label() -> str:
    return tr("Load data (admission ledger)", "자료 불러오기 (admission ledger)")


def _background_label() -> str:
    return tr("Background removal preparation", "배경 제거 준비")


class SourceSection:
    """Source form, admission ledger, cohort choice and discovery action."""

    def __init__(
        self, state: SessionState, *, cohort_id: str | None = None,
        member_paths: tuple[str, ...] | None = None,
        acknowledged_exclusions: tuple[tuple[str, str], ...] = (),
    ) -> None:
        self.state = state
        self.fixed_cohort_id = cohort_id
        self.member_paths = member_paths
        self.acknowledged_exclusions = acknowledged_exclusions
        css = [theme.component_css()]

        # The picker lists the analysis server's own disk. It is not an upload.
        self.browser = pn.widgets.FileSelector(
            directory=browse_root(),
            only_files=False,
            show_hidden=False,
            label=tr(
                "Server-local ASC file or folder (one only · not an upload)",
                "서버 로컬 ASC 파일/폴더 선택 (하나만 · 업로드 아님)",
            ),
            sizing_mode="stretch_width",
            stylesheets=[*css, theme.SCROLL_X_CSS],
        )
        self.browser._directory.name = tr("Directory", "폴더 경로")
        localize_file_selector(self.browser)
        roots = browse_roots()
        self.browse_root_select = pn.widgets.Select(
            label=tr("Browse root", "탐색 허용 루트"),
            options=roots,
            value=self.browser.root_directory
            if self.browser.root_directory in roots
            else roots[0],
            stylesheets=css,
        )
        self.browse_root_select.param.watch(self._on_browse_root, "value")
        self.browse_notice = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
        # FileSelector silently reverts a path outside its root; say why instead.
        self.browser._directory.param.watch(self._on_browse_path, "value")
        # FileSelector can only select list entries, never the folder it shows.
        self.use_folder_button = pn.widgets.Button(
            label=tr("Use this folder", "이 폴더 사용"),
            stylesheets=css,
            description=tr(
                "Uses the folder shown in the browser's Directory field as the data path.",
                "파일 브라우저의 '폴더 경로' 칸에 보이는 폴더를 자료 경로로 지정합니다.",
            ),
        )
        self.use_folder_button.on_click(self._on_use_folder)
        self.folder_shortcuts = FolderShortcuts(self.browser, self._navigate_folder)
        self._render_browse_notice()
        self.form = SubmitForm(
            {
                "source_mode": pn.widgets.RadioButtonGroup(
                    label=tr("Source input", "source 입력 방식"),
                    options=ux.source_modes(),
                    value="text",
                    color="default",
                    stylesheets=css,
                ),
                "source": pn.widgets.TextInput(
                    label=tr(
                        "ASC file or folder path (server-local)",
                        "ASC 파일 또는 폴더 경로 (서버 로컬)",
                    ),
                    value=default_source(),
                    sizing_mode="stretch_width",
                    stylesheets=css,
                ),
                "browse": self.browser,
                "sif_axis": pn.widgets.Select(
                    label=tr("SIF calibration axis", "SIF 보정축 단위"),
                    options={
                        tr("Automatic (metadata or paired ASC)", "자동 (메타데이터 또는 대응 ASC)"): "auto",
                        tr("Wavelength (nm)", "파장 (nm)"): "nm",
                        tr("Raman shift (cm⁻¹)", "Raman shift (cm⁻¹)"): "raman",
                    },
                    value="auto", stylesheets=css,
                ),
                "sif_laser_nm": pn.widgets.TextInput(
                    label=tr("Excitation wavelength (nm; auto = SIF)", "여기 파장 (nm; auto = SIF 기록값)"),
                    value="auto", stylesheets=css,
                ),
                "sif_reference_dir": pn.widgets.TextInput(
                    label=tr("Original Solis ASC folder (optional)", "원본 Solis ASC 폴더 (선택사항)"),
                    value="", sizing_mode="stretch_width", stylesheets=css,
                ),
                "low": pn.widgets.FloatInput(
                    label=tr("Search start (cm⁻¹)", "탐색 시작 (cm⁻¹)"),
                    value=2200.0, stylesheets=css,
                ),
                "high": pn.widgets.FloatInput(
                    label=tr("Search end (cm⁻¹)", "탐색 끝 (cm⁻¹)"),
                    value=2280.0, stylesheets=css,
                ),
                "auto_range": AccessibleCheckbox(
                    label=tr(
                        "Automatic full range (the selected cohort's shared observed "
                        "range · editing a bound turns this off)",
                        "전체 파수 범위 자동 (선택 코호트의 공통 관측 범위 · 직접 고치면 해제)",
                    ),
                    value=True,
                    stylesheets=css,
                ),
                "baseline": pn.widgets.Select(
                    label=tr("Baseline correction", "배경 보정"),
                    options=baselines(), value="arpls", stylesheets=css,
                ),
                "endpoint_leveling": AccessibleCheckbox(
                    label=tr(
                        "Remove the linear endpoint slope (optional · not an "
                        "intensity normalization)",
                        "끝점 기반 선형 기울기 제거 (선택사항 · 강도 정규화 아님)",
                    ),
                    value=False,
                    stylesheets=css,
                ),
                "relative_prominence_percent": pn.widgets.FloatInput(
                    label=tr("Minimum relative prominence (%)", "최소 상대 prominence (%)"),
                    value=5.0, start=0.0, end=100.0, step=1.0, stylesheets=css,
                ),
                "assessment_fit_attempts": pn.widgets.IntInput(
                    label=tr("Screening starts", "선별 시작점 수"),
                    value=2, start=1, step=1, stylesheets=css,
                ),
                "assessment_fit_maxfev": pn.widgets.IntInput(
                    label=tr("Screening evaluation limit", "선별 평가 한도"),
                    value=1200, start=1, step=1, stylesheets=css,
                ),
            },
            submit_label=tr("Apply settings · load data", "설정 적용 · 자료 불러오기"),
            on_submit=self._on_apply,
            before_submit=self._before_apply,
            stylesheets=css,
        )
        self.form.subscribe(self.render)
        # The input the analyst just used decides the mode, so a typed path is
        # never silently ignored while the browser tab happens to be active.
        self.form.widgets["source"].param.watch(self._on_typed_source, "value")
        self.browser.param.watch(self._on_picked_source, "value")
        self._syncing_range = False
        for name in ("low", "high"):
            self.form.widgets[name].param.watch(self._on_range_edit, "value")

        self.intake_state = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
        self.intake_evidence = pn.pane.HTML(
            sizing_mode="stretch_width", stylesheets=css
        )
        self.ledger = pn.widgets.Tabulator(
            _frame([], LEDGER_COLUMNS),
            hidden_columns=["path"],
            titles=column_titles(_LEDGER_TITLES_KO),
            show_index=False,
            page_size=10,
            pagination="local",
            configuration=theme.tabulator_configuration(),
            disabled=True,
            sizing_mode="stretch_width",
            stylesheets=[*css, theme.CONTAINER_SHRINK_CSS],
        )
        self.warnings = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
        self.intake_voltage_warning = pn.pane.HTML(
            sizing_mode="stretch_width", stylesheets=css
        )
        self.ledger_details = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
        self.exclusion_acknowledgement = AccessibleCheckbox(
            label=tr(
                "I reviewed the excluded paths and reasons in the current exclusion "
                "ledger and acknowledge them",
                "현재 exclusion ledger의 제외 경로와 사유를 검토하고 인정",
            ),
            value=False,
            disabled=True,
            stylesheets=css,
        )
        self.exclusion_acknowledgement.param.watch(
            lambda _e: self._sync_buttons(), "value"
        )

        self.cohort_select = pn.widgets.Select(
            label=tr("Experiment folder (cohort)", "실험 폴더(cohort) 선택"),
            options={},
            sizing_mode="stretch_width",
            stylesheets=[*css, theme.CONTAINER_SHRINK_CSS],
        )
        self.spot_selection = SpotSelection()
        self.spot_selection.subscribe(self._sync_buttons)
        self.cohort_select.param.watch(lambda _e: self._sync_spots(), "value")
        self.cohort_button = pn.widgets.Button(
            label=tr("Apply selected cohort", "선택한 코호트 적용"),
            color="primary",
            disabled=True,
            stylesheets=css,
            description=tr(
                "Enabled after the data are loaded and a cohort is chosen.",
                "자료를 불러온 뒤 코호트를 고르면 활성화됩니다.",
            ),
        )
        self.cohort_button.on_click(self._on_cohort)
        self.cohort_notice = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)

        # Reloading, re-selecting a cohort or rediscovering retires the A result;
        # SessionState asks before an unsaved one.
        def notice() -> pn.pane.HTML:
            return state.register_discard_notice(
                pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
            )

        self.load_discard_notice = notice()
        self.cohort_discard_notice = notice()
        self.discover_discard_notice = notice()
        self.cohort_evidence = pn.pane.HTML(
            sizing_mode="stretch_width", stylesheets=css
        )
        self.cohort_voltage_warning = pn.pane.HTML(
            sizing_mode="stretch_width", stylesheets=css
        )
        self.range_reason = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
        self.range_proposal = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
        self.range_confirm_button = pn.widgets.Button(
            label=tr("Confirm range", "범위 확정"),
            color="primary",
            disabled=True,
            stylesheets=css,
        )
        self.range_confirm_button.on_click(self._on_confirm_range)
        self.range_discard_notice = notice()
        self.spot_table = pn.widgets.Tabulator(
            _frame([], SPOT_COLUMNS),
            hidden_columns=["spot_id"],
            titles=spot_column_titles(),
            show_index=False,
            page_size=8,
            pagination="local",
            configuration=theme.tabulator_configuration(),
            disabled=True,
            sizing_mode="stretch_width",
            stylesheets=css,
            visible=False,
        )
        self.metal_table = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)

        self.discover_button = pn.widgets.Button(
            label=tr("Find candidates in the selected cohort",
                     "선택 코호트에서 후보 탐색"),
            color="primary",
            disabled=True,
            stylesheets=css,
            description=tr(
                "Enabled after the data are loaded and a cohort is applied.",
                "자료를 불러오고 코호트를 적용해야 활성화됩니다.",
            ),
        )
        self.discover_button.on_click(self._on_discover)
        self.discovery_settings = pn.pane.HTML(
            sizing_mode="stretch_width", stylesheets=css
        )
        self.discover_reason = pn.pane.HTML(
            sizing_mode="stretch_width", stylesheets=css
        )

        self._cohort_options: dict[str, str] = {}
        self._cohort_members: dict[str, tuple[str, tuple[str, ...]]] = {}
        self._ledger_rows: tuple[dict[str, Any], ...] = ()
        self._spot_rows: tuple[dict[str, Any], ...] = ()
        self._rendered_admission: Any = None
        self._rendered_exclusions_acknowledged = False
        self.state.subscribe(self.render)
        self.render()

    # -- submitted snapshot ---------------------------------------------

    @staticmethod
    def selection_of(values: dict[str, Any] | None) -> dict[str, Any] | None:
        """Resolve the submitted source from the explicitly chosen input mode."""
        if values is None:
            return None
        normalized = dict(values)
        normalized["browse"] = [{"path": path} for path in (values.get("browse") or ())]
        return ux.source_selection(normalized)

    # -- actions -------------------------------------------------------

    def _before_apply(self, values: dict[str, Any]) -> bool:
        if self.state.workflow.busy:

            def refuse() -> None:
                raise RuntimeError(tr(
                    "Apply the settings after the running operation has finished.",
                    "계산 중인 작업이 끝난 뒤 설정을 적용하세요.",
                ))

            self.state.execute(refuse, _load_label(), background=False)
            return False
        selection = self.selection_of(values)
        if selection is None or selection["error"] is not None:
            # Nothing would be discarded; let the apply report the path error.
            return True
        key = (
            "load",
            tuple(sorted((name, repr(value)) for name, value in values.items())),
        )
        return self.state.confirm_discard(key, self.load_discard_notice)

    def _on_apply(self, values: dict[str, Any]) -> None:
        selection = self.selection_of(values)
        assert selection is not None
        settings = {
            "source": selection["path"],
            "low": values["low"],
            "high": values["high"],
            "baseline": values["baseline"],
            "endpoint_leveling": values["endpoint_leveling"],
            "minimum_relative_prominence": values["relative_prominence_percent"] / 100.0,
            "assessment_fit_attempts": values["assessment_fit_attempts"],
            "assessment_fit_maxfev": values["assessment_fit_maxfev"],
        }

        settings["auto_range"] = bool(values["auto_range"])

        def action() -> None:
            if selection["error"] is not None:
                raise ValueError(selection["error"])
            axis = values.get("sif_axis", "auto")
            laser_text = values.get("sif_laser_nm", "auto").strip().lower()
            reference = values.get("sif_reference_dir", "").strip()
            conversion = {}
            if axis != "auto" or laser_text not in ("auto", "") or reference:
                from sers_core.sif_to_asc import Options

                conversion["sif_options"] = Options(
                    sif_axis=axis,
                    laser_nm=None if laser_text in ("auto", "") else float(laser_text),
                    reference_dir=Path(reference) if reference else None,
                )
            workflow = self.state.workflow
            workflow.configure(**settings)
            admission = workflow.load_native_records(**conversion)
            if self.fixed_cohort_id is not None:
                workflow.select_native_cohort(
                    self.fixed_cohort_id, member_paths=self.member_paths,
                    acknowledge_exclusions=bool(admission.skipped) and all(
                        (entry.filepath, entry.reason) in self.acknowledged_exclusions
                        for entry in admission.skipped
                    ),
                )
                if workflow.native_range_status.code == "ready":
                    workflow.prepare_background_view()

        self.state.execute(action, _load_label())

    def _on_cohort(self, _event: Any) -> None:
        selection = self.cohort_select.value
        if not selection:
            return
        cohort, members = self._cohort_members.get(
            selection, (selection, self.member_paths),
        )
        members = self.spot_selection.value
        if not members:
            return
        if not self.state.confirm_discard(
            ("cohort", selection, members), self.cohort_discard_notice
        ):
            return
        self.state.execute(
            lambda: self.state.workflow.select_native_cohort(
                cohort,
                acknowledge_exclusions=bool(self.exclusion_acknowledgement.value),
                **({"member_paths": members} if members is not None else {}),
            ),
            tr("Cohort selection", "코호트 선택"),
            background=False,
        )
        if (
            not self.state.notice
            and self.state.workflow.native_cohort_id == cohort
            and self.state.workflow.native_range_status.code == "ready"
        ):
            self.state.execute(
                self.state.workflow.prepare_background_view, _background_label()
            )

    def _on_confirm_range(self, _event: Any) -> None:
        workflow = self.state.workflow
        status = workflow.native_range_status
        cohort = workflow.native_cohort_id
        digest = status.proposal_digest
        if (
            workflow.busy
            or not cohort
            or status.code != "confirmation_required"
            or not digest
        ):
            return
        if not self.state.confirm_discard(
            ("native_range", cohort, digest),
            self.range_discard_notice,
        ):
            return
        self.state.execute(
            lambda: workflow.confirm_native_range(digest),
            tr("Search range confirmation", "탐색 범위 확정"),
            background=False,
        )
        if (
            not self.state.notice
            and workflow.native_cohort_id == cohort
            and workflow.native_range_status.code == "ready"
            and workflow.native_range_status.proposal_digest == digest
        ):
            self.state.execute(workflow.prepare_background_view, _background_label())

    def _on_discover(self, _event: Any) -> None:
        if self.discover_blocked_reason() is not None:
            return
        if not self.state.confirm_discard(("discover",), self.discover_discard_notice):
            return
        # Once asked for, a search is no longer the next action: making regions is.
        # The colour changes here, while no tooltip is shown; changing it as the run
        # finishes redraws the button under its open tooltip and orphans it.
        self.discover_button.color = "default"
        self.state.execute(
            self.state.workflow.discover, tr("Candidate search", "후보 탐색")
        )

    # -- gates ---------------------------------------------------------

    def discover_blocked_reason(self) -> str | None:
        workflow = self.state.workflow
        reason = ux.discover_blocked_reason(
            busy=workflow.busy,
            admission=workflow.native_admission,
            cohort_id=workflow.native_cohort_id,
        )
        return reason or self._range_blocked_reason()

    def _range_blocked_reason(self) -> str | None:
        """Present the workflow's published preflight; never recheck the numbers."""
        status = self.state.workflow.native_range_status
        if not self.state.workflow.native_cohort_id or status.code == "ready":
            return None
        if status.code == "confirmation_required":
            return tr(
                "Confirm the shared range of the selected records to start "
                "background removal and candidate search.",
                "선택 기록의 공통 범위를 확정해야 배경 제거와 후보 탐색을 시작할 수 있습니다.",
            )
        requested = (
            f"{status.requested_low:g}–{status.requested_high:g} cm⁻¹"
            if status.requested_low is not None and status.requested_high is not None
            else tr("automatic range", "자동 범위")
        )
        shared = f"{status.shared_low:g}–{status.shared_high:g} cm⁻¹"
        if status.code == "no_common_coverage":
            return tr(
                f"The selected cohort has no shared observed range ({shared}). "
                f"The requested range {requested} cannot be searched. Choose "
                "one measured range from the cohort selector and apply it.",
                f"선택 코호트에 공통 관측 범위가 없습니다 ({shared}). "
                f"요청 범위 {requested}에서 탐색할 수 없습니다. 코호트 선택에서 "
                "측정 범위 하나를 골라 적용하세요.",
            )
        if status.code == "manual_outside_coverage":
            return tr(
                f"The requested range {requested} lies outside the selected "
                f"cohort's shared observed range {shared}. Correct the range, "
                "apply the settings again and reselect the cohort.",
                f"요청 범위 {requested}가 선택 코호트의 공통 관측 범위 "
                f"{shared}를 벗어납니다. 범위를 고쳐 설정을 다시 적용하고 코호트를 재선택하세요.",
            )
        return tr(
            f"The search range cannot be applied ({status.code}).",
            f"탐색 범위를 적용할 수 없습니다 ({status.code}).",
        )

    @staticmethod
    def _unknown_voltage_warning(ledger: dict[str, Any]) -> str:
        """Informational warning for admitted unknowns, with unambiguous IDs."""
        ids = ledger["unknown_record_ids"]
        if not ids:
            return ""
        names = [Path(record_id).name for record_id in ids]
        detail = (
            f"<details><summary>{escape(tr('Same file names · full record IDs', '동일 파일명 · 전체 기록 ID'))}</summary><pre>"
            + escape("\n".join(ids))
            + "</pre></details>"
            if len(set(names)) != len(names)
            else ""
        )
        return (
            f'<div class="sers-attention" role="status" data-voltage-category="unknown" '
            f'data-count="{len(ids)}">'
            + escape(tr(
                f"{len(ids)} records with an unknown or ambiguous potential: "
                f"{', '.join(names)}. Spectral analysis is available. "
                "These records cannot establish a numerical potential series; "
                "no applied potential is inferred.",
                f"전위 미상·모호 {len(ids)}개: {', '.join(names)}. 스펙트럼 분석은 "
                "가능합니다. 이 기록으로 수치 전위 계열을 해석할 수 없으며, "
                "인가 전압을 임의로 채우지 않습니다.",
            ))
            + f"</div>{detail}"
        )

    def cohort_blocked_reason(self) -> str | None:
        workflow = self.state.workflow
        if workflow.busy:
            return tr("Available after the running operation finishes.",
                      "계산이 끝난 뒤 선택할 수 있습니다.")
        if workflow.native_admission is None:
            return tr("Load the data first.", "먼저 자료를 불러오세요.")
        if not self.cohort_select.value:
            return tr("Choose a cohort.", "코호트를 고르세요.")
        if not self.spot_selection.value:
            return tr("Select at least one SPOT.", "SPOT을 하나 이상 선택하세요.")
        if (
            workflow.native_admission.has_skipped
            and not self.exclusion_acknowledgement.value
        ):
            return tr(
                "Review the paths and reasons of the excluded files and "
                "acknowledge them explicitly.",
                "제외된 파일의 경로와 사유를 검토하고 명시적으로 인정하세요.",
            )
        return None

    # -- rendering -----------------------------------------------------

    def render(self) -> None:
        self._sync_auto_range()
        self._render_intake()
        self._render_cohort()
        self._sync_buttons()

    def _render_intake(self) -> None:
        workflow = self.state.workflow
        admission = workflow.native_admission
        snapshot = self.form.value
        selection = self.selection_of(snapshot)
        submitted = selection["path"] if selection else ""
        loaded = workflow.config.base_dir if workflow.config is not None else ""
        # The typed path and the stored resolved path differ textually for the
        # same source, so pending-versus-applied compares resolved paths.
        pending = bool(submitted) and not ux.same_source(submitted, loaded)
        edited = bool(loaded) and (
            snapshot is None
            or any(
                widget.value != snapshot[name]
                for name, widget in self.form.widgets.items()
            )
        )
        applied_baseline = (
            workflow.draft.acquisition_profile.discovery.baseline.method
            if workflow.draft is not None
            else ""
        )
        if selection and selection["error"]:
            state, klass = selection["error"], "sers-error"
            settings_state = "invalid"
        elif pending:
            state, klass = (
                tr("Pending: the submitted path has not been applied yet.",
                   "적용 대기: 제출한 경로가 아직 반영되지 않았습니다."),
                "sers-muted-note",
            )
            settings_state = "pending"
        elif not loaded:
            state, klass = tr("No data loaded", "불러온 자료 없음"), "sers-muted-note"
            settings_state = "empty"
        else:
            state = tr(
                f"Applied: {loaded} · baseline correction: {baseline_label(applied_baseline)}",
                f"적용됨: {loaded} · 배경 보정: {baseline_label(applied_baseline)}",
            )
            if edited:
                state += tr(" · current input changes are pending.",
                            " · 현재 입력 변경은 적용 대기입니다.")
            klass = "sers-muted-note"
            settings_state = "pending" if edited else "applied"
        self.intake_state.object = (
            f'<p class="{klass}" data-settings-state="{settings_state}" '
            f'data-applied-baseline="{escape(applied_baseline)}">{escape(state)}</p>'
        )

        counts = ux.admission_counts(admission)
        origin = (
            f"{escape(tr('Input', '입력 방식'))}: {escape(selection['origin'])} · "
            f"{escape(tr('submitted path', '제출 경로'))}: "
            f"{escape(submitted) or escape(tr('none', '없음'))} · "
            if selection
            else ""
        )
        # A plain sentence first; the audit line stays one click away.
        summary = (
            tr(
                f"{counts['admitted']} of {counts['discovered']} files loaded; "
                f"{counts['excluded']} excluded.",
                f"파일 {counts['discovered']}개 중 {counts['admitted']}개를 불러왔고 "
                f"{counts['excluded']}개를 제외했습니다.",
            )
            if counts["discovered"]
            else tr("No files loaded yet.", "아직 불러온 파일이 없습니다.")
        )
        complete = tr("yes", "예") if counts["complete"] else tr("no", "아니오")
        self.intake_evidence.object = (
            f'<p class="sers-muted-note">{escape(summary)}</p>'
            f'<details><summary>{escape(tr("Details · load record", "상세 · 불러오기 기록"))}'
            '</summary>'
            f'<p class="sers-evidence">{origin}'
            f"discovered {counts['discovered']} · admitted {counts['admitted']} · "
            f"excluded {counts['excluded']} · "
            f"{escape(tr('complete admission', '완전 admission'))} "
            f"{escape(complete)}</p></details>"
        )
        pending_sif = sum(
            str(entry.reason).startswith("sif_missing_asc:")
            for entry in admission.skipped
        ) if admission is not None else 0
        if pending_sif:
            recovery = tr(
                f"{pending_sif} SIF files without a paired ASC are excluded. Verify their "
                "calibration-axis units and excitation wavelengths, convert them into a "
                "separate output folder, then load the complete ASC cohort. Same-name "
                "ASC/SIF pairs count once. Continuing after acknowledgement analyzes "
                "only the admitted ASC subset.",
                f"대응하는 ASC가 없는 SIF {pending_sif}개를 제외했습니다. 보정축 단위와 "
                "여기 파장을 확인하고 별도 출력 폴더에 변환한 뒤, 전체 ASC 코호트를 "
                "불러오세요. 같은 이름의 ASC/SIF 쌍은 한 번만 집계합니다. 제외를 인정하고 "
                "계속하면 불러온 ASC 부분집합만 분석합니다.",
            )
            self.intake_evidence.object += (
                f'<p class="sers-error" role="alert" data-pending-sif="{pending_sif}">'
                f'{escape(recovery)}</p>'
            )
        # Acknowledging exclusions only means something when there are any.
        self.exclusion_acknowledgement.visible = bool(counts["excluded"])

        # Shown by cohort, SPOT and applied potential rather than by path, where
        # "+0_40V" sorts before "-0_20V"; excluded files stay last.
        rows = tuple(sorted(
            ux.admission_ledger_rows(admission),
            key=lambda row: (row["status"] != "admitted", str(row["cohort"]),
                             str(row["spot"]), potential_sort_value(row["voltage"]),
                             str(row["path"])),
        ))
        if rows != self._ledger_rows:
            self._ledger_rows = rows
            self.ledger.value = _frame(
                [
                    {
                        "File": row["file"],
                        "Status": ux.format_status_ko("admission", row["status"]),
                        "Cohort": Path(str(row["cohort"])).name,
                        "SPOT": row["spot"],
                        "Potential (V)": row["voltage"],
                        "Observed range (cm⁻¹)": row["coverage_cm1"],
                        "Measurement": row["metadata"],
                        "Exclusion reason": (
                            tr("Excluded: a link that points outside the allowed folder.",
                               "허용 폴더 밖을 가리키는 링크라 제외했습니다.")
                            if str(row["reason"]).startswith("out_of_root_link:")
                            else tr(
                                "SIF not converted: verify calibration and create its paired ASC.",
                                "SIF 미변환: 보정 정보를 확인하고 대응 ASC를 생성하세요.",
                            )
                            if str(row["reason"]).startswith("sif_missing_asc:")
                            else tr(
                                "Excluded: the file could not be read. The original "
                                "error is in the details.",
                                "파일을 읽을 수 없어 제외했습니다. 원본 오류는 상세에 있습니다.",
                            )
                            if row["reason"]
                            else tr("none", "없음")
                        ),
                        "path": row["path"],
                    }
                    for row in rows
                ],
                LEDGER_COLUMNS,
            )
            self.ledger_details.object = (
                f"<details><summary>{escape(tr('Details · original exclusion reasons and paths', '상세 · 원본 제외 사유와 경로'))}</summary><pre>"
                + escape(repr(rows))
                + "</pre></details>"
                if rows
                else ""
            )

        if (
            admission is not self._rendered_admission
            or workflow.native_exclusions_acknowledged
            != self._rendered_exclusions_acknowledged
        ):
            self._rendered_admission = admission
            self._rendered_exclusions_acknowledged = (
                workflow.native_exclusions_acknowledged
            )
            self.exclusion_acknowledgement.value = (
                workflow.native_exclusions_acknowledged
            )
        self.exclusion_acknowledgement.disabled = (
            workflow.busy or admission is None or not admission.has_skipped
        )

        warnings = tuple(workflow.warnings)
        processing_records = tuple(
            warning
            for warning in warnings
            if warning.startswith(PROCESSING_RECORD_PREFIXES)
        )
        real_warnings = tuple(
            warning
            for warning in warnings
            if not warning.startswith(PROCESSING_RECORD_PREFIXES)
        )
        alert = ""
        if real_warnings:
            rendered = [ux.format_warning_ko(warning) for warning in real_warnings]
            warning_rows = "".join(
                f"<li>{escape(warning.headline_ko)} · {escape(warning.detail_ko)}</li>"
                for warning in rendered
            )
            # Many records often share one warning; count them by kind and
            # keep the per-record list collapsed beneath the alert.
            kinds: dict[str, int] = {}
            for warning in rendered:
                kinds[warning.headline_ko] = kinds.get(warning.headline_ko, 0) + 1
            kind_text = " · ".join(
                f"{escape(name)} {tr(f'×{count}', f'{count}건')}"
                for name, count in kinds.items()
            )
            alert = (
                f'<div class="sers-error" role="alert">'
                f"{escape(tr(count_noun(len(real_warnings), 'warning'), f'경고 {len(real_warnings)}건'))} · "
                f"{kind_text}</div>"
                f"<details><summary>{escape(tr('Warnings by record', '경고 목록 · 기록별'))}"
                f"</summary><ul>{warning_rows}</ul></details>"
                f"<details><summary>{escape(tr('Details · original warning codes', '상세 · 원본 경고 코드'))}"
                "</summary><pre>"
                + escape("\n".join(real_warnings))
                + "</pre></details>"
            )
        processing_detail = ""
        if processing_records:
            processing_detail = (
                f"<details><summary>{escape(tr(count_noun(len(processing_records), 'processing record'), f'처리 기록 {len(processing_records)}건'))}</summary>"
                f'<pre class="sers-evidence">'
                f"{escape(chr(10).join(processing_records))}</pre></details>"
            )
        self.warnings.object = alert + processing_detail
        self.intake_voltage_warning.object = self._unknown_voltage_warning(
            ux.voltage_ledger(admission.records if admission is not None else ())
        )

    def _render_cohort(self) -> None:
        workflow = self.state.workflow
        admission = workflow.native_admission
        choices = ux.cohort_choices(admission.records if admission is not None else ())
        available = tuple(workflow.native_cohorts) or choices["ids"]
        labels = {
            label: cohort
            for label, cohort in choices["labels"].items()
            if cohort in set(available)
        }
        labels = labels or {cohort: cohort for cohort in available}
        self._cohort_members = {}
        if admission is not None and self.fixed_cohort_id is None:
            for label, cohort in tuple(labels.items()):
                groups: dict[tuple[float, float], list[str]] = {}
                for record in admission.records:
                    if summary_cohort_id(record) == cohort:
                        bounds = (float(min(record.wavenumbers)), float(max(record.wavenumbers)))
                        groups.setdefault(bounds, []).append(record.filepath)
                if len(groups) < 2:
                    continue
                labels.pop(label)
                labels[tr("All ranges · ", "전체 범위 · ") + label] = cohort
                for index, ((low, high), paths) in enumerate(sorted(groups.items()), start=1):
                    key = f"{cohort}|range:{low!r}:{high!r}"
                    self._cohort_members[key] = (cohort, tuple(paths))
                    labels[tr(
                        f"Range {index}: {low:g}–{high:g} cm⁻¹ · {len(paths)} records · {cohort}",
                        f"범위 {index}: {low:g}–{high:g} cm⁻¹ · 기록 {len(paths)}개 · {cohort}",
                    )] = key
        if labels != self._cohort_options:
            self._cohort_options = labels
            self.cohort_select.options = labels
            current = workflow.native_cohort_id
            selected_paths = {record.filepath for record in workflow.records}
            selected_range = next((
                key for key, (cohort, paths) in self._cohort_members.items()
                if cohort == current and set(paths) == selected_paths
            ), None)
            if selected_range is not None:
                self.cohort_select.value = selected_range
            elif current in labels.values():
                self.cohort_select.value = current
            elif len(available) == 1:
                self.cohort_select.value = available[0]
            else:
                self.cohort_select.value = None

        self._sync_spots()
        mixed = len(available) > 1 and workflow.native_cohort_id is None
        # Two folders in one load is an expected state that blocks until a choice:
        # announced as an alert, but styled as attention rather than as an error.
        self.cohort_notice.object = (
            '<div class="sers-attention" role="alert">'
            + escape(tr(
                "Several experiment folders are mixed. Choose one explicitly; "
                "they are never merged automatically.",
                "여러 실험 폴더가 섞여 있습니다. "
                "하나를 명시적으로 선택해야 하며 자동으로 합치지 않습니다.",
            ))
            + "</div>"
            if mixed
            else ""
        )
        if self._cohort_members:
            self.cohort_notice.object += (
                '<p class="sers-attention">'
                + escape(tr(
                    "Different measured ranges are present. Choose one range above to "
                    "analyze its full coverage. 'All ranges' uses only shared coverage, "
                    "after confirmation. The full input ledger is retained.",
                    "서로 다른 측정 범위가 있습니다. 위에서 범위 하나를 선택하면 해당 "
                    "범위 전체를 분석합니다. '전체 범위'는 확인 후 겹치는 구간만 사용합니다. "
                    "전체 입력 기록은 유지됩니다.",
                )) + "</p>"
            )

        records = workflow.records
        spot_rows = ux.spot_rows(records, spot_record_id)
        voltages = ux.voltage_ledger(records)
        coverage = ux.common_coverage(records)
        if coverage:
            coverage_text = tr(
                f"shared observed range {coverage[0]:g}–{coverage[1]:g} cm⁻¹",
                f"공통 관측 범위 {coverage[0]:g}–{coverage[1]:g} cm⁻¹",
            )
        elif records:
            coverage_text = tr(
                "no shared observed range (the files cover different intervals)",
                "공통 관측 범위 없음 (파일마다 측정 구간이 다릅니다)",
            )
        else:
            coverage_text = tr("shared observed range: before a cohort is applied",
                               "공통 관측 범위: 코호트 적용 전")
        none = tr("none", "없음")
        if records:
            extras = [
                tr(f"{count} {label_en}", f"{label_ko} {count}개")
                for label_en, label_ko, count in (
                    ("OCV records", "OCV 기록", voltages["ocv_records"]),
                    ("records without an applied potential", "전위 미인가 기록",
                     voltages["non_applied_records"]),
                    ("records with an unknown potential", "전위 미상 기록",
                     voltages["unknown_records"]),
                )
                if count
            ]
            summary = " · ".join([
                tr(count_noun(len(records), "spectrum", "spectra"), f"스펙트럼 {len(records)}개"),
                tr(count_noun(len(spot_rows), "SPOT"), f"SPOT {len(spot_rows)}개"),
                tr(f"{len(voltages['applied'])} applied potentials",
                   f"인가 전위 {len(voltages['applied'])}개"),
                *extras, coverage_text,
            ])
        else:
            summary = tr(f"No cohort applied yet · {coverage_text}",
                         f"코호트를 아직 적용하지 않았습니다 · {coverage_text}")
        applied = ", ".join(voltages["applied"]) or none
        ocv = ", ".join(voltages["ocv"]) or none
        cohort_id = workflow.native_cohort_id or none
        audit = tr(
            f"selected cohort: {cohort_id} · {len(records)} records · "
            f"{len(spot_rows)} SPOTs · applied potentials {applied} "
            f"({voltages['applied_records']} records) · OCV {ocv} "
            f"({voltages['ocv_records']} records) · explicitly not applied "
            f"{voltages['non_applied_records']} records · unknown or ambiguous "
            f"potential {voltages['unknown_records']} records · {coverage_text}",
            f"선택된 cohort: {cohort_id} · 기록 {len(records)}개 · "
            f"SPOT {len(spot_rows)}개 · 인가 전위 {applied} "
            f"({voltages['applied_records']}개 기록) · OCV {ocv} "
            f"({voltages['ocv_records']}개 기록) · 명시적 미인가 "
            f"{voltages['non_applied_records']}개 기록 · 전위 미상·모호 "
            f"{voltages['unknown_records']}개 기록 · {coverage_text}",
        )
        self.cohort_evidence.object = (
            f'<p class="sers-muted-note">{escape(summary)}</p>'
            f'<details><summary>{escape(tr("Details · cohort record", "상세 · 코호트 기록"))}'
            f'</summary><p class="sers-evidence">{escape(audit)}</p></details>'
        )
        self.cohort_voltage_warning.object = self._unknown_voltage_warning(voltages)
        status = workflow.native_range_status
        reason = self._range_blocked_reason()
        self.range_reason.object = (
            f'<p class="sers-blocked" data-range-status="{escape(status.code)}" '
            f'role="alert">{escape(reason)}</p>'
            if reason
            else ""
        )
        if status.code == "confirmation_required":
            assert status.envelope is not None and status.interval is not None
            coverage_rows = "".join(
                f"<li><code>{escape(record_id)}</code>: {low:g}–{high:g} cm⁻¹</li>"
                for record_id, low, high in status.per_record_coverage
            )
            self.range_proposal.object = (
                f'<div class="sers-evidence" data-proposal-digest="{escape(status.proposal_digest or "")}">'
                + escape(tr(
                    f"The full observed range of the selected records, "
                    f"{status.envelope[0]:g}–{status.envelope[1]:g} cm⁻¹, narrows to "
                    f"the proposed shared range {status.interval[0]:g}–"
                    f"{status.interval[1]:g} cm⁻¹. Check this range, then confirm it.",
                    f"선택 기록의 전체 관측 범위 {status.envelope[0]:g}–{status.envelope[1]:g} cm⁻¹에서 "
                    f"공통 제안 범위 {status.interval[0]:g}–{status.interval[1]:g} cm⁻¹로 "
                    "좁아집니다. 이 범위를 확인한 뒤 확정하세요.",
                ))
                + f"<details><summary>{escape(tr('Observed range per record', '기록별 관측 범위'))}"
                f"</summary><ul>{coverage_rows}</ul></details></div>"
            )
        elif (
            status.code == "awaiting_selection"
            and workflow.native_admission is not None
            and (self.form.value or {}).get("auto_range")
        ):
            self.range_proposal.object = (
                '<p class="sers-note" data-range-status="awaiting_selection">'
                + escape(tr(
                    "The automatic search range is not set yet. The numbers above "
                    "are not an applied range; applying a cohort sets it to the "
                    "selected records' shared observed range.",
                    "자동 탐색 범위는 아직 정해지지 않았습니다. 위 숫자는 적용된 범위가 아니며, "
                    "코호트를 적용하면 선택 기록의 공통 관측 범위로 정해집니다.",
                ))
                + "</p>"
            )
        else:
            self.range_proposal.object = ""
        if spot_rows != self._spot_rows:
            self._spot_rows = spot_rows
            self.spot_table.value = _frame(
                [dict(row) for row in spot_rows], SPOT_COLUMNS
            )
        self.spot_table.visible = bool(spot_rows)

        metals = ux.metal_groups(records)
        if len(metals) > 1:
            body = "".join(
                f"<tr><td>{escape(group['metal'])}</td><td>{group['records']}</td>"
                f"<td>{group['coverage_cm1'][0]:g}–{group['coverage_cm1'][1]:g}</td></tr>"
                for group in metals
            )
            self.metal_table.object = (
                '<table class="sers-evidence"><caption>'
                + escape(tr(
                    "Records and observed range (cm⁻¹) per metal (Au/Ag) · never "
                    "averaged together",
                    "금속(Au/Ag)별 기록 수와 관측 범위 (cm⁻¹) · 섞어서 평균하지 않습니다",
                ))
                + f"</caption><thead><tr><th>{escape(tr('Metal', '금속'))}</th>"
                f"<th>{escape(tr('Records', '기록'))}</th>"
                f"<th>{escape(tr('Observed range', '관측 범위'))}</th></tr></thead>"
                f"<tbody>{body}</tbody></table>"
            )
        else:
            self.metal_table.object = ""

    def _sync_spots(self) -> None:
        admission = self.state.workflow.native_admission
        selection = self.cohort_select.value
        cohort, members = self._cohort_members.get(
            selection, (selection, self.member_paths),
        )
        allowed = None if members is None else set(members)
        records = tuple(
            record for record in (() if admission is None else admission.records)
            if summary_cohort_id(record) == cohort
            and (allowed is None or record.filepath in allowed)
        )
        self.spot_selection.set_records(records)
        self._sync_buttons()

    def _sync_buttons(self) -> None:
        self.spot_selection.disabled = self.state.workflow.busy
        cohort_reason = self.cohort_blocked_reason()
        self.cohort_button.disabled = cohort_reason is not None
        if cohort_reason:
            self.cohort_button.description = cohort_reason
        status = self.state.workflow.native_range_status
        self.range_confirm_button.disabled = (
            self.state.workflow.busy
            or not self.state.workflow.native_cohort_id
            or status.code != "confirmation_required"
            or not status.proposal_digest
        )
        reason = self.discover_blocked_reason()
        self.discover_button.disabled = reason is not None
        # Back to the filled next action when no candidates exist (first load, reset,
        # failed search), but never while a run is going: see ``_on_discover``.
        draft = self.state.workflow.draft
        if draft is None:
            self.discovery_settings.object = ""
        else:
            percent = 100 * draft.acquisition_profile.discovery.minimum_relative_prominence
            self.discovery_settings.object = (
                '<p class="sers-muted-note">'
                + escape(tr(
                    f"Applied minimum relative prominence: {percent:g}%. "
                    "Change it in step 1 advanced settings, then apply settings again.",
                    f"적용된 최소 상대 prominence: {percent:g}%. "
                    "1단계 고급 설정에서 변경한 뒤 설정을 다시 적용하세요.",
                )) + '</p>'
            )
        if (not self.state.busy
                and (draft is None or getattr(draft, "candidates", None) is None)):
            self.discover_button.color = "primary"
        self.discover_reason.object = (
            f'<p class="sers-muted-note">{escape(reason)}</p>' if reason else ""
        )

    # -- server-local browser roots -------------------------------------

    def _navigate_folder(self, path: str) -> None:
        navigate_browse_folder(self.browse_root_select, self.browser, path)
        self._render_browse_notice()

    def _on_browse_root(self, event: Any) -> None:
        show_browse_root(self.browser, event.new)
        self._render_browse_notice()

    def _on_range_edit(self, _event: Any) -> None:
        if not self._syncing_range:
            self.form.widgets["auto_range"].value = False

    def _sync_auto_range(self) -> None:
        """Show the automatically applied range in the editable fields."""
        submitted = self.form.value
        draft = self.state.workflow.draft
        workflow = self.state.workflow
        widgets = self.form.widgets
        if (
            not submitted
            or not widgets["auto_range"].value
            or draft is None
            or not workflow.native_cohort_id
            or workflow.native_range_status.code != "ready"
            or workflow.native_range_status.interval is None
        ):
            return
        low, high = (
            float(v) for v in draft.acquisition_profile.region_search.search_range_cm1
        )
        if (widgets["low"].value, widgets["high"].value) == (low, high):
            return
        self._syncing_range = True
        try:
            self.form.adopt({"low": low, "high": high})
        finally:
            self._syncing_range = False

    def _on_typed_source(self, _event: Any) -> None:
        self.form.widgets["source_mode"].value = "text"

    def _on_picked_source(self, event: Any) -> None:
        if event.new:
            self.form.widgets["source_mode"].value = "browser"

    def _on_browse_path(self, event: Any) -> None:
        rerooted, error = apply_typed_browse_path(self.browse_root_select, self.browser, event.new)
        if error is not None:
            self._render_browse_notice(error)
        elif not rerooted:
            self._render_browse_notice()

    def _on_use_folder(self, _event: Any) -> None:
        path = os.path.abspath(os.path.expanduser(str(self.browser.directory or "")))
        if not os.path.isdir(path):
            self._render_browse_notice(
                tr(f"Not used as the data path: the folder does not exist: {path}",
                   f"폴더가 없어 자료 경로로 지정하지 않았습니다: {path}")
            )
            return
        # The typed field is the visible source, so the chosen folder goes there.
        self.form.widgets["source"].value = path
        self._render_browse_notice(chosen=path)

    def _render_browse_notice(
        self, reason: str | None = None, chosen: str | None = None
    ) -> None:
        root = self.browser.root_directory
        use_label = self.use_folder_button.label
        field = self.browser._directory.name
        apply_label = self.form.submit_button.label if hasattr(self, "form") else tr(
            "Apply settings · load data", "설정 적용 · 자료 불러오기")
        text = (
            '<p class="sers-muted-note">'
            + escape(tr(
                f"Current browse root: {root}. Open a folder (double-click), then "
                f"press '{use_label}' to make it the data path. For another folder "
                f"or drive, type its path in the {field} field below and press "
                "Enter. Frequently used locations listed in the SERS_BROWSE_ROOTS "
                f"environment variable (paths separated by '{os.pathsep}') appear "
                "in the root list above.",
                f"현재 탐색 루트: {root}. 폴더 안으로 들어간 뒤(두 번 클릭) "
                f"'{use_label}'을 누르면 그 폴더가 자료 경로가 됩니다. 다른 "
                f"폴더·드라이브는 아래 '{field}' 칸에 경로를 적고 Enter를 누르면 그 "
                "폴더로 이동합니다. 자주 쓰는 위치는 SERS_BROWSE_ROOTS 환경변수(경로를 "
                f"{os.pathsep}로 구분)에 넣으면 위 루트 목록에 미리 나타납니다.",
            ))
            + "</p>"
        )
        if chosen:
            text = (
                '<p class="sers-evidence">'
                + escape(tr(
                    f"Data path set to: {chosen} · press '{apply_label}' to load it.",
                    f"자료 경로로 지정한 폴더: {chosen} · '{apply_label}'를 누르면 불러옵니다.",
                ))
                + "</p>" + text
            )
        if reason:
            text = f'<div class="sers-error" role="alert">{escape(reason)}</div>' + text
        self.browse_notice.object = text

    # -- layout --------------------------------------------------------

    def layout(self) -> pn.Column:
        """Intake and cohort choice for the unified analysis."""
        css = [theme.component_css()]
        widgets = self.form.widgets
        return pn.Column(
            widgets["source_mode"],
            widgets["source"],
            pn.Card(
                pn.pane.Markdown(tr(
                    "Used only when the selected folder has no ASC. Choose the verified "
                    "calibration unit, or supply matching original Solis ASC files for auto detection. "
                    "An existing ASC export can establish the unit without a new instrument measurement.",
                    "선택 폴더에 ASC가 없을 때만 적용합니다. 확인된 보정축 단위를 선택하거나 "
                    "같은 파일의 원본 Solis ASC 폴더를 지정하면 자동 대조합니다. "
                    "기존 ASC로 단위를 확인할 수 있으면 장비에서 다시 확인할 필요가 없습니다.",
                )),
                widgets["sif_axis"],
                widgets["sif_laser_nm"],
                widgets["sif_reference_dir"],
                title=tr("SIF conversion settings (folders without ASC)", "SIF 변환 설정 (ASC 없는 폴더)"),
                collapsed=True, stylesheets=css, sizing_mode="stretch_width",
            ),
            # A collapsed Card rather than an Accordion: the Accordion's own
            # cards take no stylesheet, so they could not shrink on a phone.
            pn.Card(
                pn.Column(
                    self.browse_root_select,
                    self.folder_shortcuts.layout,
                    self.browse_notice,
                    widgets["browse"],
                    self.use_folder_button,
                    sizing_mode="stretch_width",
                    stylesheets=css,
                ),
                title=tr("Server-local file browser", "서버 로컬 파일 브라우저"),
                collapsed=False,
                stylesheets=[*css, theme.SHRINK_CSS],
                sizing_mode="stretch_width",
            ),
            theme.responsive_row(
                widgets["low"], widgets["high"], widgets["baseline"], stylesheets=css
            ),
            self.range_reason,
            self.range_proposal,
            self.range_confirm_button,
            self.range_discard_notice,
            widgets["auto_range"],
            self.form.submit_button,
            self.load_discard_notice,
            self.intake_state,
            self.intake_evidence,
            self.ledger,
            self.ledger_details,
            self.warnings,
            self.intake_voltage_warning,
            self.exclusion_acknowledgement,
            pn.pane.HTML(
                f'<h3 class="sers-heading">{escape(tr("Cohort selection", "코호트 선택"))}</h3>',
                stylesheets=css,
            ),
            self.cohort_select,
            self.spot_selection.layout,
            self.cohort_button,
            self.cohort_discard_notice,
            self.cohort_notice,
            self.cohort_evidence,
            self.cohort_voltage_warning,
            self.spot_table,
            self.metal_table,
            sizing_mode="stretch_width",
            stylesheets=[*css, theme.CONTAINER_SHRINK_CSS],
        )

    def discovery_layout(self) -> pn.Column:
        """Step 3 discovery action; preview lives in the preceding background step."""
        css = [theme.component_css()]
        return pn.Column(
            pn.pane.HTML(
                f'<h3 class="sers-heading">{escape(tr("Candidate search", "후보 탐색"))}</h3>',
                stylesheets=css,
            ),
            self.discovery_settings,
            self.discover_button,
            self.discover_reason,
            self.discover_discard_notice,
            sizing_mode="stretch_width",
            stylesheets=[*css, theme.CONTAINER_SHRINK_CSS],
        )
