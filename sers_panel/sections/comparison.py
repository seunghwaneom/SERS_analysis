"""Step-4 comparison presentation over published, independent cohort evidence."""

from __future__ import annotations

import hashlib
import io
from html import escape
from pathlib import Path
from typing import Any, Callable

import panel as pn

from sers_core.comparison_plotting import (
    build_relative_a_figure,
    build_shape_figure,
    build_side_by_side_figure,
    build_slope_figure,
)
from sers_core.multicohort_types import ComparisonRequest, metal_group
from sers_core.plotting import MATPLOTLIB_LOCK
from sers_core.ui_text import tr

from .. import theme
from ..comparison_state import ComparisonState
from ..state import SubmitForm


class ComparisonSection:
    """No fitting, selection policy, or numerical validation lives in the view."""

    def __init__(
        self, state: ComparisonState, *,
        request_builder: Callable[[], ComparisonRequest] | None = None,
        blocked_reason: Callable[[], str | None] | None = None,
        model_reviews: Any = None,
    ) -> None:
        self.state = state
        self.request_builder = request_builder
        self.blocked_reason = blocked_reason
        css = [theme.component_css()]
        self.output = pn.widgets.TextInput(
            label=tr("New comparison output folder", "새 비교 저장 폴더"),
            sizing_mode="stretch_width", stylesheets=css,
        )
        self.form = SubmitForm(
            {"output": self.output},
            submit_label=tr("Fit reviewed cohorts independently", "검토한 코호트 독립 피팅"),
            on_submit=self._run, stylesheets=css,
        )
        self.cancel_button = pn.widgets.Button(label=tr("Cancel comparison", "비교 취소"))
        self.cancel_button.on_click(lambda _event: state.cancel())
        self.load_path = pn.widgets.TextInput(
            label=tr("Saved comparison folder", "저장된 비교 폴더"),
            sizing_mode="stretch_width", stylesheets=css,
        )
        self.load_button = pn.widgets.Button(label=tr("Load saved comparison", "저장된 비교 불러오기"))
        self.load_button.on_click(self._load)
        self.notice = pn.pane.HTML(stylesheets=css, sizing_mode="stretch_width")
        self.run_reason = pn.pane.Str(sizing_mode="stretch_width", stylesheets=css)
        self.cohort_table = pn.pane.HTML(stylesheets=css, sizing_mode="stretch_width")
        self.references = pn.pane.HTML(stylesheets=css, sizing_mode="stretch_width")
        self.window_note = pn.pane.HTML(stylesheets=css, sizing_mode="stretch_width")
        self.drafts = pn.Column(sizing_mode="stretch_width")
        self.metal = pn.widgets.Select(label=tr("Metal folder group", "금속 폴더 그룹"), options=[])
        self.molecule = pn.widgets.Select(label=tr("Literal molecule", "파일명 분자 표기"), options=[])
        self.figure_columns = [pn.Column(sizing_mode="stretch_width") for _ in range(5)]
        self.figure_tabs = pn.Tabs(
            *zip((
                tr("C slopes", "C 기울기"), tr("Model-centre slopes", "모델 중심 기울기"),
                tr("Relative A(V)", "상대 A(V)"), tr("Mean shape", "평균 스펙트럼 모양"),
                tr("Side by side", "실험별 나란히"),
            ), self.figure_columns), dynamic=True, sizing_mode="stretch_width",
        )
        self._figure_key: tuple[Any, ...] | None = None
        self._rendering = False
        self.metal.param.watch(self._selection_changed, "value")
        self.molecule.param.watch(self._selection_changed, "value")
        self.figure_tabs.param.watch(self._selection_changed, "active")
        self._layout = pn.Column(
            pn.pane.HTML(
                '<p class="sers-muted-note">' + escape(tr(
                    "Descriptive comparison only. No pooling across SPOTs, cohorts, metals or molecules. "
                    "Metal from folder name, unconfirmed. References have no applied potential. "
                    "Current-cohort review and publication approvals remain separate.",
                    "기술적 비교 전용입니다. SPOT·코호트·금속·분자 간 통합 추정은 하지 않습니다. "
                    "금속은 폴더명이며 미확인입니다. 참조에는 인가 전위가 없습니다. "
                    "현재 코호트 검토·출판 승인은 별개입니다.",
                )) + "</p>", stylesheets=css),
            self.load_path, self.load_button,
            pn.pane.HTML("<h3>" + tr("Per-cohort model decisions", "코호트별 모델 확정") + "</h3>",
                         stylesheets=css),
            model_reviews if model_reviews is not None else pn.Column(),
            pn.pane.Str(tr(
                "Applied cohorts require confirmed model decisions. Standalone references use the "
                "existing unambiguous automatic policy; unresolved references remain unavailable.",
                "인가 전위 코호트는 모델 확정이 필요합니다. 독립 참조는 기존의 명확한 자동 정책을 "
                "사용하며 미해결 참조는 비교값을 제공하지 않습니다.",
            ), sizing_mode="stretch_width"),
            self.output, self.form.submit_button, self.run_reason, self.cancel_button,
            self.notice, self.cohort_table, self.drafts, self.window_note,
            pn.FlexBox(self.metal, self.molecule, flex_wrap="wrap", sizing_mode="stretch_width"),
            self.figure_tabs, self.references,
            sizing_mode="stretch_width", stylesheets=css,
        )
        state.subscribe(self.render)
        self.render()

    def _run(self, submitted: dict[str, Any]) -> None:
        try:
            if not submitted["output"].strip():
                raise ValueError("Choose a new output folder.")
            if self.request_builder is None:
                raise ValueError("Select and review comparison cohorts in steps 1-3.")
            request = self.request_builder()
            self.state.run(request, submitted["output"])
        except (ValueError, TypeError, KeyError, OSError, RuntimeError) as exc:
            self.state.notice = str(exc)
            self.render()

    def _load(self, _event: Any = None) -> None:
        try:
            self.state.load(self.load_path.value)
        except (ValueError, TypeError, KeyError, OSError) as exc:
            self.state.notice = str(exc)
            self.render()

    def _selection_changed(self, _event: Any) -> None:
        if not self._rendering:
            self._render_figure()

    def render(self) -> None:
        self._rendering = True
        try:
            reason = self.blocked_reason() if self.blocked_reason is not None else (
                None if self.request_builder is not None else
                tr("Select and review comparison cohorts in steps 1-3.",
                   "1~3단계에서 비교 코호트를 선택하고 검토하세요.")
            )
            self.run_reason.object = reason or ""
            self.form.submit_button.disabled = self.state.busy or reason is not None
            self.cancel_button.disabled = not self.state.busy
            self.load_button.disabled = self.state.busy
            self.notice.object = (
                '<div class="sers-error" role="alert">' + escape(self.state.notice) + "</div>"
                if self.state.notice else
                '<p role="status">' + tr("Running comparison", "비교 실행 중") + "</p>"
                if self.state.busy else ""
            )
            request, stored = self.state.request, self.state.stored
            entries = () if request is None else request.cohorts
            statuses = {s.item_id: s for s in self.state.statuses}
            rows = []
            for entry in entries:
                status = statuses.get(entry.cohort_id)
                projection = stored.cohorts.get(entry.cohort_id) if stored else None
                spots = len({s.spot_id for r in projection.regions for s in r.spots}) if projection else None
                rows.append(
                    '<tr data-cohort-id="' + escape(entry.cohort_id, quote=True) + '">'
                    + "".join("<td>" + escape(str(value)) + "</td>" for value in (
                        entry.cohort_id, entry.molecule, entry.date,
                        f"{metal_group(entry.metal_folder_label)} (folder name, unconfirmed)",
                        len(entry.member_paths), spots if spots is not None else "unavailable",
                        entry.plan_source, status.state if status else "pending",
                        "; ".join(status.reasons) if status else "",
                    )) + "</tr>"
                )
            self.cohort_table.object = (
                '<div style="overflow-x:auto"><table><thead><tr>'
                + "".join("<th>" + escape(label) + "</th>" for label in (
                    "Cohort ID", "Molecule", "Date", "Metal", "Members", "SPOTs", "Plan", "State", "Reason",
                )) + "</tr></thead><tbody>" + "".join(rows) + "</tbody></table></div>"
                if entries else "<p>" + tr("Select datasets in step 1 or load a saved comparison.",
                                         "1단계에서 자료를 선택하거나 저장된 비교를 불러오세요.") + "</p>"
            )
            draft_widgets = []
            if self.state.root is not None:
                for status in self.state.statuses:
                    if status.state != "needs_analyst_decision":
                        continue
                    draft = self.state.root / "cohorts" / hashlib.sha256(
                        status.item_id.encode("utf-8")).hexdigest() / "draft.json"
                    if draft.is_file():
                        draft_widgets.extend((
                            pn.pane.Str(str(draft), sizing_mode="stretch_width"),
                            pn.widgets.FileDownload(
                                callback=lambda path=draft: io.BytesIO(Path(path).read_bytes()),
                                filename="draft.json", label=f"Download draft: {status.item_id}",
                            ),
                        ))
            self.drafts.objects = draft_widgets
            ref_rows = []
            if stored:
                for owner, references in stored.references.items():
                    for row in references:
                        reasons = tuple(dict.fromkeys(
                            reason for reason in (row.reason, row.a_rel_reason) if reason is not None
                        ))
                        ref_rows.append(
                            '<li data-reference-kind="' + escape(row.kind, quote=True) + '">'
                            + escape(f"{owner} | {row.spot_id} | {row.label} | no applied potential")
                            + (" | " + escape("; ".join(reasons)) if reasons else "")
                            + "</li>"
                        )
            self.references.object = (
                '<h3>' + tr("Reference strip (no potential axis)", "참조 (전위 축 없음)") + "</h3><ul>"
                + "".join(ref_rows) + "</ul>"
                if ref_rows else "<p>" + tr("No published reference rows.", "게시된 참조 기록이 없습니다.") + "</p>"
            )
            self.window_note.object = ""
            if stored:
                audit_rows = []
                for item_id, audit in stored.comparison_windows.items():
                    bounds = audit["common_bounds_cm1"]
                    reason = audit["unavailable_reason"]
                    attributes = (
                        f' data-common-lower="{bounds[0]}" data-common-upper="{bounds[1]}"'
                        if bounds is not None else
                        ' data-unavailable-reason="' + escape(str(reason), quote=True) + '"'
                    )
                    exclusions = "; ".join(
                        f'{item["item_id"]}: {item["state"]} ({item["reason"]})'
                        for item in audit["excluded_items"]
                    )
                    audit_rows.append(
                        '<tr data-window-item-id="' + escape(item_id, quote=True) + '"' + attributes + ">"
                        + "".join("<td>" + escape(str(value)) + "</td>" for value in (
                            item_id, audit["molecule"],
                            f"{bounds[0]} to {bounds[1]} cm-1" if bounds is not None else f"unavailable: {reason}",
                            ", ".join(audit["contributors"]), exclusions or "none",
                        )) + "</tr>"
                    )
                self.window_note.object = (
                    '<div data-window-policy="' + escape(stored.window_policy, quote=True) + '"><p>'
                ) + escape(
                    f"C/A window policy: {stored.window_policy}. Relative A: replicate-first. "
                    "Components: rank of median fitted centre; all components retained."
                ) + "</p>" + (
                    '<div style="overflow-x:auto"><table><thead><tr>'
                    + "".join("<th>" + heading + "</th>" for heading in (
                        "Item", "Literal molecule", "Actual common bounds", "Participants", "Excluded items",
                    )) + "</tr></thead><tbody>" + "".join(audit_rows) + "</tbody></table></div>"
                    if audit_rows else "<p>Legacy cohort-selected windows; no shared-window audit.</p>"
                ) + "<details><summary>Original windows, source bindings and unavailable reasons</summary><pre>" + escape(
                    str(dict(stored.comparison_windows)) + "\n" + str(dict(stored.window_conflicts))
                ) + "</pre></details></div>"
            metals = list(dict.fromkeys(
                [e.metal_group for e in entries]
                + ([metal_group(r.metal_folder_label) for r in request.references] if request else [])
            ))
            self.metal.options = metals
            if self.metal.value not in metals:
                self.metal.value = metals[0] if metals else None
            molecules = list(dict.fromkeys(e.molecule for e in entries))
            self.molecule.options = molecules
            if self.molecule.value not in molecules:
                self.molecule.value = molecules[0] if molecules else None
        finally:
            self._rendering = False
        self._render_figure()

    def _render_figure(self) -> None:
        stored = self.state.stored
        key = (id(stored), self.metal.value, self.molecule.value, self.figure_tabs.active)
        if key == self._figure_key:
            return
        for column in self.figure_columns:
            column.clear()
        column = self.figure_columns[self.figure_tabs.active]
        if stored is None or self.metal.value is None:
            column.append(pn.pane.Str(tr("Figures appear after a completed run or load.",
                                         "실행 완료 또는 불러오기 뒤에 그림을 표시합니다.")))
        else:
            metal = self.metal.value
            index = self.figure_tabs.active
            if index < 2:
                figure, _rows = build_slope_figure(stored, metal, "Q1" if index == 0 else "Q2")
            elif index == 2:
                figure, _rows = build_relative_a_figure(stored, metal)
            elif index == 3:
                figure, _rows = build_shape_figure(stored, metal)
            elif self.molecule.value is not None:
                figure, _rows = build_side_by_side_figure(stored, self.molecule.value, metal)
            else:
                column.append(pn.pane.Str("No applied cohorts for a side-by-side view."))
                self._figure_key = key
                return
            image = io.BytesIO()
            with MATPLOTLIB_LOCK:
                figure.savefig(image, format="png", dpi=120)
                figure.clear()
            column.append(pn.pane.PNG(image.getvalue(), sizing_mode="stretch_width"))
        self._figure_key = key

    def layout(self) -> pn.Column:
        return self._layout
