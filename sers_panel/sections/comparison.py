"""Comparison run and results presentation over published, independent cohort evidence."""

from __future__ import annotations

import base64
import hashlib
import io
from datetime import datetime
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

from .. import theme, workspace_root
from ..comparison_state import ComparisonState
from ..state import SubmitForm
from .comparison_intake import display_label


FIGURE_TABS_WRAP_CSS = f"""
@media (max-width: {theme.NARROW_BREAKPOINT_PX - 1}px) {{
  :host(.bk-above) .bk-headers-wrapper {{
    flex-wrap: wrap;
    overflow-x: hidden;
    min-width: 0;
    max-width: 100%;
  }}
  .bk-tab {{
    white-space: normal;
    overflow-wrap: anywhere;
    min-width: 0;
    max-width: 100%;
    box-sizing: border-box;
  }}
}}
"""


def default_output_folder(now: datetime | None = None) -> str:
    """A comparison folder under the checkout that does not exist yet."""
    base = workspace_root() / "output" / "comparisons"
    stem = "comparison-" + (now or datetime.now()).strftime("%Y%m%d-%H%M%S")
    folder, suffix = base / stem, 1
    while folder.exists():
        suffix += 1
        folder = base / f"{stem}-{suffix}"
    return str(folder)


def _display_names(*requests: ComparisonRequest | None) -> dict[str, str]:
    """Readable labels by item id; an id no request names shows as itself."""
    names: dict[str, str] = {}
    for request in requests:
        if request is not None:
            names.update((entry.cohort_id, display_label(entry)) for entry in request.cohorts)
            names.update((entry.reference_id, display_label(entry)) for entry in request.references)
    return names


def _named_cell(text: str, ids: str) -> str:
    """A table cell showing a readable label, with the raw ids kept in its title."""
    return '<td title="' + escape(ids, quote=True) + '">' + escape(text) + "</td>"


def _window_reason(code: str) -> str:
    """A readable phrase for a stored C/A window reason code; unknown codes stay as is."""
    texts = {
        "unmatched_multiple_regions": tr(
            "a cohort of this molecule has more than one fitting region; C/A needs exactly "
            "one per cohort",
            "이 분자의 코호트 중 피팅 영역이 2개 이상인 것이 있습니다. C/A는 코호트마다 영역이 "
            "정확히 1개여야 합니다"),
        "empty_intersection": tr("the cohorts' fitting regions do not overlap",
                                 "코호트들의 피팅 영역이 겹치지 않습니다"),
        "no_selected_region": tr("no fitting region selected", "선택한 피팅 영역이 없습니다"),
    }
    return texts.get(code, code)


class ComparisonSection:
    """No fitting, selection policy, or numerical validation lives in the view."""

    def __init__(
        self, state: ComparisonState, *,
        request_builder: Callable[[], ComparisonRequest] | None = None,
        blocked_reason: Callable[[], str | None] | None = None,
        model_reviews: Any = None,
        current_plan_digests: Callable[[], dict[str, str | None]] | None = None,
    ) -> None:
        self.state = state
        self.request_builder = request_builder
        self.blocked_reason = blocked_reason
        #: Current reviewed plan digest by cohort id; None or absent when unresolved.
        self.current_plan_digests = current_plan_digests
        #: The started run's request and its cohorts' plan digests, by cohort id.
        self._run_digests: tuple[ComparisonRequest, dict[str, str | None]] | None = None
        css = [theme.component_css()]
        self.output = pn.widgets.TextInput(
            label=tr("New comparison output folder", "새 비교 저장 폴더"),
            value=default_output_folder(), sizing_mode="stretch_width", stylesheets=css,
        )
        #: The folder of the started run, until that run has finished.
        self._run_output: str | None = None
        self.form = SubmitForm(
            {"output": self.output},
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
        #: Independence statement and shown / not-shown / reference counts.
        self.summary = pn.pane.HTML(stylesheets=css, sizing_mode="stretch_width")
        self.cohort_table = pn.pane.HTML(stylesheets=css, sizing_mode="stretch_width")
        self.references = pn.pane.HTML(stylesheets=css, sizing_mode="stretch_width")
        #: One row per literal molecule; the per-item audit stays folded below it.
        self.window_summary = pn.pane.HTML(stylesheets=css, sizing_mode="stretch_width")
        self.window_note = pn.pane.HTML(stylesheets=css, sizing_mode="stretch_width")
        self.full_record = pn.pane.HTML(stylesheets=css, sizing_mode="stretch_width")
        self.drafts = pn.Column(sizing_mode="stretch_width")
        self.window_details = pn.Card(
            self.window_note,
            title=tr("Details · window per item: exact bounds, participants, excluded items",
                     "상세 · 항목별 창: 정확한 경계, 참여 항목, 제외 항목"),
            collapsed=True, sizing_mode="stretch_width", stylesheets=css,
        )
        self.record_card = pn.Card(
            self.full_record, self.drafts,
            title=tr("Full record · original windows, source bindings, draft files",
                     "전체 기록 · 원래 창, 원본 연결, 초안 파일"),
            collapsed=True, sizing_mode="stretch_width", stylesheets=css,
        )
        self.metal = pn.widgets.Select(label=tr("Metal folder group", "금속 폴더 그룹"), options=[])
        self.molecule = pn.widgets.Select(
            label=tr("Literal molecule for side by side", "나란히 보기 분자 (파일명 표기)"), options=[])
        self.view_controls = pn.Column(
            self.metal,
            pn.pane.HTML('<p class="sers-muted-note">' + escape(tr(
                "The metal folder group selects every figure. C slopes, Model-centre slopes, "
                "Relative A(V) and Mean shape show all molecules of that group; Side by side shows "
                "the one molecule chosen inside its tab. View choices change only what is displayed, "
                "never the confirmed cohorts or any molecule's common window.",
                "금속 폴더 그룹은 모든 그림에 적용됩니다. C 기울기·모델 중심 기울기·상대 A(V)·평균 "
                "스펙트럼 모양은 그 그룹의 모든 분자를 보여 주고, 나란히 보기는 그 탭 안에서 고른 분자 "
                "하나를 보여 줍니다. 보기 선택은 표시만 바꾸며 확정된 코호트나 분자별 공통 창은 바꾸지 "
                "않습니다.",
            )) + "</p>", stylesheets=css, sizing_mode="stretch_width"),
            sizing_mode="stretch_width",
        )
        self.figure_columns = [pn.Column(sizing_mode="stretch_width") for _ in range(5)]
        # The molecule choice sits inside the one figure tab it selects.
        side_by_side = pn.Column(
            self.molecule,
            pn.pane.HTML('<p class="sers-muted-note">' + escape(tr(
                "Selects the molecule for this side-by-side figure only; the other figure tabs show "
                "all molecules of the metal folder group.",
                "이 나란히 보기 그림의 분자만 고릅니다. 다른 그림 탭은 금속 폴더 그룹의 모든 분자를 "
                "보여 줍니다.",
            )) + "</p>", stylesheets=css, sizing_mode="stretch_width"),
            self.figure_columns[4], sizing_mode="stretch_width",
        )
        self.figure_tabs = pn.Tabs(
            *zip((
                tr("C slopes (region-window C)", "C 기울기 (영역 창 C)"),
                tr("Model-centre slopes (fitted centres)", "모델 중심 기울기 (피팅 중심)"),
                tr("Relative A(V)", "상대 A(V)"), tr("Mean shape", "평균 스펙트럼 모양"),
                tr("Side by side · one molecule", "실험별 나란히 · 분자 하나"),
            ), (*self.figure_columns[:4], side_by_side)), dynamic=True, sizing_mode="stretch_width",
            stylesheets=[FIGURE_TABS_WRAP_CSS],
        )
        self._figure_key: tuple[Any, ...] | None = None
        self._rendering = False
        self.metal.param.watch(self._selection_changed, "value")
        self.molecule.param.watch(self._selection_changed, "value")
        self.figure_tabs.param.watch(self._selection_changed, "active")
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
            self.output, self.form.submit_button, self.run_reason, self.cancel_button,
            sizing_mode="stretch_width", stylesheets=css,
        )
        # Results first, records later: summary, view choice, figures, tables,
        # common windows and exclusions, then the folded full record.
        self._results_layout = pn.Column(
            self.saved_banner, self.stale_banner, self.notice, self.summary,
            self.view_controls, self.figure_tabs, self.cohort_table, self.references,
            self.window_summary, self.window_details, self.record_card,
            sizing_mode="stretch_width", stylesheets=css,
        )
        # Single-dataset mode and replay show every part in one tab; the
        # multi-dataset console moves them into steps 1, 4 and 5 instead.
        self._layout = pn.Column(
            self.load_path, self.load_button, self._run_layout, self._results_layout,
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
            self._run_output = submitted["output"].strip()
            self._run_digests = (request, {entry.cohort_id: entry.plan_sha256 for entry in request.cohorts})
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

    def _changed_cohorts(self) -> list[str]:
        """Labels of run cohorts whose current reviewed plan differs from the run's."""
        if self._run_digests is None or self.current_plan_digests is None:
            return []
        request, recorded = self._run_digests
        if self.state.request is not request:
            # A saved load (or no run from this view) is never marked stale.
            return []
        current = self.current_plan_digests()
        return [display_label(entry) for entry in request.cohorts
                if current.get(entry.cohort_id) != recorded[entry.cohort_id]]

    @property
    def results_stale(self) -> bool:
        """Shown run results predate a step 2-4 change to a cohort's reviewed plan."""
        return bool(self._changed_cohorts())

    def _selection_changed(self, _event: Any) -> None:
        if not self._rendering:
            self._render_figure()

    def render(self) -> None:
        if self._run_output is not None and not self.state.busy:
            # A run that published a result owns its folder; the next run needs a
            # new one. A refused or failed run keeps the analyst's path and notice.
            current = self.output.value.strip()
            if self.state.stored is not None and (
                    current == self._run_output or (current and Path(current).exists())):
                self.output.value = default_output_folder()
            self._run_output = None
        self._rendering = True
        try:
            reason = self.blocked_reason() if self.blocked_reason is not None else (
                None if self.request_builder is not None else
                tr("Select and review comparison cohorts in steps 1-3.",
                   "1~3단계에서 비교 코호트를 선택하고 검토하세요.")
            )
            self.run_reason.object = theme.prose_html(reason or "")
            changed = ", ".join(self._changed_cohorts())
            self.stale_banner.object = (
                '<div class="sers-error" role="alert">' + escape(tr(
                    f"These results are from before a change in step 2-4 (cohorts: {changed}). "
                    "Fit the reviewed cohorts again to update them.",
                    f"이 결과는 2~4단계 변경 이전의 결과입니다 (코호트: {changed}). "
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
            self.summary.object = (
                '<h3 class="sers-heading">' + escape(tr("Comparison summary", "비교 요약")) + "</h3><p><b>"
                + escape(tr("Independent analysis per cohort · no pooled estimate across cohorts",
                            "코호트별 독립 분석 · 코호트 간 통합 추정 없음"))
                + "</b></p>" + counts + '<p class="sers-muted-note">' + escape(tr(
                    "Descriptive comparison only. No pooling across SPOTs, cohorts, metals or molecules. "
                    "Metal from folder name, unconfirmed. References have no applied potential. "
                    "Current-cohort review and publication approvals remain separate.",
                    "기술적 비교 전용입니다. SPOT·코호트·금속·분자 간 통합 추정은 하지 않습니다. "
                    "금속은 폴더명이며 미확인입니다. 참조에는 인가 전위가 없습니다. "
                    "현재 코호트 검토·출판 승인은 별개입니다.",
                )) + "</p>"
            )
            entries = () if request is None else request.cohorts
            names = _display_names(request, stored.request if stored else None)
            statuses = {s.item_id: s for s in self.state.statuses}
            rows = []
            for entry in entries:
                status = statuses.get(entry.cohort_id)
                projection = stored.cohorts.get(entry.cohort_id) if stored else None
                spots = len({s.spot_id for r in projection.regions for s in r.spots}) if projection else None
                rows.append(
                    '<tr data-cohort-id="' + escape(entry.cohort_id, quote=True) + '">'
                    + _named_cell(display_label(entry), entry.cohort_id)
                    + "".join("<td>" + escape(str(value)) + "</td>" for value in (
                        entry.molecule, entry.date,
                        f"{metal_group(entry.metal_folder_label)} "
                        f"({tr('folder name, unconfirmed', '폴더명, 미확인')})",
                        len(entry.member_paths), spots if spots is not None else tr("unavailable", "없음"),
                        entry.plan_source, status.state if status else "pending",
                        "; ".join(status.reasons) if status else "",
                    )) + "</tr>"
                )
            self.cohort_table.object = (
                '<h3 class="sers-heading">' + escape(tr("Cohort states and counts", "코호트 상태와 개수")) + "</h3>"
                + '<div style="overflow-x:auto"><table><thead><tr>'
                + "".join("<th>" + escape(label) + "</th>" for label in (
                    tr("Cohort", "코호트"), tr("Molecule", "분자"), tr("Date", "날짜"),
                    tr("Metal", "금속"), tr("Members", "파일 수"), tr("SPOTs", "SPOT 수"),
                    tr("Plan", "계획"), tr("State", "상태"), tr("Reason", "이유"),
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
                            theme.wrapping_str(str(draft), sizing_mode="stretch_width"),
                            pn.widgets.FileDownload(
                                callback=lambda path=draft: io.BytesIO(Path(path).read_bytes()),
                                filename="draft.json",
                                label=tr(f"Download draft: {names.get(status.item_id, status.item_id)}",
                                         f"초안 내려받기: {names.get(status.item_id, status.item_id)}"),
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
                            '<li data-reference-kind="' + escape(row.kind, quote=True)
                            + '" title="' + escape(owner, quote=True) + '">'
                            + escape(f"{names.get(owner, owner)} | {row.spot_id} | {row.label} | "
                                     "no applied potential")
                            + (" | " + escape("; ".join(reasons)) if reasons else "")
                            + "</li>"
                        )
            self.references.object = (
                '<h3 class="sers-heading">'
                + escape(tr("Reference strip (no potential axis)", "참조 (전위 축 없음)")) + "</h3>" + (
                    "<ul>" + "".join(ref_rows) + "</ul>" if ref_rows else
                    '<p data-reference-rows="0">' + escape(tr("No reference data.", "참조 자료 없음.")) + "</p>"
                )
            )
            self.window_note.object = self.window_summary.object = self.full_record.object = ""
            if stored:
                audit_rows = []
                audits_by_molecule: dict[str, list[Any]] = {}
                for item_id, audit in stored.comparison_windows.items():
                    audits_by_molecule.setdefault(audit["molecule"], []).append(audit)
                    bounds = audit["common_bounds_cm1"]
                    reason = audit["unavailable_reason"]
                    attributes = (
                        f' data-common-lower="{bounds[0]}" data-common-upper="{bounds[1]}"'
                        if bounds is not None else
                        ' data-unavailable-reason="' + escape(str(reason), quote=True) + '"'
                    )
                    excluded = audit["excluded_items"]
                    exclusions = "; ".join(
                        f'{names.get(item["item_id"], item["item_id"])}: {item["state"]} ({item["reason"]})'
                        for item in excluded
                    )
                    contributors = audit["contributors"]
                    audit_rows.append(
                        '<tr data-window-item-id="' + escape(item_id, quote=True) + '"' + attributes + ">"
                        + _named_cell(names.get(item_id, item_id), item_id)
                        + "".join("<td>" + escape(str(value)) + "</td>" for value in (
                            audit["molecule"],
                            tr(f"{bounds[0]} to {bounds[1]} cm-1", f"{bounds[0]} ~ {bounds[1]} cm-1")
                            if bounds is not None else tr(f"unavailable: {reason}", f"없음: {reason}"),
                        ))
                        + _named_cell(", ".join(str(names.get(item, item)) for item in contributors),
                                      ", ".join(str(item) for item in contributors))
                        + _named_cell(exclusions or tr("none", "없음"),
                                      "; ".join(item["item_id"] for item in excluded))
                        + "</tr>"
                    )
                legacy = "<p>" + escape(tr(
                    "Legacy cohort-selected windows; no shared-window audit.",
                    "이전 형식의 코호트별 선택 창이며 공통 창 감사 기록이 없습니다.",
                )) + "</p>"
                # Exact bounds, raw ids and exclusion details stay in this folded audit.
                self.window_note.object = (
                    '<div data-window-policy="' + escape(stored.window_policy, quote=True) + '">' + (
                        '<div style="overflow-x:auto"><table><thead><tr>'
                        + "".join("<th>" + escape(heading) + "</th>" for heading in (
                            tr("Item", "항목"), tr("Literal molecule", "파일명 분자 표기"),
                            tr("Actual common bounds", "실제 공통 경계"), tr("Participants", "참여 항목"),
                            tr("Excluded items", "제외 항목"),
                        )) + "</tr></thead><tbody>" + "".join(audit_rows) + "</tbody></table></div>"
                        if audit_rows else legacy
                    ) + "</div>"
                )
                # One row per literal molecule, read from the same stored audit values.
                molecule_rows = []
                for molecule, audits in audits_by_molecule.items():
                    windows = list(dict.fromkeys(
                        tuple(audit["common_bounds_cm1"]) for audit in audits
                        if audit["common_bounds_cm1"] is not None
                    ))
                    participants = list(dict.fromkeys(item for audit in audits for item in audit["contributors"]))
                    left_out = {item["item_id"]: str(item["reason"])
                                for audit in audits for item in audit["excluded_items"]}
                    unavailable = list(dict.fromkeys(
                        str(audit["unavailable_reason"]) for audit in audits
                        if audit["unavailable_reason"] is not None
                    ))
                    limits = []
                    if left_out:
                        why = ", ".join(dict.fromkeys(_window_reason(code) for code in left_out.values()))
                        limits.append(tr(f"{len(left_out)} excluded ({why})", f"{len(left_out)}개 제외 ({why})"))
                    if unavailable:
                        limits.append(tr("C/A unavailable: " + ", ".join(map(_window_reason, unavailable)),
                                         "C/A 없음: " + ", ".join(map(_window_reason, unavailable))))
                    molecule_rows.append(
                        '<tr data-molecule="' + escape(molecule, quote=True)
                        + f'" data-participant-count="{len(participants)}"'
                        + f' data-excluded-count="{len(left_out)}">'
                        + "".join("<td>" + escape(str(value)) + "</td>" for value in (
                            molecule,
                            "; ".join(tr(f"{lower} to {upper} cm-1", f"{lower} ~ {upper} cm-1")
                                      for lower, upper in windows) or tr("unavailable", "없음"),
                            len(participants),
                            "; ".join(limits) or tr("none", "없음"),
                        )) + "</tr>"
                    )
                policy, conflicts = stored.window_policy, len(stored.window_conflicts)
                self.window_summary.object = (
                    '<h3 class="sers-heading">'
                    + escape(tr("Common windows and exclusions", "공통 창과 제외 항목")) + "</h3><p>"
                    + escape(tr(
                        f"C/A window policy: {policy}. Relative A: replicate-first. "
                        "Components: rank of median fitted centre; all components retained.",
                        f"C/A 창 정책: {policy}. 상대 A: 반복 측정을 먼저 평균. "
                        "성분: 피팅 중심 중앙값 순위, 모든 성분 유지.",
                    )) + "</p>" + (
                        '<div style="overflow-x:auto"><table><thead><tr>'
                        + "".join("<th>" + escape(heading) + "</th>" for heading in (
                            tr("Molecule", "분자"), tr("Applied common window", "적용 공통 창"),
                            tr("Participating items", "참여 항목 수"), tr("Limitation", "제한 사항"),
                        )) + "</tr></thead><tbody>" + "".join(molecule_rows) + "</tbody></table></div>"
                        if molecule_rows else legacy + ("<p>" + escape(tr(
                            f"{conflicts} items have unequal stored windows for their molecule; "
                            "their C/A comparison is withheld.",
                            f"{conflicts}개 항목은 같은 분자의 저장 창이 서로 달라 C/A 비교를 보류합니다.",
                        )) + "</p>" if conflicts else "")
                    )
                )
                self.full_record.object = (
                    "<p>" + escape(tr("Original windows, source bindings and unavailable reasons",
                                      "원래 창, 원본 연결, 사용 불가 이유")) + '</p><pre class="sers-evidence">'
                    + escape(str(dict(stored.comparison_windows)) + "\n" + str(dict(stored.window_conflicts)))
                    + "</pre>"
                )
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
        # The molecule choice, inside the side-by-side tab, selects only that
        # figure; the other tabs always show every molecule of the chosen metal
        # group, and each figure's caption says which.
        key = (id(stored), self.metal.value, self.molecule.value, self.figure_tabs.active)
        if key == self._figure_key:
            return
        for column in self.figure_columns:
            column.clear()
        column = self.figure_columns[self.figure_tabs.active]
        if stored is None or self.metal.value is None:
            column.append(theme.wrapping_prose(tr("Figures appear after a completed run or load.",
                                         "실행 완료 또는 불러오기 뒤에 그림을 표시합니다."),
                                               stylesheets=self._css))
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
                column.append(theme.wrapping_prose(tr("No applied cohorts for a side-by-side view.",
                                                    "나란히 볼 인가 전위 코호트가 없습니다."),
                                                   stylesheets=self._css))
                self._figure_key = key
                return
            image = io.BytesIO()
            with MATPLOTLIB_LOCK:
                # Shown no wider than drawn: a one-panel figure is not blown up.
                width_px = round(figure.get_figwidth() * 120)
                figure.savefig(image, format="png", dpi=120)
                figure.clear()
            column.append(self._figure_caption(stored, metal, index))
            # An <img> sized by its width leaves no empty band under the figure; on a
            # phone it keeps a readable width and scrolls inside its own box.
            encoded = base64.b64encode(image.getvalue()).decode("ascii")
            alt = escape(tr("Comparison figure", "비교 그림"))
            column.append(pn.pane.HTML(
                '<div class="sers-figure-scroll" style="overflow-x:auto;max-width:100%;">'
                f'<img src="data:image/png;base64,{encoded}" alt="{alt}" data-comparison-figure="1" '
                f'style="display:block;width:100%;max-width:{width_px}px;'
                f'min-width:{min(720, width_px)}px;height:auto;"></div>',
                sizing_mode="stretch_width", stylesheets=self._css,
            ))
        self._figure_key = key

    def _figure_caption(self, stored: Any, metal: str, index: int) -> pn.pane.HTML:
        """Which molecules and which quantity the shown figure covers."""
        reference_rows = sum(
            len(stored.references.get(entry.reference_id, ())) for entry in stored.request.references
            if metal_group(entry.metal_folder_label) == metal
        )
        if index < 4:
            molecules = ", ".join(dict.fromkeys(
                [entry.molecule for entry in stored.request.cohorts if entry.metal_group == metal]
                + [entry.molecule for entry in stored.request.references
                   if metal_group(entry.metal_folder_label) == metal]
            ))
            scope = tr(f"{metal} · all molecules ({molecules})", f"{metal} · 전체 분자 ({molecules})")
            attributes = 'data-figure-scope="all-molecules"'
        else:
            molecule = str(self.molecule.value)
            scope = tr(f"{metal} · {molecule} only", f"{metal} · {molecule}만")
            attributes = 'data-figure-scope="selected-molecule" data-molecule="' + escape(molecule, quote=True) + '"'
        meaning = (
            tr("Region-window C: the centroid in the region window, OLS slope per SPOT ±1 SE. "
               "A different quantity from the model centre.",
               "영역 창 C: 영역 창 안의 무게중심, SPOT별 OLS 기울기 ±1 SE. 모델 중심과 다른 양입니다."),
            tr("Model centre: the stored fitted component centres, GLS slope ±1 SE, one row per "
               "component. A different quantity from region-window C.",
               "모델 중심: 저장된 피팅 성분 중심, GLS 기울기 ±1 SE, 성분마다 한 줄. 영역 창 C와 다른 양입니다."),
            tr("Region-window A over each SPOT's denominator, replicate-first; SE is conditional on the SPOT mean.",
               "영역 창 A를 SPOT별 분모로 나눈 값, 반복 측정 먼저 평균; SE는 SPOT 평균 조건부입니다."),
            tr("Within-SPOT mean shape on native grids; shading is SPOT spread, not SE.",
               "원래 격자의 SPOT 내 평균 모양; 음영은 SE가 아니라 SPOT 간 퍼짐입니다."),
            tr("Experiments are columns; rows are C slope, model-centre slope, relative A and shape.",
               "실험이 열이고, 행은 C 기울기·모델 중심 기울기·상대 A·모양입니다."),
        )[index]
        if index == 0 and not reference_rows:
            meaning += " " + tr("No reference data for this metal group.", "이 금속 그룹의 참조 자료 없음.")
        return pn.pane.HTML(
            f'<p class="sers-muted-note" {attributes} data-quantity="'
            + ("Q1", "Q2", "Q3", "Q4", "side-by-side")[index]
            + '" data-metal="' + escape(metal, quote=True) + f'" data-reference-rows="{reference_rows}"><b>'
            + escape(scope) + "</b> · " + escape(meaning) + "</p>",
            stylesheets=self._css, sizing_mode="stretch_width",
        )

    def run_layout(self) -> pn.Column:
        """Per-cohort model decisions, the new output folder, run and cancel."""
        return self._run_layout

    def results_layout(self) -> pn.Column:
        """The published or loaded comparison: states, windows, figures, references."""
        return self._results_layout

    def layout(self) -> pn.Column:
        """Loader, run and results together, for the single-dataset compare tab."""
        return self._layout
