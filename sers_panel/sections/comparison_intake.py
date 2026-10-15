"""Step-1 comparison membership and independent, existing cohort review views."""

from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
from html import escape
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Callable

import panel as pn

from sers_core.config import built_in_acquisition_profile, resolve_analysis_plan
from sers_core.io import AdmissionResult, InputAdmissionError
from sers_core.multicohort_types import CohortEntry, ComparisonRequest, ReferenceEntry
from sers_core.scenarios import analysis_plan_to_dict
from sers_core.spot_summary import summary_cohort_id
from sers_core.types import canonical_json_bytes
from sers_core.ui_text import tr

from .. import theme
from ..comparison_state import ComparisonState
from ..state import SessionState
from .candidates import CandidateSection
from .models import ModelSection
from .source import SourceSection
from .summary import SummarySection


@dataclass(frozen=True)
class IntakeItem:
    entry: CohortEntry | ReferenceEntry
    folder_id: str

    @property
    def item_id(self) -> str:
        return self.entry.cohort_id if isinstance(self.entry, CohortEntry) else self.entry.reference_id


def comparison_items(admission: AdmissionResult) -> tuple[IntakeItem, ...]:
    """Use admitted literal metadata and the same navigational cohort as step 1."""
    admission.require_complete()
    grouped: dict[tuple[str, str, str, str | None], list[Any]] = {}
    for record in admission.records:
        metadata = record.metadata
        metal = metadata["metal_group_path"]
        key = (summary_cohort_id(record), metadata["sam_compound"],
               metadata["date_dir"], None if metal == "Unknown" else metal)
        grouped.setdefault(key, []).append(record)
    items = []
    for (folder, molecule, date, metal), records in sorted(grouped.items()):
        members = tuple(sorted(record.filepath for record in records))
        identity = hashlib.sha256(canonical_json_bytes(
            [folder, molecule, date, metal]
        )).hexdigest()[:16]
        applied = any(record.metadata["is_voltage_applied"] for record in records)
        item_id = f"{date}|{metal or 'Unknown'}|{molecule}|{identity}"
        if applied:
            entry = CohortEntry(item_id, molecule, metal, date, folder, members, "automatic")
        else:
            kinds = {record.filepath: record.metadata["voltage_kind"] for record in records}
            entry = ReferenceEntry(
                item_id, molecule, metal, date, folder, members,
                tuple(kinds[path] for path in members),
            )
        items.append(IntakeItem(entry, folder))
    if not items:
        raise ValueError("The folder contains no admitted ASC records.")
    return tuple(items)


class CohortReview:
    """One independently published cohort, with the existing step-2/3/4 controls."""

    def __init__(self, item: IntakeItem, changed: Callable[[], None]) -> None:
        self.item = item
        self.state = SessionState()
        self.source = SourceSection(
            self.state, cohort_id=item.folder_id, member_paths=item.entry.member_paths,
        )
        self.summary = SummarySection(self.state)
        self.candidates = CandidateSection(self.state)
        self.models = ModelSection(self.state)
        self.state.subscribe(changed)
        self.statuses = [pn.pane.HTML(sizing_mode="stretch_width") for _ in range(3)]
        self.cancels = [
            pn.widgets.Button(label=tr("Cancel cohort operation", "코호트 작업 취소"))
            for _ in range(3)
        ]
        for button in self.cancels:
            button.on_click(lambda _event: self.state.workflow.cancel())
        self.state.subscribe(self.render)
        widgets = self.source.form.widgets
        widgets["source"].value = item.entry.source_dir
        widgets["source_mode"].value = "text"
        css = [theme.component_css()]
        self.background = pn.Column(
            pn.pane.Str(item.entry.source_dir),
            self.statuses[0], self.cancels[0],
            pn.Row(widgets["low"], widgets["high"], widgets["baseline"]),
            widgets["auto_range"], widgets["endpoint_leveling"],
            widgets["assessment_fit_attempts"], widgets["assessment_fit_maxfev"],
            self.source.form.submit_button, self.source.load_discard_notice,
            self.source.intake_state, self.source.range_reason,
            self.source.range_proposal, self.source.range_confirm_button,
            self.source.range_discard_notice, self.source.cohort_notice,
            self.summary.layout(), sizing_mode="stretch_width", stylesheets=css,
        )
        self.discovery = pn.Column(
            self.statuses[1], self.cancels[1],
            self.source.discovery_layout(), self.candidates.layout(),
            sizing_mode="stretch_width", stylesheets=css,
        )
        self.model_review = pn.Column(
            self.statuses[2], self.cancels[2], self.models.layout(),
            sizing_mode="stretch_width", stylesheets=css,
        )
        for key in ("baseline", "endpoint_leveling", "assessment_fit_attempts",
                    "assessment_fit_maxfev", "auto_range", "low", "high"):
            widgets[key].param.watch(lambda _event: changed(), "value")
        self.source.form.submit()
        self.state.start_polling()

    def render(self) -> None:
        error = self.state.notice or self.state.workflow.error
        text = (
            '<p role="alert">' + escape(error) + "</p>" if error else
            '<p role="status">' + escape(self.state.workflow.status) + "</p>"
        )
        for pane, button in zip(self.statuses, self.cancels):
            pane.object = text
            button.disabled = not self.state.busy

    def resolved_plan(self):
        if self.state.busy:
            raise ValueError(f"Finish the running review: {self.item.item_id}")
        workflow = self.state.workflow
        if self.state.notice or workflow.error:
            raise ValueError(self.state.notice or workflow.error)
        if set(record.filepath for record in workflow.records) != set(self.item.entry.member_paths):
            raise ValueError(f"Apply the confirmed membership: {self.item.item_id}")
        if workflow.draft is None:
            raise ValueError(f"Review candidates and models: {self.item.item_id}")
        submitted = self.source.form.value
        if submitted is None or any(
            self.source.form.widgets[key].value != submitted[key]
            for key in ("baseline", "endpoint_leveling", "assessment_fit_attempts",
                        "assessment_fit_maxfev", "auto_range", "low", "high")
        ):
            raise ValueError(f"Apply the edited background settings: {self.item.item_id}")
        return resolve_analysis_plan(workflow.draft)

    def close(self) -> None:
        self.state.close()


class ComparisonIntake:
    """Build requests from explicitly confirmed membership and reviewed drafts."""

    def __init__(self, comparison: ComparisonState) -> None:
        self.comparison = comparison
        self.items: dict[str, IntakeItem] = {}
        self.folders: set[Path] = set()
        self.confirmed: tuple[str, ...] = ()
        self.reviews: dict[str, CohortReview] = {}
        self.loader = SessionState()
        self._loading: Path | None = None
        self._admission: AdmissionResult | None = None
        self._subscribers: list[Callable[[], None]] = []
        self._plans = TemporaryDirectory(prefix="sers-panel-comparison-")
        css = [theme.component_css()]
        self.mode = pn.widgets.RadioButtonGroup(
            label=tr("Analysis mode", "분석 모드"),
            options={tr("Single dataset", "단일 자료"): "single",
                     tr("Multiple datasets", "여러 자료"): "multiple"},
            value="single", stylesheets=css,
        )
        self.folder = pn.widgets.TextInput(
            label=tr("Dataset folder (server-local)", "자료 폴더 (서버 로컬)"),
            sizing_mode="stretch_width", stylesheets=css,
        )
        self.add_button = pn.widgets.Button(label=tr("Add folder", "폴더 추가"), stylesheets=css)
        self.add_button.on_click(self._add)
        self.selection = pn.widgets.CheckBoxGroup(
            label=tr("Selected cohorts and references", "비교할 코호트와 참조"),
            options={}, stylesheets=css,
        )
        self.selection.param.watch(lambda _event: self._notify(), "value")
        self.confirm_button = pn.widgets.Button(
            label=tr("Confirm comparison membership", "비교 구성 확정"),
            color="primary", stylesheets=css,
        )
        self.confirm_button.on_click(self._confirm)
        self.notice = pn.pane.HTML(stylesheets=css, sizing_mode="stretch_width")
        self.members = pn.pane.HTML(stylesheets=css, sizing_mode="stretch_width")
        self.background = pn.Tabs(sizing_mode="stretch_width", stylesheets=css)
        self.discovery = pn.Tabs(sizing_mode="stretch_width", stylesheets=css)
        self.models = pn.Tabs(sizing_mode="stretch_width", stylesheets=css)
        self._layout = pn.Column(
            self.folder, self.add_button, self.selection, self.confirm_button,
            self.notice, self.members,
            pn.pane.Str(tr(
                "Folder labels are unconfirmed metadata. References remain separate; "
                "no applied potential is assigned to OCV or non-EC records.",
                "폴더 표기는 미확인 메타데이터입니다. OCV·비전기화학 참조는 인가 전위 없이 별도로 유지합니다.",
            )), sizing_mode="stretch_width", stylesheets=css,
        )
        self.loader.subscribe(self._loaded)
        self.mode.param.watch(lambda _event: self._notify(), "value")
        self.comparison.subscribe(self._notify)
        self.render()

    @property
    def multiple(self) -> bool:
        return self.mode.value == "multiple"

    @property
    def membership_current(self) -> bool:
        return bool(self.confirmed) and set(self.selection.value) == set(self.confirmed)

    def subscribe(self, callback: Callable[[], None]) -> None:
        self._subscribers.append(callback)

    def _notify(self) -> None:
        self.render()
        for callback in self._subscribers:
            callback()

    def _add(self, _event: Any = None) -> None:
        try:
            if self.loader.busy or self.comparison.busy:
                raise ValueError("Finish the running operation before adding a folder.")
            if not self.folder.value.strip():
                raise ValueError("Choose a dataset folder.")
            folder = Path(self.folder.value.strip()).expanduser().resolve(strict=True)
            if not folder.is_dir():
                raise ValueError("Choose a folder containing ASC files.")
            if any(folder == old or folder.is_relative_to(old) or old.is_relative_to(folder)
                   for old in self.folders):
                raise ValueError("This folder overlaps an already added dataset.")
            self._loading = folder
            self.loader.execute(
                lambda: self._load_folder(folder), tr("Load dataset folder", "자료 폴더 불러오기"),
            )
            self.loader.start_polling()
        except (OSError, ValueError, RuntimeError) as exc:
            self.notice.object = '<p role="alert">' + escape(str(exc)) + "</p>"

    def _load_folder(self, folder: Path) -> None:
        self.loader.workflow.configure(str(folder), 2200.0, 2280.0)
        self.loader.workflow.load_native_records()

    def _loaded(self) -> None:
        admission = self.loader.workflow.native_admission
        if self.loader.busy or self._loading is None:
            self.render()
            return
        error = self.loader.notice or self.loader.workflow.error
        if error:
            self.notice.object = '<p role="alert">' + escape(error) + "</p>"
            self._loading = None
            return
        if admission is None or admission is self._admission:
            return
        self._admission = admission
        try:
            items = comparison_items(admission)
            old_members = {path for item in self.items.values() for path in item.entry.member_paths}
            if any(old_members.intersection(item.entry.member_paths) for item in items):
                raise ValueError("A discovered member is already in another dataset.")
            self.items.update((item.item_id, item) for item in items)
            self.folders.add(self._loading)
            self.selection.options = {
                f"{item.entry.date} | {item.entry.metal_group} (unconfirmed) | "
                f"{item.entry.molecule} | {len(item.entry.member_paths)} records | "
                f"{'cohort' if isinstance(item.entry, CohortEntry) else 'reference'} | "
                f"{item.folder_id}": item.item_id for item in self.items.values()
            }
            self.selection.value = [*self.selection.value, *(item.item_id for item in items)]
            self.notice.object = ""
        except (ValueError, TypeError, KeyError, InputAdmissionError) as exc:
            self.notice.object = '<p role="alert">' + escape(str(exc)) + "</p>"
        self._loading = None
        self._notify()

    def _confirm(self, _event: Any = None) -> None:
        try:
            selected = tuple(self.selection.value)
            if (self.loader.busy or self.comparison.busy
                    or any(review.state.busy for review in self.reviews.values())):
                raise ValueError("Finish the running operation before changing membership.")
            if not any(isinstance(self.items[key].entry, CohortEntry) for key in selected):
                raise ValueError("Select at least one applied-potential cohort.")
            for key in tuple(self.reviews):
                if key not in selected:
                    self.reviews.pop(key).close()
            self.confirmed = selected
            for key in selected:
                if isinstance(self.items[key].entry, CohortEntry) and key not in self.reviews:
                    self.reviews[key] = CohortReview(self.items[key], self._notify)
            for tabs, attribute in ((self.background, "background"), (self.discovery, "discovery")):
                tabs[:] = [
                    (self._label(key), getattr(self.reviews[key], attribute))
                    for key in selected if key in self.reviews
                ]
            self.models[:] = [
                (self._label(key), self.reviews[key].model_review)
                for key in selected if key in self.reviews
            ]
            self.notice.object = ""
            self._notify()
        except (ValueError, TypeError, KeyError, OSError) as exc:
            self.notice.object = '<p role="alert">' + escape(str(exc)) + "</p>"

    def _label(self, key: str) -> str:
        entry = self.items[key].entry
        return f"{entry.date} | {entry.metal_group} | {entry.molecule} | {Path(entry.source_dir).name}"

    def blocked_reason(self) -> str | None:
        if not self.membership_current:
            return tr("Confirm comparison membership in step 1.", "1단계에서 비교 구성을 확정하세요.")
        for key in self.confirmed:
            if key not in self.reviews:
                if isinstance(self.items[key].entry, CohortEntry):
                    return tr("Apply the selected cohort first.", "선택한 코호트를 먼저 적용하세요.")
                continue
            try:
                self.reviews[key].resolved_plan()
            except (ValueError, RuntimeError) as exc:
                return f"{self._label(key)}: {exc}"
        return None

    def build_request(self) -> ComparisonRequest:
        reason = self.blocked_reason()
        if reason:
            raise ValueError(reason)
        cohorts, references = [], []
        for key in self.confirmed:
            item = self.items[key]
            entry = item.entry
            if isinstance(entry, ReferenceEntry):
                references.append(entry)
                continue
            plan = self.reviews[key].resolved_plan()
            payload = canonical_json_bytes(analysis_plan_to_dict(plan))
            digest = hashlib.sha256(payload).hexdigest()
            path = Path(self._plans.name) / f"{digest}.json"
            if not path.exists():
                path.write_bytes(payload)
            cohorts.append(replace(
                entry, plan_source="decided_file", plan_path=str(path), plan_sha256=digest,
            ))
            records = {record.filepath: record for record in self.reviews[key].state.workflow.records}
            ref_paths = tuple(path for path in entry.member_paths
                              if not records[path].metadata["is_voltage_applied"])
            if ref_paths:
                references.append(ReferenceEntry(
                    key + "|references", entry.molecule, entry.metal_folder_label,
                    entry.date, entry.source_dir, ref_paths,
                    tuple(records[path].metadata["voltage_kind"] for path in ref_paths),
                    in_cohort_id=key,
                ))
        return ComparisonRequest(
            "panel-" + hashlib.sha256(canonical_json_bytes([
                entry.to_dict() for entry in cohorts
            ])).hexdigest()[:16],
            built_in_acquisition_profile().profile_id, tuple(cohorts), tuple(references),
            auto_policy="cli_auto_unambiguous", reviewed_per_cohort_profiles=True,
        )

    def render(self) -> None:
        self.add_button.disabled = self.loader.busy or self.comparison.busy
        self.confirm_button.disabled = self.loader.busy or self.comparison.busy
        self.selection.disabled = self.comparison.busy
        rows = []
        for key in self.selection.value:
            item = self.items[key]
            rows.append(
                "<details><summary>" + escape(self._label(key))
                + f" | {len(item.entry.member_paths)} records</summary><pre>"
                + escape("\n".join(item.entry.member_paths)) + "</pre></details>"
            )
        self.members.object = (
            '<p role="status">' + tr("Membership confirmed", "비교 구성 확정됨")
            + "</p>" if self.membership_current else
            "<p>" + tr("Membership not confirmed", "비교 구성 미확정") + "</p>"
        ) + "".join(rows)

    def layout(self) -> pn.Column:
        return self._layout

    def close(self) -> None:
        self.loader.close()
        for review in self.reviews.values():
            review.close()
        self._plans.cleanup()
