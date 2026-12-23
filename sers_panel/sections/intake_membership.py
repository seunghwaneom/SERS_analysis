"""Confirmed membership, SPOT selection, and binding of resolved comparison plans."""
from __future__ import annotations

import hashlib
from dataclasses import replace
from html import escape
from pathlib import Path
from typing import Any, TYPE_CHECKING

import panel as pn

from sers_core.config import built_in_acquisition_profile
from sers_core.multicohort_types import CohortEntry, ComparisonRequest, ReferenceEntry
from sers_core.types import ResolvedAnalysisPlan, canonical_json_bytes
from sers_core.ui_text import tr

from .. import theme
from ..display import format_refusal_text
from ..spot_selection import SpotSelection
from ..widgets import AccessibleCheckbox
from .intake_items import IntakeItem, display_label, short_label
from .intake_review import CohortReview

if TYPE_CHECKING:
    from .comparison_intake import ComparisonIntake


def add_rows(self: ComparisonIntake, items: tuple[IntakeItem, ...]) -> None:
    """One readable row per new item: its checkbox, then its folder and id on demand."""
    css = [theme.component_css()]
    for item in items:
        box = AccessibleCheckbox(label=display_label(item.entry), value=True, stylesheets=css)
        box.param.watch(self._on_check, "value")
        self.item_checks[item.item_id] = box
        spots = SpotSelection()
        paths = set(item.entry.member_paths)
        spots.set_records(tuple(
            record for record in self.admissions[item.item_id].records
            if record.filepath in paths
        ))
        spots.subscribe(self._on_spots)
        self.spot_selections[item.item_id] = spots
        details = (
            f'<details class="sers-muted-note" data-item-id="{escape(item.item_id)}">'
            "<summary>" + escape(tr("Folder and ID", "폴더와 ID")) + "</summary>"
            "<div>" + escape(tr("Folder: ", "폴더: ")) + "<code>"
            + escape(item.entry.source_dir) + "</code></div>"
            "<div>ID: <code>" + escape(item.item_id) + "</code></div></details>"
        )
        rows = (self.reference_rows if isinstance(item.entry, ReferenceEntry)
                else self.cohort_rows)
        self.reference_heading.visible |= rows is self.reference_rows
        rows.append(pn.Column(
            box, spots.layout,
            pn.pane.HTML(details, sizing_mode="stretch_width", stylesheets=css),
            sizing_mode="stretch_width", stylesheets=css,
        ))


def on_check(self: ComparisonIntake, _event: Any) -> None:
    if not self._syncing:
        self.selection.value = [key for key, box in self.item_checks.items() if box.value]


def on_selection(self: ComparisonIntake, _event: Any) -> None:
    for review in self.reviews.values():
        review.state.clear_discard()
    self._syncing = True
    try:
        for key, box in self.item_checks.items():
            box.value = key in self.selection.value
    finally:
        self._syncing = False
    self._notify()


def on_spots(self: ComparisonIntake) -> None:
    for review in self.reviews.values():
        review.state.clear_discard()
    self._notify()


def selected_item(self: ComparisonIntake, key: str) -> IntakeItem:
    item = self.items[key]
    if key not in self.spot_selections:
        return item
    selected = set(self.spot_selections[key].value)
    members = tuple(path for path in item.entry.member_paths if path in selected)
    if not members:
        raise ValueError(tr(
            f"Select at least one SPOT in {display_label(item.entry)}.",
            f"{display_label(item.entry)}에서 SPOT을 하나 이상 선택하세요.",
        ))
    changes: dict[str, Any] = {"member_paths": members}
    if isinstance(item.entry, ReferenceEntry):
        changes["voltage_kinds"] = tuple(
            kind for path, kind in zip(item.entry.member_paths, item.entry.voltage_kinds)
            if path in selected
        )
    return replace(item, entry=replace(item.entry, **changes))


def confirm(self: ComparisonIntake, _event: Any = None) -> None:
    try:
        selected = tuple(self.selection.value)
        if (self.loader.busy or self.comparison.busy
                or any(review.state.busy for review in self.reviews.values())):
            raise ValueError(tr(
                "Finish the running operation before changing membership.",
                "실행 중인 작업이 끝난 뒤 구성을 변경하세요.",
            ))
        if not any(isinstance(self.items[key].entry, CohortEntry) for key in selected):
            raise ValueError(tr(
                "Select at least one applied-potential cohort.",
                "인가 전위가 있는 코호트를 하나 이상 선택하세요.",
            ))
        items = {key: self._selected_item(key) for key in selected}
        retiring = [
            (key, review) for key, review in self.reviews.items()
            if key not in items or review.item != items[key]
        ]
        confirmation = ("comparison_membership", tuple(
            (key, item.entry.member_paths) for key, item in items.items()
        ))
        warnings = []
        for key, review in retiring:
            if not review.state.confirm_discard(confirmation, self.notice):
                warnings.append(f"{self._label(key)}: {review.state.unsaved_result_warning()}")
        if warnings:
            raise ValueError("\n".join(warnings))
        replacements = {
            key: CohortReview(
                item, self._notify,
                acknowledged_exclusions=tuple(
                    (entry.filepath, entry.reason or "") for entry in self.admissions[key].skipped
                ) if key in self.admissions else (),
            ) for key, item in items.items()
            if isinstance(item.entry, CohortEntry)
            and (key not in self.reviews or self.reviews[key].item != item)
        }
        for key in tuple(self.reviews):
            if key not in items or self.reviews[key].item != items[key]:
                self.reviews.pop(key).close()
        self.confirmed = selected
        self._plan_digest_cache.clear()
        self._confirmed_items = items
        self.reviews.update(replacements)
        self._tab_keys = tuple(key for key in selected if key in self.reviews)
        for tabs, attribute in ((self.background_tabs, "background"),
                                (self.discovery_tabs, "discovery"),
                                (self.model_tabs, "model_review")):
            tabs[:] = [
                (self._label(key), getattr(self.reviews[key], attribute))
                for key in self._tab_keys
            ]
            # A shorter list keeps the open tab inside it, where the bar points.
            tabs.active = min(tabs.active, max(len(self._tab_keys) - 1, 0))
        self._errors = []
        self._show_errors()
        self._notify()
    except (ValueError, TypeError, KeyError, OSError) as exc:
        self._errors = [str(exc)]
        self._show_errors()


def label(self: ComparisonIntake, key: str) -> str:
    # One cohort name across steps 3-5: the selector's short label, with the
    # folder added only when two items would otherwise read the same.
    entry = self.items[key].entry
    label = short_label(entry)
    if any(other != key and short_label(item.entry) == label
           for other, item in self.items.items()):
        label += f" · {Path(entry.source_dir).name}"
    return label


def blocked_reason(self: ComparisonIntake) -> str | None:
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
            return f"{self._label(key)}: {format_refusal_text(str(exc))}"
    return None


def build_request(self: ComparisonIntake) -> ComparisonRequest:
    from .comparison_intake import analysis_plan_to_dict

    reason = self.blocked_reason()
    if reason:
        raise ValueError(reason)
    cohorts, references = [], []
    for key in self.confirmed:
        item = self._confirmed_items.get(key, self.items[key])
        entry = item.entry
        if isinstance(entry, ReferenceEntry):
            references.append(entry)
            continue
        self.reviews[key].models.apply_pending_peak_names()
        plan = self.reviews[key].resolved_plan()
        payload = canonical_json_bytes(analysis_plan_to_dict(plan))
        digest = hashlib.sha256(payload).hexdigest()
        self._plan_digest_cache[key] = (plan, digest)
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


def confirmed_membership(self: ComparisonIntake) -> dict[str, IntakeItem]:
    """Snapshot the submitted cohorts and references, including selected SPOTs."""
    return self._confirmed_items.copy()


def plan_digests(self: ComparisonIntake) -> dict[str, str | None]:
    """Each confirmed cohort's current reviewed-plan identity.

    The SHA-256 of the canonical resolved plan, the identity ``build_request``
    binds; ``None`` while a cohort has no review or its plan does not resolve.
    """
    from .comparison_intake import analysis_plan_to_dict

    digests: dict[str, str | None] = {}
    current_cache: dict[str, tuple[ResolvedAnalysisPlan, str]] = {}
    for key in self.confirmed:
        if not isinstance(self.items[key].entry, CohortEntry):
            continue
        review = self.reviews.get(key)
        try:
            plan = None if review is None else review.resolved_plan()
        except (ValueError, RuntimeError):
            plan = None
        if plan is None:
            digests[key] = None
            continue
        cached = self._plan_digest_cache.get(key)
        if cached is None or cached[0] is not plan:
            cached = (plan, hashlib.sha256(
                canonical_json_bytes(analysis_plan_to_dict(plan))
            ).hexdigest())
        current_cache[key] = cached
        digests[key] = cached[1]
    # Keep only the latest resolvable plan for each confirmed cohort; no
    # serialized payloads or previous plan generations remain in memory.
    self._plan_digest_cache = current_cache
    return digests
