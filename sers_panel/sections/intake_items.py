"""Admitted comparison items, stable labels, and common range controls."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from html import escape
from typing import Any

import panel as pn
import param

from sers_core.io import AdmissionResult
from sers_core.multicohort_types import CohortEntry, ReferenceEntry
from sers_core.spot_summary import summary_cohort_id
from sers_core.types import canonical_json_bytes
from sers_core.ui_text import tr


#: Settings the shared step-2 form submits through every cohort's own form.
#: ``auto_range`` comes last because a cohort's own form turns it off when a
#: bound is edited, and the submitted range mode must have the final say.
SHARED_SETTINGS = (
    "low", "high", "baseline", "endpoint_leveling",
    "assessment_fit_attempts", "assessment_fit_maxfev", "auto_range",
)


@dataclass(frozen=True)
class IntakeItem:
    entry: CohortEntry | ReferenceEntry
    folder_id: str

    @property
    def item_id(self) -> str:
        return self.entry.cohort_id if isinstance(self.entry, CohortEntry) else self.entry.reference_id


def comparison_items(
    admission: AdmissionResult, *, acknowledged: bool = False,
) -> tuple[IntakeItem, ...]:
    """Use admitted literal metadata and the same navigational cohort as step 1."""
    admission.require_complete(acknowledged=acknowledged)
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
        raise ValueError(tr("The folder contains no admitted ASC records.",
                            "폴더에 허용된 ASC 기록이 없습니다."))
    return tuple(items)


def display_label(entry: CohortEntry | ReferenceEntry) -> str:
    """A readable name for a comparison item, for display only.

    ``<date> · <metal> (unconfirmed) · <molecule> · <n> records · cohort|reference``.
    It is built from the entry's literal fields and never parsed from its id,
    so ids stay the stable keys and saved stores with an older id format
    (``20250911|BN EG|Au|NO_SERIES_FOLDER``) render the same way.
    """
    label = entry.metal_folder_label
    metal = (tr("no metal folder", "금속 폴더 없음") if label is None
             else tr(f"{label} (unconfirmed)", f"{label} (미확인)"))
    count = len(entry.member_paths)
    records = tr(f"{count} record" + ("" if count == 1 else "s"), f"기록 {count}개")
    kind = (tr("reference", "참조") if isinstance(entry, ReferenceEntry)
            else tr("cohort", "코호트"))
    return " · ".join((entry.date, metal, entry.molecule, records, kind))


def _error_html(message: str) -> str:
    """The console's alert style, as the comparison notice renders it."""
    return '<div class="sers-error" role="alert">' + escape(message) + "</div>"


class MembershipSelection(param.Parameterized):
    """Step-1 item ids chosen for the comparison, in the order items were added.

    Each item's own checkbox writes here, and setting ``value`` ticks the boxes.
    """

    value = param.List(default=[], item_type=str)


def _busy_reason() -> str:
    return tr("An operation is running in this cohort.", "이 코호트에서 작업이 실행 중입니다.")


def _unsaved_reason() -> str:
    return tr("Unsaved results would be discarded; see this cohort's tab.",
              "저장하지 않은 결과가 폐기됩니다. 이 코호트 탭을 확인하세요.")


def _pending_reason() -> str:
    return tr("Apply the pending settings first.", "보류 중인 설정을 먼저 적용하세요.")


def _bounds_text(bounds: tuple[float, float]) -> str:
    low, high = bounds
    return f"{low:g}–{high:g}"


def _outcome_word(code: str) -> str:
    return {
        "applied": tr("Applied", "적용"), "started": tr("Started", "시작"),
        "copied": tr("Copied", "복사"), "accepted": tr("Accepted", "수락"),
        "skipped": tr("Skipped", "건너뜀"), "failed": tr("Failed", "실패"),
    }[code]


def search_bound_labels() -> tuple[str, str]:
    """The bounds' labels: they are the candidate search range, nothing wider."""
    return (tr("Candidate search start (cm⁻¹)", "후보 탐색 시작 (cm⁻¹)"),
            tr("Candidate search end (cm⁻¹)", "후보 탐색 끝 (cm⁻¹)"))


def range_mode(value: bool, css: list[str]) -> pn.widgets.RadioButtonGroup:
    """The explicit two-option range mode; its value is the ``auto_range`` sent on.

    Auto is ``True`` and Manual is ``False``, the same booleans the former
    checkbox submitted, so each mode reaches the engine unchanged.
    """
    return pn.widgets.RadioButtonGroup(
        label=tr("Range", "범위 설정"),
        options={tr("Auto", "자동"): True, tr("Manual", "직접 지정"): False},
        value=value, stylesheets=css,
    )


def range_mode_field(mode: pn.widgets.RadioButtonGroup, css: list[str]) -> pn.Column:
    """The range mode under a visible label; a button group shows no name."""
    return pn.Column(
        pn.pane.HTML('<p class="sers-muted-note"><strong>' + escape(tr(
            "Range (candidate search)", "범위 설정 (후보 탐색)",
        )) + "</strong></p>", sizing_mode="stretch_width", stylesheets=css),
        mode, sizing_mode="stretch_width", stylesheets=css,
    )


def area_heading(text: str, css: list[str], level: int = 4) -> pn.pane.HTML:
    return pn.pane.HTML(
        f'<h{level} class="sers-heading">' + escape(text) + f"</h{level}>",
        sizing_mode="stretch_width", stylesheets=css,
    )


def short_label(entry: CohortEntry | ReferenceEntry) -> str:
    """``<molecule> · <metal> · <date>``: the cohort selector's name, display only."""
    return " · ".join((entry.molecule, entry.metal_group, entry.date))
