"""Cohort and reference evidence, draft downloads and stored window audits."""

from __future__ import annotations

import hashlib
import io
from html import escape
from pathlib import Path
from typing import TYPE_CHECKING, Any

import panel as pn

from sers_core.multicohort_store import StoredComparison
from sers_core.multicohort_types import CohortEntry, ComparisonRequest, metal_group
from sers_core.ui_text import tr

from .. import theme
from .comparison_intake import display_label

if TYPE_CHECKING:
    from .comparison import ComparisonSection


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


def render_cohorts(
    self: ComparisonSection, entries: tuple[CohortEntry, ...],
    stored: StoredComparison | None, names: dict[str, str],
) -> None:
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
                             + tr("no applied potential", "인가 전위 없음"))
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


def render_windows(
    self: ComparisonSection, stored: StoredComparison | None, names: dict[str, str],
) -> None:
    self.window_note.object = self.window_summary.object = self.full_record.object = ""
    if stored:
        audit_rows = []
        audits_by_molecule: dict[tuple[str, str], list[Any]] = {}
        source_items = getattr(stored, "source_items", {})
        for item_id, audit in stored.comparison_windows.items():
            source = source_items.get(item_id, ("", ""))[0]
            # Only displayed IDs change. The full original audit below
            # remains bound to its source package, including its hashes.
            ids = {old: key for key, (package, old) in source_items.items() if package == source}
            audit = {**audit,
                     "contributors": tuple(ids.get(old, old) for old in audit["contributors"]),
                     "excluded_items": tuple({**item, "item_id": ids.get(item["item_id"], item["item_id"])}
                                             for item in audit["excluded_items"])}
            audits_by_molecule.setdefault((source, audit["molecule"]), []).append(audit)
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
        # Saved packages retain separate groups and original common windows.
        molecule_rows = []
        for (source, molecule), audits in audits_by_molecule.items():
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
                    f"{molecule} ({Path(source).name})" if source else molecule,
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
            )) + "</p>" + ("<p>" + escape(tr(
                "Common windows below belong to each original saved package; no new common window was calculated.",
                "아래 공통 창은 각 원래 저장본의 기록입니다. 저장본 사이의 공통 창을 새로 계산하지 않았습니다.",
            )) + "</p>" if source_items and stored.comparison_windows else "") + (
                '<div style="overflow-x:auto"><table><thead><tr>'
                + "".join("<th>" + escape(heading) + "</th>" for heading in (
                    tr("Molecule", "분자"), tr("Applied common window", "적용 공통 창"),
                    tr("Participating items", "참여 항목 수"), tr("Limitation", "제한 사항"),
                )) + "</tr></thead><tbody>" + "".join(molecule_rows) + "</tbody></table></div>"
                if molecule_rows else legacy
            ) + ("<p>" + escape(tr(
                    f"{conflicts} items have unequal stored windows for their molecule; "
                    "their C/A comparison is withheld.",
                    f"{conflicts}개 항목은 같은 분자의 저장 창이 서로 달라 C/A 비교를 보류합니다.",
                )) + "</p>" if conflicts else "")
        )
        self.full_record.object = (
            "<p>" + escape(tr("Original windows, source bindings and unavailable reasons",
                              "원래 창, 원본 연결, 사용 불가 이유")) + '</p><pre class="sers-evidence">'
            + escape(str(dict(stored.comparison_windows)) + "\n" + str(dict(stored.window_conflicts))
                     + ("\n" + str(dict(source_items)) if source_items else ""))
            + "</pre>"
        )
