"""Dataset legend, overview figure cards, method notes and evidence limitations."""

from __future__ import annotations

import base64
from html import escape
from typing import TYPE_CHECKING, Any

import panel as pn

from sers_core.comparison_plotting import overview_styles
from sers_core.multicohort_store import StoredComparison
from sers_core.ui_text import tr

if TYPE_CHECKING:
    from .comparison import ComparisonSection


def update_dataset_key(
    self: ComparisonSection, stored: StoredComparison, chosen: set[str],
    order: tuple[str, ...], show_spots: bool,
) -> None:
    spot_label = tr("Show per-SPOT detail", "SPOT 상세 보기")
    self.show_spots.label = spot_label
    self.show_spots.name = spot_label
    self.spot_state.object = (
        f'<p role="status" data-overview-spots="{str(show_spots).lower()}">'
        + escape(tr(
            "SPOT detail shown; summary statistics and axis ranges are unchanged.",
            "SPOT 상세 표시 중; 요약 통계와 축 범위는 바뀌지 않습니다.",
        ) if show_spots else tr(
            "SPOT detail hidden; axes include the full eligible SPOT range. "
            "Show per-SPOT detail to inspect individual evidence.",
            "SPOT 상세 숨김; 축은 적격 SPOT의 전체 범위를 포함합니다. "
            "개별 근거를 보려면 SPOT 상세 보기를 선택하세요.",
        )) + "</p>"
    )
    styles = overview_styles(stored)
    glyphs = dict(zip(("o", "s", "^", "D", "v", "P", "X", "<", ">", "h", "p", "8"),
                      ("●", "■", "▲", "◆", "▼", "✚", "✖", "◀", "▶", "⬟", "⬠", "✦")))
    key_rows = []
    key_fields = (
        ("d", tr("Dataset", "자료")), ("marker", tr("Marker", "표식")),
        ("molecule", tr("Molecule", "분자")), ("metal", tr("Metal", "금속")),
        ("date", tr("Date", "날짜")), ("state", tr("State", "상태")),
    )
    indexed_entries = {entry.cohort_id: (index, entry) for index, entry in enumerate(stored.request.cohorts)}
    for cohort_id in order:
        index, entry = indexed_entries[cohort_id]
        style = styles[entry.cohort_id]
        hidden = entry.cohort_id not in chosen
        values = (
            f"D{index + 1}",
            f'<span aria-hidden="true" '
            'style="display:inline-block;width:12px;height:12px;background:var(--sers-ink)">'
            f'</span> <span style="color:var(--sers-ink)">{glyphs[style["marker"]]}</span>',
            escape(entry.molecule),
            escape((entry.metal_folder_label or tr("unknown", "알 수 없음")) + "†"),
            escape(entry.date), escape(tr("hidden", "숨김") if hidden else tr("shown", "표시")),
        )
        key_rows.append(
            '<tr role="row" data-overview-dataset="' + escape(entry.cohort_id, quote=True)
            + f'" aria-disabled="{str(hidden).lower()}"'
            + (' style="color:var(--sers-muted);background:var(--sers-surface-alt);"' if hidden else "") + ">"
            + "".join(
                f'<td role="cell" class="sers-key__{field}" headers="sers-key-{field}" '
                f'data-label="{escape(label, quote=True)}">{value}</td>'
                for (field, label), value in zip(key_fields, values)
            ) + "</tr>"
        )
    self.dataset_key.object = (
        '<div class="sers-key"><table role="table" data-overview-key="1">'
        '<thead role="rowgroup"><tr role="row">'
        + "".join(f'<th role="columnheader" scope="col" id="sers-key-{field}" '
                  f'class="sers-key__{field}">' + escape(label) + "</th>"
                  for field, label in key_fields)
        + '</tr></thead><tbody role="rowgroup">' + "".join(key_rows) + "</tbody></table></div><p>"
        + escape(tr("† Metal is an unconfirmed folder label.", "† 금속은 미확인 폴더 표기입니다."))
        + "</p>"
    )
    self.overview_notice.object = '<p data-overview-notice="1">' + escape(tr(
        "Descriptive only: independent datasets, each with its own electrode reference. "
        "Electrode-reference metadata is unconfirmed. No pooling, shared electrode reference, "
        "response calibration, calibrated Stark coefficient, or chemical assignment is implied. "
        "Relative values use each dataset/peak's own applied-0 mV mean, which is not an electrode "
        "reference or recalibration. OCV and non-electrochemical references are not applied 0 mV. "
        "Peak numbers identify components only within their dataset and Region. "
        "Voltage colours: fixed −1000 to +1000 mV, 50 mV steps (nearest step for colour only; "
        "outside range: grey). Potential axes share the full measured range of all compared datasets.",
        "기술적 비교 전용: 독립 자료마다 자체 전극 기준을 사용합니다. 통합, 공통 전극 기준, "
        "응답 보정, 보정된 Stark 계수 또는 화학적 귀속을 뜻하지 않습니다. 전극 기준 메타데이터는 "
        "미확인입니다. 상대값은 각 자료·피크의 인가 0V 평균을 빼서 0으로 맞추며, 이는 전극 "
        "기준이나 재보정이 아닙니다. OCV와 비전기화학 참조는 인가 0 mV가 아닙니다. "
        "Peak 번호는 자기 자료와 Region 안에서만 성분을 식별합니다. "
        "전압 색상: −1000~+1000 mV, 50 mV 간격 고정(색상만 가장 가까운 단계 적용, 범위 밖은 회색). "
        "전압축은 모든 비교 자료의 전체 측정 범위를 동일하게 사용합니다.",
    )) + "</p>"


def overview_cards(
    prepared: dict[str, Any], widths: dict[str, int | float], visible: tuple[str, ...],
) -> tuple[list[str], list[dict[str, Any]]]:
    cards = []
    rows = []
    for panel, title, definition in (
            ("position", tr("Position", "위치"), tr(
                "Stored fitted component centres of individual records vs applied potential; "
                "OCV is not applied 0 mV.",
                "개별 기록의 저장된 피팅 성분 중심 대 인가 전위; OCV는 인가 0 mV가 아닙니다.")),
            ("shift", tr("Relative position", "상대값"), tr(
                "Centre minus each dataset/peak's own applied-0 mV mean; mean ± "
                "between-SPOT sample SD conditional on that fixed scalar, without propagated "
                "baseline uncertainty.",
                "각 자료·피크의 인가 0V 평균을 빼서 0으로 맞춘 값; 고정 기준 조건부 "
                "평균 ± SPOT 간 표본 SD이며 기준 불확도는 전파하지 않습니다.")),
            ("spectrum", tr("Shape", "스펙트럼 모양"), tr(
                "Separate selected-Region facets on native grids, y = 0..1. Observed (solid) and fitted "
                "(dashed) curves share one min-max scale across all potentials per dataset and Region; observed SD "
                "uses the same scale and is retained in evidence without shading.",
                "선택한 Region별 원래 격자 패싯, y = 0..1. 자료·Region별 전체 전압의 관측(실선)·피팅(점선) "
                "곡선에 공통 최소-최대 정규화; 관측 SD는 같은 배율로 근거 데이터에 보존하며 음영은 표시하지 않습니다.")),
    ):
        lower_bound = widths[panel]
        png, panel_rows = prepared[panel]
        encoded = base64.b64encode(png).decode("ascii")
        image_html = (
            f'<img data-overview-width="{lower_bound}" src="data:image/png;base64,{encoded}" '
            f'alt="{escape(title, quote=True)}">')
        rows.extend(panel_rows)
        cards.append(
            f'<section class="sers-overview-card" data-overview-panel="{panel}"'
            + (' style="grid-column:1 / -1"' if panel == "shift" and len(visible) >= 2 else "")
            + "><h4>" + escape(title) + '</h4><p class="sers-muted-note" '
            + f'data-overview-definition="{panel}">' + escape(definition)
            + '</p><div class="sers-overview-images">' + image_html
            + "</div></section>"
        )
    return cards, rows


def overview_caption(
    self: ComparisonSection, stored: StoredComparison,
    visible: tuple[str, ...], references: tuple[str, ...],
) -> pn.pane.HTML:
    total, total_references = len(stored.request.cohorts), len(stored.request.references)
    reference_rows = sum(len(stored.references.get(item, ())) for item in references)
    return pn.pane.HTML(
        '<p class="sers-muted-note" data-overview-caption="1" '
        f'data-visible="{len(visible)}" data-total="{total}" '
        f'data-references="{len(references)}" data-reference-rows="{reference_rows}"><b>'
        + escape(tr(
            f"{len(visible)} of {total} datasets shown · {len(references)} of {total_references} "
            "references · all metal folder groups together (folder name, unconfirmed)",
            f"자료 {total}개 중 {len(visible)}개 표시 · 참조 {total_references}개 중 {len(references)}개 · "
            "모든 금속 폴더 그룹 함께 (폴더명, 미확인)",
        )) + "</b></p><details data-overview-methods=\"1\"><summary>"
        + escape(tr("Method notes", "방법 설명")) + "</summary><p>" + escape(tr(
            "Position: stored fitted component centres of individual records against applied "
            "potential. Relative position: subtract each dataset/peak's own applied-0 mV mean: "
            "average repeats within each SPOT, then average SPOT means equally. The displayed SD "
            "is descriptive between-SPOT spread conditional on that fixed baseline; baseline "
            "uncertainty is not propagated. OCV is not applied 0 mV. "
            "Shape: separate selected-Region native-grid facets at 0..1; observed and fitted curves "
            "share one min-max scale across all potentials per dataset and Region. Observed SD uses the same affine scale "
            "and is retained in evidence without shading. References have separate native Region facets. "
            "Missing curves and constant full-range intensity stay unavailable. The spectral baseline does not confirm "
            "electrode-reference metadata. Descriptive only: no pooling across "
            "datasets, no calibrated response, no chemical assignment.",
            "위치: 개별 기록의 저장된 피팅 성분 중심 대 인가 전위. 상대값: 각 자료·피크의 인가 0V "
            "평균을 뺍니다. SPOT 안의 반복 측정을 평균한 뒤 SPOT 평균들을 같은 "
            "가중치로 평균합니다. SD는 이 고정 기준 조건부 SPOT 간 기술적 퍼짐이며 기준 불확도는 "
            "전파하지 않습니다. OCV는 인가 0 mV가 아닙니다. 모양: 선택한 Region별 원래 격자 "
            "패싯과 0..1 축; 자료·Region별 전체 전압의 관측·피팅 곡선에 공통 최소-최대 정규화를 적용합니다. 관측 SD도 같은 "
            "변환으로 근거 데이터에 보존하며 음영은 표시하지 않습니다. 참조는 별도 원래 Region 패싯에 표시합니다. "
            "누락 곡선과 전체 범위의 세기가 일정한 경우는 사용 불가입니다. 스펙트럼 기준은 전극 기준 메타데이터 확인이 아닙니다. 기술적 비교 "
            "전용: 자료 간 통합 없음, 보정된 응답 없음, 화학적 귀속 없음.",
        )) + "</p></details>", stylesheets=self._css, sizing_mode="stretch_width",
    )


def overview_reasons(rows: list[dict[str, Any]], names: dict[str, str]) -> str:
    withheld = list(dict.fromkeys(
        (str(row["cohort"]), str(row["panel"]), str(row.get("SPOT") or ""), str(row["reason"]))
        for row in rows if row["kind"] == "unavailable"
    ))
    if withheld:
        reasons = (
            '<details class="sers-figure-fold" data-overview-reasons="' + str(len(withheld))
            + '" open><summary>' + escape(tr(
                f"{len(withheld)} withheld items · exact stored reasons",
                f"보류 항목 {len(withheld)}개 · 저장된 정확한 이유",
            )) + "</summary><ul>" + "".join(
                '<li data-cohort-id="' + escape(cohort, quote=True) + '" data-panel="'
                + escape(panel, quote=True) + '" data-reason="' + escape(reason, quote=True) + '">'
                + escape(" · ".join(filter(None, (names.get(cohort, cohort), panel, spot, reason))))
                + "</li>" for cohort, panel, spot, reason in withheld
            ) + "</ul></details>"
        )
    else:
        reasons = '<p class="sers-muted-note" data-overview-reasons="0">' + escape(tr(
            "Nothing withheld from the selected evidence. References appear on the spectrum panel only.",
            "선택한 증거에서 보류 항목 없음. 참조는 스펙트럼 패널에만 표시됩니다.",
        )) + "</p>"
    warnings = list(dict.fromkeys((str(row["cohort"]), str(row["reason"]))
                                 for row in rows if row["kind"] == "warning"))
    if warnings:
        reasons += ('<details class="sers-figure-fold" data-overview-warnings="'
                    + str(len(warnings)) + '" open><summary>' + escape(tr(
                        "WARN · Stored values shown with fit warnings",
                        "WARN · 피팅 경고와 함께 저장값 표시")) + "</summary><ul>"
                    + "".join("<li>" + escape(f"{names.get(cohort, cohort)}: {reason}") + "</li>"
                              for cohort, reason in warnings) + "</ul></details>")
    return reasons
