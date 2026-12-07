"""Human-facing display helpers for the browser surface.

These shorten what a table shows; they never replace an identity.  Every row
that uses them keeps its full source path in its own details cell.
"""

from __future__ import annotations

from html import escape
import math
from pathlib import Path
import re
from typing import Any, Iterable, Sequence

from sers_core.ui_text import is_korean, tr

#: On-screen names of the background methods; the stored code stays as it is.
_BASELINE_LABELS = {
    "arpls": "arPLS",
    "arpls_stable": "arPLS (stable)",
    "iarpls": "iarPLS",
    "endpoint": "Endpoint",
}


def baseline_label(method: object) -> str:
    """The analyst-facing name of a background method code such as ``arpls``."""
    return _BASELINE_LABELS.get(str(method), str(method))


_POTENTIAL_NUMBER = re.compile(r"[+-]?\d+(?:[._]\d+)?")


def potential_sort_value(value: object) -> float:
    """A number to order rows by applied potential; missing or OCV values go last.

    Accepts a number or a label such as ``"-0.20V"`` or ``"+0_40V"``. Ordering only:
    the value shown and the value stored stay as they are.
    """
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        number = float(value)
        return number if math.isfinite(number) else math.inf
    match = _POTENTIAL_NUMBER.search(str(value or ""))
    return float(match.group(0).replace("_", ".")) if match else math.inf


#: A shared prefix shorter than this is not worth hiding.
_MIN_HIDDEN_PREFIX = 8


def short_record_names(filepaths: Iterable[str]) -> dict[str, str]:
    """Map each path to its file name with the prefix every name shares removed.

    Acquisition files usually differ only in their last words (the potential),
    so a long shared instrument prefix is replaced by ``…``.  The cut is made at
    a space, so a token such as ``-0_10V`` is never split.  Distinct names stay
    distinct, and a single name or a short shared prefix is shown in full.
    """
    paths = list(dict.fromkeys(str(path) for path in filepaths))
    names = {path: Path(path).name for path in paths}
    distinct = sorted(set(names.values()))
    if len(distinct) < 2:
        return names
    prefix = distinct[0]
    for name in distinct[1:]:
        while not name.startswith(prefix):
            prefix = prefix[:-1]
    cut = prefix.rfind(" ") + 1
    if cut < _MIN_HIDDEN_PREFIX or any(not name[cut:] for name in distinct):
        return names
    return {path: "…" + name[cut:] for path, name in names.items()}


# -- workflow status --------------------------------------------------------

#: The workflow publishes its status in English, which is the default page
#: language. With the Korean interface the wording is translated here; an
#: unknown message is shown unchanged, so a new status is never hidden by a
#: missing translation.
_STATUS_KO = {
    "Configure a source and discover candidates.":
        "자료 경로를 정하고 설정 적용 · 자료 불러오기를 누르세요.",
    "Source configured; discover candidates next.":
        "자료 설정을 적용했습니다. 다음은 후보 탐색입니다.",
    "Selected native background view prepared.":
        "선택한 코호트의 배경 보정 결과를 준비했습니다.",
    "Selected cohort's automatic search range confirmed.":
        "선택한 코호트의 자동 탐색 범위를 확정했습니다.",
    "Regions selected; fit the candidate models next.":
        "피팅 영역을 지정했습니다. 다음은 4단계 모델 피팅 평가입니다.",
    "Overlapping regions merged; assess models next.":
        "겹친 영역을 하나로 묶었습니다. 다음은 모델 피팅 평가입니다.",
    "Assessment complete; confirm a fitted model for each region.":
        "모델 평가를 마쳤습니다. 영역마다 모델을 확정하세요.",
    "No finite fit was found; select the region again.":
        "유한한 피팅 해가 없습니다. 영역을 다시 지정하세요.",
    "Select one or more peak candidates before assessing models.":
        "모델을 평가하기 전에 피크 후보를 하나 이상 선택하세요.",
    "No model has a finite AICc to recommend; review the fitted models directly.":
        "유한한 AICc 권장 모델이 없습니다. 피팅된 모델을 직접 확인하세요.",
    "Model decision saved.": "모델 선택을 저장했습니다.",
    "Recommended model decisions saved.": "권장 모델을 모두 확정했습니다.",
    "Final analysis complete; results and publication figures are ready.":
        "최종 분석을 마쳤습니다. 결과를 검토하고 결과 검토 근거를 준비하세요.",
    "Stored A result references prepared for review.":
        "결과 검토 근거를 준비했습니다. 확인한 뒤 검토를 승인하세요.",
    "Current A result review acknowledged.":
        "결과 검토를 승인했습니다.",
    "Reviewed A figure and data prepared.":
        "그림과 CSV를 준비했습니다. 확인한 뒤 새 저장 폴더를 최종 승인하세요.",
    "Reviewed A figure approval cleared.":
        "입력이 바뀌어 그림 최종 승인을 해제했습니다.",
    "Reviewed A figure, data and destination approved.":
        "그림·CSV·저장 폴더를 승인했습니다. 패키지를 저장하세요.",
    "C native review prepared from the confirmed A raw cohort; confirm component roles.":
        "확인된 A 원자료로 결합 피팅 검토를 준비했습니다. 성분 역할을 확인하세요.",
    "Potential-response source configured; review candidates next.":
        "전위 응답 자료 설정을 적용했습니다. 다음은 후보 검토입니다.",
    "Reviewed potential-response settings applied; approval is required.":
        "역할·설정을 적용했습니다. 실행 전에 승인이 필요합니다.",
    "Current potential-response inputs approved.":
        "현재 결합 피팅 입력을 승인했습니다.",
    "Stored potential-response result references prepared for review.":
        "결합 피팅 결과 검토 근거를 준비했습니다.",
    "Current potential-response result review acknowledged.":
        "결합 피팅 결과 검토를 승인했습니다.",
    "Reviewed potential-response figure and data prepared.":
        "결합 피팅 그림과 CSV를 준비했습니다.",
    "Reviewed potential-response figure approval cleared.":
        "입력이 바뀌어 결합 피팅 그림 승인을 해제했습니다.",
    "Cancellation requested; waiting for the current operation to stop.":
        "취소를 요청했습니다. 현재 계산이 멈출 때까지 기다리는 중입니다.",
    "Operation cancelled; previous valid state retained.":
        "계산을 취소했습니다. 이전의 유효한 상태를 유지합니다.",
    "Potential-response settings changed while busy; resubmit after cancellation.":
        "계산 중에 설정이 바뀌었습니다. 취소가 끝난 뒤 다시 제출하세요.",
    "Workflow closed.": "세션을 닫았습니다.",
    "Workflow reset. Configure a source to begin again.":
        "초기화했습니다. 자료 경로를 정하고 다시 시작하세요.",
}

_STATUS_PATTERNS = (
    (r"Loaded admission ledger for (\d+) native files\.",
     "파일 {0}개를 확인했습니다. 목록을 검토하고 코호트를 적용하세요."),
    (r"Selected (\d+) native spectra from one cohort\.",
     "코호트 하나에서 스펙트럼 {0}개를 선택했습니다."),
    (r"Discovered candidates in (\d+) native spectra\.",
     "스펙트럼 {0}개에서 후보를 찾았습니다. 후보를 골라 피팅 영역을 지정하세요."),
    (r"Loaded (\d+) potential-response native spectra; select an experiment\.",
     "전위 응답 스펙트럼 {0}개를 불러왔습니다. 실험을 고르세요."),
    (r"Selected (\d+) potential-response spectra\.",
     "전위 응답 스펙트럼 {0}개를 선택했습니다."),
    (r"Reviewed A package saved: (.+)", "검토한 결과 패키지를 저장했습니다: {0}"),
    (r"Publication package saved: (.+)", "출판 패키지를 저장했습니다: {0}"),
    (r"Resolved report saved: (.+)", "분석 결과를 저장했습니다: {0}"),
    (r"Potential-response report saved: (.+)", "전위 응답 보고서를 저장했습니다: {0}"),
    (r"Frozen CPA batch export saved: (.+)", "CPA 일괄 결과를 저장했습니다: {0}"),
    (r"Potential-response run (.+); observed profile remains uncalibrated\.",
     "결합 피팅 실행 {0}. 관측 프로파일은 보정되지 않은 값입니다."),
    (r"Potential-response review run (.+); immutable references ready\.",
     "검토용 결합 피팅 실행 {0}. 검토 근거가 준비되었습니다."),
    (r"(.+) complete\.", "{0} 완료."),
)

#: Progress stages some exporters report by machine name.
_STAGE_EN = {
    "load": "Loading spectra",
    "prepare": "Preparing spectra",
    "background": "Background correction",
    "discover": "Candidate discovery",
    "discover_challengers": "Baseline comparison",
    "assess": "Model assessment",
    "final_fit": "Final fitting",
    "finalize": "Summarizing results",
    "comparison_capture": "Preparing comparison results",
    "comparison_save": "Saving comparison",
    "comparison_validate": "Verifying saved comparison",
    "publication_admission": "Publication admission",
    "publication_cohort": "Publication cohort",
    "publication_original_fit": "Publication original fit",
    "publication_archive_fit": "Publication archive fit",
    "publication_benchmark_fit": "Publication benchmark fit",
}

_STAGE_KO = {
    "load": "스펙트럼 읽기",
    "prepare": "스펙트럼 준비",
    "background": "배경 보정",
    "discover": "후보 탐색",
    "discover_challengers": "배경 방법 비교",
    "assess": "모델 평가",
    "final_fit": "최종 피팅",
    "finalize": "결과 정리",
    "comparison_capture": "비교 결과 준비",
    "comparison_save": "비교 저장",
    "comparison_validate": "저장된 비교 검증",
    "publication_admission": "출판 자료 확인",
    "publication_cohort": "출판 코호트",
    "publication_original_fit": "출판 원자료 피팅",
    "publication_archive_fit": "출판 보관 피팅",
    "publication_benchmark_fit": "출판 기준 피팅",
}


def format_status_text(status: str) -> str:
    """The workflow status in the page's language; unknown text passes through."""
    import re

    text = str(status or "")
    stages = _STAGE_KO if is_korean() else _STAGE_EN
    progress = re.fullmatch(r"([a-z_]+): (\d+)/(\d+)", text)
    if progress:
        stage, current, total = progress.groups()
        completed, count = int(current), int(total)
        label = stages.get(stage, stage)
        if count > 0 and completed <= count:
            # Integer division never reports 100% before the last unit finishes.
            return f"{label}: {completed * 100 // count}% ({completed}/{count})"
        if count == 0 and completed == 0:
            return f"{label}: " + tr("Preparing…", "준비 중…")
    if not is_korean():
        return text
    if text in _STATUS_KO:
        return _STATUS_KO[text]
    for pattern, template in _STATUS_PATTERNS:
        match = re.fullmatch(pattern, text, flags=re.S)
        if match:
            return template.format(*match.groups())
    return text


def comparison_progress_lines(snapshot: Any, request: Any) -> list[str]:
    """Read only published progress; older live engines may not expose it yet."""
    if not snapshot.busy:
        return []
    if getattr(snapshot, "cancel_requested", False):
        return [tr("Cancelling…", "취소 처리 중…")]
    if not hasattr(snapshot, "progress"):
        return [tr(
            "Fitting continues; this server cannot report progress. "
            "Start the next analysis in a newly launched server to see percentages.",
            "피팅 중 · 현재 서버는 진행률을 제공하지 않습니다. "
            "다음 분석은 새로 실행한 서버에서 시작하면 완료율을 볼 수 있습니다.",
        )]
    if not snapshot.progress:
        return [tr("Preparing comparison fitting…", "비교 피팅 준비 중…")]
    labels = {} if request is None else {
        entry.cohort_id: f"{entry.date} · {entry.metal_folder_label or 'Unknown'} · {entry.molecule}"
        for entry in request.cohorts
    }
    if request is not None:
        labels.update({
            entry.reference_id: f"{entry.date} · {entry.metal_folder_label or 'Unknown'} · {entry.molecule}"
            for entry in request.references
        })
    rows = snapshot.progress
    global_rows = [row for row in rows if not row.item_id]
    return [
        (f"{labels.get(row.item_id, row.item_id)} · " if row.item_id else "")
        + format_status_text(f"{row.stage}: {row.completed}/{row.total}")
        for row in (global_rows or rows)
    ]


#: Refusals the core raises in English when a draft cannot become a reviewed
#: plan; the comparison run shows them as its disabled reason. An unknown
#: message is shown unchanged.
_REFUSAL_KO = {
    "Draft lifecycle is not eligible for promotion.":
        "초안이 아직 확정할 수 있는 단계가 아닙니다. 먼저 모델을 평가하세요.",
    "Promotion requires selected regions.":
        "확정하려면 피팅 영역이 있어야 합니다.",
    "Promotion requires exactly one final decision per selected region.":
        "확정하려면 피팅 영역마다 최종 모델 결정이 하나씩 있어야 합니다.",
}

_REFUSAL_EN = {
    "Draft lifecycle is not eligible for promotion.":
        "Models are not assessed and decided yet. Assess models and decide one per region first.",
    "Promotion requires selected regions.":
        "Choose at least one fitting region first.",
    "Promotion requires exactly one final decision per selected region.":
        "Decide one model for every fitting region first.",
}


def format_refusal_text(message: str) -> str:
    """A core refusal in the page's language; unknown text passes through."""
    text = str(message or "")
    translations = _REFUSAL_KO if is_korean() else _REFUSAL_EN
    return translations.get(text, text)


# -- model and region names -------------------------------------------------

_FAMILY_LABELS = {
    "pseudo_voigt": "pseudo-Voigt",
    "asymmetric_pseudo_voigt": "asymmetric pseudo-Voigt",
    "generalized_gaussian": "Generalized Gaussian (super-Gaussian)",
    "uniform_lorentzian": "Uniform distribution–Lorentzian convolution",
}


def model_label(family: str, component_count: int) -> str:
    """The model as the assessment cards already name it."""
    name = _FAMILY_LABELS.get(family, family)
    noun = "component" if component_count == 1 else "components"
    return tr(f"{name} · {component_count} {noun}", f"{name} · {component_count}개 성분")


def region_names(region_ids: Iterable[str]) -> dict[str, str]:
    """``R1``, ``R2`` … in the given order, matching the candidate step."""
    ordered = list(dict.fromkeys(str(region_id) for region_id in region_ids))
    return {region_id: f"R{index}" for index, region_id in enumerate(ordered, 1)}


def spot_column_titles() -> dict[str, str]:
    """Headings for the SPOT tables, whose row keys ``spot_rows`` keeps fixed."""
    return {
        "원 스펙트럼 수": tr("Raw spectra", "원 스펙트럼 수"),
        "전위 수": tr("Potentials", "전위 수"),
    }


def progress_items(parts: Sequence[tuple[str, str, bool, str]]) -> list[dict[str, Any]]:
    """Done, Now or Waiting for ordered ``(number, name, done, note)`` parts.

    The first part that is not done is the current one. A note is appended to
    the state word, so the state never depends on colour alone.
    """
    current = next((index for index, part in enumerate(parts) if not part[2]), None)
    words = {"done": tr("Done", "완료"), "current": tr("Now", "지금"),
             "waiting": tr("Waiting", "대기")}
    items = []
    for index, (number, name, done, note) in enumerate(parts):
        status = "done" if done else "current" if index == current else "waiting"
        items.append({"number": number, "name": name, "status": status,
                      "state": words[status] + (f" · {note}" if note else "")})
    return items


def substeps_html(items: Sequence[dict[str, Any]], label: str) -> str:
    """An ordered strip of sub-steps; the current one carries ``aria-current``."""
    return (
        f'<ol class="sers-substeps" aria-label="{escape(label)}">'
        + "".join(
            f'<li class="sers-substep" data-status="{item["status"]}"'
            + (' aria-current="step"' if item["status"] == "current" else "") + ">"
            f'<span class="sers-substep__id">{escape(item["number"])}</span>'
            f'<span class="sers-substep__name">{escape(item["name"])}</span>'
            f'<span class="sers-substep__state">{escape(item["state"])}</span></li>'
            for item in items
        )
        + "</ol>"
    )
