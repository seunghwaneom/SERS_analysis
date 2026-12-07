"""English and Korean labels and explanations for staged fitting warnings.

Historical rejection codes retain their names for archived artifacts, but in
v2 none of these warnings excludes a finite fit. The numerical rule lives in
fitters; this module only describes its published codes.

Every entry keeps both wordings side by side (``*_en`` and ``*_ko``).  The
``label``, ``explanation`` and ``suggested_action`` properties and
:func:`category_label` return the active interface language
(:mod:`sers_core.ui_text`) at call time; the ``*_ko`` fields and
:data:`CATEGORY_LABEL_KO` stay unchanged for callers that read Korean directly.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal, Mapping

from .ui_text import tr

RejectionCategory = Literal[
    "numerical",
    "quality",
    "downstream",
    "structural",
    "data",
    "residual",
    "unknown",
]


@dataclass(frozen=True, slots=True)
class RejectionInfo:
    code: str
    label_ko: str
    label_en: str
    explanation_ko: str
    category: RejectionCategory
    suggested_action_ko: str
    explanation_en: str
    suggested_action_en: str

    @property
    def label(self) -> str:
        """The label in the active interface language."""
        return tr(self.label_en, self.label_ko)

    @property
    def explanation(self) -> str:
        """The explanation in the active interface language."""
        return tr(self.explanation_en, self.explanation_ko)

    @property
    def suggested_action(self) -> str:
        """The suggested action in the active interface language."""
        return tr(self.suggested_action_en, self.suggested_action_ko)


_ACTION_REFIT = "최소 χ² 피팅 해와 시작점별 차이를 검토하세요."
_ACTION_WIDEN = "영역 경계를 확인하고 피팅된 모델을 직접 검토하세요."
_ACTION_REVIEW = "스펙트럼과 후보 선택을 다시 확인하세요."
_ACTION_FOLLOWS_FIT = "피팅 결과와 정보 기준의 계산 가능 여부를 확인하세요."
_ACTION_RESIDUAL = "잔차 그림을 보고 피팅된 모델을 직접 검토하세요."
_ACTION_REPORT = "재현 가능하면 문제로 보고하세요."

_ACTION_REFIT_EN = "Review the minimum-χ² fit solution and how the starts differ."
_ACTION_WIDEN_EN = "Check the region bounds and review the fitted model directly."
_ACTION_REVIEW_EN = "Recheck the spectra and the candidate selection."
_ACTION_FOLLOWS_FIT_EN = (
    "Check the fit result and whether the information criteria can be computed."
)
_ACTION_RESIDUAL_EN = "Inspect the residual plot and review the fitted model directly."
_ACTION_REPORT_EN = "If it is reproducible, report it as an issue."

#: Readable English headlines for the entries listed compactly below.
_COMPACT_LABEL_EN = {
    "aicc_near_tie": "AICc near tie",
    "bic_disagreement": "BIC ranking differs",
    "baseline_sensitive": "Baseline sensitive",
    "near_crossing": "Components near crossing",
    "chi_square_lack_of_fit": "χ² lack of fit",
    "unresolved_residual_peak": "Residual peak remains",
    "residual_flags": "Residual diagnostics",
    "covariance_unavailable": "No uncertainty",
    "recommended_with_blocker_warnings": "Recommended with blocker warnings",
    "budget_limited_best_finite": "Iteration limit reached",
    "matrix_input_integrity_error": "Matrix input mismatch",
}

_ENTRIES: tuple[RejectionInfo, ...] = (
    # numerical — exactly NUMERICAL_RECOVERY_REASONS
    RejectionInfo(
        "multi_start_no_common_basin",
        "다중 시작 불일치",
        "Multi-start disagreement",
        "서로 다른 시작점에서 시작한 피팅이 같은 최소값으로 모이지 않았거나, "
        "수렴한 시작점이 2개 미만입니다.",
        "numerical",
        _ACTION_REFIT,
        explanation_en=(
            "Fits from different starting points did not reach the same minimum, or fewer "
            "than 2 starts converged."
        ),
        suggested_action_en=_ACTION_REFIT_EN,
    ),
    RejectionInfo(
        "multi_start_excess_center_spread",
        "시작점별 중심 산포 과다",
        "Center spread across starts",
        "시작점마다 피크 중심이 허용 범위보다 다르게 나왔습니다.",
        "numerical",
        _ACTION_REFIT,
        explanation_en="Peak centers differed between starts by more than the allowed range.",
        suggested_action_en=_ACTION_REFIT_EN,
    ),
    RejectionInfo(
        "multi_start_excess_fwhm_spread",
        "시작점별 폭 산포 과다",
        "FWHM spread across starts",
        "시작점마다 피크 폭이 허용 비율보다 다르게 나왔습니다.",
        "numerical",
        _ACTION_REFIT,
        explanation_en="Peak widths differed between starts by more than the allowed ratio.",
        suggested_action_en=_ACTION_REFIT_EN,
    ),
    RejectionInfo(
        "matrix_fit_failed",
        "전위 행렬 피팅 실패",
        "Voltage-matrix fit failed",
        "전위별 스펙트럼을 함께 맞추는 피팅이 완료되지 못했습니다.",
        "numerical",
        _ACTION_REFIT,
        explanation_en="The joint fit of the spectra across potentials did not complete.",
        suggested_action_en=_ACTION_REFIT_EN,
    ),
    # quality — fitted-parameter gates
    RejectionInfo(
        "width_out_of_bounds",
        "폭 범위 벗어남",
        "Width out of bounds",
        "피팅된 FWHM이 프로필의 최소·최대 폭 범위를 벗어났습니다.",
        "quality",
        "폭 한계는 프로필 설정입니다. 후보 선택이나 성분 수를 다시 보세요.",
        explanation_en=(
            "The fitted FWHM is outside the profile's minimum–maximum width range."
        ),
        suggested_action_en=(
            "Width limits are profile settings. Revisit the candidate selection "
            "or the number of components."
        ),
    ),
    RejectionInfo(
        "insufficient_component_separation",
        "성분 간격 부족",
        "Components too close",
        "두 성분의 중심 간격이 폭에 비해 너무 가깝습니다. 하나의 피크일 수 있습니다.",
        "quality",
        "성분 수가 적은 모델을 검토하세요.",
        explanation_en=(
            "Two component centers are too close for their widths. They may be one peak."
        ),
        suggested_action_en="Review a model with fewer components.",
    ),
    RejectionInfo(
        "below_minimum_prominence",
        "피크 높이 부족",
        "Below minimum prominence",
        "피팅된 성분 높이가 잡음 대비 최소 비율에 못 미칩니다.",
        "quality",
        "약한 후보를 제외하거나 성분 수를 줄여 보세요.",
        explanation_en="A fitted component height is below the minimum ratio to the noise.",
        suggested_action_en="Exclude weak candidates or try fewer components.",
    ),
    RejectionInfo(
        "center_at_or_outside_bound",
        "중심이 경계에 붙음",
        "Center at region bound",
        "피크 중심이 영역 경계에 닿았거나 밖으로 나갔습니다.",
        "quality",
        _ACTION_WIDEN,
        explanation_en="A peak center reached or crossed the region bound.",
        suggested_action_en=_ACTION_WIDEN_EN,
    ),
    RejectionInfo(
        "active_parameter_bound",
        "매개변수 경계 활성",
        "Parameter at bound",
        "하나 이상의 매개변수가 허용 범위의 끝에 고정된 채 끝났습니다.",
        "quality",
        _ACTION_WIDEN,
        explanation_en=(
            "One or more parameters ended pinned at the edge of their allowed range."
        ),
        suggested_action_en=_ACTION_WIDEN_EN,
    ),
    RejectionInfo(
        "component_identity_ambiguous",
        "성분 동일성 불명확",
        "Component identity ambiguous",
        "전위에 따라 어느 성분이 어느 피크인지 일관되게 추적되지 않습니다.",
        "quality",
        "성분 수가 적은 모델을 검토하거나 잔차 그림을 확인하세요.",
        explanation_en=(
            "Which component is which peak is not tracked consistently across potentials."
        ),
        suggested_action_en=(
            "Review a model with fewer components or check the residual plot."
        ),
    ),
    RejectionInfo(
        "ill_conditioned_covariance",
        "공분산 불량",
        "Ill-conditioned covariance",
        "매개변수 공분산이 계산되지 않거나 조건수가 너무 큽니다. 불확도를 믿을 수 없습니다.",
        "quality",
        "성분 수를 줄이거나 범위를 조정한 뒤 다시 평가하세요.",
        explanation_en=(
            "The parameter covariance could not be computed or its condition number is too "
            "large. The uncertainties cannot be trusted."
        ),
        suggested_action_en=(
            "Reduce the number of components or adjust the range, then assess again."
        ),
    ),
    RejectionInfo(
        "nonpositive_height",
        "성분 높이 비양수",
        "Non-positive height",
        "피팅된 성분 높이가 0 이하입니다.",
        "quality",
        "성분 수를 줄이거나 후보를 다시 선택하세요.",
        explanation_en="A fitted component height is zero or negative.",
        suggested_action_en=(
            "Reduce the number of components or select the candidates again."
        ),
    ),
    RejectionInfo(
        "component_noise_invalid",
        "잡음 추정 불가",
        "Noise estimate invalid",
        "성분별 잡음 σ가 유한 양수가 아닙니다.",
        "quality",
        _ACTION_REVIEW,
        explanation_en="A per-component noise σ is not a finite positive number.",
        suggested_action_en=_ACTION_REVIEW_EN,
    ),
    RejectionInfo(
        "component_noise_alignment_invalid",
        "잡음·높이 배열 불일치",
        "Noise/height alignment invalid",
        "성분 높이와 잡음 배열 길이가 맞지 않습니다. 내부 일관성 오류입니다.",
        "quality",
        _ACTION_REPORT,
        explanation_en=(
            "The component height and noise arrays differ in length. This is an internal "
            "consistency error."
        ),
        suggested_action_en=_ACTION_REPORT_EN,
    ),
    # downstream — undefined because the fit failed
    RejectionInfo(
        "chi_square_undefined",
        "χ² 정의 불가",
        "Chi-square undefined",
        "자유도가 0 이하이거나 χ²가 유한하지 않습니다.",
        "downstream",
        _ACTION_FOLLOWS_FIT,
        explanation_en="The degrees of freedom are zero or fewer, or χ² is not finite.",
        suggested_action_en=_ACTION_FOLLOWS_FIT_EN,
    ),
    RejectionInfo(
        "aicc_undefined",
        "AICc 정의 불가",
        "AICc undefined",
        "ROI 점 수가 매개변수 수 + 2보다 적어 AICc를 계산할 수 없습니다.",
        "structural",
        _ACTION_WIDEN,
        explanation_en=(
            "AICc cannot be computed because the ROI has fewer points than the number of "
            "parameters + 2."
        ),
        suggested_action_en=_ACTION_WIDEN_EN,
    ),
    RejectionInfo(
        "nonfinite_information_criterion",
        "정보 기준 비유한",
        "Information criterion not finite",
        "AIC/BIC 또는 로그가능도가 유한하지 않습니다.",
        "downstream",
        _ACTION_FOLLOWS_FIT,
        explanation_en="AIC/BIC or the log-likelihood is not finite.",
        suggested_action_en=_ACTION_FOLLOWS_FIT_EN,
    ),
    # data
    RejectionInfo(
        "possible_saturation",
        "포화 의심",
        "Possible saturation",
        "후보 피크가 검출기 포화 신호를 보입니다. 더 많은 라운드로는 해결되지 않습니다.",
        "data",
        "해당 전위 스펙트럼을 제외하거나 다른 측정을 사용하세요.",
        explanation_en=(
            "A candidate peak shows signs of detector saturation. More rounds will not "
            "resolve this."
        ),
        suggested_action_en=(
            "Exclude the spectrum at that potential or use a different measurement."
        ),
    ),
    # residual diagnostics
    RejectionInfo(
        "residual_mean",
        "잔차 평균 치우침",
        "Residual mean offset",
        "표준화 잔차의 평균이 0에서 벗어났습니다. 배경 보정 잔여일 수 있습니다.",
        "residual",
        _ACTION_RESIDUAL,
        explanation_en=(
            "The mean of the standardized residuals is offset from 0. It may be left over "
            "from baseline correction."
        ),
        suggested_action_en=_ACTION_RESIDUAL_EN,
    ),
    RejectionInfo(
        "residual_std",
        "잔차 표준편차 이상",
        "Residual scale mismatch",
        "표준화 잔차의 표준편차가 1에서 크게 벗어났습니다. 잡음 추정이 실제와 다르거나 "
        "모델이 부족할 수 있습니다.",
        "residual",
        _ACTION_RESIDUAL,
        explanation_en=(
            "The SD of the standardized residuals is far from 1. The noise estimate may not "
            "match the data, or the model may be inadequate."
        ),
        suggested_action_en=_ACTION_RESIDUAL_EN,
    ),
    RejectionInfo(
        "residual_lag1_autocorrelation",
        "잔차 자기상관",
        "Residual autocorrelation",
        "이웃한 잔차가 서로 상관됩니다. 남은 구조가 있거나, 픽셀 간격이 분해능보다 촘촘해 "
        "잡음 자체가 상관될 수 있습니다.",
        "residual",
        _ACTION_RESIDUAL,
        explanation_en=(
            "Neighbouring residuals are correlated. Structure may remain, or the pixel "
            "spacing may be finer than the resolution so the noise itself is correlated."
        ),
        suggested_action_en=_ACTION_RESIDUAL_EN,
    ),
    RejectionInfo(
        "residual_max_abs",
        "잔차 극단값",
        "Residual outlier",
        "표준화 잔차의 최대 절대값이 큽니다. 스파이크나 미모델 피크일 수 있습니다.",
        "residual",
        _ACTION_RESIDUAL,
        explanation_en=(
            "The largest absolute standardized residual is large. It may be a spike or an "
            "unmodelled peak."
        ),
        suggested_action_en=_ACTION_RESIDUAL_EN,
    ),
    *(
        RejectionInfo(
            code, label, _COMPACT_LABEL_EN[code], explanation, category, action,
            explanation_en=explanation_en, suggested_action_en=action_en,
        )
        for code, label, explanation, explanation_en, category, action, action_en in (
            ("aicc_near_tie", "AICc 근접", "두 모델의 AICc 차이가 2 미만입니다.",
             "The AICc difference between two models is less than 2.",
             "quality", _ACTION_REVIEW, _ACTION_REVIEW_EN),
            ("bic_disagreement", "BIC 순위 차이", "BIC가 AICc와 다른 모델을 가리킵니다.",
             "BIC points to a different model than AICc.",
             "quality", _ACTION_REVIEW, _ACTION_REVIEW_EN),
            ("baseline_sensitive", "배경 민감", "배경 제거 방식에 따라 결과가 달라집니다.",
             "The result changes with the background-removal method.",
             "data", _ACTION_REVIEW, _ACTION_REVIEW_EN),
            ("near_crossing", "성분 교차 근접", "성분 중심이 전위에 따라 교차에 가까워집니다.",
             "Component centers approach a crossing as the potential changes.",
             "quality", _ACTION_REVIEW, _ACTION_REVIEW_EN),
            ("chi_square_lack_of_fit", "χ² 적합 부족", "잔차의 χ² 진단을 확인하세요.",
             "Check the χ² diagnostic of the residuals.",
             "residual", _ACTION_RESIDUAL, _ACTION_RESIDUAL_EN),
            ("unresolved_residual_peak", "남은 잔차 피크", "피팅 후에도 피크 형태의 잔차가 남았습니다.",
             "A peak-shaped residual remains after the fit.",
             "residual", _ACTION_RESIDUAL, _ACTION_RESIDUAL_EN),
            ("residual_flags", "잔차 진단", "잔차에 경고 신호가 있습니다.",
             "The residuals carry warning flags.",
             "residual", _ACTION_RESIDUAL, _ACTION_RESIDUAL_EN),
            ("covariance_unavailable", "불확도 없음", "공분산을 구할 수 없어 표준오차를 제공하지 않습니다.",
             "The covariance could not be obtained, so no standard errors are given.",
             "quality", _ACTION_REVIEW, _ACTION_REVIEW_EN),
            ("recommended_with_blocker_warnings", "차단 경고 포함 추천",
             "적합된 대안 모두가 차단 경고를 가져 AICc 최저 모델을 표시했습니다.",
             "All fitted alternatives carry blocking warnings; the lowest-AICc fit is shown for review.",
             "quality", _ACTION_REFIT, _ACTION_REFIT_EN),
            ("budget_limited_best_finite", "반복 한도 도달", "최소 χ² 유한 해가 계산 예산 한도에서 종료되었습니다.",
             "The minimum-χ² finite solution stopped at the computation budget limit.",
             "quality", _ACTION_REVIEW, _ACTION_REVIEW_EN),
            ("matrix_input_integrity_error", "행렬 입력 불일치", "행렬 입력의 원본 연결을 확인할 수 없습니다.",
             "The link between the matrix input and its source data cannot be verified.",
             "data", _ACTION_REVIEW, _ACTION_REVIEW_EN),
        )
    ),
)

REJECTION_CATALOG: Mapping[str, RejectionInfo] = MappingProxyType(
    {entry.code: entry for entry in _ENTRIES}
)

CATEGORY_LABEL_KO: Mapping[RejectionCategory, str] = MappingProxyType(
    {
        "numerical": "수치적",
        "quality": "매개변수 품질",
        "downstream": "피팅 실패 후속",
        "structural": "영역 구조",
        "data": "데이터",
        "residual": "잔차 경고",
        "unknown": "미분류",
    }
)

CATEGORY_LABEL_EN: Mapping[RejectionCategory, str] = MappingProxyType(
    {
        "numerical": "Numerical",
        "quality": "Parameter quality",
        "downstream": "Follows fit failure",
        "structural": "Region structure",
        "data": "Data",
        "residual": "Residual warning",
        "unknown": "Unclassified",
    }
)


def category_label(category: RejectionCategory) -> str:
    """The warning-category label in the active interface language."""
    return tr(CATEGORY_LABEL_EN[category], CATEGORY_LABEL_KO[category])


def describe_rejection(code: str) -> RejectionInfo:
    """Return the warning description, or a visible fallback for an unknown code."""
    entry = REJECTION_CATALOG.get(code)
    if entry is not None:
        return entry
    return RejectionInfo(
        code=code,
        label_ko=f"미분류 사유 ({code})",
        label_en=f"Unclassified reason ({code})",
        explanation_ko="이 코드는 카탈로그에 없습니다. 원본 코드를 그대로 표시합니다.",
        category="unknown",
        suggested_action_ko=_ACTION_REPORT,
        explanation_en="This code is not in the catalog. The raw code is shown as is.",
        suggested_action_en=_ACTION_REPORT_EN,
    )
