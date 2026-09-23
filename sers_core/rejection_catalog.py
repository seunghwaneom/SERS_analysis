"""Korean labels and explanations for staged fitting warnings.

Historical rejection codes retain their names for archived artifacts, but in
v2 none of these warnings excludes a finite fit. The numerical rule lives in
fitters; this module only describes its published codes.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal, Mapping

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


_ACTION_REFIT = "최소 χ² 피팅 해와 시작점별 차이를 검토하세요."
_ACTION_WIDEN = "영역 경계를 확인하고 피팅된 모델을 직접 검토하세요."
_ACTION_REVIEW = "스펙트럼과 후보 선택을 다시 확인하세요."
_ACTION_FOLLOWS_FIT = "피팅 결과와 정보 기준의 계산 가능 여부를 확인하세요."
_ACTION_RESIDUAL = "잔차 그림을 보고 피팅된 모델을 직접 검토하세요."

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
    ),
    RejectionInfo(
        "multi_start_excess_center_spread",
        "시작점별 중심 산포 과다",
        "Center spread across starts",
        "시작점마다 피크 중심이 허용 범위보다 다르게 나왔습니다.",
        "numerical",
        _ACTION_REFIT,
    ),
    RejectionInfo(
        "multi_start_excess_fwhm_spread",
        "시작점별 폭 산포 과다",
        "FWHM spread across starts",
        "시작점마다 피크 폭이 허용 비율보다 다르게 나왔습니다.",
        "numerical",
        _ACTION_REFIT,
    ),
    RejectionInfo(
        "matrix_fit_failed",
        "전위 행렬 피팅 실패",
        "Voltage-matrix fit failed",
        "전위별 스펙트럼을 함께 맞추는 피팅이 완료되지 못했습니다.",
        "numerical",
        _ACTION_REFIT,
    ),
    # quality — fitted-parameter gates
    RejectionInfo(
        "width_out_of_bounds",
        "폭 범위 벗어남",
        "Width out of bounds",
        "피팅된 FWHM이 프로필의 최소·최대 폭 범위를 벗어났습니다.",
        "quality",
        "폭 한계는 프로필 설정입니다. 후보 선택이나 성분 수를 다시 보세요.",
    ),
    RejectionInfo(
        "insufficient_component_separation",
        "성분 간격 부족",
        "Components too close",
        "두 성분의 중심 간격이 폭에 비해 너무 가깝습니다. 하나의 피크일 수 있습니다.",
        "quality",
        "성분 수가 적은 모델을 검토하세요.",
    ),
    RejectionInfo(
        "below_minimum_prominence",
        "피크 높이 부족",
        "Below minimum prominence",
        "피팅된 성분 높이가 잡음 대비 최소 비율에 못 미칩니다.",
        "quality",
        "약한 후보를 제외하거나 성분 수를 줄여 보세요.",
    ),
    RejectionInfo(
        "center_at_or_outside_bound",
        "중심이 경계에 붙음",
        "Center at region bound",
        "피크 중심이 영역 경계에 닿았거나 밖으로 나갔습니다.",
        "quality",
        _ACTION_WIDEN,
    ),
    RejectionInfo(
        "active_parameter_bound",
        "매개변수 경계 활성",
        "Parameter at bound",
        "하나 이상의 매개변수가 허용 범위의 끝에 고정된 채 끝났습니다.",
        "quality",
        _ACTION_WIDEN,
    ),
    RejectionInfo(
        "component_identity_ambiguous",
        "성분 동일성 불명확",
        "Component identity ambiguous",
        "전위에 따라 어느 성분이 어느 피크인지 일관되게 추적되지 않습니다.",
        "quality",
        "성분 수가 적은 모델을 검토하거나 잔차 그림을 확인하세요.",
    ),
    RejectionInfo(
        "ill_conditioned_covariance",
        "공분산 불량",
        "Ill-conditioned covariance",
        "매개변수 공분산이 계산되지 않거나 조건수가 너무 큽니다. 불확도를 믿을 수 없습니다.",
        "quality",
        "성분 수를 줄이거나 범위를 조정한 뒤 다시 평가하세요.",
    ),
    RejectionInfo(
        "nonpositive_height",
        "성분 높이 비양수",
        "Non-positive height",
        "피팅된 성분 높이가 0 이하입니다.",
        "quality",
        "성분 수를 줄이거나 후보를 다시 선택하세요.",
    ),
    RejectionInfo(
        "component_noise_invalid",
        "잡음 추정 불가",
        "Noise estimate invalid",
        "성분별 잡음 σ가 유한 양수가 아닙니다.",
        "quality",
        _ACTION_REVIEW,
    ),
    RejectionInfo(
        "component_noise_alignment_invalid",
        "잡음·높이 배열 불일치",
        "Noise/height alignment invalid",
        "성분 높이와 잡음 배열 길이가 맞지 않습니다. 내부 일관성 오류입니다.",
        "quality",
        "재현 가능하면 문제로 보고하세요.",
    ),
    # downstream — undefined because the fit failed
    RejectionInfo(
        "chi_square_undefined",
        "χ² 정의 불가",
        "Chi-square undefined",
        "자유도가 0 이하이거나 χ²가 유한하지 않습니다.",
        "downstream",
        _ACTION_FOLLOWS_FIT,
    ),
    RejectionInfo(
        "aicc_undefined",
        "AICc 정의 불가",
        "AICc undefined",
        "ROI 점 수가 매개변수 수 + 2보다 적어 AICc를 계산할 수 없습니다.",
        "structural",
        _ACTION_WIDEN,
    ),
    RejectionInfo(
        "nonfinite_information_criterion",
        "정보 기준 비유한",
        "Information criterion not finite",
        "AIC/BIC 또는 로그가능도가 유한하지 않습니다.",
        "downstream",
        _ACTION_FOLLOWS_FIT,
    ),
    # data
    RejectionInfo(
        "possible_saturation",
        "포화 의심",
        "Possible saturation",
        "후보 피크가 검출기 포화 신호를 보입니다. 더 많은 라운드로는 해결되지 않습니다.",
        "data",
        "해당 전위 스펙트럼을 제외하거나 다른 측정을 사용하세요.",
    ),
    # residual diagnostics
    RejectionInfo(
        "residual_mean",
        "잔차 평균 치우침",
        "Residual mean offset",
        "표준화 잔차의 평균이 0에서 벗어났습니다. 배경 보정 잔여일 수 있습니다.",
        "residual",
        _ACTION_RESIDUAL,
    ),
    RejectionInfo(
        "residual_std",
        "잔차 표준편차 이상",
        "Residual scale mismatch",
        "표준화 잔차의 표준편차가 1에서 크게 벗어났습니다. 잡음 추정이 실제와 다르거나 "
        "모델이 부족할 수 있습니다.",
        "residual",
        _ACTION_RESIDUAL,
    ),
    RejectionInfo(
        "residual_lag1_autocorrelation",
        "잔차 자기상관",
        "Residual autocorrelation",
        "이웃한 잔차가 서로 상관됩니다. 남은 구조가 있거나, 픽셀 간격이 분해능보다 촘촘해 "
        "잡음 자체가 상관될 수 있습니다.",
        "residual",
        _ACTION_RESIDUAL,
    ),
    RejectionInfo(
        "residual_max_abs",
        "잔차 극단값",
        "Residual outlier",
        "표준화 잔차의 최대 절대값이 큽니다. 스파이크나 미모델 피크일 수 있습니다.",
        "residual",
        _ACTION_RESIDUAL,
    ),
    *(
        RejectionInfo(code, label, code.replace("_", " "), explanation, category, action)
        for code, label, explanation, category, action in (
            ("aicc_near_tie", "AICc 근접", "두 모델의 AICc 차이가 2 미만입니다.", "quality", _ACTION_REVIEW),
            ("bic_disagreement", "BIC 순위 차이", "BIC가 AICc와 다른 모델을 가리킵니다.", "quality", _ACTION_REVIEW),
            ("baseline_sensitive", "배경 민감", "배경 제거 방식에 따라 결과가 달라집니다.", "data", _ACTION_REVIEW),
            ("near_crossing", "성분 교차 근접", "성분 중심이 전위에 따라 교차에 가까워집니다.", "quality", _ACTION_REVIEW),
            ("chi_square_lack_of_fit", "χ² 적합 부족", "잔차의 χ² 진단을 확인하세요.", "residual", _ACTION_RESIDUAL),
            ("unresolved_residual_peak", "남은 잔차 피크", "피팅 후에도 피크 형태의 잔차가 남았습니다.", "residual", _ACTION_RESIDUAL),
            ("residual_flags", "잔차 진단", "잔차에 경고 신호가 있습니다.", "residual", _ACTION_RESIDUAL),
            ("covariance_unavailable", "불확도 없음", "공분산을 구할 수 없어 표준오차를 제공하지 않습니다.", "quality", _ACTION_REVIEW),
            ("budget_limited_best_finite", "반복 한도 도달", "최소 χ² 유한 해가 계산 예산 한도에서 종료되었습니다.", "quality", _ACTION_REVIEW),
            ("matrix_input_integrity_error", "행렬 입력 불일치", "행렬 입력의 원본 연결을 확인할 수 없습니다.", "data", _ACTION_REVIEW),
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
        suggested_action_ko="재현 가능하면 문제로 보고하세요.",
    )
