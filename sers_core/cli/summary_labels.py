"""Korean labels for model-selection warnings."""
from __future__ import annotations

from typing import Sequence


def warning_text(codes: Sequence[str]) -> str:
    from sers_core.rejection_catalog import REJECTION_CATALOG

    supplemental = {
        "aicc_near_tie": "AICc 근소 차이",
        "bic_disagreement": "BIC 판정 불일치",
        "baseline_sensitive": "배경 보정 민감",
        "near_crossing": "성분 교차 근접",
        "chi_square_lack_of_fit": "χ² 적합도 경고",
        "unresolved_residual_peak": "미해결 잔차 피크",
        "residual_flags": "잔차 경고",
        "covariance_unavailable": "불확도 없음",
        "budget_limited_best_finite": "최적화 예산 제한의 최선 유한 해",
    }
    labels = []
    for code in codes:
        entry = REJECTION_CATALOG.get(code)
        labels.append(
            entry.label_ko
            if entry is not None
            else supplemental.get(code, f"알 수 없는 경고 ({code})")
        )
    return "; ".join(labels) if labels else "경고 없음"
