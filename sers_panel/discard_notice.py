"""Localized warning text for the result lanes affected by an action."""
from __future__ import annotations

from typing import Any

from sers_core.ui_text import is_korean

A_RESULT_LANE = "a_result"
JOINT_FIT_C_RESULT_LANE = "joint_fit_c_result"


def discard_warning(lanes: tuple[str, ...], action_key: tuple[Any, ...] | None) -> str | None:
    if not lanes:
        return None
    final_rerun = action_key is not None and action_key[:1] == ("run_final",)
    if is_korean():
        lane_names = {
            A_RESULT_LANE: "4단계 최종 결과",
            JOINT_FIT_C_RESULT_LANE: "4단계에 연결된 5단계 추가 피팅 결과",
        }
        retirement_names = {
            A_RESULT_LANE: (
                "4단계 최종 결과와 검토·저장 승인"
                if final_rerun
                else "4단계 최종 결과·모델 결정·피팅 영역"
            ),
            JOINT_FIT_C_RESULT_LANE: "5단계 추가 피팅 결과·검토·그림·저장 승인",
        }
        return (
            f"저장하지 않은 {'와 '.join(lane_names[lane] for lane in lanes)}가 있습니다. "
            f"계속하면 {' 및 '.join(retirement_names[lane] for lane in lanes)}이(가) "
            "모두 폐기됩니다. 먼저 6단계에서 저장하거나, 그대로 진행하려면 이 버튼을 "
            "한 번 더 누르세요."
        )
    lane_names = {
        A_RESULT_LANE: "the step 4 final result",
        JOINT_FIT_C_RESULT_LANE: "the step 5 joint-fit result linked to step 4",
    }
    retirement_names = {
        A_RESULT_LANE: (
            "the step 4 final result and its review and save approvals"
            if final_rerun
            else "the step 4 final result, model decisions and fitting regions"
        ),
        JOINT_FIT_C_RESULT_LANE: (
            "the step 5 joint-fit result, its review, figure and save approvals"
        ),
    }
    return (
        f"{' and '.join(lane_names[lane] for lane in lanes).capitalize()} "
        f"{'is' if len(lanes) == 1 else 'are'} not saved. Continuing discards "
        f"{' and '.join(retirement_names[lane] for lane in lanes)}. Save in step 6 "
        "first, or press this button once more to continue anyway."
    )
