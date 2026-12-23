"""Advanced controls bound to the existing joint-fit form and role rows."""
from __future__ import annotations

from collections.abc import Callable
from html import escape
from typing import Any

import panel as pn

from sers_core import workspace_ux as ux
from sers_core.ui_text import tr


def joint_controls(
    potential: Any, form_widgets: dict[str, Any], advanced_row: Callable[..., pn.Column],
    css: list[str], none_unit: str, cm1: str,
) -> pn.Column:
    defaults = ux.settings_form_values(None)
    model_unit = tr("model", "모형")
    starts_unit = tr("starts", "시작점")
    evaluations_unit = tr("function evaluations", "함수 평가")
    dimensionless = tr("dimensionless", "무차원")
    integer_unit = tr("integer", "정수")
    potential_descriptions = {
        "models": (tr("Joint-fit models to compare.", "비교할 결합 피팅 모형을 선택합니다."),
                   tr("model list", "모형 목록"), tr("Models to compare", "비교할 모형")),
        "background": (tr("Background model of the joint fit.", "결합 피팅의 배경 모형입니다."),
                       model_unit, tr("Background model", "배경 모형")),
        "knot_spacing_cm1": (tr("Knot spacing of the spline background.", "스플라인 배경의 knot 간격입니다."),
                             cm1, tr("Knot spacing", "knot 간격")),
        "baseline_penalty": (tr("Strength of the background curvature penalty.", "배경 곡률 억제 강도입니다."),
                             dimensionless, tr("Background curvature penalty", "배경 곡률 패널티")),
        "noise_model": (tr("Residual noise model.", "잔차 잡음 모형입니다."),
                        model_unit, tr("Noise model", "잡음 모형")),
        "starts": (tr("Number of joint optimizer starts.", "결합 최적화기 시작점 수입니다."),
                   starts_unit, tr("Optimizer starts", "최적화 시작점 수")),
        "max_nfev": (tr("Function-evaluation limit of the joint optimizer.", "결합 최적화기 함수 평가 상한입니다."),
                     evaluations_unit, tr("Optimizer evaluation limit", "최적화 평가 한도")),
        "seed": (tr("Random seed for a reproducible initialization.", "재현 가능한 초기화 난수 시드입니다."),
                 integer_unit, tr("Random seed", "난수 시드")),
        "noise_max_iterations": (tr("Maximum iterations of the noise update.", "잡음 갱신의 최대 반복 횟수입니다."),
                                 tr("iterations", "반복"), tr("Noise iteration limit", "잡음 반복 한도")),
        "noise_tolerance": (tr("Convergence tolerance of the noise update.", "잡음 갱신 수렴 허용오차입니다."),
                            dimensionless, tr("Noise convergence tolerance", "잡음 수렴 허용오차")),
        "minimum_points": (tr("Minimum number of observed points a fit needs.", "피팅에 필요한 최소 관측점 수입니다."),
                           tr("points", "관측점"), tr("Minimum points", "최소 관측점 수")),
        "eta": (tr("Initial eta.", "eta 초기값입니다."), dimensionless, tr("Initial eta", "eta 초기값")),
        "fit_eta": (tr("Whether eta is fitted freely.", "eta를 자유롭게 피팅할지 선택합니다."),
                    none_unit, tr("Fit eta", "eta 피팅")),
        "asymmetry": (tr("Initial asymmetry.", "비대칭 초기값입니다."),
                      dimensionless, tr("Initial asymmetry", "비대칭 초기값")),
        "fit_asymmetry": (tr("Whether asymmetry is fitted freely.", "비대칭을 자유롭게 피팅할지 선택합니다."),
                          none_unit, tr("Fit asymmetry", "비대칭 피팅")),
        "u0": (tr("Reference potential offset; may be left empty.", "기준 전위 offset이며 비워 둘 수 있습니다."),
               "V", tr("Reference potential u0", "기준 전위 u0")),
        "reference_record_id": (tr("Reference record ID; may be left empty.", "기준 기록 ID이며 비워 둘 수 있습니다."),
                                tr("record ID", "기록 ID"), tr("Reference record ID", "기준 기록 ID")),
    }
    inherited_reason = tr(
        "The joint observation window and acquisition metadata come from the confirmed A raw cohort.",
        "결합 피팅 관측 창과 획득 메타데이터는 확인된 A 원자료 코호트에서 가져옵니다.",
    )
    path_unit = tr("file path", "파일 경로")
    for key, widget in form_widgets.items():
        if key in {"window_low", "window_high", "metadata_path"} or key.startswith("meta_"):
            widget.disabled = True
    stage_joint = pn.Column(
        advanced_row(form_widgets["window_low"], inherited_reason, 1700.0, cm1),
        advanced_row(form_widgets["window_high"], inherited_reason, 2400.0, cm1),
        advanced_row(form_widgets["settings_path"],
                     tr("Path of the settings file already bound.", "기존에 바인딩된 설정 파일 경로입니다."),
                     "", path_unit),
        advanced_row(form_widgets["metadata_path"], inherited_reason, "", path_unit),
        stylesheets=css)
    metadata_labels = {
        "electrode_id": tr("Electrode ID", "전극 ID"),
        "reference_electrode": tr("Reference electrode", "기준 전극"),
        "laser_power_mw": tr("Laser power", "레이저 출력"),
        "integration_time_s": tr("Integration time", "적분 시간"),
        "intensity_units": tr("Intensity units", "강도 단위"),
        "sam_compound": tr("SAM compound", "SAM 화합물"),
        "batch_id": tr("Batch ID", "배치 ID"),
        "sweep_id": tr("Sweep ID", "스윕 ID"),
        "acquisition_cohort": tr("Acquisition cohort", "획득 코호트"),
    }
    for key, widget in form_widgets.items():
        if key.startswith("meta_"):
            field = key[5:]
            stage_joint.append(advanced_row(
                widget, inherited_reason, "",
                tr("number", "숫자") if field in {"laser_power_mw", "integration_time_s"}
                else tr("text", "텍스트"),
                metadata_labels[field]))
    for key, widget in potential.settings_controls.items():
        description, unit, label = potential_descriptions[key]
        stage_joint.append(advanced_row(widget, description, defaults[key], unit, label))

    def role_modes(row: Any) -> pn.Column:
        return pn.Column(
            advanced_row(row.center_mode,
                         tr("How the role center depends on potential.", "역할 중심의 전위 의존 형태입니다."),
                         "linear", tr("mode", "모드"),
                         tr(f"{row.role} center mode", f"{row.role} 중심 변화 방식")),
            advanced_row(row.width_mode,
                         tr("How the role width depends on potential.", "역할 폭의 전위 의존 형태입니다."),
                         "constant", tr("mode", "모드"),
                         tr(f"{row.role} width mode", f"{row.role} 폭 변화 방식")),
            stylesheets=css)

    potential.advanced_row_factory = role_modes
    potential.advanced_control_factory = advanced_row
    if potential.joint_roles:
        potential._joint_proposals_key = None
        potential._render_joint_roles()
    else:
        potential.advanced_role_rows.objects = [
            row.basic_layout(css, advanced_row)
            for row in potential.shown_guided_roles().values()
        ]
        potential.advanced_role_modes.objects = [
            role_modes(row) for row in potential.shown_guided_roles().values()
        ]
    stage_joint.extend((
        potential.advanced_role_rows, potential.advanced_role_modes,
        pn.pane.HTML(f'<h4>{escape(tr("Additional roles", "추가 역할"))}</h4>',
                     stylesheets=css),
        potential.custom_role_layout, potential.add_role_button))
    # The settings-file path sits with its apply button in step 5's
    # "Settings files" fold, not here.
    for widget, description, default, unit in (
        (potential.replicates,
         tr("Bootstrap replicates; 0 turns it off.", "bootstrap 반복 수이며 0은 사용 안 함입니다."),
         0, tr("replicates", "반복")),
        (potential.block_size, tr("Moving-block size.", "이동 블록 크기입니다."),
         8, tr("blocks", "블록")),
        (potential.seed, tr("Bootstrap random seed.", "bootstrap 재현 시드입니다."),
         1337, integer_unit),
        (potential.model, tr("Fitted model to validate.", "검증할 피팅 모형을 선택합니다."),
         None, model_unit),
        (potential.shared,
         tr("Whether blocks are shared across compatible native grids.",
            "호환 native grid의 블록 공유 여부입니다."),
         False, none_unit),
    ):
        stage_joint.append(advanced_row(widget, description, default, unit))
    return stage_joint
