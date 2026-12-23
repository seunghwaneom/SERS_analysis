"""Shared settings, discovery, and model assessment controls for cohort tabs."""
from __future__ import annotations

from html import escape
from typing import TYPE_CHECKING

import panel as pn

from sers_core.ui_text import tr

from .. import theme
from ..state import SubmitForm
from ..widgets import AccessibleCheckbox
from .intake_items import area_heading, range_mode, range_mode_field, search_bound_labels
from .intake_tabs import CohortBar
from .source import baselines

if TYPE_CHECKING:
    from .comparison_intake import ComparisonIntake


def build_background(self: ComparisonIntake, css: list[str]) -> None:
    # The same widgets and starting values as each cohort's source form.
    self.shared_form = SubmitForm(
        {
            "low": pn.widgets.FloatInput(
                label=search_bound_labels()[0], value=2200.0, stylesheets=css,
            ),
            "high": pn.widgets.FloatInput(
                label=search_bound_labels()[1], value=2280.0, stylesheets=css,
            ),
            "auto_range": range_mode(True, css),
            "baseline": pn.widgets.Select(
                label=tr("Baseline correction", "배경 보정"),
                options=baselines(), value="arpls", stylesheets=css,
            ),
            "endpoint_leveling": AccessibleCheckbox(
                label=tr(
                    "Remove the linear endpoint slope (optional · not an "
                    "intensity normalization)",
                    "끝점 기반 선형 기울기 제거 (선택사항 · 강도 정규화 아님)",
                ),
                value=False, stylesheets=css,
            ),
            "assessment_fit_attempts": pn.widgets.IntInput(
                label=tr("Screening starts", "선별 시작점 수"),
                value=2, start=1, step=1, stylesheets=css,
            ),
            "assessment_fit_maxfev": pn.widgets.IntInput(
                label=tr("Screening evaluation limit", "선별 평가 한도"),
                value=1200, start=1, step=1, stylesheets=css,
            ),
        },
        submit_label=tr("Apply to all cohorts", "모든 코호트에 적용"),
        on_submit=self._apply_all, before_submit=self._before_apply_all,
        stylesheets=css,
    )
    shared = self.shared_form.widgets
    # Manual edits the bounds; Auto lists each cohort's applied ones instead.
    shared["auto_range"].param.watch(lambda _event: self._render_range(), "value")
    #: The same pending-settings notice at the top of steps 2, 3 and 4.
    self.pending_notices = tuple(
        pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css) for _ in range(3)
    )
    self.settings_status = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
    self.background_tabs = pn.Tabs(sizing_mode="stretch_width", stylesheets=css)
    #: One cohort selector bar per per-cohort step, each driving that step's tabs.
    self.bars = {
        "background": CohortBar(self, "background", self.background_tabs),
    }
    self.bounds_row = theme.responsive_row(shared["low"], shared["high"])
    self.applied_ranges = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
    #: Step 2's settings for every cohort, above each cohort's tab and preview.
    self.settings_area = pn.Column(
        area_heading(tr("Preprocessing settings · all cohorts",
                        "전처리 설정 · 모든 코호트"), css, level=3),
        pn.pane.HTML('<p class="sers-muted-note">' + escape(tr(
            "Apply to all cohorts submits these values through each cohort's own "
            "settings form and reloads every cohort; they become part of each "
            "cohort's analysis plan. The candidate search range limits the step-3 "
            "candidate search. Baseline correction and endpoint slope removal set the "
            "corrected spectra behind this step's preview, the step-3 candidate search "
            "and the step-4 region fits. Screening starts and the evaluation limit apply "
            "only to step-4 model screening. Each cohort is still processed on its own; "
            "nothing is pooled. Open Per-cohort override in a cohort tab to change one "
            "cohort.",
            "'모든 코호트에 적용'은 이 값을 각 코호트의 설정 폼으로 제출하고 모든 코호트를 "
            "다시 불러오며, 값은 각 코호트의 분석 계획에 들어갑니다. 후보 탐색 범위는 3단계 "
            "후보 탐색을 제한합니다. 배경 보정과 끝점 기울기 제거는 이 단계의 미리보기, "
            "3단계 후보 탐색, 4단계 영역 피팅에 쓰는 보정 스펙트럼을 정합니다. 선별 시작점 "
            "수와 선별 평가 한도는 4단계 모델 선별에만 쓰입니다. 코호트는 각각 따로 "
            "처리하며 합치지 않습니다. 한 코호트만 바꾸려면 탭의 코호트별 개별 설정을 여세요.",
        )) + "</p>", sizing_mode="stretch_width", stylesheets=css),
        range_mode_field(shared["auto_range"], css),
        pn.pane.HTML('<p class="sers-muted-note">' + escape(tr(
            "Candidate search range: step 3 keeps only candidates whose centre lies "
            "inside it. Auto uses each cohort's shared observed range (the wavenumbers "
            "every record of that cohort covers) and lists the applied bounds below, "
            "read-only; Manual searches between the start and end you enter. It is "
            "neither the observed range of the spectra nor the common window step 5 "
            "uses to compare cohorts.",
            "후보 탐색 범위: 3단계는 중심이 이 범위 안에 있는 후보만 남깁니다. 자동은 각 "
            "코호트의 공통 관측 범위(그 코호트의 모든 기록이 덮는 파수)를 쓰며 적용된 "
            "경계를 아래에 읽기 전용으로 보여 줍니다. 직접 지정은 입력한 시작과 끝 "
            "사이에서 탐색합니다. 스펙트럼의 관측 범위도, 5단계 비교에 쓰는 공통 창도 "
            "아닙니다.",
        )) + "</p>", sizing_mode="stretch_width", stylesheets=css),
        self.bounds_row, self.applied_ranges,
        shared["baseline"], shared["endpoint_leveling"],
        theme.responsive_row(shared["assessment_fit_attempts"], shared["assessment_fit_maxfev"]),
        self.shared_form.submit_button, self.settings_status,
        sizing_mode="stretch_width", stylesheets=[*css, theme.AREA_CSS],
    )
    self.background = pn.Column(
        self.pending_notices[0], self.bars["background"].layout(),
        self.settings_area, self.background_tabs,
        sizing_mode="stretch_width", stylesheets=css,
    )


def build_discovery(self: ComparisonIntake, css: list[str]) -> None:
    self.discover_all_button = pn.widgets.Button(
        label=tr("Find candidates in all cohorts", "모든 코호트에서 후보 탐색"),
        color="primary", stylesheets=css,
    )
    self.discover_all_button.on_click(self._discover_all)
    self.copy_regions_button = pn.widgets.Button(
        label=tr("Copy regions to other cohorts of the same molecule",
                 "같은 분자의 다른 코호트로 영역 복사"),
        stylesheets=css,
    )
    self.copy_regions_button.on_click(self._copy_regions)
    self.align_regions_button = pn.widgets.Button(
        label=tr("Align overlapping regions to the wider bounds", "겹치는 Region을 넓은 범위로 맞추기"),
        stylesheets=css,
    )
    self.align_regions_button.on_click(lambda event: (self._align_regions(event), None)[1])
    self.alignment_preview = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
    self.copy_source = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
    self.discovery_status = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
    self.discovery_tabs = pn.Tabs(sizing_mode="stretch_width", stylesheets=css)
    self.discovery_tabs.param.watch(lambda _event: self.render(), "active")
    self.bars["discovery"] = CohortBar(self, "discovery", self.discovery_tabs)
    self.discovery = pn.Column(
        self.pending_notices[1], self.bars["discovery"].layout(),
        theme.responsive_row(self.discover_all_button, self.copy_regions_button, self.align_regions_button),
        self.copy_source, self.alignment_preview, self.discovery_status, self.discovery_tabs,
        sizing_mode="stretch_width", stylesheets=css,
    )


def build_models(self: ComparisonIntake, css: list[str]) -> None:
    self.assessment_workers = pn.widgets.Select(
        label=tr("Concurrent assessment datasets", "동시 모델 평가 데이터셋 수"),
        options={
            tr("Automatic (up to 4)", "자동 (최대 4개)"): 0,
            tr("1 (sequential)", "1개 (순차 실행)"): 1,
            "2": 2, "4": 4, "8": 8,
        },
        value=0, sizing_mode="stretch_width", stylesheets=css,
    )
    self.align_before_assessment = AccessibleCheckbox(
        label=tr("Align overlapping same-molecule regions before batch assessment",
                 "일괄 평가 전 같은 분자의 겹치는 Region을 넓은 범위로 맞추기"),
        value=True, stylesheets=css,
    )
    self.assessment_form = SubmitForm(
        {"workers": self.assessment_workers, "align_regions": self.align_before_assessment},
        submit_label=tr("Assess models in all cohorts", "모든 코호트 모델 평가"),
        on_submit=self._assess_all, stylesheets=css,
    )
    self.assess_all_button = self.assessment_form.submit_button
    self.accept_all_button = pn.widgets.Button(
        label=tr("Accept recommended models where unambiguous",
                 "명확한 권장 모델만 수락"),
        stylesheets=css,
    )
    self.accept_all_button.on_click(self._accept_all)
    #: What the accept button covers now, from the rule it applies.
    self.accept_scope = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
    #: Below the review: which cohorts the comparison run can fit.
    self.run_readiness = pn.pane.HTML(
        sizing_mode="stretch_width", stylesheets=[*css, theme.AREA_CSS])
    self.models_status = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
    self.decision_list = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
    self.model_tabs = pn.Tabs(sizing_mode="stretch_width", stylesheets=css)
    self.bars["review"] = CohortBar(self, "review", self.model_tabs)
    #: Step 4 as app.py places it: batch controls, open decisions, cohort tabs.
    self.models = pn.Column(
        self.pending_notices[2], self.bars["review"].layout(),
        self.assessment_workers, self.align_before_assessment,
        theme.responsive_row(self.assess_all_button, self.accept_all_button),
        self.accept_scope,
        pn.pane.HTML('<p class="sers-muted-note">' + escape(tr(
            "Each undecided region whose recommended model has no blocking warning is "
            "accepted, region by region. Regions with a blocking warning stay your "
            "decision in the cohort tab.",
            "차단 경고 없는 권장 모델이 있는 미결정 영역을 영역별로 수락합니다. 차단 경고가 "
            "있는 영역은 코호트 탭에서 직접 정하세요.",
        )) + "</p>", sizing_mode="stretch_width", stylesheets=css),
        self.models_status, self.decision_list, self.model_tabs, self.run_readiness,
        sizing_mode="stretch_width", stylesheets=css,
    )
