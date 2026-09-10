import marimo

__generated_with = "0.24.0"
app = marimo.App(width="full", app_title="SERS · marimo")


@app.cell
def _():
    import atexit
    import json
    import os
    from html import escape
    from pathlib import Path

    import marimo as mo

    from sers_core.config import (
        can_accept_recommended_decisions,
        can_iterative_refit_region,
        can_widen_no_eligible_region,
    )
    from sers_core.explorer_redesign import (
        build_staged_candidate_cards,
        build_staged_decision_cards,
        build_staged_assessment_cards,
        build_staged_assessment_table_html,
    )
    from sers_core.gallery_rendering import AnalysisGalleryRegistry, GallerySelection, GALLERY_CATEGORIES
    from sers_core.marimo_workflow import MarimoWorkflow
    from sers_core.marimo_views import raw_preview, gallery_preview
    from sers_core.scenarios import analysis_plan_to_dict
    from sers_core.spot_combination import spot_record_id
    from sers_core.spot_summary import summary_cohort_id, summarize_spots, spot_summary_zip
    from sers_core.spot_summary_ui import summary_preview_png

    project = Path(__file__).resolve().parent
    workflow = MarimoWorkflow()
    atexit.register(workflow.close)
    revision, set_revision = mo.state(0, allow_self_loops=True)
    notice, set_notice = mo.state("")
    data_revision, _set_data_revision = mo.state(0)
    _data_key = [None]

    def sync_revision():
        key = (id(workflow.draft), id(workflow.result), id(workflow.publication_package),
               tuple(id(record) for record in workflow.records))
        if key != _data_key[0]:
            _data_key[0] = key
            _set_data_revision(lambda value: value + 1)
        set_revision(lambda value: value + 1)

    _button_refs = {}

    def action_button(**kwargs):
        button = mo.ui.button(**kwargs)
        _button_refs[kwargs['label']] = button
        return button

    def execute(action, label, *, background=True):
        try:
            if background:
                workflow.start(action, label)
            else:
                action()
            set_notice("")
        except (ValueError, RuntimeError, OSError) as error:
            set_notice(str(error))
        sync_revision()

    def iterative_refit_audit(draft):
        if draft is None:
            return None
        payload = analysis_plan_to_dict(draft)
        iterative = payload.get("preprocessing_provenance", {}).get("iterative_refit")
        regions = iterative.get("regions", {}) if isinstance(iterative, dict) else {}
        completed = {
            region_id: requests
            for region_id, requests in regions.items()
            if any(request.get("attempts") for request in requests)
        }
        if not completed:
            return None
        return {
            "schema": "sers-marimo-iterative-refit-audit/v1",
            "analysis_plan_draft": payload,
        }

    def iterative_refit_summary(audit):
        provenance = audit["analysis_plan_draft"]["preprocessing_provenance"]
        regions = provenance["iterative_refit"]["regions"]
        summaries = []
        for region_id, requests in regions.items():
            attempts = [attempt for request in requests for attempt in request.get("attempts", [])]
            if not attempts:
                continue
            latest = attempts[-1]
            matrices = [
                matrix
                for alternative in latest.get("alternatives", [])
                for matrix in alternative.get("matrices", [])
            ]
            rounds = [matrix.get("optimization_rounds") for matrix in matrices
                      if matrix.get("optimization_rounds") is not None]
            terminations = sorted({str(matrix.get("optimization_termination"))
                                   for matrix in matrices})
            round_text = f"최대 {max(rounds)}라운드" if rounds else "라운드 기록 없음"
            summaries.append(
                f"{region_id}: 결과 {latest.get('outcome')} · 상태 {latest.get('status')} · "
                f"{round_text} · 종료 {', '.join(terminations)}"
            )
        return "\n".join(summaries)

    def iterative_refit_audit_json(audit):
        return json.dumps(audit, ensure_ascii=False, indent=2, allow_nan=False).encode("utf-8")

    return (
        AnalysisGalleryRegistry, GALLERY_CATEGORIES, GallerySelection,
        build_staged_assessment_cards, build_staged_assessment_table_html,
        build_staged_candidate_cards, build_staged_decision_cards,
        can_accept_recommended_decisions, can_iterative_refit_region,
        can_widen_no_eligible_region, action_button, escape, execute, gallery_preview,
        iterative_refit_audit, iterative_refit_audit_json, iterative_refit_summary,
        mo, notice, os, project, raw_preview,
        data_revision, revision, sync_revision, workflow,
        spot_record_id, summary_cohort_id, summarize_spots, spot_summary_zip, summary_preview_png,
    )


@app.cell
def _(mo):
    mo.md("""
    # SERS analysis
    **marimo workspace · 피크 선택에서 Stark slope 검토까지**

    ① 자료·범위 → ② 후보·영역 선택 → ③ 모델 비교 → ④ 최종 분석 → ⑤ 그림·저장

    기존 Tk/Jupyter와 같은 분석 엔진을 사용합니다. 수치 계산은 버튼을 눌러 실행합니다.
    """).style({"border-bottom": "1px solid var(--gray-5)", "padding-bottom": "1rem"})
    return


@app.cell
def _(mo):
    heartbeat = mo.ui.refresh(options=[1, 2, 5], default_interval=1, label="진행 상태 갱신")
    heartbeat
    return (heartbeat,)


@app.cell
def _(heartbeat, sync_revision, workflow):
    heartbeat.value
    if workflow.poll():
        sync_revision()
    return


@app.cell
def _(action_button, execute, mo, notice, revision, workflow):
    revision()
    _message = notice() or workflow.error
    _cancel = action_button(label="분석 취소", disabled=not workflow.busy,
                          on_click=lambda _: execute(workflow.cancel, "취소", background=False))
    _reset = action_button(label="초기화", on_click=lambda _: execute(workflow.reset, "초기화", background=False))
    mo.vstack([
        mo.hstack([mo.md(f"**상태:** {workflow.status}"), _cancel, _reset], justify="start", wrap=True),
        mo.callout(mo.plain_text(_message), kind="danger") if _message else mo.md(""),
    ])
    return


@app.cell
def _(mo, os, project):
    source_form = mo.ui.batch(mo.md("""{source}

{low}

{high}

{baseline}

{endpoint_leveling}

{assessment_fit_attempts}

{assessment_fit_maxfev}"""), {
        "source": mo.ui.text(value=os.environ.get("SERS_DATA_ROOT", str(project / "Data")),
                             label="ASC 파일 또는 폴더 경로", full_width=True),
        "low": mo.ui.number(value=2200, label="탐색 시작 (cm⁻¹)"),
        "high": mo.ui.number(value=2280, label="탐색 끝 (cm⁻¹)"),
        "baseline": mo.ui.dropdown({"arPLS (기본)": "arpls", "Endpoint": "endpoint"},
                                   value="arPLS (기본)", label="배경 보정"),
        "endpoint_leveling": mo.ui.checkbox(
            value=False, label="끝점 기반 선형 기울기 제거 (선택사항 · 강도 정규화 아님)"),
        "assessment_fit_attempts": mo.ui.number(
            value=2, start=1, step=1, label="선별 시작점 수"),
        "assessment_fit_maxfev": mo.ui.number(
            value=1200, start=1, step=1, label="선별 평가 한도"),
    }).form(submit_button_label="설정 적용", show_clear_button=False)
    mo.vstack([mo.md("## 1 · 자료와 분석 범위"), source_form])
    return (source_form,)


@app.cell
def _(action_button, execute, mo, revision, source_form, workflow):
    revision()
    _settings = source_form.value

    def _discover(_, settings=_settings):
        def _action():
            workflow.configure(**settings)
            workflow.discover()
        execute(_action, "자료 불러오기 · 후보 탐색")

    _button = action_button(label="1 · 자료 불러오기 / 후보 탐색", kind="success",
                           disabled=_settings is None or workflow.busy, on_click=_discover)
    mo.vstack([_button, mo.md("설정을 적용한 뒤 후보 탐색을 누르세요. 폴더 아래 ASC 파일을 함께 불러옵니다.")])
    return


@app.cell
def _(data_revision, mo, os, workflow):
    data_revision()
    _records = workflow.records
    _record_options = {f"{index + 1} · {os.path.basename(record.filepath)} · {record.spot_folder}": index
                       for index, record in enumerate(_records)}
    record_select = mo.ui.dropdown(
        _record_options, value=next(iter(_record_options), None),
        label="원 스펙트럼", searchable=True, full_width=True,
    )
    mo.vstack([
        mo.md(f"**불러온 스펙트럼: {len(_records)}개**"),
        mo.accordion({"불러오기 알림": mo.plain_text("\n".join(workflow.warnings))}) if workflow.warnings else mo.md(""),
        record_select if _records else mo.md("자료를 불러오면 원 스펙트럼이 표시됩니다."),
    ])
    return (record_select,)


@app.cell
def _(mo, raw_preview, record_select, revision, workflow):
    revision()
    if workflow.busy:
        _view = mo.md("계산 중에는 원 스펙트럼 미리보기를 잠시 쉽니다.")
    elif record_select.value is not None and workflow.records:
        _record = workflow.records[record_select.value]
        _view = mo.vstack([
            mo.image(raw_preview(_record, workflow.draft), alt="원 스펙트럼과 후보 피크·선택 영역", width="100%"),
            mo.plain_text(_record.filepath),
        ])
    else:
        _view = mo.md("")
    _view
    return


@app.cell
def _(data_revision, mo, summary_cohort_id, workflow):
    data_revision()
    _cohorts = sorted({summary_cohort_id(record) for record in workflow.records})
    mean_cohort = mo.ui.dropdown(
        {cohort: cohort for cohort in _cohorts},
        value=_cohorts[0] if len(_cohorts) == 1 else None,
        label="평균 그림: 동일 실험 폴더", full_width=True,
    )
    mo.vstack([
        mo.md("## SPOT 종합 평균"),
        mo.md("같은 전위에서 SPOT 내부 반복을 먼저 평균하고 SPOT마다 동일 가중을 줍니다. "
              "음영은 SPOT 간 SD이며 SEM·95% CI가 아닙니다. 선택·정규화는 정량 피팅과 분리됩니다."),
        mean_cohort,
    ])
    return (mean_cohort,)


@app.cell
def _(data_revision, mean_cohort, mo, spot_record_id, summary_cohort_id, workflow):
    data_revision()
    mean_records = tuple(record for record in workflow.records
                         if summary_cohort_id(record) == mean_cohort.value)
    _ids = sorted({spot_record_id(record) for record in mean_records})
    mean_spots = mo.ui.table([
        {"spot_id": key, "SPOT": key.rsplit("::", 1)[-1],
         "원 스펙트럼 수": sum(spot_record_id(record) == key for record in mean_records)}
        for key in _ids
    ], selection="multi", initial_selection=list(range(len(_ids))),
       hidden_columns=["spot_id"] if _ids else None, show_data_types=False,
       label="평균할 SPOT 체크 (기본: 전체)")
    mean_spots
    return (mean_records, mean_spots)


@app.cell
def _(mo):
    mean_display = mo.ui.dropdown(
        {"원 강도": "raw", "개별 배경 제거 후 평균": "baseline",
         "끝점 강도 비례 맞춤 (표시 전용)": "endpoint"},
        value="원 강도", label="평균 그림 처리",
    )
    mean_low_target = mo.ui.number(value=300, label="낮은 파수 끝점 목표 강도")
    mean_high_target = mo.ui.number(value=150, label="높은 파수 끝점 목표 강도")
    mean_edge_width = mo.ui.number(value=5, start=0, label="끝점 창 폭 (cm⁻¹; 0=한 점)")
    mean_build = mo.ui.run_button(label="선택한 SPOT 평균 그림 만들기")
    mo.vstack([
        mean_display,
        mo.accordion({"끝점 표시 정규화": mo.vstack([
            mean_low_target, mean_high_target, mean_edge_width,
            mo.md("파수축은 바꾸지 않습니다. 양 끝을 하나의 양의 배율로 맞출 수 없으면 중단합니다."),
        ])}),
        mean_build,
    ])
    return (mean_build, mean_display, mean_edge_width, mean_high_target, mean_low_target)


@app.cell
def _(data_revision, escape, mean_build, mean_display, mean_edge_width, mean_high_target,
      mean_low_target, mean_records, mean_spots, mo, revision, spot_summary_zip,
      summarize_spots, summary_preview_png, workflow):
    data_revision()
    revision()
    _content = mo.md("SPOT과 처리 방식을 선택한 뒤 평균 그림 만들기를 누르세요.")
    if mean_build.value and not workflow.busy:
        try:
            _ids = tuple(row["spot_id"] for row in mean_spots.value)
            _baseline = workflow.draft.acquisition_profile.discovery.baseline if mean_display.value == "baseline" else None
            _targets = (mean_low_target.value, mean_high_target.value) if mean_display.value == "endpoint" else None
            _summary = summarize_spots(
                mean_records, _ids, baseline=_baseline, endpoint_targets=_targets,
                endpoint_window_cm1=mean_edge_width.value,
            )
            _content = mo.vstack([
                mo.image(summary_preview_png(_summary), alt="선택 SPOT 평균과 SPOT 간 SD", width="100%"),
                mo.download(spot_summary_zip(_summary), filename="spot-mean-review.zip",
                            label="PNG·PDF·SVG·CSV·처리 기록 저장"),
                mo.md("미확인 측정 메타데이터: " + ", ".join(_summary.provenance["unverified_metadata"])).style(
                    {"overflow-wrap": "anywhere"}),
            ])
        except (ValueError, RuntimeError, OSError, ImportError) as _error:
            _content = mo.callout(mo.Html(
                '<span style="white-space: pre-wrap; overflow-wrap: anywhere">'
                + escape(str(_error)) + "</span>"), kind="warn")
    _content
    return


@app.cell
def _(build_staged_candidate_cards, data_revision, mo, workflow):
    data_revision()
    _cards = build_staged_candidate_cards(workflow.draft) if workflow.draft else ()
    candidate_table = mo.ui.table([
        {"candidate_id": card.candidate_id, "후보": f"후보 {index + 1}", "중심 (cm⁻¹)": round(card.center_cm1, 3),
         "폭 (cm⁻¹)": round(card.width_cm1, 3), "검출 기록 수": card.support_record_count,
         "전체 기록 수": card.total_record_count, "경고": ", ".join(card.flags)}
        for index, card in enumerate(_cards)
    ], selection="multi", page_size=10, label="피크 후보 선택", show_data_types=False,
       hidden_columns=["candidate_id"] if _cards else None)
    merge_candidates = mo.ui.checkbox(label="선택한 후보를 하나의 다중 피크 영역으로 묶기")
    mo.vstack([mo.md("## 2 · 후보와 피팅 영역"), candidate_table, merge_candidates])
    return (candidate_table, merge_candidates)


@app.cell
def _(action_button, candidate_table, execute, merge_candidates, mo, revision, workflow):
    revision()
    _ids = tuple(row["candidate_id"] for row in candidate_table.value)
    _select = action_button(label="2 · 선택 후보로 영역 지정", disabled=workflow.busy or not _ids,
        on_click=lambda _, ids=_ids, merge=merge_candidates.value: execute(lambda: workflow.select_candidates(ids, merge=merge),
                                  "영역 선택", background=False))
    _regions = workflow.draft.selected_regions if workflow.draft else ()
    mo.vstack([_select, mo.ui.table([
        {"영역": region.region_id, "시작 (cm⁻¹)": region.bounds_cm1[0],
         "끝 (cm⁻¹)": region.bounds_cm1[1], "후보 수": len(region.candidate_ids)}
        for region in _regions
    ], selection=None, label="현재 피팅 영역", show_data_types=False)])
    return


@app.cell
def _(mo):
    fit_padding = mo.ui.number(value=200, start=0, label="선택 피크 바깥 여유 (cm⁻¹)")
    fit_padding
    return (fit_padding,)


@app.cell
def _(action_button, candidate_table, execute, fit_padding, mo, revision, workflow):
    revision()
    _ids = tuple(row["candidate_id"] for row in candidate_table.value)
    _padding = float(fit_padding.value)
    _button = action_button(
        label="선택 피크 + 여유 범위로 global fitting 영역 준비",
        disabled=workflow.busy or not _ids,
        on_click=lambda _, ids=_ids, padding=_padding: execute(
            lambda: workflow.select_padded_candidates(ids, padding),
            "넓은 피팅 영역 선택", background=False),
    )
    mo.vstack([
        _button,
        mo.md("관측된 FWHM 구간에 여유를 더하고 측정 범위에서 자릅니다. "
              "들어온 이웃 피크도 함께 평가합니다. ±200 cm⁻¹는 시작 제안이며 "
              "서로 다른 범위의 AICc를 직접 순위화하지 마세요."),
    ])
    return


@app.cell
def _(mo):
    manual_form = mo.ui.batch(mo.md("""{low}

{high}"""), {
        "low": mo.ui.number(value=2200, label="영역 시작 (cm⁻¹)"),
        "high": mo.ui.number(value=2240, label="영역 끝 (cm⁻¹)"),
    }).form(submit_button_label="수동 범위 준비", show_clear_button=False)
    mo.accordion({"수동 영역 지정": manual_form})
    return (manual_form,)


@app.cell
def _(action_button, execute, manual_form, mo, revision, workflow):
    revision()
    _manual = manual_form.value
    action_button(label="수동 영역 적용", disabled=_manual is None or workflow.busy or workflow.draft is None,
        on_click=lambda _, bounds=_manual: execute(lambda: workflow.select_manual_region(**bounds), "수동 영역", background=False))
    return


@app.cell
def _(action_button, execute, mo, revision, workflow):
    revision()
    _ready = workflow.draft is not None and bool(workflow.draft.selected_regions)
    mo.vstack([
        mo.md("## 3 · 모델 비교와 선택"),
        action_button(label="3 · 모델 적격성 평가", disabled=workflow.busy or not _ready,
                     on_click=lambda _: execute(workflow.assess, "모델 평가")),
    ])
    return


@app.cell
def _(action_button, build_staged_assessment_cards, build_staged_assessment_table_html,
      build_staged_decision_cards, can_accept_recommended_decisions,
      can_iterative_refit_region, can_widen_no_eligible_region, execute,
      iterative_refit_audit, iterative_refit_audit_json, iterative_refit_summary,
      mo, revision, workflow):
    revision()
    _draft = workflow.draft
    _decisions = build_staged_decision_cards(_draft) if _draft else ()
    _assessments = build_staged_assessment_cards(_draft) if _draft else ()
    _parts = [mo.Html(build_staged_assessment_table_html(_assessments, _decisions))] if _assessments else []
    if _decisions:
        _parts.append(mo.md("모델 확정 시 선택한 모델과 명시적 사용자 선택 기록이 저장됩니다."))
    for _card in _decisions:
        _choices = {}
        for _choice in _card.eligible_choices:
            _name = f"{_choice.family} · {_choice.component_count}개 성분"
            _choices[_name] = _choice
        _chosen = _card.decision.choice if _card.decision else _card.recommendation
        _default = next((label for label, choice in _choices.items() if choice == _chosen), None)
        _control = mo.ui.dropdown(_choices, value=_default, label=f"{_card.region_id} · 적격 모델", full_width=True)

        def _save(_, control=_control, region_id=_card.region_id):
            if control.value is not None:
                execute(lambda: workflow.decide(region_id, control.value), "모델 선택", background=False)

        _parts.append(mo.hstack([
            _control,
            action_button(label=f"모델 확정 · {_card.region_id}", on_click=_save,
                         disabled=workflow.busy or not _choices),
            action_button(label=f"반복 피팅 · {_card.region_id}",
                         disabled=workflow.busy or not can_iterative_refit_region(_draft, _card.region_id),
                         on_click=lambda _, region_id=_card.region_id: execute(
                             lambda: workflow.refit_region(region_id), "반복 피팅")),
            action_button(label=f"범위 확장 후 재평가 · {_card.region_id}",
                         disabled=workflow.busy or not can_widen_no_eligible_region(_draft, _card.region_id),
                         on_click=lambda _, region_id=_card.region_id: execute(lambda: workflow.widen_region(region_id), "범위 확장 · 재평가")),
        ], wrap=True))
    _audit = iterative_refit_audit(_draft)
    if _audit is not None:
        _audit_json = iterative_refit_audit_json(_audit)
        _parts.append(mo.callout(mo.plain_text(iterative_refit_summary(_audit)), kind="info"))
        _parts.append(mo.accordion({
            "반복 피팅 전체 이력": mo.plain_text(_audit_json.decode("utf-8")),
        }))
        _parts.append(mo.download(
            _audit_json,
            filename="sers-iterative-refit-audit.json",
            mimetype="application/json",
            label="반복 피팅 이력 JSON 저장",
        ))
    _parts.append(action_button(label="권장 모델 모두 수락", disabled=workflow.busy or _draft is None or not can_accept_recommended_decisions(_draft),
                              on_click=lambda _: execute(workflow.accept_recommendations, "권장 모델 수락", background=False)))
    mo.vstack(_parts)
    return


@app.cell
def _(action_button, execute, mo, revision, workflow):
    revision()
    _draft = workflow.draft
    _ready = (_draft is not None and bool(_draft.selected_regions)
              and len(_draft.partial_decisions) == len(_draft.selected_regions))
    mo.vstack([
        mo.md("## 4 · 최종 분석"),
        action_button(label="4 · 최종 분석 실행", kind="success", disabled=workflow.busy or not _ready,
                     on_click=lambda _: execute(workflow.run_final, "최종 피팅 · 기울기 분석")),
        mo.md("선택한 모든 영역의 적격 모델을 확정해야 실행할 수 있습니다."),
    ])
    return


@app.cell
def _(AnalysisGalleryRegistry, data_revision, mo, workflow):
    data_revision()
    if workflow.result is not None and workflow.result.plan is not None and workflow.result.draft is None:
        _package = workflow.publication_package
        registry = AnalysisGalleryRegistry(workflow.result,
            publication_context=_package.context if _package is not None else None)
        _summary = f"**최종 결과:** {len(workflow.result.raw_records)}개 스펙트럼 · {sum(len(region.fits) for region in workflow.result.region_results)}개 피팅"
    else:
        registry = None
        _summary = "최종 분석을 완료하면 피팅·잔차·전위별 변화·출판 검토 그림이 표시됩니다."
    mo.vstack([mo.md("## 5 · 결과와 출판 검토"), mo.md(_summary),
        mo.callout("기울기는 선택한 전위 구간의 경험적 결과입니다. 조건부 피팅 오차, 독립 실험 재현성, 분석 선택의 민감도를 구분해 해석하세요.", kind="info")])
    return (registry,)


@app.cell
def _(GALLERY_CATEGORIES, mo, registry):
    _regions = {label: key for key, label in registry.region_labels.items()} if registry else {}
    gallery_region = mo.ui.dropdown(_regions, value=next(iter(_regions), None), label="결과 영역")
    gallery_category = mo.ui.dropdown({label: key for key, label in GALLERY_CATEGORIES},
                                     value="Fit quality", label="그림 종류")
    mo.hstack([gallery_region, gallery_category], justify="start", wrap=True) if registry else mo.md("")
    return (gallery_category, gallery_region)


@app.cell
def _(gallery_category, gallery_region, mo, registry):
    _options = registry.choices(gallery_category.value, gallery_region.value) if registry and gallery_region.value else ()
    _figures = {label: name for name, label in _options}
    gallery_figure = mo.ui.dropdown(_figures, value=next(iter(_figures), None), label="그림", full_width=True)
    gallery_spot = mo.ui.dropdown({"전체 spot": None, **{spot: spot for spot in registry.spots(gallery_region.value)}} if registry and gallery_region.value else {},
                                 value="전체 spot" if registry and gallery_region.value else None, label="Spot")
    mo.hstack([gallery_figure, gallery_spot], wrap=True) if registry else mo.md("")
    return (gallery_figure, gallery_spot)


@app.cell
def _(gallery_region, gallery_spot, mo, registry):
    _voltages = registry.voltages(gallery_region.value, gallery_spot.value) if registry and gallery_region.value else ()
    gallery_voltage = mo.ui.dropdown({"전체 전위": None, **{f"{value:g} V": value for value in _voltages}}, value="전체 전위", label="전위")
    gallery_voltage if registry else mo.md("")
    return (gallery_voltage,)


@app.cell
def _(GallerySelection, gallery_category, gallery_figure, gallery_preview,
      gallery_region, gallery_spot, gallery_voltage, mo, registry, revision, workflow):
    revision()
    if workflow.busy:
        _content = mo.md("계산 중에는 결과 그림 미리보기를 잠시 쉽니다.")
    elif registry and gallery_region.value and gallery_figure.value:
        try:
            _selection = GallerySelection(gallery_region.value, gallery_category.value, gallery_figure.value,
                                          gallery_spot.value, gallery_voltage.value)
            _png, _caption = gallery_preview(registry, _selection)
            _content = mo.vstack([mo.image(_png, alt="선택한 분석 결과 그림", width="100%"),
                                  mo.md(_caption),
                                  mo.download(_png, filename="sers-preview.png", label="그림 PNG 다운로드")])
        except (ValueError, RuntimeError) as _error:
            _content = mo.callout(mo.plain_text(str(_error)), kind="warn")
    else:
        _content = mo.md("")
    _content
    return


@app.cell
def _(mo, project):
    export_path = mo.ui.text(value=str(project / "output" / "marimo-result"), label="새 저장 폴더", full_width=True)
    mo.vstack([export_path, mo.md("각 내보내기에는 새 폴더 이름을 지정하세요. 출판 패키지는 민감도 재피팅을 포함하여 시간이 더 걸릴 수 있습니다.")])
    return (export_path,)


@app.cell
def _(action_button, execute, export_path, mo, revision, workflow):
    revision()
    _disabled = (workflow.busy or workflow.result is None
                 or workflow.result.plan is None or workflow.result.draft is not None)
    mo.vstack([
        mo.hstack([
            action_button(label="분석 결과 저장", disabled=_disabled,
                         on_click=lambda _: execute(lambda: workflow.export_result(export_path.value), "결과 저장")),
            action_button(label="출판 패키지 저장", disabled=_disabled,
                         on_click=lambda _: execute(lambda: workflow.export_publication(export_path.value), "출판 패키지 · 민감도 분석")),
        ], justify="start", wrap=True),
        mo.plain_text(str(workflow.last_export)) if workflow.last_export else mo.md(""),
        mo.plain_text(str(workflow.publication_package.output_dir)) if workflow.publication_package else mo.md(""),
    ])
    return


if __name__ == "__main__":
    app.run()
