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
    from sers_core import marimo_ux as ux
    from sers_core.marimo_potential_response_form import (
        POTENTIAL_RESPONSE_FORM_SCHEMA,
        new_potential_response_form,
        parse_potential_response_form,
        potential_response_form_from_settings,
    )
    from sers_core.marimo_workflow import MarimoWorkflow
    from sers_core.marimo_views import gallery_preview, potential_raw_preview, raw_preview
    from sers_core.scenarios import analysis_plan_to_dict
    from sers_core.spot_combination import spot_record_id
    from sers_core.spot_summary import summarize_spots, spot_summary_zip
    from sers_core.spot_summary_ui import summary_preview_png

    project = Path(__file__).resolve().parent
    data_root = Path(os.environ.get("SERS_DATA_ROOT", str(project / "Data")))
    browse_root = str(data_root if data_root.exists() else project)
    workflow = MarimoWorkflow()
    atexit.register(workflow.close)

    # Separate render domains: a staged update must not recreate the C role
    # form, and polling must not regenerate result figures.
    ui_revision, _set_ui_revision = mo.state(0, allow_self_loops=True)
    staged_revision, _set_staged_revision = mo.state(0, allow_self_loops=True)
    potential_input_revision, _set_input_revision = mo.state(0, allow_self_loops=True)
    potential_review_revision, _set_review_revision = mo.state(0, allow_self_loops=True)
    potential_result_revision, _set_result_revision = mo.state(0, allow_self_loops=True)
    potential_hydration_revision, _set_hydration_revision = mo.state(
        0, allow_self_loops=True)
    notice, set_notice = mo.state("")
    _domain_keys = {"ui": None, "staged": None, "input": None, "review": None,
                    "result": None}

    def request_hydration():
        """Rebuild the guided controls from the currently applied settings."""
        _set_hydration_revision(lambda value: value + 1)

    def _identity(value):
        if value is None or isinstance(value, (bool, int, float, str)):
            return value
        return id(value)

    def _bump(domain, key, setter):
        if _domain_keys[domain] != key:
            _domain_keys[domain] = key
            setter(lambda value: value + 1)

    def sync_revision():
        _bump("ui", (workflow.status, workflow.error, workflow.busy,
                     workflow.potential_form_blocked), _set_ui_revision)
        _bump("staged", (
            _identity(workflow.draft), _identity(workflow.result),
            _identity(workflow.publication_package), _identity(workflow.last_export),
            tuple(_identity(record) for record in workflow.records),
            _identity(workflow.native_admission), workflow.native_cohort_id,
        ), _set_staged_revision)
        # Creator key: the reviewed input identity and the task-local intake
        # choice only.  Applying settings or approving must not move it, or the
        # guided role rows would be rebuilt blank.
        _bump("input", ux.potential_input_key(workflow), _set_input_revision)
        _bump("review", (
            _identity(workflow.potential_review), _identity(workflow.potential_settings),
            workflow.potential_approved,
        ), _set_review_revision)
        _bump("result", (_identity(workflow.potential_result),
                         _identity(workflow.potential_last_export)), _set_result_revision)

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
        except (ValueError, RuntimeError, OSError, TypeError, KeyError) as error:
            set_notice(f"{label}: {error}")
        sync_revision()

    def blocked(reason, content):
        """Render one action with the explicit reason it is unavailable."""
        if reason is None:
            return content
        return mo.vstack([content, mo.Html(
            f'<span class="sers-blocked">{escape(reason)}</span>')])

    def evidence(text):
        return mo.Html(f'<div class="sers-evidence">{escape(str(text))}</div>')

    def card(title, body, *, overline=""):
        head = [mo.Html(f'<span class="sers-overline">{escape(overline)}</span>')] if overline else []
        return mo.vstack([*head, mo.md(f"### {title}"), *body])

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
        AnalysisGalleryRegistry, GALLERY_CATEGORIES, GallerySelection, Path,
        POTENTIAL_RESPONSE_FORM_SCHEMA, action_button, blocked, browse_root,
        build_staged_assessment_cards, build_staged_assessment_table_html,
        build_staged_candidate_cards, build_staged_decision_cards,
        can_accept_recommended_decisions, can_iterative_refit_region,
        can_widen_no_eligible_region, card, escape, evidence, execute,
        gallery_preview, iterative_refit_audit, iterative_refit_audit_json,
        iterative_refit_summary, json, mo, new_potential_response_form, notice, os,
        parse_potential_response_form, potential_hydration_revision,
        potential_input_revision, potential_raw_preview,
        potential_response_form_from_settings, potential_result_revision,
        potential_review_revision, project, raw_preview, request_hydration,
        spot_record_id, spot_summary_zip, staged_revision, summarize_spots,
        summary_preview_png, sync_revision, ui_revision, ux, workflow,
    )


@app.cell
def _(mo, ux):
    mo.vstack([
        mo.Html(ux.design_tokens_css()),
        mo.md("""
    # SERS analysis
    **marimo workspace · 피크 선택에서 Stark slope 검토, 관측 전위 응답까지**

    작업 공간 **A 피크 분석** · **B SPOT 요약** · **C 관측 전위 응답**을 위에서 고르세요.
    작업 공간·단계·고급 설정 전환은 화면 구성만 바꾸며 입력값·결과·승인 상태를 지우지 않습니다.
    수치 계산은 항상 명시적인 버튼으로만 실행합니다.
        """).style({"border-bottom": "1px solid var(--sers-border)",
                    "padding-bottom": "var(--sers-space-4)"}),
    ])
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
def _(action_button, execute, mo, notice, ui_revision, workflow):
    ui_revision()
    _message = notice() or workflow.error
    _cancel = action_button(label="분석 취소", disabled=not workflow.busy,
                            on_click=lambda _: execute(workflow.cancel, "취소", background=False))
    _reset = action_button(label="초기화",
                           on_click=lambda _: execute(workflow.reset, "초기화", background=False))
    mo.vstack([
        mo.hstack([mo.md("**최근 동작:**"), mo.plain_text(workflow.status), _cancel, _reset],
                  justify="start", wrap=True),
        mo.callout(mo.plain_text(_message), kind="danger") if _message else mo.md(""),
    ])
    return


@app.cell
def _(mo):
    # View-only selectors.  They never enter a workflow call, a hash, or a
    # creator dependency, so switching them cannot recreate an entered form.
    workspace = mo.ui.radio(
        {"A · 피크 분석": "A", "B · SPOT 요약": "B", "C · 관측 전위 응답": "C"},
        value="A · 피크 분석", label="작업 공간", inline=True,
    )
    stage = mo.ui.radio(
        {"전체": "all", "① 자료·범위": "1", "② 후보·영역": "2", "③ 모델": "3",
         "④ 최종 분석": "4", "⑤ 결과·저장": "5"},
        value="전체", label="A 단계 보기", inline=True,
    )
    advanced = mo.ui.switch(value=False, label="고급 설정 표시")
    mo.vstack([workspace, mo.hstack([stage, advanced], justify="start", wrap=True)])
    return advanced, stage, workspace


@app.cell
def _(browse_root, mo, os, project):
    # Stable creator: intake controls are never recreated by polling or by a
    # workspace/stage change.  The file browser reads the server's local disk;
    # it is not a browser upload.
    source_browser = mo.ui.file_browser(
        initial_path=browse_root, selection_mode="all", multiple=False,
        restrict_navigation=False, label="서버 로컬 ASC 파일/폴더 선택 (하나만 체크 · 업로드 아님)",
    )
    source_form = mo.ui.batch(mo.md("""{source_mode}

{source}

{browse}

{low}

{high}

{baseline}

{endpoint_leveling}

<details>
<summary>고급 · 선별 계산량 (기본값 유지)</summary>

{assessment_fit_attempts}

{assessment_fit_maxfev}

</details>"""), {
        "source_mode": mo.ui.radio(ux.SOURCE_MODES, value="직접 입력 경로",
                                   inline=True, label="source 입력 방식"),
        "source": mo.ui.text(value=os.environ.get("SERS_DATA_ROOT", str(project / "Data")),
                             label="ASC 파일 또는 폴더 경로 (서버 로컬)", full_width=True),
        "browse": source_browser,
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
    }).form(submit_button_label="설정 적용 · 자료 불러오기", show_clear_button=False)
    return source_browser, source_form


@app.cell
def _(execute, source_form, ux, workflow):
    # One explicit submit applies the source/settings and loads the native
    # admission ledger.  A/B share it; only A discovers candidates afterwards.
    _values = source_form.value
    if _values is not None:
        _selection = ux.source_selection(_values)
        _settings = {
            "source": _selection["path"],
            "low": _values["low"],
            "high": _values["high"],
            "baseline": _values["baseline"],
            "endpoint_leveling": _values["endpoint_leveling"],
            "assessment_fit_attempts": _values["assessment_fit_attempts"],
            "assessment_fit_maxfev": _values["assessment_fit_maxfev"],
        }

        def _apply_source(settings=_settings, selection=_selection):
            if selection["error"] is not None:
                raise ValueError(selection["error"])
            workflow.configure(**settings)
            workflow.load_native_records()

        execute(_apply_source, "자료 불러오기 (admission ledger)")
    return


@app.cell
def _(card, evidence, mo, source_form, staged_revision, ux, workflow):
    staged_revision()
    _values = source_form.value
    _admission = workflow.native_admission
    _rows = ux.admission_ledger_rows(_admission)
    _counts = ux.admission_counts(_admission)
    _selection = ux.source_selection(_values) if _values else None
    _submitted = _selection["path"] if _selection else ""
    _loaded = workflow.config.base_dir if workflow.config is not None else ""
    # The typed path and the stored resolved path differ textually (slashes,
    # case, trailing separator) for the same source; compare resolved paths.
    _pending = bool(_submitted) and not ux.same_source(_submitted, _loaded)
    _state = ((_selection["error"] if _selection and _selection["error"] else None)
              or ("적용 대기: 제출한 경로가 아직 반영되지 않았습니다." if _pending
                  else ("불러온 자료 없음" if not _loaded else f"적용됨: {_loaded}")))
    _warnings = tuple(workflow.warnings)
    _digest = ux.warning_digest(_warnings)
    _parts = [
        mo.plain_text(_state),
        evidence(
            (f"입력 방식: {_selection['origin']} · 제출 경로: {_submitted or '없음'} · "
             if _selection else "")
            + f"discovered {_counts['discovered']} · admitted {_counts['admitted']} · "
            f"excluded {_counts['excluded']} · 완전 admission {'예' if _counts['complete'] else '아니오'}"
        ),
        mo.ui.table(list(_rows), selection=None, page_size=10, show_data_types=False,
                    label="Admission ledger (파일 · 코호트 · SPOT · 전위 · 관측 범위 cm⁻¹ · 메타데이터 · 제외 사유)")
        if _rows else mo.md("자료를 불러오면 admission ledger가 표시됩니다."),
    ]
    if _warnings:
        # Every warning stays visible; only each verbose tail is folded away.
        _parts.append(mo.callout(mo.plain_text(
            f"불러오기 경고 {_digest['count']}건\n" + "\n".join(_digest["headlines"])),
            kind="warn"))
        if _digest["abbreviated"]:
            _parts.append(mo.accordion({
                f"불러오기 경고 상세 {_digest['count']}건": mo.plain_text("\n".join(_warnings))}))
    view_intake = card("1 · 자료와 분석 범위 (A·B 공통)", [source_form, *_parts],
                       overline="intake · server local")
    return (view_intake,)


@app.cell
def _(mo, staged_revision, ux, workflow):
    staged_revision()
    _admission = workflow.native_admission
    _records = _admission.records if _admission is not None else ()
    _choices = ux.cohort_choices(_records)
    _available = tuple(workflow.native_cohorts) or _choices["ids"]
    _labels = {label: cohort for label, cohort in _choices["labels"].items()
               if cohort in set(_available)}
    _labels = _labels or {cohort: cohort for cohort in _available}
    _current = workflow.native_cohort_id
    _default = next((label for label, cohort in _labels.items() if cohort == _current), None)
    if _default is None and len(_labels) == 1:
        _default = next(iter(_labels))
    native_cohort = mo.ui.dropdown(
        _labels, value=_default, label="실험 폴더(cohort) 선택", full_width=True,
    )
    cohort_is_mixed = len(_labels) > 1
    return cohort_is_mixed, native_cohort


@app.cell
def _(action_button, blocked, card, cohort_is_mixed, evidence, execute, mo,
      native_cohort, spot_record_id, staged_revision, ui_revision, ux, workflow):
    staged_revision()
    ui_revision()
    _selected = workflow.native_cohort_id
    _admission = workflow.native_admission
    _reason = ("계산이 끝난 뒤 선택할 수 있습니다." if workflow.busy
               else ("먼저 자료를 불러오세요." if _admission is None
                     else ("코호트를 고르세요." if native_cohort.value is None else None)))
    _select = action_button(
        label="선택한 코호트 적용", kind="success", disabled=_reason is not None,
        on_click=lambda _: execute(
            lambda: workflow.select_native_cohort(native_cohort.value),
            "코호트 선택", background=False),
    )
    _rows = ux.spot_rows(workflow.records, spot_record_id)
    _metals = ux.metal_groups(workflow.records)
    _voltages = ux.voltage_ledger(workflow.records)
    _coverage = ux.common_coverage(workflow.records)
    _parts = [
        native_cohort,
        blocked(_reason, _select),
        mo.callout(mo.plain_text(
            "여러 실험 폴더가 섞여 있습니다. 하나를 명시적으로 선택해야 하며 자동으로 합치지 않습니다."),
            kind="warn") if cohort_is_mixed and _selected is None else mo.md(""),
        evidence(
            f"선택된 cohort: {_selected or '없음'} · 기록 {len(workflow.records)}개 · "
            f"SPOT {len(_rows)}개 · 인가 전위 {', '.join(_voltages['applied']) or '없음'} "
            f"({_voltages['applied_records']}개 기록) · OCV "
            f"{', '.join(_voltages['ocv']) or '없음'} ({_voltages['ocv_records']}개 기록) · "
            + (f"공통 관측 범위 {_coverage[0]:g}–{_coverage[1]:g} cm⁻¹"
               if _coverage else "공통 관측 범위 없음 (파일마다 측정 구간이 다릅니다)")),
        mo.ui.table(list(_rows), selection=None, show_data_types=False,
                    label="선택 cohort의 SPOT (식별 전용)") if _rows else mo.md(""),
        mo.ui.table([{**row, "coverage_cm1": f"{row['coverage_cm1'][0]:g}–{row['coverage_cm1'][1]:g}"}
                     for row in _metals], selection=None, show_data_types=False,
                    label="금속(Au/Ag)별 기록 수와 관측 범위 (cm⁻¹)") if len(_metals) > 1 else mo.md(""),
    ]
    view_cohort = card("코호트 선택 (A·B 공통)", _parts, overline="explicit cohort")
    return (view_cohort,)


@app.cell
def _(action_button, blocked, card, execute, mo, staged_revision, ui_revision, ux, workflow):
    staged_revision()
    ui_revision()
    _reason = ux.discover_blocked_reason(busy=workflow.busy,
                                         admission=workflow.native_admission,
                                         cohort_id=workflow.native_cohort_id)
    _discover = action_button(
        label="2 · 선택 코호트에서 후보 탐색", kind="success", disabled=_reason is not None,
        on_click=lambda _: execute(workflow.discover, "후보 탐색"),
    )
    view_discover = card("후보 탐색 (A 전용)", [
        blocked(_reason, _discover),
        mo.md("B(SPOT 요약)는 후보 탐색 없이 위의 불러오기·코호트 선택만 사용합니다."),
    ], overline="A only")
    return (view_discover,)


@app.cell
def _(mo, os, staged_revision, workflow):
    staged_revision()
    _records = workflow.records
    _options = {f"{index + 1} · {record.metadata['voltage_label']} · "
                f"{os.path.basename(record.filepath)} · {record.spot_folder}": index
                for index, record in enumerate(_records)}
    record_select = mo.ui.dropdown(
        _options, value=next(iter(_options), None),
        label="원 스펙트럼", searchable=True, full_width=True,
    )
    return (record_select,)


@app.cell
def _(build_staged_candidate_cards, mo, staged_revision, workflow):
    staged_revision()
    _cards = build_staged_candidate_cards(workflow.draft) if workflow.draft else ()
    candidate_table = mo.ui.table([
        {"candidate_id": _row.candidate_id, "후보": f"후보 {index + 1}",
         "중심 (cm⁻¹)": round(_row.center_cm1, 3), "폭 (cm⁻¹)": round(_row.width_cm1, 3),
         "검출 기록 수": _row.support_record_count, "전체 기록 수": _row.total_record_count,
         "경고": ", ".join(_row.flags)}
        for index, _row in enumerate(_cards)
    ], selection="multi", page_size=10, label="피크 후보 선택 (선택 항목은 아래 원 스펙트럼에 표시)",
       show_data_types=False, hidden_columns=["candidate_id"] if _cards else None)
    candidate_centers = {_row.candidate_id: _row.center_cm1 for _row in _cards}
    return candidate_centers, candidate_table


@app.cell
def _(candidate_centers, candidate_table, card, mo, raw_preview, record_select,
      staged_revision, workflow):
    staged_revision()
    _selected = tuple(candidate_centers[row["candidate_id"]]
                      for row in candidate_table.value
                      if row["candidate_id"] in candidate_centers)
    if record_select.value is not None and workflow.records:
        _record = workflow.records[record_select.value]
        _body = [
            mo.image(raw_preview(_record, workflow.draft, selected_centers=_selected),
                     alt="원 스펙트럼 · 후보 피크 · 선택 위치", width="100%"),
            mo.plain_text(_record.filepath),
            mo.md(f"선택 후보 {len(_selected)}개의 중심을 진한 세로선으로 표시합니다. "
                  "가로축 cm⁻¹, 세로축 native counts."),
        ]
    else:
        _body = [mo.md("자료를 불러오고 코호트를 선택하면 원 스펙트럼이 표시됩니다.")]
    view_records = card("원 스펙트럼 검토", [record_select, *_body], overline="raw preview")
    return (view_records,)


@app.cell
def _(mo):
    merge_candidates = mo.ui.checkbox(label="선택한 후보를 하나의 다중 피크 영역으로 묶기")
    fit_padding = mo.ui.number(value=200, start=0, label="선택 피크 바깥 여유 (cm⁻¹)")
    manual_form = mo.ui.batch(mo.md("""{low}

{high}"""), {
        "low": mo.ui.number(value=2200, label="영역 시작 (cm⁻¹)"),
        "high": mo.ui.number(value=2240, label="영역 끝 (cm⁻¹)"),
    }).form(submit_button_label="수동 범위 준비", show_clear_button=False)
    return fit_padding, manual_form, merge_candidates


@app.cell
def _(action_button, blocked, candidate_table, card, execute, fit_padding, manual_form,
      merge_candidates, mo, staged_revision, ui_revision, workflow):
    staged_revision()
    ui_revision()
    _ids = tuple(row["candidate_id"] for row in candidate_table.value)
    _reason = ("계산이 끝난 뒤 영역을 지정할 수 있습니다." if workflow.busy
               else ("후보를 먼저 선택하세요." if not _ids else None))
    _select = action_button(
        label="2 · 선택 후보로 영역 지정", disabled=_reason is not None,
        on_click=lambda _, ids=_ids, merge=merge_candidates.value: execute(
            lambda: workflow.select_candidates(ids, merge=merge), "영역 선택", background=False),
    )
    _padded = action_button(
        label="선택 피크 + 여유 범위로 global fitting 영역 준비", disabled=_reason is not None,
        on_click=lambda _, ids=_ids, padding=float(fit_padding.value): execute(
            lambda: workflow.select_padded_candidates(ids, padding),
            "넓은 피팅 영역 선택", background=False),
    )
    _manual = manual_form.value
    _manual_reason = ("계산이 끝난 뒤 적용할 수 있습니다." if workflow.busy
                      else ("수동 범위를 제출하세요." if _manual is None
                            else ("먼저 자료를 불러오세요." if workflow.draft is None else None)))
    _manual_button = action_button(
        label="수동 영역 적용", disabled=_manual_reason is not None,
        on_click=lambda _, bounds=_manual: execute(
            lambda: workflow.select_manual_region(**bounds), "수동 영역", background=False),
    )
    _regions = workflow.draft.selected_regions if workflow.draft else ()
    view_regions = card("2 · 후보와 피팅 영역", [
        candidate_table, merge_candidates, blocked(_reason, _select),
        fit_padding, blocked(_reason, _padded),
        mo.md("관측된 FWHM 구간에 여유를 더하고 측정 범위에서 자릅니다. 들어온 이웃 피크도 함께 "
              "평가합니다. ±200 cm⁻¹는 시작 제안이며 서로 다른 범위의 AICc를 직접 순위화하지 마세요."),
        mo.accordion({"수동 영역 지정": mo.vstack([manual_form, blocked(_manual_reason, _manual_button)])}),
        mo.ui.table([
            {"영역": region.region_id, "시작 (cm⁻¹)": region.bounds_cm1[0],
             "끝 (cm⁻¹)": region.bounds_cm1[1], "후보 수": len(region.candidate_ids)}
            for region in _regions
        ], selection=None, label="현재 피팅 영역", show_data_types=False),
    ], overline="candidates · regions")
    return (view_regions,)


@app.cell
def _(action_button, blocked, build_staged_assessment_cards,
      build_staged_assessment_table_html, build_staged_decision_cards,
      can_accept_recommended_decisions, can_iterative_refit_region,
      can_widen_no_eligible_region, card, execute, iterative_refit_audit,
      iterative_refit_audit_json, iterative_refit_summary, mo, staged_revision,
      ui_revision, workflow):
    staged_revision()
    ui_revision()
    _draft = workflow.draft
    _ready = _draft is not None and bool(_draft.selected_regions)
    _assess_reason = ("계산이 끝난 뒤 평가할 수 있습니다." if workflow.busy
                      else ("먼저 피팅 영역을 지정하세요." if not _ready else None))
    _decisions = build_staged_decision_cards(_draft) if _draft else ()
    _assessments = build_staged_assessment_cards(_draft) if _draft else ()
    _compact = []
    _parts = [blocked(_assess_reason, action_button(
        label="3 · 모델 적격성 평가", kind="success", disabled=_assess_reason is not None,
        on_click=lambda _: execute(workflow.assess, "모델 평가")))]
    for _card in _decisions:
        _choices = {f"{choice.family} · {choice.component_count}개 성분": choice
                    for choice in _card.eligible_choices}
        _chosen = _card.decision.choice if _card.decision else None
        _recommended = _card.recommendation
        _default = next((label for label, choice in _choices.items()
                         if choice == (_chosen if _chosen is not None else _recommended)), None)
        _compact.append({
            "영역": _card.region_id,
            "적격 모델": len(_choices),
            "권장": next((label for label, choice in _choices.items()
                         if choice == _recommended), "없음"),
            "확정": next((label for label, choice in _choices.items()
                         if choice == _chosen), "미확정"),
        })
        _control = mo.ui.dropdown(_choices, value=_default,
                                  label=f"{_card.region_id} · 적격 모델", full_width=True)

        def _save(_, control=_control, region_id=_card.region_id):
            if control.value is not None:
                execute(lambda: workflow.decide(region_id, control.value),
                        "모델 선택", background=False)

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
                          on_click=lambda _, region_id=_card.region_id: execute(
                              lambda: workflow.widen_region(region_id), "범위 확장 · 재평가")),
        ], wrap=True))
    if _compact:
        _parts.insert(1, mo.ui.table(_compact, selection=None, show_data_types=False,
                                     label="영역별 적격 · 권장 · 확정 모델"))
        _parts.insert(2, mo.md("적격 모델이 없으면 반복 피팅으로 같은 범위·후보를 유지한 채 "
                               "재평가하고, 그래도 없을 때만 범위 확장을 사용합니다."))
    if _assessments:
        _parts.append(mo.accordion({
            "모델 평가 상세 (근거 표)": mo.Html(build_staged_assessment_table_html(_assessments, _decisions)),
        }))
    _audit = iterative_refit_audit(_draft)
    if _audit is not None:
        _audit_json = iterative_refit_audit_json(_audit)
        _parts.append(mo.callout(mo.plain_text(iterative_refit_summary(_audit)), kind="info"))
        _parts.append(mo.accordion({"반복 피팅 전체 이력": mo.plain_text(_audit_json.decode("utf-8"))}))
        _parts.append(mo.download(_audit_json, filename="sers-iterative-refit-audit.json",
                                  mimetype="application/json", label="반복 피팅 이력 JSON 저장"))
    _parts.append(action_button(
        label="권장 모델 모두 수락",
        disabled=workflow.busy or _draft is None or not can_accept_recommended_decisions(_draft),
        on_click=lambda _: execute(workflow.accept_recommendations, "권장 모델 수락", background=False)))
    view_models = card("3 · 모델 비교와 선택", _parts, overline="eligibility · decision")
    return (view_models,)


@app.cell
def _(action_button, blocked, card, execute, mo, staged_revision, ui_revision, workflow):
    staged_revision()
    ui_revision()
    _draft = workflow.draft
    _ready = (_draft is not None and bool(_draft.selected_regions)
              and len(_draft.partial_decisions) == len(_draft.selected_regions))
    _reason = ("계산이 끝난 뒤 실행할 수 있습니다." if workflow.busy
               else ("선택한 모든 영역의 적격 모델을 확정해야 실행할 수 있습니다." if not _ready else None))
    view_final = card("4 · 최종 분석", [
        blocked(_reason, action_button(
            label="4 · 최종 분석 실행", kind="success", disabled=_reason is not None,
            on_click=lambda _: execute(workflow.run_final, "최종 피팅 · 기울기 분석"))),
        mo.md("최종 분석은 staged 피팅과 공분산 기반 기울기 분석을 실행합니다."),
    ], overline="final run")
    return (view_final,)


@app.cell
def _(AnalysisGalleryRegistry, staged_revision, workflow):
    staged_revision()
    if workflow.result is not None and workflow.result.plan is not None and workflow.result.draft is None:
        _package = workflow.publication_package
        registry = AnalysisGalleryRegistry(
            workflow.result,
            publication_context=_package.context if _package is not None else None)
        result_summary = (f"{len(workflow.result.raw_records)}개 스펙트럼 · "
                          f"{sum(len(region.fits) for region in workflow.result.region_results)}개 피팅")
    else:
        registry = None
        result_summary = "최종 분석을 완료하면 피팅·잔차·전위별 변화·출판 검토 그림이 표시됩니다."
    return registry, result_summary


@app.cell
def _(GALLERY_CATEGORIES, mo, registry):
    _regions = {label: key for key, label in registry.region_labels.items()} if registry else {}
    gallery_region = mo.ui.dropdown(_regions, value=next(iter(_regions), None), label="결과 영역")
    gallery_category = mo.ui.dropdown({label: key for key, label in GALLERY_CATEGORIES},
                                      value="Fit quality", label="그림 종류")
    return gallery_category, gallery_region


@app.cell
def _(gallery_category, gallery_region, mo, registry):
    _options = registry.choices(gallery_category.value, gallery_region.value) if registry and gallery_region.value else ()
    _figures = {label: name for name, label in _options}
    gallery_figure = mo.ui.dropdown(_figures, value=next(iter(_figures), None),
                                    label="그림", full_width=True)
    gallery_spot = mo.ui.dropdown(
        {"전체 spot": None, **{spot: spot for spot in registry.spots(gallery_region.value)}}
        if registry and gallery_region.value else {},
        value="전체 spot" if registry and gallery_region.value else None, label="Spot")
    return gallery_figure, gallery_spot


@app.cell
def _(gallery_region, gallery_spot, mo, registry):
    _voltages = registry.voltages(gallery_region.value, gallery_spot.value) if registry and gallery_region.value else ()
    gallery_voltage = mo.ui.dropdown({"전체 전위": None, **{f"{value:g} V": value for value in _voltages}},
                                     value="전체 전위", label="전위 (V)")
    return (gallery_voltage,)


@app.cell
def _(GallerySelection, card, gallery_category, gallery_figure, gallery_preview,
      gallery_region, gallery_spot, gallery_voltage, mo, registry, result_summary):
    # Result figures depend on result identity only; the 1-second heartbeat
    # never regenerates them.
    if registry and gallery_region.value and gallery_figure.value:
        try:
            _selection = GallerySelection(gallery_region.value, gallery_category.value,
                                          gallery_figure.value, gallery_spot.value,
                                          gallery_voltage.value)
            _png, _caption = gallery_preview(registry, _selection)
            _figure = mo.vstack([
                mo.image(_png, alt="선택한 분석 결과 그림", width="100%"),
                mo.md(_caption),
                mo.download(_png, filename="sers-preview.png", label="그림 PNG 다운로드"),
            ])
        except (ValueError, RuntimeError) as _error:
            _figure = mo.callout(mo.plain_text(str(_error)), kind="warn")
    else:
        _figure = mo.md("")
    view_gallery = card("5 · 결과 그림 (원자료 · 모델 · 잔차 · 전위별 변화)", [
        mo.md(f"**최종 결과:** {result_summary}"),
        mo.hstack([gallery_region, gallery_category], justify="start", wrap=True),
        mo.hstack([gallery_figure, gallery_spot, gallery_voltage], wrap=True),
        _figure,
        mo.callout("기울기는 선택한 전위 구간(V)의 경험적 결과입니다. 조건부 피팅 오차, 독립 실험 "
                   "재현성, 분석 선택의 민감도를 구분해 해석하세요.", kind="info"),
    ], overline="summary · raw/model/residual")
    return (view_gallery,)


@app.cell
def _(mo, project):
    # Stable creator: a polling update must not recreate the destination field.
    export_path = mo.ui.text(value=str(project / "output" / "marimo-result"),
                             label="새 저장 폴더", full_width=True)
    return (export_path,)


@app.cell
def _(action_button, blocked, card, execute, export_path, mo, staged_revision,
      ui_revision, ux, workflow):
    staged_revision()
    ui_revision()
    _frozen = (workflow.result is not None and workflow.result.plan is not None
               and workflow.result.draft is None)
    _reason = ux.export_blocked_reason(
        busy=workflow.busy, result=workflow.result if _frozen else None,
        destination=export_path.value)
    view_export = card("결과 저장", [
        export_path,
        mo.hstack([
            blocked(_reason, action_button(
                label="분석 결과 저장 (고정된 결과 재사용 · 재피팅 없음)", disabled=_reason is not None,
                on_click=lambda _: execute(
                    lambda: workflow.export_result(export_path.value), "결과 저장"))),
            blocked(_reason, action_button(
                label="출판 패키지 저장 (민감도 재계산 추가)", disabled=_reason is not None,
                on_click=lambda _: execute(
                    lambda: workflow.export_publication(export_path.value),
                    "출판 패키지 · 민감도 분석"))),
        ], justify="start", wrap=True),
        mo.md("각 내보내기에는 **새 폴더**를 지정하세요. 기존 폴더를 덮어쓰지 않으며 충돌 시 오류로 "
              "중단합니다. 일반 저장은 고정된 결과를 그대로 사용하고, 출판 패키지는 민감도 재피팅을 "
              "추가로 수행하여 시간이 더 걸립니다."),
        mo.plain_text(str(workflow.last_export)) if workflow.last_export else mo.md(""),
        mo.plain_text(str(workflow.publication_package.output_dir)) if workflow.publication_package else mo.md(""),
    ], overline="frozen result · new path")
    return (view_export,)


@app.cell
def _(mo):
    # Stable creators for the descriptive SPOT summary (workspace B).
    mean_display = mo.ui.dropdown(
        {"원 강도 (native counts)": "raw", "개별 배경 제거 후 평균": "baseline",
         "끝점 강도 비례 맞춤 (표시 전용)": "endpoint"},
        value="원 강도 (native counts)", label="평균 그림 처리 (표시 전용)",
    )
    mean_low_target = mo.ui.number(value=300, label="낮은 파수 끝점 목표 강도 (counts)")
    mean_high_target = mo.ui.number(value=150, label="높은 파수 끝점 목표 강도 (counts)")
    mean_edge_width = mo.ui.number(value=5, start=0, label="끝점 창 폭 (cm⁻¹; 0=한 점)")
    mean_build = mo.ui.run_button(label="선택한 SPOT 평균 그림 만들기")
    return mean_build, mean_display, mean_edge_width, mean_high_target, mean_low_target


@app.cell
def _(mo, spot_record_id, staged_revision, workflow):
    staged_revision()
    mean_records = tuple(workflow.records)
    _ids = sorted({spot_record_id(record) for record in mean_records})
    mean_spots = mo.ui.table([
        {"spot_id": key, "SPOT": key.rsplit("::", 1)[-1],
         "원 스펙트럼 수": sum(spot_record_id(record) == key for record in mean_records)}
        for key in _ids
    ], selection="multi", initial_selection=list(range(len(_ids))),
       hidden_columns=["spot_id"] if _ids else None, show_data_types=False,
       label="평균할 SPOT 체크 (기본: 전체 · 선택은 표시용이며 정량 분석의 제외가 아닙니다)")
    return mean_records, mean_spots


@app.cell
def _(card, escape, evidence, mean_build, mean_display, mean_edge_width, mean_high_target,
      mean_low_target, mean_records, mean_spots, mo, spot_summary_zip, staged_revision,
      summarize_spots, summary_preview_png, ux, workflow):
    staged_revision()
    _content = [mo.md("SPOT과 처리 방식을 고른 뒤 평균 그림 만들기를 누르세요.")]
    if mean_build.value and mean_records and not workflow.busy:
        try:
            _ids = tuple(row["spot_id"] for row in mean_spots.value)
            _baseline = (workflow.draft.acquisition_profile.discovery.baseline
                         if mean_display.value == "baseline" and workflow.draft else None)
            _targets = ((mean_low_target.value, mean_high_target.value)
                        if mean_display.value == "endpoint" else None)
            _summary = summarize_spots(mean_records, _ids, baseline=_baseline,
                                       endpoint_targets=_targets,
                                       endpoint_window_cm1=mean_edge_width.value)
            _status = ux.summary_status(_summary.provenance)
            _content = [
                mo.image(summary_preview_png(_summary), alt="선택 SPOT 평균과 SPOT 간 SD",
                         width="100%"),
                evidence(
                    f"포함 SPOT {_status['included_spots']} · 제외 SPOT {_status['excluded_spots']} · "
                    f"포함 기록 {_status['included_records']}/{_status['cohort_records']} · "
                    f"표시 {_status['display_mode']} · 강도 단위 {_status['units']} · "
                    f"관측 범위 {_status['coverage_cm1'][0]:g}–{_status['coverage_cm1'][1]:g} cm⁻¹"
                ),
                mo.callout(mo.plain_text(
                    "SPOT이 하나뿐이라 SPOT 간 SD는 계산할 수 없습니다(unavailable). 0이 아닙니다."),
                    kind="warn") if not _status["sd_available"] else mo.md(""),
                mo.download(spot_summary_zip(_summary), filename="spot-mean-review.zip",
                            label="PNG·PDF·SVG·CSV·처리 기록 저장"),
                mo.md("미확인 측정 메타데이터: " + (", ".join(_status["unverified"]) or "없음")).style(
                    {"overflow-wrap": "anywhere"}),
            ]
        except (ValueError, RuntimeError, OSError, ImportError) as _error:
            _content = [mo.callout(mo.Html(
                '<span style="white-space: pre-wrap; overflow-wrap: anywhere">'
                + escape(str(_error)) + "</span>"), kind="warn")]
    view_summary = card("B · SPOT 종합 평균 (기술 통계)", [
        mo.md("같은 전위에서 SPOT 내부 반복을 먼저 평균하고 SPOT마다 동일 가중을 줍니다. "
              "음영은 SPOT 간 표본 SD(ddof=1)이며 SEM·95% CI가 아닙니다. 이 화면의 원자료/처리 "
              "표시는 **피팅 입력이 아니며**, 체크 해제는 이 기술 통계 평균에서 제외하는 동작입니다. "
              "그림만 숨기는 동작이나 정량 피팅 입력의 제외와는 다릅니다."),
        mean_spots, mean_display,
        mo.accordion({"끝점 표시 정규화 (표시 전용)": mo.vstack([
            mean_low_target, mean_high_target, mean_edge_width,
            mo.md("파수축(cm⁻¹)은 바꾸지 않습니다. 양 끝을 하나의 양의 배율로 맞출 수 없으면 중단합니다."),
        ])}),
        mean_build, *_content,
    ], overline="descriptive only")
    return (view_summary,)


@app.cell
def _(browse_root, mo, os, project, ux):
    # Stable creator for workspace C intake.  Metadata is guided and optional;
    # blank fields are never sent, so no acquisition metadata is invented.
    potential_browser = mo.ui.file_browser(
        initial_path=browse_root, selection_mode="all", multiple=False,
        restrict_navigation=False, label="서버 로컬 ASC 파일/폴더 선택 (하나만 체크 · 업로드 아님)",
    )
    _elements = {
        "source_mode": mo.ui.radio(ux.SOURCE_MODES, value="직접 입력 경로",
                                   inline=True, label="source 입력 방식"),
        "source": mo.ui.text(
            value=os.environ.get("SERS_DATA_ROOT", str(project / "Data")),
            label="Potential-response ASC 파일 또는 폴더 (서버 로컬)", full_width=True),
        "browse": potential_browser,
        "window_low": mo.ui.number(value=1700, label="관측 창 시작 (cm⁻¹)"),
        "window_high": mo.ui.number(value=2400, label="관측 창 끝 (cm⁻¹)"),
        "settings_path": mo.ui.text(
            value="", label="선택 · 사전 바인딩 설정 JSON 파일 경로", full_width=True),
        "metadata_path": mo.ui.text(
            value="", label="선택 · 메타데이터 override JSON 파일 경로", full_width=True),
    }
    for _field, _kind in ux.METADATA_OVERRIDE_FIELDS.items():
        _elements[f"meta_{_field}"] = mo.ui.text(
            value="", label=f"선택 · 획득 메타데이터 {_field}"
            + (" (숫자)" if _kind == "number" else ""), full_width=True)
    _template = "\n\n".join("{" + key + "}" for key in _elements)
    potential_form = mo.ui.batch(mo.md(_template), _elements).form(
        submit_button_label="Potential-response source·창·메타데이터 적용", show_clear_button=False)
    return potential_browser, potential_form


@app.cell
def _(execute, potential_form, ux, workflow):
    # A submitted form is the explicit configuration boundary.  This cell does
    # not depend on revision/poll state, so a worker completion cannot rerun it
    # and wipe a valid review/result.
    _values = potential_form.value
    if _values is not None and workflow.busy:
        execute(workflow.block_form_submission_while_busy,
                "계산 중 potential-response 설정이 변경됨", background=False)
    elif _values is not None:
        def _apply_form(values=_values):
            _guided = ux.metadata_override_payload({
                key[5:]: value for key, value in values.items() if key.startswith("meta_")
            })
            _path = str(values["metadata_path"]).strip()
            if _guided and _path:
                raise ValueError(
                    "메타데이터는 안내 입력과 JSON 파일 중 하나만 사용하세요. 둘 다 유지할 수 없습니다.")
            _selection = ux.source_selection(values)
            if _selection["error"] is not None:
                raise ValueError(_selection["error"])
            workflow.configure_potential_response(
                _selection["path"],
                settings=str(values["settings_path"]).strip() or None,
                metadata_overrides=_path or (_guided or None),
                window_cm1=(values["window_low"], values["window_high"]),
            )
        execute(_apply_form, "Potential-response 설정 적용", background=False)
    return


@app.cell
def _(Path, mo, potential_input_revision, workflow):
    # Keyed by the task-local intake identity, so loading records refreshes the
    # experiment choice.  ``potential_experiments`` is the public workflow API.
    potential_input_revision()
    _available = tuple(workflow.potential_experiments)
    _labels = {f"{Path(value).name or value} · {value}": value for value in _available}
    _current = workflow.potential_experiment_id
    _default = next((label for label, value in _labels.items() if value == _current), None)
    if _default is None and len(_labels) == 1:
        _default = next(iter(_labels))
    potential_experiment = mo.ui.dropdown(
        _labels, value=_default, label="실험(experiment) 선택", full_width=True)
    potential_experiment_mixed = len(_labels) > 1
    return potential_experiment, potential_experiment_mixed


@app.cell
def _(action_button, blocked, card, evidence, execute, mo, potential_experiment,
      potential_experiment_mixed, potential_form, potential_review_revision,
      ui_revision, ux, workflow):
    potential_review_revision()
    ui_revision()
    _load_reason = ("계산이 끝난 뒤 불러올 수 있습니다." if workflow.busy
                    else ("계산 중 설정이 바뀌어 근거가 폐기되었습니다. 설정을 다시 제출하세요."
                          if workflow.potential_form_blocked
                          else ("먼저 source를 적용하세요." if not workflow.potential_source else None)))
    _load = action_button(
        label="C · 원자료 불러오기 (후보 탐색 없음)", disabled=_load_reason is not None,
        on_click=lambda _: execute(workflow.load_potential_response_records,
                                   "Potential-response 원자료 불러오기"))
    _select_reason = (_load_reason if _load_reason is not None
                      else ("실험을 고르세요." if potential_experiment.value is None else None))
    _select = action_button(
        label="선택한 실험 적용", disabled=_select_reason is not None,
        on_click=lambda _: execute(
            lambda: workflow.select_potential_response_experiment(potential_experiment.value),
            "Potential-response 실험 선택", background=False))
    _review_reason = ux.review_blocked_reason(
        busy=workflow.busy, form_blocked=workflow.potential_form_blocked,
        source=workflow.potential_source,
        experiment_id=workflow.potential_experiment_id)
    _review = action_button(
        label="C · 원자료·후보 검토 (자동 피팅 없음)", kind="success",
        disabled=_review_reason is not None,
        on_click=lambda _: execute(workflow.review_potential_response,
                                   "Potential-response 원자료·후보 검토"))
    view_c_intake = card("C · 관측 전위 응답 · 자료와 창", [
        potential_form,
        mo.md("이 경로는 staged NIR 분석과 분리되어 원 native counts를 사용합니다. 관측 profile은 "
              "보정되지 않으며(observed_profile_uncalibrated), 2176 정체성은 후보 확인으로 확정되지 "
              "않습니다. CC/CPA/UV-Vis 보정 근거는 분리된 상태로 유지됩니다."),
        blocked(_load_reason, _load),
        potential_experiment,
        mo.callout(mo.plain_text(
            "여러 실험이 섞여 있습니다. 후보 검토 전에 하나를 명시적으로 선택하세요."), kind="warn")
        if potential_experiment_mixed else mo.md(""),
        blocked(_select_reason, _select),
        evidence(f"source: {workflow.potential_source or '없음'} · 관측 창 "
                 f"{workflow.potential_window_cm1[0]:g}–{workflow.potential_window_cm1[1]:g} cm⁻¹ · "
                 f"선택 실험 {workflow.potential_experiment_id or '없음'} · "
                 f"선택 기록 {len(workflow.potential_records)}개"),
        blocked(_review_reason, _review),
    ], overline="C intake · raw first")
    return (view_c_intake,)


@app.cell
def _(mo, os, potential_input_revision, workflow):
    potential_input_revision()
    _records = workflow.potential_records
    _options = {f"{index + 1} · {os.path.basename(record.filepath)}": index
                for index, record in enumerate(_records)}
    potential_record_select = mo.ui.dropdown(
        _options, value=next(iter(_options), None), label="원 스펙트럼 (native counts)",
        searchable=True, full_width=True)
    return (potential_record_select,)


@app.cell
def _(mo, potential_input_revision, ux, workflow):
    potential_input_revision()
    potential_candidates = ux.candidate_rows(workflow.potential_review)
    potential_candidate_table = mo.ui.table(
        [{"candidate_id": row["candidate_id"], "중심 (cm⁻¹)": row["center_cm1"],
          "폭 (cm⁻¹)": row["width_cm1"],
          "검토 bounds (cm⁻¹)": (f"{row['bounds_cm1'][0]:g}–{row['bounds_cm1'][1]:g}"
                                if row["bounds_cm1"] else "unavailable"),
          "검출 기록 수": row["support"], "경고": row["flags"]}
         for row in potential_candidates],
        selection="multi", page_size=12, show_data_types=False,
        label="후보 review (역할 지정 전 · ID · 중심 cm⁻¹ · 폭 cm⁻¹ · 검토 bounds)")
    return potential_candidate_table, potential_candidates


@app.cell
def _(card, evidence, json, mo, potential_candidate_table, potential_candidates,
      potential_raw_preview, potential_record_select, potential_review_revision,
      ux, workflow):
    potential_review_revision()
    _review = workflow.potential_review
    _digest = ux.warning_digest(workflow.potential_warnings)
    _selected = {row["candidate_id"] for row in potential_candidate_table.value}
    _marks = tuple((str(row["candidate_id"]), row["bounds_cm1"])
                   for row in potential_candidates
                   if row["candidate_id"] in _selected and row["bounds_cm1"])
    if workflow.potential_records and potential_record_select.value is not None:
        _record = workflow.potential_records[potential_record_select.value]
        _preview = mo.image(
            potential_raw_preview(_record, workflow.potential_window_cm1, _marks),
            alt="관측 원 스펙트럼과 검토 창", width="100%")
    else:
        _preview = mo.md("원자료를 불러오면 관측 스펙트럼이 먼저 표시됩니다.")
    _source_rows = ux.source_review_rows(_review)
    view_c_review = card("C · 원자료 검토 → 후보 검토", [
        potential_record_select, _preview,
        evidence("input_sha256: " + str(_review.get("input_sha256")) if _review
                 else "후보 review가 아직 없습니다."),
        mo.ui.table(list(_source_rows), selection=None, show_data_types=False, page_size=10,
                    label="기록별 근거 (전위 V · calibration · conflict 수 · 미확인 항목)")
        if _source_rows else mo.md(""),
        mo.callout(mo.plain_text(
            f"원자료 검토 경고 {_digest['count']}건 (제외·OCV·중복 포함)\n"
            + "\n".join(_digest["headlines"])), kind="warn")
        if _digest["count"] else mo.md(""),
        mo.accordion({f"검토 경고 상세 {_digest['count']}건":
                      mo.plain_text("\n".join(workflow.potential_warnings))})
        if _digest["abbreviated"] else mo.md(""),
        potential_candidate_table,
        mo.accordion({"후보 원자료 JSON": mo.plain_text(json.dumps(
            list(potential_candidates), ensure_ascii=False, indent=2, allow_nan=False))})
        if potential_candidates else mo.md(""),
    ], overline="raw review before roles")
    return (view_c_review,)


@app.cell
def _(json, mo, potential_hydration_revision, potential_input_revision, ux, workflow):
    # Recreated only when the reviewed input identity changes or the analyst
    # explicitly rebuilds the form from applied settings.  Applying roles or
    # approving must never rebuild these rows, or entered input would vanish.
    potential_input_revision()
    potential_hydration_revision()
    _rows = ux.candidate_rows(workflow.potential_review)
    _labels = ux.candidate_choice_labels(_rows)
    potential_candidate_bounds = {str(row["candidate_id"]): row["bounds_cm1"]
                                  for row in _rows}
    _state = ux.role_form_values(workflow.potential_settings,
                                 candidate_ids=potential_candidate_bounds)
    potential_role_order = _state["order"]
    potential_role_controls = {
        role: {
            "use": mo.ui.checkbox(value=_values["use"], label=f"{role} 사용"),
            "candidate": mo.ui.dropdown(
                _labels, value=next((label for label, value in _labels.items()
                                     if value == _values["candidate"]), None),
                searchable=True, label="후보 (ID · 중심 cm⁻¹)", full_width=True),
            "use_candidate_bounds": mo.ui.checkbox(
                value=_values["use_candidate_bounds"], label="검토된 후보 bounds 사용"),
            "low": mo.ui.number(value=_values["low"], label="하한 (cm⁻¹)"),
            "high": mo.ui.number(value=_values["high"], label="상한 (cm⁻¹)"),
            "confirmed_by": mo.ui.text(value=_values["confirmed_by"],
                                       label="검토자 (confirmed_by)"),
            "center_mode": mo.ui.dropdown({mode: mode for mode in ux.CENTER_MODES},
                                          value=_values["center_mode"], label="center_mode"),
            "width_mode": mo.ui.dropdown({mode: mode for mode in ux.WIDTH_MODES},
                                         value=_values["width_mode"], label="width_mode"),
            "origin": mo.ui.dropdown({origin: origin for origin in ux.ORIGINS},
                                     value=_values["origin"], label="origin"),
            "manual_candidate": mo.ui.text(
                value=_values["manual_candidate"],
                label="manual candidate_id (미검출 밴드용)", full_width=True),
            "rationale": mo.ui.text(
                value=_values["rationale"], label="manual rationale (검토 근거 · 필수)",
                full_width=True),
        }
        for role, _values in ((role, _state["values"][role]) for role, _ in ux.ROLE_CATALOG)
    }
    potential_extra_bands = mo.ui.text_area(
        value=(json.dumps(list(_state["extras"]), ensure_ascii=False, indent=2,
                          allow_nan=False) if _state["extras"] else ""),
        rows=4, full_width=True,
        label="고급 · 추가/사용자 정의 역할 행 (BandRole JSON 배열; 비우면 없음)")
    return (potential_candidate_bounds, potential_extra_bands,
            potential_role_controls, potential_role_order)


@app.cell
def _(mo, potential_hydration_revision, ux, workflow):
    # Advanced numerical controls start at the installed dataclass defaults and
    # are rebuilt only when the analyst explicitly hydrates them from applied
    # settings, so a new review never resets numerical choices.
    potential_hydration_revision()
    _defaults = ux.settings_field_defaults()
    _values = ux.settings_form_values(workflow.potential_settings)
    _model_labels = ux.model_choice_labels(_defaults["models"])
    potential_settings_controls = {
        "models": mo.ui.multiselect(
            _model_labels,
            value=[label for label, model in _model_labels.items()
                   if model in _values["models"]],
            label="비교할 모형 (기본 전체)"),
        "cc_window_low": mo.ui.number(value=_values["cc_window_low"],
                                      label="CC 창 시작 (cm⁻¹)"),
        "cc_window_high": mo.ui.number(value=_values["cc_window_high"],
                                       label="CC 창 끝 (cm⁻¹)"),
        "background": mo.ui.dropdown({mode: mode for mode in ux.BACKGROUND_MODES},
                                     value=_values["background"], label="배경 모형"),
        "knot_spacing_cm1": mo.ui.number(value=_values["knot_spacing_cm1"],
                                         label="knot 간격 (cm⁻¹)"),
        "baseline_penalty": mo.ui.number(value=_values["baseline_penalty"],
                                         label="baseline curvature penalty"),
        "noise_model": mo.ui.dropdown({mode: mode for mode in ux.NOISE_MODELS},
                                      value=_values["noise_model"], label="잡음 모형"),
        "starts": mo.ui.number(value=_values["starts"], start=1, step=1,
                               label="optimizer 시작점 수 (starts)"),
        "max_nfev": mo.ui.number(value=_values["max_nfev"], start=1, step=1,
                                 label="평가 한도 (max_nfev)"),
        "seed": mo.ui.number(value=_values["seed"], start=0, step=1, label="seed"),
        "noise_max_iterations": mo.ui.number(value=_values["noise_max_iterations"],
                                             start=1, step=1, label="잡음 반복 한도"),
        "noise_tolerance": mo.ui.number(value=_values["noise_tolerance"],
                                        label="잡음 수렴 허용오차"),
        "minimum_points": mo.ui.number(value=_values["minimum_points"], start=1, step=1,
                                       label="최소 관측점 수"),
        "eta": mo.ui.number(value=_values["eta"], label="eta"),
        "fit_eta": mo.ui.checkbox(value=_values["fit_eta"], label="fit_eta"),
        "asymmetry": mo.ui.number(value=_values["asymmetry"], label="asymmetry"),
        "fit_asymmetry": mo.ui.checkbox(value=_values["fit_asymmetry"],
                                        label="fit_asymmetry"),
        "u0": mo.ui.text(value=_values["u0"], label="u0 (V, 비우면 없음)"),
        "reference_record_id": mo.ui.text(value=_values["reference_record_id"],
                                          label="reference_record_id (비우면 없음)"),
    }
    return (potential_settings_controls,)


@app.cell
def _(mo):
    # Lossless JSON import/export uses the same adapter and validator.
    potential_form_json = mo.ui.text_area(
        value="", rows=8, full_width=True,
        label="고급 · 설정 JSON 가져오기 (기존 settings 또는 form/v1)")
    return (potential_form_json,)


@app.cell
def _(POTENTIAL_RESPONSE_FORM_SCHEMA, action_button, blocked, card, evidence, execute,
      mo, parse_potential_response_form, potential_candidate_bounds,
      potential_extra_bands, potential_form_json, potential_review_revision,
      potential_role_controls, potential_role_order, potential_settings_controls,
      request_hydration, ui_revision, ux, workflow):
    potential_review_revision()
    ui_revision()
    _review = workflow.potential_review
    _review_hash = _review.get("input_sha256") if _review else None
    _reason = ux.apply_blocked_reason(busy=workflow.busy,
                                      form_blocked=workflow.potential_form_blocked,
                                      review=_review)

    def _settings_payload():
        # Start from the retained payload so imported bounds, references and
        # any field without a widget survive a guided re-apply.
        _controls = potential_settings_controls
        _values = {key: _controls[key].value for key in ux.WIDGET_OWNED_SETTINGS}
        _values["cc_window_low"] = _controls["cc_window_low"].value
        _values["cc_window_high"] = _controls["cc_window_high"].value
        _values["u0"] = _controls["u0"].value
        _values["reference_record_id"] = _controls["reference_record_id"].value
        return ux.settings_payload_from_values(
            _values, retained=workflow.potential_settings,
            window_cm1=_review.get("window_cm1"))

    def _role_rows():
        _guided = {}
        for _role, _controls in potential_role_controls.items():
            if not _controls["use"].value:
                continue
            _guided[_role] = ux.guided_band_row(
                role=_role,
                candidate_value=_controls["candidate"].value,
                manual_candidate=_controls["manual_candidate"].value,
                origin=_controls["origin"].value,
                rationale=str(_controls["rationale"].value),
                use_candidate_bounds=bool(_controls["use_candidate_bounds"].value),
                candidate_bounds=potential_candidate_bounds,
                low=_controls["low"].value, high=_controls["high"].value,
                confirmed_by=str(_controls["confirmed_by"].value),
                center_mode=_controls["center_mode"].value,
                width_mode=_controls["width_mode"].value)
        _extras = ux.parse_extra_band_rows(potential_extra_bands.value)
        _rows = ux.assemble_band_rows(_guided, _extras, potential_role_order)
        if not _rows:
            raise ValueError("역할을 최소 하나 선택하거나 추가 역할 행을 입력하세요.")
        return _rows

    def _apply_roles(_):
        def _action():
            _payload = ux.band_rows_to_form(
                _settings_payload(), _role_rows(),
                schema=POTENTIAL_RESPONSE_FORM_SCHEMA)
            _settings = parse_potential_response_form(
                _payload, review_input_sha256=_review_hash)
            workflow.apply_reviewed_potential_response_settings(_settings)
        execute(_action, "역할·설정 적용", background=False)

    def _apply_json(_):
        def _action():
            _text = str(potential_form_json.value).strip()
            if not _text:
                raise ValueError("가져올 JSON payload를 입력하세요.")
            _settings = ux.parse_settings_import(
                _text, review_input_sha256=_review_hash)
            workflow.apply_reviewed_potential_response_settings(_settings)
            # Imported values become the guided form, so a later re-apply
            # cannot silently fall back to defaults.
            request_hydration()
        execute(_action, "설정 JSON 적용", background=False)

    def _hydrate(_):
        execute(request_hydration, "적용된 설정으로 폼 채우기", background=False)

    _rows = []
    _identity_fields = ("use", "candidate", "use_candidate_bounds", "low", "high",
                        "confirmed_by")
    _manual_fields = tuple(field for field in ux.BASIC_ROLE_FIELDS
                           if field not in _identity_fields)
    for _role, _meaning in ux.ROLE_CATALOG:
        _controls = potential_role_controls[_role]
        _rows.append(mo.vstack([
            mo.md(f"**{_role}** · {_meaning}"),
            mo.hstack([_controls[field] for field in _identity_fields], wrap=True),
            mo.hstack([_controls[field] for field in _manual_fields], wrap=True),
        ]))
    view_c_roles = card("C · 역할 지정과 설정 적용", [
        mo.md("역할 이름은 검색·보고용이며 화학종 배정이 아닙니다. CN·band_2090·band_2176·auxiliary는 "
              "각각 독립적으로 선택 사항이고, CC를 쓰면 **CC_low·CC_mid·CC_high 세 개를 모두** "
              "지정해야 합니다(핵심 validator 규칙). 검토자(confirmed_by)는 비어 있으며 분석자가 직접 입력합니다."),
        mo.md("후보 탐색이 찾지 못한 밴드(예: CC 가운데 성분)는 **origin=manual + manual "
              "candidate_id + 하한/상한(cm⁻¹) + manual rationale**로 직접 지정합니다. JSON은 "
              "필요하지 않습니다. 가까운 다른 후보를 대신 배정하거나 그 bounds를 빌려 쓰지 않으며, "
              "rationale이 비어 있으면 핵심 validator가 거부합니다."),
        *_rows,
        mo.hstack([
            blocked(_reason, action_button(
                label="역할·설정 적용 (재검토 없이)", kind="success",
                disabled=_reason is not None, on_click=_apply_roles)),
            action_button(label="적용된 설정으로 폼 다시 채우기",
                          disabled=workflow.potential_settings is None,
                          on_click=_hydrate),
        ], justify="start", wrap=True),
        evidence("현재 관측 창: "
                 + (f"{_review.get('window_cm1')[0]:g}–{_review.get('window_cm1')[1]:g} cm⁻¹"
                    if _review else "review 없음")
                 + " · review_input_sha256: " + str(_review_hash)),
    ], overline="guided roles")
    view_c_advanced = card("C · 고급 설정 (기본값 유지)", [
        mo.md("아래 값은 설치된 dataclass 기본값에서 시작합니다. 수치 정책을 바꾸지 않고 "
              "경계 QA를 위해 노출합니다."),
        mo.hstack([potential_settings_controls[key] for key in
                   ("models", "background", "noise_model")], wrap=True),
        mo.hstack([potential_settings_controls[key] for key in
                   ("cc_window_low", "cc_window_high", "knot_spacing_cm1",
                    "baseline_penalty")], wrap=True),
        mo.hstack([potential_settings_controls[key] for key in
                   ("starts", "max_nfev", "seed", "noise_max_iterations",
                    "noise_tolerance", "minimum_points")], wrap=True),
        mo.hstack([potential_settings_controls[key] for key in
                   ("eta", "fit_eta", "asymmetry", "fit_asymmetry", "u0",
                    "reference_record_id")], wrap=True),
        mo.accordion({"역할별 nuisance 모드 (center_mode · width_mode)": mo.vstack([
            mo.vstack([mo.md(f"**{_role}**"), mo.hstack(
                [potential_role_controls[_role][field]
                 for field in ux.ADVANCED_ROLE_FIELDS], wrap=True)])
            for _role, _ in ux.ROLE_CATALOG])}),
        mo.md("수동 후보 ID·bounds·origin·rationale은 일반 화면의 역할 행에 있습니다. "
              "고급 화면을 열지 않아도 미검출 밴드를 지정할 수 있습니다."),
        potential_extra_bands,
        potential_form_json,
        blocked(_reason, action_button(
            label="가져온 설정 JSON 그대로 적용", disabled=_reason is not None,
            on_click=_apply_json)),
        mo.md("가져온 JSON은 같은 어댑터와 validator를 그대로 통과합니다. 표현할 수 없는 값은 "
              "버리지 않고 오류로 거부합니다."),
    ], overline="advanced · defaults retained")
    return view_c_advanced, view_c_roles


@app.cell
def _(action_button, blocked, card, evidence, execute, json, mo,
      new_potential_response_form, potential_response_form_from_settings,
      potential_review_revision, ui_revision, ux, workflow):
    potential_review_revision()
    ui_revision()
    _settings = workflow.potential_settings
    _summary = ux.approval_summary(workflow.potential_approved)
    _approve_reason = ux.approve_blocked_reason(
        busy=workflow.busy, form_blocked=workflow.potential_form_blocked,
        review=workflow.potential_review, settings=_settings)
    _run_reason = ux.run_blocked_reason(
        busy=workflow.busy, form_blocked=workflow.potential_form_blocked,
        review=workflow.potential_review, settings=_settings,
        approved=_summary["approved"])
    _export = ()
    if _settings is not None:
        _export = (mo.download(
            json.dumps(potential_response_form_from_settings(_settings),
                       ensure_ascii=False, indent=2, allow_nan=False).encode("utf-8"),
            filename="potential-response-form.json", mimetype="application/json",
            label="현재 적용된 폼 JSON 내려받기 (손실 없음)"),
            mo.download(
                json.dumps(_settings.to_dict(), ensure_ascii=False,
                           indent=2, allow_nan=False).encode("utf-8"),
                filename="potential-response-settings.json", mimetype="application/json",
                label="기존 CLI·Tk용 설정 JSON 내려받기"),
        )
    _blank = (mo.download(
        json.dumps(new_potential_response_form(), ensure_ascii=False,
                   indent=2, allow_nan=False).encode("utf-8"),
        filename="potential-response-form-template.json", mimetype="application/json",
        label="빈 설정 양식 내려받기 (dataclass 기본값)"),)
    view_c_approval = card("C · 적용 결과 확인과 승인", [
        mo.ui.table(list(ux.applied_settings_rows(_settings)), selection=None,
                    show_data_types=False, page_size=12,
                    label="현재 적용된 설정과 역할 (승인 대상)")
        if _settings is not None else mo.md("아직 적용된 역할·설정이 없습니다."),
        *_export, *_blank,
        blocked(_approve_reason, action_button(
            label="현재 source·review·역할/설정 승인", kind="success",
            disabled=_approve_reason is not None,
            on_click=lambda _: execute(workflow.approve_potential_response,
                                       "Potential-response 승인", background=False))),
        evidence(json.dumps({
            **_summary,
            "review_input_sha256": (workflow.potential_review or {}).get("input_sha256"),
            "settings_sha256": None if _settings is None else _settings.settings_hash,
        }, ensure_ascii=False, sort_keys=True, allow_nan=False)),
        blocked(_run_reason, action_button(
            label="승인된 설정으로 실행", kind="success", disabled=_run_reason is not None,
            on_click=lambda _: execute(workflow.run_approved_potential_response,
                                       "Potential-response 관측 profile 피팅"))),
        mo.md("실행 결과는 조건부 observed profile이며 calibration이나 metal identity를 "
              "자동으로 부여하지 않습니다."),
    ], overline="explicit approval")
    return (view_c_approval,)


@app.cell
def _(mo):
    # Stable creators: changing a destination or a replicate count must not be
    # recreated by workflow polling.
    potential_bootstrap_replicates = mo.ui.number(
        value=0, start=0, step=1, label="moving-block bootstrap 복제 수 (0=사용 안 함)")
    potential_bootstrap_block_size = mo.ui.number(
        value=8, start=1, step=1, label="bootstrap block 크기")
    potential_bootstrap_seed = mo.ui.number(value=1337, start=0, step=1, label="bootstrap seed")
    potential_bootstrap_model = mo.ui.dropdown(
        {"적합된 모형 선택": None, "R": "R", "S": "S", "RS": "RS", "R_W": "R_W",
         "RS_W": "RS_W", "E3": "E3"},
        value="적합된 모형 선택", label="bootstrap 모형 (현재 결과에 적합된 모형)")
    potential_bootstrap_shared = mo.ui.checkbox(
        value=False, label="native grid가 호환될 때 전위 간 block 공유")
    return (potential_bootstrap_block_size, potential_bootstrap_model,
            potential_bootstrap_replicates, potential_bootstrap_seed,
            potential_bootstrap_shared)


@app.cell
def _(mo, project):
    # Stable creator: the destination must not be recreated while polling
    # updates result state.  The bare reference keeps the long-standing public
    # producer shape that tests/test_potential_response_entries.py pins, while
    # the trailing binding makes it a non-output statement: the field is
    # rendered once, inside the C export panel, instead of above workspace A.
    potential_export_path = mo.ui.text(
        value=str(project / "output" / "potential-response"),
        label="새 potential-response report 폴더", full_width=True)
    potential_export_path
    _rendered_in_view_c_export = potential_export_path
    return (potential_export_path,)


@app.cell
def _(card, evidence, json, mo, potential_result_revision, ux, workflow):
    # Figures are rebuilt only when the stored result identity changes.
    potential_result_revision()
    _result = workflow.potential_result
    _diagnostics = mo.md("")
    if _result is None:
        _summary = mo.md("실행 후 진단과 결과 그림이 표시됩니다.")
        _figures = []
        _models = ()
    else:
        import io as _io
        from sers_core.potential_response_reporting import build_potential_response_figures
        _payload = _result.to_payload()
        _validation = _payload.get("validation", {})
        _validation_config = _validation.get("configuration", {}) if isinstance(_validation, dict) else {}
        _groups = _payload.get("groups", ()) or ()
        _model_sets = [set(map(str, (group.get("models", {}) or {}))) for group in _groups
                       if isinstance(group, dict)]
        _models = tuple(sorted(set.intersection(*_model_sets))) if _model_sets else ()
        _model_rows = ux.potential_model_rows(_payload)
        _model_warnings = [
            f"{row['group_id']} / {row['model_id']}: {row['status']} · {row['flags']}"
            for row in _model_rows if row["flags"]
        ]
        _voltage_scope = _payload.get("diagnostics", {}).get("voltage_scope", {})
        _summary = mo.vstack([
            mo.ui.table([
                {"항목": "status", "값": _payload.get("status")},
                {"항목": "calibration_status", "값": "observed_profile_uncalibrated"},
                {"항목": "input_sha256", "값": _payload.get("provenance", {}).get("input_sha256")},
                {"항목": "settings_sha256", "값": _payload.get("settings_sha256")},
                {"항목": "groups", "값": len(_groups)},
                {"항목": "원자료 record 수",
                 "값": len(_payload.get("audit", {}).get("records", ()))},
                {"항목": "적합 모형", "값": ", ".join(_models) or "없음"},
                {"항목": "validation_status",
                 "값": _validation.get("status", "not_requested") if isinstance(_validation, dict) else "unavailable"},
                {"항목": "bootstrap_replicates",
                 "값": _validation_config.get("n_replicates", 0) if isinstance(_validation_config, dict) else 0},
            ], selection=None, show_data_types=False, label="결과 요약 (관측 profile · 보정 없음)"),
            mo.ui.table(list(_model_rows), selection=None, show_data_types=False,
                        label="모형별 수치 상태 · 공분산 가용성 · 경고"),
            mo.callout(evidence(
                "수치 경고를 확인하세요. 실행 완료는 모형 수렴이나 불확도 검증을 뜻하지 않습니다.\n"
                + "\n".join(_model_warnings)), kind="warn")
            if _model_warnings else mo.md(""),
            mo.ui.table([
                {"범위 구분": label, "기존 결과": json.dumps(
                    _voltage_scope.get(key), ensure_ascii=False, allow_nan=False)}
                for label, key in (
                    ("Au/Ag 비교 상태", "status"),
                    ("금속별 전체 측정 전위 범위 (V)", "full_ranges"),
                    ("전위 범위 교집합 (V)", "overlap_au_ag_range"),
                    ("실제 공통 측정 전위 (V)", "actual_common_au_ag_voltages"),
                    ("실제 공통 측정 전위의 범위 (V)", "actual_common_au_ag_range"),
                )
            ], selection=None, show_data_types=False,
                label="Au/Ag 전위 범위 비교 · 교집합은 공통 측정점이 아닙니다"),
        ])
        _diagnostics = mo.accordion({"상세 진단·제외·해석 범위": mo.plain_text(json.dumps({
            key: _payload.get(key) for key in
            ("exclusions", "failures", "interpretation_scope", "diagnostics")
        }, ensure_ascii=False, indent=2, allow_nan=False, default=str))})
        _figures = []
        _built_figures = build_potential_response_figures(_payload)
        _figure_order = (
            "native_fit_residual", "voltage_trajectories", "envelope_shift",
            "area_widths", "component_slopes", "counterfactual_shapley",
            "injection_recovery",
        )
        for _name in dict.fromkeys((*_figure_order, *_built_figures)):
            if _name not in _built_figures:
                continue
            _figure = _built_figures[_name]
            _buffer = _io.BytesIO()
            _figure.savefig(_buffer, format="png", dpi=120, bbox_inches="tight")
            _figures.append(mo.vstack([mo.md(f"**{_name}**"),
                                       mo.image(_buffer.getvalue(), alt=_name, width="100%")]))
            _figure.clear()
    potential_result_models = _models
    view_c_results = card("C · 결과 (요약 · 원자료/모델/잔차 · 전위 응답)", [
        _summary, *_figures, _diagnostics,
        mo.md("관측 FWHM(cm⁻¹), 전축 면적(counts·cm⁻¹), 중심 이동(cm⁻¹/V)은 모두 모형 조건부 "
              "관측량입니다. 보정되지 않은 observed profile이므로 기기 응답·절대 농도·메커니즘 "
              "정체성을 뜻하지 않습니다."),
    ], overline="result groups")
    return potential_result_models, view_c_results


@app.cell
def _(action_button, blocked, card, execute, mo, potential_bootstrap_block_size,
      potential_bootstrap_model, potential_bootstrap_replicates, potential_bootstrap_seed,
      potential_bootstrap_shared, potential_export_path, potential_result_models,
      potential_result_revision, ui_revision, ux, workflow):
    potential_result_revision()
    ui_revision()
    _validate_reason = ux.validate_blocked_reason(
        busy=workflow.busy, result=workflow.potential_result,
        replicates=potential_bootstrap_replicates.value,
        model_id=potential_bootstrap_model.value, valid_models=potential_result_models)
    _export_reason = ux.export_blocked_reason(
        busy=workflow.busy, result=workflow.potential_result,
        destination=potential_export_path.value)
    view_c_export = card("C · 선택적 검증과 저장", [
        mo.md("자동 bootstrap은 없습니다. 복제 수와 현재 결과에 적합된 모형을 직접 고른 뒤 실행하세요. "
              f"현재 적합된 모형: {', '.join(potential_result_models) or '없음'}."),
        mo.hstack([potential_bootstrap_replicates, potential_bootstrap_block_size,
                   potential_bootstrap_seed, potential_bootstrap_model,
                   potential_bootstrap_shared], wrap=True),
        blocked(_validate_reason, action_button(
            label="선택적 bootstrap 검증 실행", disabled=_validate_reason is not None,
            on_click=lambda _: execute(
                lambda: workflow.validate_potential_response(
                    n_replicates=int(potential_bootstrap_replicates.value),
                    block_size=int(potential_bootstrap_block_size.value),
                    seed=int(potential_bootstrap_seed.value),
                    shared_across_voltages=bool(potential_bootstrap_shared.value),
                    model_id=str(potential_bootstrap_model.value)),
                "Potential-response bootstrap 검증"))),
        mo.md("bootstrap 출력은 조건부 observed-profile 불확도일 뿐이며 calibration·참조 공분산·"
              "메커니즘 정체성을 보증하지 않습니다."),
        potential_export_path,
        blocked(_export_reason, action_button(
            label="Potential-response report 저장 (재피팅 없음)", disabled=_export_reason is not None,
            on_click=lambda _: execute(
                lambda: workflow.export_potential_response(str(potential_export_path.value).strip()),
                "Potential-response report 저장"))),
        mo.plain_text(str(workflow.potential_last_export))
        if workflow.potential_last_export else mo.md(""),
    ], overline="optional validation · export")
    return (view_c_export,)


@app.cell
def _(advanced, mo, spot_record_id, stage, view_c_advanced, view_c_approval, view_c_export,
      view_c_intake, view_c_results, view_c_review, view_c_roles, view_cohort,
      view_discover, view_export, view_final, view_gallery, view_intake,
      view_models, view_records, view_regions, view_summary, workflow, workspace):
    # Presentation only: the selected workspace/stage never enters a workflow
    # call, a hash, or a widget creator, so switching preserves entered forms,
    # results and approval.
    _a_sections = (
        ("1", view_intake), ("1", view_cohort), ("1", view_discover),
        ("2", view_records), ("2", view_regions), ("3", view_models),
        ("4", view_final), ("5", view_gallery), ("5", view_export),
    )
    _b_sections = (view_intake, view_cohort, view_summary)
    _c_sections = [view_c_intake, view_c_review, view_c_roles]
    if advanced.value:
        _c_sections.append(view_c_advanced)
    _c_sections.extend([view_c_approval, view_c_results, view_c_export])
    if workspace.value == "A":
        _visible = [section for _stage, section in _a_sections
                    if stage.value == "all" or stage.value == _stage]
        _draft = workflow.draft
        _result = workflow.result
        _records = workflow.records
        _steps = ("자료·실험 집단 선택", "후보·영역 지정", "모델 검토·확정",
                  "최종 분석 실행", "결과 검토·저장")
        if _result is not None and _result.plan is not None and _result.draft is None:
            _phase = 5
        elif _draft is not None and _draft.selected_regions:
            _phase = 4 if len(_draft.partial_decisions) == len(_draft.selected_regions) else 3
        elif _draft is not None and _draft.candidates is not None:
            _phase = 2
        else:
            _phase = 1
    elif workspace.value == "B":
        _visible = list(_b_sections)
        _records = workflow.records
        _steps = ("자료·실험 집단 선택", "SPOT 선택·평균 만들기·저장")
        _phase = 2 if _records else 1
    else:
        _visible = _c_sections
        _records = workflow.potential_records
        _steps = ("자료·실험 집단 선택", "원자료·후보 검토",
                  "역할·모델 확인·현재 검토본 승인", "observed-profile 분석 실행",
                  "결과 검토·저장")
        if workflow.potential_result is not None:
            _phase = 5
        elif workflow.potential_approved:
            _phase = 4
        elif workflow.potential_review is not None:
            _phase = 3
        elif _records:
            _phase = 2
        else:
            _phase = 1
    _spot_count = len({spot_record_id(record) for record in _records})
    mo.vstack([
        mo.callout(mo.plain_text(
            f"현재 단계: {_phase} · {_steps[_phase - 1]} | 선택 기록 {len(_records)}개 · "
            f"SPOT 경로 {_spot_count}개 (독립 전극 수가 아님). "
            "완료한 단계는 단계 보기 또는 화면 목차로 다시 검토할 수 있습니다."
        ), kind="info"),
        *(_visible or [mo.md("표시할 단계가 없습니다. 단계 보기를 «전체»로 되돌리세요.")]),
    ])
    return


if __name__ == "__main__":
    app.run()
