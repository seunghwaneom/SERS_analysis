---
id: SPEC-UPDATE-001
version: 0.2.0
status: approved
created: 2026-09-23
updated: 2026-09-23
author: 승환
---

# SPEC-UPDATE-001 인수 기준

0.2.0 (2026-09-23): tokens and rules follow spec.md 0.2.0 (OD-2/D-2, D-1..D-5). SPOT-summary values are read from `result_projection["diagnostics"]["spot_summaries"]` (Correction 1). Characterization literals are computed at 9b7427b in `tests/test_reviewed_uncertainty_projection.py`.

진입점: `build_c_references`, `prepare_potential_response_figure_data`, `prepare_a_figure_data`. 테스트 fixture는 기존 `tests/test_potential_response_reporting.py::_reviewed_payload` 및 reviewed A fixture를 확장한다.

## 주요 시나리오

### AC-1: C t-CI 투영 (REQ-C-01, REQ-U-04)

- **Given** `diagnostics.spot_summaries`에 `t_ci = {status: "available", confidence_level: 0.95, lower: 1.2, upper: 3.4, df: 3}`, `mean: 2.3`인 summary가 저장된 reviewed C payload
- **When** `prepare_potential_response_figure_data(prepared)`로 v2 CSV를 만든다
- **Then** 해당 summary의 CI 행은 `uncertainty_kind="confidence_interval"`, `uncertainty_method="student_t_interval"`, `uncertainty_scope="between_source_spot"`, `confidence_level=0.95`, `lower=1.2`, `upper=3.4`, `uncertainty_value=null`, `scale_factor=null`, `observable_value=2.3`이다
- **And** scope binding에 `df=3`, `approved_band_only`, `calibrated_coverage`, `replication_caveat`, `n_used`/`n_expected`, stratum, anchor selection이 보존된다 (D-1, D-5)
- **And** 행은 `binding_kind="spot_summary"`, `group_id` null이며, 다른 identity stratum이나 다른 model의 summary는 부착되지 않는다 (D-1 two-strata test)

### AC-2: SD-only 행 (REQ-C-03, REQ-U-03, REQ-U-06)

- **Given** `sd_ddof1=0.8`, `sem=null`, `t_ci.status="unavailable_single_or_missing_spot_variance"`인 summary
- **When** v2 CSV를 준비한다
- **Then** SD 행은 `uncertainty_kind="standard_deviation"`, `uncertainty_value=0.8`, `confidence_level=null`, `lower=null`, `upper=null`이다
- **And** CI 행은 `uncertainty_kind="unavailable"`, `uncertainty_status="unavailable"`, `uncertainty_reason="unavailable_single_or_missing_spot_variance"`, `confidence_level`/endpoints null이며 `scope_binding.requested_confidence_level`에 저장된 요청 수준이 기록된다 (D-5)
- **And** SEM 행(`sem=null`, `n_used == 1`)은 `uncertainty_kind="unavailable"`, `uncertainty_reason="unavailable_sd_sem"`이다 (`single_spot_status`, Correction 5); `n_used == 0` summary는 SD/SEM 사유 `no_used_spots`로 세 행 모두 방출된다
- **And** SD와 CI가 한 행에 합쳐지지 않는다
- **And** CSV 어디에도 `0.8 * 1.96` 또는 `mean ± 1.96·sem`에 해당하는 값이 없다

### AC-3: A SE typing (REQ-A-01..04)

- **Given** `potential_position_intensity` 선택에서 center SE가 저장되고 height SE가 없는 A fit
- **When** `prepare_a_figure_data(prepared)`
- **Then** center 행: `uncertainty_kind="standard_error"`, `uncertainty_method="conditional_fit_covariance_diagonal_se"`, `uncertainty_scope="conditional_local"`, `confidence_level=null`, `scale_factor=null`, 기존 `standard_error`/`uncertainty_status="conditional_local_1se"` 값 불변
- **And** area/FWHM 행의 method는 `conditional_fit_covariance_jacobian_propagation`이다 (SE가 있을 때 kind `standard_error`, 없을 때 `unavailable` + 기존 reason)
- **And** height 행: `uncertainty_kind="unavailable"`, `unavailable_reason="parameter_standard_error_unavailable"` 보존
- **And** `native_fit_residual` 곡선 행은 `uncertainty_kind="not_applicable"` (C native 곡선 행은 D-3에 따라 `unavailable`)
- **And** 등록되지 않은 `uncertainty_status` 또는 SE/reason 불일치 `AFigureRow`는 생성 시 거부된다 (D-4)

### AC-4: 해시 정체성 (REQ-V-01..03)

- **Given** 동일한 reviewed C payload
- **When** v2 구현 전후로 `build_c_references`를 호출한다
- **Then** `result_ref.sha256`과 `evidence_ref.sha256`은 동일하다
- **And** data descriptor `schema_version`은 `sers-reviewed-potential-response-data/v2`, A는 `sers-reviewed-a-data/v2`이다
- **And** `test_c_result_science_status_and_uncertainty_mutations_change_result_ref`는 수정 없이 통과한다
- **And** C `prepared_sha256`, 모든 figure PNG bytes, result/evidence SHA-256은 9b7427b characterization literal과 같고, v2 CSV의 v1 view(spot_summary 행과 두 신규 열 제거, 8개 불확도 열 null)는 v1 CSV bytes와 같다
- **And** A `prepared_sha256`은 v2 row 필드 때문에 바뀌지만 (D-4) v1 필드만으로 재계산한 descriptor digest는 v1 literal과 같다

## Edge cases

- **EC-1 missing uncertainty → null + reason (REQ-C-04, REQ-N-03)**: Given `area_widths` 선택 행 (저장된 불확도 없음), When v2 CSV 준비, Then `uncertainty_kind="unavailable"`, 모든 수치 불확도 필드 null, `uncertainty_status="unavailable"`, `uncertainty_reason="no_stored_uncertainty_for_observable"`, 기존 `status`/`reason` 값은 v1과 동일.
- **EC-2 SE/SD level 항상 null (REQ-U-03)**: 모든 v2 C/A 행에 대해 `kind ∈ {standard_error, standard_deviation}` ⇒ `confidence_level is None`, `lower is None`, `upper is None` (property-style 전수 assert).
- **EC-3 bootstrap fail-closed 유지 (REQ-C-05)**: Given `validation.status != "not_requested"` 또는 비어 있지 않은 `payload["uncertainty"]`, When `build_c_references`, Then 기존과 동일하게 `PotentialResponseReportError`; bootstrap quantile 행은 생성되지 않는다.
- **EC-4 true zero 보존 (REQ-N-02)**: Given `sd_ddof1=0.0` 및 `lower == upper`인 available t-CI, When v2 CSV 준비, Then SD 행 `uncertainty_value == 0.0` (CSV 문자열 `0.0`, 빈 칸 아님), `uncertainty_kind="standard_deviation"`; CI 행 endpoints 유지; 반대로 `sd_ddof1=null`은 빈 칸 + `kind="unavailable"` + reason이며 `0`으로 쓰이지 않는다.
- **EC-5 구버전/미지 버전 (REQ-V-04)**: SPEC-API-001 package reader는 v1과 v2 data descriptor를 모두 수용하고 (v1은 fresh package의 `data.schema_version`/`data.columns`를 v1로 재작성해 검증), `.../data/v3` 같은 미지 version, 비문자열, 누락은 명시적 오류로 거부된다. 기존 reader 테스트가 v2를 "unknown" 예시로 쓰던 두 곳은 v3로 바꾼다.
- **EC-6 level은 source 값 그대로 (REQ-U-04)**: Given `t_ci.confidence_level=0.9`, Then 행 `confidence_level == 0.9` (0.95로 정규화되지 않음).
- **EC-7 no computation spy (REQ-N-01)**: `monkeypatch`로 fitter 진입점, reviewed-run, bootstrap (`potential_response_uncertainty` 공개 함수), sensitivity/injection helper, REML 함수, `sers_core.potential_response_observables.student_t`(모듈 alias, :22)를 호출 시 실패하는 spy로 교체한 상태에서 `build_c_references` → `prepare_potential_response_figure_data` 및 `prepare_a_figure_data`를 실행하면 성공하고 모든 spy 호출 수는 0이다. 기존 A 경로 `publication_quantities`/`propagate_covariance`는 HEAD 동작이므로 spy 대상에서 제외한다 (REQ-N-01).

## Quality gates

- 변경 모듈 대상 pytest 통과, 신규 코드 coverage ≥ 85%.
- ruff/mypy 신규 오류 0.
- characterization snapshot: v1 대비 변경이 불확도 열과 schema_version에 한정됨을 diff로 확인.

## Definition of Done

- spec.md REQ 전부가 AC/EC 중 하나 이상에 매핑되어 통과.
- OD-1, OD-2 결정과 D-1..D-5가 spec.md HISTORY/§4.4에 기록 (version 0.2.0).
- result_ref 불변 증거(AC-4) 첨부. 과거 artifact 재작성 없음.
