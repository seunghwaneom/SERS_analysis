---
id: SPEC-UPDATE-001
title: "Typed uncertainty projection in reviewed A and C outputs"
version: 0.1.0
status: draft
created: 2026-09-23
updated: 2026-09-23
author: 승환
priority: High
lifecycle_level: spec-first
related_docs:
  - docs/SERS_plan_review_addendum_20260921.md#7 (uncertainty 필드)
  - docs/SERS_AC_checklist_revision_proposal_20260921.md#10 (W4c), T15
  - docs/SERS_AC_W0_qualification_20260921.md#5 (Uncertainty and true-zero semantics), #9.3 (U-C1), #9.4
baseline_commit: 2f50a90
---

# SPEC-UPDATE-001: Typed uncertainty projection in reviewed A and C outputs

## HISTORY

| Version | Date | Author | Change |
|---|---|---|---|
| 0.1.0 | 2026-09-23 | 승환 | 최초 draft. HEAD 2f50a90 기준 코드 참조 검증 후 작성. C v2에 `uncertainty_status`/`uncertainty_reason` 열 추가 결정, A prepared_sha256 변경 명시. |

## 1. Environment (환경)

- 대상 경로: reviewed C data companion (`sers_core/potential_response_reporting.py`), reviewed A publication (`sers_core/reviewed_a_publication.py`).
- 현재 상태 (HEAD 2f50a90에서 확인):
  - C reviewed data의 closed schema `_REVIEWED_DATA_COLUMNS`(:90-117)에 `uncertainty_method`, `uncertainty_kind`, `uncertainty_scope`, `confidence_level`, `scale_factor`, `uncertainty_value`, `lower`, `upper`가 있으나 `_reviewed_data_row`(:2946-2990)가 `_REVIEWED_DATA_UNCERTAINTY_NULLS`(:118-127)를 항상 펼쳐 넣으므로 모든 행에서 null이다.
  - 현재 reviewed family는 `native_fit_residual`, `counterfactual_shapley`, `area_widths`, `voltage_trajectories` 네 개뿐이다 (`_REVIEWED_FAMILY_POLICIES` :2069-2099). `docs/POTENTIAL_RESPONSE.md:327-328`은 이 행들에 "selected uncertainty quantity가 없다"고 명시한다.
  - 저장된 SPOT-summary 불확도(`sd_ddof1`, `sem`, `t_ci{status, confidence_level, lower, upper, df}`, `reml`)는 `diagnostics.spot_summaries`에 있고, `_c_summary_projection`(:6714-6778), `_c_t_ci_projection`(:6652-6675), `_c_uncertainty_projection`(:6922-7030)을 통해 C result projection의 `uncertainty.spot_summary_uncertainty`에 이미 들어간다. 그러나 reviewed CSV 행에는 도달하지 않는다.
  - `t_ci`는 producer `potential_response_observables.py:1621-1689`가 `confidence_level`(기본 0.95)과 Student-t endpoints를 저장한다. status는 `available | unavailable_single_or_missing_spot_variance`만 허용된다 (:6657).
  - A reviewed rows(`_ROW_COLUMNS` :50-64)는 `standard_error`, `uncertainty_status`(`conditional_local_1se | unavailable | not_applicable`), `unavailable_reason`만 가진다. kind/level/scope 열이 없다 (`_resolved_rows` :282-396).
  - C/A reviewed 경로 어디에도 1.96 변환은 없다. C legacy plot은 SD를 SD로 표기한다 (`potential_response_plotting.py:431`, `:546`, `:577` "Reference-state zero SD does not imply zero measurement error").
  - Bootstrap 불확도는 `{"status": "unavailable", "reason": "unregistered_metric_registry"}`로 fail-closed (:7026-7029; W0 §9.4 gate).
- Schema/hash 식별자: `_C_RESULT_SCHEMA_VERSION = "sers-reviewed-result/c/v1"`(:80, hash domain :85), `_REVIEWED_DATA_SCHEMA_VERSION = "sers-reviewed-potential-response-data/v1"`(:88), A data `"sers-reviewed-a-data/v1"`(`reviewed_a_publication.py:701`), A `renderer_revision: "sers-reviewed-a/v2"`(:173).

## 2. Assumptions (가정)

| ID | 가정 | 신뢰도 | 근거 | 틀렸을 때 위험 | 검증 방법 |
|---|---|---|---|---|---|
| AS-1 | reviewed CSV descriptor는 `result_sha256`을 binding만 하고 result projection에 포함되지 않는다. 따라서 CSV 열 채우기만으로는 C result_ref가 변하지 않는다. | High | `PreparedPotentialFigureData.__post_init__`(:3957-3981)가 descriptor에 `references.result_ref.sha256`을 기록할 뿐임 | result_ref 불변 전제가 깨지면 v1 result schema bump 필요 | run 단계 ANALYZE에서 `build_c_references` 전후 hash 비교 테스트 |
| AS-2 | `_c_uncertainty_projection` 출력에 새 key를 추가하면 동일 payload의 result_ref가 바뀐다 (`test_c_result_science_status_and_uncertainty_mutations_change_result_ref`, tests/test_potential_response_reporting.py:1100-1120가 payload-level 불확도 변경이 result_ref를 바꾼다는 것을 고정). | High | result projection에 `uncertainty` 포함 (:7202), digest `_c_digest(_C_HASH_DOMAIN_RESULT, projection)` (:8423, :8479) | 무단 hash drift | 본 SPEC은 result projection을 변경하지 않는 것을 기본안으로 한다 (REQ-V-02) |
| AS-3 | A의 center/height SE는 fit 시점에 `PeakComponentFit.standard_errors`(types.py:1317-1332)로 저장된 값이고, area/FWHM SE는 기존 `publication_quantities`→`propagate_covariance`(nir_publication_quantities.py:15-62)가 저장된 covariance에서 결정론적으로 유도하는 기존 경로이다. | Medium | 코드 확인 | area/FWHM SE가 "새 통계"로 분류될 여지 | 본 SPEC은 해당 기존 경로를 변경·추가하지 않고 결과에 label만 붙인다 |
| AS-4 | SPOT summary의 `sd_ddof1`, `sem`, `t_ci`는 C result projection에 이미 검증된 저장값이다. | High | :6751-6762 | — | characterization test |

## 3. Requirements (EARS)

### Module 1 — Uncertainty field contract (typed registry)

- **REQ-U-01 (Ubiquitous)**: 시스템은 **항상** reviewed A/C 행의 불확도를 다음 typed 필드로 표현해야 한다: `uncertainty_method`, `uncertainty_kind ∈ {standard_error, standard_deviation, confidence_interval, unavailable, not_applicable}`, `uncertainty_scope`, `confidence_level`, `scale_factor`, `uncertainty_value`, `lower`, `upper`, 그리고 행의 `status`/`reason`과 model/record/group identity.
- **REQ-U-02 (Ubiquitous)**: 시스템은 **항상** 각 (source quantity → kind/method/scope) 매핑을 코드 상수 하나(versioned registry)에서만 정의해야 하며, 행 생성 시 문자열을 조합하거나 필드명으로부터 추론하지 않아야 한다 (W0 §9.4 "typed source-path tokens").
- **REQ-U-03 (Unwanted)**: 시스템은 SE 또는 SD로부터 CI를 만들기 위해 1.96 또는 임의의 critical value를 곱**하지 않아야 한다**. `kind ∈ {standard_error, standard_deviation}`이면 `confidence_level`은 **항상** null이다.
- **REQ-U-04 (Unwanted)**: 시스템은 `confidence_level`을 source가 명시적으로 저장한 값(`t_ci.confidence_level`) 외의 출처에서 채우**지 않아야 한다**. 필드명, quantile 이름(q025/q975), 기본값으로부터 0.95를 합성하지 않는다.
- **REQ-U-05 (Unwanted)**: 시스템은 `scale_factor`를 CI 수준으로 해석하거나, 저장값 행에 표시용 ±k를 기록**하지 않아야 한다**. CSV 행은 원 저장값만 담으므로 본 SPEC 범위에서 `scale_factor`는 null이다.
- **REQ-U-06 (Unwanted)**: 시스템은 서로 다른 uncertainty kind를 한 행이나 하나의 error-bar legend로 합치**지 않아야 한다**. 한 관측값에 SD, SEM, t-CI가 모두 저장되어 있으면 kind별로 별도 행을 낸다.

### Module 2 — C reviewed data projection

- **REQ-C-01 (Event-driven)**: **WHEN** reviewed C data가 준비되고 선택된 group/model에 `t_ci.status == "available"`인 SPOT summary가 있으면 **THEN** 시스템은 `kind=confidence_interval`, `method=student_t_interval`, `scope=between_spot`, `confidence_level=<저장된 값>`, `lower`/`upper=<저장된 endpoints>`, `uncertainty_value=null`, `observable_value=<저장된 mean>`인 행을 투영해야 한다.
- **REQ-C-00 (Ubiquitous)**: C v2 closed column tuple은 **항상** `uncertainty_status`와 `uncertainty_reason` 두 열을 추가로 가져야 한다 (A의 기존 `uncertainty_status`/`unavailable_reason`과 대칭). 행의 `status`/`reason`은 관측값(또는 SPOT summary 자체 `status ∈ {available, partial, unavailable}`, :6776)의 의미만 담고, 불확도 상태/사유는 새 두 열에만 기록한다.
- **REQ-C-02 (Event-driven)**: **WHEN** `t_ci.status == "unavailable_single_or_missing_spot_variance"`이면 **THEN** 시스템은 CI 행을 `kind=unavailable`, `confidence_level`/`lower`/`upper=null`, `uncertainty_status="unavailable"`, `uncertainty_reason="unavailable_single_or_missing_spot_variance"`로 투영해야 한다.
- **REQ-C-03 (Event-driven)**: **WHEN** `sd_ddof1` 또는 `sem`이 저장되어 있으면 **THEN** 시스템은 각각 `kind=standard_deviation`(`method=sample_sd_ddof1`) 및 `kind=standard_error`(`method=sample_sem`) 행을 `uncertainty_value=<저장값>`, `confidence_level=null`, `scope=between_spot`로 투영해야 한다.
- **REQ-C-04 (State-driven)**: **IF** 선택된 family 행(`area_widths`, `counterfactual_shapley`, `native_fit_residual`, `voltage_trajectories`)의 observable에 저장된 불확도가 없으면 **THEN** 시스템은 `uncertainty_kind="unavailable"`, 나머지 수치 필드 null, `uncertainty_status="unavailable"`, `uncertainty_reason="no_stored_uncertainty_for_observable"`로 기록해야 하며, 기존 `status`/`reason` 열 값은 v1과 동일하게 유지해야 한다.
- **REQ-C-05 (Unwanted)**: 시스템은 bootstrap/quantile metric을 reviewed 행으로 노출**하지 않아야 한다**. W0 §9.4의 versioned metric registry가 없는 동안 bootstrap은 `unregistered_metric_registry`로 fail-closed를 유지하고, `payload["uncertainty"]`가 비어 있지 않은 payload는 기존대로 거부한다 (:6923-6926).
- **REQ-C-06 (Ubiquitous)**: SPOT-summary 행은 **항상** `approved_band_only`, `calibrated_coverage`, `replication_caveat`, `n_used`/`n_expected`를 scope binding에 보존해야 하며, 비보정(descriptive) 성격을 승격하지 않아야 한다 (W0 §5: `approved_band=False` summary는 새 REML/CI/calibration claim을 허가하지 않는다).

### Module 3 — A reviewed row typing

- **REQ-A-01 (Event-driven)**: **WHEN** A 행에 저장/기존 경로 SE가 있으면 (`uncertainty_status == "conditional_local_1se"`) **THEN** 시스템은 `uncertainty_kind=standard_error`, `uncertainty_scope=local_model_conditional`, `confidence_level=null`, `scale_factor=null`, `uncertainty_method`는 center/height는 `fit_covariance_parameter_se`, area/FWHM는 `covariance_propagation`으로 기록해야 한다.
- **REQ-A-02 (Event-driven)**: **WHEN** A 행의 SE가 없으면 **THEN** 시스템은 `uncertainty_kind=unavailable`과 기존 `unavailable_reason`(예: `parameter_standard_error_unavailable`, `rank_deficient_covariance`)을 그대로 보존해야 한다.
- **REQ-A-03 (State-driven)**: **IF** 행이 `native_fit_residual`의 곡선 행(`uncertainty_status == "not_applicable"`)이면 **THEN** `uncertainty_kind=not_applicable`이고 모든 수치 불확도 필드는 null이다.
- **REQ-A-04 (Unwanted)**: 시스템은 기존 `standard_error`, `uncertainty_status`, `unavailable_reason` 열을 삭제하거나 의미를 바꾸**지 않아야 한다**. 새 열은 추가만 한다.

### Module 4 — Schema versioning and hash identity

- **REQ-V-01 (Ubiquitous)**: CSV 열 값 또는 열 집합이 바뀌므로 시스템은 **항상** `_REVIEWED_DATA_SCHEMA_VERSION`을 `sers-reviewed-potential-response-data/v2`로, A data schema를 `sers-reviewed-a-data/v2`로 올려야 한다. A `PreparedAFigure.prepared_sha256`은 `asdict(row)`를 hash하므로(:207-219) 동일 입력에서도 값이 바뀌며, 이는 의도된 변경으로 문서화한다 (A result_ref/evidence_ref는 불변).
- **REQ-V-02 (Unwanted)**: 시스템은 본 SPEC 구현에서 `_c_uncertainty_projection` 출력 key 집합 또는 값을 변경**하지 않아야 한다**. 따라서 `_C_RESULT_SCHEMA_VERSION`/`_C_HASH_DOMAIN_RESULT`는 v1을 유지하고, 동일 payload의 C result_ref는 변하지 않는다. 만약 result projection 변경이 불가피해지면 v2 result schema + 새 hash domain + v1 reader 유지가 선행되어야 하며 이는 별도 SPEC 개정 대상이다.
- **REQ-V-03 (Unwanted)**: 시스템은 기존에 발행된 result_ref, evidence_ref, data sha256, receipt, package manifest를 재작성하거나 재해시**하지 않아야 한다**.
- **REQ-V-04 (Event-driven)**: **WHEN** v1 data descriptor/receipt를 읽으면 **THEN** 시스템은 이를 지원 구버전으로 검증·수용해야 하고, **WHEN** 알 수 없는 version을 읽으면 **THEN** 명시적으로 거부해야 한다 (W4c checklist :185). HEAD에서 C `_REVIEWED_DATA_SCHEMA_VERSION`은 :88(정의)과 :3966(descriptor 기록)에서만 쓰이며 data schema_version을 검사하는 C reader가 없으므로, C 측 validator는 신규 작성 대상이다.
- **REQ-V-05 (State-driven)**: **IF** figure 픽셀/벡터 출력이 바뀌지 않으면 **THEN** A `renderer_revision`(`sers-reviewed-a/v2`) 및 C family `layout_revision`/`renderer_policy`는 유지한다. 출력이 바뀌는 경우에만 bump한다.

### Module 5 — No-computation guarantee and true zero

- **REQ-N-01 (Unwanted)**: 시스템은 save/export/prepare 시점에 fitter, reviewed-run, bootstrap, sensitivity, REML, Student-t critical value 계산을 호출**하지 않아야 한다**. 본 SPEC이 **추가**하는 모든 불확도 값은 저장된 payload/result 값의 복사이다. 기존 A `publication_quantities → propagate_covariance` 경로(`_resolved_rows` :343-347)는 HEAD 동작 그대로 유지하며 본 SPEC의 변경·확장 대상이 아니다.
- **REQ-N-02 (Ubiquitous)**: 시스템은 **항상** 유한한 0(`sd_ddof1 == 0.0`, `uncertainty_value == 0.0`, 0-width CI)을 0으로 보존해야 하며, missing(null + reason)과 구분해야 한다. 0을 null로, null을 0으로 바꾸지 않는다.
- **REQ-N-03 (Unwanted)**: 시스템은 지원되지 않거나 registry에 없는 metric을 추정값으로 채우**지 않아야 한다**. 항상 `uncertainty_kind=unavailable` + reason을 낸다.
- **REQ-N-04 (Optional)**: **가능하면** 문서 `docs/POTENTIAL_RESPONSE.md`의 "Reviewed CSV data companion" 절을 v2 계약(REQ-U/C/A)으로 갱신한다.

## 4. Specifications (명세)

### 4.1 Mapping registry (proposed, W4c "매핑을 코드 변경 전에 확정")

| Source (stored) | kind | method | scope | confidence_level | value 필드 |
|---|---|---|---|---|---|
| C `spot_summaries[*].t_ci` status=available | confidence_interval | student_t_interval | between_spot | `t_ci.confidence_level` | lower/upper; `df`는 scope binding |
| C `t_ci` status=unavailable_single_or_missing_spot_variance | unavailable | student_t_interval | between_spot | null | null; uncertainty_reason=status 문자열 |
| C `spot_summaries[*].sd_ddof1` (non-null) | standard_deviation | sample_sd_ddof1 | between_spot | null | uncertainty_value |
| C `spot_summaries[*].sem` (non-null) | standard_error | sample_sem | between_spot | null | uncertainty_value |
| C sd/sem null | unavailable | 각 method | between_spot | null | null; uncertainty_reason=`single_spot_status` 또는 `not_recorded` |
| C 기존 4 family 행 | unavailable | null | null | null | null; uncertainty_reason=`no_stored_uncertainty_for_observable` |
| C bootstrap / REML | (행 없음) | — | — | — | 범위 외, fail-closed 유지 |
| A center/height `conditional_local_1se` | standard_error | fit_covariance_parameter_se | local_model_conditional | null | uncertainty_value = standard_error |
| A area/FWHM `conditional_local_1se` | standard_error | covariance_propagation | local_model_conditional | null | uncertainty_value = standard_error |
| A `unavailable` | unavailable | 위와 동일 | local_model_conditional | null | null; 기존 unavailable_reason |
| A `not_applicable` | not_applicable | null | null | null | null |

method/scope 토큰은 신규 label이며 run 단계 ANALYZE에서 기존 문서/코드 용어와 대조 후 확정한다 (Open Decision OD-2).

### 4.2 Open decisions (run 이전 사용자 확인 필요)

- **OD-1 SPOT-summary 행의 부착 위치**: 현재 4개 reviewed family 중 어느 것도 SPOT summary를 소비하지 않는다. 권장안: 선택된 figure의 group/model과 일치하는 SPOT summary를 같은 v2 CSV에 `binding_kind="spot_summary"` 행으로 추가 (새 figure family 없음). 대안: 별도 data-only companion. 어느 쪽이든 figure 출력은 변하지 않아야 한다 (REQ-V-05).
- **OD-2 method/scope 토큰 명칭** (4.1 표).

### 4.3 Out of scope

- 새 estimator, bootstrap registry(W0 §9.4 gate), REML 재계산, calibrated coverage claim, CPA 경로, figure error-bar 표현 변경.

## 5. Traceability

| REQ | Source | plan.md | acceptance.md |
|---|---|---|---|
| REQ-U-01..06 | addendum §7 uncertainty 필드; checklist §10 :181-182 | M1 | AC-1, AC-2, EC-2 |
| REQ-C-01..06 | W0 §9.3 SPOT summary 행, §9.4 | M2 | AC-1, EC-1, EC-3, EC-6 |
| REQ-A-01..04 | checklist §10 :181; T15 | M3 | AC-3 |
| REQ-V-01..05 | checklist §10 :185; test :1100-1120 | M4 | AC-4, EC-5 |
| REQ-N-01..04 | checklist §10 :180, :186; W0 §5 | M5 | EC-4, EC-7 |

## Resolved decisions (2026-09-23)

- OD-1: attach SPOT summary t-CI/SD rows to the same v2 CSV as binding_kind="spot_summary" rows matching the selected figure group/model; figure output unchanged.
