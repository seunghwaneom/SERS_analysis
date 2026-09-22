---
id: SPEC-UPDATE-002
version: 0.1.0
status: draft
created: 2026-09-23
updated: 2026-09-23
author: 승환
priority: high
lifecycle_level: spec-first
title: "Retain the A start-unit optimization audit in evidence, surface it in Panel, and label residual diagnostics (W3)"
related:
  - SPEC-UPDATE-001 (병행 가능, 독립)
sources:
  - docs/SERS_AC_checklist_revision_proposal_20260921.md §7, T03-T06, T20
  - docs/SERS_plan_review_addendum_20260921.md §2, §6, §7 (잔차)
  - docs/SERS_AC_W0_qualification_20260921.md §4, §9.1 (U-A1)
---

# SPEC-UPDATE-002: A start 단위 optimization audit의 evidence 보존, Panel 표시, 잔차 진단 라벨링 (W3)

## HISTORY

| Version | Date | Author | Change |
|---|---|---|---|
| 0.1.0 | 2026-09-23 | 승환 | 최초 draft. HEAD `2f50a90` 기준 소스 확인 후 작성. |

## 관계

- SPEC-UPDATE-001과 같은 시기에 진행할 수 있으나 **독립**이다. 이 SPEC은 다른 SPEC의 산출물을 선행 조건으로 요구하지 않으며, 다른 SPEC의 파일을 수정하지 않는다.
- 체크리스트 §7의 O1(first-eligible/best-finite 수치 정책 실험)은 이 SPEC의 범위가 아니다.

## 1. Environment (환경)

HEAD `2f50a90`에서 확인한 현재 상태 (모든 줄 번호는 이 revision 기준):

- **Core audit 생성**: `sers_core/fitters.py`
  - `_audit_parameters` (:1236), solver 경계 metadata `objective_kind="weighted_residual_sse"`, `status`/`status_reason`, `message`/`message_reason`, `nfev`/`nfev_reason`, `max_nfev` (:1276-1375, `_audit_optional_int` :1347).
  - start event: `event_id`, `round`, `attempt_index`, `start_kind`(`continuation`/`independent_generated`/`regenerated_start`), `parent_event_id`, `initial_parameters`/`final_parameters`/`retained_parameters` (:3319-3345). `audit_rng_seed` (:1234).
  - 기존 시험: `tests/test_a_optimization_audit.py` (warm reuse, exception/nonfinite, choice/record outcome, continuation snapshot 불변, failed lineage, preflight no-solver).
  - **부재**: start별 parameter bounds, A noise state/penalty 정의를 명시하는 필드.
- **Reference 경계**: `sers_core/reporting.py`
  - `_A_PREPROCESSING_FIELDS`(:1883-1907)는 `iterative_refit`, `optimization_audit`를 포함하고, `_A_RESULT_PREPROCESSING_FIELDS`(:1908-1924)는 `optimization_audit`를 제외한다. `_A_DIAGNOSTIC_FIELDS`(:1925-1945)에 `final_optimization_audit`가 있다.
  - `_a_result_projection`(:3560-3622)은 `preprocessing`을 `scientific_only=True`로 넣고 `diagnostics`를 포함하지 않는다. `_a_evidence_projection`(:3639-3669)은 전체 `preprocessing`, `diagnostics`, `audit`를 포함한다.
  - `_a_validate_optimization_audit`(:2286)는 `sers-a-optimization-audit/v1` envelope(`schema`/`stage`/`regions`), region/choice/matrix/run 행을 `_a_closed`로 닫아 검증하지만, run의 `rounds`/`events` 원소는 `_closed_sequence`로 sequence 형태만 검증한다(:2346-2378). 따라서 start event 행에 필드를 추가하는 것은 validator를 깨지 않으나, envelope/matrix/run 행에 필드를 추가하면 validator 갱신이 필요하다.
  - 보존 경로: `sers_core/pipeline.py`의 `_assessment_optimization_audit`(:849)와 `_merge_assessment_optimization_audit`(:926)가 fitter 이력을 `preprocessing.optimization_audit`에, `_final_optimization_audit`(:957, 호출 :1395, 저장 :1480)가 `diagnostics.final_optimization_audit`에 넣는다. HEAD 기준 start 단위 audit는 이미 evidence에 보존된다(qualification §4의 "transient/partial" 서술은 이전 상태). 이 SPEC의 "Retain"은 **보강된** audit가 같은 경로로 누락 없이 보존되는 것을 뜻한다.
  - `_a_audit_payload`(:3625-3636)는 비어 있는 `sers-a-audit/v1` registry만 허용하는 stub이다.
- **Workflow**: `sers_core/session_workflow.py`의 `AResultReviewReceipt`(:155)는 `result_sha256`과 `evidence_sha256`을 함께 묶는다. `approve_a_result_review`(:1696)는 두 digest를 현재 reference와 비교하고 불일치 시 `_invalidate_a_evidence`를 호출한다. `_retire_a_result_review`(:619). audit-only 변경이 receipt를 retire시키는 workflow 수준 시험은 없다.
- **Panel**: `sers_panel`에서 A의 `optimization_audit`를 표시하는 코드는 없다. `sers_panel/sections/results.py`(:99-107, :329-336)는 A 결과·근거 준비/승인과 evidence JSON을 제공한다. C audit 표시는 `sers_panel/sections/potential.py`의 `_audit_text`(:260), `_audit_entry_fields`(:271), `_audit_sequence_html`(:293), `_noise_history_html`(:343), `_record_context_html`(:392), `_model_audit_html`(:430)에 있다.
- **잔차**: A lag-1은 `standardized_residual_diagnostics`(`fitters.py:1498-1550`)가 retained standardized vector의 인접 위치로 계산하며(pair 수 = size-1, `size<=1`/denominator 0/nonfinite이면 `None`), kind/window/pair-count 라벨이 없다. `cpa_band.BandModelFit.residual_lag1`(`cpa_band.py:70`, :383)은 같은 값을 재사용한다. C pane은 lag/pair 진단을 계산하지 않는다고 표시한다(`potential.py:424`).
- **`sers_panel/refit_audit.py`**: `sers_panel/sections/models.py:152,158`에서 import되지만 `optimization_audit`를 읽지 않는다.
- **T20 부재**: A reference의 key 삽입 순서 무관성/record 순서 의미 시험이 없다. C에는 `tests/test_potential_response_reporting.py:1081` `test_c_reference_keys_are_canonical_and_sequence_is_meaningful`이 있다.

## 2. Assumptions (가정)

| ID | 가정 | 신뢰도 | 근거 | 틀렸을 때 위험 | 검증 방법 |
|---|---|---|---|---|---|
| A1 | `optimization_audit`/`final_optimization_audit`는 evidence_ref에만 들어가고 result_ref에 들어가지 않는다. | High | `reporting.py:1908-1924`, `:3560-3622` | audit 추가가 result_ref를 바꿔 과학적 identity가 흔들림 | T20 audit-only mutation 시험 |
| A2 | start별 bounds는 start 생성 시점의 `lower`/`upper` 배열에서 이미 사용 가능하며 새 계산이 필요 없다. | High | `fitters.py:3315-3318` (candidate clamp) | 추가 계산이 필요하면 범위 재검토 | ANALYZE 단계 소스 확인 |
| A3 | A의 noise state는 C의 반복 common-noise와 다르며 A는 추정-noise Gaussian likelihood(`likelihood="estimated_noise_gaussian"`, `fitters.py:1152`)와 robust noise sigma를 사용한다. | Medium | `fitters.py:1152-1217`, `:1414` | 잘못된 라벨이 T05 비교를 오도 | 소스 재확인 후 값 enum 확정 |
| A4 | A 잔차 lag-1은 record 경계를 넘지 않지만 masked/native gap은 넘을 수 있다. | High | qualification §4, `fitters.py:4135`, `:4559` | 라벨이 과장됨 | 호출부 재확인 |
| A5 | audit 필드 추가로 모든 기존 A 결과의 evidence_ref가 바뀌고 기존 receipt는 retire된다. 이는 의도된 동작이다. | High | addendum §2 | 사용자 혼란 | plan.md 위험 항목, 릴리스 노트 |

## 3. Requirements (EARS)

### Module 1: Core start audit 필드 보강 (Priority High)

- **REQ-1.1 (Event-Driven)**: **When** A fitter가 start event를 생성하면, 시스템은 **shall** 해당 start에 실제 적용된 lower/upper parameter bounds를 기존 `_audit_parameters`와 같은 표현(유한값 또는 null+reason)으로 기록한다.
- **REQ-1.2 (Ubiquitous)**: 시스템은 **shall** A audit의 각 solver 경계 기록에 objective kind, objective context, noise state(likelihood 종류, noise 추정 근거, final-pass 해당 여부 `not_applicable` 등), penalty 정의를 명시적 필드로 기록한다.
- **REQ-1.3 (Unwanted)**: **If** 값이 nonfinite이거나 solver가 제공하지 않으면, **then** 시스템은 **shall** 기존 `X`/`X_reason` 관례(`nfev`/`nfev_reason`)대로 null과 reason을 기록하고 임의 값으로 대체하지 않는다.
- **REQ-1.4 (Unwanted)**: 시스템은 ranking, winner 선택, numerical gates, rounds 검증(정확한 정수 1..6, 0/7/bool 거부), 기본값, seed/schedule, objective 정의를 변경**하지 않아야 한다**.
- **REQ-1.5 (Ubiquitous)**: 시스템은 **shall** continuation start를 independent start 수에 포함하지 않고, 낮은 objective의 flagged 해와 not-attempted 모델을 숨기지 않는다 (T03/T04/T06).

### Module 2: Evidence 보존과 schema 소유권 (Priority High)

- **REQ-2.1 (Ubiquitous)**: 시스템은 **shall** 보강된 start audit를 evidence_ref projection 안의 단일 소유 위치에만 보존하고 result_ref projection에는 포함하지 않는다.
- **REQ-2.2 (Event-Driven)**: **When** `_a_closed`로 닫힌 envelope/region/matrix/run 행의 필드 집합이 바뀌면, 시스템은 **shall** validator(`_a_validate_optimization_audit`)를 새 schema version으로 갱신하고 과거 schema의 ID 정의를 재기록하지 않는다. start event 행에만 필드를 추가하는 경우 schema bump는 요구하지 않는다.
- **REQ-2.5 (Event-Driven)**: **When** pipeline이 fitter audit를 evidence로 옮기면(`_assessment_optimization_audit`, `_final_optimization_audit`), 시스템은 **shall** 보강된 start event 필드를 부분 복사 없이 그대로 보존한다.
- **REQ-2.3 (State-Driven)**: **While** `_a_audit_payload` registry가 W3 소유 위치로 선택되지 않은 상태이면, 시스템은 **shall** 기존 빈 registry 계약을 유지하고 같은 audit를 두 위치에 중복 저장하지 않는다.
- **REQ-2.4 (Unwanted)**: 시스템은 저장(save) 시점에 새 통계나 진단을 계산**하지 않아야 한다**. evidence는 fit 시점 producer가 기록한 값만 담는다.

### Module 3: Workflow receipt 무효화와 T20 결정성 (Priority High)

- **REQ-3.1 (Event-Driven)**: **When** audit-only 필드가 바뀌면, 시스템은 **shall** evidence_ref sha256을 바꾸고 result_ref sha256은 유지하며, 기존 `AResultReviewReceipt`를 retire/거부한다.
- **REQ-3.2 (Ubiquitous)**: 시스템은 **shall** 같은 승인된 A projection에 대해 object key 삽입 순서와 무관하게 같은 reference를 생성하고, 의미 있는 record/start 순서의 변경은 다른 reference로 구분한다.
- **REQ-3.3 (Unwanted)**: 시스템은 진단이 result_ref에서 제외되었다는 이유로 evidence가 바뀐 receipt를 유지**하지 않아야 한다**.

### Module 4: Panel A audit 표시 (Priority Medium)

- **REQ-4.1 (Event-Driven)**: **When** 사용자가 A 결과·근거를 준비하면, Panel은 **shall** evidence projection에 저장된 start audit를 저장 순서대로 표시한다 (start id/kind/parent, round, bounds, initial/final parameters, objective kind/value, status/message, noise state, nfev/budget, eligibility/reasons).
- **REQ-4.2 (Unwanted)**: **If** 저장 값이 null이면, **then** Panel은 **shall** reason을 함께 표시하고 값을 추정·재계산하지 않는다.
- **REQ-4.3 (Unwanted)**: Panel은 audit 표시를 위해 solver, fitter 또는 새 진단 계산을 호출**하지 않아야 한다**.
- **REQ-4.4 (Unwanted)**: 시스템은 서로 다른 noise state/iteration의 objective 값을 단일 최저값 순위로 합쳐 표시**하지 않아야 한다** (T05).
- **REQ-4.5 (Unwanted)**: A audit와 C audit는 별도 context로 유지하고 C의 표시 코드나 schema를 A에 공유 schema로 병합**하지 않아야 한다**. 재사용은 렌더링 helper 패턴 수준으로 한정한다.

### Module 5: 잔차 진단 라벨링 (Priority Medium)

- **REQ-5.1 (Ubiquitous)**: 시스템은 **shall** 기존 A lag-1 값을 재사용하고 residual kind(`standardized`), 정의 id(`consecutive_retained_fit_vector/v1`), scope(`record_id`, `region_id`, `matrix_id|null`, `choice_id`), retained point 수, pair 수, availability와 unavailable reason을 함께 표시한다.
- **REQ-5.2 (Unwanted)**: 시스템은 기존 값을 native-adjacent 또는 whitened로 재라벨**하지 않아야 하며**, raw/standardized/whitened를 구분한다.
- **REQ-5.3 (Event-Driven)**: **When** lag-1이 계산되지 않았으면(점 1개 이하, 분모 0, nonfinite), 시스템은 **shall** 해당 unavailable reason을 표시한다.
- **REQ-5.4 (State-Driven)**: **While** C pane이 표시 중이면, 시스템은 **shall** 기존 common-noise final pass와 logdet 포함 likelihood를 교체하지 않고 저장된 값의 context 라벨만 표시하며, C에 대한 새 lag 계산을 추가하지 않는다.
- **REQ-5.5 (Optional)**: **Where** retained source-index mapping이 별도로 승인되면, `same_record_consecutive_native_index/v1` 통계를 fit 시점에 추가할 수 있다. 이 SPEC에서는 구현하지 않는다.

## 4. Specifications (명세)

- 모듈 수: 5 (Core audit, Evidence, Workflow/T20, Panel, Residual label).
- schema: 권장안은 bounds/noise_state/penalty_policy를 start event 및 solver 경계 기록(sequence 원소)에 두어 `sers-a-optimization-audit/v1` validator를 유지하는 것이다. 닫힌 행에 필드가 필요하면 `sers-a-optimization-audit/v2`로 올리고 v1 읽기 경로를 보존한다.
- null+reason 관례: 기존 `*_reason` 필드 패턴을 유지한다.
- volatile 값(timing)은 evidence identity 계약에 포함하지 않는다(`execution_timing_seconds`의 기존 처리 유지).
- 수치 경로 불변: 동일 입력/seed에서 region 결과, 선택 모델, 불확도, result_ref sha256이 변경 전과 같다.

## 5. Traceability

| REQ | 체크리스트/근거 | Acceptance |
|---|---|---|
| REQ-1.x | §7, T03/T04/T06 | AC-1, AC-E6 |
| REQ-1.2, REQ-4.4 | §7 T05, addendum §6 | AC-2, AC-E5 |
| REQ-2.x | addendum §2, W0 §9.1 (`iterative_refit` 행) | AC-1, AC-E1 |
| REQ-3.x | T20, addendum §2 | AC-E1, AC-E2 |
| REQ-4.x | §7 | AC-2, AC-E3, AC-E5 |
| REQ-5.x | addendum §7 잔차, W0 §4 | AC-3, AC-E4 |

TAG: `SPEC-UPDATE-002`

## Resolved decisions (2026-09-23)

- A overlay registry: keep `_a_audit_payload` registry empty; start audit stays in evidence via the existing pipeline path.
