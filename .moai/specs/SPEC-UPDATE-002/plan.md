---
id: SPEC-UPDATE-002
version: 0.1.0
status: draft
created: 2026-09-23
updated: 2026-09-23
author: 승환
priority: high
lifecycle_level: spec-first
---

# SPEC-UPDATE-002 구현 계획

## 접근 원칙

- audit는 **읽기 전용 기록**이다. 수치 경로(ranking, gates, rounds 1..6, 기본값, seed, objective)는 건드리지 않는다.
- DDD 순서: ANALYZE(현재 audit 생성·reference 경계 재확인) → PRESERVE(기존 `tests/test_a_optimization_audit.py` 및 result_ref 불변 characterization) → IMPROVE(필드 추가, schema bump, Panel 표시).
- 새 hash 계층·관리자·ledger를 만들지 않는다. 기존 `AReference`/`AReferenceBundle`/`AResultReviewReceipt`를 그대로 사용한다.
- A와 C audit는 별도 context다. `potential.py` helper는 패턴만 참고하고 A 전용 렌더러를 둔다.

## 마일스톤 (우선순위 기반)

### Primary Goal (Priority High): M1 Core audit 필드 + M2 Evidence schema

파일/심볼:
- `sers_core/fitters.py`
  - start event 생성부(:3319-3345): `bounds` 필드 추가 (lower/upper, `_audit_parameters`(:1236) 표현 재사용).
  - solver 경계 metadata 생성부(:1276-1375): `noise_state`, `penalty_policy` 명시 필드 추가. `objective_kind`/`objective_context`는 유지.
  - `_VoltageOptimizationState`(:1224-1234) 및 `_voltage_audit_payload`(:1381) 호출부(:3127, :3560, :3729) 확인.
- `sers_core/reporting.py`
  - `_a_validate_optimization_audit`(:2286): start event 원소는 `_closed_sequence`로만 검증되므로 event 필드 추가는 v1 유지 가능. 닫힌 행(envelope/region/matrix/run)에 필드가 필요할 때만 v2 추가 및 v1 읽기 경로 보존. assessment/final 두 stage 모두 확인.
- `sers_core/pipeline.py`: `_assessment_optimization_audit`(:849), `_merge_assessment_optimization_audit`(:926), `_final_optimization_audit`(:957)가 보강 필드를 부분 복사 없이 옮기는지 확인(REQ-2.5).
  - `_A_RESULT_PREPROCESSING_FIELDS`(:1908), `_a_result_projection`(:3560): 변경 없음 확인(audit가 result에 들어가지 않음).
  - `_a_audit_payload`(:3625): **결정 항목**. 권장안은 W3 audit 소유 위치를 기존 `preprocessing.optimization_audit`(assessment) + `diagnostics.final_optimization_audit`(final)로 두고, `sers-a-audit/v1` registry는 빈 상태 유지. W0-I에서 registry를 소유자로 확정하면 그 경우에만 registry를 확장하고 기존 위치와 중복하지 않는다.
- `tests/test_a_optimization_audit.py`: bounds, noise_state, null+reason, continuation 비카운트 시험 추가.

선행 확인: rounds 검증은 기존 정확한 정수 1..6 검증을 재사용(새 검증 금지).

### Secondary Goal (Priority High): M3 Workflow receipt + T20

파일/심볼:
- `sers_core/session_workflow.py`: `prepare_a_result_review`(:1683), `approve_a_result_review`(:1696), `_retire_a_result_review`(:619), `_current_a_references`(:1674). 코드 변경은 원칙적으로 없음; 시험으로 현재 동작을 고정한다. 결함이 발견될 때만 수정.
- 신규 시험(예: `tests/test_a_reference_t20.py` 또는 기존 A reference 시험 파일 확장):
  - audit-only mutation → evidence sha 변경, result sha 동일, 기존 receipt 승인 거부/retire.
  - key 삽입 순서 무관, record/start 순서 의미 (`tests/test_potential_response_reporting.py:1081` 기법을 A에 적용).

### Final Goal (Priority Medium): M4 Panel A audit 표시

파일/심볼:
- `sers_panel/sections/results.py`: `result_review_evidence`(:104) 부근에 A audit 섹션 추가. 입력은 `workflow.prepare_a_result_review()`가 반환한 `references.evidence_ref.projection`뿐.
- A 전용 렌더 helper(같은 파일 또는 `sers_panel/sections/a_audit.py` 신규): `potential.py`의 `_audit_text`/`_audit_sequence_html` 패턴(저장 순서 보존, null→reason, `sort_keys=False`)을 따르되 C 필드명(`noise_rho`, `final_noise_pass`)을 공유하지 않는다.
- noise state별 그룹 표시; cross-state 단일 순위 금지.
- `sers_panel/refit_audit.py`: `sections/models.py:152,158`에서 consumer가 존재하나 `optimization_audit`를 읽지 않으므로 **범위 외**. 실제 연결이 필요해질 때만 수정.

### Final Goal (Priority Medium): M5 잔차 라벨 (필수 범위, REQ-5.5만 선택)

파일/심볼:
- `sers_core/fitters.py` `standardized_residual_diagnostics`(:1498-1550): 값 계산 불변. 라벨(kind, 정의 id, point/pair 수, reason)은 fit 시점 evidence 기록 또는 표시 시점의 정적 descriptor 중 하나로 제공. 저장 시점 계산 금지.
- 라벨이 result_ref 소속 필드에 추가되면 result_ref가 바뀌므로, 라벨은 evidence 전용 위치 또는 표시 전용으로 둔다(ANALYZE에서 lag 값의 현재 저장 위치 확인 필수).
- `sers_core/cpa_band.py:70,383`: 같은 값 재사용 사실만 문서화, 재계산 없음.
- `sers_panel/sections/potential.py:392-424`: C 문구는 저장된 context 라벨만 명확히 하고 새 lag 계산 없음. common-noise final pass/logdet likelihood 교체 금지.

## 의존 관계

M1 → M2 → M3(시험은 M2 schema 확정 후) → M4. M5는 M2 이후 독립 진행 가능. SPEC-UPDATE-001과는 독립.

## 위험과 대응

| 위험 | 영향 | 대응 |
|---|---|---|
| **모든 기존 A 결과의 evidence_ref 변경** | audit 필드 추가로 새로 생성되는 모든 A evidence projection의 sha256이 바뀌며, 이전에 승인된 `AResultReviewReceipt`는 현재 reference와 불일치하여 retire된다. | 의도된 동작(addendum §2)으로 문서화. 과거 ID/receipt를 재기록하지 않는다. CHANGELOG와 Panel 안내에 "재검토 필요" 명시. result_ref는 불변임을 시험으로 증명. |
| audit 필드가 result_ref로 누출 | 과학적 identity 변경 | T20 시험, `_A_RESULT_PREPROCESSING_FIELDS`와 `_a_result_projection` 불변 확인. |
| 수치 경로 오염(추가 solver 호출, seed 소비) | 결과 변경 | 동일 입력 before/after region 결과·result_ref 동일성 characterization. RNG 소비 순서 불변 확인. |
| v1 evidence 읽기 실패 | 과거 산출물 불가 | v1 validator 보존, v1 fixture 읽기 시험. |
| A/C schema 혼동 | T05 오해 | A noise_state enum을 C와 다른 명칭으로 정의, 별도 렌더러. |
| lag-1 라벨 과장 | 잘못된 과학적 해석 | `consecutive_retained_fit_vector/v1` 고정, native-adjacent/whitened 금지 시험. |
| Panel 렌더링이 재계산 유발 | 성능·정합성 | 렌더 경로에서 fitter/solver monkeypatch로 호출 0회 시험. |

## 품질 게이트

- 기존 A iterative recovery/model-selection 시험 및 `tests/test_a_optimization_audit.py` 통과.
- 신규 시험: acceptance.md의 모든 시나리오.
- LSP/lint 오류 0, 커버리지 목표 85% (변경 파일 기준).
