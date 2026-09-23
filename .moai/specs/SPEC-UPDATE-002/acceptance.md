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

# SPEC-UPDATE-002 인수 기준

모든 시나리오는 NOT RUN 상태로 정의한다. 실행은 `/moai run SPEC-UPDATE-002` 단계에서 한다.

## 주요 시나리오

### AC-1: start audit가 bounds·noise state와 함께 evidence에만 보존된다 (REQ-1.1, 1.2, 2.1)

- **Given** 고정 seed와 입력으로 실행한 A 분석 결과가 있고
- **When** `build_a_references(result)`로 reference를 생성하면
- **Then** evidence projection의 A optimization audit에 각 start의 `event_id`, `start_kind`, `parent_event_id`, `bounds`, initial/final parameters, `objective_kind`, `noise_state`, `penalty_policy`, status/message, `nfev`/`max_nfev`가 존재하고
- **And** result projection에는 이 audit 필드가 존재하지 않으며
- **And** 변경 전 코드로 만든 result_ref sha256과 같은 값이다(수치 경로 불변).

### AC-2: Panel이 저장 순서대로 A audit를 표시한다 (REQ-4.1, 4.4)

- **Given** A 결과가 준비되어 `prepare_a_result_review()`가 reference를 반환했고
- **When** Panel 결과 섹션이 렌더링되면
- **Then** A audit 섹션이 evidence에 저장된 start 순서대로 행을 표시하고
- **And** noise state별로 구분되어 서로 다른 state의 objective를 단일 순위로 합치지 않으며
- **And** C pane의 audit 표시와 별도 context로 렌더링된다.

### AC-3: 잔차 lag-1 라벨이 표시된다 (REQ-5.1, 5.2)

- **Given** lag-1이 계산된 A fit이 있고
- **When** 잔차 진단이 표시되면
- **Then** 값과 함께 residual kind `standardized`, 정의 id `consecutive_retained_fit_vector/v1`, scope(`record_id`, `region_id`, `matrix_id|null`, `choice_id`), retained point 수, pair 수(= point 수 - 1)가 표시되고
- **And** "native-adjacent" 또는 "whitened" 라벨은 나타나지 않는다.

## Edge 시나리오

### AC-E1: audit-only 변경은 evidence_ref만 바꾸고 receipt를 retire한다 (REQ-3.1, 3.3)

- **Given** A 결과에 대해 `approve_a_result_review()`로 받은 receipt가 있고
- **When** 과학적 결과는 그대로 두고 audit 필드 하나(예: 한 start의 `message`)만 바꾼 결과로 reference를 다시 만들면
- **Then** `evidence_ref.sha256`은 달라지고 `result_ref.sha256`은 같으며
- **And** workflow는 이전 receipt를 현재 결과의 승인으로 인정하지 않고(stale 오류 또는 `_retire_a_result_review` 후 `a_result_review is None`), 재준비·재승인을 요구한다.

### AC-E2: A key 삽입 순서는 무관하고 record 순서는 의미가 있다 (REQ-3.2, T20)

- **Given** 같은 A 결과에서 audit/context mapping의 key 삽입 순서만 바꾼 사본과 records(또는 start sequence) 순서를 바꾼 사본이 있고
- **When** 각각 reference를 만들면
- **Then** key 순서만 바꾼 사본은 result_ref와 evidence_ref sha256이 모두 원본과 같고
- **And** projection의 top-level key는 정렬된 canonical 순서이며
- **And** records 순서를 바꾼 사본은 result_ref와 evidence_ref sha256이 모두 원본과 다르다(evidence는 `result_ref_sha256`을 포함, `reporting.py:3652`).
- **And** start event sequence 순서만 바꾼 사본은 result_ref는 같고 evidence_ref는 다르다.

### AC-E3: nonfinite 값은 null+reason으로 저장·표시된다 (REQ-1.3, 4.2)

- **Given** solver가 nonfinite cost 또는 nfev 미제공을 반환한 start가 있고
- **When** audit가 기록되고 Panel에 표시되면
- **Then** 해당 필드는 `null`이고 대응 `*_reason`(예: `solver_nfev_unavailable`, nonfinite reason)이 저장되며
- **And** Panel은 값 대신 reason 문자열을 표시하고 NaN/Infinity를 출력하지 않는다(`allow_nan=False`).

### AC-E4: lag-1 unavailable reason이 표시된다 (REQ-5.3)

- **Given** retained point가 1개 이하이거나 중심화 분모가 0이거나 결과가 nonfinite인 fit이 있고
- **When** 잔차 진단이 표시되면
- **Then** lag-1 값 대신 해당 unavailable reason이 표시되고 pair 수는 사용 가능한 값 또는 0으로 표시된다.

### AC-E5: audit 렌더링은 solver를 호출하지 않는다 (REQ-4.3, 2.4)

- **Given** 준비된 A reference가 있고 fitter/solver 진입점(`least_squares` 등)과 `standardized_residual_diagnostics`가 호출 시 실패하도록 monkeypatch되어 있으며
- **When** Panel A audit 섹션과 잔차 라벨을 렌더링하고 evidence JSON을 저장하면
- **Then** 호출 횟수는 0이고 렌더링은 성공한다.

### AC-E6: 수치 정책 불변 (REQ-1.4, 1.5)

- **Given** 기존 iterative recovery/model-selection 시험 세트와 rounds 입력 0, 7, `True`가 있고
- **When** 변경 후 실행하면
- **Then** 모든 기존 시험이 통과하고 rounds 0/7/bool은 기존과 같이 거부되며
- **And** continuation start는 independent start 수를 늘리지 않고, 낮은 objective의 flagged 해와 not-attempted 모델이 audit에 남는다.

### AC-E7: 과거 v1 evidence 읽기 (REQ-2.2)

- **Given** `sers-a-optimization-audit/v1` evidence fixture가 있고
- **When** 검증·표시하면
- **Then** 오류 없이 읽히고 v2 전용 필드는 "not recorded"로 표시되며 과거 ID는 재기록되지 않는다.

## 품질 게이트

- 위 시나리오 전부에 대응하는 자동 시험 존재, placeholder/skip 없음.
- 기존 `tests/test_a_optimization_audit.py` 및 A reference/workflow 시험 통과.
- LSP 오류 0, lint 오류 0, 변경 파일 커버리지 85% 이상.

## Definition of Done

- spec.md의 모든 REQ가 하나 이상의 AC에 연결되고 시험으로 검증됨.
- result_ref 불변과 evidence_ref 변경(기존 receipt retire)이 CHANGELOG에 문서화됨.
- `sers_panel/refit_audit.py`는 수정되지 않았거나, 수정했다면 실제 consumer 연결 근거가 기록됨.
