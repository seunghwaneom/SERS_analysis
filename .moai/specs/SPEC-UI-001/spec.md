---
id: SPEC-UI-001
version: 0.1.0
status: draft
created: 2026-09-23
updated: 2026-09-23
author: 승환
priority: high
lifecycle_level: spec-first
---

# SPEC-UI-001: Batch lifecycle count invariant, user-review axis, and CN logical-vs-job counts (T07)

## HISTORY

| Version | Date | Author | Change |
|---|---|---|---|
| 0.1.0 | 2026-09-23 | 승환 | 최초 초안. AC 개정 제안 §6 T07 [R12], 계획 비평 부록 §9, 개선 명세 §2.1을 HEAD `2f50a90` 코드와 대조해 작성 |

## 1. Environment

- 저장소: `D:\Google\.SERS_analysis`, 기준 HEAD `2f50a90`.
- 상태 어휘(변경 금지): `BatchUnitStatus` = `not_run`, `running`, `completed_eligible`, `completed_review_required`, `failed`, `cancelled` (`sers_core/batch_plan.py:13-20`). `_TERMINAL` (`:26-28`), `_ALL_STATUSES` (`:29-32`).
- band-unit 원장: `BandLedgerEntry` (`batch_plan.py:121-130`), `RecordLedgerEntry.bands: tuple[BandLedgerEntry, ...]` (`:133-146`). 각 band unit은 정확히 한 상태를 가지며 `_ALL_STATUSES`로 검증된다. 원장은 현재 상태만 저장하므로 `not_run`에서 취소된 unit과 `running`에서 취소된 unit은 `FrozenBatchPlan`만으로 구분되지 않는다(REQ-2.3이 Optional인 이유).
- `cpa_statistics._STATUSES` (`cpa_statistics.py:23-30`)는 `batch_plan._ALL_STATUSES`와 별도로 정의된 같은 여섯 값이다. 두 정의가 어긋나면 `by_status` 합이 분모와 달라질 수 있다.
- record 상태는 파생 rollup이다. `_record_lifecycle` (`batch_plan.py:172-191`)의 우선순위 running > completed_review_required > completed_eligible > failed > cancelled > not_run 때문에 CC `completed_eligible` + CN `failed` record는 `completed_eligible`로 요약된다. `independent_complete` (`:161-169`)와 `independent_results_view()` (`:260-261`)는 band 하나만 완료돼도 참이다.
- 사용자 검토 축: `RecordLedgerEntry.user_reviewed: bool` (`batch_plan.py:144`), `with_record_outcome(..., user_reviewed=...)` (`:306-325`). 현재 어떤 개수 요약에도 들어가지 않으며 개수 관련 test가 없다.
- 통계 개수: `_counts` (`sers_core/cpa_statistics.py:48-101`)는 band unit 기준 `by_status` (`:60-63`), `by_band_status` (`:64-74`), `record_band_units` (`:93`)를 만들지만 `record_band_units == sum(by_status)`를 검사하지 않는다. admission 개수와 `intake_exclusion_ledger_records` (`:79-89`)는 이미 별도 필드다.
- CN 계산 단위: `CPAUnitIdentity(kind="cn_resolved_group", target_ids=...)` (`sers_core/cpa_batch_evidence.py:74-115`), 생성 지점 `cn_unit_identity` (`sers_core/_cpa_cache_identity.py:133-199`). 하나의 CN joint job이 여러 record의 CN band 행을 채운다. `cn_unit_identity`는 invocation이 `plan.records` 전체 membership을 덮지 않으면 실패하므로(`:169-175`), 한 `FrozenBatchPlan`당 CN numerical job은 구조적으로 0 또는 1이고 CN band 행은 record 수와 같다. 저장소 어디에도 `job_count`/`n_jobs`/`joint_job` 개수는 없다.
- Panel: `SourceSection._render_batch` (`sers_panel/sections/source.py:630-670`)는 record 상태 개수 (`:639-644`), band별 상태 개수 (`:646-660`), `independent {n}` (`:665-670`)를 원시 값으로만 보여 준다.
- `sers_core`/`sers_panel` 코드에 lifecycle 의미의 `processed`/"처리된" 개수는 없다(`sers_core`에는 `preprocess` 계열의 무관한 변수만, `sers_panel`에는 일치 없음). 개선 명세 §2.1의 "처리된 계산 단위" 표현은 이 SPEC에서 `N_terminal`로 대체한다.

## 2. Assumptions

| ID | 가정 | 신뢰도 | 근거 | 틀릴 경우 |
|---|---|---|---|---|
| A1 | 요청 분모 `N_requested`는 `plan.records`의 모든 band unit 수(`record_band_units`)와 같다 | High | `_counts:93`, `freeze_batch_plan`이 gate-blocked record도 `not_run` band로 원장에 넣음(`tests/test_p0_batch_plan_ledger.py:484-504`) | 분모 정의를 run 단계에서 재확인 |
| A2 | gate-blocked record는 분모 안의 `not_run`이며, intake 제외(`plan.exclusions`)는 분모 밖이다 | High | `BatchExclusion` (`batch_plan.py:111-118`)은 records와 별도 튜플 | admission ledger 경계 재정의 필요 |
| A3 | 시작 전 취소는 `mark_cancelled`를 `not_run` band에 호출해 발생하며 `_guard_execution`을 거치지 않는다 | High | `batch_plan.py:382-386` | attempted 정의 변경 필요 |
| A4 | CN job 수는 원장이 아니라 실행 evidence(`cn_resolved_group` identity key)에서만 알 수 있다 | Medium | `_counts`의 입력(plan, selection, settings)에 identity가 없음 | 파생 지점은 run 단계에서 확정; evidence가 없으면 추정하지 않음 |

## 3. Requirements (EARS)

### REQ-1 band-unit lifecycle 불변식

- REQ-1.1 (Ubiquitous) 시스템은 **항상** 같은 요청 band-unit 집합에서 `N_requested = N_not_run + N_running + N_completed_eligible + N_completed_review_required + N_failed + N_cancelled`를 계산하고, 각 band unit이 여섯 상태 중 정확히 하나에만 세어지도록 해야 한다.
- REQ-1.2 (Ubiquitous) 시스템은 **항상** `N_terminal = N_completed_eligible + N_completed_review_required + N_failed + N_cancelled`를 같은 분모에서 별도 필드로 제공해야 한다.
- REQ-1.3 (Unwanted) **If** `cpa_statistics._STATUSES`가 `batch_plan._ALL_STATUSES`와 다르거나 여섯 항목의 합이 `N_requested`와 다르면, **then** 시스템은 요약 생성을 실패(fail)시키고 불일치 값을 오류에 포함해야 하며, 부분 요약을 반환하지 않아야 한다(모듈 간 어휘 drift guard).

### REQ-2 모호한 processed 금지와 attempted 구분

- REQ-2.1 (Unwanted) 시스템은 요약·UI·audit에 의미가 고정되지 않은 `processed` 개수를 **도입하지 않아야 한다**. 필요하면 `terminal` 또는 `attempted`로 이름과 의미를 명시한다.
- REQ-2.2 (Event-driven) **When** band unit이 `running`을 거치지 않고 `cancelled`가 되면(시작 전 취소), 시스템은 그 unit을 `N_cancelled`와 `N_terminal`에는 세되 attempted(실제 fit 시도)로는 세지 않아야 한다.
- REQ-2.3 (Optional) **Where** attempted 개수가 제공되는 경우, 시스템은 기존 시작 event/evidence(`mark_running` 전이 또는 실행 evidence)만 근거로 사용하고 새 근거를 발명하지 않아야 한다.

### REQ-3 user-review 독립 축

- REQ-3.1 (Ubiquitous) 시스템은 **항상** user-review 개수(검토 완료 / 검토 대기 / 적용 불가)를 lifecycle 개수와 별도 필드와 별도 분모로 제공해야 한다. review 가능 분모는 `independent_complete`인 record이며, 그 밖의 record는 적용 불가로 센다. `user_reviewed`가 record 단위이고 band 하나라도 완료되면 사용자가 그 결과를 검토할 수 있으므로 이 파생 view를 review 분모로는 쓰되, REQ-5.2에 따라 성공 분모로는 쓰지 않는다.
- REQ-3.2 (State-driven) **While** record가 `completed_eligible`이고 `user_reviewed`가 거짓인 동안, 시스템은 그 record를 lifecycle에서는 `completed_eligible`로, user-review 축에서는 검토 대기로 동시에 표시해야 한다.
- REQ-3.3 (Unwanted) 시스템은 `completed_review_required`를 "사용자 미검토"로 해석하거나 user-review 개수에 합산하지 **않아야 한다**.

### REQ-4 CN logical unit과 numerical job 구분

- REQ-4.1 (Ubiquitous) 시스템은 **항상** CN에 대해 logical record-band unit 수(`CN` band 행 수)와 numerical job 수(서로 다른 `cn_resolved_group` identity key 수)를 별도 필드로 제공해야 한다.
- REQ-4.2 (Unwanted) **If** 하나의 CN joint job이 N개 record의 CN band 행을 채우면, **then** 시스템은 job 수를 N으로 세거나 logical 분모와 job 분모를 합산하지 않아야 한다.
- REQ-4.3 (State-driven) **While** 실행 evidence에 CN identity가 없는 동안, 시스템은 job 수를 추정하지 않고 null과 사유를 표시해야 한다.
- REQ-4.4 (Unwanted) 시스템은 intake 거부/분석 비대상(`plan.exclusions`, admission `excluded_count`)을 `N_requested`에 포함하지 **않아야 한다**. 이들은 별도 admission ledger 개수로만 표시한다.

### REQ-5 UI·audit 표시

- REQ-5.1 (Event-driven) **When** batch 상태를 표시하면, 시스템은 band-unit 기준 여섯 상태 개수와 `N_requested`, `N_terminal`, user-review 개수, CN logical/job 개수를 표시해야 한다.
- REQ-5.2 (Unwanted) **If** 어떤 band unit이 `failed`, `cancelled`, `not_run`, `running` 또는 `completed_review_required`이면, **then** 시스템은 batch 전체 또는 해당 record를 "성공/완료"로 표시하지 않아야 한다. record rollup과 `independent {n}`은 "파생 요약"으로 표기하고 성공 분모로 쓰지 않는다.
- REQ-5.3 (Ubiquitous) 시스템은 **항상** REQ-1~REQ-4 개수를 `CPABatchStatistics.payload["counts"]` audit에 기록해 UI 표시와 같은 값을 남겨야 한다.

## 4. Specifications

- 불변식 검사 위치: `sers_core/cpa_statistics.py::_counts`. 기존 필드(`by_status`, `by_band_status`, `record_band_units`, admission 필드)는 이름·의미를 유지하고 새 필드(`n_requested`, `n_terminal`, `user_review`, `cn_units`)를 추가한다.
- CN job 수는 `summarize_cpa_batch`에 이미 들어오는 실행 evidence 또는 checkpoint unit(`_cpa_checkpoint_units.py`)의 `cn_resolved_group` identity key에서 파생한다. 정확한 파생 입력은 run 단계 ANALYZE에서 확정한다.
- Panel 표시: `SourceSection._render_batch`는 band-unit 개수를 주 표시로 하고 record 상태·`independent`를 파생 요약으로 표기한다. 가능하면 `_counts`와 같은 순수 helper를 재사용해 UI와 audit 값이 한 곳에서 계산되게 한다.

## 5. Non-goals (명시적 제외)

- 수치 계산, fitter, 모형, 선택 규칙, cache/reuse 정책 변경 없음.
- `BatchUnitStatus` enum 값·의미, `_TERMINAL`, `_REASON_REQUIRED`, `_record_lifecycle` 우선순위, `independent_complete`, `mark_*` 전이 규칙 변경 없음.
- 새 ledger, 새 manager/서비스 객체, 새 영속 schema 추가 없음(기존 statistics payload에 개수 필드만 추가).
- user-review 흐름 자체(검토 UI, receipt)나 export 성공 축의 구현은 범위 밖. 여기서는 개수 분리만 다룬다.

## 6. Traceability

- Source: `docs/SERS_AC_checklist_revision_proposal_20260921.md` §6 "개수와 상태: T07 [R12]" (L100-109); `docs/SERS_plan_review_addendum_20260921.md` §9 (L199-215), §11 T07; `docs/SERS_analysis_evolution_spec_20260921.md` §2.1 (L39-48).
- Test ID: T07. 수용 기준: `acceptance.md` AC-1~AC-9. 구현 계획: `plan.md` TASK-1~TASK-5.

## Resolved decisions (2026-09-23)

- No user decision required; confirm the `cn_unit_identity` source during the run phase (null + reason until confirmed).
