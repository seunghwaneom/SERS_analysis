---
id: SPEC-UPDATE-001
version: 0.1.0
status: draft
created: 2026-09-23
updated: 2026-09-23
author: 승환
---

# SPEC-UPDATE-001 구현 계획

## 1. 기술 접근

저장된 값의 **투영(projection)만** 추가한다. 새 통계 계산, fitter/bootstrap 호출, result projection 변경은 없다. 불확도 매핑은 하나의 frozen registry 상수에 두고, 행 builder는 registry lookup과 저장값 복사만 수행한다.

## 2. 대상 파일과 심볼

### C — `sers_core/potential_response_reporting.py`

| 심볼 | 위치 (HEAD 2f50a90) | 변경 |
|---|---|---|
| `_REVIEWED_DATA_SCHEMA_VERSION` | :88 | `.../data/v1` → `/v2`; v1은 reader 허용 집합에 유지 |
| `_REVIEWED_DATA_COLUMNS` | :90-117 | v2: `uncertainty_status`, `uncertainty_reason` 2열 추가 (REQ-C-00). closed-column assert(:2988)와 writer(:3939) 갱신 |
| `_REVIEWED_DATA_UNCERTAINTY_NULLS` | :118-127 | 기본값을 `uncertainty_kind="unavailable"` + reason 방식으로 대체하거나, 기존 family 전용 상수로 축소 |
| `_reviewed_data_row` | :2946-2990 | keyword `uncertainty: Mapping | None` 추가, registry 결과 주입; closed-column assert 유지 |
| 신규 `_REVIEWED_UNCERTAINTY_REGISTRY` | 신규 | spec.md §4.1 표의 frozen mapping |
| 신규 `_reviewed_data_spot_summary_rows` | 신규 | `_c_summary_projection`(:6714) 결과 → kind별 행 (SD / SEM / t-CI 분리) |
| `_reviewed_data_rows` | :3720 | OD-1 결정에 따라 spot-summary 행 연결 |
| `PreparedPotentialFigureData` | :3947-3981 | descriptor `schema_version` v2 |
| `_c_t_ci_projection` / `_c_uncertainty_projection` | :6652 / :6922-7030 | **변경 없음** (result_ref 안정성, REQ-V-02) |
| `_C_RESULT_SCHEMA_VERSION`, `_C_HASH_DOMAIN_RESULT` | :80, :85 | **변경 없음** |
| 신규 data descriptor validator | HEAD에는 없음 (`_REVIEWED_DATA_SCHEMA_VERSION` 사용처는 :88, :3966뿐) | 신규 작성: `{v1, v2}` 수용, 그 외 거부 |

### A — `sers_core/reviewed_a_publication.py`

| 심볼 | 위치 | 변경 |
|---|---|---|
| `_ROW_COLUMNS` | :50-64 | 기존 열 유지 + `uncertainty_method`, `uncertainty_kind`, `uncertainty_scope`, `confidence_level`, `scale_factor` 추가 (값은 기존 `standard_error`를 재사용, 중복 value 열은 만들지 않음 — OD-2와 함께 확정) |
| `AFigureRow` | :117-139 | 신규 필드 + finite 검증; `confidence_level`은 kind가 SE이면 반드시 None이라는 invariant |
| `_resolved_rows` | :282-396 | 기존 SE 선택 로직 불변, registry label만 부착 |
| `PreparedAFigureData.to_dict` | :699-709 | `sers-reviewed-a-data/v1` → `/v2` |
| `_spec_dict` `renderer_revision` | :173 | 렌더 출력 불변이면 유지 |
| receipt/package validators | :717 이후, :801 | v1/v2 data descriptor 수용 |

### 문서

- `docs/POTENTIAL_RESPONSE.md` :289-328 "Reviewed CSV data companion" 절 v2 갱신 (Optional, REQ-N-04).

## 3. Schema version 결정

| 식별자 | 현재 | 결정 | 이유 |
|---|---|---|---|
| C result (`sers-reviewed-result/c/v1`) | v1 | **유지** | result projection 불변. CSV는 result_ref를 binding만 함 (:3971) |
| C reviewed data | v1 | **v2** | 열 값 의미 변경 (null-by-contract → typed) → `csv_sha256` 변경 |
| A data | v1 | **v2** | 열 집합 변경 |
| A `prepared_sha256` | — | **변경됨** (동일 입력) | `asdict(row)`가 descriptor에 포함 (:207-219); receipt가 이를 binding하므로 v1 receipt는 v1 prepared로만 검증 |
| A result_ref / evidence_ref | — | 불변 | rows는 result projection에 포함되지 않음 |
| A `renderer_revision` | `sers-reviewed-a/v2` | 유지 (조건부) | figure bytes 불변일 때 |
| C family layout/renderer policy | 각 v1 | 유지 (조건부) | 동일 |

역사적 참조: 이미 발행된 v1 descriptor, receipt, package manifest, result/evidence ref는 재작성하지 않는다. 동일 payload를 v2로 재준비하면 CSV sha256은 달라지지만 result_sha256/evidence_sha256은 같아야 한다 (AC-4에서 검증).

## 4. Milestones (priority 기반)

- **Primary Goal (Priority High)** — M1 registry + M5 no-computation 가드
  - spec §4.1 표를 frozen 상수로 도입, OD-1/OD-2 사용자 확정.
  - characterization test: 현재 C/A CSV bytes와 result_ref 스냅샷 고정 (PRESERVE).
- **Secondary Goal (Priority High)** — M2 C projection
  - spot-summary 행 (SD/SEM/t-CI 분리), 기존 4 family 행 `unavailable` + reason.
- **Secondary Goal (Priority Medium)** — M3 A row typing
  - 신규 열, SE invariant.
- **Final Goal (Priority High)** — M4 versioning
  - data v2, v1 reader 유지, unknown version 거부, result_ref 불변 테스트.
- **Optional Goal (Priority Low)** — 문서 갱신 (REQ-N-04).

의존성: M1 완료 → M2, M3 병행 가능 → M4 → 문서.

## 5. 리스크와 대응

| 리스크 | 영향 | 대응 |
|---|---|---|
| 실수로 `_c_uncertainty_projection`을 수정해 result_ref drift | 모든 기존 C 참조 무효화 | REQ-V-02; 동일 payload result_ref equality 테스트 (AC-4) |
| `confidence_level` 0.95를 기본값에서 합성 | 거짓 CI 주장 | registry가 `t_ci.confidence_level`만 참조; SD/SE 행 level null assert |
| 0과 null 혼동 (`or`, truthiness) | true zero 소실 | `is None` 비교만 사용; EC-4 |
| area/FWHM SE가 prepare 시점 `propagate_covariance`로 유도됨 (기존 경로) | "새 통계" 오해 | 기존 경로 불변, spy로 fitter 0회 확인; method label로 출처 명시 |
| SPOT summary 부착 위치(OD-1) 미결정 | 구현 지연 | run 전 AskUserQuestion으로 확정 |
| v1 reader 제거 | 과거 package 검증 불가 | v1/v2 모두 수용 테스트 (EC-5) |
| 기존 family 행의 `reason`을 uncertainty reason으로 덮어씀 | 원 status 의미 변경 | v2에 `uncertainty_status`/`uncertainty_reason` 열 추가로 해결 (REQ-C-00), 기존 `reason` 열 불변 (REQ-C-04) |

## 6. 전문가 검토 권고

- code-backend 성격(schema/hash 계약) 변경이므로 run 단계 이전 expert-backend 또는 manager-strategy 검토를 권장한다. UI/인프라 영향 없음.

## 7. Cross-SPEC dependency (added by orchestrator, 2026-09-23)

- Depends on SPEC-API-001. Do not write a standalone C v1/v2 data validator (REQ-V-04); extend the SPEC-API-001 package reader's data-descriptor check to accept exactly {v1, v2} and reject any other version.
