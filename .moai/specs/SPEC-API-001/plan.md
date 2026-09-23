---
id: SPEC-API-001
title: "Closed reader and validator for reviewed A and C publication packages - Implementation Plan"
version: 0.1.0
status: draft
created: 2026-09-23
updated: 2026-09-23
author: 승환
priority: high
lifecycle_level: spec-first
---

## HISTORY

| Version | Date | Author | Change |
|---|---|---|---|
| 0.1.0 | 2026-09-23 | 승환 | 최초 draft. |

# SPEC-API-001 구현 계획

## 1. 선행 조건

- Q1(audit bytes 포함 vs hash binding)에 대한 사용자 결정. 권장안 Q1-a(hash binding 유지)에서는 writer 변경이 없다. Q1-b가 선택되면 이 계획은 v1 reader까지만 진행하고 v2는 별도 SPEC으로 분리한다.
- LSP baseline 캡처(`.moai/config/sections/quality.yaml` plan phase `require_baseline`).

## 2. 변경 대상 파일과 심볼 (최대 5 modules)

| # | File | 종류 | 심볼 (제안 이름) | 역할 |
|---|---|---|---|---|
| 1 | `sers_core/_reviewed_package_io.py` | 신규 | `read_strict_manifest(root, *, error)`, `check_package_entries(root, allowed_names, *, error)`, `verify_inventory(root, assets, *, error)`, `require_int(value, path, *, error)`, `require_sha256(value, path, *, error)`, `require_closed(mapping, keys, path, *, error)` | domain 중립 strict decode(중복 key, non-finite), canonical bytes 비교(`types.canonical_json_bytes`), symlink/regular-file 검사, basename/traversal 검사, 정확한 entry 집합 비교, bytes 길이·SHA-256 검증, bool-as-number 거부. 파일 쓰기 없음. |
| 2 | `sers_core/reviewed_a_publication.py` | 추가 | `load_reviewed_a_package(path) -> ReviewedAPackageView`, `ReviewedAPackageView`(frozen), 내부 `_A_PACKAGE_KEYS`, `_A_SPEC_KEYS`, `_A_PREPARED_KEYS`, `_A_DATA_KEYS`, `_A_ASSET_KEYS` | A closed key 집합(`:800-816`, `:165-176`, `:227-236`, `:699-709`, `:760-765`), 기존 `_RECEIPT_FIELDS`(`:38`) 재사용, `validate_a_result_reference`/`validate_a_evidence_reference` 호출, cross-field 등식. `save_reviewed_a_package`는 변경하지 않는다. |
| 3 | `sers_core/potential_response_reporting.py` | 추가 | `load_reviewed_potential_response_package(path) -> ReviewedPotentialPackageView`, 내부 `_C_PACKAGE_KEYS` 등 | C closed key 집합(`:4093-4103`; nested `prepared`/`data` key는 `PreparedPotentialFigure.to_dict`와 `PreparedPotentialFigureData.descriptor`에서 도출), `validate_c_result_reference`(`:8417`)/`validate_c_evidence_reference`(`:8439`) 호출. `save_reviewed_potential_response_package`와 `load_potential_response_report`(`:1707`)는 변경하지 않는다. |
| 4 | `tests/test_reviewed_a_package_reader.py` | 신규 | acceptance AC-1, AC-3..AC-5, AC-8..AC-10, AC-13..AC-18의 A 버전 | 기존 `tests/test_reviewed_a_publication.py:190` fixture 패턴으로 fresh package 생성 후 검증. |
| 5 | `tests/test_reviewed_potential_package_reader.py` | 신규 | acceptance AC-2, AC-6, AC-7, AC-11, AC-12 및 C 버전 tamper 시험 | 기존 `tests/test_potential_response_reporting.py:4360` writer 시험 fixture 재사용. legacy 보존 시험(AC-11, AC-12)도 이 파일에 두고 기존 공개 함수(`load_report_manifest`, `load_potential_response_report`)를 호출만 한다. 기존 `tests/test_reporting.py`는 수정하지 않는다. |

legacy 보존: `tests/test_reporting.py::StagedReportingV2Tests::test_schema_less_v1_is_byte_immutable_read_only_legacy`(`:1797-1813`)는 수정하지 않고 회귀 기준으로 그대로 실행한다.

## 3. Milestones (우선순위 기반, 시간 추정 없음)

### Primary Goal (Priority High)
1. `_reviewed_package_io.py` strict decode + filesystem/inventory helper 완성.
2. A reader: closed schema, reference 재검증, cross-field, inventory.
3. A round-trip 및 tamper acceptance 시험.

### Secondary Goal (Priority High)
4. C reader: A와 동일 helper를 사용하되 C 고유 key 집합(`domain` top-level 없음)과 C error type 적용.
5. C round-trip 및 tamper acceptance 시험.

### Final Goal (Priority Medium)
6. Legacy 보존 시험(AC-11, AC-12)과 source-free spy 시험(AC-15) 통과.
7. LSP/ruff/mypy zero-error gate, 신규 코드 coverage 85% 이상.

### Optional Goal (Priority Low)
8. `ReviewedPackageView`에서 asset bytes on-demand read(읽을 때마다 재검증).

의존 관계: 1 완료 후 2와 4를 진행, 3은 2 이후, 5는 4 이후, 6은 3과 5 이후.

## 4. 기술 접근

- **Strict decode**: `json.loads(..., object_pairs_hook=<dup reject>, parse_constant=<reject>)`. 이후 `canonical_json_bytes(decoded) == raw_bytes` 비교로 비정규 형태를 거부한다. 두 writer 모두 `sers_core/types.py:185`의 `canonical_json_bytes`를 사용하므로(A import `reviewed_a_publication.py:29`, C import `potential_response_reporting.py:53-58`) 동일 함수를 사용한다.
- **Bool 거부**: `type(value) is int`로 정수 field를 검사하고, float field는 `type(value) in (int, float)` 및 `math.isfinite`.
- **Entry 집합 비교**: `os.scandir(root)`로 이름과 `is_symlink()`/`is_file(follow_symlinks=False)`를 확인한다. Windows junction은 `os.path.islink`가 잡지 못할 수 있으므로 `Path.is_junction()`(Python 3.12+) 또는 `st_file_attributes`의 reparse-point 속성도 확인한다.
- **Asset 순서**: A는 삽입 순서, C는 정렬 순서로 기록되므로 path→descriptor mapping으로 비교하고 중복 path를 거부한다.
- **Domain dispatch**: 각 reader는 자기 schema string만 수용한다. 공통 "auto-detect" entry point는 만들지 않는다(REQ-E-4의 fallback 금지와 충돌 방지).
- **Source-free**: reader에서 matplotlib, fitter, `SessionWorkflow`, raw loader(`sers_core/io.py`)를 import하거나 호출하지 않는다. `reviewed_a_publication.py`는 모듈 수준에서 matplotlib을 import하므로(`:18-21`) reader 함수가 import side effect 외에 render 경로를 호출하지 않는지 spy로 확인한다.

## 5. Risks와 대응

| ID | Risk | 영향 | 대응 |
|---|---|---|---|
| R-1 | `validate_a_*_reference`가 내부적으로 파일이나 현재 code-provenance를 읽을 가능성(body 전체 미확인, AS-1). | source-free 위반. | run 단계 ANALYZE에서 body 확인, AC-15 spy 시험으로 `open`/`Path.read_bytes`/`io.load_*` 0회 확인. 읽는다면 reader 전용 pure path를 분리한다. |
| R-2 | `prepared_sha256` 재계산 불가(rows 미포함). | "완전 검증"으로 오해. | REQ-C-5로 한계 명시, view에 `prepared_sha256_recomputed=False`. rows 포함 여부는 writer 변경이므로 non-goal. |
| R-3 | A는 `ValueError`, C는 `PotentialResponseReportError` 사용. 공통 helper가 한쪽 관례를 깨뜨릴 수 있음. | 호출자 except 절 오동작. | helper에 error factory 주입. `PotentialResponseReportError`가 `ValueError` 하위인지 run 단계에서 확인. |
| R-4 | Canonical bytes 비교가 writer의 미래 변경(예: indent)과 충돌. | 정상 package 거부. | v1 reader는 v1 bytes 규칙을 고정. writer 변경 시 schema version 상승을 요구(non-goal). |
| R-5 | 새 reader 추가 시 기존 `load_report_manifest` 경로를 건드려 legacy 동작이 바뀜. | W0-L 계약 위반. | 기존 함수 무수정. AC-11, AC-12, 기존 `test_schema_less_v1_is_byte_immutable_read_only_legacy`를 회귀 게이트로 둔다. |
| R-6 | Windows junction·대소문자 무시 filesystem에서 `Figure.PNG` 같은 이름 변형. | inventory 우회. | 이름 비교는 정확한 문자열, 허용 이름 집합 외 거부, case-insensitive 중복(`figure.png`와 `FIGURE.png`) 검사. |
| R-7 | Staging 잔재. A writer는 staging을 parent에 만든다(`reviewed_a_publication.py:818-821`), C도 parent에 만든다(`potential_response_reporting.py:4105-4107`). package 내부 잔재는 원칙상 없다. | package 내부 하위 디렉터리 발견 시 판단 모호. | 하위 디렉터리는 무조건 거부(REQ-I-1). parent의 staging dir은 reader 범위 밖. |
| R-8 | Q1 결정 지연. | 계획 착수 지연. | 권장안(Q1-a)은 writer 변경이 없으므로 결정 전에도 Primary Goal 1 착수 가능. |

## 6. Expert consultation 권고

- expert-security: path traversal, symlink/junction, TOCTOU(검증 후 read 사이 변경) 검토. 권고: 모든 asset bytes를 한 번 읽어 메모리에서 검증하고, 반환 view가 재읽기 할 때 재검증.
- expert-backend: A/C 공통 helper 경계와 error type 설계 검토.

## 7. Cross-SPEC dependency (added by orchestrator, 2026-09-23)

- SPEC-UPDATE-001 bumps the embedded data descriptor schemas (`sers-reviewed-a-data/v1` -> `/v2`, `sers-reviewed-potential-response-data/v1` -> `/v2`) while package schemas stay `/v1`. Order: implement this SPEC first; SPEC-UPDATE-001 then extends this reader's data-descriptor check to accept exactly {v1, v2} instead of writing a separate validator.
