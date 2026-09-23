---
id: SPEC-API-001
title: "Closed reader and validator for reviewed A and C publication packages - Acceptance Criteria"
version: 1.0.0
status: implemented
created: 2026-09-23
updated: 2026-09-23
author: 승환
priority: high
lifecycle_level: spec-first
---

## HISTORY

| Version | Date | Author | Change |
|---|---|---|---|
| 0.1.0 | 2026-09-23 | 승환 | 최초 draft. 모든 시나리오 NOT RUN. |
| 0.1.1 | 2026-09-23 | 승환 | spec.md 0.1.1 교정 반영: AC-2는 반환 경로의 부모(package root)를 읽고 C는 `prepared_sha256_recomputed is True`(C1, C3); AC-13에 C seal 재계산 시나리오 추가(C3). 시험 위치: `tests/test_reviewed_package_io.py`, `tests/test_reviewed_a_package_reader.py`, `tests/test_reviewed_potential_package_reader.py`. |
| 1.0.0 | 2026-09-23 | 승환 | 구현 완료(commits `5f36ec5`, `4b2465c`, `fb23ceb`, `d44d262`). 함수 이름을 구현된 이름으로 확정하고 §5 AC→시험 대응표를 추가했다. 185개 reader 시험 PASS, ruff clean, AC-17 symlink 시험 7개는 skip 없이 실행·PASS. Line coverage는 NOT RUN(pytest-cov 미설치). |

# SPEC-API-001 Acceptance Criteria

모든 시나리오는 temporary directory 안에서 **이번 시험이 새로 작성한** package만 사용한다. 사용자 입력·기존 출력은 건드리지 않는다. 별도 표기 없는 tamper 시나리오는 A(`load_reviewed_a_package`)와 C(`load_reviewed_potential_response_package`) 양쪽에 parametrize로 적용한다. 함수 이름은 구현된 이름이다(`sers_core.reviewed_a_publication.load_reviewed_a_package`, `sers_core.potential_response_reporting.load_reviewed_potential_response_package`). 오류 type은 A `ValueError`, C `PotentialResponseReportError`이다.

## 1. 정상 경로

### AC-1: 새로 작성한 A package의 round-trip (REQ-E-2, REQ-C-*, REQ-R-1, REQ-I-*)

- **Given** 기존 A writer 시험(`tests/test_reviewed_a_publication.py:190`)과 같은 방식으로 `prepare_a_figure` → `prepare_a_figure_data` → 유효 receipt로 `save_reviewed_a_package`를 호출해 fresh package를 만들었다
- **When** 반환된 경로의 부모 디렉터리로 `load_reviewed_a_package`를 호출하면
- **Then** 오류 없이 view가 반환되고, `view.references.result.sha256 == prepared.result_ref.sha256`, `view.receipt == 저장한 validated receipt`, `view.assets`의 각 sha256/byte_length가 `prepared.assets` 및 `data.csv_sha256`과 일치하며, `view.prepared_sha256_recomputed is False`이다
- **And** 호출 전후 package 내 모든 파일의 bytes와 mtime이 동일하다

### AC-2: 새로 작성한 C package의 round-trip (REQ-E-3, REQ-R-2)

- **Given** 기존 C writer 시험(`tests/test_potential_response_reporting.py:4360`)과 같은 방식으로 `save_reviewed_potential_response_package`로 fresh package를 만들었다
- **When** 반환된 경로(`<pkg>/manifest.json`)의 부모 디렉터리로 `load_reviewed_potential_response_package`를 호출하면
- **Then** view가 반환되고 result/evidence reference가 `validate_c_*_reference`로 재검증되어 evidence의 `result_ref.sha256`이 result reference와 일치하며, manifest top-level에 `domain` key가 없어도 거부되지 않는다(`receipt.domain == "C"`로 domain 확인)
- **And** `view.prepared_sha256_recomputed is True`이다(C seal은 manifest metadata로 재계산 가능, REQ-C-5)

## 2. Tamper와 edge cases

### AC-3: Asset byte flip (REQ-I-4)

- **Given** AC-1/AC-2의 fresh package
- **When** `figure.png`의 한 byte를 XOR 0x01로 바꾸고(길이 유지) reader를 호출하면
- **Then** SHA-256 불일치로 거부되고 오류 메시지에 `figure.png`가 포함된다
- **And** 같은 시험을 `plotted-data.csv`와 `figure.pdf`에 반복해도 각각 거부된다

### AC-4: 추가 파일 또는 디렉터리 (REQ-I-1)

- **Given** fresh package
- **When** package root에 (a) `notes.txt`, (b) `figure.svg`(spec.formats에 없는 경우), (c) 빈 하위 디렉터리 `.reviewed-a-staging-x/`를 각각 추가하고 reader를 호출하면
- **Then** 세 경우 모두 "unlisted entry"로 거부된다

### AC-5: 누락 asset (REQ-I-1)

- **Given** fresh package
- **When** `plotted-data.csv`를 삭제하면
- **Then** 누락 asset으로 거부된다

### AC-6: Unknown version (REQ-E-4)

- **Given** fresh package의 manifest에서 `schema_version`만 `.../v2`로 바꾸고 canonical bytes로 다시 쓴 package
- **When** reader를 호출하면
- **Then** unsupported schema로 거부되고, legacy reader나 다른 domain reader로 fallback하지 않는다(spy로 `load_report_manifest`, `load_potential_response_report` 호출 0회)
- **And** `schema_version` 누락, `null`, 정수 `1`, 앞뒤 공백 포함 문자열도 각각 거부된다

### AC-7: 교차 domain (REQ-E-2, REQ-E-3)

- **Given** fresh C package
- **When** `load_reviewed_a_package`로 읽으면(그리고 반대로 A package를 C reader로 읽으면)
- **Then** 둘 다 거부된다

### AC-8: Unknown field (REQ-C-1)

- **Given** fresh package
- **When** manifest top-level, `receipt`, `assets[0]`에 각각 `"extra": null`을 추가해 canonical bytes로 다시 쓰면
- **Then** 모두 unknown field로 거부된다

### AC-9: Non-finite와 bool-as-number (REQ-D-1, REQ-D-3)

- **Given** fresh package
- **When** (a) manifest 텍스트에 `NaN`을 값으로 넣거나, (b) `assets[0].byte_length`를 `true`로, (c) A `spec.dpi`를 `true`로, (d) `data.row_count`를 `1.0`으로 바꾸거나, (e) manifest 텍스트에 범위를 넘는 숫자 literal `1e400`을 넣으면
- **Then** 모두 거부된다

### AC-10: 중복 key와 비정규 bytes (REQ-D-1, REQ-D-2)

- **Given** fresh package
- **When** (a) manifest에 같은 key를 두 번 쓰거나, (b) 의미는 같지만 indent/공백을 넣은 JSON으로 다시 쓰면
- **Then** (a) 중복 key, (b) non-canonical bytes로 거부된다

### AC-11: 기존 schema-less v1 report는 기존 reader로 계속 읽힘 (REQ-E-5)

- **Given** `tests/test_reporting.py:1797-1813`과 같은 schema-less v1 `summary_manifest.json` fixture
- **When** 이 SPEC 구현 이후 `load_report_manifest`로 읽으면
- **Then** `LegacyReportManifestView`가 반환되고 `is_legacy is True`, `publishable is False`, 항목 대입 시 `TypeError`, 파일 bytes 불변이다
- **And** 기존 시험 `StagedReportingV2Tests::test_schema_less_v1_is_byte_immutable_read_only_legacy`가 수정 없이 통과한다

### AC-12: Reviewed manifest를 legacy reader에 넣었을 때 기존 동작 보존 (REQ-E-5)

- **Given** fresh A package의 `manifest.json`
- **When** 기존 `load_report_manifest`에 넘기면
- **Then** 현재와 동일하게 unsupported `schema_version` `ValueError`가 발생한다(`sers_core/reporting.py:1625-1629`). 새 reader로 자동 위임하지 않는다
- **And** fresh C package root를 `load_potential_response_report`에 넘겼을 때의 결과(오류 type/메시지 범주)가 구현 전 baseline과 동일하다

### AC-13: Cross-field 불일치 (REQ-C-2)

- **Given** fresh package
- **When** `receipt.data_sha256`만 다른 유효 hex로 바꾸거나, A `data.row_count`만 1 증가시켜 canonical bytes로 다시 쓰면
- **Then** binding 불일치로 거부된다
- **And** (C 한정) `prepared.prepared_sha256`, `data.prepared_sha256`, `receipt.prepared_sha256`을 같은 다른 유효 hex로 일관되게 바꾸면 모든 등식은 성립하지만 재계산한 seal과 달라 거부된다(REQ-C-5). A에서는 rows가 없어 같은 변조를 탐지할 수 없으며 view가 `prepared_sha256_recomputed is False`로 이 한계를 보고한다.

### AC-14: 이동된 package (REQ-C-4)

- **Given** fresh package를 다른 temporary 경로로 `rename`해 `receipt.destination`이 현재 위치와 달라졌다
- **When** reader를 호출하면
- **Then** 거부되지 **않고**, `view.recorded_destination`이 원래 기록값과 같다

### AC-15: Source-free (REQ-R-3, REQ-X-1)

- **Given** fresh package와, `builtins.open`/`pathlib.Path.read_bytes`/`os.scandir`를 감싸 접근 경로를 기록하는 spy, 그리고 `sers_core.io.load_spectral_record`, `export_fixed_page_figure`, `prepare_a_figure`, fitter/bootstrap entry를 호출 시 실패하도록 patch
- **When** reader를 호출하면
- **Then** 기록된 모든 파일 접근이 package root 내부 경로이며, patch한 함수 호출은 0회다

### AC-16: Path traversal과 이름 위반 (REQ-I-2)

- **Given** fresh package
- **When** `assets[].path`를 (a) `../figure.png`, (b) `sub/figure.png`, (c) `C:\\x\\figure.png`, (d) 같은 path 두 번, (e) `FIGURE.png`로 바꾸고 canonical bytes로 다시 쓰면
- **Then** 모두 거부되며 package 밖 파일에 접근하지 않는다

### AC-17: Symlink (REQ-I-3)

- **Given** symlink 생성 권한이 있는 환경의 fresh package
- **When** `figure.png`를 동일 bytes를 가진 외부 파일로의 symlink로 교체하거나, `manifest.json`을 symlink로 교체하면
- **Then** 거부된다
- **And** symlink 권한이 없는 환경에서는 skip 사유를 명시하고 PASS로 보고하지 않는다

### AC-18: 실패 시 불변성 (REQ-X-2)

- **Given** AC-3..AC-17의 각 tamper package
- **When** reader가 거부한 뒤
- **Then** package 디렉터리의 entry 목록과 모든 bytes가 호출 전과 동일하다

## 3. Quality gate

- 신규 모듈 및 추가 함수 line coverage 85% 이상. **결과: NOT RUN** — pytest가 설치된 interpreter(`C:\Python314`, pytest 9.0.2)에 pytest-cov가 없고 `.venv`에는 pytest가 없다. coverage 수치는 보고하지 않으며 PASS로 집계하지 않는다.
- ruff/mypy/LSP error 0, 기존 대비 warning 증가 없음. **결과: ruff clean. mypy/LSP는 NOT RUN(보고된 결과 없음).**
- 기존 `tests/test_reporting.py`, `tests/test_reviewed_a_publication.py`, `tests/test_potential_response_reporting.py` 전체 회귀 통과. **결과: reader 시험 3개 파일 185개 PASS**(수집 185개 재확인). 전체 suite 결과는 이 sync 단계에서 재실행하지 않았다.
- 실행하지 않은 시나리오(예: symlink 권한 부재)는 NOT RUN으로 명시하며 PASS로 집계하지 않는다. **결과: symlink 시험 7개는 이 환경에서 skip 없이 실행되어 PASS.**

## 4. Definition of Done

- REQ-E/D/C/R/I/X 전 항목이 최소 하나의 AC로 검증된다(spec.md §8). **충족**(§5).
- Q1이 사용자에 의해 결정되어 spec.md HISTORY에 기록된다. **충족**(spec.md "Resolved decisions": hash binding 유지).
- writer 출력 bytes가 구현 전후 동일함을 AC-1/AC-2 fixture로 확인한다(writer 무변경). **충족**: fresh package를 기존 writer로 생성해 round-trip하며, 구현 commits는 writer 함수를 변경하지 않았다.
- 기존 legacy reader 시험 무수정 통과(AC-11, AC-12). **충족**: `tests/test_reporting.py`의 최종 변경은 `f529d59`로 이 구현 이전이다.

## 5. AC와 시험 대응 (구현 결과)

약칭: **A** = `tests/test_reviewed_a_package_reader.py`, **C** = `tests/test_reviewed_potential_package_reader.py`, **IO** = `tests/test_reviewed_package_io.py`(domain 중립 primitive). "A+C"는 두 파일에 같은 이름의 시험이 있음을 뜻한다.

| AC | 검증 시험 |
|---|---|
| AC-1 | A `test_fresh_a_package_round_trips_from_its_root_without_changing_bytes`, A `test_manifest_path_is_not_a_package_root` |
| AC-2 | C `test_fresh_c_package_round_trips_from_its_root_without_changing_bytes`, C `test_recorded_seal_matches_the_writer_metadata` |
| AC-3 | A+C `test_asset_byte_flip_is_rejected_by_name` (`figure.png`, `figure.pdf`, `plotted-data.csv`) |
| AC-4 | A+C `test_unlisted_files_and_directories_are_rejected`; IO `test_inventory_rejects_unlisted_missing_and_changed_entries`, `test_listed_directory_is_not_an_ordinary_file` |
| AC-5 | A+C `test_missing_asset_is_rejected` |
| AC-6 | A+C `test_unknown_package_versions_are_rejected_without_fallback` |
| AC-7 | C `test_cross_domain_packages_are_rejected_both_ways`, A `test_domain_must_be_a`, C `test_receipt_domain_must_be_c`, C `test_top_level_domain_key_is_unknown_for_c` |
| AC-8 | A+C `test_unknown_fields_are_rejected_at_every_level`, A+C `test_unknown_field_inside_an_embedded_reference_is_rejected`, A `test_missing_field_is_rejected`, C `test_unknown_selection_field_is_rejected`; IO `test_closed_objects_reject_unknown_and_missing_fields` |
| AC-9 | A+C `test_non_finite_manifest_text_is_rejected`, A+C `test_bool_and_float_are_not_accepted_as_integers`, A `test_out_of_range_number_is_rejected_as_non_finite`, C `test_out_of_range_number_is_rejected_with_the_c_error_type`; IO `test_decode_manifest_rejects_duplicates_non_finite_and_non_objects`, `test_integers_reject_bool_float_negative_and_text`, `test_numbers_reject_bool_and_non_finite` |
| AC-10 | A+C `test_duplicate_key_is_rejected`, A+C `test_semantically_equal_non_canonical_bytes_are_rejected`; IO `test_canonical_bytes_are_required_exactly` |
| AC-11 | C `test_schema_less_v1_report_is_still_a_read_only_legacy_view`; 기존 `tests/test_reporting.py::StagedReportingV2Tests::test_schema_less_v1_is_byte_immutable_read_only_legacy`(무수정) |
| AC-12 | C `test_legacy_readers_keep_rejecting_reviewed_packages_without_delegation` (baseline: `PotentialResponseReportError("Potential-response manifest has unknown field data.")`) |
| AC-13 | A+C `test_cross_field_bindings_are_enforced`, C `test_c_prepared_seal_is_recomputed` |
| AC-14 | A+C `test_moved_package_reports_recorded_destination` |
| AC-15 | A+C `test_reader_is_source_free_and_touches_only_the_package` |
| AC-16 | A+C `test_unsafe_or_renamed_asset_paths_are_rejected_without_outside_reads`; IO `test_asset_names_are_exact_allowed_basenames`, `test_asset_descriptors_map_by_path_and_reject_duplicates` |
| AC-17 | A+C `test_symlinked_members_are_rejected`, A+C `test_symlinked_package_root_is_rejected`; IO `test_symlinked_root_and_files_are_not_followed` |
| AC-18 | 모든 tamper 시험이 IO의 `assert_rejected` helper를 사용하며, 이 helper는 거부 전후 entry 목록·bytes·mtime snapshot이 같음을 확인한다 |

AC 밖의 추가 구현 검증:

- REQ-C-6 renderer allowlist: A `test_historical_v1_renderer_revision_is_accepted`, A `test_unknown_renderer_revision_is_rejected`
- `matplotlib_version` 기록값 보고: C `test_matplotlib_version_is_reported_not_pinned`
- REQ-C-3 domain별 reviewer 규칙: A+C `test_writer_text_rule_for_reviewer_is_preserved`
- A spec 고정 page geometry: A `test_spec_must_agree_with_its_fixed_page_geometry`
- data descriptor version: A+C `test_unsupported_data_descriptor_version_is_rejected`
