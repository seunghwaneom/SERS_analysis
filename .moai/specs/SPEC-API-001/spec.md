---
id: SPEC-API-001
title: "Closed reader and validator for reviewed A and C publication packages"
version: 1.0.0
status: implemented
created: 2026-09-23
updated: 2026-09-23
author: 승환
priority: high
lifecycle_level: spec-first
related:
  - docs/SERS_AC_checklist_revision_proposal_20260921.md (§3 W0-L, §9 W4b, §10 W4c)
  - docs/SERS_plan_review_addendum_20260921.md (§3, §8)
  - docs/SERS_AC_W0_qualification_20260921.md (§7, §9)
non_goals_ref: SPEC-CPA-004 (future, CPA package)
---

## HISTORY

| Version | Date | Author | Change |
|---|---|---|---|
| 0.1.0 | 2026-09-23 | 승환 | 최초 draft. HEAD `2f50a90` 기준 소스 확인 후 작성. 제품 코드 변경·시험 실행 없음. |
| 0.1.1 | 2026-09-23 | 승환 | Run 시작 시 run-plan.md의 교정 7건 적용(C1-C7). 인용 줄 번호는 모두 `2f50a90` 소스로 재확인했으며 틀린 인용은 없었다. 구현 중 확인 사항: A `spec.renderer_revision`은 `1d78085`에서 `sers-reviewed-a/v1`→`/v2`로 바뀌었으므로 reader는 writer가 실제로 기록한 두 값 `{sers-reviewed-a/v1, sers-reviewed-a/v2}`만 허용하고(그 밖의 값은 거부), `matplotlib_version`은 고정하지 않고 기록값으로만 보고한다. |
| 1.0.0 | 2026-09-23 | 승환 | 구현 완료(status: implemented), branch `feature/SPEC-AC-gaps`. Commits: `5f36ec5`(범위 내 무관한 `session_workflow` `RecordLedgerEntry` import 수정), `4b2465c`(`sers_core/_reviewed_package_io.py` 신설, `load_reviewed_a_package`·`load_reviewed_potential_response_package` 추가, 시험 3개 파일), `fb23ceb`(pypdf·refit/widen 관련 오래된 시험 기대값 2건 갱신), `d44d262`(review 후 hardening: `1e400` 등 범위 초과 숫자 거부, A renderer allowlist v1/v2). writer와 기존 legacy reader 및 `tests/test_reporting.py`(최종 변경 `f529d59`)는 변경하지 않았다. 구현과의 차이 교정: REQ-D-1(범위 초과 숫자), REQ-R-2(`CReferenceBundle`), REQ-C-6 신설(renderer allowlist), SP-1(`ReviewedPackageAsset.path`, 실제 type 이름), SP-3(실제 검증 순서). |

# SPEC-API-001: Reviewed A/C publication package의 closed reader 및 validator

## 1. 배경과 목적

W4c 체크리스트(`docs/SERS_AC_checklist_revision_proposal_20260921.md` §10)는 "새 package schema와 지원하는 기존 report schema를 분리해 writer/reader/validator를 함께 설계하고, unknown version 거부와 정상 구버전 읽기 계약을 각각 시험한다"고 요구한다. 현재 HEAD `2f50a90`에는 reviewed A/C package **writer만** 존재하고, package를 다시 읽어 검증하는 reader/validator는 없다. `sers-reviewed-a-package/v1` 및 `sers-reviewed-potential-response-package/v1` 문자열은 `sers_core/` 안에서 writer에만 나타난다(테스트에서는 C writer 결과 assertion `tests/test_potential_response_reporting.py:4379` 한 곳).

이 SPEC은 이미 publish된 reviewed package 디렉터리를 **source-free**로 읽고, closed schema·hash inventory·경로 안전성을 검증하는 reader를 정의한다. W0 §7 "Per-path permitted reads" 표의 "Portable C/A historical reader" 행(허용: manifest/payload/listed assets와 schema/hash 검사, 금지: 원본 raw source 요구 또는 current reuse authority)을 따른다.

## 2. Environment (확인된 현재 상태, HEAD 2f50a90)

### 2.1 A writer

- `sers_core/reviewed_a_publication.py:768` `save_reviewed_a_package(prepared, data, receipt, destination, *, cancel_check=None, before_commit=None) -> Path`
  - 반환값은 package root가 아니라 `<pkg>/manifest.json`이다(`:850`). reader는 package root 디렉터리를 받으므로 호출자는 반환값의 부모를 넘긴다(C1).
- manifest (`:800-816`) top-level key 집합: `{schema_version, domain, references, selection, spec, prepared, data, receipt, assets}`
  - `schema_version = "sers-reviewed-a-package/v1"`, `domain = "A"`
  - `references = {result: AReference.to_dict(), evidence: AReference.to_dict()}`; `AReference.to_dict()`는 `{schema_version, sha256, projection}`이며 projection 전체를 inline으로 포함한다(`sers_core/reporting.py:276-281`).
  - `spec` (`_spec_dict`, `:165-176`): `width_mm, height_mm, dpi, formats, pixel_size, png_density_ppm, renderer_revision="sers-reviewed-a/v2", matplotlib_version, style_policy="PublicationStyle/v1"`
  - `prepared` (`PreparedAFigure.to_dict`, `:227-236`): `selection, spec, result_sha256, evidence_sha256, row_count, assets[{format, sha256, byte_length}], prepared_sha256`
  - `data` (`PreparedAFigureData.to_dict`, `:699-709`): `schema_version="sers-reviewed-a-data/v1", columns, row_count, byte_length, sha256, result_sha256, evidence_sha256, prepared_sha256`
  - `receipt` (`_validated_receipt`, `:717-757`): 10개 closed field `schema_version="sers-reviewed-figure-approval/v1", domain="A", result_sha256, evidence_sha256, result_review_sha256, prepared_sha256, data_sha256, destination, reviewer, reviewed_at`
  - `assets` (`_asset_descriptor`, `:760-765`): `{path, byte_length, sha256}` 목록. 순서는 결정적이다: `prepared.assets` 순서의 `figure.{fmt}` 다음 `plotted-data.csv`(`:795-799`) (C7). reader는 순서가 아니라 path→descriptor mapping으로 비교한다(REQ-I-2).
- 파일: `figure.{fmt}` (fmt ∈ `{pdf, png, svg}`, `:150`; 실제 집합은 `spec.formats`), `plotted-data.csv`, `manifest.json`.
- manifest bytes = `types.canonical_json_bytes(manifest)` (`:817`, import `:29`).
- Commit: 동일 parent의 staging dir → `_atomic_rename_noreplace` (`sers_core/_atomic_publication.py:12`).

### 2.2 C writer

- `sers_core/potential_response_reporting.py:4026` `save_reviewed_potential_response_package(prepared, data, receipt, output_dir, *, cancel_check=None, before_commit=None) -> Path`
  - 반환값은 `<pkg>/manifest.json`(`output / MANIFEST_FILENAME`, `:4126`)이며 reader는 package root를 받는다(C1).
- manifest (`:4093-4103`) top-level key 집합: `{schema_version, references, prepared, data, receipt, assets}` — **`domain` key가 없다.** domain은 receipt 안(`receipt.domain == "C"`, `:4051-4055`)에만 있다.
  - `schema_version = "sers-reviewed-potential-response-package/v1"`
  - `references = {result: CReference.to_dict(), evidence: CReference.to_dict()}` (`:2024-2029`), evidence projection은 `producer_payload`와 그 digest를 inline 포함(`:7295-7317`).
  - `prepared` (`PreparedPotentialFigure.to_dict`, `:2644-2652`): `selection, spec, result_sha256, evidence_sha256, assets[{format, sha256, byte_length}], prepared_sha256` — A와 달리 **`row_count`가 없다** (C2).
  - `prepared.spec` (`PotentialFigureSpec.to_dict`, `:2508-2536`): 15-key 중첩 `page` object(`width_mm, height_mm, formats, dpi, nominal_dpi, pixel_size, pixel_width, pixel_height, rounding_policy, pixel_rounding_policy, density_policy, png_density_policy, png_density_ppm, density_ppm, layout_tolerance_mm`)와 그 밖의 9개 key(`layout_revision, renderer_policy, renderer_environment, style_policy, matplotlib_version, renderer_version, font_size_pt, minimum_font_size_pt, line_width_pt`) (C2). `PotentialFigureSpec.__post_init__`은 설치된 Matplotlib 버전을 요구하므로(`:2473-2476`) reader는 이 객체를 생성하지 않고 `matplotlib_version`을 기록값으로만 보고한다.
  - `data` (`PreparedPotentialFigureData.descriptor`, `:3965-3975`): `schema_version="sers-reviewed-potential-response-data/v1", columns, row_count, byte_length, sha256, result_sha256, evidence_sha256, prepared_sha256, selection` — A에 없는 **`selection`**이 있다 (C2).
  - `receipt`: A와 같은 10개 closed field, `domain="C"` (`:4043-4074`).
  - `assets`: `{path, sha256, byte_length}` 목록, path 이름순 정렬(`:4085-4092`).
- 파일: `figure.{fmt}`, `plotted-data.csv`, `manifest.json` (`MANIFEST_FILENAME`, `:64`).
- manifest bytes = `types.canonical_json_bytes(manifest)` (`:4112`, import `:53-58`). Commit은 `_publish_staging` (`:1320`).

### 2.3 보존해야 할 legacy reader 계약

- `sers_core/reporting.py:1596` `load_report_manifest(source)`: schema-less JSON object → `LegacyReportManifestView`(`:1623-1624`), `REPORT_MANIFEST_SCHEMA_VERSION` 외의 `schema_version` → `ValueError`(`:1625-1629`). 중복 key/non-finite 거부(`:1606-1620`).
- `tests/test_reporting.py:1797` `StagedReportingV2Tests::test_schema_less_v1_is_byte_immutable_read_only_legacy`: schema-less v1 fixture가 read-only legacy view로 읽히고 bytes가 불변이어야 한다.
- `sers_core/potential_response_reporting.py:1707` `load_potential_response_report(path)`: 기존 portable C report reader(호출 경로 `:1709-1728`).
- W0 §9.5의 `load_voltage_independent_report_manifest`(v1/v2/v3), `load_assessment_report_manifest`(v1)도 변경 대상이 아니다.

### 2.4 재사용 가능한 source-free validator (확인됨)

- A: `validate_a_result_reference` (`sers_core/reporting.py:4431`), `validate_a_evidence_reference` (`:4543`)
- C: `validate_c_result_reference` (`sers_core/potential_response_reporting.py:8417`), `validate_c_evidence_reference` (`:8439`); `CReference.__post_init__`이 projection으로부터 domain-separated digest를 재계산한다(`:2000-2022`).

## 3. Assumptions

| ID | Assumption | Confidence | Evidence | Risk if wrong | Validation |
|---|---|---|---|---|---|
| AS-1 | 위 reference validator들은 파일/raw source를 열지 않는 순수 함수다. | Medium | 시그니처와 `CReference` body 확인; A validator body 전체는 미확인. | reader가 source-free 요구를 위반. | run 단계에서 `open`/`Path.read_bytes` spy 시험. |
| AS-2 | 두 writer 모두 `types.canonical_json_bytes`를 사용한다. | High | import 확인(A `:29`, C `:53-58`). | canonical 재직렬화 비교가 오탐. | round-trip 시험. |
| AS-3 | 현재 publish된 reviewed package는 개발·시험 산출물뿐이며 외부 배포된 v1 package 호환 부담은 없다. | Medium | reader 부재. | 과거 package 거부 시 사용자 혼란. | 사용자 확인. |
| AS-4 | **A 한정.** A `prepared_sha256`은 rows 전체를 포함한 descriptor의 digest(`reviewed_a_publication.py:207-218`)이나 manifest에는 `row_count`만 있다. 따라서 A reader는 이를 재계산할 수 없다. C `prepared_sha256`은 `canonical_sha256(prepared에서 prepared_sha256을 뺀 것)`이므로(`potential_response_reporting.py:2613-2620`) 재계산할 수 있다 (C3). | High | 소스 확인. | 과대 주장. | 요구사항에 한계 명시(REQ-C-5). |

## 4. Requirements (EARS)

E/D/C/R/I의 5개 group이 기능 단위이며, plan.md의 5개 파일에 대응한다. §4.6 REQ-X는 여섯 번째 모듈이 아니라 다섯 group 모두에 적용되는 공통 source-free 제약이다. 식별자 `REQ-{group}-{n}`.

### 4.1 Group E — Entry와 schema dispatch

- **REQ-E-1 (Ubiquitous)**: 시스템은 **항상** reviewed package reader를 기존 `load_report_manifest` 및 `load_potential_response_report`와 **별도의 명시적 entry point**로 제공해야 한다.
- **REQ-E-2 (Event-driven)**: **WHEN** A reader가 호출되면 **THEN** `schema_version`이 정확히 `"sers-reviewed-a-package/v1"`이고 `domain == "A"`인 경우에만 진행해야 한다.
- **REQ-E-3 (Event-driven)**: **WHEN** C reader가 호출되면 **THEN** `schema_version`이 정확히 `"sers-reviewed-potential-response-package/v1"`이고 `receipt.domain == "C"`인 경우에만 진행해야 한다.
- **REQ-E-4 (Unwanted)**: `schema_version`이 없거나, 문자열이 아니거나, 위 값과 다르면(`/v2`, 대소문자·공백 차이, 다른 domain의 package 포함) 시스템은 이를 legacy/다른 reader로 **fallback하거나 migration하지 않아야 한다**. 명시적 오류로 거부한다.
- **REQ-E-5 (Unwanted)**: 시스템은 `load_report_manifest`, `LegacyReportManifestView`, `load_potential_response_report`의 기존 입력별 결과·오류 의미를 **변경하지 않아야 한다**. 특히 schema-less v1 report는 계속 `LegacyReportManifestView`로 읽혀야 한다(checklist §3, addendum §3: "unknown schema 거부"는 지원 구버전 읽기를 깨라는 뜻이 아니다).

### 4.2 Group D — Strict decoding

- **REQ-D-1 (Ubiquitous)**: 시스템은 **항상** `manifest.json`을 UTF-8 JSON object로 decode하며 중복 key와 `NaN`/`Infinity`/`-Infinity`를 거부해야 한다(`reporting.py:1606-1620`의 `object_pairs_hook`/`parse_constant` 패턴과 동등). `json.loads`는 `1e400`처럼 범위를 넘는 숫자 literal을 `parse_constant` 호출 없이 `inf`로 바꾸므로, `parse_float` hook으로 non-finite float도 거부한다(`_reviewed_package_io.py` `_reject_non_finite_float`).
- **REQ-D-2 (Ubiquitous)**: 시스템은 **항상** decode된 manifest를 `types.canonical_json_bytes`로 재직렬화한 bytes가 디스크 bytes와 정확히 같은지 확인해야 한다. 다르면 거부한다(비정규 공백·key 순서·escape 변조 탐지).
- **REQ-D-3 (Unwanted)**: 숫자 field(`byte_length`, `row_count`, `dpi`, `pixel_size` 원소 등)에 `bool`이 오면 시스템은 이를 숫자로 **수용하지 않아야 한다**(`type(v) is int` 또는 동등 검사; `isinstance(True, int)`가 참임에 유의). float field는 유한값만 허용한다.
- **REQ-D-4 (Unwanted)**: hash field(`sha256`, `*_sha256`)가 소문자 64자리 hex가 아니면 시스템은 이를 **수용하지 않아야 한다**.

### 4.3 Group C — Closed structure와 cross-field binding

- **REQ-C-1 (Ubiquitous)**: 시스템은 **항상** domain별 closed key 집합(§2.1, §2.2)을 manifest top-level과 모든 nested object(`spec`, `prepared`, `prepared.assets[]`, `data`, `receipt`, `assets[]`, `references.*`)에 적용하고, 누락 또는 **unknown field**가 있으면 거부해야 한다. A/C 대칭을 가정하지 않는다(C top-level에는 `domain`이 없다).
- **REQ-C-2 (Ubiquitous)**: 시스템은 **항상** 다음 등식을 검증해야 한다.
  - `receipt.result_sha256 == references.result.sha256 == prepared.result_sha256 == data.result_sha256`
  - `receipt.evidence_sha256 == references.evidence.sha256 == prepared.evidence_sha256 == data.evidence_sha256`
  - `receipt.prepared_sha256 == prepared.prepared_sha256 == data.prepared_sha256`
  - `receipt.data_sha256 == data.sha256`
  - A: `selection == prepared.selection`, `spec == prepared.spec`, `data.row_count == prepared.row_count`, `data.columns`가 writer column 목록과 동일
- **REQ-C-3 (Ubiquitous)**: 시스템은 **항상** receipt의 10개 closed field와 `schema_version == "sers-reviewed-figure-approval/v1"`, `reviewer`/`reviewed_at` 규칙을 각 domain writer와 같은 기준으로 재검사해야 한다. 규칙은 domain마다 다르다 (C4): A는 임의의 문자열 또는 null을 허용하고(`reviewed_a_publication.py:742-745`), C는 null 또는 공백만이 아닌 문자열만 허용한다(`potential_response_reporting.py:4071-4074`).
- **REQ-C-4 (State-driven)**: **IF** package가 기록 당시와 다른 위치에서 읽히면 **THEN** 시스템은 `receipt.destination`을 **기록된 값으로만 보고**하고 현재 경로와 비교하여 거부하지 않아야 한다(portable historical reader; W0 §7 표 4행. current reuse authority를 부여하지 않음).
- **REQ-C-5 (Ubiquitous)**: **A**: `prepared_sha256`은 rows 전체로부터 계산되지만 manifest에는 rows가 없으므로, 시스템은 **항상** 이를 writer-time seal로 취급하고 cross-field 일치만 검증해야 한다. 반환 객체·문서는 "재계산하지 않음"을 명시해야 한다(`prepared_sha256_recomputed=False`). **C**: seal이 manifest의 `prepared` metadata만 덮으므로 시스템은 **항상** `canonical_sha256(prepared minus prepared_sha256)`을 재계산해 일치를 요구하고 `prepared_sha256_recomputed=True`를 보고해야 한다 (C3).
- **REQ-C-6 (Unwanted)**: A `spec.renderer_revision`(및 동일해야 하는 `prepared.spec.renderer_revision`)이 v1 package writer가 실제로 기록한 값 `{"sers-reviewed-a/v1", "sers-reviewed-a/v2"}`(`reviewed_a_publication.py` `_A_PACKAGE_RENDERER_REVISIONS`) 밖이거나 문자열이 아니면 시스템은 이를 **수용하지 않아야 한다**("renderer_revision is not a known revision"). 두 domain 모두 `matplotlib_version`은 고정하지 않고 비어 있지 않은 기록값으로만 보고한다.

### 4.4 Group R — Reference 재검증

- **REQ-R-1 (Event-driven)**: **WHEN** A package를 읽으면 **THEN** 시스템은 `references.result`/`references.evidence`를 `validate_a_result_reference`/`validate_a_evidence_reference`로 검증하여 embedded projection으로부터 digest를 재계산해야 한다. result-evidence link는 `validate_a_evidence_reference`가 아니라 `AReferenceBundle(result, evidence)` 생성으로 강제한다(`reporting.py:285-302`) (C5).
- **REQ-R-2 (Event-driven)**: **WHEN** C package를 읽으면 **THEN** 시스템은 `validate_c_result_reference`와 `validate_c_evidence_reference(..., result_ref=...)`로 검증하고 result/evidence link 일치를 확인해야 한다. 구현은 추가로 `CReferenceBundle(result, evidence)`를 생성하여 evidence producer payload가 embedded result로 정확히 projection되는지 확인한다.
- **REQ-R-3 (Unwanted)**: 시스템은 reference 검증을 위해 원본 raw spectrum, 외부 audit 파일, 코드 provenance 파일 등 package 밖의 어떤 파일도 **열지 않아야 한다**.

### 4.5 Group I — Inventory와 filesystem 안전성

- **REQ-I-1 (Ubiquitous)**: 시스템은 **항상** package 디렉터리의 실제 entry 집합이 `{manifest.json} ∪ {assets[].path}`와 정확히 같은지 확인해야 한다. 누락 asset, 목록에 없는 추가 파일, 하위 디렉터리(staging 잔재 포함)는 거부한다.
- **REQ-I-2 (Unwanted)**: asset `path`가 basename이 아니거나(`/`, `\`, drive prefix, 절대경로), `.`/`..`를 포함하거나, 허용 이름 집합(`figure.{pdf|png|svg}`, `plotted-data.csv`) 밖이거나, 중복되면 시스템은 이를 **수용하지 않아야 한다**. 경로 비교는 목록 순서에 의존하지 않고 path→descriptor mapping으로 한다.
- **REQ-I-3 (Unwanted)**: package root, `manifest.json`, 또는 asset이 symlink/junction이거나 regular file이 아니면 시스템은 이를 **따라가지 않아야 한다**(`potential_response_reporting.py:1711` 패턴).
- **REQ-I-4 (Ubiquitous)**: 시스템은 **항상** 각 asset bytes의 길이와 SHA-256을 `assets[]`와 `prepared.assets[]`(format 기준) 양쪽에 대해 검증하고, `plotted-data.csv` bytes의 SHA-256/길이를 `data.sha256`/`data.byte_length`와 대조해야 한다.
- **REQ-I-5 (Ubiquitous)**: 시스템은 **항상** figure asset format 집합이 `prepared.assets[].format` 집합 및 spec의 format 목록(A: `spec.formats`, C: `prepared.spec.page.formats`)과 같은지 확인해야 한다 (C6).

### 4.6 공통 Unwanted (source-free)

- **REQ-X-1 (Unwanted)**: reader는 raw input을 열거나, discovery/refit/bootstrap/sensitivity/scientific-validation seam을 호출하거나, figure를 render하거나, `export_publication`/`run_measured_diagnostics`를 호출하지 **않아야 한다**(checklist §9 W4b, §10 W4c).
- **REQ-X-2 (Unwanted)**: reader는 package 내 어떤 byte도 쓰거나 이동·삭제하지 **않아야 한다**. 실패 시에도 package bytes는 불변이어야 한다.
- **REQ-X-3 (Optional)**: **가능하면** reader는 검증된 결과를 immutable view(frozen dataclass)로 반환하고, 각 거부 사유를 식별 가능한 오류 메시지(field path 포함)로 제공한다.

## 5. Specifications

- **SP-0 Entry point (구현)**: A `sers_core.reviewed_a_publication.load_reviewed_a_package(path)`, C `sers_core.potential_response_reporting.load_reviewed_potential_response_package(path)`. `path`는 package root 디렉터리이며 writer가 반환한 `manifest.json` 경로를 넘기면 거부된다. 공통 primitive는 `sers_core/_reviewed_package_io.py`(private module)에 있다.
- **SP-1 반환 계약**: A `ReviewedAPackageView`, C `ReviewedPotentialPackageView`(둘 다 `frozen=True, slots=True` dataclass) — `schema_version`, `domain`, `manifest_sha256`(디스크 manifest bytes의 SHA-256), `references`(`ReviewedPackageReferences[AReference]` / `ReviewedPackageReferences[CReference]`; `.result`/`.evidence`는 재검증된 reference), `selection`(A `AFigureSelection`, C `PotentialFigureSelection`), `matplotlib_version`(기록값), `receipt`(read-only `MappingProxyType`), `assets`(path→`ReviewedPackageAsset{path, sha256, byte_length}`, read-only mapping), `recorded_destination`, `prepared_sha256`, `data_sha256`, `row_count`, `prepared_sha256_recomputed`(A `False`, C `True`, REQ-C-5). asset bytes 자체는 반환하지 않는다.
- **SP-2 오류 type**: A는 `ValueError`, C는 `PotentialResponseReportError`로 각 writer 관례를 따른다. 공통 helper는 호출자가 넘긴 `error` factory를 사용한다(plan.md 위험 R-3).
- **SP-3 검증 순서 (구현)**: package root와 `manifest.json`의 filesystem 검사(I-3; symlink와 Windows reparse point 거부, 읽는 동안 변경 탐지) → strict decode(D-1) → schema/domain dispatch(E) → closed structure와 scalar 검사(C-1, C-3, C-6, D-3, D-4; asset 이름 안전성 I-2도 이 단계에서 asset을 열기 전에 검사) → canonical bytes(D-2) → references(R) → cross-field(C-2, C-5, I-5 format 집합) → inventory(I-1 entry 집합, I-3/I-4 asset별 검사와 bytes 길이·SHA-256). 어느 단계든 첫 실패에서 중단하며 부분 view를 반환하지 않는다.

## 6. Open Questions (사용자 결정 필요 — 이 SPEC은 결정하지 않음)

### Q1. Full audit/exclusions: package에 bytes로 포함 vs hash로만 binding

현재 상태: 두 package 모두 evidence projection을 manifest에 inline으로 포함하고 domain-separated digest로 봉인한다(A `reporting.py:276-281`, C `:2024-2029`, `:7295-7317`). 그러나 W3 retained audit 전체 및 선택되지 않은 실패/exclusion ledger는 별도 asset bytes로 package 안에 들어있지 않고 evidence reference hash를 통해서만 결속된다. A의 `audit` field는 현재 빈 `sers-a-audit/v1` registry만 허용한다(`reporting.py:3625-3634`).

| 선택지 | 내용 | 영향 |
|---|---|---|
| **(권장) Q1-a: bind by hash 유지** | reader는 embedded evidence projection과 digest만 검증. audit 전체는 별도 archive로 남고 package는 hash로만 지시. | writer 변경 없음(non-goal 준수). 최소 변경. package 단독으로는 audit 내용 열람 불가. |
| Q1-b: audit bytes를 asset으로 포함 | writer가 `audit.json` 등을 추가, inventory·schema version 상승(`/v2`). | writer format 변경 → 이 SPEC의 non-goal 위반. 별도 SPEC 필요. |

어느 선택이든 reader는 **package 밖의 audit 파일을 열지 않는다**(REQ-R-3). Q1-b 채택 시 이 SPEC은 v1 reader로 동결하고 v2는 후속 SPEC으로 분리한다.

### Q2. (확인용) destination 비교 정책

REQ-C-4는 portable reader 원칙에 따라 `receipt.destination`을 기록값으로만 다룬다. "현재 위치와 같아야만 유효"라는 더 강한 정책을 원하면 별도의 opt-in 검사로 추가해야 하며 기본값으로 두지 않는 것을 권장한다.

## 7. Non-goals

- reviewed A/C **writer의 format·schema·파일 구성 변경 없음** (`save_reviewed_a_package`, `save_reviewed_potential_response_package` 출력 bytes 불변).
- **CPA package reader 없음** — 향후 별도 SPEC-CPA-004.
- W3 retained audit 내용 설계, W4b/W4c의 approval/receipt 생성 로직, Panel UI 연결 없음.
- PNG pHYs/PDF page 크기 등 asset 내용의 semantic 재검증 없음(hash 일치만). 필요 시 후속 SPEC.
- 기존 legacy reader(`load_report_manifest`, `load_potential_response_report`, voltage-independent/assessment reader)의 동작 변경 없음.
- 자동 migration, 버전 fallback, 손상 package 복구 없음.

## 8. Traceability

| Requirement | Source | Acceptance |
|---|---|---|
| REQ-E-* | checklist §10 (W4c "unknown version 거부"), §3 (W0-L), addendum §3 | AC-1, AC-2, AC-6, AC-7, AC-11, AC-12 |
| REQ-D-* | W0 §9.2 ("Unknown wrapper versions/keys ... reject") | AC-8, AC-9, AC-10 |
| REQ-C-* | W0 §9.2, §7 표 4행 | AC-1, AC-2, AC-13, AC-14 (REQ-C-6: acceptance.md §5 추가 검증) |
| REQ-R-* | W0 §7 (byte authority), §9.6 G-P | AC-1, AC-2, AC-15 |
| REQ-I-* | checklist §9 W4b, W0 §9.2 ("unsafe paths, unlisted/mismatched assets") | AC-3, AC-4, AC-5, AC-16, AC-17 |
| REQ-X-* | checklist §9 W4b (scientific seam 0회), W0 §7 | AC-15, AC-18 |

## Resolved decisions (2026-09-23)

- Q1 (audit bytes vs hash binding): keep hash binding; writer format unchanged; audit bytes stay out of the package.
