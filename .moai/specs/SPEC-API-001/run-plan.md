# SPEC-API-001 Run Plan (Phase 1/1.5)

Status: produced by manager-strategy; initially postponed, then approved by the user and executed on 2026-09-23 (manager-ddd).
Base: branch feature/SPEC-AC-gaps @ 682954e (product code == 2f50a90).

## SPEC corrections to apply at run start

Applied to spec.md/acceptance.md 0.1.1 as C1-C7; every cited line was re-checked against `2f50a90` and none was wrong.

1. Both writers return `<pkg>/manifest.json`; readers take the package root directory (AC-2 must use the parent).
2. §2.2 missing C nested keys: C `data` has `selection`; C `prepared` has no `row_count`; C `spec` has a nested 15-key `page` object plus 9 other keys (`potential_response_reporting.py:2508-2536`).
3. AS-4 / REQ-C-5 hold for A only. C `prepared_sha256` is recomputable (`canonical_sha256(prepared minus prepared_sha256)`, `:2613-2620`): C reader recomputes and reports `prepared_sha256_recomputed=True`; A stays False.
4. REQ-C-3 differs per domain: A accepts any string/null reviewer/reviewed_at (`reviewed_a_publication.py:742-745`); C rejects blank/whitespace text (`:4071-4074`).
5. REQ-R-1 for A: result-evidence link is enforced by building `AReferenceBundle(result, evidence)` (`reporting.py:285-302`), not by `validate_a_evidence_reference`.
6. REQ-I-5 also covers C via `prepared.spec.page.formats`.
7. A asset order is deterministic: `prepared.assets` in order, then `plotted-data.csv` (`:795-799`).

## Design

- New `sers_core/_reviewed_package_io.py`: strict decode, canonical-bytes check, filesystem/inventory checks; takes an error factory (A -> ValueError, C -> PotentialResponseReportError).
- `load_reviewed_a_package` in `reviewed_a_publication.py`; `load_reviewed_potential_response_package` in `potential_response_reporting.py`.
- Data-descriptor version allowlist: `{version: (keys, columns)}` with literal strings; only v1 now (SPEC-UPDATE-001 adds v2).
- Do not construct `PotentialFigureSpec` (its `__post_init__` pins the installed matplotlib version); report `spec.matplotlib_version` only.
- Writers and legacy readers unchanged.

## Tasks

| ID | Description | Depends |
|---|---|---|
| TASK-001 | Import `RecordLedgerEntry` under `TYPE_CHECKING` in `session_workflow.py` (ruff F821) | - |
| TASK-002 | Shared helpers in `_reviewed_package_io.py` + `tests/test_reviewed_package_io.py` | - |
| TASK-003 | A reader + frozen `ReviewedAPackageView` | 002 |
| TASK-004 | C reader + view, C prepared_sha256 recompute | 002 |
| TASK-005 | A tamper tests (`tests/test_reviewed_a_package_reader.py`) | 003 |
| TASK-006 | C tamper tests (`tests/test_reviewed_potential_package_reader.py`, reuse `_reviewed_package_fixture`) | 004 |
| TASK-007 | Cross-domain, legacy-preservation, source-free tests | 003, 004 |

## Verification

- New: `.venv-panel/Scripts/python.exe -m pytest tests/test_reviewed_package_io.py tests/test_reviewed_a_package_reader.py tests/test_reviewed_potential_package_reader.py -q`
- Must stay green unedited: `tests/test_reviewed_a_publication.py`, `tests/test_potential_response_reporting.py`, `tests/test_reporting.py::StagedReportingV2Tests::test_schema_less_v1_is_byte_immutable_read_only_legacy`
- Lint: `uvx ruff check sers_core sers_panel` -> 0 errors
- Risk: symlink creation may be unavailable on Windows; AC-17 then skips with reason and is reported NOT RUN.
