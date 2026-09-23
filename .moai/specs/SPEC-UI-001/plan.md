# SPEC-UI-001 Implementation Plan

Traceability: SPEC-UI-001 / T07 [R12]. Development mode: DDD (ANALYZE-PRESERVE-IMPROVE). No time estimates; priority-ordered milestones only.

## Milestones

- Primary Goal (Priority High): band-unit invariant and `N_terminal` in audit counts (REQ-1, REQ-2, REQ-4.4).
- Secondary Goal (Priority High): user-review axis and CN logical/job counts (REQ-3, REQ-4.1-4.3).
- Final Goal (Priority Medium): Panel display that never reads mixed states as success (REQ-5).

## Task decomposition

### TASK-1 PRESERVE: characterization tests (REQ all)

- Files: `tests/test_p0_batch_plan_ledger.py`, `tests/test_p1_statistics_boundaries.py` (extend existing; around `:162` where `payload["counts"]["by_status"]` is asserted).
- Capture current behavior: `_record_lifecycle` rollup of CC `completed_eligible` + CN `failed` == `completed_eligible`; `independent_complete` is true for that record; `by_status` sums to `record_band_units`; `plan.exclusions` not in `record_band_units`.
- These pin the non-goal (no enum/rollup meaning change).

### TASK-2 IMPROVE: invariant and terminal count in `_counts`

- File/symbol: `sers_core/cpa_statistics.py::_counts` (`:48-101`).
- Add `n_requested` (== `record_band_units`), `n_terminal` (sum over `_TERMINAL`-equivalent statuses in `_STATUSES`), a drift guard `set(_STATUSES) == batch_plan._ALL_STATUSES`, and a hard check `sum(by_status.values()) == n_requested`; both call `fail(...)` with the mismatched values.
- Do not add any `processed` field. Optionally add `attempted` only if derivable from existing evidence (REQ-2.3); otherwise omit.
- Keep all existing keys unchanged.

### TASK-3 IMPROVE: user-review axis

- File/symbol: `sers_core/cpa_statistics.py::_counts`; reads `RecordLedgerEntry.user_reviewed` (`batch_plan.py:144`) and `independent_complete` (`:161-169`).
- Add `user_review = {"denominator": n_independent, "reviewed": ..., "awaiting": ..., "not_applicable": ...}` keyed by record, separate from `by_status`. `completed_review_required` is not mapped into this axis.

### TASK-4 IMPROVE: CN logical vs job counts

- Files/symbols: `sers_core/cpa_statistics.py::_counts` and `summarize_cpa_batch` (`:104`); identity source `sers_core/_cpa_cache_identity.py::cn_unit_identity` (`:133-199`), `CPAUnitIdentity` (`sers_core/cpa_batch_evidence.py:74-115`), checkpoint rows check `sers_core/_cpa_checkpoint_units.py:218`.
- Add `cn_units = {"logical_record_band_units": <CN band rows>, "numerical_jobs": <distinct cn_resolved_group keys> | None, "numerical_jobs_reason": ...}`.
- ANALYZE step: confirm which input already reaching `summarize_cpa_batch` carries the CN identity key. If none does, report `numerical_jobs: null` with reason rather than adding a new ledger or inferring from row count.

### TASK-5 IMPROVE: Panel display

- File/symbol: `sers_panel/sections/source.py::SourceSection._render_batch` (`:630-670`).
- Primary line: band-unit six-state counts, `N_requested`, `N_terminal`, user-review counts, CN logical/job counts. Record-status counts (`:639-644`) and `independent {n}` (`:665-670`) relabeled as derived summary.
- No "success/complete" wording unless every band unit is `completed_eligible`. Prefer a shared pure helper with TASK-2..4 so UI and audit values match.

## Dependencies

- External SPEC dependencies: none. Internal order: TASK-1 before TASK-2..5; TASK-5 after TASK-2..4.
- No new libraries.

## Risks and responses

| Risk | Response |
|---|---|
| CN identity key not available in `_counts` inputs | Emit `null` + reason (REQ-4.3); do not invent evidence; record the gap for a follow-up |
| Adding keys to statistics payload changes `statistics_sha256` | Intended identity/schema change; check whether `_SCHEMA` bump is required and keep numerical values unchanged (T01 separation) |
| Invariant `fail` breaks existing callers with inconsistent fixtures | Characterization first (TASK-1); fixture fixes only, no production relaxation |
| Temptation to fix `_record_lifecycle` rollup | Explicit non-goal; handle at display/count layer only |
| UI and audit counts drift | Single helper used by both (TASK-5) |
