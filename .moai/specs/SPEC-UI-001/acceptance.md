# SPEC-UI-001 Acceptance Criteria

Traceability: SPEC-UI-001 / T07 [R12]. All scenarios are NOT RUN at SPEC time.

## Main scenarios

### AC-1 Invariant holds on a normal batch (REQ-1.1, REQ-1.2)

- Given a `FrozenBatchPlan` with 2 records and selected bands `("CC", "CN")` (4 band units)
- When bands are driven to `completed_eligible`, `failed`, `running`, `not_run` via existing `mark_*` calls and `summarize_cpa_batch` is called
- Then `counts["n_requested"] == 4 == counts["record_band_units"]`, `sum(counts["by_status"].values()) == 4`, and `counts["n_terminal"] == 2`

### AC-2 Invariant violation fails closed (REQ-1.3)

- Given a valid plan, and `sers_core.cpa_statistics._STATUSES` monkeypatched to a five-value subset (simulating vocabulary drift from `batch_plan._ALL_STATUSES`; a frozen plan cannot hold an out-of-vocabulary status)
- When `summarize_cpa_batch` / `_counts` runs
- Then it raises through `fail(...)` naming the drift or both mismatched values, and no partial payload is returned

### AC-3 UI matches audit (REQ-5.1, REQ-5.3)

- Given any plan state from AC-1
- When `SourceSection._render_batch` renders
- Then the displayed `N_requested`, `N_terminal`, six-state counts, user-review counts and CN counts equal `payload["counts"]` values

## Edge cases

### AC-4 CC eligible + CN failed (REQ-5.2, evolution spec §2.1)

- Given one record with CC `completed_eligible` and CN `failed`
- When counts and Panel are produced
- Then `by_status` has eligible 1 and failed 1; the record rollup still reads `completed_eligible` (unchanged `_record_lifecycle`) but is labeled derived; neither the record nor the batch is shown as success/complete; the CN failure reason is visible

### AC-5 Cancel before start (REQ-2.2)

- Given a band in `not_run`
- When `mark_cancelled(target_id, band, reason)` is called without prior `mark_running`
- Then `N_cancelled` and `N_terminal` include it, any `attempted` count (if present) excludes it, and no field named `processed` appears in counts or Panel text

### AC-6 Eligible but awaiting user review (REQ-3.1, REQ-3.2, REQ-3.3)

- Given a record whose bands are `completed_eligible` and `user_reviewed` is false
- When counts are produced
- Then lifecycle shows `completed_eligible`, `user_review.awaiting` includes it, and a separate record with `completed_review_required` is not counted as awaiting user review merely because of that status

### AC-7 CN group of 3 records = 3 logical units / 1 job (REQ-4.1, REQ-4.2)

- Given 3 records whose CN bands were filled by one `cn_resolved_group` identity (one key, 3 `target_ids`)
- When counts are produced
- Then `cn_units.logical_record_band_units == 3` and `cn_units.numerical_jobs == 1`, and the two values are never summed into one denominator

### AC-8 CN job evidence absent (REQ-4.3)

- Given CN bands exist but no CN identity evidence is available
- When counts are produced
- Then `cn_units.numerical_jobs` is null with a non-empty reason; it is not inferred from row count

### AC-9 Admission-rejected excluded from denominator (REQ-4.4)

- Given a plan frozen with 1 `BatchExclusion` and 2 admitted records, one of them gate-blocked
- When counts are produced
- Then `n_requested` counts only the 2 admitted records' band units (gate-blocked bands counted as `not_run`), and the exclusion appears only in `intake_exclusion_ledger_records` / admission fields

## Non-goal guards

- Existing tests on the six-value vocabulary, `_TERMINAL`, reason-required set and `_record_lifecycle` rollup pass unchanged.
- No numerical output (fit values, selection) changes for existing fixtures.

## Quality gates and Definition of Done

- All AC-1..AC-9 automated in `tests/test_p1_statistics_boundaries.py` / `tests/test_p0_batch_plan_ledger.py` (and a Panel render test for AC-3/AC-4); no `skip`/`only`.
- ruff/mypy clean on changed files; coverage of changed lines >= 85%.
- Panel verified with a real render snapshot of the AC-4 state.
