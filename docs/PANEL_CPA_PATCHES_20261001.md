# CPA Panel red-team patches - 2026-10-01

Patch follow-up to [the actual-data review](PANEL_CPA_REDTEAM_20261001.md).
Scope is F01-F11 on the same 35-file Ag/CPA corpus. No estimator, threshold,
uncertainty-method, holdout or source-data change is authorized.

Evidence root: `.omc/state/panel-cpa-patches-20261001/`.

## F01 - automatic reviewed references and result retention

- Accept the producer's optional closed `cohort-search-range/v1` receipt and
  validate its effective bounds. Keep approval evidence separate from scientific identity.
- Retain completed results when reference construction fails after source validation,
  while revoking every review/save authority. Stale sources still invalidate results,
  including mutations between worker failure and owner-thread publication.
- Lead independently re-read all changed production/tests and ran 86 complete
  publication/intake tests plus 28 scoped reviewed-workflow tests: **114 passed**.
  LSP, Ruff, compilation and scoped whitespace checks pass.
- Receipts: `A1/report.md`, `A-check.md`, `A-lead-regressions.log`,
  `A-lead-reviewed.log`. The incomplete earlier broad run is not a green receipt.
- Real CPA reviewed-save acceptance remains pending; the live browser has loaded
  35 records, recovered the same four candidates and assessed the same R1/R2.

## F02/F05/F08 - safe controls, submitted intent and truthful status

- Reset uses action/result-bound discard confirmation; a single click preserves
  unsaved A/C, and other actions or replacement results cannot reuse consent.
- A benign summary refresh preserves unsent manual bounds and the unchecked
  automatic-range draft. New accepted automatic ranges still synchronize.
- Refused source submissions cannot replace the accepted form snapshot.
  Workflow progress/completion stays visible beside refusal details, with the
  applied baseline and pending live edits explicitly distinguished.
- Lead independently ran all four affected Panel modules: **75 passed**.
  Event-controlled tests cover both worker success and failure without sleeps.
  The intentionally stale status expectation was corrected, not classified as pre-existing.
- Receipts: `A2/report.md`, `A4/report.md`, `A-integration.md`,
  `A-lead-regressions.log`. Mandatory patch-tool autoformat explains additional
  whitespace changes in the already-in-scope source/test files.

## F03/F11 - component uncertainty and record counts

- Stage 4 reads the producer's component-prefixed center/height SE keys.
  Missing covariance remains unavailable; no uncertainty method changed.
- Stage 5 distinguishes unique full-path source records from component rows,
  including colliding basenames in different SPOT folders.
- Lead independently ran the three related Panel modules: **86 passed**.
  Tests include the observed 0.0818 center SE, multi-component indexing,
  missing errors and separate source/component counts.
- Receipts: `A3/report.md`, `A-lead-regressions.log`.

## Status

- `software_status`: F01/F02/F03/F05/F08/F11 scoped checks pass. Lead totals:
  247 tests plus 28 scoped reviewed-workflow tests, all passed; remaining patches
  and final real-surface integration pending.
- `scientific_status`: unchanged and not scientifically validated.
- `native_gui_status`: live Panel verification in progress; not accepted yet.
