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

## F04 and native F07 - metadata and intensity-unit provenance

- Corrected means retain unresolved and explicitly unconfirmed contributor
  metadata, including metal/reference. Absent verification evidence stays unknown.
- Native previews, corrected means and quality plots share explicit record units
  or unknown; `normalization="none"` no longer certifies counts. Recorded
  normalization remains labelled as normalized.
- Scoped run: **155 passed**, with **2 pre-existing gallery failures** reproduced
  unchanged using HEAD plotting code. Existing normalization/array tests:
  **2 passed plus 9 subtests** after four intentionally stale unit expectations
  were updated. No numeric assertions were removed.
- Receipts: `B1/report.md`, `B1/green.log`, `B1/preexisting-gallery.log`,
  `B1/legacy-unit-green.log`. The required patch tool normalized the previously
  CRLF `tests/test_visual_workflow.py`; its semantic delta is four expectations.
- Inherited 2c changes are excluded by constructing staged blobs from HEAD
  plus this patch, leaving the working files and their prior edits intact.
- A clean archive of the staged tree, without inherited changes, passed all
  **35 new F04/F07 cases** (`B1/staged-tree-tests.log`).

## F06 and reviewed F07 - identifiable SPOTs and honest units

- Color and marker identify SPOT consistently across panels/components; line
  style identifies components. Duplicate-voltage observations and available
  conditional SE remain attached to their exact tracks.
- Live plots and reviewed preparation receive shared units. Frozen-row-only
  labels remain unknown; existing v2 packages retain their original bytes.
- Reviewed publication/package/Panel tests: **162 passed**. The actual browser
  exposed an additional prefixed height-SE unit omission; its two-case regression
  failed first, then both affected Panel modules passed **45 tests**.
- Lead inspected five-SPOT and narrow three-component rendered examples with
  complete legends, units and caveats. Receipts: `B2/report.md`, `B2/green.log`,
  `B2/se-unit-green.log`, and `B2/*-85mm.png` / `B2/*-180mm.png`.

## F09/F10 - local overlap recovery and readable comparison evidence

- Overlap errors distinguish new proposed regions from existing regions without
  changing closed-interval rejection. Local feedback names an available explicit
  grouping/merge action; unrelated regions remain intact.
- Candidate membership wraps and full identity/warnings stay in accessible
  details. Model tables protect identity/status and summarize warning categories,
  retaining full explanations and original codes. Existing palette/fonts remain.
- Three affected modules: **196 passed**, two existing warnings. New fixture
  defects were corrected without dropping substantive assertions.
- Receipts: `B3/report.md`, `B3/final.log`, and the real local-recovery capture
  `31-final-overlap.html`. The required patch tool normalized the previously
  CRLF `explorer_redesign.py`; AST review isolates its semantic changes to
  the warning-catalog import and HTML table renderer.
- Independent B audit passed; the lead replayed its 21-test selection successfully
  (`B-check.md`, `B-lead-audit-replay.log`).

## Status

- `software_status`: F01/F02/F03/F05/F08/F11 scoped checks pass. Lead totals:
  247 tests plus 28 scoped reviewed-workflow tests, all passed. F04/native-unit
  checks also pass with the two separately reproduced existing gallery failures.
  Final B rendering and integration remain pending.
- `scientific_status`: unchanged and not scientifically validated.
- `native_gui_status`: live Panel verification in progress; not accepted yet.
