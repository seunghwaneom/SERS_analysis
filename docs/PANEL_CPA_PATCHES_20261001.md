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
- Real CPA reviewed-save acceptance passed twice, including the final patched
  code. The final v2 package validates through the source-free public reader.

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

## Real CPA acceptance

The final browser run used the same 35 spectra, automatic range
1651.5835-2692.4841 cm-1, four candidates and two regions. R1 retained the
three-component asymmetric pseudo-Voigt model; R2 retained one component.
The result contains 70 regional fits and 140 component rows.

| Finding | Observed acceptance | Evidence under the evidence root |
| --- | --- | --- |
| F01 | Result review, figure preparation, approval and fresh package save succeed without losing A. Destination changes revoke save approval. | `19-destination-change-revokes-save.txt`, `40-final-package-saved.html`, `final-package-validation.json` |
| F02 | First Reset preserves the unsaved result and prepared figure, requesting confirmation. Action/result-bound second confirmation is covered by regression tests. | `16-reset-visible.html`, `A2/report.md` |
| F03 | 119 available center-SE cells and 21 unavailable cells remain distinct. R2/SPOTA1/-0.6 V agrees across views: center SE 0.0818 cm-1, height SE 184 with unknown units. | `21-counts-and-uncertainty.json`, `37-final-height-SE-units.json` |
| F04 | Corrected means retain unresolved metal, reference electrode and other missing metadata. | `30-final-background-snapshot.txt` |
| F05 | Unsent 1652.5835/2691.4841 bounds survive the SPOTA1 mean refresh with automatic range unchecked. | `17-input-values-after-mean.json`, `17-manual-draft-after-mean.html` |
| F06 | All five SPOT trajectories have matching names, colors and markers in the live and saved R2 figure. | `37-final-R2-rendered.html`, `reviewed-A-final/figure.png` |
| F07 | Background, mean, fit, residual, potential, table and height-SE labels consistently retain unknown native units. | `37-final-height-SE-units.json`, `38-unit-view-0.html`, `38-unit-view-1.html`, `38-unit-view-2.html` |
| F08 | A competing Endpoint submission is refused while the accepted arPLS job remains visibly active and completes. Applied and pending settings stay separate. | `09-applied-versus-pending.json`, `09-refused-while-running.html` |
| F09 | Initial overlapping proposals are refused with an available grouping instruction; explicit grouping recovers R1 and candidate 4 adds R2. | `31-final-overlap-feedback.json`, `31-final-overlap.html` |
| F10 | Model identity/status, all 12 warning explanations/codes and candidate membership are readable at 1440 and 1160 px. | `32-model-table-1440.html`, `33-model-details-1160.html`, `34-candidate-membership-1160.html` |
| F11 | The visible summary distinguishes 35 source records from 140 component rows; there are 70 regional fits. | `21-counts-and-uncertainty.json`, `36-final-B-results.txt` |

`reviewed-A-final/manifest.json` binds the PDF, 600 dpi PNG, exact plotted CSV
and Korean summary CSV. The public `load_reviewed_a_package` reader returned
`ReviewedAPackageView`, exit 0, without source loading or refitting. All 70
plotted rows match the Phase A package exactly by series, record and component;
only row order differs. The saved 180 mm figure was also visually inspected.

The 390 px inspection retains the existing 1160 px desktop minimum and
horizontal clipping (`35-mobile-boundary-390.html`); mobile support is not
claimed. A blank early capture, `16-reset-preserved.html`, is explicitly
rejected evidence; `16-reset-visible.html` is the accepted replacement.
Minimized-window input and capture issues were resolved by restoring only
the task-owned Chrome window before interaction.

## Preservation and cleanup

- All 35 source SHA-256 values are unchanged (`source-preservation-final.json`).
- Inverting only this patch's shared-file hunks in memory reproduces the exact
  prior dirty text. Untouched dirty paths retain the exact original git diff
  (`preservation-after-commits.json`). No inherited 2c hunk was committed.
- Owned Panel port 5082 and Chrome CDP port 9382 are closed; the owned browser
  profile and temporary staging archive are removed. User Chrome PID 4380
  remains alive, and the desktop connection is closed (`cleanup-final.json`).
- Graphify was updated. Its existing parser produced zero nodes for
  `pyproject.toml`; this does not establish a product defect.

## Commit ledger

Branch: `fix/panel-cpa-redteam-20261001`. Local commits only; no push.

| Commit | Scope |
| --- | --- |
| `6ab24d7` | F01 automatic range references and non-destructive construction failures |
| `669a6ef` | F02/F05/F08 discard guard, manual drafts and truthful applied state |
| `3d00dcf` | F03/F11 uncertainty projection and distinct record counts |
| `817949d` | F04/F07 unresolved metadata and native intensity units |
| `9842f1f` | F06/F07 SPOT trajectories and reviewed/potential units |
| `5bbe42e` | F09/F10 overlap recovery and readable warning evidence |

## Status and remaining limits

- `software_status`: **PASS for F01-F11**, supported by the scoped runs above,
  clean changed-file diagnostics/Ruff/compilation, independent A/B audits and
  the final real package reader. `software-verification.json` records the
  overlapping test scopes; their counts must not be summed as unique tests.
  Two gallery failures were reproduced against HEAD and remain untouched:
  `test_registry_is_lazy_and_retains_every_gallery_key` and
  `test_export_filesystem_callbacks_do_not_hold_matplotlib_lock`.
- `scientific_status`: **DESCRIPTIVE_ONLY / NOT_VALIDATED**. No new estimator,
  uncertainty method, calibration, threshold, source, holdout access or
  mechanism claim. The final package is reproducible software evidence, not
  scientific or publication acceptance. ASC Data Type promotion to
  `intensity_units` remains a separate open decision.
- `native_gui_status`: **PASS for the real Panel browser workflow**, through
  final reviewed save (`40-final-package-saved.html`). Native Tk was not tested.
  Full accessibility/keyboard conformance and the optional joint-fit workflow
  were not rerun; they are outside these eleven repairs.
- The historical full-suite failures and pre-existing `.gitignore` whitespace
  remain outside scope. No unchanged broad suite was rerun.
