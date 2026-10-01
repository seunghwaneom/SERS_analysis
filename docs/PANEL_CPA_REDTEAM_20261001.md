# Panel red-team review: 20260826 Ag/CPA

Review date: 2026-10-01. **Verdict: analysis runs, but the default automatic-range workflow cannot reach reviewed publication. Preparing review evidence also removes the completed result from active workflow access.**

This is a review, not a repair or scientific validation. The lead operated the real Panel page through omowright and the real Chrome window through computer-use. Independent contract, visual and numerical reviewers inspected the captured evidence.

## Scope and evidence

- Source: `D:/Google/KAIST/_CCM/SERS/NIR/20260826/Ag/CPA`.
- Runtime baseline: main `c90a3d7`, including the pre-existing uncommitted 2c changes. This was not a clean-main test. No product or test files were edited.
- Intake: 35 ASC files, five SPOT folders A-E, seven applied potentials from -0.6 to 0 V, zero exclusions, zero OCV/unknown-potential records.
- Launch: `./.venv-panel/Scripts/python.exe "SERS data analysis panel.py" --no-show --port 5081`; real page `http://127.0.0.1:5081/`.
- [Evidence directory](../.omc/state/panel-cpa-redteam-20261001/): screenshots, accessibility snapshots, action logs, three independent verification reports, numeric transcription and preservation/cleanup receipts. These are local evidence artifacts, not a published validation archive.
- `E/` below means `.omc/state/panel-cpa-redteam-20261001/`. Exact browser refs/actions are in `E/actions-final.json`; refs are session-specific, so replay by the accompanying visible control names and fresh snapshots.

## Prioritized findings

### F01 - P1: automatic-range provenance blocks review and removes the completed A result

**Reproduce:** load CPA with automatic range enabled; apply its cohort; discover candidates; create R1/R2 as described below; assess/accept models; run final analysis; click `결과 검토 근거 준비 (재피팅 없음)` once.

**Observed:** final analysis reports 35 spectra / 70 fits. Review preparation raises `ValueError: preprocessing has unsupported source variant: search_range_review.` Result selectors and tables then empty; step 5 returns to waiting and reviewed approval/save remain disabled. Cohort, candidates, regions and model choices survive. A second final run restores results; it does not repair review or prove recovery without refitting.

**Cause:** `sers_core/session_workflow.py:3664` emits the automatic-range receipt introduced by `381b311`; `sers_core/reporting.py:1907` excludes it from the closed preprocessing contract and `:2431-2433` rejects it. `_current_a_references` treats this construction error as stale evidence (`session_workflow.py:1819-1826`); the failed worker's invalidation reaches `poll` and `_without_a_evidence`, setting the published result to None (`:1458-1474`, `:4431-4439`). These implicated files match HEAD.

**Impact / proposed repair:** the default path cannot produce reviewed output and a non-refitting review action loses access to unsaved analysis. Extend the versioned receipt contract with strict validation and correct scientific/evidence identity treatment; separate reference-construction failure from proven source staleness. Retain inspection results while revoking publication authority. Do not merely strip the receipt or weaken unknown-field validation.

Evidence: [completed result](../.omc/state/panel-cpa-redteam-20261001/16-final-snapshot.txt), [error screenshot](../.omc/state/panel-cpa-redteam-20261001/19-review-blocker.png), `E/19-review-blocker-snapshot.txt`, `E/verify-contract.md`.

### F02 - P1: Reset discards real unsaved analysis without its own confirmation

**Reproduce:** with the restored 35/70 result unsaved, click source Apply once. It correctly warns and retains the result. Click header `Reset` once, without confirming the source action.

**Observed:** all intake, regions, decisions and results disappear immediately; no Reset-specific confirmation appears. The preceding source warning cannot authorize a different action.

**Cause / repair:** `sers_panel/app.py:104-106` calls `workflow.reset()` directly, bypassing `SessionState.confirm_discard` (`sers_panel/state.py:153-178`). Route Reset through a distinct action/result-bound confirmation. Preserve the intentional low-level reset primitive.

Evidence: [guard before Reset](../.omc/state/panel-cpa-redteam-20261001/25-upstream-discard-guard.png), [after one Reset](../.omc/state/panel-cpa-redteam-20261001/26-reset-loss.png), matching snapshots and action log. This is unsaved session loss, not deletion of source files or saved packages.

### F03 - P2: the stage-4 table falsely reports available center/height uncertainty as unavailable

**Reproduce:** compare the same R2/SPOTA1/-0.6 V component in stages 4 and 5 after final analysis.

**Observed:** stage 4 says center and height uncertainty are unavailable; stage 5 shows `component_0.center_cm1: 0.0818` and `component_0.height: 184`. All 140 stage-4 center-SE cells say unavailable, while stage 5 carries 119 prefixed center-SE values, including all 35 R2 rows. The R2 plot also displays available local SE.

**Cause / repair:** `sers_core/staged_result_projection.py:66-74` retains component-prefixed parameter names, but `sers_panel/sections/results.py:509-532` looks up bare `center_cm1`/`height`. Normalize component-specific keys at the presentation boundary, without manufacturing missing covariance or FWHM uncertainty.

Evidence: `E/uncertainty-display-check.json`, `E/verify-numerical.md`, original final snapshot, [R2 plot](../.omc/state/panel-cpa-redteam-20261001/18-r2-rendered-plot.png). This is a display-key defect, not proof that every fit has trustworthy uncertainty.

### F04 - P2: the default corrected mean falsely says no measurement metadata are unconfirmed

**Reproduce:** compare intake measurement metadata with the automatically prepared baseline-corrected mean.

**Observed:** intake explicitly marks metal/reference metadata unconfirmed, while the same sources' mean says `미확인 측정 메타데이터: 없음`.

**Cause / repair:** the background summary omits `unverified_metadata` (`sers_core/discovery_background.py:345-355`); the projection defaults missing metadata to an empty value, and `sers_panel/sections/summary.py:368-371` renders it as none. Carry the admitted unresolved metadata through this producer and distinguish unknown from verified-empty. Do not infer or certify the reference electrode.

Evidence: `E/02-cohort-background-snapshot.txt`, [mean metadata](../.omc/state/panel-cpa-redteam-20261001/21-recovered-after-refused-submit.png), `E/scientific-audit.md`.

### F05 - P2: a benign display refresh overwrites unsent manual range edits

**Reproduce:** after automatic coverage is applied, type 1652.5835 / 2691.4841, blur the inputs and leave the now-unchecked automatic box off. Do not apply. Select only SPOTA1 and build its descriptive mean.

**Observed:** the inputs revert to 1651.5835 / 2692.4841 while automatic remains off. The existing A result still has 35 spectra / 70 fits: this is lost editor intent, not an undisclosed fit-range change.

**Cause / repair:** `_sync_auto_range` uses the old submitted automatic flag and `form.adopt` overwrites widgets on refresh (`sers_panel/sections/source.py:583-605`, `sers_panel/state.py:312-322`). Synchronize a newly applied automatic range only while the live draft still requests automatic mode; preserve manual dirty values.

Evidence: [edited values](../.omc/state/panel-cpa-redteam-20261001/23-pending-manual-range.png), [overwritten values](../.omc/state/panel-cpa-redteam-20261001/24b-range-draft-lost.png), `E/24-single-spot-and-draft-snapshot.txt`.

### F06 - P2: the potential figure cannot identify its five SPOT trajectories

**Reproduce:** stage 5, select `region-2` and the center/height figure.

**Observed:** five differently colored tracks appear, but the only legend is `component 1`; there is no SPOT-to-color mapping. The height axis also omits units. The source table can identify records, but the figure alone cannot identify a trajectory.

**Cause / repair:** `sers_core/reviewed_a_publication.py:557-619` labels component scatter but draws each track without a label. Provide a stable SPOT key and consistent marker/line semantics, plus provenance-derived units. Preserve the existing conditional-SE and descriptive-response disclaimer.

Evidence: [actual rendered figure](../.omc/state/panel-cpa-redteam-20261001/22-r2-potential-rendered.png), `E/22-r2-potential-screen.png`.

### F07 - P2: intensity units disagree across views of the same analysis

**Observed:** the background preview says a.u.; the mean and result tables say units unknown; fit-quality intensity/residual axes say counts; the potential height axis has no unit. No numerical rescaling corruption was demonstrated.

**Cause / repair:** `sers_core/preview_views.py:74` hard-codes a.u.; `sers_core/plotting.py:147-164` interprets normalization=none as counts; tables consult record metadata. Use one provenance-aware unit projection. The ASC header's Counts evidence should be propagated deliberately, not inferred merely from normalization or silently promoted by a plot.

Evidence: `E/03-background-detail.png`, `E/04-spot-mean.png`, `E/17b-r1-rendered-plot.png`, `E/18-r2-rendered-plot.png`, `E/22-r2-potential-screen.png`.

### F08 - P2: a refused competing submit masks active and completed work

**Reproduce:** while final analysis says `prepare: 35/35`, choose Endpoint and click load.

**Observed:** the load is correctly refused with `Wait for the current operation or cancel it first.` The Endpoint draft remains selected, the original arPLS worker completes, and the top status remains the refusal until a later successful display action. No Endpoint fit ran.

**Cause / repair:** notice takes precedence over workflow progress (`sers_panel/app.py:114-120`) and persists across poll refreshes (`sers_panel/state.py:54-74,187-214`). Keep action refusal separate from running/completed job state, and keep accepted versus rejected form snapshots explicit.

Evidence: `E/20-busy-submit-snapshot.txt`, `E/20-busy-submit.png`, `E/21-recovered-after-refused-submit-snapshot.txt`, `E/23-pending-manual-range.png`, `E/24b-range-draft-lost.png`. Do not describe this as a numerically mixed-baseline result.

### F09 - P2: overlap refusal recommends an unavailable recovery action

**Reproduce:** with no regions, select the first three overlapping candidates separately and assign regions, leaving the long merge-selected-candidates checkbox unchecked.

**Observed:** the guard correctly refuses, but the error says an existing region overlaps and recommends `한 영역으로 묶기`, whose button is disabled. The error is at the distant page top, not the action area. The working recovery is the separate longer grouping checkbox, followed by assignment.

**Cause / repair:** generic conflict wording (`sers_core/config.py:69-73`) does not distinguish proposed-proposed overlap; the short merge button requires a retained proposal (`sers_panel/state.py:76-87`, `sers_panel/sections/candidates.py:275-285`). Name the available action and show local refusal feedback. Keep overlap rejection intact.

Evidence: `E/06-overlap-refusal.png`, `E/06b-overlap-error-top.png`, `E/08-two-regions.png`.

### F10 - P3: warning-heavy comparison tables impede review at desktop width

**Observed:** repeated long warning paragraphs produce very tall model rows and squeeze status/details into nearly single-character vertical lines. Candidate membership text is also clipped. Complete warnings and a readable region summary remain available; this is a reviewability issue, not missing numerical results.

**Repair:** protect identity/status column widths; show concise warning categories/counts with accessible expandable detail rather than repeating full paragraphs in every cell. Source: `sers_core/explorer_redesign.py:1098-1136`; candidate labels: `sers_panel/sections/candidates.py:218-221`.

Evidence: `E/15a-assessment-r1.png`, `E/15b-assessment-r2.png`, `E/08-two-regions.png`.

### F11 - P3: stage 5 calls 140 component rows applied-potential records

**Observed:** 35 source spectra produce 70 regional fits and 140 components, but stage 5 labels `len(rows)` as 140 applied-potential records (`sers_panel/sections/potential.py:1686-1691`). Both result tables project the same fits; neither creates extra measurements.

**Repair:** label component-row count and source-record count separately. Evidence: `E/16-final-snapshot.txt`, `E/verify-numerical.md`. Do not interpret this count as independent replication.

## What the actual CPA run shows

Default arPLS discovery used the selected cohort's full 1651.5835-2692.4841 cm^-1 coverage. It reported 17 nonconverged background corrections, explicitly retained in the descriptive mean. These are **not 17 spectral-fit failures**; regional fitting has its own contextual baseline estimation.

| Candidate center (cm^-1) | Supporting records |
|---:|---:|
| 1991.226 | 10 / 35 |
| 2003.703 | 29 / 35 |
| 2026.606 | 13 / 35 |
| 2225.592 | 35 / 35 |

The first three were deliberately grouped into diagnostic R1 (1933.65-2087.58); the fourth formed R2 (2205.59-2245.59). R1 selected three-component asymmetric pseudo-Voigt (assessment reduced chi-square 4.19); R2 selected one-component asymmetric pseudo-Voigt (0.739). These are within-domain AICc minima, not cross-region comparisons or validated chemical assignments.

R1 has width/separation, covariance, multi-start, tracking and residual warnings. Its SPOT B example has unavailable center SE despite a close total fit. R2 has structured residuals and residual-quality warnings even though its final per-record warning cells are empty. Reduced chi-square below one does not validate noise calibration. The final failed-fit ledger was empty, but that does not mean universal convergence or valid inference.

### R2 descriptive endpoint comparison

Values below are rounded, browser-displayed fits, not exact exported CSV. Center change is simple 0 V minus -0.6 V subtraction; height change is a ratio of the displayed heights.

| SPOT | Center at -0.6 V | Center at 0 V | Change (cm^-1) | Height change |
|---|---:|---:|---:|---:|
| A | 2224.59 | 2227.04 | +2.45 | -5.7% |
| B | 2224.47 | 2226.55 | +2.08 | -26.2% |
| C | 2224.81 | 2225.35 | +0.54 | -48.0% |
| D | 2222.84 | 2225.91 | +3.07 | -17.9% |
| E | 2222.01 | 2224.76 | +2.75 | +15.8% |

All five have an upward endpoint displacement, but their magnitudes and intensity responses differ. SPOT C is not monotonic across all seven potentials. Shared FWHM reflects the model's shared-shape assumption, not independently demonstrated physical invariance.

**Do not call these calibrated Stark slopes, significant shifts, coverage changes or mechanisms.** Reference electrode, axis/potential calibration, independent electrode replication and reversibility remain unestablished. Error bars are conditional local model SE, not calibrated confidence; missing uncertainty is not zero. No new slope estimator, uncertainty method, threshold tuning or holdout access was used.

The lead inspected all 35 ASC trailers: dates are 2026-08-27 despite the 20260826 directory; Data Type is Counts; exposure is 2.00004 s with 15 accumulations; input-side slit is 500 um; spectrometer wavelength is 735.755 nm. Filename 100um is an ambiguous hint, not automatically the slit; spectrometer wavelength is not excitation wavelength. Fifteen accumulations do not turn 35 saved spectra into 525 independent observations.

Evidence: `E/analysis-summary.json`, `E/ui-component-rows.json`, `E/source-header-receipt.json`, `E/verify-numerical.md`. The transcription intentionally retains the captured display precision; omitted empty warning cells mean it is not a rectangular uncertainty export.

## Safeguards observed working

- Empty and loaded-but-unselected states disable downstream analysis.
- Automatic range stays unapplied until cohort selection; this homogeneous cohort applies its full range without silent narrowing.
- Overlapping regions are rejected. Assigned candidate checkboxes remain visually checkable, but assignment/addition actions stay disabled and no duplicate was generated.
- Source re-application requires a second matching action for unsaved results; the first click preserves them.
- Selecting only SPOTA1 changes the descriptive mean to 7/35 contributors, n=1 and SD unavailable, while A remains 35 spectra / 70 fits.
- Applied 0 V remains distinct from OCV; no OCV or reference electrode was invented in the observed intake.

## Verification, limitations and delivery status

- **software_status:** REVIEW_COMPLETE / PRODUCT_REVIEWED_EXPORT_BLOCKED. Fresh real-surface reproduction plus **95 passed, 22 warnings, 29.27 s, exit 0** for `tests/test_panel_app.py`, `tests/test_panel_staged.py`, `tests/test_panel_workspaces.py`. Warnings are pybaselines ParameterWarnings, not suppressed. The passing tests did not cover automatic-range provenance through reviewed reference construction.
- **scientific_status:** DESCRIPTIVE_ONLY / NOT_VALIDATED. Actual CPA fits and residuals were inspected; no mechanism, calibrated confidence or product-wide scientific acceptance is claimed.
- **native_gui_status:** REAL_PANEL_BROWSER_AND_NATIVE_SCROLL_EXERCISED. Computer-use scrolling changed the real Chrome page from scrollY 4850 to 6296. Native Ctrl+Home did not move the page; no native keyboard-success or Tk acceptance claim. Browser viewports were 1440x1000 and 390x844. Mobile horizontal clipping is an existing unsupported-width limitation (desktop minimum 1160), not a new regression.
- Production source/tests were unchanged. The QA-only observer script has clean LSP diagnostics and `node --check` exit 0. No production build was required for this prose review; the real Python server and UI ran. Python symbol/reference LSP requests returned `Unknown request`, so source traces used direct reads.
- Whole-tree `git diff --check` reports pre-existing trailing whitespace in the user's unchanged `.gitignore` rewrite. That file is outside this review and was neither repaired nor staged.
- Every source file's before/after SHA-256 matched; the pre-existing dirty diff was byte-identical. Both task ports (5081/9381) refused connections after teardown; owned Chrome/profile and computer session were closed. User Chrome windows were preserved. See `E/preservation-receipt.json`, `E/cleanup-receipt.json`.
- **Not verified:** successful reviewed package export or destination-approval invalidation, blocked by F01; optional joint execution; true unlike-acquisition-window refusal, absent from this permitted homogeneous corpus; full screen-reader/keyboard conformance; current full suite. The prior 36 main-branch test failures are historical handoff evidence, not rerun or fixed here.
- Two outer mean-download-button activations produced no ZIP receipt. The nested link was not exercised; this is an unverified download path, not a confirmed product defect. No ordinary/report export was substituted for reviewed publication.
- Evidence corrections: `08-two-regions-snapshot.txt` lagged its PNG by one UI update; later final snapshots prove both regions. `13-mobile-top.png` actually shows stage 6; `14-mobile-intake.png` is the actual top capture. Partial plot screenshots do not prove product clipping; complete rendered plot artifacts supplement them.
- Two phase DAGs supplied investigation and evidence verification. No `ulw-plan` reviewer gate was activated; the lead self-reviewed the final claims against raw artifacts. Product findings remain open, not silently repaired.

## Recommended repair order - proposal only

1. Repair F01's producer/reader contract and non-destructive reference-error handling together; retain strict stale-source invalidation. Exercise default automatic-range and confirmed-narrowing paths all the way to reviewed save.
2. Add Reset-specific unsaved confirmation (F02) and correct the uncertainty projection (F03).
3. Preserve manual drafts and separate refusal/job state (F05/F08); restore unresolved metadata and consistent unit provenance (F04/F07).
4. Improve SPOT identification, overlap recovery and table reviewability (F06/F09-F11).

No implementation is included or authorized by this review. The immediate scientific deliverable is the bounded descriptive CPA result above; publication readiness remains blocked.
