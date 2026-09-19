# CPA local workflow evaluation and improvement plan

## Scope and decision

Evaluate `SERS data analysis local.py` against `D:/Google/KAIST/_CCM/SERS/NIR/20260826/Ag/CPA`. This is an implementation proposal, not authorization to change the application.

Prioritize explicit analysis scope, visible fallback cost, direct confirmed-peak-to-CC navigation, and a persistent action bar. Do not start with GPU acceleration or reduce scientific safeguards to improve a timing headline.

**Conditional-approval revision, 2026-09-13:** retain the P0 -> P1 -> P2 priority and the raw-spectrum CC branch. This revision strengthens the implementation handoff; it does not authorize application changes or approve the scientific validity or identifiability of S-free/E-ratio/F-dark.

The original evaluation reported no product-source or raw-data changes and stored its execution evidence under `.gjc/evidence/cpa-workflow-20260913/`. This revision changes the proposal and session handoff only. Its review receipts are under `.omo/cc-proposal-revision-20260913-01a09a7f/`; original evidence remains immutable.

## Historical evaluation evidence and revision limits

The observations below belong to the original evaluation, not a new benchmark. This revision read the stored `measurements.json` and confirmed-plan metadata and checked timing arithmetic. It did not rerun tests, fitting or Tk, reinspect the screenshots/profile, or audit the current modified source tree. Source-behavior descriptions are the original evaluation's findings; an implementation must pin and characterize its actual starting checkout before changing behavior. The conditional review supplied by the user assessed the document's logic and displayed arithmetic, without those execution artifacts.

- Runtime: `C:/Python314/python.exe`, Windows, installed NumPy/SciPy, actual Tk application loaded through the local entry module.
- Native execution used real widgets, the Tk event loop, controller actions, and background workers. This was programmatic interaction, not physical mouse/keyboard acceptance.
- Initial test harness pumping `root.update()` failed with `main thread is not in main loop`; rerunning through `root.mainloop()` succeeded. This is excluded from performance results and is not classified as a normal application defect.
- CPA intake admitted 35 original ASC spectra: five spots A–E, seven applied voltages per spot, -0.6 through 0 V. The data tree also contains SIF files and prior outputs; these are not additional admitted spectra.
- Root discovery found candidates at 1991.23, 2003.70, 2026.61 and 2225.59 cm^-1, with support 29%, 83%, 37%, and 100%. These are candidate proposals, not validated molecular assignments.
- For a repeatable workflow stress exercise, all four candidates were confirmed as separate regions. This is not a recommendation to accept all four scientifically. Region merging and analyst curation may change workload and outcomes.
- CC setup selected original spot A, the first three candidates as fitted CC components, the first/third as the comparison pair, and the last as optional CN. This tests wiring, not the correctness of that pair selection.
- Automatic CC noise estimation returned 489.845 counts for that selection. Instrument Gaussian sigma was absent. The UI correctly blocked CC optimization. No calibration was invented; no CC model ranking, runtime, export, or mechanism conclusion is claimed.
- Single-spot discovery found three candidates, not the root's four. Its timing is a different-scope pilot, not a controlled fivefold speedup claim.
- Timings are individual runs, with warm caches, display activity and host load not controlled. No confidence interval or causal claim that `fast` is slower is warranted.

Evidence files:

- `measurements.json`: timings, task-switch preservation, calibration blocker and action coordinates.
- `confirmed-plan.json`: exact root candidate/region selection and preprocessing provenance.
- `assessment.prof`, `assessment-profile.txt`: instrumented worker profile; profiler overhead is not normal wall time.
- `03-owned-discovery.png`: 1160x900 discovery surface.
- `04-cc-setup.png`: CC handoff and calibration blocker.
- `07-assessed-settled.png`: assessed workbench.
- `09-single-spot-cc-820.png`: foregrounded, settled compact CC layout.

### Measured timings

| Exercise | Wall time | Interpretation |
|---|---:|---|
| CPA root discovery | 7.38 s | First successful native discovery, 35 records / 4 candidates |
| Root assessment, accurate final effort | 55.24 s | Unprofiled; includes automatic independent fallback |
| Same confirmed root plan, fast final effort | 70.80 s | Unprofiled; unchanged assessment/fallback budgets; not evidence of an intrinsic slowdown |
| Root independent finalization | 1.38 s | Finalizes prepared fallback results; does not resolve the global plan |
| SPOTA1 discovery | 0.63 s | Warm single-spot pilot, 7 records / 3 candidates |
| SPOTA1 assessment | 10.72 s | Includes independent fallback |

Internal root accurate timing: preprocessing 0.85 s, candidate assessment 15.10 s, independent fitting 37.51 s, pipeline total 54.01 s. Independent fallback consumes approximately 69% of pipeline time. Root fast timing: preprocessing 1.04 s, assessment 18.84 s, independent fitting 48.97 s, total 69.51 s.

The three named timers do not fully partition pipeline time. Arithmetic on the **displayed, rounded values** gives:

| Final effort | Named-stage subtotal | Pipeline total | Other/unattributed pipeline time | Fallback / pipeline |
|---|---:|---:|---:|---:|
| Accurate | 53.46 s | 54.01 s | 0.55 s | 69.45% |
| Fast | 68.85 s | 69.51 s | 0.66 s | 70.45% |

Using the unrounded stored timers instead gives residuals of 0.537786 s and 0.657105 s, respectively; the accurate residual rounds to 0.54 s on that basis. This rounding difference is not an execution discrepancy. The remainder's cause is unmeasured: do not label it optimizer, UI or I/O time without instrumentation. End-to-end action wall time and pipeline time have different boundaries; neither their difference nor overlapping profiler cumulative times should be added to these stages. Future timers must document start/end boundaries, overlap and the residual explicitly.

The profiled root assessment took 81.18 s wall time. Its worker profile recorded 4,396 `least_squares` calls; 50.07 s in `_attach_voltage_independent_fallback`, including 210 `_fit_model` calls. Cumulative timings overlap and must not be added. Analytic Jacobians already exist in the independent fitter; recommending their introduction would duplicate current work.

Root assessment returned `no_eligible_model` for the three lower-frequency regions and `ambiguous` for the CN region. Only `candidate-2` produced independent fallback results for 35 records. Finalization reported `Final voltage-independent analysis complete ... global plan unresolved`. A successful finalization is not a complete four-region scientific result.

### Focused software verification

Command:

```text
python -m pytest tests/test_local_ui_fit_controls.py tests/test_local_fit_acceleration.py tests/test_cc_auto_calibration_workflow.py tests/test_selected_cc_refit_workflow.py -q
```

Originally reported: **34 passed in 33.70 s**. The stored proposal/handoff reports this result; this revision did not rerun the command or verify its original test log. It is historical focused-contract evidence, not a current-checkout, full-suite or end-to-end CC acceptance claim.

## Findings and root causes

### F1 — The apparent fitting speed control does not govern the expensive work

`SersGuiApp` labels the selector accurately as **Final-fit effort**, but its proximity to assessment encourages a broader interpretation. `AnalysisController.apply_fitting_effort` changes final starts/refinement and invalidates assessment. It does not change assessment starts/max evaluations. `_attach_voltage_independent_fallback` constructs its own `CPABandSettings(bounds_cm1=...)`; independent starts, sensitivity checks and optimization rounds are separate defaults.

Consequently, switching accurate to fast can require another expensive assessment without reducing the dominant fallback work. The measured root runs exercise this mismatch. Preserve existing budgets until a separate numerical validation approves alternatives.

Source: `sers_local_gui/app.py` (`apply_fitting_effort`, `_refresh_fitting_summary`, `_config`); `sers_core/pipeline.py` (`_attach_voltage_independent_fallback`); `sers_core/cpa_band.py` (`CPABandSettings`, `_fit_model`, `_compare_band`).

### F2 — Assess silently includes an expensive second analysis path

`run_analysis_on_records` invokes `_attach_voltage_independent_fallback` after global assessment, including `assessment_only=True`. In this dataset the fallback takes more than twice the global assessment time. The user asks to assess global models but pays for independent model/sensitivity fits before receiving the completed result.

The final action then takes only about 1.4 s because the costly computation already happened. Stage labels should explain this rather than imply that Final is the fitting step.

### F3 — Root peak analysis and CC have different scopes

The root peak path loads the full source through `_run_plan`; the CC path explicitly selects exactly one original spot. A successful transition therefore goes from 35 source spectra to seven raw spectra. Changing pending spot selection is not a general peak-analysis source filter.

The actual task switch preserved the peak result object. This is working behavior to retain. Do not rebuild the app around a false premise that switching tasks already destroys results.

Candidate identity also depends on source scope: SPOTA1 lacked the root's 1991 cm^-1 candidate. Reusing root candidates for one spot needs visible support/provenance, not silent assumptions.

### F4 — CC is a branch after confirmation, not after ordinary Final

The current CC path accepts confirmed candidates before peak-model assessment/final fitting. `run_cc_comparison` rereads explicitly selected original raw paths; processed curves and peak summaries are not CC inputs.

The useful handoff is source identity, confirmed candidate identity, bounds, selected components and pair roles. Feeding ordinary peak fit summaries into CC to avoid a fit would change the statistical task and is not proposed.

### F5 — Calibration is a valid blocker, but discovered late

The current app supports blank/auto noise and optional CN, while requiring calibrated instrument sigma. `docs/CC_WORKFLOW_UI.md` still describes exactly three required peaks and two caller-declared calibrations. This is a real documentation/runtime mismatch.

Expose calibration readiness before users spend time on unrelated global assessment. Provide units, sigma versus FWHM guidance, and provenance for a supplied calibration. Never equate estimated noise with calibrated instrument resolution. The current block must remain.

### F6 — Compact mode pushes essential actions below the viewport

At an actual 820x900 foreground window, `Run CC comparison`, `Export CC report` and `Cancel operation` had top y=919 relative to the client window and height=30. They existed but were below the visible viewport. The stable screenshot shows setup filling the available height.

At 1160x900, discovery also allocates substantial space to headers/setup/actions while the candidate plot is very short. Rework allocation of space before cosmetic styling. A transient unpainted capture was discarded and is not treated as a rendering defect.

### F7 — Input refresh performs numerical work on the UI thread

`_refresh_cc_inputs` recomputes automatic noise while refreshing input readiness. Five measured calls took 23–50 ms each for the seven-record selection. This is not proof of a severe freeze on this dataset, but it is avoidable work triggered by unrelated refreshes and a scaling risk.

Cache the noise estimate by raw content, selected windows and estimator version, and debounce text changes. Existing stale-generation protections must remain.

## Proposed workflow

```text
Choose folder
  -> Intake: 5 spots / 35 spectra / native range / admission issues
  -> Choose task and scope
       Peak review: explicit one spot or all-spots scope
       CC comparison: choose one original spot + check calibration
  -> Discover and review candidates in that scope
  -> Confirm region geometry and candidate identities
       Peak review -> Global assessment -> inspect rejection
                                      -> optional independent-fit job
                                      -> partial/final review and export
       CC comparison -> select fitted components + comparison pair
                     -> optional CN + calibration review
                     -> joint model fit -> scores/residuals/profile -> export
```

The default CC route must never require unrelated global assessment or ordinary Final. Keep optional peak review accessible without changing the raw CC input contract.

## Proposed UI

- **Pinned header:** dataset, task, scope (`Spot A / 7 spectra` versus `All 5 spots / 35 spectra`), current stage, data/calibration readiness.
- **Main workspace:** dominant spectrum/residual canvas; candidate selection directly linked to highlighted curves; compact setup drawer instead of nested, competing scroll areas.
- **CC selection:** separate `Components fitted together` from `Pair being compared`; retain P labels plus center, support in the selected spot, bounds and candidate IDs in details.
- **Cost card:** separate global assessment, independent fits/sensitivity, ordinary Final, and CC/profile budgets. Show which control affects which stage and what would be invalidated.
- **Result header:** separate job execution, each analysis path's verdict, and region/record coverage plus input validity; derive complete/partial/review-required labels from those facts, e.g. `Independent job finished; 1 of 4 regions has results; global plan unresolved`. Never promote fallback completion to an all-region green state.
- **Pinned footer:** one primary action, Cancel while busy, and export readiness. At narrow widths switch setup/results tabs rather than moving controls outside the viewport.
- **Progress:** stage + completed/total units + elapsed time. Derive a remaining-time range only after completed comparable units; CC profile points are separate work, not an unexplained pause after scores.

## Implementation sequence and acceptance criteria

### P0 — Clarify the task branch, scope and calibration without changing numerics

Touch existing controller/state/frame surfaces and update `docs/CC_WORKFLOW_UI.md` in the same implementation.

Acceptance:

1. From root CPA intake, display all five spots/35 records; selecting spot A for CC explicitly displays seven originals and the voltage range.
2. A confirmed-candidate CC route reaches calibration without invoking `assess_region_models` or independent fallback.
3. Missing instrument sigma blocks Run with one actionable inline explanation. Estimated noise retains its uncalibrated label.
4. Task switching preserves compatible peak and CC state; source/content/role changes still invalidate affected evidence.
5. The documentation reflects optional CN, multiple selected CC components and automatic noise.
6. Show support with its unit, scope and existing discovery predicate: for spectrum-based support, display `n/N spectra` plus the percentage, and disclose any records excluded from the denominator with reasons. If the existing estimator uses spots, label `n/N spots` instead. Do not infer exact counts from rounded percentages or introduce a new support cutoff. Test a candidate supported in only some admitted records and a scope with excluded records; displayed counts must trace to the same support decisions as discovery.
7. When root-confirmed candidates are imported into spot A, retain their source/candidate IDs, discovery-scope fingerprint, original bounds and confirmation provenance. Show spot-local support separately, or explicitly mark it unavailable/pending review. The historical root-four/spot-three case must retain the imported 1991 cm^-1 candidate's identity without silently deleting it or presenting it as locally discovered/validated. Any new spot-scoped discovery or explicit confirmation records that new scope; absence from local discovery alone must not be relabeled zero support. Preserve existing readiness rules without inventing a support threshold: any permitted exploratory use carries its pending/review-required status into results and export. Changing back must preserve compatible root review results.
8. The comparison pair contains exactly two distinct stable candidate/component IDs, both members of `Components fitted together`. Test reorder/relabel of P1/P2 and center-sorted display, removal of a paired component, duplicate pair IDs, and an ID outside the fitted set. Reordering changes presentation only; removal/invalid membership clears or blocks the affected role with an explanation, never silently assigns that role to the component now occupying the old row.

P0 evidence must include the support numerator/denominator and predicate, discovery/current scope identities, imported-candidate review state, pair IDs before/after reorder, and a task-switch preservation receipt. The historical candidate counts are a named regression case, not fixed acceptance constants for every dataset.

### P1 — Make cost and partial completion explicit; repair viewport behavior

Separate global assessment completion from an explicitly requested independent-fit operation. Preserve the existing numerical settings and result contracts; make partial state visible rather than publishing it as completed evidence. This is a deliberate workflow change requiring implementation tests, not merely a relabeling.

Acceptance:

1. Global assessment can finish and display rejection evidence without automatically launching independent optimization.
2. The user can request independent fitting for supported rejected regions and see its distinct budget/progress.
3. Unsupported rejected regions and unresolved CN remain visibly unresolved after independent finalization.
4. Final-only effort changes do not discard unrelated assessment evidence when the assessment scope hash proves it unchanged; tests must cover all actual numerical dependencies and retain invalidation for changed assessment inputs.
5. At 820x900 and 1160x900, primary action and Cancel stay inside the viewport with long real CPA paths/errors. Also exercise the advertised 390 px minimum before claiming full responsive acceptance.
6. **Establish fallback equivalence in P1, before P2 optimization.** For identical original record sets, confirmed plan, preprocessing, numerical settings and seeds, characterize the existing automatic path before separation and compare it with assessment followed by explicitly requested independent fitting. Both paths must schedule the same supported region/record targets and preserve all outcomes under the frozen comparison protocol below. P1 cannot pass on successful fit values alone.
7. Independent fitting that is not requested, running, finished with no usable result, failed, or cancelled remains distinguishable. A finished global assessment with rejection/ambiguity is a successfully ended job with an unresolved scientific verdict; an independent job ending does not resolve or overwrite that verdict.
8. Display region-by-region expected records, successes, failures, unsupported/not-attempted records, cancellation omissions and current-input validity. Keep every expected record in the denominator even when no fit is returned. Mixed, empty and all-failed outcomes must retain reasons and must not appear complete.
9. Permit export of **current, explicitly partial** results with the requested scope, job states, path verdicts, candidate/record IDs, full coverage counts, unresolved items, warnings and failure/skip reasons. A partial export must not claim complete analysis or global-plan resolution. Input-stale results cannot be exported as current; historical preservation requires an explicitly identified original input snapshot. Exporting must not invoke fitting.

#### P1 equivalence protocol and required cases

Before running the comparison, freeze a manifest of the authorized original record IDs/content digests, per-record potential values/units/reference metadata, confirmed plan/candidate IDs, native grids, preprocessing, model eligibility policy, numerical budgets, seed, sensitivity policy, implementation hashes and environment. Use a new evidence directory; neither original data, existing validation roots nor sealed holdouts may be changed or reopened.

Define an outcome ledger for **every region and expected admitted record**, including targets not fitted by the old path. Pin the old scheduling decisions and supported/unsupported classifications first. Compare discrete fields exactly: scheduled target IDs and stable order, selected models, global rejection/ambiguity, independent acceptance/review flags, warning identities and associated targets, failure/skip reasons, missing-value masks, uncertainty/covariance availability and coverage. The new path must neither opportunistically fit previously unsupported targets nor omit failed records. Independent evidence must not replace the preserved global assessment evidence.

Compare every numerical field emitted by the existing result contract, with its units and alignment: fitted parameters/centers, curves/residuals, objective statistics and existing uncertainty outputs where present. Freeze the per-field comparison rule and `atol`/`rtol` from applicable existing numerical contracts **before either comparison result is inspected**, including explicit nonfinite/missing-value handling. Preserve the existing comparison rule as well as its tolerances; do not silently substitute a looser rule. If a relevant rule/tolerance has no approved definition, record it as an unresolved pre-run decision and do not claim equivalence. Never relax bounds, change estimators or add an uncertainty method to make the comparison pass. Exclude only declared nondeterministic execution metadata such as elapsed time, job IDs and timestamps; retain scientific warnings/reasons.

Capture old/new ledgers, keyed numerical deltas and a mismatch report for: supported rejected regions with results; unsupported rejected regions; global ambiguity; a record-level fit failure amid successes; and zero usable independent results. The historical CPA case must still be expressible as one region with 35 independent results and an unresolved global plan. Use deterministic synthetic failure/unsupported cases where the approved baseline does not exercise an edge; do not expand the scientific corpus to obtain them. Also test cancellation with completed partial records, and task switching while retaining compatible results. Equivalence protects the existing algorithm's behavior; it does not newly validate its scientific assumptions.

#### P1 status and export contract

| Axis | Required facts | Acceptance example |
|---|---|---|
| Job execution, per path | `not_requested`, `running`, `finished`, `failed`, `cancelled`; error/cancel reason and input generation | Global assessment ending with all models rejected is `finished`; an exception is `failed` |
| Global path verdict, per region | Existing accepted/rejected/ambiguous/unresolved decisions and warnings | Independent success leaves `no_eligible_model` or `ambiguous` visible |
| Independent path outcome | Usable results present/absent, per-record outcome and flags | `not_requested` differs from `finished` with zero usable results |
| Coverage, per region and path | Expected record IDs/count; mutually exclusive success, failure, unsupported/not-attempted, and pending/cancelled counts with reasons | Counts partition the full expected set; cancelled pending work is never counted as success |
| Validity, per result | Original input fingerprint/generation and match to the current inputs | A completed result can still be stale; validity is independent of job termination |
| Export and summary | Requested scope, the axes above, and explicitly partial/review-required labels | A current partial export is allowed; it never means complete all-region analysis |

Exercise the example transitions independently: assessment `running -> finished/rejected`; independent `not_requested -> running -> finished/no_results`; a worker exception `running -> failed`; cancellation after some successes; and input change after completion. No single success boolean may collapse these cases. Define any headline `complete` relative to the requested path and its full coverage; always display unresolved global verdicts alongside it.

### P2 — Optimize measured repeated work, not model policy

Start with per-stage timers and dependency-aware reuse. Preserve the existing analytic Jacobians. Investigate independent-record process parallelism only after benchmarking overhead and native UI behavior.

Acceptance:

1. A result's provenance key includes the selected record ID/content-digest set and the mapping from **each record ID to its actual potential value, unit and reference metadata**, as well as preprocessing/profile, region bounds, model set, numerical budgets, seed, sensitivity policy and implementation version. Byte-identical spectra with changed record-to-potential assignments are changed inputs to voltage-dependent analysis; path alone is never a key.
2. A result-panel or task-only change invokes zero optimizers and zero noise recomputations for unchanged inputs.
3. An edited region recomputes only dependent evidence; calibration/pair edits invalidate the proper CC layers.
4. Any parallel independent fits preserve stable record ordering/seeds and cancellation; avoid Tk access from subprocesses and BLAS oversubscription.
5. Compare repeated matched runs against the frozen baseline plan; retain warnings, selected models, eligibility and fitted quantities under preregistered tolerances. Do not promise a speedup factor from this pilot.
6. Derive a stage's reuse key from its actual consumed inputs, not from every UI field or one blanket invalidation rule. Verify the dependency matrix below against the implementation before enabling reuse; reuse of an inner calculation never makes an old result envelope current automatically.
7. Test out-of-order noise completion and Run gating in auto-noise mode on a synthetic fixture with all other Run prerequisites satisfied. With controlled deferred workers, request distinct valid windows W1/g1, W2/g2 and W3/g3 returning distinguishable estimates. In one run complete g2, g1, then g3: while g3 is pending, neither older value may populate current inputs or enable Run. In a second run complete g3, g2, then g1: only the matching g3 value/fingerprint enables noise readiness, and older completions cannot overwrite it. Repeat with current-request failure/cancellation and a task switch. An immediate exact-key cache hit may satisfy current readiness; a stale displayed value may not. Debounce must invalidate readiness immediately when an input changes, before dispatch.

#### P2 dependency and invalidation matrix

| Calculation/artifact | Inputs that must match for reuse | Changes that must not trigger unrelated work |
|---|---|---|
| Candidate discovery and support | Consumed native records/content, discovery/preprocessing configuration and scope; retain original/current candidate provenance | Presentation reorder preserves candidate identity; scope edits recompute local support or mark it pending |
| Global assessment | Actual selected records, record-to-potential mapping, confirmed regions, preprocessing and all assessment/model-policy settings | A final-only effort change reuses it only after tests prove that setting is not consumed by assessment |
| Independent record fits | That record's content, region, preprocessing, models, numerical/sensitivity settings and seed, plus any metadata actually read by that fitter | A potential edit may reuse an inner fit only if the fitter does not read it; mapping-sensitive aggregation, ordering, verdicts and report provenance must still be rebuilt/invalidated |
| Automatic noise estimate | Selected record identities/content, actual estimator windows, preprocessing if consumed, and estimator configuration/version | Pair labels, panel/task toggles, or potential labels alone do not recompute noise if neither estimator inputs nor record admission/windows change |
| CC fitting, scores and profiles | Selected original records and potential mapping, windows/components, pair roles used as model constraints, noise input/provenance, instrument sigma/provenance, model/numerical settings and seed | Pure display reorder retains results if stable identities and model inputs are unchanged; changing a constraint-bearing pair role invalidates dependent CC evidence |
| Export/readiness | Current result fingerprints, job/path states, coverage and calibration validity | Export and view switches invoke no optimizer; rebuild labels/metadata as needed and block stale results from being represented as current |

Use isolated synthetic or copied test inputs for mutation cases; preserve original measured data. Change one dependency at a time: change test-input bytes at the same path; swap potentials between two record IDs while preserving raw bytes and the overall potential set; change units/reference metadata; add/remove a selected record; edit one region; change calibration; swap model-bearing pair roles; and reorder display labels only. Capture cache hits/misses and resulting fingerprints/validity for each affected stage. A unit-label edit without a consistent numeric conversion cannot silently reuse a voltage-dependent result. Assert unchanged noise inputs avoid recomputation, while changed windows/record admission invalidate noise and Run readiness. Retain existing stale-generation protection for all worker callbacks, not only noise.

### P3 — Separate synthetic software acceptance from calibrated CPA validation

P3a may proceed independently of measured CPA calibration after its implementation scope is authorized. P3b remains calibration-gated. Add model/start/profile-point progress through the existing worker event channel, and time optimization and profiling separately.

#### P3a — Synthetic raw-spectrum software fixture

1. Use separately labeled synthetic **raw spectra** with recorded generating conditions, seed, record-to-potential mapping, units, known test instrument Gaussian sigma in cm^-1, and noise-generation settings. Keep generated inputs/outputs apart from measured CPA data; never enter that sigma as CPA calibration. Synthetic generation does not authorize changing the production noise/uncertainty estimator.
2. Run the complete CC worker/model/profile path from confirmed candidates without ordinary peak assessment/final fitting; inspect evidence tabs and capture stage/profile progress and timings. A fit-summary stub is not a raw-input fixture.
3. Export a current synthetic result without refitting and inspect provenance/model/profile artifacts; change inputs and verify stale export is blocked. Exercise compatible task switching, cancellation separately during optimization and profiling, and late completion after cancellation. Finished/partial/failed/cancelled outputs follow the P1 axes and never publish stale evidence as current.
4. Drive the implemented real Tk surface and capture actions/screenshots for these scenarios; fixture/controller tests alone do not establish native input acceptance. Report programmatic versus OS-level/user-driven input explicitly. Passing this lane establishes only synthetic software behavior, not real-CPA benchmark results or mechanistic identifiability.

#### P3b — Measured CPA benchmark after actual calibration

1. Require an actual calibrated instrument Gaussian sigma in cm^-1 with provenance showing applicability to this acquisition. Missing or mismatched calibration remains a blocker; synthetic sigma and estimated noise cannot substitute.
2. With a separately authorized bounded protocol, execute all proposed models/profile work on the selected original spot A raw spectra, inspect evidence tabs, export without refitting, and verify stale-input/cancellation handling. Record calibration provenance and separate optimizer/profile timings; retain unresolved results and warnings.
3. Report software completion separately from numerical/scientific assessment. UI/export success, plan approval and reproduction of old fallback outputs do not approve S-free/E-ratio/F-dark identifiability, S/E/F model ranking or mechanism discrimination. Such claims require their own model equations, identifiability/validation evidence and explicit scientific scope; the current holdout remains sealed.

## Status and remaining decisions

- `software_status`: **DOCUMENT_REVIEW_ONLY** for this revision. Acceptance contracts and stored timing arithmetic are checked by reading; no product implementation, new test run or full-suite claim. The 34-test pass remains a historical report, not revalidated here. Revision evidence: `.omo/cc-proposal-revision-20260913-01a09a7f/document-review.md`.
- `scientific_status`: **NO_NEW_SCIENTIFIC_EXECUTION**. Historical exploratory fits/global rejection/ambiguity are retained; fallback equivalence is a future P1 gate and neither it nor the synthetic P3a lane is approval of an algorithm or mechanism. Historical evidence: `.gjc/evidence/cpa-workflow-20260913/measurements.json`.
- `native_gui_status`: **NOT_RERUN_FOR_DOCUMENT_REVISION**. The original evaluation reported real Tk discovery, confirmation, assessment, independent finalization, task switching and compact layout through programmatic input. Full CC run/export and physical input acceptance remain unverified by this revision. Historical receipt: `measurements.json` and the original screenshots listed above.

Remaining decisions: explicit implementation authorization for a bounded slice; pre-run resolution of any P1 numerical tolerance missing from existing approved contracts; and actual acquisition-matched calibration plus a bounded protocol before P3b. Calibration does not block the separate synthetic P3a software lane. No implementation or scientific run is started automatically by this handoff.

The original evaluation reported its Tk windows closed and temporary recovery/desktop captures removed. This document revision starts no application/runtime or scientific job; its durable proposal snapshots and review receipts are retained, and existing source changes and old evidence are preserved.
