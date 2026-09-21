# Researcher workflow in the browser console

Run the console from the repository root:

```powershell
.\.venv-panel\Scripts\python.exe "SERS data analysis panel.py"
```

The Windows launcher `SERS panel.cmd` opens the same application. The normal
workflow uses forms and buttons; editing code or JSON is not required. Use the
installed environment described in [PANEL.md](PANEL.md). The three workspaces
are chosen with the A/B/C selector at the top; switching is a display action
and never changes inputs, results or approval.

## Choose the task

| Workspace | Input and purpose | Completion |
| --- | --- | --- |
| A: peak analysis | Native ASC records; select candidates, regions and an eligible model | Final fits, potential slopes, diagnostic figures and saved results |
| B: SPOT summary | One acquisition cohort; choose contributing physical SPOTs | Existing descriptive mean/comparison figures and downloadable archive |
| C: potential response | Reviewed raw counts; explicit candidate roles and model settings | Uncalibrated observed-profile results and an immutable report |

Changing a workspace, view, table order or basic/advanced section is a display
operation, not approval and not a request to fit. Return to earlier steps to
review their evidence. Source, range, preprocessing, role or model changes have
different consequences: applying relevant input changes invalidates dependent
confirmation, results and save readiness.

Calibrated CC comparison, CPA and UV/Vis retain their existing entry points and
requirements. Workspace C is not a shortcut around calibrated CC requirements.

## Paths and input review

A path names a file or directory on the computer running the console. The
server-local file browser lists that computer's disk; it is not a browser
upload. Use a directory containing ASC files, or one ASC file. Typing is not
execution: submit the source/settings form to apply and load the entered values.

The input mode decides which path is used. In browser mode, select one ASC file
or one folder in the picker; in typed mode, the picker is ignored. Multiple
picked paths are rejected rather than silently reduced to the first path, and a
stale picker selection never overrides a newly typed path.

Before proceeding, check:

- The applied source, admitted file count, physical SPOT count and cohort.
- Applied potentials separately from OCV. OCV is not applied 0 V.
- Common measured wavenumber coverage and the requested observation/search
  window. No extrapolation is used to make a missing range available.
- Admission warnings, rejected files, duplicate sources and missing/conflicting
  metadata. Expand details for the complete evidence, not to find a hidden
  mandatory warning.

When several experiments are present, select the intended acquisition cohort.
Identical SPOT names in different source folders do not mean one physical SPOT.
Folder grouping is navigation, not proof that acquisition conditions are
scientifically comparable.

| Blocker | Action |
| --- | --- |
| Empty folder or no usable ASC records | Select the actual acquisition folder and check the rejected-file details |
| Duplicate source or conflicting identity | Correct the input selection/metadata rather than merging records by name |
| Requested range outside common native coverage | Inspect coverage and explicitly choose an observed range |
| Missing/conflicting acquisition metadata | Supply only independently known values and review the resulting evidence |
| Multiple cohorts | Select one cohort before candidate discovery or summary construction |
| Calculation still running | Wait for completion, or request cancellation and wait for cancellation to finish |

An output belongs to the applied configuration that created it, not to unsaved
text currently being edited. Apply intended input changes before rerunning.

## A. Peak analysis

1. Choose the source, candidate search range and background policy, then apply
   and load them together. Inspect the admission evidence and select a cohort.
2. Check the applied settings. To change them, resubmit the intake form and
   select the cohort again before discovery. Advanced optimizer settings retain
   their existing values; revealing them does not change them.
3. Discover candidates. Select rows while checking their locations on the raw
   spectrum. Prepare individual regions or group overlapping candidates into
   a multi-peak region.
4. Review the fitting bounds. Padding and manual bounds remain available.
   A padding preset such as 200 cm-1 is a starting proposal, not a scientifically
   correct range. Check common measured coverage and included neighboring peaks.
   Search, display and fitting ranges have different purposes.
5. Assess models. Numerical eligibility, the software recommendation and your
   explicit model confirmation are separate. Inspect residuals, bounds,
   covariance and identifiability details before confirming each region.
6. Run final analysis only after every required model is explicitly confirmed.
7. Inspect summary, fitted/native spectra, residuals and potential trends.
   Prepare the A result/evidence references and explicitly approve their review.
8. Select a native fit/residual, potential-dependent position/height, or ROI
   area/FWHM figure. Select the region, individual record IDs and components,
   then submit positive page dimensions in millimetres. Inspect the prepared
   figure and its exact CSV; PDF and 600 DPI PNG are mandatory, SVG is optional.
9. Enter a fresh output directory outside protected inputs. Approve this exact
   figure/data/destination combination, then save the reviewed package. Saving
   copies prepared bytes without refitting or rendering again. Figure edits
   require preparation and approval again; destination edits require approval
   again but retain the prepared bytes. The optional full report/sensitivity
   actions are separate from this reviewed save.

This reviewed path covers normal resolved A results. Independent-CPA results
retain their existing separate workflow; they are not silently treated as a
normal resolved A review.

No eligible model means there is no valid ordinary final run yet. Inspect the
recorded reasons and the available recovery actions. Same-range iterative retry
keeps the range and candidates, while widening changes the observation range;
they are separate actions with existing limits. Neither automatically confirms
a model or relaxes eligibility. Do not directly rank scores computed from
different records, windows or objectives.

See [ITERATIVE_FIT_RECOVERY.md](ITERATIVE_FIT_RECOVERY.md) for recovery policy.

## B. SPOT summary

Load native records and select a cohort; fitting and candidate discovery are
not prerequisites for this descriptive task. Select the physical SPOTs to
include, choose the existing display processing, and explicitly build the
summary.

Replicates are averaged within a SPOT and condition first. SPOT means then
receive equal weight. Review included/excluded counts and condition coverage.
Between-SPOT SD is not SEM or a confidence interval; with one SPOT, SD is
unavailable. Multiple SPOTs do not prove multiple independently fabricated
electrodes.

Keep these actions distinct:

- Display selection controls what a figure shows.
- Mean inclusion controls the descriptive SPOT summary.
- Analysis exclusion would change quantitative input and requires its own
  supported exclusion/reason/invalidation procedure.

SPOT display processing and interpolation never replace native quantitative
fit input. Missing-SPOT and partial-aggregation policies remain those of the
specific existing engine. Download the supplied figure/data/provenance archive.
See [SCIENTIFIC_SPOT_REVIEW.md](SCIENTIFIC_SPOT_REVIEW.md).

## C. Observed potential response

1. Apply the raw source, observation window and any explicitly known acquisition
   metadata. Click **C · 원자료 불러오기 (후보 탐색 없음)**, then select and apply
   the experiment before candidate review.
2. Review the admitted raw records and discover candidate evidence. Check source
   identities, potential labels, exclusions and metadata warnings first.
3. Use the guided role controls to choose candidate IDs and review their
   observed centers and bounds. Enter the actual confirmer information.
   CN, the observed band near 2176 cm-1 and auxiliary roles are not compulsory
   merely because their controls exist. If any CC component is selected,
   the existing schema requires CC_low, CC_mid and CC_high together.
   For a genuinely observed band that discovery missed, use `origin=manual`,
   enter a unique `manual candidate_id`, explicit bounds and a meaningful
   `manual rationale`. Do not assign an unrelated candidate just to fill a role.
4. Select supported models by ID and description. Apply the role/model settings.
   The same existing validator handles form and advanced JSON input.
5. Explicitly approve the current reviewed source, metadata and applied settings.
   Approval is not preselected before review. Applying different relevant inputs
   invalidates approval; navigating to another view does not.
6. Explicitly run observed-profile analysis, then inspect model status,
   native/model/residual figures, potential trends and uncertainty availability.
   Expand **stored model/noise/optimizer audit** to inspect retained scores,
   per-attempt noise context and work histories without recalculation.
   Declared settings limits and noise iterations are not measured solve counts.
7. To record a Stage 2 result/evidence acknowledgement, click
   **결과 검토 reference 준비 (no refit)**. Wait for both references to be
   published, inspect them with the displayed results, then explicitly click
   **현재 결과·근거 검토 승인**. Preparation reuses the stored result without
   another fit. The receipt is not final figure, destination or package approval.
8. With a current Stage 2 receipt, prepare a native-fit/residual, counterfactual
   Shapley, component area/width, stored center-trajectory, or stored
   position/height/area/FWHM figure. Explicitly select the published group,
   model and record IDs and, when required, the component role/candidate.
   Trajectory selections retain individual records and their selection order;
   a shared voltage does not identify a record. Enter
   positive width and height in millimetres. Preparation uses fixed 600 DPI,
   mandatory PDF/PNG and optional SVG without refitting or recalculating
   diagnostics. The preview and its hashes describe the published prepared
   bytes, not later draft controls. Draft or destination edits, and a rejected
   visual layout, retain the preceding valid preview. Changed source/current
   review authority can retire it. While busy, ordinary result figures show a
   placeholder; idle restores their cached HTML without rebuilding them.
   This preparation alone is not final-save approval.
9. Inspect the exact CSV, enter a fresh directory outside protected inputs,
   approve the displayed figure/data/destination, and save its reviewed
   PDF/600 DPI PNG/CSV package. The manifest binds the result, evidence,
   reviews, selection, geometry, data and asset hashes. Saving does not
   refit, render again or replace an existing directory.
10. Ordinary full-report saving remains separate under the optional actions.
   Optional bootstrap is a
   separate, explicit calculation; zero replicates means it is not requested.

Reviewed saving requires live workflow authority over the current result and
its captured source admission. Protected A and C input locations, admitted
source paths, and configured ancillary inputs cannot become destinations,
including aliases. Existing and dangling destinations are refused. A path
guard alone grants no approval: the workflow rechecks current authority and
source bindings before the writer's atomic no-replace publication. Source-free
inspection of an old package does not confer permission to save a current one.

The summary separates execution completion from each model's numerical status,
covariance availability and warning flags. A `qualified` or non-converged model
does not become scientifically validated because a report was saved. The Au/Ag
table displays the existing full ranges, interval overlap and actual common
measured potentials separately; an unavailable comparison remains unavailable.

The model list is taken from the current settings definition. In the current
definition, R models redistribution; S models center response; RS permits both;
R_W and RS_W add width response; E3 is the independent three-component control.
Read the detailed nuisance and comparison rules in
[POTENTIAL_RESPONSE.md](POTENTIAL_RESPONSE.md).

Advanced JSON import/export remains available. Supported settings and all role
fields, including candidate identity, bounds, confirmer, manual rationale and
nuisance modes, must survive a form/settings/form round trip. Unsupported fields
are rejected or explicitly retained, never silently dropped.
Import accepts both existing core settings JSON and the versioned form wrapper.
Use **기존 CLI·Tk용 설정 JSON 내려받기** for the existing command-line/desktop
settings format; the form download additionally retains its UI wrapper.

## Interpret and save results

Component location, envelope apex, centroid, rigid shift, area and FWHM are
different observables. A potential slope in cm-1/V is not a field-normalized
Stark tuning rate without electric-field calibration. Role labels and model
scores do not establish chemical species, adsorption sites or a Fermi mechanism;
the 2176 band is not automatically assigned to CN or cyanide.

For Au/Ag comparisons distinguish each full potential range, their interval
intersection and the actual jointly measured potentials. Missing uncertainty
remains unavailable, not zero. Uncalibrated observed-profile results do not
establish calibrated inference or experimental reproducibility.

Ordinary result/report saving reuses the current frozen result. Publication
review packages may run additional sensitivity calculations and are labeled
separately. Choose a new directory: existing output directories, even empty
ones where the exporter forbids them, are not overwritten. Inspect the reported
destination, files and success/failure reason. A stale or invalid result must
be regenerated from reviewed current inputs before export.

Figure resolution is an output-quality property, not scientific validation or
a guarantee of publication.
