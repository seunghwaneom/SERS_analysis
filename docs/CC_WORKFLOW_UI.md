# CC comparison in the desktop workbench

CC comparison uses the original applied-voltage spectra from one spot and
at least two selected, confirmed CC peaks, with an optional CN nuisance peak.
It does not use a summed spectrum
or the fitted peak summaries as input.

## Prepare the comparison

1. Choose the spectra folder, discover candidates and confirm the peak regions
   in the existing peak-analysis workflow.
2. Choose **CC comparison** in the task switch.
3. Load source records if the original-spot catalogue is empty. Select the
   cohort and exactly one original spot. Check the applied-record and voltage
   counts; OCV/non-applied records are excluded and counted.
4. Click the CC peaks to include in the fit; all selected CC components are
   fitted together. Explicitly choose **Pair: lower** and **Pair: upper** as two
   distinct selected CC peaks. **CN (opt.)** may remain blank. Choices retain
   the original candidate IDs and inherited bounds even if their P numbers or
   display order change.
5. Enter a calibrated, finite, positive instrument Gaussian sigma in cm^-1.
   Leave noise sigma blank (or enter `auto`) to estimate it from the selected
   original records and windows, or enter a known positive noise sigma in counts.
   Estimated noise is labelled as estimated; it cannot supply missing instrument
   calibration. Run stays disabled while a required input is unavailable.

Candidate rows show stored support as **n/N spectra (percentage)**. Each spectrum
contributes at most one retained peak observation after the existing discovery
filters; N includes admitted discovery spectra with no retained peak. **Support
details** opens the discovery window, original record list, filter settings,
supporting records and recorded shared-coverage exclusions in the scrollable
Output window. Files rejected during loading remain listed separately in
**Source & QC**. These counts describe the discovery snapshot; choosing another
spot does not establish support there. A missing local candidate is not evidence
of zero support. Include/Exclude changes the selected stable IDs, not the counts.

The CC raw-input summary also shows the discovery record count and how many
selected applied-record paths occur in that snapshot. **Support details** is
available directly in CC setup and lists both scopes, the stored discovery
scope fingerprint and digest coverage, and each candidate's confirmed region,
bounds, origin and rationale. The fingerprint describes the stored record IDs
and content digests; missing digests remain visible. This display does not
recheck current file content. Local support is explicitly **unavailable / pending
spot review**, including when the record paths match. Imported candidates remain
available with their original IDs and bounds; choosing a spot does not mark
them locally discovered or remove candidates absent from its local discovery.
The run captures this discovery snapshot and the confirmed regions alongside
the selected original spot and record paths. Results and exported JSON/HTML
retain the candidate IDs, stored support, discovery scope fingerprint, filter
settings, bounds and confirmation rationale. Candidate review remains
**required**, with local support **unavailable / not remeasured**, independently
of the fit's execution and interpretation status. Export uses the captured
result; it does not reconstruct that history from later setup changes.

The normal confirmed-peaks setup keeps source, roles and calibration together.
**Edit peaks** opens the existing candidate editor in place of setup.
**Return to CC setup** restores the compact form. Extra confirmed peaks are
retained and audited. Deselecting a pair member clears that role while preserving
the other valid role. Removing a confirmed candidate also clears its assignment.
Choose the missing role explicitly; remaining candidates are not automatically
substituted, even when only two confirmed candidates remain. Run stays disabled
until the pair is valid, and evidence from the previous inputs cannot be exported.

Guided mode requires no JSON editing. Advanced numerical policy is available
separately, using the existing values and validation. In CC mode, changing the
control level does not reset the entered values or results.

## Run, review and export

Use the action strip to run or export. If Run is disabled, follow the readiness line
and the inline error under the relevant input group. Duplicate or unconfirmed
roles, an invalid original spot, and invalid calibration do not start a run.

**Run CC comparison** fits the existing S-free, E-ratio and F-dark models.
**Cancel** stops the operation without publishing a partial comparison.
Review scores, joint fits/residuals, voltage trends, the g/kappa profile and
the audit in the embedded evidence tabs.
At narrow widths, the score table scrolls horizontally to keep values readable.

**Export** saves the current comparison to a new directory without refitting.
Changing an input invalidates the old CC evidence and its export readiness.
An old worker completion cannot replace evidence for newer inputs.

**Return to peak analysis** changes tasks, not the source or analysis plan.
The peak result and current CC result coexist while their inputs are unchanged.
Source/profile changes retain the existing broader invalidation rules.

## Interpretation

Scores compare declared spectral models and found optima. They do not identify
a molecular mechanism. Coupling/profile evidence remains conditional on the
declared model, noise and calibration assumptions; qualified or unavailable
evidence must not be read as a calibrated physical conclusion.
