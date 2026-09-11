# CC comparison in the desktop workbench

CC comparison uses the original applied-voltage spectra from one spot and
three explicitly assigned, confirmed peaks. It does not use a summed spectrum
or the fitted peak summaries as input.

## Prepare the comparison

1. Choose the spectra folder, discover candidates and confirm the peak regions
   in the existing peak-analysis workflow.
2. Choose **CC comparison** in the task switch.
3. Load source records if the original-spot catalogue is empty. Select the
   cohort and exactly one original spot. Check the applied-record and voltage
   counts; OCV/non-applied records are excluded and counted.
4. Assign **Lower CC peak**, **Upper CC peak** and **CN nuisance peak**. Choices
   show the same P number and center used in discovery. They retain the original
   candidate IDs and inherited bounds; labels are not new identities.
5. Enter the instrument Gaussian sigma in cm^-1 and known noise sigma in counts.
   Both are required, finite, positive, caller-declared calibrations.

The normal confirmed-peaks setup keeps source, roles and calibration together.
**Edit peaks** opens the existing candidate editor in place of setup.
**Return to CC setup** restores the compact form. Extra confirmed peaks are
retained and audited; they are not silently assigned to one of the three roles.

Guided mode requires no JSON editing. Advanced numerical policy is available
separately, using the existing values and validation. In CC mode, changing the
control level does not reset the entered values or results.

## Run, review and export

The action strip remains visible. If Run is disabled, follow the readiness line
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
