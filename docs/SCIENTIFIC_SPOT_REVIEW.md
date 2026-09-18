# Descriptive SPOT summaries and padded fitting regions

Reference: [scientific review discussion](https://chatgpt.com/share/6aa0dab0-fbc0-83ee-9fe8-f67d77f5812c).
The implementation adapts that discussion to the local application; the
discussion's historical test results are not local validation evidence.

## Equal-weight summaries

Select one acquisition folder and the SPOTs to display. All SPOTs in the
selected folder are selected by default. Repeated spectra are averaged within
each SPOT and electrochemical condition first. Those SPOT means then receive
equal weight, regardless of the number of repeats collected at each SPOT.

The shaded band is the sample standard deviation between SPOT means
(`ddof=1`), not SEM or a confidence interval. One SPOT has no between-SPOT SD;
the figure and exported arrays report it as unavailable rather than zero.
OCV and an applied potential of 0 V remain different conditions.

The summary rejects duplicate source paths, incompatible acquisition metadata,
unrelated acquisition folders, synthetic combined inputs, and condition groups
with missing selected SPOTs. Folder identity is a navigation aid, not proof of
experimental equivalence. Review the metadata recorded as unverified before
interpreting the figure.

The ASC loader removes recognized voltage and OCV tokens before extracting
the compound name, including decimal voltages written with underscores.
`sample_-0.2V.asc`, `sample_+0.0V.asc` and `sample_OCV.asc` therefore retain
one compound identity while keeping their distinct electrochemical conditions.
Voltage-like text inside a chemical name, such as `CoV2O5`, is retained.

Different native grids are interpolated only inside their common measured
interval. This is a display operation: it does not increase instrumental
resolution and does not replace acquired spectra in the fitting workflow.
When baseline correction is selected, the existing baseline provider operates
on each individual spectrum before either averaging step.

## Endpoint intensity matching

The example `(400, 200) -> (300, 150)` is interpreted as endpoint
**intensities**, not Raman-shift coordinates. A single positive multiplier is
applied to the entire spectrum. The two example scale factors are 0.75 and 1.5.
If one positive scale cannot match both targets within the declared 5% relative
tolerance, the operation refuses to distort the spectrum to force agreement.

The default endpoint statistic is the median in a 5 cm^-1 window at each end
of the common interval. Each window needs at least three native samples.
A window width of zero uses the intensities at the endpoints. The export
records the targets, achieved levels, scale, window and tolerance.

This is display normalization, not Raman-shift calibration, baseline
estimation, or a correction applied to Stark-slope inference. Raman-shift
calibration requires an appropriate reference; no arbitrary axis warp is
performed. In the browser console, optional endpoint linear-tilt subtraction is a separate,
explicit preprocessing checkbox and is off by default.

## Padded global-fitting regions

After candidate discovery, select peaks and prepare a padded region. The
default padding is 200 cm^-1 on each side of the observed FWHM envelope across
the selected peaks' observations. If a width is unavailable, its center is used
and this limitation is recorded. Bounds are clipped to the shared native
measurement domain. Discovered neighboring peaks within the expanded region
remain candidates for the model assessment.

The browser console's candidate-search display may be narrower than the measured domain.
Padding uses the preserved full-domain discovery evidence, not a clipped copy
of that display. Preparing the region clears old model decisions and results.
Continue through model assessment, explicit model confirmation, and final
analysis using the existing global-fitting engine and native records.

200 cm^-1 is a starting choice, not a scientifically established optimum.
Inspect residuals and compare reasonable padding and baseline choices. AIC or
AICc should not directly rank fits using different observation domains.
Automatic window-sensitivity sweeps are not part of this feature.

## Same-range iterative refit

A region with no eligible alternative and at least one numerical failure can be
reassessed once over the identical range and candidate set, with the
optimization budget raised from the default 3 rounds to 6. Automatic assessment
keeps the default 3. Thresholds, model families, bounds, native arrays,
normalization and baseline choice do not change during the retry, competing
minima from earlier rounds are retained, and no model is accepted for you: the
explicit confirmation and final-analysis steps are unchanged.

Saturation and missing acquisition information keep the action unavailable.
Numerical instability may coexist with width, prominence, separation, bound,
identity or covariance failures; those flags do not veto retry, but their
original eligibility gates remain mandatory. Quality-only exclusions without
numerical failure remain outside this policy. Each attempt records its status,
per-choice rejection reasons and
per-matrix round history, then reports `recovered`, `exhausted` or
`unrecoverable`. Recovery raises optimizer effort only. It is not a new
acceptance criterion and does not widen the validated support envelope. See
`docs/ITERATIVE_FIT_RECOVERY.md`.

## Interfaces and exports

- **Browser console:** load the source, select the acquisition folder under the SPOT
  summary section, check the SPOTs, select display processing, and build the
  mean. Download the export bundle from the resulting figure.
- **Tk:** load SPOTs and open the SPOT mean workspace. Choose the folder,
  contributors and processing, then build and save the mean.
- Both interfaces expose an adjustable padded-region action. Summary
  contributor choices and normalization do not change fit inputs.
- Both interfaces expose the same-range iterative refit for eligible regions
  (Tk **Iterative refit (same range)**, console **반복 피팅 · {region_id}**).
  The console downloads the audit as JSON; Tk retains it in recovery and plan/report
  provenance.

The summary bundle contains a 600 dpi PNG, vector PDF and SVG, a CSV of the
displayed means and SD values, and JSON processing/source/selection provenance.
Units, contributor count and the meaning of the shaded band are visible on
the figure. Export to a new destination; existing results are not overwritten.

Publication quality of the figure does not establish experimental
reproducibility or guarantee peer-review acceptance. SPOTs on one electrode
are not automatically independent electrode replicates. This patch does not
reopen holdout data, expand the validation corpus, change numerical acceptance
criteria, or claim a newly validated scientific support envelope.
