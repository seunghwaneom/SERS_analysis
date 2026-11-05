# Staged v2 fit warnings

This reference is for the staged v2 model assessment shown in Step 4. A warning
describes evidence that needs analyst review. It is not a v2 hard exclusion:
when a model fit is finite, the warning does not remove it from the comparison.
The recommended model is the fitted model with the minimum finite AICc. A
nonfinite or failed fit is different and cannot supply that recommendation.

In the Step 4 model-comparison table, open a warning's details to see its
evidence lines. A numeric line gives the subject, observed quantity and rule,
for example a component, its FWHM, and the allowed bound. Status, candidate,
and provenance warnings can instead point to the matrix, candidate, or plan
audit because they have no single numeric observation. The list is capped at
six evidence lines per warning, with a count for additional lines.

Profile values below come from the active acquisition profile. The built-in NIR
profile has a minimum prominence ratio of 3, minimum separation of 5 cm-1,
minimum width of 0.5 cm-1, and maximum width of 40 cm-1. Those defaults are
examples, not universal thresholds.

## Interactive center permission

The staged fitter already uses global voltage-matrix fitting for eligible
inputs, sharing shape parameters while fitting centers per spectrum. It does
not impose a linear center-versus-potential relation.

Step 4 now permits descriptive centers despite numerical quality warnings.
Warnings and repeat-convergence status remain visible. Failed/nonfinite fits,
input-integrity errors, and ambiguous component identity still withhold center
use. Assessment alone does not approve a voltage trend.

Final results evaluate each component separately within its SPOT and sweep,
without pooling cohorts or repeated sweeps. The operational criterion approved
on November 4, 2026 requires at least five distinct applied potentials and
usable full fitted-center covariance:

```text
severe linear inadequacy = residual RMSE > 1.0 cm-1 AND residual p < 0.001
```

The regression uses a free intercept, all declared applied-potential centers,
and their full covariance. It does not clip points, search voltage ranges, or
force the line through 0 V. OCV/non-applied references are not regression data.
The p-value is the conditional residual Q diagnostic with n-2 degrees of
freedom; it is not a calibrated global validation probability.

Severe inadequacy withholds quantitative trend use for that component/sweep
while retaining its diagnostic center values. Missing covariance or fewer
than five distinct potentials produces `not_assessed`, never a passing
linearity result. Those centers remain descriptive unless a hard blocker
applies; missing uncertainties are not replaced with zero.

These thresholds are approved operating choices, not universal SERS limits.
No severe departure detected does not establish physical linearity or validate
a chemical assignment. A poor linear fit can arise from an excursion as well
as curvature.

## Optional random-start retry

The final result view offers **Retry random starts** for withheld units in
integrity-valid global voltage matrices. One confirmed click runs one batch
with the existing start count and per-start budget, using a new recorded seed.
The button states the matrix count, start count and seed before execution.
If an unsaved result exists, press again after reading the replacement notice.

The confirmed model, observations, preprocessing, noise weights, bounds and
solver remain fixed. Every affected coupled matrix is fitted as a whole;
components from different solutions are never combined. The first start is
also randomized instead of repeating the original deterministic start.

Selection minimizes the original native weighted residual sum of squares,
including the existing comparable solution. Ties and worse or failed retries
retain the original. Permission is assessed only after selection, using the
same thresholds; the result can remain withheld, and another component in the
same matrix can become withheld. This is not a loop that stops when permission
passes.

The screen records old and new losses, the selected solution, and per-unit
permission changes. Download the JSON retry record for the seed, starts and
optimizer evidence. The previous result is retained in the session. An adopted
improvement retires dependent review/export approvals and needs a new review.
Cancelled or stale work cannot replace the current result.

Missing covariance or too few potentials alone does not request a retry:
`not_assessed` is distinct from `withheld`. Input/source integrity errors require
repair, not a new initialization. Historical results without current final-fit
audit evidence cannot be retried through this control. Screening identity
blockers remain attached to the confirmed plan; final random starts do not
silently erase them.

## Historical reviewed-publication status

Reviewed publication/export acceptance retains the historical policy below.
Interactive descriptive permission does not change an immutable package or
override its quantitative approval.

The historical policy derives three status values for every model. The
recommended model's badge reads **Lowest AICc (not an approval)**.

- `model_comparison`: `lowest_finite_aicc`, `not_lowest`, or
  `no_finite_aicc`.
- `optimization`: `repeat_convergence_confirmed` or
  `repeat_convergence_not_confirmed`. Repeat convergence is not confirmed when
  the assessment contains `multi_start_no_common_basin`,
  `budget_limited_best_finite`, `multi_start_excess_center_spread`, or
  `multi_start_excess_fwhm_spread`.
- `center_quantification`: `allowed` or `withheld`. It is withheld for
  `multi_start_no_common_basin`, `multi_start_excess_center_spread`,
  `ill_conditioned_covariance`, `covariance_unavailable`,
  `insufficient_component_separation`, `below_minimum_prominence`,
  `nonpositive_height`, `center_at_or_outside_bound`, `width_out_of_bounds`,
  `component_identity_ambiguous`, `active_parameter_bound`, or `fit_failed`
  when the assessment failed.

## Numerical and matrix execution warnings

### `multi_start_no_common_basin` , Multi-start disagreement

| Item | Analyst reference |
| --- | --- |
| Rule | Fewer than 2 starts converged, or the requested fits did not all complete with finite values. The numeric evidence rule is `converged_start_count >= 2`. |
| Evidence in Step 4 | `model: converged starts observed (required >= 2)` when the count triggered the warning. Otherwise inspect the fit status and start audit. |
| Likely causes | Different starting points found different minima, or the evaluation budget ended before all starts completed. |
| Next look or reanalysis | Compare the minimum chi-square solution and start outcomes. Use extra search before confirming a model if the same inputs need more starts and budget. |
| Do not conclude | Do not conclude that a finite solution is false, that a peak is absent, or that a component has a chemical identity. |

### `multi_start_excess_center_spread` , Center spread across starts

| Item | Analyst reference |
| --- | --- |
| Rule | A component's center span across starts is greater than `min(2.0, 0.5 * minimum_separation_cm1)`. |
| Evidence in Step 4 | Component subject, `center_span_cm1`, observed span, and the upper limit. |
| Likely causes | Shallow or overlapping peaks, an underconstrained range, or distinct optimizer basins. |
| Next look or reanalysis | Compare starts and residual plots. If the fixed plan is appropriate, use extra search; otherwise review the candidate set and region. |
| Do not conclude | Do not quote the winning center as a stable location across starts. |

### `multi_start_excess_fwhm_spread` , FWHM spread across starts

| Item | Analyst reference |
| --- | --- |
| Rule | Relative FWHM span across starts is greater than `0.25`. |
| Evidence in Step 4 | Component subject, `fwhm_relative_span`, observed relative span, and upper limit `0.25`. |
| Likely causes | Width and shape tradeoffs, overlap, or multiple local minima. |
| Next look or reanalysis | Inspect starts, widths, and residuals. Extra search can test whether the fixed setup reaches a more consistent basin. |
| Do not conclude | Do not treat one selected width as a precise width estimate. |

### `matrix_fit_failed` , Voltage-matrix fit failed

| Item | Analyst reference |
| --- | --- |
| Rule | At least one required voltage matrix was incomplete. There is no separate numeric cutoff for this warning. |
| Evidence in Step 4 | Fit status and the matrix audit identify the failed or not-executed matrix. |
| Likely causes | An optimizer failure, unusable matrix input, or a matrix that could not finish under its current setup. |
| Next look or reanalysis | Read the matrix audit first. Resolve an integrity error before rerunning; use extra search only when the matrix inputs are sound and more computation is the relevant question. |
| Do not conclude | Do not interpret an absent matrix result as a zero signal or as evidence that the model is scientifically rejected. |

### `budget_limited_best_finite` , Iteration limit reached

| Item | Analyst reference |
| --- | --- |
| Rule | A retained finite iterate was better than the completed attempts, so the best finite result came from the computation budget rather than a completed start. |
| Evidence in Step 4 | The warning and the optimization audit show the retained result, completed starts, and budget context. There is no fixed scientific threshold. |
| Likely causes | The fit budget ended while a lower finite iterate was available. |
| Next look or reanalysis | Use extra search before a decision if the same plan needs more starts and evaluation budget. Compare the prior and new per-model classifications. |
| Do not conclude | Do not call the result the fully converged global minimum. |

### `matrix_input_integrity_error` , Matrix input mismatch

| Item | Analyst reference |
| --- | --- |
| Rule | A matrix has status `input_integrity_error`, so the source linkage for its matrix input cannot be verified. There is no numeric cutoff. |
| Evidence in Step 4 | The matrix audit marks the matrix not executed and names the integrity reason. |
| Likely causes | Stale or mismatched source, plan, or matrix provenance. |
| Next look or reanalysis | Rebuild the assessed plan from the current admitted inputs. Do not use more starts to repair a provenance mismatch. |
| Do not conclude | Do not interpret any partial result as connected to the claimed source data. |

## Parameter and component warnings

### `width_out_of_bounds` , Width out of bounds

| Item | Analyst reference |
| --- | --- |
| Rule | Fitted FWHM is below `minimum_width_cm1` or above `maximum_width_cm1` in the active profile. |
| Evidence in Step 4 | Component subject, `fwhm_cm1`, observed FWHM, and the profile bounds. |
| Likely causes | A candidate that is too broad or narrow for the profile, missing components, or shape and width tradeoffs. |
| Next look or reanalysis | Review the candidate choice, component count, range, and residuals. Consider true-FWHM parametrization when the optimizer bounds themselves need to be exact. |
| Do not conclude | Do not treat a sigma-bound endpoint as a valid FWHM estimate. |

The default internal variable is sigma. Its box bounds enclose valid shapes:
the lower sigma bound is `minimum_width_cm1 / maximum_factor`, and the upper
sigma bound is `maximum_width_cm1 / 2`. They are not an exact FWHM box. For
example, with a 40 cm-1 maximum, sigma `20` at the Gaussian endpoint has FWHM
about `47.1` cm-1, so it can reach the optimizer endpoint and still trigger
`width_out_of_bounds`. The `fwhm` option makes the optimizer's width bounds
exact FWHM bounds.

### `insufficient_component_separation` , Components too close

| Item | Analyst reference |
| --- | --- |
| Rule | Adjacent center gap is less than `min(minimum_separation_cm1, 2.0 * max(left_fwhm_cm1, right_fwhm_cm1))`. |
| Evidence in Step 4 | Record subject, `center_gap_cm1`, observed gap, and required minimum gap. |
| Likely causes | Two fitted components are resolving the same feature, or overlap makes their centers unstable. |
| Next look or reanalysis | Compare a model with fewer components and inspect residual structure. |
| Do not conclude | Do not conclude that two fitted components prove two distinct physical peaks. |

### `below_minimum_prominence` , Below minimum prominence

| Item | Analyst reference |
| --- | --- |
| Rule | `height / noise_sigma < 0.5 * minimum_prominence_noise_ratio`. With the built-in ratio `3`, the threshold is `1.5`. |
| Evidence in Step 4 | Component subject, `height_to_noise`, observed ratio, and required lower bound. |
| Likely causes | A weak candidate, a component added to absorb noise, or an unsuitable component count. |
| Next look or reanalysis | Review candidate support and try a model with fewer components if its residuals remain acceptable. |
| Do not conclude | Do not call the fitted component a resolved spectral feature. |

### `center_at_or_outside_bound` , Center at region bound

| Item | Analyst reference |
| --- | --- |
| Rule | Center is at or beyond `lower_bound + 1e-6 * max(1, abs(lower_bound))` or `upper_bound - 1e-6 * max(1, abs(upper_bound))`. |
| Evidence in Step 4 | Component subject, `center_cm1`, observed center, and region lower and upper bounds. |
| Likely causes | The region may clip a peak, or the fit is trying to use an edge to represent missing structure. |
| Next look or reanalysis | Inspect the full local spectrum and region choice before changing bounds. |
| Do not conclude | Do not report the edge value as an unconstrained peak center. |

### `active_parameter_bound` , Parameter at bound

| Item | Analyst reference |
| --- | --- |
| Rule | A non-eta parameter is within `max(machine_epsilon, abs(upper - lower) * 1e-12)` of a finite bound, or within `1e-12` for an unbounded side. |
| Evidence in Step 4 | Matrix or SPOT subject, parameter name, `parameter_value`, observed value, and the reached lower or upper bound. |
| Likely causes | The model is constrained by its range, width, height, or shape bounds. |
| Next look or reanalysis | Inspect the named parameter and bound. Reconsider the range or candidate model only when the spectrum supports it. |
| Do not conclude | Do not treat a parameter pinned to a bound as a freely estimated value. |

### `component_identity_ambiguous` , Component identity ambiguous

| Item | Analyst reference |
| --- | --- |
| Rule | Component assignment is missing, component order differs across records, or an alternative assignment is within `max(1e-9, 1e-6 * max(1, minimum_separation_cm1))` of the best assignment cost. |
| Evidence in Step 4 | Inspect matrix component assignment, candidate IDs, and ordering in the matrix audit. This warning has no single scalar evidence line. |
| Likely causes | Close centers, competing assignments, or components crossing or swapping order across records. |
| Next look or reanalysis | Compare a simpler model and inspect the component trajectories by record. |
| Do not conclude | Do not attach a stable identity or trend to a component label. |

### `ill_conditioned_covariance` , Ill-conditioned covariance

| Item | Analyst reference |
| --- | --- |
| Rule | Covariance is unavailable or invalid, rank deficient, nonfinite, or has condition number greater than `1e12`. |
| Evidence in Step 4 | `covariance_condition` and, when a finite covariance exists but is judged ill-conditioned, `scaled_covariance_condition` (the condition number of its correlation matrix) with upper limit `1e12`; unavailable covariance is shown as a status. |
| Likely causes | Weak or overlapping components, poorly determined centers, or parameters on incompatible scales. |
| Next look or reanalysis | Inspect component separation, active bounds, and standard errors. Column-scaled covariance is a diagnostic option, not a remedy for weak centers. |
| Do not conclude | Do not use unavailable or huge center standard errors as quantitative uncertainty. |

With `column_scaled`, the covariance test normalizes the normal matrix columns
by `1 / sqrt(diagonal)` before judging rank and condition number against
`1e12`, then transforms the covariance back to the original parameters. This
can restore a covariance that raw conditioning rejected. In the voltage-matrix
Schur path, it also checks the condition of the globally scaled normal matrix.
Per-block scaled conditions can all be `1` while the whole matrix is
near-singular. A computed covariance is a local linear approximation. Huge
center standard errors mean the center is undetermined, so do not use them as
error bars or weights.

### `nonpositive_height` , Non-positive height

| Item | Analyst reference |
| --- | --- |
| Rule | Component height is nonfinite or `height <= 0`. |
| Evidence in Step 4 | Component subject, `height`, observed value, and required lower bound `0`. |
| Likely causes | An unnecessary component, a failed parameterization, or a fit trying to absorb baseline structure. |
| Next look or reanalysis | Review component count and candidate selection. |
| Do not conclude | Do not interpret the sign as a physical negative peak measurement. |

### `component_noise_invalid` , Noise estimate invalid

| Item | Analyst reference |
| --- | --- |
| Rule | Per-component `noise_sigma` is nonfinite or `noise_sigma <= 0`. |
| Evidence in Step 4 | Component subject, `noise_sigma`, observed value, and required lower bound `0`. |
| Likely causes | Invalid local noise data or a fit-state calculation that could not produce a usable noise scale. |
| Next look or reanalysis | Inspect the record's preprocessing and residual diagnostics before comparing signal-to-noise ratios. |
| Do not conclude | Do not interpret height-to-noise or uncertainty values derived from this component. |

### `component_noise_alignment_invalid` , Noise and height alignment invalid

| Item | Analyst reference |
| --- | --- |
| Rule | The component-height and component-noise arrays have different lengths. There is no numeric threshold. |
| Evidence in Step 4 | The warning code identifies an internal consistency failure; there is no per-component numeric evidence line. |
| Likely causes | An internal result-alignment problem. |
| Next look or reanalysis | Preserve the evidence and report a reproducible case. |
| Do not conclude | Do not make a spectrum-quality or component-quality judgment from this code. |

### `possible_saturation` , Possible saturation

| Item | Analyst reference |
| --- | --- |
| Rule | A selected candidate carries the `possible_saturation` flag. This assessment warning has no separate numeric cutoff. |
| Evidence in Step 4 | Inspect the candidate flag and the source spectrum. |
| Likely causes | Detector saturation at that candidate in one or more spectra. |
| Next look or reanalysis | Exclude the affected spectrum at that potential or use a different measurement. More fit starts do not remove saturation. |
| Do not conclude | Do not call an extra-search result a repair for saturated data. |

### `baseline_sensitive` , Baseline sensitive

| Item | Analyst reference |
| --- | --- |
| Rule | A challenger can mark a candidate sensitive for a count mismatch when `count_mismatch_is_sensitive` is true, center drift greater than `max(center_drift_cm1, 0.25 * primary_width)`, missing or nonpositive width, or relative width drift greater than `width_relative_drift`. A nonconverged baseline provenance also marks the assessment sensitive. Built-in challenger defaults are `true`, `1.0` cm-1, and `0.25`. |
| Evidence in Step 4 | Candidate flags and the baseline challenger audit show the challenged method, observed drift, and threshold. |
| Likely causes | Candidate location or width depends materially on the background-removal method. |
| Next look or reanalysis | Inspect primary and challenger baseline outputs and the original spectrum. |
| Do not conclude | Do not claim that the selected baseline gives a uniquely supported component. |

### `near_crossing` , Components near crossing

| Item | Analyst reference |
| --- | --- |
| Rule | With finite center errors, `gap - separation_threshold <= 2 * hypot(left_center_error, right_center_error)`. Without both errors, `gap < 1.25 * separation_threshold`. |
| Evidence in Step 4 | Inspect fitted center gaps, the separation threshold, and available center standard errors. |
| Likely causes | Components approach each other closely enough that their ordering or identity can change across records. |
| Next look or reanalysis | Review the component trajectories and a simpler alternative. |
| Do not conclude | Do not read an apparent crossing as a confirmed physical exchange or trend. |

## Criteria, residual, and summary warnings

### `chi_square_undefined` , Chi-square undefined

| Item | Analyst reference |
| --- | --- |
| Rule | Chi-square is absent, nonfinite, or negative, or degrees of freedom are `<= 0`. |
| Evidence in Step 4 | Chi-square, degrees of freedom, and reduced chi-square are unavailable or invalid in the assessment details. |
| Likely causes | Too few effective observations, invalid fit values, or an incomplete result. |
| Next look or reanalysis | Check fit status, ROI size, and parameter count before using chi-square. |
| Do not conclude | Do not label the fit adequate or inadequate from an undefined statistic. |

### `aicc_undefined` , AICc undefined

| Item | Analyst reference |
| --- | --- |
| Rule | `n_points <= n_parameters + 1`, equivalently the ROI has fewer than `n_parameters + 2` points. |
| Evidence in Step 4 | Assessment point count, parameter count, and unavailable AICc. |
| Likely causes | A region with too few native observations for the fitted model. |
| Next look or reanalysis | Review the range and simplify the model if justified by the spectrum. |
| Do not conclude | Do not compare this model's unavailable AICc with finite AICc values. |

### `nonfinite_information_criterion` , Information criterion not finite

| Item | Analyst reference |
| --- | --- |
| Rule | Negative twice log likelihood, AIC, AICc, or BIC is nonfinite. There is no numeric cutoff beyond finiteness. |
| Evidence in Step 4 | The affected criterion is unavailable in the comparison row. |
| Likely causes | An invalid likelihood calculation, failed fit state, or an insufficient information-criterion domain. |
| Next look or reanalysis | Inspect fit status and the underlying ROI and likelihood inputs. |
| Do not conclude | Do not use a nonfinite criterion to rank models. |

### `aicc_near_tie` , AICc near tie

| Item | Analyst reference |
| --- | --- |
| Rule | The runner-up finite AICc minus the winning finite AICc is less than `2.0`. |
| Evidence in Step 4 | The comparison table shows the winner and runner-up AICc values. |
| Likely causes | The competing model complexities explain the data almost equally well. |
| Next look or reanalysis | Compare residuals, component stability, and whether the more complex model earns its added parameters. |
| Do not conclude | Do not claim that the lowest-AICc model is uniquely preferred. |

### `bic_disagreement` , BIC ranking differs

| Item | Analyst reference |
| --- | --- |
| Rule | The finite-BIC winner is not the minimum-finite-AICc winner. |
| Evidence in Step 4 | AICc and BIC values and their corresponding top-ranked models. |
| Likely causes | Different complexity penalties favor different alternatives. |
| Next look or reanalysis | Review the competing models, residuals, and parameter stability. |
| Do not conclude | Do not treat either criterion as a scientific assignment. |

### `chi_square_lack_of_fit` , Chi-square lack of fit

| Item | Analyst reference |
| --- | --- |
| Rule | A finite chi-square survival probability is less than `0.05`. In current v2, sigma is estimated from the same ROI, so the calibrated survival probability is deliberately left unavailable. |
| Evidence in Step 4 | If available, inspect chi-square and degrees of freedom. A missing calibrated probability is not a pass or a fail. |
| Likely causes | Residual structure or a model that does not account for the observed shape. |
| Next look or reanalysis | Inspect residuals and model alternatives. |
| Do not conclude | Do not treat an unavailable calibrated p value as evidence of fit adequacy. |

### `residual_mean` , Residual mean offset

| Item | Analyst reference |
| --- | --- |
| Rule | Absolute mean standardized residual is greater than `0.25`. |
| Evidence in Step 4 | Record subject, `mean_standardized_residual`, observed mean, and allowed range `-0.25` to `0.25`. |
| Likely causes | Remaining baseline offset or systematic model bias. |
| Next look or reanalysis | Inspect the residual plot and local baseline behavior. |
| Do not conclude | Do not attribute a mean residual directly to a chemical component. |

### `residual_std` , Residual scale mismatch

| Item | Analyst reference |
| --- | --- |
| Rule | Standard deviation of standardized residuals is below `0.5` or above `2.0`. |
| Evidence in Step 4 | Record subject, `std_standardized_residual`, observed standard deviation, and allowed range `0.5` to `2.0`. When lag-1 autocorrelation is finite, the same warning also shows `lag1_adjusted_residual_std`, labeled `first-difference scale check: std * sqrt(1 - lag1)`, equal to `std * sqrt(1 - rho1)` with the implementation flooring the square-root input at zero. |
| Likely causes | A mismatched noise estimate, residual structure, or positively correlated sampling noise. The first-difference MAD estimator divides the difference scale by `sqrt(2)`; with positive correlated noise, that estimate shrinks by `sqrt(1 - rho1)`. Smooth model misfit, such as a missing broad component or residual background, also raises the residual `rho1`, so a high `rho1` does not by itself identify correlated noise. |
| Next look or reanalysis | Check the lag-1 value and residual plot. The adjusted value is a first-difference scale check: it shows whether the residual difference scale matches the first-difference noise estimate. It is compatible with correlated noise, smooth model misfit such as a missing broad component or residual background, or both, and cannot distinguish them. In a synthetic example, white noise plus an omitted broad peak 10 times the noise gave `std 3.59`, `rho1 0.92`, and adjusted value `0.99`. This is a diagnostic only, not a correction to the fit, noise estimate, covariance, or reported uncertainties. |
| Do not conclude | Do not silently replace the reported residual standard deviation or call the model corrected. |

### `residual_lag1_autocorrelation` , Residual autocorrelation

| Item | Analyst reference |
| --- | --- |
| Rule | Absolute lag-1 autocorrelation is greater than `0.30`. |
| Evidence in Step 4 | Record subject, `lag1_autocorrelation`, observed value, and allowed range `-0.30` to `0.30`. |
| Likely causes | Unmodelled structure, oversampled points relative to resolution, or correlated noise. |
| Next look or reanalysis | Inspect residual sequence and physical sampling resolution alongside the spectral model. |
| Do not conclude | Do not assume autocorrelation alone proves a missing peak. |

### `residual_max_abs` , Residual outlier

| Item | Analyst reference |
| --- | --- |
| Rule | Maximum absolute standardized residual is greater than `6.0`. |
| Evidence in Step 4 | Record subject, `max_abs_standardized_residual`, observed maximum, and upper limit `6.0`. |
| Likely causes | A spike, artifact, or an unmodelled local feature. |
| Next look or reanalysis | Inspect the specific residual location and the underlying native record. |
| Do not conclude | Do not assign the outlier to a new component without source-data review. |

### `unresolved_residual_peak` , Residual peak remains

| Item | Analyst reference |
| --- | --- |
| Rule | At least one positive or negative residual peak remains after filtering. A retained peak needs prominence divided by first-difference MAD noise at least `minimum_prominence_noise_ratio`, width within the profile minimum and maximum, and separation at least `minimum_separation_cm1` from stronger retained peaks. |
| Evidence in Step 4 | The residual plot and residual-peak count identify the affected record. |
| Likely causes | Unmodelled structure, a missing component, or an artifact. |
| Next look or reanalysis | Inspect the local residual shape and candidate evidence before changing component count. |
| Do not conclude | Do not equate a residual peak with a chemical assignment. |

### `residual_flags` , Residual diagnostics

| Item | Analyst reference |
| --- | --- |
| Rule | At least one detailed residual flag is present. It is a summary code with no independent numeric threshold. |
| Evidence in Step 4 | Open the detailed `residual_mean`, `residual_std`, `residual_lag1_autocorrelation`, or `residual_max_abs` evidence lines. |
| Likely causes | Any of the detailed residual conditions. |
| Next look or reanalysis | Use the detailed code and residual plot, not this summary alone, to decide what to inspect next. |
| Do not conclude | Do not treat the summary as a distinct additional defect. |

### `covariance_unavailable` , No uncertainty

| Item | Analyst reference |
| --- | --- |
| Rule | The per-record ordered covariance is unavailable. There is no separate numeric cutoff; a related assessment can carry `ill_conditioned_covariance` with the `1e12` condition limit. |
| Evidence in Step 4 | Result warning and covariance status. Inspect the associated covariance-condition evidence when present. |
| Likely causes | Singular, invalid, or rejected covariance after the fit. |
| Next look or reanalysis | Report uncertainty as unavailable and inspect the model's separation and conditioning. |
| Do not conclude | Do not convert unavailable uncertainty to zero uncertainty or use it in downstream weighting. |

## Opt-in reanalysis

These options change assessment computation or covariance judgement. They do
not accept a model, relabel components, or change the source data.

### 1. Extra search

- CLI: `--extra-search FACTOR`, with `FACTOR >= 2`, requires
  `--analysis-plan` and a distinct `--write-analysis-plan`. It cannot be
  combined with explicit decisions, replacement regions, `--fit-attempts`, or
  `--fit-maxfev`.
- Panel: use **Search further** before confirming any model decision. It
  doubles starts and the evaluation budget per start, so it is about 4x the
  total work.
- Effect: the input plan is preserved. The new assessment uses the same
  regions, `FACTOR` times the prior starts, and `FACTOR` times the prior
  evaluation budget. The sidecar comparison classifies every model as
  `improved`, `unchanged`, `worse`, or `not_comparable` by its negative twice
  log likelihood. A difference is unchanged within
  `1e-6 * max(1, abs(prior))`.

### 2. Column-scaled covariance conditioning

- CLI: `--covariance-conditioning column-scaled`.
- Panel: before assessment, set **Covariance judgement** to **Unit-free
  (column-scaled)**.
- Effect: rank and condition are judged on column-normalized parameters, with
  the result recorded in the audit. It can make a covariance available where
  raw conditioning does not. It does not make weak centers identifiable.

### 3. True-FWHM width parametrization

- CLI: `--width-parametrization fwhm`.
- Panel: before assessment, set **Width variable** to **True FWHM**.
- Effect: the optimizer varies true FWHM inside the profile's exact width
  range rather than using the enclosing internal-sigma bounds. The selection is
  recorded in the audit.

### CLI auto-confirm gate

The CLI automatic-confirm path blocks a recommended model carrying any of
these exact warning codes:
`multi_start_no_common_basin`, `multi_start_excess_center_spread`,
`multi_start_excess_fwhm_spread`, `component_identity_ambiguous`,
`ill_conditioned_covariance`, `active_parameter_bound`, and `near_crossing`.
They are optimization or identifiability warnings that require an explicit
analyst decision.

## Current v2 versus `ITERATIVE_FIT_RECOVERY.md`

`ITERATIVE_FIT_RECOVERY.md` documents the earlier multi-round recovery flow.
Current staged v2 performs one outer assessment round, regardless of the
legacy round ceiling. The Panel no longer offers retry or widen actions for a
new run, although a historical iterative-refit audit can still be viewed or
downloaded. For current v2, use extra search to repeat the fixed plan with
more starts and budget, then review its per-model comparison.
