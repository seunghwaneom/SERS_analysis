<!-- Adjudicated via Astra xhigh + Fable xhigh independent opinions, ChatGPT Pro assessment (chatgpt.com/c/6acdf0ca..., 2026-10-13T13:11Z), final Astra max judgment. Inputs: .omc/state/band-descriptor-decision-20261013/. -->

# Final decision: prospective CN band descriptor

Decision date: 2026-10-13.

**Choose `C(W_full, B_none)` as the single primary position descriptor, with area and the fixed sensitivity set below mandatory. It is a description of the intensity distribution in a specified interval, not a validated estimate of an individual vibrational frequency. The choice applies prospectively to new datasets; 4AB remains exploratory.**

The independent Astra opinion A, independent Fable opinion B, and actual saved ChatGPT Pro response were all present and read, in the requested order after `PACKET.md`. The Pro record identifies a response sent on 2026-10-13 at 13:11:07Z and captured at 14:12:21.040Z. This judgment uses that response, not a substitute assessment. The saved provenance was read; the live conversation was not reopened.

This completes the adjudication, not protocol-v2 implementation or scientific validation. Only this requested decision artifact is written.

## 1. Primary descriptor: exact definition and name

**Reporting name:** "Fixed-window CN-envelope centroid (signed arPLS-corrected intensity, 2200.0-2251.2 cm-1; no additional endpoint subtraction)".

The shorter table label may be `C_full, arPLS only`. `W_full` is an internal window name, not a claim that every physical CN tail is contained.

For this profile:

1. Fix the nominal interval to **[2200.0, 2251.2] cm-1, inclusive**, across all potentials and SPOTs. Do not recenter it on an observed maximum, fitted center, or centroid.
2. Use the native coordinates and native arPLS-corrected intensities supplied by the declared preprocessing procedure. `B_none` means **no additional residual-background subtraction**, not no background correction.
3. Preserve signed intensities. No negative-intensity clipping, smoothing, interpolation, resampling, padding to the nominal boundaries, or fallback to another descriptor.
4. For admitted native points `x_0 < ... < x_(n-1)`, use trapezoidal weights:

   ```text
   w_0     = (x_1 - x_0)/2
   w_i     = (x_(i+1) - x_(i-1))/2       for 0 < i < n-1
   w_(n-1) = (x_(n-1) - x_(n-2))/2

   A = sum_i w_i y_i
   C = x_0 + sum_i w_i (x_i - x_0) y_i / A
   ```

   The origin subtraction is numerical stabilization, not a change in the integration window. Integrate between the actual first and last native samples inside the nominal window; report both nominal and actual bounds.
5. Require at least two points, finite strictly ascending coordinates and finite intensities, and finite positive `A` for `C`. Preserve explicit unavailable reasons and counts. For the existing independent-input-noise conditional SE, require finite nonnegative native sigma values and use `g_i = w_i*(x_i-C)/A`, with `SE_C = sqrt(sum_i (g_i*sigma_i)^2)` for `B_none`. This does not propagate arPLS-estimation uncertainty. The current propagation routine also refuses nonfinite propagated results; retain that behavior. A positive denominator alone does not establish stability. Report `A` and its conditional SE alongside `C`, and flag an out-of-window signed centroid without clipping it.
6. **Prospective missing-support rule:** require the declared acquisition grid to cover the nominal interval and all expected native samples in that interval to be present and admitted. If an in-window sample is masked or missing, withhold the window's observables with an explicit support reason. Do not bridge the gap, sum disconnected fragments under the full-window label, or silently shrink the window. Ordinary nonuniform native spacing is allowed; native-index continuity and spacing are different facts. An independently complete inner window may still have secondary values, but cannot replace a missing primary.

Item 6 is a proposed v2 contract, **not current implementation behavior**. Preserve original native-grid indices and mask/coverage metadata to enforce it; implementation requires separate user authorization. V1 values remain unchanged. Choosing refusal avoids inventing signal across a missing interval and avoids redefining the primary as a varying-support centroid.

The observable-level background rule is exact. A complete v2 freeze must additionally enumerate the actual arPLS parameters, application domain, preprocessing order, and code/profile hashes. Those numerical settings were not established by the reviewed descriptor module and must not be invented or described merely as "defaults."

This choice adopts A and Pro's estimand: where the corrected intensity lies within a fixed interval. It avoids data-dependent threshold membership, but remains sensitive to truncation, background error, asymmetry, and unresolved intensity redistribution. Multiplying the entire corrected profile by a positive constant leaves this ratio unchanged; scaling a band against a fixed residual background need not.

## 2. Mandatory secondary and sensitivity set

### Fixed reporting grid

Retain the complete existing grid for this profile:

| Window | Bounds, cm-1 | Backgrounds | Required observables |
| --- | --- | --- | --- |
| `W_full` | [2200.0, 2251.2] | `B_none`, `B_endpoint` | `A`, `C`, `C_half`, `P` |
| `W_inner` | [2210.0, 2241.0] | `B_none`, `B_endpoint` | `A`, `C`, `C_half`, `P` |

`A` is the mandatory intensity companion, **not a second co-primary**. Preserve its native processed-intensity units times cm-1. `W_inner` is window sensitivity, not a certified pure core or a universally transferable window.

For `B_endpoint`, subtract the line through `(mean x, mean y)` of the first five and last five native points of that window. Use the same coordinates for both means and the line. Preserve the existing anchor algebra: fewer than five points is unavailable; exactly five also fails because the anchor means have no span. With strictly ascending coordinates, six or more can be evaluated. For six through nine points the anchor sets overlap; allow and explicitly record this v1 convention, and propagate the complete linear transformation rather than pretending the two anchor means are independent. The v2 complete-support rule applies before anchor selection.

### Fraction family

Add `C_f` for **f = 0.25, 0.50, 0.75 on W_full under both backgrounds**. The f = 0.50 result is the same `C_half` already in the grid, not another independent observation. This extension needs authorization.

For each background, select the first maximum in ascending native-coordinate order when maxima tie. Require a positive maximum. Starting there, select the maximal contiguous native-index run satisfying `y_i >= f * y_max`; do not interpolate threshold crossings, join separate runs, or select a different peak to obtain a preferred result. Apply the same native trapezoidal centroid calculation, with at least two selected points. Record boundary contact rather than treating the selected span as a measured FWHM.

Required diagnostics are the selected first/last native indices and coordinates, point count, maximum coordinate, ties, boundary contact, mask/coverage status, and unavailable reason. Show changes of selected bounds across the potential series; no new numerical exclusion threshold is adopted here. In noise characterization, reselect the maximum and run for every realization.

The fraction family describes sensitivity to selection and profile shape. Differences between its slopes are **not by themselves a diagnostic of asymmetry**, because pure translation on a native grid can also produce different responses.

### Curves, regressions, and comparisons

- The main result is the per-record `C(V)` curve, accompanied by `A(V)`, native corrected spectra, window boundaries, and endpoint lines. Show the observed points, actual support, and failures, not just a fitted slope.
- For every grid/fraction entry, publish per-record values and conditional SEs, per-SPOT curves, both slope summaries, and unavailable reasons. In particular, show `C_half(V)` and its selection changes so a linear slope does not conceal jumps.
- For v2, the default linear summary is **per-SPOT OLS with an intercept**. Also report WLS with an intercept and weights proportional to `1/SE^2`, labelled conditional on the stated SE model. Preserve all original 4AB WLS and OLS outputs; this decision does not retroactively designate a confirmatory 4AB analysis.
- Use finite eligible values and recorded potentials; WLS additionally requires finite positive SEs. Report record IDs, exclusion reasons, `n_ols`, `n_wls`, actual potential range, and residuals. A slope requires at least two distinct potentials; a two-record OLS slope has no residual-based SE. Do not automatically remove apparent outliers, replace failures, or change the potential range after inspection.
- For comparisons between definitions, show an additional **common-record-set OLS comparison** and the per-record differences versus potential. Keep ordinary all-eligible summaries too, clearly distinguished. Comparing WLS slopes alone confounds descriptor changes with weights and sometimes eligibility.
- Two descriptors from the same spectrum are correlated. Do not calculate uncertainty for their difference by adding their marginal variances as if independent. A joint propagation or resampling method would require an authorized, specified uncertainty extension.
- Retain `P` as a local-top diagnostic, including per-condition failure numerators/denominators and reasons. A switching argmax is not proof of a resolved doublet. The packet's 25/196 refers to 49 spectra times four conditions, not an established 13% failure rate for the primary condition.
- Retain the existing 4AB K=1 comparison table with the label **"different quantity"**. This does not require fitting a new K=1 model on every future dataset. No K=2 decomposition is required to compute the descriptors.
- A descriptive median and range of per-SPOT slopes may accompany the individual slopes, with the SPOT/electrode nesting stated. **No pooled SE or significance claim is authorized in this protocol.**

Within-SPOT mean-normalized area is optional, not a requirement or proof of cross-SPOT comparability. If included, freeze its denominator and missing-data policy, report the absolute area too, and do not use the normalization as an implicit calibration.

## 3. Resolution of the disagreements

### Primary choice

**A and Pro prevail over B:** select the fixed-window first moment, not `C_half`. Fixed support makes the descriptive estimand explicit and preserves wing redistribution rather than deciding in advance that it is nuisance. Neither small 4AB SEs nor agreement with a preferred slope sign justifies primary status.

B's core descriptor remains valuable, but its adaptive support is a substantive additional source of response and uncertainty. The claimed universal evaluability and 1:1 shift response are false for the current implementation. No claim that this precise estimator is a superior standard in another field is needed or accepted as evidence.

### Inner window and endpoint subtraction

**Adopt A's restricted interpretation and Pro's correction of B.** Endpoint subtraction is a fixed linear map `T` for fixed native coordinates. It annihilates an affine background exactly, but also removes any signal contribution represented by its endpoint chord. Thus inner/endpoint `C` is a truncated, chord-referenced descriptor, not necessarily a cleaner estimate of the original band's location.

B is right that signal can be removed. B's directional claim that the result is always attenuated toward zero is wrong. Pro supplied a counterexample, reproduced here by independent arithmetic using the stated definitions:

| Synthetic profile | Inner C shift response, no endpoint subtraction | Inner C shift response, endpoint subtraction |
| --- | --- | --- |
| Gaussian, FWHM 20 cm-1 | 0.704444 | 0.474052 |
| Quartic super-Gaussian, FWHM 40 cm-1 | 0.183292 | **-0.512823** |

These dimensionless responses used `x = -15.5, -15.0, ..., 15.5 cm-1`, the first/last-five-mean chord, and a central difference at translations of +/-0.00001 cm-1. The profiles were `exp(-ln(2) * (2*(x-delta)/FWHM)^p)`, with p = 2 and 4 respectively. Endpoint-subtracted areas at zero translation were positive, approximately 12.574 and 4.004, so the sign reversal does not rely on a refused nonpositive denominator.

This is a counterexample to a universal assertion, **not evidence that 4AB experiences that reversal**. Near-zero inner/endpoint slopes establish neither absence of a shift nor attenuation as the actual explanation.

### Native selection and C_half

**Pro's correction is adopted and source-checked.** `half_height_centroid` requires a positive maximum, but `_centroid` also requires at least two selected points. A positive narrow peak such as `[0, 1, 10, 1, 0]` selects one point and is unavailable.

For a sampled Gaussian with fixed selected indices and trapezoidal weights, differentiation gives:

```text
d C_selected / d delta = Var_selected(x) / sigma_Gaussian^2
```

Here the variance uses normalized weights proportional to `w_i*y_i` within the fixed selected run. There is no general identity with one. An independent arithmetic check of Pro's example, Gaussian sigma = 5 cm-1, grid -50 through 50 cm-1 at 1 cm-1 spacing, gives responses:

| Selection | Local response to translation |
| --- | --- |
| Full specified toy interval | 1.000000 |
| f = 0.25 | 0.601415 |
| f = 0.50 | 0.294190 |
| f = 0.75 | 0.119554 |

The same selected indices were retained on both sides of the +/-0.00001 cm-1 perturbation. When membership changes, additional discontinuities can occur. These are illustrative response coefficients, not corrections to apply to 4AB. A full-window centroid also lacks guaranteed unit translation response when signal is truncated.

Changing which top is highest need not change the selected run if both tops remain connected above threshold, but disconnected runs can switch. There is no general one-native-step bound on the response to residual background. A flat local top can also make `P` sensitive to a small tilt.

### Fraction family

**Adopt B's proposed f = 0.25/0.50/0.75 family and Pro's interpretive restriction.** It is mandatory sensitivity, not a test whose differing slopes uniquely identify shape change. Characterize finite-response curves, pixel phase, jumps, and refusal rates; one infinitesimal derivative is insufficient.

### Fixed numbers versus plan bounds

**Adopt A and Pro.** Freeze the numbers above for this profile, including the inner window as sensitivity. B is right that these numbers should not be copied universally. However, `plan.region_bounds` is not automatically prospective: bounds chosen from the new series' fits would still be data-dependent.

Other profiles need independently justified descriptor windows, chosen from appropriate reference/acquisition information and frozen before the new series is acquired. A plan may carry those fixed values, but may not silently derive or revise them from the analysis outcomes. Keeping this profile's inner window does not assert that it is ideally centered or physically privileged.

### OLS versus WLS

**Adopt Pro's prospective ordering while retaining both summaries requested by A and B.** OLS is the default descriptive slope so that incompletely characterized pointwise SEs do not determine primary weights. This is an analysis-policy choice, not a claim that OLS is statistically optimal or that its residual SE solves correlation, nonlinearity, or selection uncertainty.

WLS remains mandatory sensitivity, and its known-noise SE must remain distinct from the residual-based OLS SE. Existing 4AB results and their original status are preserved.

### Pooled SE and experimental units

**Adopt B's no-pooled-SE recommendation for this work, with Pro's qualification.** Seven SPOTs are not automatically seven independent electrodes. Between-SPOT dispersion and within-SPOT conditional SE concern different levels; their disagreement does not prove the propagation arithmetic wrong.

A separately justified experimental-unit definition and validated hierarchical analysis could support a future pooled estimate. Such a method is not implemented, validated, or authorized by this decision. Report individual slopes and descriptive dispersion now.

### Other overstatements that do not survive adjudication

- Neither a comparison that changes descriptor, window, and background simultaneously nor its WLS slope difference isolates a wing/background contribution. Make matched, common-support comparisons instead.
- Area is not generally invariant to width or asymmetry changes. Height normalization, area normalization, and finite-window loss matter. Nor does area alone identify coverage, enhancement, orientation, or population.
- The K=1 evidence supports shape/center confounding, not a uniquely established real-data cause. Do not turn "an asymmetry explanation can reproduce a result" into "the real cause has been proved."
- `k2-review-20261013/REVIEW.md` supports a conditional cohort-level two-term representation, not two identified physical modes or an invariant per-SPOT preference under every variant. Its section 6 explicitly records exceptions for SPOT A. The summed band's agreement with observables cannot identify its components.
- Historical shorthand such as "edge/tail/background driven, not band core" is too causal for the evidence. This decision uses "processing- and estimator-dependent" instead.

## 4. Exact final English label for 4AB

Use the following text as written:

> **Exploratory CN-band descriptor analysis of 4AB/Ag (7 SPOTs, 49 spectra; -0.6 to 0 V).** The primary-descriptor choice was made on 13 October 2026 after inspection of the 4AB descriptor results. It applies prospectively to new datasets only; 4AB is neither a prospective test nor independent validation of that choice.
>
> The potential dependence of descriptors calculated from native, arPLS-corrected spectra depends on the observable definition, window, and additional background treatment. In the previously reported WLS summaries, the full-window centroid and full-window half-height centroid with no additional endpoint subtraction had positive slopes, whereas the inner-window centroid after endpoint-line subtraction had slopes closer to zero. This disagreement establishes processing and estimator sensitivity; it does not establish the presence or absence of an individual vibrational-frequency shift, or uniquely attribute the observations to residual background, asymmetry, or redistribution among unresolved components.
>
> K=1 fitted centers cannot be interpreted independently of the shape assumptions, and most K=2 component correspondences and quantitative identities remain unverified. The descriptors and potential slopes reported here are descriptive summaries of the CN-band intensity distribution, not measurements of an individual CN vibrational-frequency shift, Stark tuning rates, or evidence identifying a chemical mechanism.
>
> Pointwise and WLS standard errors are conditional on the stated noise and local-propagation assumptions. C_half propagation holds the selected point set fixed, and the local parabola calculation does not account for switching the selected maximum. OLS slope standard errors are residual-based linear-model summaries. None of these is a validated total-uncertainty estimate covering selection changes, general correlated noise, arPLS-background uncertainty, wavenumber-calibration error, and between-sample variation. No significance claim is made. All original window/background variants, eligibility counts, and unavailable reasons are retained.

Protocol v1 describes its grid as fixed before calculation. This review read that declaration, but did not independently audit its timing against execution receipts. Consequently, the final label does not add a stronger verified-timestamp claim. Even a verified prior grid freeze would not make the later primary choice prospective for 4AB.

## 5. Protocol v2 freeze list and authorized follow-ups

### A. Decisions that can be frozen now

- The estimand and exact reporting name; `C` as the sole primary position descriptor, `A` mandatory secondary; descriptive rather than molecular-frequency interpretation.
- This profile's two numerical windows, no recentering, `B_none` primary, and the first/last-five-point endpoint sensitivity rule including overlap handling.
- Signed native trapezoidal computation, no clipping/resampling/smoothing, explicit minimum-point/nonpositive-area refusals, and no descriptor fallback.
- The conservative complete-support/mask-gap refusal rule in section 1. It is a contract to implement, not a claim about present code.
- The full grid, the six full-window fraction/background combinations, selection/tie/continuity rules, required diagnostics, and transparent failures.
- Record-level curves as primary reporting; prospective OLS-first/WLS-secondary summaries with intercepts, common-record comparisons, counts, and exclusions.
- No current pooled SE, significance, Stark-rate, physical-component, or mechanism claim; no silent replacement of historical results.
- The exact 4AB label and the rule that a complete future protocol and its hash precede acquisition of the new series.

These choices do not await a favorable 4AB number or require a "shape insensitivity" pass: the primary is intended to describe distribution changes, including shape changes.

### B. Required freeze information not supplied here

Before prospective use, record the actual arPLS lambda, convergence criterion, iteration limit, implementation/version, application range, and mask/despike/other preprocessing order; noise-estimation procedure; native coordinate and calibration provenance; and profile/plan/source bindings. Reading `band_observables.py` verifies its consumption of supplied corrected arrays, not these upstream settings.

Also fix the planned potential range and sequence, independent sample/electrode counts, SPOT nesting, repeat/return-sweep policy, waiting/acquisition timing, and wavenumber-reference policy. Do not infer this future design from the seven existing SPOTs. These are metadata/design decisions, not quantities that a synthetic study can establish on the user's behalf.

### C. What requires characterization before a validated v2 release

The descriptor definition is decided now. Its quantitative response envelope, denominator-stability interpretation, and uncertainty performance remain unvalidated. A complete v2 release must not claim those properties until the following separately authorized work has been specified and completed:

1. **Operator characterization on authorized native grids and masks.** Evaluate analytic signals directly at native coordinates, without shifting measured spectra by interpolation. Include zero/positive/negative translation, sub-step and multi-step translations and starting pixel phase; symmetric width changes at fixed area and separately fixed height; explicitly defined asymmetry changes; fixed-center, fixed-total-area two-component ratio changes, including close and wider separations; constant and linear residual backgrounds of both signs; intensity scaling with and without fixed residual background; and a bounded set of interactions. Include signed low-area, mask-gap, edge, tie, one-point-run, and disconnected-run cases.
2. **Full-pipeline characterization.** Generate raw-level signal, background, and specified noise; run the frozen preprocessing/arPLS, masks, noise estimation, descriptors, and regressions. Recompute adaptive selection for every realization. Distinguish independent noise from specified correlation, shared calibration, and between-potential effects where those are part of the intended claim. An operator-only check cannot establish preprocessing performance.
3. Report finite response curves as well as local coefficients, native-selection jumps, actual support, evaluability, denominator behavior, and repeated-noise dispersion versus the claimed conditional SEs. Any interval-coverage claim needs an explicitly specified interval construction; do not silently turn SE reporting into a new uncertainty method.

Freeze generators, parameter ranges, seeds, repetitions, reported quantities, numerical verification tolerances, and any acceptance criteria **before** that characterization's results are examined. Numerical settings and acceptance bounds are not invented here. If development characterization is needed to design a stability gate or uncertainty method, label that stage developmental, then freeze the revision before a separate prospective confirmation. Do not revise a criterion after seeing its confirmation results and still call that same test confirmatory.

The characterization must delimit interpretation, not pick whichever estimator makes 4AB positive or zero, retrospectively correct its slopes with a toy response coefficient, or establish a unique cause of its disagreement. No current holdout may be opened and no existing validation root may be overwritten.

### D. Code/report changes requiring a new user authorization

No changes below are implemented by this decision:

- Preserve native-grid indices and coverage/mask metadata before filtering; enforce complete-window support; prevent trapezoids, threshold runs, and five-point neighborhoods from crossing mask gaps. Emit explicit support refusal reasons and actual sampled bounds.
- Add the fraction parameter with exactly the frozen fractions and preserve f = 0.50 as the same calculation; expose selection bounds, counts, ties, maximum location, boundary contact, and anchor membership.
- Extend serialization/reporting for those diagnostics, common-record OLS comparisons, condition-specific `P` failures, and denominator/out-of-window flags. Preserve v1 replay and immutable original values under explicit protocol-version binding.
- Bind and display the actual preprocessing/noise provenance; implement the separately approved characterization harness and any later approved stability or uncertainty method.
- Add focused tests at the repository's existing behavior seams for these changed contracts, including masked middle points, exact ties, one-point runs, disconnected maxima, anchor overlap, small/nonpositive area, boundary cases, and slope eligibility. Prose itself needs no wording-pinning test.

After authorization, implementation must be checked against the real loader-to-report path, not only isolated formulas. This document does not assert that those extensions already exist.

## 6. Source checks, remaining uncertainty, and verification requirements

The following code claims were checked by reading the local `sers_core/band_observables.py`; these are fresh source checks, not inherited test results:

| Claim checked | Location and finding |
| --- | --- |
| Fixed grid, not dynamically obtained plan bounds | Lines 14-16 and 190-192 hard-code the two windows and both backgrounds and use inclusive coordinate tests. |
| Native trapezoidal and signed centroid calculation | Lines 43-49 and 80-105 implement weights, centered numerator, at least two points, and positive area. No negative-intensity clipping or stability threshold is present. |
| C_half is not always evaluable | Lines 108-125 select the half-height run; lines 84-85 refuse fewer than two points. |
| Selection is data-dependent but SE fixes selection | Lines 116-125 choose argmax/run and pass fixed indices to the gradient calculation at 94-96. |
| Endpoint noise is propagated, not omitted | Lines 160-174 return `T`; lines 52-65 use `T.T @ gradient`, including anchor-noise covariance under the independent input-noise model. |
| Endpoint anchor count/overlap | Lines 164-171 refuse fewer than five/no mean span and allow overlapping five-point groups when the means differ. |
| Mask-gap issue is real | Lines 185-192 filter `x`, `y`, and sigma before observables. No original index is passed onward. Lines 43-49 integrate across surviving coordinate gaps, and lines 121-124 treat adjacent filtered elements as contiguous. |
| Current per-record output lacks proposed support diagnostics | Lines 201-214 retain nominal bounds and total selected count plus values/reasons, not selected-run bounds, anchor membership, or original native indices. |
| P selection and uncertainty limitations | Lines 128-157 use five points around the selected maximum, unweighted least-squares coefficients, curvature/span checks, and propagated input noise; maximum switching is not propagated. |
| Loader context consumption | Lines 219-246 consume corrected intensities, sigma, fit masks, and stored SPOT/potential identities. They do not establish the upstream arPLS configuration. |
| OLS/WLS are distinct and already both available | Lines 249-287 implement slopes with intercept: known-noise WLS SE versus residual OLS SE; two-record OLS has no SE. Lines 290-336 retain separate eligibility counts and excluded IDs. |
| Existing model-center comparison is not an equivalence claim | Lines 340-384 emit the explicit label `different quantity`. |

The two mathematical counterexamples in section 3 were independently recalculated in memory from their definitions. They are arithmetic checks of the supplied arguments, not a run of repository tests, the proposed synthetic validation, or the real 4AB pipeline.

The unresolved scientific questions are whether the nominated window adequately represents the intended distribution across future samples; how uncertain backgrounds, masks, discretization, small signed area, and preprocessing affect it; how much selection and correlation invalidate a local SE interpretation; and which physical changes produced 4AB. The current evidence does not uniquely answer those questions. Pure translation, changing shape, unresolved populations, residual background, and intensity/background interactions are not identifiable simply by choosing one scalar descriptor.

The 4AB numerical evidence, protocol-v1 claims, and K=2 conclusions remain historical evidence from `PACKET.md`, `.omc/state/band-observables-20261013/PROTOCOL.md`, and the inspected summary/conclusion sections of `.omc/state/k2-review-20261013/REVIEW.md`. No raw spectra, fit artifacts, preprocessing run, hypothesis tests, or holdout were newly analyzed. The identifiability study was not independently rerun.

Before a prospective release, require the metadata/design freeze, authorized implementation, focused deterministic tests, both preregistered characterization stages, and one observable loader-to-report exercise with the versioned settings and unavailable reasons visible. A new independent dataset under the frozen protocol would support prospective use of the descriptive estimand; a claim of actual vibrational shift or Stark tuning would still require its own validated method.

**Status separation**

- `software_status = READ_ONLY_SOURCE_VERIFIED; DECISION_ARTIFACT_ONLY`. Evidence: the source audit above and this file. No product code changed; no repository build/test suite or GUI run was needed or performed for this prose judgment. Proposed v2 implementation remains unverified and unimplemented.
- `scientific_status = PROSPECTIVE_DESCRIPTOR_DECIDED; V2_VALIDATION_PENDING; 4AB_EXPLORATORY`. Evidence: this decision and the supplied assessments. Arithmetic checks are fresh; real-data findings are historical, not rerun.
- `native_gui_status = NOT_EXERCISED`. No Panel/Tk behavior changed or acceptance claimed.

The parent session owns any global handoff update. The open user decision is whether to authorize the scoped v2 metadata/design freeze, implementation, and preregistered characterization. Nothing in this adjudication authorizes that follow-up automatically.
