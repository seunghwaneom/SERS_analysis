# Frozen protocol v2: CN band descriptor

Frozen 2026-10-13. This protocol defines a prospective descriptive CN-band
observable for new datasets. It does not validate an individual vibrational
frequency, a Stark tuning rate, a mechanism, or a total uncertainty model.

The binding decision is
[`docs/decisions/2026-10-13-band-descriptor.md`](../decisions/2026-10-13-band-descriptor.md).
The prior record is
[`v1`](../../.omc/state/band-observables-20261013/PROTOCOL.md). The separate
[v2 characterization pre-registration](band-descriptor-v2-characterization.md)
defines descriptive characterization stages only.

## 1. Estimand and exact reporting name

**Reporting name:** "Fixed-window CN-envelope centroid (signed arPLS-corrected intensity, 2200.0-2251.2 cm-1; no additional endpoint subtraction)".

The shorter table label is `C_full, no additional endpoint subtraction`. This
means after the declared preprocessing (despike, endpoint leveling, context
arPLS); no additional endpoint subtraction at the descriptor stage. `W_full`
is an internal window name. It does not claim that every physical CN tail is
contained.

The sole primary position descriptor is `C(W_full, B_none)`. It describes where
the corrected intensity lies within a specified fixed interval. It is not an
estimate of an individual vibrational frequency.

`A` is the mandatory intensity companion. It is not a second co-primary
position descriptor.

## 2. Per-record descriptor definition

### Fixed reporting grid

| Window | Nominal bounds, cm-1 | Backgrounds | Required observables |
| --- | --- | --- | --- |
| `W_full` | [2200.0, 2251.2], inclusive | `B_none`, `B_endpoint` | `A`, `C`, `C_half`, `P` |
| `W_inner` | [2210.0, 2241.0], inclusive | `B_none`, `B_endpoint` | `A`, `C`, `C_half`, `P` |

Do not recenter either window on an observed maximum, fitted center, or
centroid. `W_inner` is window sensitivity. It is not a certified pure core or
a replacement for an unavailable primary value.

`B_none` means after the declared preprocessing (despike, endpoint leveling,
context arPLS); no additional endpoint subtraction at the descriptor stage.
It does not mean that no background correction occurred. `B_endpoint` is the
mandatory residual background sensitivity calculation defined below.

### Native signed trapezoidal calculation

Use native coordinates and the declared arPLS-corrected native intensities.
Do not clip negative intensities, smooth, interpolate, resample, pad to a
nominal boundary, or substitute another descriptor.

For admitted native points `x_0 < ... < x_(n-1)` in a window, use:

```text
w_0     = (x_1 - x_0)/2
w_i     = (x_(i+1) - x_(i-1))/2       for 0 < i < n-1
w_(n-1) = (x_(n-1) - x_(n-2))/2

A = sum_i w_i y_i
C = x_0 + sum_i w_i (x_i - x_0) y_i / A
```

The origin subtraction is numerical stabilization only. It does not change the
integration window. Integrate between the actual first and last admitted native
samples inside the nominal window. Report the nominal bounds and those actual
sampled bounds.

`C` requires at least two native points, finite strictly ascending coordinates,
finite intensities, and finite positive `A`. Preserve the explicit unavailable
reason and counts. A positive denominator is not a stability finding. Flag a
signed centroid outside the nominal window without clipping it.

For the existing independent-input-noise conditional standard error, require
finite nonnegative native sigma values and use:

```text
g_i = w_i * (x_i - C) / A
SE_C = sqrt(sum_i (g_i * sigma_i)^2)
```

This `B_none` calculation does not propagate arPLS-estimation uncertainty.
Refuse nonfinite propagated results. Report `A` and its conditional standard
error alongside `C`.

### Complete support rule

The declared acquisition grid must cover the complete nominal window. Every
expected native sample inside that window must be present and admitted. If an
in-window sample is masked or missing, withhold all observables for that window
with an explicit support reason.

Both the declared acquisition grid and its native-index binding are required.
If either is absent, report `support_status = unknown` and withhold window
observables with reason `acquisition_grid_unbound`. Observed coordinates alone
do not establish complete acquisition support.

Do not bridge a gap, add disconnected fragments under a full-window label,
silently shrink a window, or replace an unavailable primary result with an
inner-window result. Ordinary nonuniform native spacing is allowed. Native-index
continuity and spacing are different facts.

The implementation must preserve original native-grid indices plus
mask and coverage metadata so this rule can be enforced. This is a v2 contract,
not a claim about current v1 behavior. V1 values remain unchanged.

### Endpoint sensitivity background

For `B_endpoint`, subtract the line through `(mean x, mean y)` of the first
five and last five native points in the window. Use the same coordinates for
both means and for the line.

Fewer than five points is unavailable. Exactly five points also fails because
the two anchor means have no span. Six or more points can be evaluated. For six
through nine points, the anchor sets overlap. Allow that v1 convention and
record it explicitly. Propagate the complete linear transformation, including
the shared anchor noise, rather than treating the two means as independent.

The complete-support rule applies before anchor selection.

### Fraction family

For `W_full` under both `B_none` and `B_endpoint`, report `C_f` for
`f = 0.25`, `0.50`, and `0.75`. `C_0.50` is the existing `C_half` calculation,
not an independent observation.

For each background:

1. Select the first maximum in ascending native-coordinate order when maxima
   tie.
2. Require a positive maximum.
3. Starting from that maximum, select the maximal contiguous native-index run
   satisfying `y_i >= f * y_max`.
4. Do not interpolate threshold crossings, join separate runs, or select a
   different peak to obtain a preferred result.
5. Apply the same native trapezoidal centroid calculation to that run. At least
   two selected points are required.

Record the first and last selected native indices and coordinates, selected
point count, maximum coordinate, ties, boundary contact, mask and coverage
status, and unavailable reason. Show changes in selected bounds across the
potential series. No numerical exclusion threshold is added here.

During characterization, reselect the maximum and contiguous run for every
realization.

### P diagnostic and area

`P` remains a local-top diagnostic. Calculate it as the vertex of an unweighted
least-squares parabola fitted to five native points centered on the selected
highest point. Preserve failures for fewer than five points, a maximum near a
window edge, rank deficiency, nonnegative curvature, and a vertex outside the
five-point span.

A switching argmax is not evidence of a resolved doublet. Report
per-condition `P` failure numerators, denominators, and reasons.

`A` is the signed native processed-intensity area. Its units are native
processed-intensity units times cm-1. Area is mandatory beside `C`; it is not
evidence of coverage, enhancement, orientation, population, or a physical
component identity.

Within-SPOT mean-normalized area is optional. If it is reported, freeze the
denominator and missing-data policy, show absolute `A` as well, and do not use
normalization as implicit calibration.

## 3. Curves, regression, and comparison reporting

The primary result is the per-record `C(V)` curve for `C(W_full, B_none)`.
Accompany it with `A(V)`, the native corrected spectra, nominal and actual
support bounds, endpoint lines where applicable, and failures. Do not show only
a fitted slope.

For every fixed-grid and fraction-family entry, publish per-record values and
conditional standard errors, per-SPOT curves, both slope summaries, and
unavailable reasons. Show `C_half(V)` and its selection changes so that a
linear slope cannot conceal jumps.

Use a per-SPOT linear model with an intercept:

1. OLS is the default descriptive slope summary.
2. WLS is mandatory sensitivity reporting, with an intercept and weights
   proportional to `1/SE^2`. Label WLS as conditional on the stated standard
   error model.
3. OLS uses finite eligible values and recorded potentials. WLS additionally
   requires finite positive standard errors.
4. Report record IDs, exclusion reasons, `n_ols`, `n_wls`, actual potential
   range, and residuals.
5. A slope requires at least two distinct potentials. A two-record OLS slope
   has no residual-based standard error.
6. Do not automatically remove apparent outliers, replace failures, or change
   the potential range after inspection.

Keep the original 4AB OLS and WLS outputs. This protocol does not retroactively
make them confirmatory.

For comparisons between descriptor definitions, publish an additional
common-record-set OLS comparison and per-record differences versus potential.
Keep ordinary all-eligible summaries as well, with the two populations clearly
distinguished. Comparing WLS slopes alone can confound descriptor changes with
weights and eligibility.

Two descriptors from the same spectrum are correlated. Do not compute
uncertainty for their difference by adding marginal variances as if they were
independent. A joint propagation or resampling method needs separate
authorization and specification.

Retain the K=1 comparison table with the exact label **"different quantity"**.
No K=2 decomposition is needed to calculate these descriptors.

A descriptive median and range of per-SPOT slopes may accompany individual
slopes if the SPOT and electrode nesting is stated. No pooled standard error or
significance claim is authorized in this protocol.

## 4. Frozen preprocessing provenance

The values below are copied from
`.omc/state/noise-review-20261013/lead/default-plan.json`. Paths use JSONPath
notation. The plan's provenance is bound to this protocol. Do not replace an
absent value with a default or a later implementation choice.

| Item | Frozen value | JSON path in `default-plan.json` |
| --- | --- | --- |
| Baseline method | `arpls` | `$.acquisition_profile.discovery.baseline.method` |
| Baseline provider | `pybaselines` | `$.acquisition_profile.discovery.baseline.provider` |
| Provider version | `1.2.1` | `$.acquisition_profile.discovery.baseline.provider_version` |
| arPLS lambda | `100000.0` | `$.acquisition_profile.discovery.baseline.parameters.lam` |
| arPLS difference order | `2` | `$.acquisition_profile.discovery.baseline.parameters.diff_order` |
| arPLS maximum iterations | `30` | `$.acquisition_profile.discovery.baseline.parameters.max_iter` |
| arPLS tolerance | `1e-06` | `$.acquisition_profile.discovery.baseline.parameters.tol` |
| Baseline context pad, cm-1 | `25.0` | `$.acquisition_profile.discovery.baseline.context_pad_cm1` |
| Irregular-grid policy | `uniform_baseline_interpolation` | `$.acquisition_profile.discovery.baseline.irregular_grid_policy` |
| Despike algorithm | `guarded_modified_z_aggregate_edges/v2` | `$.preprocessing_provenance.despike.algorithm` |
| Despike threshold | `8.0` | `$.preprocessing_provenance.despike.threshold` |
| Despike maximum passes | `3` | `$.preprocessing_provenance.despike.max_passes` |
| Despike maximum width, cm-1 | `2.0` | `$.preprocessing_provenance.despike.max_width_cm1` |
| Normalization | `none` | `$.preprocessing_provenance.normalization` |
| Full-range preprocessing order | `sort_native_full_range`, `despike_full_range`, `endpoint_level_full_range`, `optional_normalization_full_range` | `$.preprocessing_provenance.processing_order` |
| Discovery signal policy | `full_range_despike_endpoint_level_then_background/v2` | `$.preprocessing_provenance.discovery_execution.signal_policy` |
| Discovery processing order | `sort_native_full_range`, `despike_full_range`, `endpoint_level_full_range`, `optional_normalization_full_range`, `baseline_correct_context`, `first_difference_mad_noise`, `detect_peaks`, `filter_width_and_support`, `aggregate_candidates`, `baseline_challengers` | `$.preprocessing_provenance.discovery_execution.processing_order` |
| Record-noise estimator | `first_difference_mad_div_sqrt2/v1` | `$.preprocessing_provenance.discovery_execution.primary_records[*].noise.estimator` |
| Record-noise formula | `max(1.4826 * median(abs(diff(corrected_search) - median(diff(corrected_search)))) / sqrt(2.0), float64_eps)` | `$.preprocessing_provenance.discovery_execution.primary_records[*].noise.formula` |
| Fitting likelihood | `estimated_noise_gaussian` | `$.preprocessing_provenance.fitting.likelihood` |
| Profile ID | `nir-cn-v1@63636fb98463` | `$.preprocessing_provenance.profile_id` |
| Profile SHA-256 | `63636fb98463a654e4e9771e7f801e549c001930e9cbc432381fba596c59a0b6` | `$.preprocessing_provenance.profile_sha256` |
| Plan content SHA-256 | `f8e244ffd4f797db1074af022847355e8ea1a4125a16894c48432e90eddbac13` | `$.content_sha256` |

The per-record estimator is implemented by
`sers_core/preprocess.py:first_difference_mad_sigma`. It takes the MAD of
first differences around their median, scales by `1.4826 / sqrt(2)`, and
applies the implementation's floating-point precision floor. The plan records
the estimator name and formula above for every primary record.

### Mask policy and descriptor support

**Parent-plan mask policy:** `absent_as_explicit_serialized_field`. The
historical plan has no explicit mask-policy field; it is not rewritten or
rehashed to add one.

**Reconstructed mask policy:** `staged_region_inclusive_bounds_min_points`,
version `1`. The rule comes from
`sers_core.pipeline._build_staged_region_input` at commit `6bc1cb1`:

```text
active_mask = (region.lower <= x_context) & (x_context <= region.upper)
if count_nonzero(active_mask) < acquisition_profile.region_search.minimum_region_points:
    active_mask = all False
```

These are inclusive selected-region bounds on the context grid, not bounds
inferred from descriptor values. The frozen selected-region bounds are
`[2200.0, 2251.2197]` cm-1 at `$.selected_regions[0].bounds_cm1`. The plan value
of `minimum_region_points` is **6**, at
`$.acquisition_profile.region_search.minimum_region_points` in
`.omc/state/noise-review-20261013/lead/default-plan.json`. The sidecar reads this
minimum from the loaded plan, rather than substituting a descriptor default.

**Descriptor support policy:** `complete_nominal_window_required`. Any masked
or missing sample in the nominal reporting window withholds all window
observables. An undeclared acquisition grid or absent native-index binding
also withholds them with `acquisition_grid_unbound` and support status
`unknown`. There is no gap bridging and no primary fallback.

The v2 payload and manifest carry the same `mask_policy` block: policy ID and
version; selected-region bounds and plan-derived minimum; generator
module/function and SHA-256 of `sers_core/pipeline.py`; and the historical
parent-plan field status. Each record binds the declared acquisition grid,
context native indices, and active mask by SHA-256, and records masked indices,
missing indices, per-window support status, and withholding reasons.
Masked indices cover context samples on the acquisition grid; missing indices
cover absent samples or non-finite admitted intensities in reporting windows.
Hashes use ascending-grid little-endian float64 bytes, context-index
little-endian int64 bytes, and context-mask uint8 bytes (False = 0, True = 1),
respectively. Absent grid/index bindings have null hashes, not inferred
complete-support identities. This sidecar reconstruction does not modify the
historical plan or the v1 path.

## 5. Experiment-design fields supplied by the user

Do not infer these fields from the seven 4AB SPOTs or from a characterization
result. Each field must be supplied before acquisition.

Recommendations below are proposals from section 4 of the supplied ChatGPT
Pro review, not confirmed acquisition settings, universal sample-size minima,
or new scientific acceptance criteria. The required entries remain open.

| Field | Required entry before acquisition | Recommended default (ChatGPT Pro, 2026-10-14; pending user confirmation) |
| --- | --- | --- |
| Planned potential range and sequence | **TO BE SUPPLIED BY THE USER BEFORE ACQUISITION** | First comparison: seven levels -0.6, -0.5, -0.4, -0.3, -0.2, -0.1, 0.0 V, conditional on the same reference scale and a confirmed reversible, stable electrochemical range. Freeze a random permutation P and its reverse P[::-1] as two blocks; record each electrode's seed and actual sequence. |
| Reference electrode record | **TO BE SUPPLIED BY THE USER BEFORE ACQUISITION** | Record electrode type, internal-solution concentration, junction, temperature, and reference-check date; do not record only "V". |
| Independent sample and electrode counts | **TO BE SUPPLIED BY THE USER BEFORE ACQUISITION** | 3 independent electrodes for the minimum pilot, 5 if resources allow; record independent preparation and surface-treatment units, without claiming sufficient statistical power. |
| SPOT nesting | **TO BE SUPPLIED BY THE USER BEFORE ACQUISITION** | 3 fixed SPOTs per electrode, minimum 2; SPOTs are nested positions, not independent electrodes. |
| Repeat and return-sweep policy | **TO BE SUPPLIED BY THE USER BEFORE ACQUISITION** | 2 visits to each potential per electrode using P then its reverse; include a separate fixed-SPOT monotone upward/downward pilot for hysteresis. Freeze the main sequence after the pilot if random jumps do not settle. |
| Technical frames | **TO BE SUPPLIED BY THE USER BEFORE ACQUISITION** | 3 independently saved frames per SPOT and potential visit, minimum 2; retain individual frames, not only an instrument-averaged spectrum. |
| Waiting and acquisition timing | **TO BE SUPPLIED BY THE USER BEFORE ACQUISITION** | Start the pilot at 60 s; compare 30/60/120/300 s to fix one common waiting policy before the main acquisition, using current and spectral behavior. |
| SPOT measurement order | **TO BE SUPPLIED BY THE USER BEFORE ACQUISITION** | Rotate ABC, BCA, CAB across potential visits; retain the shared electrode potential history and timestamps. |
| Wavenumber reference policy | **TO BE SUPPLIED BY THE USER BEFORE ACQUISITION** | Measure an independent external wavenumber reference before and after each potential block; recheck after laser, grating, or optical-path changes and record calibration applicability to the CN range. |
| Acquisition records | **TO BE SUPPLIED BY THE USER BEFORE ACQUISITION** | Record start/end timestamps, actual potential/current, cumulative laser exposure, SPOT coordinates, temperature, electrode ID, and preparation batch ID. |
| iR and reference placement | **TO BE SUPPLIED BY THE USER BEFORE ACQUISITION** | Record reference-electrode placement, whether uncompensated resistance R_u was measured, and the iR correction policy; do not invent a compensation percentage. |

## 6. Versioning and change policy

Record this protocol's hash before acquiring the first spectrum in a new
series. Bind that recorded hash to the acquisition and analysis record.

Any change to the estimand, reporting name, fixed windows, background rule,
native calculation, refusal logic, complete-support rule, fraction family,
preprocessing provenance, planned experiment design, or reporting rule needs a
new protocol version and a new pre-acquisition protocol hash.

Preserve v1 results as v1. Do not silently recalculate, relabel, or overwrite
them as v2 results.

The linked
[v2 characterization pre-registration](band-descriptor-v2-characterization.md)
is part of the frozen record. Its Stage 1 operator characterization and Stage 2
context-only raw synthetic pipeline outputs are descriptive only; see
[characterization addendum 1](band-descriptor-v2-characterization-addendum-1.md)
for the preprocessing-range and registered-RMSE clarification. They have no
pass/fail or acceptance criterion, do not choose a descriptor, do not correct
4AB values, and do not validate a mechanism or uncertainty claim.

## 7. Exact exploratory label for 4AB

> **Exploratory CN-band descriptor analysis of 4AB/Ag (7 SPOTs, 49 spectra; -0.6 to 0 V).** The primary-descriptor choice was made on 13 October 2026 after inspection of the 4AB descriptor results. It applies prospectively to new datasets only; 4AB is neither a prospective test nor independent validation of that choice.
>
> The potential dependence of descriptors calculated from native, arPLS-corrected spectra depends on the observable definition, window, and additional background treatment. In the previously reported WLS summaries, the full-window centroid and full-window half-height centroid with no additional endpoint subtraction had positive slopes, whereas the inner-window centroid after endpoint-line subtraction had slopes closer to zero. This disagreement establishes processing and estimator sensitivity; it does not establish the presence or absence of an individual vibrational-frequency shift, or uniquely attribute the observations to residual background, asymmetry, or redistribution among unresolved components.
>
> K=1 fitted centers cannot be interpreted independently of the shape assumptions, and most K=2 component correspondences and quantitative identities remain unverified. The descriptors and potential slopes reported here are descriptive summaries of the CN-band intensity distribution, not measurements of an individual CN vibrational-frequency shift, Stark tuning rates, or evidence identifying a chemical mechanism.
>
> Pointwise and WLS standard errors are conditional on the stated noise and local-propagation assumptions. C_half propagation holds the selected point set fixed, and the local parabola calculation does not account for switching the selected maximum. OLS slope standard errors are residual-based linear-model summaries. None of these is a validated total-uncertainty estimate covering selection changes, general correlated noise, arPLS-background uncertainty, wavenumber-calibration error, and between-sample variation. No significance claim is made. All original window/background variants, eligibility counts, and unavailable reasons are retained.
