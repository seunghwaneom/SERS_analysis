# NIR arPLS pseudo-convergence validation-1

Status: frozen by the commit that adds this file, before any convergence, cap or window-stability result is computed
for the cohorts below. Revised after a ChatGPT Pro review
(`.omc/state/pro-pseudo-convergence-review-20261015/pro-answer.txt`).

## Nature of the study

An analysis plan for existing data, fixed before the convergence, iteration-cap and window-stability results of the
cohorts below were computed. The data were acquired on 2026-08-26 and some were used in other analyses (disclosed
below). The study evaluates whether a candidate label, decided only from the arPLS trace up to a cap, predicts
agreement of C and A with a later finite tol=0 trace. Observed counts describe this fixed benchmark only; they are
not a general reliability estimate and do not approve any product use or default change.

Design background (seen data; not part of this study): on 20260826 Ag/4AB (49 records) 28 records stopped at the plan
cap of 30, five never met tol in 2000 iterations and showed exactly repeating weight cycles (lags 2, 3, 7), and the
product's `bounded_output_stability/v1` compares only the cap-200 and cap-400 outputs, which can land on the same
cycle phase (`.omc/state/nir-arpls-cap-ladder-20261015/REPORT.md`).

## Cohorts (fixed; read only)

Under `D:/Google/KAIST/_CCM/SERS/NIR/20260826/`: `Au/4AB` (45 .asc; 5 SPOTs x 9 potentials -0.4..+0.4 V),
`Ag/CPA` (35; 5 x 7, -0.6..0.0 V), `Au/CPA` (45; 5 x 9, -0.4..+0.4 V). 125 records, each cohort analysed separately
with pooled counts in addition. No cohort is added, replaced or dropped after results are seen.

Prior use disclosure: `Ag/CPA` went through the CPA reviewed-A flow and Panel reviews (spectra, fits, components,
warnings were seen; 2026-10-01 package, 2026-10-11 review). `Au/4AB` was used in earlier visualization work (spectra
seen). No prior use of `Au/CPA` was found in the project notes. None of the three cohorts was used in any arPLS
convergence, cap or window diagnostic. The sealed corpus `artifacts/nir-publication/` is not accessed.

## Fixed processing (no plan generation, no region selection)

Configuration template: the frozen Ag/4AB plan `.omc/state/noise-review-20261013/lead/default-plan.json`
(sha256 67734d991f751521435ec4d157944c01efffc77438af1622c2a247ddf440a312), read only. From it, unchanged: acquisition
profile and its baseline spec (arPLS, pybaselines 1.2.1, lam 1e5, diff_order 2, tol 1e-6, context pad 25 cm-1,
maximum_spacing_ratio 1.05, irregular_grid_policy uniform_baseline_interpolation; no output-stability parameters),
preprocessing provenance (native sort; guarded despike threshold 8, max 3 passes, width 2 cm-1; endpoint leveling
fraction 0.02; no normalization), and the region object `region-2cb1df23e41c`, whose stored bounds fix the CN
interval (approximately 2200.0-2251.22 cm-1; the exact stored values are copied into the config snapshot). For each
cohort only the candidate record list is replaced by that cohort's admitted records (sorted as the staged loader
sorts them). Records are prepared by the unchanged `_prepare_staged_working_records` and region inputs by the
unchanged `_build_staged_region_input`. No peak-model recommendation, fit success or AICc state selects any region,
record or cohort. A record whose fit support for the fixed interval is below the profile minimum, or whose context
has fewer than 2 points, is reported `not_applicable` with its reason, never silently excluded.

A config snapshot is written before any trace: repository commit SHA, full argv, the template plan hash, the copied
profile/baseline/preprocessing values, region bounds, package versions (numpy, scipy, pybaselines), and the
admitted record list with raw-file sha256 per cohort.

## Trace (one arPLS run per record)

Installed pybaselines 1.2.1 arPLS with tol 0 and max_iter 2000 through the read-only trace adapter
(`scripts/band_v2_identifiability.FollowupTraceProvider`): every baseline b_k, 0-based k = 0..2000, on the provider
grid, mapped to the native grid as the provider does. Exactly one arPLS run is captured: the template profile has no
output-stability parameters, so the product comparison call cannot run inside the trace; a trace whose baseline
count differs from 2001 is a capture failure (never truncated or repaired). Capture check: the final traced baseline
equals an unwrapped installed arPLS tol=0 call bit for bit. Records run sequentially (or in separate processes);
resumption is at record boundaries; an interrupted record is recomputed from its inputs.

k_hit = first k with tol_history[k] < 1e-6 (none if never). Cap-m output index k_m = min(k_hit, m); for m in
{100, 200, 400} the reconstruction is checked against direct installed arPLS calls (baseline and tol_history bit for
bit). Descriptors: the 21 v2.1 descriptors (`scripts.band_v2_identifiability.DESCRIPTORS`) via
`sers_core.band_observables.evaluate_record(protocol_version="v2.1")` at every k, native coordinates, fixed fit mask.
C/W_full/B_none is the primary location descriptor; A/W_full/B_none is the required intensity companion.

## Label at the primary cap m = 200 (prefix only)

The label is decided and stored using only the raw data, the fixed configuration and trace indices 0..m. Nothing
after index m (later tol passes, degenerate exits, descriptor refusals, late outputs) is used to decide, change or
delete it.

- sigma_window,m = `_positive_first_difference_noise(corrected_context_m)` on the native context support of the cap-m
  output (same function and support as `bounded_output_stability/v1`); nonpositive or nonfinite difference MAD ->
  `unevaluable`.
- The window contains the 65 baselines of indices [m - 64, m] (64 transitions). cap_anchored_window_radius
  W_m = max over those k of max_x |b_k(x) - b_m(x)| / sigma_window,m on the native grid. The window peak-to-peak
  D_m = max_x (max_k b_k(x) - min_k b_k(x)) / sigma_window,m is reported only (W_m <= D_m <= 2 W_m).
- Labels: `weight_criterion_met` if k_hit <= m; else `pseudo_converged_window` if W_m <= 0.1 (equality passes); else
  `not_window_stable`; `unevaluable` if sigma or any needed value is unavailable; `provider_degenerate` if an early
  degenerate exit occurs at or before m.

`pseudo_converged_window` means the observed baseline trajectory up to the cap met the registered window/noise
stability rule. By itself it does not guarantee later stability, descriptor agreement, baseline accuracy, a weight
fixed point or the arPLS optimum; whether it predicts late descriptor agreement is what this study evaluates. A
finite window is not assumed to contain unobserved periods or changes after the cap.

Secondary m = 100 labels are computed the same way and are descriptive only.

Comparator v1 (recorded, not a hypothesis), computed on a separate path without the trace hook and reproducing the
product conditions: `v1_applicable` only if the cap-200 output has termination `iteration_limit`; then the cap-400
output k400 = min(k_hit, 400) must be finite with >= 2 negative residuals and a valid sigma; `v1_ratio` =
max_x |b_200 - b_k400| / sigma_window,200; `v1_pass` = ratio <= 0.1; `v1_reason` as in the product. Records already
converged at 200 are `not_applicable`; unevaluable conditions are `not_evaluable`, not False. Same-phase aliasing is
claimed only when the two returned indices actually land on the same phase.

## Endpoint: late_trace_output_agreement

For descriptor d and cap m: r_env(m) = max over k in [200, 2000] of |d(k_m) - d(k)| / SE_m, with SE_m the conditional
SE of the cap-m output from the existing v2.1 path (fit-mask noise; a different scale from sigma_window; both
functions, supports and values are stored). A record agrees if r_env(m) <= 0.1 for both C and A (equality passes).
This is an operational definition of agreement with every valid output of the stated finite trace interval; it does
not imply stationarity, convergence of the infinite iteration or agreement with a true baseline, and it is not a
statistical equivalence test. There is no general implication between the 0.1 sigma baseline rule and the 0.1 SE
descriptor rule (a coherent 0.1 sigma baseline shift can move the area by about 0.9 SE); sigma and SE are estimated
conditional scales, not total uncertainty or physical tolerances.

Endpoint evaluability: if SE_m is missing or <= 0 for C or A, or any required late value is missing or nonfinite,
the joint endpoint is `endpoint_unevaluable`; values are never filled or carried forward. If a valid late point
already exceeds 0.1, the exceedance is recorded as an observed counterexample regardless of other missing points.
A post-cap degenerate exit keeps the stored label and makes the endpoint unevaluable with its reason.

## Primary result (m = 200; per cohort and pooled)

Over records labelled `pseudo_converged_window`:
- COUNTEREXAMPLE_OBSERVED: any such record has an evaluable C or A r_env > 0.1 (short form FAIL_OUTPUT_MISMATCH).
- INCOMPLETE_EVALUATION: no observed counterexample, but at least one such record is endpoint_unevaluable.
- NOT_TESTABLE: evaluation completed and there are no such records.
- NO_COUNTEREXAMPLE_OBSERVED: at least one such record, all joint endpoints evaluable and agreeing (short form
  PASS_BENCHMARK_ONLY; not a product approval).
Execution completeness (run errors, capture mismatches, not_applicable records, missing cohorts) is reported
separately. No record-level binomial confidence bound is used; counts are descriptive. If few or no records are
pseudo_converged_window, the result stands: no cap, window, threshold, cohort or sample size is changed afterwards.

Required denominators per cohort and pooled: n_planned, n_label_evaluable, n_weight_criterion_unmet_at_200,
n_pseudo_converged, n_endpoint_evaluable_among_pseudo, n_agreement_among_pseudo, n_counterexamples, and the number
of distinct cohorts, SPOTs and potentials contributing pseudo records.

Secondary, descriptive only: label counts at m = 100 and 200; agreement within `weight_criterion_met` and
`not_window_stable`; v1 vs window cross-tab with agreement where v1 passes and the window rule fails; D_m; all 21
descriptors' r_env; per-SPOT OLS potential slopes of d(k_m) vs d(2000) using each cohort's actual potentials and
SE_beta_cond,m = sqrt(sum l_i^2 SE_m,i^2), l_i = (V_i - Vbar) / sum_j (V_j - Vbar)^2; exact weight-cycle lags 1..64
in the late window for records not converged at 200.

## Software tests required before execution

Synthetic tests of the label/endpoint functions: periods 2, 3, 7 are seen by the window; a period-2 case where the
v1 difference is 0 but W > 0; slow drift that passes the window and fails the endpoint; boundary equality at 0.1;
nonpositive MAD gives `unevaluable` (no epsilon pass); a post-cap degenerate exit or refusal keeps the label; n = 0
gives NOT_TESTABLE and n = 1 agreement gives NO_COUNTEREXAMPLE_OBSERVED only; single-run trace count check; cap
reconstruction equals direct arPLS; not_applicable records are reported, not dropped.

## Out of scope

Windows 128/256 or optimizing m; production adaptive stopping; high precision, damping or weight averaging;
replacing sigma or the SE model; additional independent-electrode sampling for a reliability target; absolute
physical tolerances; any sealed-corpus validation; any plan, profile or default change.

## Execution and outputs

Code: `scripts/nir_pseudo_convergence_validation.py` with `tests/test_nir_pseudo_convergence_validation.py`. New
directory `.omc/state/nir-pseudo-convergence-validation-20261015/`: config snapshot, per-record JSON/npz, `records.csv`,
`slopes.csv`, `summary.json`, `REPORT.md`, `manifest.json` (sha256 of this protocol, code, template plan, raw inputs,
outputs). Statuses reported separately: software_status, scientific_status, native_gui_status.
