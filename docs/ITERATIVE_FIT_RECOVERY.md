# Same-range iterative fit recovery

This document describes the earlier multi-round recovery flow. For current v2
warning behavior and available reanalysis, see [FIT_WARNINGS.md](FIT_WARNINGS.md).

Some regions come back from model assessment with no eligible model even though
the peaks are clearly there. Numerical exclusions can reflect an exhausted solver
budget or unstable starting points. An analyst can request a bounded second pass
over the exact same range; numerical exclusions do not guarantee recovery.

Nothing about the region changes: same bounds, same candidates, same native
records, same normalization, ROI and baseline method. Only the optimization
round budget grows.

## Default schedule and the explicit ceiling

Automatic assessment keeps its default budget of 3 optimization rounds
(`GLOBAL_VOLTAGE_ASSESSMENT_MAX_ROUNDS`). That is unchanged, and no region is
silently pushed past it.

An explicit recovery request raises the ceiling for that one region to 6
(`GLOBAL_VOLTAGE_RECOVERY_MAX_ROUNDS`). Rounds 4 to 6 reuse the optimizer state
built in rounds 1 to 3, so a cap-6 run's first three rounds are byte-identical
to what the default run already produced. Extended fitting stops as soon as a
model becomes eligible, at round 3 when its rejection is outside the numerical
recovery policy, or at the round-6 limit.

Every eligibility gate, threshold, model family, bound and native array stays
exactly as it was. Recovery does not accept a model; it only gives the solver
more chances to converge, and the result is screening evidence like any other
assessment. Competing minima found in earlier rounds are kept, not discarded,
so a genuinely ambiguous region stays ambiguous.

## When the action is available

`can_iterative_refit_region(draft, region_id)` gates the button. All of these
must hold:

- the draft lifecycle is `assessed` or `awaiting_decisions`;
- the region exists and has selected peak candidates;
- its recommendation status is `no_eligible_model`;
- `assessment_operation` is `ready` with a recorded `assessment_input_sha256`,
  so the assessment matches the current inputs exactly;
- at least one assessment is numerically recoverable;
- no completed attempt already exists for this exact bounds/candidate scope.

"Numerically recoverable" (`is_numerically_recoverable`) includes
`multi_start_no_common_basin`,
`multi_start_excess_center_spread`, `multi_start_excess_fwhm_spread`,
`matrix_fit_failed`. Undefined downstream metrics (`chi_square_undefined`,
`aicc_undefined`, `nonfinite_information_criterion`,
`ill_conditioned_covariance`) are also allowed when `fit_status == "fit_failed"`.

When an optimizer failure coexists with width, prominence, separation, center or
active-bound, identity or covariance failures, those fitted-parameter flags do
not veto the numerical retry. Every such flag still blocks eligibility until
the resulting fit passes its original gate. A quality-only rejection with no
numerical failure does not gain retry permission.

Saturation, missing acquisition information, integrity errors and unknown
rejection reasons remain outside this policy, even alongside optimizer failures.
Widening is not a general remedy for saturation or missing information.

Recovery runs once per scope. After a completed attempt the button stays
disabled for that region unless its bounds or candidate set actually change,
which makes it a different scope.

## Using it in Tk

The stage-3 controls carry a button labeled **Iterative refit (same range)**,
placed between assess and the widen action. It's enabled only when the
predicate above passes for the active region.

Pressing it requests the refit and starts a reassessment of that region under
the raised cap. Evidence text records the request with the unchanged bounds,
and the completed model evidence shows eligible and excluded alternatives.
The audit retains the outcome and remaining rejection reasons. Cancel and
stale-generation guards behave as
before: a cancelled refit restores the last valid draft, and late events from a
superseded generation are dropped. Final analysis stays disabled until you
explicitly save a model decision; recovery never writes one.

Screening compute effort lives in the advanced-overrides JSON as
`assessment_fit_attempts` and `assessment_fit_maxfev`. Both are positive
integers, default 2 starting points and 1200 evaluations. They are analyst
compute-effort settings recorded in the fitting provenance and hashed into the
assessment digest, not scientific criteria.

## Using it in the browser console

Each no-eligible-model region card shows a **반복 피팅 · {region_id}** button
next to the widen action, disabled while the workflow is busy or while the
predicate fails. It dispatches `SessionWorkflow.refit_region(region_id)` in the
background, and the status line reports `Iterative refit complete: {outcome}`.

The settings form exposes the same compute-effort values as **선별 시작점 수**
and **선별 평가 한도**, wired into `SessionWorkflow.configure(...,
assessment_fit_attempts=2, assessment_fit_maxfev=1200)`. The form is
submit-gated, so those values reach the run as the analyst submitted them.

There's no extra modal. Explicit confirmation remains the existing **모델 확정**
step, and Final readiness stays false until then. Cancellation leaves the last
published assessment intact; a foreign-generation result cannot restore an
invalidated draft.

## What gets recorded

The request lands in the plan's preprocessing provenance under
`iterative_refit` (schema `sers-iterative-refit/v1`, policy
`same_range_rounds_4_to_6/v1`) with `bounds_cm1`, `candidate_ids`,
`requested_max_rounds: 6` and the originating assessment hash plus per-choice
rejection reasons.

After the reassessment, one attempt is appended with `attempt`,
`assessment_input_sha256`, the resulting `status`, an `outcome`, and one
`alternatives` entry per model choice holding its fit status, eligibility,
rejection reasons and per-matrix `optimization_rounds`,
`optimization_termination` and `round_history`. The history is finite
JSON-compatible data: no timings, no optimizer arrays.

Outcomes are bounded and honest:

- `recovered`: the region now has a status other than `no_eligible_model`;
- `unrecoverable`: every matrix terminated `unrecoverable`, typically because
  the data itself blocks the fit, for example saturation stopping at round 3;
- `exhausted`: the bounded attempt ended without an eligible model and without
  every matrix being classified `unrecoverable`. Per-matrix histories record
  the actual rounds and termination reasons.

The browser console provides **반복 피팅 이력 JSON 저장**. Tk retains the same
audit in its recovery snapshot and plan/report provenance; it does not have that
download button.

The downloaded record carries `"schema": "sers-iterative-refit-audit/v1"`. Files
saved before 2026-09-18 carry `"sers-marimo-iterative-refit-audit/v1"` instead;
the structure beneath it is identical, and only the retired surface name in the
identifier changed. The schema is not part of any plan or report hash.

## Digests and reuse

The default schedule keeps its exact prior assessment digest, so existing
results are untouched. An explicit cap of 6 hashes differently, and the
recommendation, the persisted attempt and the Final reuse check all agree on
that cap-6 digest, so a recovered assessment can be promoted without an
"assessment reuse mismatch". A bounds/candidate mismatch excludes the old request.
Source/profile changes invalidate the old draft; mismatched source content or
screening settings are refused by the existing integrity checks. Rebuild the
assessment rather than editing its provenance to reuse stale evidence.

## Scope limits

Verification used a frozen synthetic cohort with a deliberately tiny screening
budget. That is software stress evidence showing recovery works and stops
honestly, not proof that arbitrary measured data will become scientifically
acceptable. Round counts observed there don't establish a universal runtime
multiplier, and no scientific corpus, acceptance criterion or holdout was
touched by this feature.
