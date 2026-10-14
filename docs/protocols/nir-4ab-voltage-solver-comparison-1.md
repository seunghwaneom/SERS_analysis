# NIR 4AB voltage-set solver comparison 1 (pre-registration)

Frozen at its commit, approved by the user after a ChatGPT Pro protocol review
(`.omc/state/pro-protocols-review-20261014/pro-answer.txt`), before any comparison run.
Source of the task: NIR red-team R3 / S1 (`.omc/state/nir-redteam-20261011/REDTEAM_REPORT.md`) and the deferred
decision in session_handoff `latest_nir_next_round_20261011` ("4AB lsmr vs dense_exact with D1/E1 cross-start").

**Exploratory, one cohort. No scientific acceptance criteria. The numerical comparison tolerances and
classification below are fixed in advance.** No default solver, threshold, gate or tolerance change; no archive
replay; no holdout access. The opt-in `--voltage-solver dense-exact` path from c54317c is used unchanged.

## Inputs

- Data: `D:/Google/KAIST/_CCM/SERS/NIR/20260826/Ag/4AB` (49 `.asc`, SPOT A-G x 7 potentials).
- Plan: `.omc/state/nir-redteam-20261011/plan-4ab-all.json` (read only; sha256 recorded before/after).
- Region: `--region 2200 2251.2197` (a past fitting path; not called the v2.1 descriptor window). Plan and CLI
  effective bounds must match.
- Code: the full commit SHA of `main` is recorded **before** the runs; the working tree used for the runs must
  have no tracked changes to `sers_core/` or the CLI.
- Environment `.venv`; BLAS thread count, platform and package versions recorded.

## Runs

1. **L**: `--voltage-solver lsmr` (default). 2. **D**: `--voltage-solver dense-exact`. Sequential, L then D.
- Stage compared: assessment fits for every assessed candidate model.
- Final fit: compared only if the same explicitly named model can be given to both runs through the existing
  `--decide` interface; the model is fixed before any comparison result is read and is the assessment-stage
  lowest-AICc model of run L as recorded in its plan. The two solvers' own recommendations are never compared as
  if they were the same model. An explicit choice is not a scientific quantification approval.
- Input-equivalence precheck (comparison invalid if any differ): record ids and order, native x, corrected y,
  sigma, active masks, candidate model list, local/shared parameter structure, bounds, width parametrization,
  residual background, fit attempts, max_nfev, tolerances, seeds. `applied_solver` must be `dense_exact` for every
  D fit (no size fallback); otherwise that fit is `input_mismatch`.
- Outputs in a new directory `.omc/state/nir-solver-comparison-20261014/`; plans and diagnostics at fresh paths.

## Quantities per SPOT x candidate model

-2logL, AICc (equal to the -2logL difference for the same model and data), success, termination reason,
optimality, active bounds, warning codes, solver call count and total nfev; per-record component center, height,
FWHM, eta, a, fixed-ROI component area, and the OLS slope of each component center versus potential (cm-1/V);
`RMS((prediction_L - prediction_D)/sigma)` and maximum prediction difference. Near-zero-height components keep
their numerical center with status `not_physically_quantifiable` (never dropped or zeroed). Reported solutions
are "best-found finite solutions", not verified optima.

## Component matching

One permutation per SPOT x model, applied to all 7 potentials and to every component parameter (center, height,
FWHM, eta, a, area, center slope); cost = sum over potentials and components of |center_L - center_D|. For K = 2
both permutations are evaluated and best/second costs and slope differences reported. If both permutations meet
the center tolerance, or component-identity warnings prevent assignment: `matching_ambiguous` (objective and
total-prediction comparison still reported; component-level equivalence withheld). Comparison uses the raw
matrix parameter vectors, not per-potential sorted component lists.

## Tolerances (registered numerical comparison policy, not scientific equivalence)

`|delta -2logL| <= 0.1`, `max |delta center| <= 0.1 cm-1`, `max |delta center slope| <= 0.1 cm-1/V`.

## Cross-start (2 x 2)

`cross_start_required = |delta -2logL| > 0.1 OR max |delta center| > 0.1 OR max |delta center slope| > 0.1`.
For each trigger, with L0 and D0 the best-found finite solutions of runs L and D, four single-start fits:
L<-L0, L<-D0, D<-L0, D<-D0. Each: one start, same bounds/tolerances/Jacobian/objective, no perturbation, the
original single-start evaluation budget, no extra automatic rounds; through the existing
`_fit_voltage_set(..., optimization_state=...)` seam without production code changes. Recorded separately:
`requested_start`, `effective_start_after_bounds_and_coordinate_mapping` (with its recomputed native objective and
the size of any clipping), `actual_solver_final_parameters`, `retained_best_parameters`. Reproduction is judged
only on the actual solver final parameters and their native objective; a retained incumbent never counts as
reproduction. If actual final parameters cannot be obtained: `cross_start_unavailable`.

## Status and classification (two axes)

`comparison_status`: complete | input_mismatch | fit_failed | matching_unavailable | comparison_metric_unavailable
| cross_start_unavailable | not_executed. `classification` is null unless the status allows the comparison.

- **equivalent_on_registered_metrics**: L0 and D0 meet all three tolerances.
- **dense_better**: D0's objective is lower by > 0.1, and the actual final points of both L<-D0 and D<-D0
  reproduce D0 within all three tolerances, and no restart finds a third solution lower by > 0.1.
  Reported only as "in this fixed-budget initial search dense found a lower solution, reproduced from restarts by
  both solvers". `extra_budget_also_resolved_difference` is added when L<-L0 also reaches D0.
- **lsmr_better**: the mirror image.
- **unstable**: the comparison was performed but objectives within 0.1 have centers or slopes outside
  tolerance, or a restart finds a third solution lower by > 0.1, or restart final points fail to reproduce the
  lower solution.
- Every class also reports optimality, termination reason, active bounds and `stationarity_not_confirmed` where
  applicable, plus D1/E1 centers and slopes.

## Timing

`observed_single_pair_wall_time_ratio` (L/D) with environment, thread count, run order, nfev and solver call
counts. Not a performance ranking.

## Software tests before the real run

Slope-only trigger (all center differences <= 0.1 but slope difference > 0.1 requires cross-start); SPOT-wide
label swap invariance and no stitching of per-potential label swaps; a retained-incumbent fixture where the
solver's own final point is worse is not counted as reproduction; an unexecuted cross-start yields a null class,
not `unstable`; production files unchanged.

## Not done here

No default change, no tolerance optimization, no extra random-seed search, no archive replay, no order-crossed
timing repetitions. Any of these needs its own decision.
