# Band descriptor v2.1 identifiability-1 - follow-up 1: tolerance first-hit results and finite-window output stability (pre-registration)

Frozen at its commit, selected by the user (diagnostic options 1 and 3, 2026-10-15) and revised after a ChatGPT Pro
review (`.omc/state/pro-followup1-review-20261015/pro-answer.txt`), before any result was computed.
Parents: `band-descriptor-v2.1-identifiability-1.md` (5e8a78f), `...-arpls-convergence.md` (4a8e86d),
`...-accuracy-audit.md` (c9daa48; results `.omc/state/band-v2.1-identifiability-accuracy-audit-20261014-r2/`).
Motivation: `.omc/state/arpls-floor-diagnostic-20261014/REPORT.md` (exploratory). In the four probed states a
weight-change plateau associated with float64 linear-solve variation was observed; this is not taken as a universal
floor for all states or as a result of a new run, and no ordering ("stricter is more correct") is assumed.

**Synthetic, deterministic-only numerical study, report only.** No preprocessing default change, no replacement or
rewrite of any registered result, no error bound to the true derivative, no 4AB work, no holdout access.

Questions:
- A: how do the response matrix and cutoff decisions differ between the results returned at the first hit of three
  pre-registered arPLS weight-change thresholds?
- B: along a fixed arPLS trace with threshold stopping disabled, how much do whitened descriptors and the response
  matrix still change, and are cutoff decisions consistent over a pre-specified late-iteration window?

## Common inputs and constants (binding)

The accuracy audit's deterministic inputs and fixed reference: generator, base state, axis perturbations
theta0 +/- a * scale_j * e_j (a in {0.25, 0.5, 1.0}), 14 model x SPOT cases; raw input hashes equal to the audit's;
descriptor order, retained set and whitening `L*` from the cap-500 reference (no re-whitening, no row dropping;
refusal -> `unavailable`). Weakest-direction and noise states excluded. lam 1e5, diff_order 2, pybaselines 1.2.1,
200/400 stability policy off, float64 throughout. Separate constant lists:
`FOLLOWUP_TOLERANCES = (1e-6, 1e-7, 1e-8)`, `RANK_CUTOFFS = (1e-6, 1e-8, 1e-10)`,
`DELTA_NULL_THRESHOLD = 1e-8`, `OUTPUT_THRESHOLDS = (1e-2, 1e-3, 1e-4, 1e-5, 1e-6)`, `WINDOW = 50`,
`LATE_WINDOW = [200, 2000]`.
Scaled response columns are always formed as differences first: `G_j = L* (d_{j,+} - d_{j,-}) / (2a)` (for a = 0.5,
2a = 1). Whitened trajectories use a fixed per-state reference `d_ref` (the cap-500 reference value):
`q_i = L* (d_i - d_ref)`; adjacent changes `o_i = ||L* (d_i - d_{i-1})||_2`.

## Scope references (applies to all margins here)

Variation radius, gap and projector margins are computed from the same scope reference: tolerance scope ->
`G(1e-6, 0.5)`; step scope at tau -> `G(tau, 0.5)`; joint grid -> `G(1e-6, 0.5)`; Part B late window -> `G_2000`.
Cutoff geometry, the strict rank rule, the Weyl ratio `(1 + c) * eta / gap_c` and the status names of the audit are
kept; `nullspace_dimension_changed` applies only when ranks differ among the scope's own matrices (reference
included). Parent registered results are not rewritten.

## Part A - first-hit results at three thresholds

- tol in FOLLOWUP_TOLERANCES, max_iter 2000, independent starts. Results at 1e-6 and 1e-8 must reproduce the audit's
  stored G bit-for-bit (stop on mismatch).
- Matrices, scopes, cutoff geometry, margins and statuses as in the audit with the scope references above;
  `completeness` per case: complete / incomplete_nonconvergence / incomplete_descriptor_refusal /
  reference_replay_mismatch / input_mismatch.
- pybaselines stops at the first iteration whose weight change is below tol; staying below afterwards is not
  checked. Report `criterion_met_at_first_hit` separately from Part B's sustained-below facts.

## Part B - fixed trace with threshold stopping disabled

- States: base and primary-step axis states theta0 +/- 0.5 * scale_j * e_j (K1: 13 per SPOT, K2: 15; 196 total).
- A research-script adapter reuses the existing preprocessing provider input and grid conversion and calls the
  installed pybaselines 1.2.1 arPLS directly with tol = 0 and max_iter_argument = 2000 (the production provider rejects
  tol = 0 and is not modified). Allowed: read-only tracing of the same installed arPLS run, copying each baseline and
  weight change, reusing the provider-grid -> native-grid conversion, descriptors and noise re-estimation. Forbidden:
  replacing the arPLS implementation, changing the solver or the weight update, damping/averaging/restarts, relaxing
  production validation. The capture method and the installed source hash are recorded in the manifest.
- Indexing: iteration index k = 0..2000; baseline_k is the baseline solved in loop k (expected count 2001); adjacent
  changes k = 1..2000; late window 200..2000 (1801 iterates); `stationarity_assumed = false`.
- Capture check: at k in {30, 500, 2000}, captured baseline_k equals an untraced installed-arPLS call with identical
  input, initial weights and parameters, tol = 0, max_iter = k, bitwise, together with the native-grid baseline,
  corrected signal, re-estimated noise sigma, descriptor values and selections. Mismatch -> `capture_mismatch`.
- `trace_status`: full_requested_trace_captured / early_degenerate_exit / provider_failed / capture_mismatch /
  input_mismatch. Reaching the cap is the requested trace, not non-convergence.
- Per iteration: descriptors d_k, q_k, o_k; per case G_k (from the +/- states at the same k) and
  g_k = ||G_k - G_{k-1}||_2.
- Weight-threshold facts per state and tol in FOLLOWUP_TOLERANCES: `weight_threshold_first_hit_index`,
  `post_hit_threshold_exceedance_count`, `post_hit_observed_count`, `longest_below_threshold_run_after_first_hit`.
  Part A states outside Part B: `not_traced_in_part_B`.
- Finite-window output stability per state (o, q) and per case (g, G), for each T in OUTPUT_THRESHOLDS:
  `first_small_increment_window` (first s >= 1 with all changes in s..s+49 below T; window end <= 2000), and
  `first_small_excursion_window` (first s with `E_window(s) = max over k in s-1..s+49 of ||L*(d_k - d_{s-1})|| < T`,
  resp. `max ||G_k - G_{s-1}||_2 < T`); after each window `post_window_observed_count`,
  `post_window_increment_exceedance_count`, `post_window_max_excursion_from_window_anchor`
  (`no_post_window_observations` when none); `not_reached_within_horizon` when none. These are facts about a finished
  finite trace, never stopping rules.
- Late window per case and cutoff: rank and delta label of every G_k (k in 200..2000);
  `observed_rank_consistency_over_late_window`, `observed_delta_label_consistency_over_late_window`,
  `rank_count_by_value`, `rank_iteration_fraction`, `first_rank_change_index`, `rank_transition_count`,
  `delta_label_transition_count` (descriptive statistics of one deterministic path, not probabilities);
  `max_distance_from_final_iterate = max ||G_k - G_2000||_2` (between the endpoint radius and twice it equals the
  pairwise diameter bound; not called the full jitter width) and the Weyl ratio against `gap_c(G_2000)`. If G_2000 is
  missing, late-window margins are `unavailable` (no substitution); valid-prefix facts are reported separately.

## Part A-B link (required)

For the Part B states, reconstruct `G_stop_from_trace(tau, 0.5)` from each state's own first-hit iteration and require
bit-for-bit equality with Part A's `G(tau, 0.5)`. Report per tol: first-hit index min/max over states, whether all lie
in [200, 2000], `||G_stop(tau) - G_2000||_2`, and the rank and delta label of each `G_stop(tau)`. Matrices from
per-state stopping points are distinguished from same-index matrices `G_k`; all-combination stress tests are not done.

## Status fields (never aggregated)

Part A completeness, Part B trace_status, output window diagnostics, per cutoff and scope the observed consistencies
and margin diagnostics, `descriptor_derivative_accuracy_status = not_certified_by_finite_grid_audit`. No "N of 14"
summary. Table titles use "finite-window output stability" / "small-change window", never "output convergence".

## Reporting wording (fixed)

"Deterministic numerical sensitivity study under the fixed reference whitening. Part A compares the results returned
at the first hit of three pre-registered arPLS weight-change thresholds; a first hit does not imply sustained
stability. Part B traces arPLS with threshold stopping disabled up to a fixed maximum iteration index and records
adjacent changes of descriptors and the response matrix, cumulative variation within finite windows, late-window
variation and the consistency of cutoff decisions; small-change windows are facts about a finished finite trace, not a
stopping rule or a convergence verdict for an infinite iteration. The last late-window matrix is a comparison
reference only, not a more accurate matrix or the true derivative. Fractions of iterations at each rank describe one
deterministic path and are not probabilities or confidence. Matrices built from per-state stopping points (Part A) are
distinguished from matrices built at a common iteration index (Part B). All results are conditional on the fixed
descriptor set, scales, whitening and the recorded float64 environment. No existing result is replaced, no
preprocessing default is changed, and no 4AB reanalysis, correction or physical identifiability claim is made."
Never: "the rank is confirmed", "converged output is exact", "identifiability is established", "stricter is correct".

## Software tests (before the real run)

Iteration indexing (2001 baselines, 2000 changes); capture does not alter results (traced vs untraced tol = 0 at
checkpoints incl. downstream descriptors); Part A-B link (trace first-hit reconstruction equals Part A G);
re-exceedance after first hit recorded; window boundaries (constant sequence -> start 1, end 50; only 49 left ->
not reached); cumulative drift (q_k = 0.5*T*k passes the increment rule but fails the excursion rule); late departure
after a quiet window recorded; asynchronous combination (same-k cancellation vs different stopping indices); scope
reference (diag(1, 2.00e-8) global, diag(1, 1.01e-8) tau-center, diag(1, 0.99e-8) other step at c = 1e-8: rank change
cannot coexist with a passing margin); list separation (1e-7 tolerance does not change RANK_CUTOFFS); incomplete
handling (early exit or refusal: no duplication, interpolation or truncation of traces); parent, reference, audit and
production hashes unchanged. Traces are stored losslessly in float64 (compressed npz), never float32 or rounded CSV.

## Implementation scope

A mode `--followup-1` in `scripts/band_v2_identifiability.py` (accepting only the registered constants) with the
Part B adapter and tests. Generator, descriptors, the parent precision policy and production code unchanged.

## Not done here (scope expansions)

Higher-precision or reformulated solvers; plateau stopping rule; noise states; step 0.125; other late windows; full
asynchronous-combination stress tests; any cutoff, threshold or default change; 4AB work.

## Outputs

New directory `.omc/state/band-v2.1-identifiability-followup1-20261015/` (never overwritten): manifest (code, all
protocol sha256, reference and audit manifest sha256, raw input hashes, installed arPLS source hash, environment),
Part A tables, Part B traces (lossless npz) and window/late-window tables, Part A-B link table, README with
software/scientific/native statuses and the fixed wording.
