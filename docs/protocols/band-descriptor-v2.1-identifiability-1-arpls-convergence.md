# Band descriptor v2.1 identifiability-1 - arPLS iteration-cap sensitivity (pre-registration)

Frozen at its commit, approved by the user after a ChatGPT Pro review
(`.omc/state/pro-arpls-review-20261014/pro-answer.txt`), before any result of this variant was computed.
Parent: `band-descriptor-v2.1-identifiability-1.md` (frozen 5e8a78f); parent results
`.omc/state/band-v2.1-identifiability-20261014-r2/` (independent verification PASS). Every element of the parent
protocol applies unchanged except as stated here.

**Synthetic sensitivity analysis of the arPLS iteration cap, report only.** It is not a correction of the parent,
does not show that 30 iterations are invalid or that 500 are more accurate, and is not a basis for changing any
preprocessing default. No 4AB reanalysis or correction, no holdout access.

Question answered: "If the parent's arPLS iteration cap is raised, how much do the processed outputs and the local
precision proxy change for the same synthetic inputs?" Not answered: whether the derivatives are accurate enough to
support rank decisions near the 1e-8 cutoff (that needs a separate numerical-accuracy audit).

## Motivation (observed before this draft; descriptive only)

In the parent r2 run every deterministic state (616 of 616) ended at the arPLS iteration limit (`max_iter` 30,
`tol` 1e-6). The full tolerance history was non-monotone, but in the inspected tail it mostly decreased (last values
0.0021 to 0.028). Most noisy replicate states converged within 30 iterations. All 14 cases carried the
termination-proxy flag `pipeline_derivative_unresolved`.

## Single change and fixed generator

- The generator is fixed to the parent's: source records, native grid, context background, injected Gaussian sigma
  and raw values outside context are obtained with the parent plan's original settings, and their hashes are
  stored (`generator_spec_sha256`, `source_background_sha256`, `injected_noise_sigma`). Synthetic raw inputs use the
  parent's theta and seeds; each raw array is hashed (`raw_input_sha256`) and compared with a parent-equivalent
  construction.
- Only the arPLS baseline specification that processes the synthetic raw inputs is replaced in memory:
  `max_iter` 30 -> **500**, for every processed state (deterministic base, perturbations, weakest-direction checks
  and all 200 noise replicates per case). `lam` 1e5, `diff_order` 2, `tol` 1e-6, pybaselines 1.2.1 and every other
  step unchanged. The provider's 200/400 output-stability policy is NOT enabled. No production code change; if the
  override cannot be made without one, stop and report.
- Pipeline-estimated noise sigma is recomputed normally (an observed result, not fixed).
- 500 is a fixed cap. If states do not converge at 500, report them; no in-run escalation to other caps.
- Record `effective_preprocessing_parameters` and `parent_preprocessing_parameters`.

## Termination records and flags

- Per state: `max_iter_argument`, `n_tol_evaluations = len(tol_history)`, full `tol_history`,
  `last_weight_relative_change`, `termination`, `provider_converged`, final negative-residual count, mean and SD on
  the provider grid, warning types and messages, finiteness of baseline and corrected arrays, re-estimated sigma,
  selection intervals and argmax.
- Termination classes: `converged` (finite output, last weight change < tol), `iteration_limit` (finite, cap
  reached), `degenerate_early_exit` (e.g. insufficient negative residuals; never counted as converged),
  `provider_failed` (non-finite or exception; never replaced by another value).
- `tol_history` is the relative change of arPLS weights, not a baseline or descriptor error.
- Per case: `arpls_termination_status` in {all_deterministic_states_converged, deterministic_iteration_limit_present,
  deterministic_degenerate_exit_present, provider_failure_present};
  `legacy_pipeline_derivative_unresolved` computed by the parent rule with `legacy_flag_scope = arpls_termination_only`;
  `descriptor_derivative_accuracy_status = not_assessed_by_iteration_cap_variant` (never set to a passing value here).
- Noise counts per case: requested, converged, iteration_limited, degenerate_exit, provider_failed,
  descriptor_evaluable, used_in_covariance. Non-converged finite noise outputs are kept as in the parent.
- No other flag (nonlinear_flagged, step_dependent, adaptive_selection_changes, cutoff-dependent rank/estimability,
  non-monotone leave-one-nuisance-out) is cleared by termination; each keeps its parent rule. Summaries show all flags
  together with the accuracy status.

## Reported

1. Every parent output recomputed under the variant, with the parent's frozen thresholds.
2. Paired comparison with r2, by state key = (theta, raw_input_sha256), not label:
   - base and axis +/-step states and the 200 noise base states are paired only when raw arrays are identical;
   - weakest-direction states are recomputed per run and reported as `unpaired_adaptive_direction`;
   - state counts may differ; each difference is attributed (refusal vs adaptive branch).
3. Response: raw `R`, scaled `R S_theta`, and per column `Delta g_j = L_30 (R_500,j - R_30,j) S_theta,j` when the
   descriptor sets are identical; otherwise restrict the parent covariance to the common descriptor set and rebuild
   the whitening (no zero-filling). Also report standardized (per-descriptor SD) differences so changes in
   discarded whitening directions stay visible.
4. Covariance: each run's own complete-case covariance, plus a paired comparison on the common complete replicate
   ids (`common_descriptor_order`, `common_complete_replicate_ids`, `n_common_complete`, paired difference mean/SD,
   covariance difference on the common set, `selection_changed_count`, `refusal_status_changed_count`); paired
   bootstrap resamples the same replicate ids for both runs.
5. Cross-metric decomposition from already computed matrices: `L30 R30 S`, `L30 R500 S`, `L500 R30 S`,
   `L500 R500 S`; the two mixed products are labelled `cross_metric_diagnostic` and are not pipeline SDs.
6. SVD: singular values, ranks at 1e-6/1e-8/1e-10, and the weak subspace (dimension and principal angles), not only
   single weakest-vector loadings. Precision proxies (SD, VIF, reasons) and bootstrap stability.

## Reporting wording (fixed)

Use the wording of Pro section 7: a synthetic sensitivity analysis of the arPLS iteration cap; convergence means the
pybaselines 1.2.1 weight-change criterion was met, not that the baseline is correct or that the response matrix is
accurate enough; differences are reported as sensitivity to the cap; other limitations are assessed separately.
Outcome sentences: all converged and R similar -> "satisfied the termination criterion after the cap increase, and
the compared responses were similar to the parent"; all converged but R/rank/SD changed -> "the precision proxy was
sensitive to the iteration-cap choice"; converged but step/nonlinearity/cutoff issues persist -> "termination issues
decreased, other limits of the local linear interpretation remain"; some states not converged at 500 -> "raising the
fixed cap alone did not secure normal termination". Never: "500 is more accurate", "the 30-iteration analysis is
invalid", "identifiability was recovered".

## Software tests (before the real run)

Parent reproduction when the option is absent (numerical outputs; provenance hashes may differ); identical raw arrays
for the same theta/seed under 30 and 500; override applied to all processed states but not to the generator; an input
that converges within 30 terminates identically under 500; a degenerate early exit is not classified as converged;
clearing the termination flag does not pass derivative accuracy; weakest-direction states with different theta are
not paired by label; plan, parent protocol and r2 output hashes unchanged before/after.

## Implementation scope

Script changes are limited to passing the iteration-cap override, binding this protocol (manifest records both the
parent and this protocol's sha256), the input-identity / termination / paired-comparison audit records, and tests.
CLI: `--arpls-max-iter` absent = parent behaviour; `500` = this variant; any other value is refused. Generator,
descriptors, precision policy and production code are unchanged.

## Not done here (scope expansions)

Numerical-accuracy audit with stricter tolerances (e.g. tol 1e-8/1e-10, cap 2000, deterministic states only);
fixed parent weakest-direction control; per-iteration negative-residual tracking; paired-noise mean response; any
4AB rerun or default change.

## Outputs

New directory `.omc/state/band-v2.1-identifiability-arpls500-20261014/` (never overwritten): manifest, all
recomputed outputs, comparison tables, README with software/scientific/native statuses and the fixed wording.
