# Band descriptor v2.1 identifiability-1 - numerical sensitivity audit of the response matrix (pre-registration)

Frozen at its commit, registered by the user after a ChatGPT Pro review
(`.omc/state/pro-audit-review-20261014/pro-answer.txt`), before any result of this audit was computed.
Parents: `band-descriptor-v2.1-identifiability-1.md` (5e8a78f) and
`band-descriptor-v2.1-identifiability-1-arpls-convergence.md` (4a8e86d); reference results
`.omc/state/band-v2.1-identifiability-arpls500-20261014/` (cap 500; independent verification PASS).

**Synthetic, deterministic-only numerical sensitivity audit, report only.** Reported changes are observed
differences between computed matrices, not error bounds to the true derivative. Stricter-tolerance or other-step
results are never treated as the truth or used to replace the reference. No preprocessing default change, no 4AB
work, no holdout access.

Question: which cutoff decisions (rank, delta estimability) of the reference response matrix depend, and how much,
on the registered arPLS termination tolerances and finite-difference steps?

## Inputs and fixed reference (binding)

- The reference run's deterministic inputs only: same generator, base state and axis perturbations
  theta0 +/- a * scale_j * e_j, a in {0.25, 0.5, 1.0}, all 14 model x SPOT cases (K1: 37 states per SPOT, K2: 43;
  560 states per tol level, 1680 in total). Weakest-direction states, noise replicates and covariance re-estimation
  are excluded.
- Raw input hashes, native grid and masks must equal the reference; mismatch -> `input_mismatch`, case stopped.
- Descriptor order, retained descriptor set and the numerical whitening matrix `L*` are taken exactly from the
  reference results (`whitening_source = cap500 reference`, `whitening_reestimated = false`,
  `precision_scope = reference retained covariance subspace`, `reference_covariance_uncertainty_assessed_here = false`).
  If a retained descriptor is refused at some (tol, a), that G is `unavailable` and the case is
  `incomplete_descriptor_refusal`; rows are never dropped, zero-filled or re-whitened, and previously excluded
  descriptors are never re-admitted.
- Computation order as in the parent: `R_det_S_theta` from `d_plus - d_minus` first, then whitening.

## Tolerance ladder (the only preprocessing change)

arPLS `tol` in {1e-6, 1e-8, 1e-10}, each with `max_iter` 2000, every level started independently from the same
initial weights (no warm start from another level); `lam`, `diff_order`, pybaselines 1.2.1 and all other steps
unchanged; the 200/400 stability policy not enabled; no escalation beyond 2000 or below 1e-10.
Reference replay: tol 1e-6 / cap 2000 must reproduce, in order, raw input hashes, grid and mask, base and axis
descriptor values and selections, `R_det_S_theta`, `R_det`, and `G0` bit-for-bit; failure -> `reference_replay_mismatch`
and stop (never relax the replay tolerance after seeing results).
Termination classes per state as in the reference protocol (converged / iteration_limit / degenerate_early_exit /
provider_failed). A finite but non-converged G may be stored as `provider_nonconverged_provisional`; its margins are
not finalized. `tol_history` is a weight-change measure; history length may be max_iter + 1.

## Matrices and variation measures

`G(tau, a) = L* R(tau, a) S_theta`; reference `G0 = G(1e-6, 0.5)`. All matrix norms are spectral
(`numpy.linalg.norm(., ord=2)`); column norms are Euclidean.

- Stored pairwise: `eta_6_8`, `eta_8_10`, `eta_6_10` (at a = 0.5), and `eta_tol = max over tau in {1e-8, 1e-10} of
  ||G(tau, 0.5) - G0||`.
- Step: for each tau, `||G(tau, a) - G(tau, 0.5)||` for a in {0.25, 1.0}; parent E_step / E_pred with the 0.20 rule
  recomputed under `L*` (operational linearity diagnostics only).
- Interaction: `I_tau_a = [G(tau,a) - G(tau,0.5)] - [G(1e-6,a) - G(1e-6,0.5)]`, norm reported (no criterion).
- Registered grid: `eta_grid = max over the 9 (tau, a) of ||G(tau, a) - G0||`, named `registered_grid_variation`
  (it includes finite-difference nonlinearity and selection changes, not only tolerance error).
- Column diagnostic (operational, whitened units): `E_col_j = max over tau in {1e-8, 1e-10} of ||G_j(tau,0.5) - G0_j||`,
  `tolerance_sensitive_column = E_col_j > 0.01 * max(1, ||G0_j||)`. For small columns this is an absolute 0.01 whitened
  unit. Column flags (0.01 and 0.20) are response-size diagnostics and never stand in for rank stability.

## Cutoff geometry (per cutoff c in {1e-6, 1e-8, 1e-10}, per matrix)

Computed by a separate function `audit_cutoff_geometry(G, c, delta_null_projection_threshold=1e-8)`:
singular values, `rank_c` with the parent's strict rule `s_k > c * s_1`, discarded right singular vectors `V0_c`,
projector `P_c = V0_c V0_c^T`, `p_c = ||P_c e_delta||` (e_delta = delta axis in scaled coordinates), and the delta label
(`not_estimable` when `p_c > 1e-8`). `svd_relative_cutoff = c` and `delta_null_projection_threshold = 1e-8` are distinct;
the projection threshold is not varied with c. Also: `s_r - s_(r+1)` at the cut, SVD reconstruction residual, U and V
orthogonality errors, dtype, NumPy/BLAS/LAPACK and thread settings.

## Margins (per cutoff and per scope)

Scopes: `tolerance_at_primary_step` (3 matrices at a = 0.5), `step_at_each_tolerance` (3 steps at each tau),
`joint_registered_grid` (all 9). For each scope with variation radius eta (eta_tol, the per-tau step variation, or
eta_grid):

1. Observed facts first: `observed_rank_consistency` and `observed_delta_label_consistency` across the scope's
   matrices (unchanged / changed / unavailable).
2. Rank margin: `gap_c = min_k |s_k(G0) - c * s_1(G0)|`, `weyl_margin_ratio_c = (1 + c) * eta / gap_c`.
   `rank_margin_diagnostic`: `outside_observed_variation_envelope` if ratio < 1;
   `overlaps_observed_variation_envelope` if ratio >= 1; `on_rank_cutoff` if gap_c == 0 (ratio null, never passed even
   when eta == 0); `zero_reference_scale` if s_1(G0) == 0; `not_evaluable` for non-finite or shape mismatch
   (`matrix_not_comparable`). ratio >= 1 means a conservative sufficient condition failed, not that the rank changed.
3. Delta margin: if rank differs within the scope -> `nullspace_dimension_changed` (p_c still reported, not read as a
   small rotation). Otherwise `m_delta_c = |p_c(G0) - 1e-8|`, `Delta_p_obs = max |p_c(G) - p_c(G0)|`,
   `Delta_P_obs = max ||P_c(G) - P_c(G0)||`, `xi_delta_obs = max ||(P_c(G) - P_c(G0)) e_delta||`;
   `delta_projection_margin_diagnostic`: `outside_observed_projection_variation` if xi_delta_obs < m_delta_c,
   `overlaps_observed_projection_variation` otherwise, `on_estimability_threshold` if m_delta_c == 0.
4. Precision proxies (sd_delta_conditional, sd_delta_nuisance_free, VIF_delta, nuisance-submatrix rank and singular
   values) from the parent `precision()` at its 1e-8 policy for each (tau, a), reported as such; they are not
   attached to the other cutoffs.

## Status fields (never aggregated)

- `audit_completeness` per case: complete / incomplete_nonconvergence / incomplete_descriptor_refusal /
  reference_replay_mismatch / input_mismatch.
- `cutoff_results[c][scope]` with the four fields above. Reported per cutoff and per scope; no "N of 14 passed" or
  single pass/fail summary.
- `descriptor_derivative_accuracy_status = not_certified_by_finite_grid_audit` for every case.
- No flag of the parent runs is changed.

## Reporting wording (fixed)

"Deterministic numerical sensitivity audit of the response matrix under the fixed reference whitening. The reference
synthetic inputs were kept; matrices from three pre-registered arPLS termination tolerances and three finite-difference
steps were compared. Reported changes are observed differences between computed matrices, not error bounds to the
true derivative; stricter-tolerance or other-step results are not treated as correct or used as replacements. For
each cutoff, agreement of actual rank and delta estimability labels and margins relative to the observed matrix
variation are reported separately; an insufficient margin is distinguished from an actual decision change, and a
large margin on the tested grid does not guarantee untested conditions or the rank of the true derivative. All
precision proxies are conditional on the reference descriptor set, scales and estimated whitening. This audit does
not verify covariance accuracy, mean response under noise, global structural identifiability, or any 4AB frequency
shift. Reference precision proxies and parent results are not replaced."
When citing the reference run: "all 616 deterministic states met the termination criterion; 296 of 2800 noise
replicates reached the cap." Never: "the rank is confirmed", "identifiability is established", "the stricter
tolerance is correct".

## Software tests (before the real run)

Relative-cutoff shift (G0 = diag(1, 0.6), G1 = diag(1.08, 0.52), c = 0.5: old ratio < 1, corrected ratio >= 1, rank
changes); middle-tolerance reversal (endpoints equal, middle rank differs, detected); conservative margin allows
ratio >= 1 with unchanged rank; rank vs null space (same singular values and rank, right-subspace rotation flips the
delta label); basis invariance (rotation or sign flip inside the null space leaves P_c and p_c unchanged); column flag
vs rank (change below the 0.01 column rule flips a near-cutoff rank); step-only change reflected in the joint grid;
edge cases (gap 0, s_1 0, full column rank, more columns than rows, non-finite); descriptor refusal yields incomplete,
not row deletion; reference replay and parent/reference output hashes unchanged. Mathematical consistency: for finite
pairs, `(1+c) * eta < gap_c` implies equal rank, and an actual rank change never coexists with that condition (the
converse is not tested).

## Implementation scope

An audit mode `--accuracy-audit` in `scripts/band_v2_identifiability.py` (only the registered ladder accepted),
`audit_cutoff_geometry`, audit records and tests. Generator, descriptors, the parent precision policy and production
code unchanged. Negative-residual SD is stored with its `ddof`; an auxiliary provider-grid re-run (irregular grids) is
recorded as separate from the descriptor-producing run.

## Not done here (scope expansions)

Step 0.125; noise-replicate mean response; covariance re-estimation; rigorous Wedin or interval bounds; spacing/ratio
families; any 4AB work or default change.

## Outputs

New directory `.omc/state/band-v2.1-identifiability-accuracy-audit-20261014/` (never overwritten): manifest (code,
all three protocol sha256, reference manifest sha256, raw input hashes, environment), per-case audit JSON, tables
(variation measures, column diagnostics, cutoff geometry, margins per cutoff and scope, per-(tau, a) precision proxies,
termination), README with software/scientific/native statuses and the fixed wording.
