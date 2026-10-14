# Band descriptor v2.1 - local response-matrix precision proxy 1 (pre-registration)

Frozen at its commit, approved by the user after a ChatGPT Pro protocol review
(`.omc/state/pro-protocols-review-20261014/pro-answer.txt`), before any result was computed.
Source of the task: ChatGPT Pro v2 review sections 2.2-2.4 (`.omc/state/pro-v2-review-20261014/pro-answer.txt`).

**Synthetic and exploratory. No scientific acceptance or rejection criteria are set. Numerical diagnostic
flags below are fixed in advance. No 4AB inversion, no 4AB-guided search, no correction of any 4AB number.**
Descriptors: v2.1 (`band-descriptor-v2.1.md`). Synthetic raw records use exactly the extension-1 `full_range`
construction (`band-descriptor-v2-characterization-extension-1.md`).

## Analysis target (names are binding)

```
analysis_target: deterministic local descriptor response with base-state empirical noise weighting
reported_precision: local_linear_precision_proxy
not_established: global structural identifiability; nonlinear estimator uncertainty;
                 identifiability of the full descriptor probability distribution
```

The response is that of the noise-free pipeline output, `R_det = d d(noise-free) / d theta`, which in general
differs from the mean response of noisy descriptors. Every SD below is a local linear surrogate value, not an
estimator SD or a Cramer-Rao bound. Results are conditional on known eta, component spacing and the shared
shape relation between components.

## Base states (K=1 and K=2 kept as separate models)

Generator, fixed for both models (FWHM and a are independent coordinates; this differs from extension 1, whose
coefficients are not reused as columns here):

```
FWHM  = 15.0 * (1 + width)
a     = asym
sigma = FWHM / F(eta=0.3, a)            # actual FWHM is held when a changes
sum_component_heights = 1000.0 * (1 + intensity)
K1: one asymmetric pseudo-Voigt, center 2225.5 + delta, height sum_component_heights
K2: r = 0.5 + ratio; centers 2222.5 + delta and 2228.5 + delta;
    h_low = sum_component_heights * (1 - r), h_high = sum_component_heights * r
eta = 0.3 for all components
```

Base point: all parameters 0. K2 keeps spacing 6 cm-1 with FWHM 15 (a deliberately hard overlap; not changed to
improve identifiability). Source records: the first -0.6 V record of each SPOT A-G (loader order), its native raw
grid, fixed context background and noise sigma, as in extension 1. SPOT A is primary; B-G are background
sensitivity. Single spectrum at -0.6 V.

## Parameters and scales S_theta (registered change units, not priors or experimental uncertainties)

| Parameter | Unit step | Scale | Models |
| --- | --- | --- | --- |
| delta | common translation of all components | 1.0 cm-1 | K1, K2 |
| width | relative actual-FWHM change (0.75 cm-1 at base) | 0.05 | K1, K2 |
| asym | additive change of common a | 0.10 | K1, K2 |
| intensity | relative change of sum_component_heights | 0.10 | K1, K2 |
| ratio | additive change of high-component fraction r | 0.10 | K2 |
| bg_offset | constant added to raw context intensities | 50 native intensity units | K1, K2 |
| bg_tilt | extension-1 tilt, end-to-end change over W_full, zero at its midpoint | 50 native intensity units | K1, K2 |

## Descriptor vector d (fixed order)

1 A/W_full/B_none, 2 C/W_full/B_none, 3 C_half/W_full/B_none, 4 P/W_full/B_none, 5 C_f_0_25/W_full/B_none,
6 C_f_0_75/W_full/B_none, 7 M2_signed/W_full/B_none, 8 R_core/W_full/B_none, 9 A/W_full/B_endpoint,
10 C/W_full/B_endpoint, 11 C_half/W_full/B_endpoint, 12 P/W_full/B_endpoint, 13 C_f_0_25/W_full/B_endpoint,
14 C_f_0_75/W_full/B_endpoint, 15 M2_signed/W_full/B_endpoint, 16 A/W_inner/B_none, 17 C/W_inner/B_none,
18 P/W_inner/B_none, 19 A/W_inner/B_endpoint, 20 C/W_inner/B_endpoint, 21 P/W_inner/B_endpoint.

- Only definitional aliases are removed (C_f_0_50 is already represented once as C_half).
- Pairs with base-state noise |rho| > 0.999 are reported as `near_correlated_descriptor_pair`; never dropped.
- A descriptor refused at the base state or any perturbed state is removed from that model x SPOT vector with
  its reasons; if the retained sets differ between SPOTs, singular values are not compared as same-dimension results.

## Response matrix R and linearity diagnostics

- Perturbations `theta = theta0 +/- a * scale_j * e_j` for a in {0.25, 0.5, 1.0}, noise-free full pipeline
  (unchanged staged path).
- Primary column: central difference at a = 0.5. With whitening operator L (below):
  `q_j(a) = L [d(theta0 + a S_j e_j) - d(theta0)]`, `g_j(a) = (q_j(a) - q_j(-a)) / (2a)`.
- Step dependence: `E_step = max(||g(1.0) - g(0.5)||, ||g(0.5) - g(0.25)||)`,
  `T_step = 0.20 * max(||g(0.5)||, 1.0)`; `step_dependence_flag = E_step > T_step`.
- Finite-change linear prediction, for each a in {0.25, 0.5, 1.0}:
  `E_pred(a) = max(||q(+a) - a g(0.5)||, ||q(-a) + a g(0.5)||)`, `T_pred(a) = 0.20 * max(a ||g(0.5)||, 1.0)`;
  `nonlinear_flag = any(E_pred(a) > T_pred(a))`. Raw relative errors are stored too.
- The same prediction check is applied along the weakest right singular vector at +/-0.5 and +/-1.0.
- Recorded per state: C_f selected intervals, P five-point sets, arPLS converged vs iteration-limit status;
  `adaptive_selection_changes = true` when a perturbation changes a selection;
  `pipeline_derivative_unresolved` when a response cannot be separated from preprocessing termination error.
  Flagged descriptors are not dropped.

## Joint noise covariance Sigma_d and whitening

- 200 replicates of base state + independent Gaussian noise with the source sigma, full pipeline. Seed
  `numpy.random.default_rng(20261015 + 100000*model_index + 1000*spot_index + replicate)`, model_index 1 (K1),
  2 (K2); spot_index 1-7 for A-G.
- Complete-case covariance, ddof = 1. `n_complete < 100` -> `covariance_mc_limited` (SD/VIF not used for any
  judgement); `n_complete <= m + 2` -> precision summary withheld. Refusals reduce n and mark
  `conditional_on_joint_evaluability`; no replacement draws.
- Unit-free whitening: `T = diag(sqrt(Sigma_ii))`, `H = T^-1 Sigma T^-1 = U Lambda U^T`; retain modes with
  `lambda > 1e-10 * lambda_max`; `L = Lambda_ret^{-1/2} U_ret^T T^-1`. Zero-variance descriptors are reported
  separately; significant negative eigenvalues are reported, not hidden.
- Discarded-subspace check: if `||discarded part of T^-1 R S_theta|| > 1e-8 * max(1, ||T^-1 R S_theta||)`, flag
  `signal_in_discarded_covariance_subspace` and withhold the whole-set SD interpretation. Report
  `discarded_covariance_dimension`, `discarded_standardized_response`, `precision_scope = retained_covariance_subspace`.
- Covariance Monte Carlo stability: 500 bootstrap resamples of the complete vectors (seed 20261016), reporting
  the spread of singular values, ranks and delta SD (stability of the covariance estimate only, not a
  confidence interval).

## Precision outputs (per model x SPOT)

- `A = L R S_theta` and its SVD (no `A^T A` formation). Singular values, right singular vectors, condition number.
- `local_numerical_rank` at relative cutoffs 1e-6, 1e-8 (primary), 1e-10, including all-zero and
  fewer-rows-than-columns cases.
- `weak_at_registered_scales`: right singular vectors with singular value < 1 (a unit change in scaled
  coordinates moves the descriptor vector by Mahalanobis distance < 1 under single-spectrum noise). Not a
  detection or identification criterion.
- Estimability per parameter j: with null-space basis V0 at the primary cutoff, `||V0^T e_j|| > 1e-8` ->
  `not_estimable_at_registered_tolerance`, SD null, reason `unbounded_in_linear_surrogate`. A rank deficit does
  not by itself make delta non-estimable.
- For estimable j: `sd_conditional = S_j / ||a_j||`;
  `a_j_perp = (I - A_rest A_rest^+) a_j`, `sd_nuisance_free = S_j / ||a_j_perp||`; `VIF_j = (ratio)^2`.
  No pseudo-inverse diagonal formula.
- Leave-one-nuisance-out for delta (same matrix, same whitening, one nuisance column removed), states:
  `finite -> smaller finite`, `estimability_restored_when_fixed`, `still_nonestimable`. Read as "precision if this
  nuisance were known", not as the cause.
- `iid_seven_potential_slope_sd_proxy = sd / sqrt(0.28 V^2)` (factor ~1.8898 per V), stated assumptions: all 7
  potentials, independent noise between potentials, the same R and Sigma_d at every potential, intercept, linear
  potential response, the same nuisance freedom, no drift or temporal correlation.
- Also reported: noise-free base value vs 200-replicate mean per descriptor; frequency of selection/maximum/
  preprocessing branch changes over the 200 replicates.
- `applicability_status`: `local_numerical_rank_deficient`, `nonlinear_flagged`, `step_dependent`,
  `covariance_limited`, or `linear_local` (all that apply are listed).

## Not done here

Paired-noise mean response matrix, spacing/ratio families, free eta or per-component shape, nonlinear profile
likelihood, any 4AB projection. Any such run needs its own frozen protocol.

## Outputs

New directory `.omc/state/band-v2.1-identifiability-20261014/` (never overwritten): manifest (code/protocol
sha256, seeds, source record ids, package versions), response and finite-change tables, covariance and whitening
diagnostics, SVD, estimability and SD tables, bootstrap stability, README with software/scientific/native status.
Script `scripts/band_v2_identifiability.py`; software tests in `tests/test_band_v2_identifiability.py` covering at
least: response [1,1] gives no finite individual SD; [1,0] keeps the first parameter estimable; unit invariance
under a 1e6 rescale of area units; `d(t) = t + t^2` passes the central-difference agreement but is flagged by the
finite-change check.
