# CPA 2000 cm-1 band comparison strategy

## Scientific scope

The CPA feature is a dedicated comparison for the broad, overlapping band near 2000 cm-1. The literature supports overlap and potential-dependent intensity redistribution, but it does not prescribe a Lorentzian line shape, exactly three adsorption sites, fixed literature centers, or a linear center-potential response. The software therefore treats every peak curve as an empirical spectral component and does not label components as atop, bridge, hollow, or as a chemical species.

The standalone CPA action remains separate from candidate discovery. The same independent fitting engine also backs the automatic rejected-global fallback described below; this does not change source admission or preprocessing for other regions.

## Candidate models and fitting

Each native spectrum is fitted independently. There is no smoothing or interpolation and no global center-versus-potential constraint. A linear polynomial background and the peak model are optimized together by variable projection over all ROI points. The primary comparison contains five pseudo-Voigt candidates:

- one symmetric effective envelope;
- one asymmetric effective envelope;
- two symmetric empirical components;
- two asymmetric empirical components;
- three symmetric empirical components.

The symmetric one-envelope fit is the neutral baseline that was previously missing. Asymmetry is an alternative shape, not evidence for another mode. Initial centers are derived from the observed positive band-weight distribution, while deterministic multistarts also explore the full allowed center interval. No published peak positions are used as fixed centers or seeds.

Every candidate is checked for optimizer convergence, agreement among near-best starts, Jacobian conditioning and local covariance availability, physically bounded width, signal above noise, component separation, active parameter bounds, and structured residuals. The same candidate is then refitted with a narrower window and with a quadratic background. A decomposition is not identifiable when these checks fail or when component centers move by more than the configured sensitivity limit.

Each primary and sensitivity fit uses bounded automatic optimization. `CPABandSettings.max_optimization_rounds` defaults to 3 and accepts integers from 1 through 10; 1 preserves a single multistart batch. An ineligible fit adds independent deterministic starts on the next round, with a per-call evaluation allowance of `max_nfev * round`. Finite budget-exhausted starts continue from their last iterate rather than restarting. Their results replace the same start's evidence, so continuation is never counted as another independent start.

Converged-start evidence is retained across rounds. The strongest converged numerical solution is assessed against unchanged eligibility gates; a worse eligible basin cannot conceal a stronger flagged one. A fit stops when eligible or at the round limit. All five primary models are still compared, even if an earlier model becomes eligible. Passing a primary fit alone does not establish a preferred model: window/background sensitivity and the component-count policy below still apply. Persistent ineligibility is reported, never converted into eligibility by relaxing thresholds.

## Component-count policy

Model count and line-shape choice are interpreted separately. For each count (1, 2, or 3), the best eligible shape under AICc and BIC is found. A count is supported only when:

1. the AICc-best and BIC-best counts agree;
2. every competing eligible count is worse by at least 2 AICc units and at least 2 BIC units;
3. no rejected or unstable fit has a better score than the count-leading eligible fits; and
4. the count-leading fit or fits pass the window/background sensitivity checks.

If these conditions do not hold, the result remains ambiguous or review-required. The effective envelope remains the defensible descriptive result; an extra component is never selected to improve a downstream voltage regression or R2. If count is supported but symmetric versus asymmetric shape is unresolved, the report states `preferred_count` and does not claim one preferred line shape.

`band_centroid_cm1` is the fitted envelope centroid over the ROI. A one-component fitted center is reported as an `effective_envelope_center`. Multi-component centers remain auditable in the export, but they are `empirical_component_centers` and are interpretable as candidate normal-mode centers only when the decomposition passes the identifiability gates. Local center standard errors are conditional on the selected model and background; sensitivity drift is reported separately.

## Identity across potential

After all independent fits complete, identifiable multi-component fits receive descriptive `branch-N` labels within each metal/spot/model series. Restarted segments use distinct `segment-N-branch-M` labels. Polynomial best/runner-up assignment minimizes center discontinuity between adjacent measured potentials and deliberately ignores component intensity, so intensity redistribution cannot exchange labels. Count changes, unsupported fits, missing measurements and replicated voltages interrupt tracking. No linear or other center-potential function is fitted or imposed.

This assignment is post-fit tracking, not a joint fit. The report says so explicitly. If the best and second-best continuity assignments differ by no more than the configured center-drift tolerance, identity is marked `ambiguous_post_fit` and labels are withheld. Fits that fail primary or sensitivity identifiability are marked `not_identifiable`; tracking restarts after such a gap. The labels are empirical branches, not molecular or adsorption-site assignments.

## Outputs and use

The existing `manifest.json`, `records.json`, `models.csv`, `components.csv`, and `index.html` files and the `sers-cpa-band-report/v1` schema identifier are retained. The public writer accepts either the legacy four-model set or the current five-model set, and records the exact set in `manifest.json` under `model_keys`; a report batch cannot mix the two sets. A legacy four-model result is emitted with its original four keys and no missing-model warning. New analysis emits five models because it includes the symmetric envelope baseline, so consumers must enumerate `model_keys` rather than assume exactly four entries. The preferred-count, center-interpretation, branch-label, identity-status, and non-joint identity-note fields are additive. Raw arrays, fitted background, fitted components, residuals, parameters, input hashes, and sensitivity results remain available for audit.

Use the GUI or notebook **CPA 2000 cm-1 comparison** action, or call:

```python
run_cpa_band_analysis(records, output_dir)
```

To change the bounded search allowance without changing scientific thresholds:

```python
from sers_core.cpa_band import CPABandSettings, run_cpa_band_analysis

run_cpa_band_analysis(
    records, output_dir, CPABandSettings(max_optimization_rounds=3)
)
```

The report displays the round limit, actual `optimization_rounds`, and `optimization_termination` (`eligible` or `round_limit`) for primary and sensitivity fits. These diagnostics are also exported in JSON and CSV; `models.csv` retains primary-only rows. A recorded `not_recorded` termination denotes fit metadata that was not supplied, not successful optimization.

Pass admitted CPA records from `load_spectral_data(...).require_complete()`. The input spectra are never modified. Cancellation and atomic report publication follow the existing dedicated-path contracts.

## Automatic fallback after global assessment

The normal **Assess global models** action automatically completes independent analysis when a ready global assessment is `no_eligible_model` for a selected region whose bounds lie within 1900–2120 cm-1 and enclose 1950–2050 cm-1. It uses the exact selected ROI and admitted original raw spectra, not globally baseline-subtracted spectra. This fallback is not restricted to CPA filenames.

For N selected candidate peaks, every spectrum is compared against counts 1 through N with both symmetric and asymmetric pseudo-Voigt shapes. Unlike the standalone five-model comparison, this includes asymmetric three-component fits and supports larger selected pools. Independent settings explicitly retain the 80 cm-1 maximum FWHM, three bounded optimization rounds, simultaneous background fitting, and window/background sensitivity checks. They do not relax the global profile's width limit or other eligibility gates.

Every admitted record appears as an independent result or an explicit record error. The original global rejection and assessment-input hash remain attached to `AnalysisResult.voltage_independent_results`; the draft remains globally unresolved. Independent convergence does not establish a supported component count or global eligibility.

Tk and notebook results expose native fit/background/components/residuals plus center, component area and FWHM versus voltage. Unidentified components remain diagnostic points, not connected tracks. Local uncertainties are conditional on each independent model; no joint covariance or global Stark slope is inferred. Completed independent results can be exported without approving an ineligible global model.

**Run final analysis** also accepts completed independent fits in Tk and notebook. It calls `finalize_voltage_independent_analysis(result)` without rerunning numerical fits and publishes `voltage_independent_finalized=True`, retaining the fit/center/area/FWHM inspector and export. Review flags do not block this diagnostic finalization; a result containing only record errors does. Other global regions and error-only regions remain explicitly unresolved. Source/profile changes invalidate the finalized result. Report schema v2 records the independent final state and finalized/unresolved region IDs; existing v1 assessed reports remain readable without being promoted.

`write_voltage_independent_report(result, output_dir, cancel_check=...)` publishes the root `index.html`, `voltage_independent_manifest.json`, complete record ledger, hashed native spectra and linked per-region reports. `load_voltage_independent_report_manifest(...)` validates the original global evidence and native/fit assets. The CLI's optional `--report-output DIRECTORY` uses this report for completed fallback results; source spectra and GUI recovery files are not rewritten.
