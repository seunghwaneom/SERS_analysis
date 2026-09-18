# Native-spectrum CC model comparison

The Python API, CLI and main desktop GUI compare **S-free**, **E-ratio**, and **F-dark** for one metal/spot voltage series. CC results are isolated from existing CPA-band, staged-fit and UV/Vis results. Marimo is unchanged. No adsorption site or molecular mechanism is assigned.

## Main desktop GUI

Run `python "SERS data analysis local.py"` (or add `--gui`). Load spots, select one original spot, and confirm peak regions using the existing peak-selection workflow. In CC mode, click two or more confirmed CC peaks. The first two by wavenumber become the comparison pair automatically; the pair can be changed. Every additional selected CC peak is fitted as a common independent component. **CN nuisance is optional** and is included only when assigned. Fitting windows and center bounds come from the confirmed selection.

The native pre-fit source selector currently identifies a spot, not an independent voltage subset. CC reuses all original applied-voltage records for that selected spot and displays their voltages, record count and excluded OCV/non-applied count before execution. The post-fit gallery voltage selector remains a display filter, not an input selector. Summed/mean spot records are not valid CC inputs.

Each role refers to an individual confirmed candidate, including candidates sharing a grouped region. Its observed window is the containing selected region. Its center interval uses the existing `candidate_region_bounds` policy intersected with that region. Overlapping observation windows are merged to avoid double-counting samples. Overlapping CC center intervals retain their original bounds with joint center-order constraints. Missing pair assignments, duplicate roles and empty intersections block execution.

Other confirmed peaks need not be removed from peak analysis. Only the selected CC components, optional assigned CN and their containing regions define the comparison. Other candidates are identified in the selection audit. Three or more CC components are supported, while S/E/F interpretation remains about the chosen pair.

Leave **Noise σ** blank (or enter `auto`) to estimate it from the selected original counts using the existing first-difference MAD estimator. Each disjoint window is evaluated separately; window estimates are pooled by median within each record, then across records. Every selected source must be estimable. The displayed estimate and audit preserve source/window coverage and hashes. A numeric entry uses the caller-supplied calibration instead.

**Instrument σ** still requires a positive calibrated Gaussian width. Native sample spacing and sample peak width do not establish instrument resolution; automatic noise estimation cannot supply it. CC fitting consumes the selected **original native spectral counts**, without the peak-discovery preprocessing. All three models use the same selected components and observed domain.

Run and cancel use the existing main controls without blocking Tk. The shared result area provides scores/flags, selectable native spectra/components/residuals, voltage trends, the g/kappa profile and original-run audit data. Cancel discards partial comparisons. Existing peak-analysis results remain separate from CC evidence, and concurrent analyses are blocked until the worker stops.

The shared export action saves the displayed run without refitting to a new report directory. Editing source/spot/peak/calibration settings invalidates the displayed CC evidence; late completions from a stale selection are discarded. Already exported evidence is not rewritten. Open/failed/weak profiles remain identification-withheld.

## Run the synthetic example

Use the repository's Python environment and existing NumPy/SciPy dependencies. From the repository root:

```console
python scripts/run_cc_mechanism_validation.py --protocol scripts/cc_mechanism_synthetic_protocol.json --output cc-synthetic-run
python scripts/run_cc_mechanism.py --manifest cc-synthetic-run/demo-manifest.json --output cc-cli-report
```

Both destinations must be new. Open `cc-cli-report/index.html` in a browser; no server or external JavaScript service is required. The first command generates fresh synthetic spectra, fits all three candidates, evaluates exact F-generating profile points, and saves a report, an ASC manifest, per-case evidence, and `summary.json`. The second exercises the ordinary ASC intake and report CLI.

The supplied protocol was declared before its outcomes: four scenarios, two repetitions each, including weak curvature and an exactly affine/constant-ratio empirical pair. It is a bounded numerical exercise, **not** calibrated coverage or a measurement-validation corpus. Zero wrong selections accompanied by abstention is not demonstrated discrimination. A zero coverage denominator means unavailable evidence, not zero or perfect coverage. Failed/global-challenged or numerically unqualified fits are excluded from that denominator but retained in the detailed results. No measured or holdout data are included.

Only `E-ratio` and `F-dark` are supported generating families. Any other family label rejects the entire protocol before its output directory is created.

## Input manifest

Paths are relative to the manifest. ASC loading and filename/path metadata use `sers_core.io.load_spectral_record`; the manifest cannot override voltages or relabel OCV. For example, the following numbers describe the synthetic example, **not universal instrument/noise calibrations**:

```json
{
  "schema_version": "sers-cc-input/v1",
  "settings": {
    "windows_cm1": [[1940, 2070], [2100, 2260]],
    "center_bounds_cm1": [[1960, 2070], [2100, 2205], [2210, 2240]],
    "instrument_sigma_cm1": 2.5,
    "noise_sigma_counts": 0.3,
    "starts": 6,
    "max_nfev": 600,
    "profile_points": 5,
    "profile_starts": 2,
    "g_bounds_cm1": [0, 100],
    "kappa_bounds": [0.25, 4]
  },
  "files": [
    "inputs/Au/CPA/SPOTA1/CPA_-0.4V.asc",
    "inputs/Au/CPA/SPOTA1/CPA_0V.asc",
    "inputs/Au/CPA/SPOTA1/CPA_+0.4V.asc"
  ]
}
```

Admission requires:

- At least three distinct finite **applied** voltages, unique record paths, and one consistent known metal and source-spot directory. Different acquisition roots are not pooled merely because their spot folder names match; conflicting known compound labels are rejected.
- Matching finite one-dimensional arrays, strictly increasing native wavenumbers, and no duplicates. Arrays are copied for fitting, not sorted, interpolated, or changed in place.
- Disjoint, non-touching windows with sufficient native samples and samples bracketing each declared center interval. The first two center bounds define the comparison pair; additional selected CC components and optional CN follow. A bracketed center interval may lie between native samples; initialization remains continuous and does not require a sample inside that interval.
- Explicit positive calibrated Gaussian instrument standard deviation (cm⁻¹), and positive noise standard deviation (counts). Noise is either declared known or marked `noise_sigma_basis="estimated"`; GUI estimates are fixed across all models. The independent, homoscedastic Gaussian noise assumption remains conditional and its estimation uncertainty is not propagated.

Invalid or mixed-domain files fail the request; they are not silently skipped. Provenance retains a detached JSON-safe snapshot of each acquisition: full original arrays, metadata, record path, voltage, metal, datetime, suffix, spot folder/letter, and resolved source-spot identity. Its input SHA-256 hashes that same retained snapshot, including samples outside the fitted windows. CLI errors return code 2; interruption returns 130. No completed report is claimed if all candidates fail.

## API

```python
from sers_core.cc_mechanism import CCFitSettings, compare_cc_models, profile_cc_point
from sers_core.cc_mechanism_reporting import save_cc_mechanism_report
from sers_core.io import load_spectral_record

records = [load_spectral_record(path) for path in asc_paths]
settings = CCFitSettings(**declared_settings)
comparison = compare_cc_models(records, settings)
report_path = save_cc_mechanism_report(comparison, new_report_directory)
payload = comparison.to_payload()
```

`asc_paths`, `declared_settings`, and `new_report_directory` are caller-supplied inputs; the generated demo manifest contains a runnable set. Cancellation callbacks on fitting, exact-point profiling, and report publication follow the project convention: **raise to cancel**. Cancellation inside the numerical solver is not converted into a failed optimizer start.

For a caller-declared off-grid point, `profile_cc_point(records, settings, g=..., log_kappa=..., initial_parameters=...)` performs the same nuisance reoptimization used by the joint grid. `initial_parameters` is optional and may be the F-dark model's reported parameter dictionary. It returns all starts, the best converged conditional solution when available, projected nuisance parameters, flags, and input provenance. The fixed point must lie inside the declared computational bounds. This API is not a confidence-interval calculator.

## Shared likelihood and model meaning

Every candidate uses the same native points, noise, full-axis **unit-area Voigt** profiles, and all component tails in every observed window. There is no finite-window renormalization. One Lorentz HWHM per selected component is fitted and shared across voltage; the Gaussian instrument width remains fixed. Reported FWHM is that of the complete Voigt profile, not twice its Lorentz parameter.

Additional CC components and optional CN each have an affine center and an independent nonnegative area per record. Each record/window has an unconstrained affine background. These are common nuisances, outside the two-state CC interpretation. Background slopes use a centered window-span-scaled coordinate.

Writing `u = voltage - voltage_reference` (the mean voltage by default):

| Candidate | CC centers | Projected CC intensity |
| --- | --- | --- |
| S-free | Two independent affine centers | Two independent nonnegative full-line areas per record |
| E-ratio | Two independent affine centers | One nonnegative total area multiplying `(phi_low + R*phi_high)/(1+R)`, with `log(R)=a+b*u` |
| F-dark | Eigenvalues of `[[f0+mf*u, g], [g, b0+mb*u]]` | One nonnegative scale `C` multiplying `p_low*phi_low + kappa*p_high*phi_high` |

For F-dark, `delta=f-b`, `D=hypot(delta,2*g)`, and `p_low/high=(1 ∓ delta/D)/2`. Coupling `g` is constant and nonnegative; `kappa` is unknown, positive, and constant. **C is not the total observed CC area unless kappa=1.** Areas have counts·cm⁻¹ units; probabilities cannot be substituted for peak heights. Observed eigenvalues, rather than bare-state frequencies, obey the declared CC center bounds. Unknown constant kappa is not asserted to cause universal structural nonidentifiability.

The likelihood projects constrained amplitudes and unconstrained backgrounds jointly. Preliminary independent unit-area fits and prominence-ranked native peaks initialize the nonlinear search; they do not enforce ratios after fitting. The constrained minimizer is SciPy SLSQP, with analytic Voigt/mixing derivatives and analytic observed-center constraint Jacobians. Minuit is not added: parameter box limits alone cannot enforce the coupled, per-voltage F-dark eigenvalue bounds, and replacing those bounds with penalty terms would change the problem.

During each nonlinear solve, the fixed background-projected observations are reused and residuals are evaluated directly in the projected space. Background coefficients are reconstructed only for output curves, rather than solving the same background least-squares problem at every optimizer evaluation. NNLS amplitudes, hard center bounds, computational budgets and scientific qualification rules are retained. Deterministic local/broad multistarts and bright/dark orientations retain successes, failures, bounds, evaluation counts, and objectives. This acceleration is specific to CC fitting; existing individual peak fitters are unchanged.

For `q` records, `w` windows and `m` selected components (including the pair):

- `common = extra_centers(2*(m-2)) + linewidth(m) + extra_areas((m-2)*q) + background(2*w*q)`.
- `k(S-free) = 4 + 2*q + common`.
- `k(E-ratio) = k(F-dark) = 6 + q + common`.

All projected coefficients count. Sigma is fixed during fitting, so no fitted-noise parameter is added. For automatically estimated sigma, likelihood, AICc/BIC and profile values are conditional on that plug-in estimate and do not account for its uncertainty. AICc and BIC use the full Gaussian likelihood, including its normalization; undefined AICc is unavailable, not fabricated.

## Numerical and scientific status

Optimizer success is not global-optimum certification. `max_nfev` limits joint objective/gradient calls per start; final evidence evaluation is additional. Difficult searches can exhaust the limit. Changing computational settings creates a new analysis, not justification to erase previous failures.

Official descriptive preference requires unqualified multistart evidence for **every** rival, AICc/BIC agreement, and gaps beyond the declared selection and numerical basin margins. Failed starts, multiple found basins, active constraints, or weak branches qualify a result. Scores and fitted curves can remain useful for inspection while selection is withheld. Small score differences do not establish a mechanism.

The joint `(g, log(kappa))` grid fixes those two coordinates and refits all remaining bare centers/slopes, widths, CN, amplitudes, and backgrounds. Endpoints are preserved; inserting the found optimum may add one row/column. Display cells represent sampled pairs, not interpolated intervals.

- `profile_points=0` explicitly skips the profile and leaves g unidentified.
- Failed/unverified nodes, open numerical boundaries, multiple regions/basins, active constraints, equal bare slopes, `g=0`, or absent/weak branches withhold identification.
- Conditional grid fits and exact off-grid fits retain their own active zero-area, weak-branch, nonlinear-bound, and degeneracy qualifications; likelihood values alone do not qualify a node.
- A profile node beating the reported global fit is preserved with **negative** delta chi-square and invalidates its convergence claim; it is not clipped to zero.
- The default reference `5.991464547107979` is a **nominal two-parameter likelihood contour, not calibrated coverage**.
- Even `bounded_nominal_profile` means bounded on the declared sampled grid only. No physical confidence interval is returned.

All F conclusions remain conditional on a dark combination state, constant g, constant relative response, and the declared line-shape/noise assumptions. Native Tk integrates the comparison into peak selection; marimo is unchanged. The HTML report remains available as an export of the captured comparison.

## Report artifacts and overwrite protection

- `index.html`: model/record selection, native signal/background/components, standardized residuals, center/area/ratio/FWHM trends, sampled joint profile, assumptions, starts, and provenance.
- `comparison.json`: full strict-JSON evidence, native indices/arrays, failures, parameter accounting, and conditional refits.
- `models.csv`: objective, likelihood, IC values, counts, and qualifications.
- `components.csv`: per-record full-line areas, centers, and Voigt FWHM. Formula-like text is escaped for spreadsheet safety; numeric values remain numeric.

Publication uses a new directory and exclusive hard links from staging, with `index.html` published last. Existing directories and concurrent destination-file collisions are refused. The destination filesystem must support hard links. Rollback checks staged file identity, size, modification time, and a content digest, preserving detected replacements or edits by another writer. This is best-effort protection, not an atomic conditional unlink: concurrent mutation between the final check and unlink cannot be excluded. Report admission checks residual arithmetic and strictly increasing integer native-index provenance, matching it to the retained source snapshot when present. Metadata is escaped in HTML and retained faithfully in JSON.

Focused behavior checks:

```console
python -m pytest tests/test_cc_mechanism.py tests/test_cc_optimizer.py tests/test_cc_mechanism_reporting.py tests/test_cc_mechanism_validation.py tests/test_cc_main_entry.py tests/test_cc_gui_integration.py -q
```
