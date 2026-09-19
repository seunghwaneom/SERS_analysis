# SERS Background Removal and Normalization

This guide describes the current staged NIR runner, not the legacy notebook
preprocessing path. The main implementation is in `sers_core/pipeline.py`,
`sers_core/preprocess.py`, `sers_core/config.py`, and
`SERS data analysis local.py`.

## Processing order and defaults

The staged workflow:

1. Loads and sorts the admitted spectra by increasing wavenumber.
2. Removes isolated spikes when despiking is enabled (the default).
3. Applies the selected intensity processing to the full recorded range.
4. Estimates the baseline on the relevant search/region context.
5. Discovers candidates, assesses selected regions, and fits the explicitly
   resolved analysis plan.

The default is `--normalization none`: native intensity is retained after
despiking, before baseline subtraction. It does not mean that background
correction is disabled. The runner does **not** normalize every spectrum to
0..1 by default.

For a new CLI request, the default speed profile is `balanced`, with an arPLS
baseline and no plot window (`--plot-scope none`). A saved analysis plan carries
its frozen preprocessing and fitting settings; replay does not silently replace
them with current command-line defaults.

## Background correction

Fluorescence, detector offsets, substrates, and optical drift can add a broad
background to a Raman spectrum. An uncorrected slope or curvature can bias peak
centers, widths, and amplitudes. Background correction addresses that additive
signal; intensity normalization addresses a different question.

### Region context

The built-in profile uses 25 cm^-1 of baseline context on either side of a
region, limited by the available spectrum:

```text
context = [region_low - context_pad_cm1, region_high + context_pad_cm1]
```

Context reduces reliance on region endpoints that may lie on a peak shoulder.
It does not guarantee an unbiased baseline; inspect the corrected spectrum and
residuals before interpreting a fitted center.

### Supported staged methods

| Selection | Role | Considerations |
| --- | --- | --- |
| `--baseline-method arpls` | Primary baseline; the `balanced` and `accurate` defaults | Smooth, iteratively reweighted baseline; inspect broad-peak subtraction and convergence. |
| `--baseline-method endpoint` | Primary baseline; the `fast` default | Fast straight-line estimate; sensitive to endpoint shoulders and curved background. |
| `--baseline-challengers iarpls,rolling_ball,snip` | Optional sensitivity checks with an arPLS primary | Challengers cannot become the final analysis baseline. |
| AsLS in a migrated saved plan | Migration-only input requiring explicit baseline review/replacement | Not a selectable current CLI primary. |

Legacy native helpers also contain ALS, polynomial, and `auto` paths. Their
options and fallback behavior are not the staged CLI contract.

arPLS balances agreement with the observed signal against baseline curvature:

```text
minimize sum(w_i * (y_i - z_i)^2) + lam * smoothness_penalty(z)
```

Its weights are updated using the residual distribution. A larger `lam`
penalizes curvature more strongly; a poorly chosen value can either follow a
peak or miss real background curvature.

The built-in arPLS parameters are `lam=1e5`, `tol=1e-6`, `diff_order=2`, with
`max_iter` selected by the CLI speed profile:

| Speed profile | Default primary | arPLS maximum iterations when selected |
| --- | --- | --- |
| `accurate` | arPLS | 50 |
| `balanced` | arPLS | 30 |
| `fast` | endpoint | 15 |

Use `--baseline-method`, not the removed `--background-method` option.
There is no `--arpls-niter` flag. Use a validated acquisition-profile JSON for
profile customization; inspect the resolved plan because speed selection also
sets the arPLS iteration budget for new CLI requests.

### Provider behavior

The staged pipeline uses `ProjectBaselineProvider` / `estimate_baseline`.
`pybaselines==1.2.1` supplies the supported library methods; endpoint uses the
separate project provider. Missing pybaselines is an explicit provider error,
not a silent fallback to a native implementation.

Inputs must have compatible dimensions, finite values, strictly increasing
wavenumbers, and sufficient points. Insufficient points are rejected rather
than silently substituting endpoint. On irregular grids exceeding the profile
spacing limit, the baseline is estimated on a uniform provider grid and
interpolated back; original observation arrays remain the fitting inputs.

Provider evidence records the version, requested/effective parameters, context,
grid diagnostics, and termination information. Cancellation is checked around
each bounded provider call; a library call itself is not interruptible.

## Intensity normalization

| CLI value | Meaning | Interpretation |
| --- | --- | --- |
| `none` (default) | Retain native intensity after optional despiking | Preserves intensity scale; still requires acquisition controls for quantitative comparison. |
| `minmax` | Independently transform each full-range spectrum to `(y - min(y)) / (max(y) - min(y))` | Useful for shape comparisons; removes absolute amplitude and offset information. |
| `background_match` | Begin with min-max spectra, estimate a shared background reference with major peaks excluded, then apply an affine or affine-linear correction to native observations | A cross-spectrum adjustment, not an absolute calibration; implausible or disjoint matches retain min-max values. |

Min-max uses the full recorded range before region selection, not each small
fitting region independently. This avoids stretching every weak local feature
to the same range, but strong outliers or unrelated bands can still dominate
the scale. Normalization is not universally more accurate: select it for the
scientific comparison, then inspect peak shape, baseline, and residuals.

`background_match` estimates its transform on the shared domain. Outside that
domain, the correction is an extrapolation. Review the recorded match method
and excluded peak intervals rather than assuming every record was matched.

The run specification and preprocessing provenance store the requested mode.
Per-record metadata distinguishes `none_native_intensity`,
`minmax_full_raw_wavenumber_range`, and
`background_match_major_peak_excluded_safe`; background-match metadata also
records its effective method, including fallback when applicable.

Neither min-max nor background matching preserves absolute enhancement factors
or concentration calibration. Native intensity alone is also insufficient for
those claims: retain acquisition conditions, internal standards, and substrate
controls.

## Current CLI examples

Run these from the project directory. Replace the fixture source with your
own folder of ASC spectra for experimental work.

Discover candidates with the default intensity policy and an arPLS baseline:

```powershell
python "SERS data analysis local.py" --base-dir "tests/fixtures/gui_analysis_visual/SPOT A1" --speed-profile balanced --baseline-method arpls --discover-only --write-analysis-plan "runs/example-discovery.json" --save-diagnostics "runs/example-discovery-diagnostics.json"
```

For an explicit min-max shape-comparison preview:

```powershell
python "SERS data analysis local.py" --base-dir "tests/fixtures/gui_analysis_visual/SPOT A1" --speed-profile fast --normalization minmax --discover-only
```

Assess a chosen region with the more expensive preset:

```powershell
python "SERS data analysis local.py" --base-dir "tests/fixtures/gui_analysis_visual/SPOT A1" --speed-profile accurate --baseline-method arpls --region 2215 2270 --write-analysis-plan "runs/example-assessment.json" --save-diagnostics "runs/example-assessment-diagnostics.json"
```

Assessment is not necessarily final analysis. Exit 3 means decisions are still
required; exit 4 means no eligible global model. Inspect the saved evidence and
make the required analyst decisions before replaying a resolved plan:

```powershell
python "SERS data analysis local.py" --base-dir "path/to/ASC-folder" --analysis-plan "path/to/resolved-plan.json" --report-output "runs/final-report"
```

The last command requires an existing validated, resolved plan; renaming an
assessment JSON does not resolve it. `--report-output` also supports eligible
no-global-model assessment reports and available independent fallback results.
An arbitrary unresolved/awaiting-decision result is not exportable through that
flag. Save plan/diagnostics without it when pausing for decisions.

## Explicit model decisions and output checkpoints

The following examples use PowerShell. Use the region IDs and eligible
family/count pairs printed by your own assessment. Repeat `--decide` for
multiple regions. A recommended eligible choice records `analyst_accept`:

```powershell
python "SERS data analysis local.py" --base-dir "path/to/ASC-folder" --analysis-plan "runs/assessment.json" --decide "REGION_ID" pseudo_voigt 1 --decided-by "Analyst name" --write-analysis-plan "runs/accepted.json" --report-output "runs/accepted-report" --plot-scope none
```

Any other eligible choice requires an explicit reason and records
`analyst_override`; the supplied text and analyst name are retained verbatim:

```powershell
python "SERS data analysis local.py" --base-dir "path/to/ASC-folder" --analysis-plan "runs/assessment.json" --decide "REGION_ID" asymmetric_pseudo_voigt 2 --decision-reason "Your assessment-based justification" --decided-by "Analyst name" --write-analysis-plan "runs/decision.json" --plot-scope none
```

These choices are examples, not preselected models. Decisions require a saved,
authenticated assessed/awaiting-decisions draft and a currently eligible choice.
They cannot accompany changed discovery geometry, `--discover-only`, GUI,
UV/Vis or publication modes. A reason unused by an override is rejected.
Existing identical partial choices retain their original audit; conflicting
choices or audit values are rejected. Input changes invalidate assessment
evidence before final fitting. Complete decisions advance through the existing
pipeline; a partial decision can remain an exit-3 checkpoint.

Plan, diagnostics and report destinations must be distinct, new paths.
If any destination already exists, the CLI rejects the invocation before
publishing companion outputs. Choose a new run name to retain prior evidence.

Console lines use a stable prefix followed by a JSON object of scalar fields:

| Prefix | Contents |
| --- | --- |
| `STAGED_SUMMARY:` | Lifecycle, exit code, counts, complete artifact paths, shown/total/omitted preview counts. |
| `STAGED_REGION:` | A region status/selection row and one row per eligible family/count. |
| `STAGED_BASELINE:` | Actual primary/challenger method, execution state and requested/completed/usable/failure counts. |
| `STAGED_NEXT_ACTION:` | Action, region, saved plan path, reason and runnable flag; a complete PowerShell command appears only when fully specified. |
| `ASC_ROW_LOSS:`, `ASC_ROW_LOSS_RECORD:` | Partial ASC row-loss accounting and up to three complete file previews after source deduplication. |

Full numerical diagnostics remain in `--save-diagnostics` JSON. Region previews
are limited to eight only when the complete plan is also saved; otherwise every
region and eligible choice is shown. A configured baseline is not evidence of
successful execution: missing legacy receipts are `evidence_unavailable`,
nonconverged results are unusable, and disabled challengers remain disabled.
Usable execution alone does not establish scientific robustness.

The next action distinguishes `persist_assessment`, `decide`,
`run_assessment`, `review_or_refit`, `review_range` and `inspect_artifacts`.
Override guidance remains non-runnable until the analyst supplies a reason.
Final report eligibility follows the existing resolved/independent/no-eligible
rules.

## Desktop fitting controls and calculation scope

The Tk fitting card shows the current final-fit effort and the separate
assessment budget. Changing final-fit effort preserves preprocessing and peak/
region selection while invalidating assessment/model decisions. Saved custom
effort values remain visible. CLI speed profiles also configure the discovery
baseline; consult the effective settings before comparing runs.

Independent symmetric `pseudo_voigt` fitting now supplies an analytic Jacobian
to the existing optimizer. The objective, native sampling grid, starts, bounds,
tolerances and covariance calculation are retained. Independent asymmetric fits
and the pooled voltage-set optimizer keep their existing derivative paths.
This optimization does not imply an end-to-end or global-fit speedup.

Requested report provenance includes endpoint leveling and processing order
when supplied. Methodology places enabled endpoint leveling after despiking
and before normalization; legacy plans do not invent missing settings.

## Dependencies and attribution

`requirements-lock.txt` pins the project's direct dependencies, including
pybaselines. It is not a fully transitive reproducibility lock.
The pybaselines BSD-3-Clause attribution is in `THIRD_PARTY_NOTICES.txt`.
