# SERS analysis

Research software for staged Raman/SERS peak analysis, potential-dependent
spectral comparisons, and an isolated UV/Vis workflow. The project reads raw
acquisition folders, keeps source and quality-control metadata attached to each
record, supports explicit analyst decisions, and evaluates final spectral fits
on the acquired wavenumber coordinates.

The command-line interface, Tk desktop application, and Panel browser console
reuse the analysis code in `sers_core`. Notebook-compatible controls also remain
available. The `nir` name in the code and CLI is a historical modality label for
the Raman/SERS path; consult acquisition metadata for the excitation wavelength.
The optional observed-potential-response and calibrated-CC analyses have their
own input, calibration, and interpretation contracts.

Dependency versions below follow this checkout's manifests and lockfiles.
Detailed protocols and historical design decisions are linked where relevant.

## Quick start

From a repository checkout, use **Python 3.13 or newer** and
[uv](https://docs.astral.sh/uv/getting-started/installation/). These commands work
on Windows, macOS, and Linux.

**Environment choice:** uv uses `.venv` by default. If that directory already
contains a pip-managed environment, set `UV_PROJECT_ENVIRONMENT` to a separate
directory before syncing; see [environment isolation](#environment-isolation).
`uv sync` removes packages outside the selected project dependencies.

```sh
uv sync --locked
uv run --locked sers-panel
```

The console opens at <http://127.0.0.1:5006>. For Korean display text, run
`uv run --locked sers-panel --lang ko`. Begin at **1. Data & cohort**, select the
acquisition folder, and apply the source settings. Follow
[USER_WORKFLOW.md](docs/USER_WORKFLOW.md) for the six-stage analysis.

The uv launcher uses the port directly. On Windows, the optional
[`SERS panel.cmd`](SERS%20panel.cmd) launcher also checks for an occupied port
when called without arguments; its separate pip environment is described
[below](#panel-with-pip).

## Contents

- [Quick start](#quick-start)
- [Analysis workflow](#analysis-workflow)
- [Installation and entry points](#installation-and-entry-points)
- [Code structure](#code-structure)
- [Scientific and numerical contracts](#scientific-and-numerical-contracts)
- [Papers and methodological references](#papers-and-methodological-references)
- [Open-source dependencies and attribution](#open-source-dependencies-and-attribution)
- [Development and code-navigation tools](#development-and-code-navigation-tools)
- [Verification and reproducibility](#verification-and-reproducibility)
- [Documentation map](#documentation-map)

## Analysis workflow

The Panel console presents six stages for a single dataset. The source of each
decision and the identity of the records remain attached throughout the workflow.
See [USER_WORKFLOW.md](docs/USER_WORKFLOW.md) for the actual controls and
[FIT_WARNINGS.md](docs/FIT_WARNINGS.md) for the current staged-v2 fit policy.

| Stage | Main work | Result to inspect |
| --- | --- | --- |
| 1. Data & cohort | Select files/folders, apply source and preprocessing settings, review admitted/excluded records, and select the experimental cohort. | Source identities, metadata conflicts, exclusion reasons, and observed spectral coverage. |
| 2. Background & SPOT mean | Inspect corrected records and descriptive SPOT means. Repeats are averaged within a SPOT/condition, then SPOT means receive equal weight. | Baseline behavior, contributing SPOTs, and between-SPOT sample SD. Display means do not replace fitting records. |
| 3. Candidates & regions | Discover supported candidates, select peaks, and create candidate-based or manual fitting regions. | Candidate support, region bounds, overlap, and the model alternatives to compare. |
| 4. Model fitting & review | Compare finite solutions and diagnostics, optionally increase the search budget, explicitly confirm models, run final analysis, and approve the result and evidence review (4.4). | Native-grid fits, minimum-chi-square solutions, AICc recommendations, residuals, parameter boundaries, covariance, warnings, and the potential-dependence gallery described below. |
| 5. Potential summary (+ optional joint fit) | Review fitted positions and other spectral quantities by potential; use the separately reviewed joint potential-response route when needed. | The declared estimator, potential range, uncertainty status, and sensitivity of the result to model assumptions. |
| 6. Approve & save figure and data | After the 4.4 approval, prepare a figure and CSV (6.1), approve them with a new destination folder (6.2), and save the approved package (6.3). Other report and sensitivity saves are separate. | Result identity, settings, source provenance, manifests, and the exact exported quantities. |

In **Multiple datasets** mode, the comparison output is saved during stage 4
and viewed in stage 5, which is titled **Comparison results**; that workflow
does not use stage 6.

**Peak centre versus potential.** The **Potential dependence** tab of the
stage-4 gallery shows, for each region component, every SPOT's fitted centres
against applied potential. Its slope box lists (a) the mean ± SD of per-SPOT
OLS slopes beside the registered GLS mean; (b) a joint refit of the SPOT-mean
spectrum in which width, mixing, and asymmetry are shared across potentials,
with a free-shape diagnostic and a provisional warning when the maximum
per-potential RMSE ratio (joint/free) exceeds 1.2; (b′) an OLS fit of the
equal-weight mean of SPOT centres; and (c) the registered all-SPOT slope. A
companion view excludes the SPOT farthest from the mean of the others (it needs
at least three SPOTs and three common potentials), and the **Overall trend**
tab compares the checked-SPOT mean with the all-SPOT mean. These views are
interactive-only: they are not exported gallery figures and do not change the
registered slopes.

**Current model policy.** `best_finite_native_chi2_aicc/v2` keeps finite fits
available for review, recommends among comparable finite AICc values, and
retains optimization, residual, baseline, and identifiability warnings. Analysts
review that evidence before accepting a model. The CLI's automatic-confirm route
applies additional warning gates.

**Extra search.** Panel **Search further** is available before any model
decision has been confirmed and doubles both assessment budgets. CLI
`--extra-search FACTOR`, with `FACTOR >= 2`, accepts an assessed or
awaiting-decisions plan, including one with partial decisions, in a separate
call from `--decide`. Changed assessment inputs invalidate the previous evidence
hash, clear the old decisions, and trigger reassessment. Review the new
assessment and its comparison with the previous one before confirming models.
Source records and regions stay fixed.

The CLI scales the stored `fit_attempts` and `fit_maxfev` budgets. For imported
plans with different assessment and final-fit budgets, check that the new
assessment budgets actually increase; unchanged evidence can reuse the previous
assessment and its decisions. See [FIT_WARNINGS.md](docs/FIT_WARNINGS.md).
Doubling starts and evaluations per start can require roughly four times the
search work. [ITERATIVE_FIT_RECOVERY.md](docs/ITERATIVE_FIT_RECOVERY.md) describes
the earlier multi-round recovery policy.

Additional analysis paths are intentionally distinct:

| Path | Purpose and boundary | Implementation / guide |
| --- | --- | --- |
| Multiple datasets | Run each cohort independently, establish molecule-specific common windows, and compare saved quantities with OCV/non-electrochemical references kept separate. | [multicohort.py](sers_core/multicohort.py), [MULTICOHORT.md](docs/MULTICOHORT.md). |
| Independent CPA band analysis | Fit empirical components independently for each native record, with background and sensitivity evidence. Post-fit branch tracking is not a shared-shape global fit. | [cpa_band.py](sers_core/cpa_band.py), [CPA_BAND_COMPARISON.md](docs/CPA_BAND_COMPARISON.md). |
| Calibrated CC comparison | Compare the declared CC pair using S-free, E-ratio, and F-dark models with an independently supplied positive instrumental Gaussian width. | [cc_mechanism.py](sers_core/cc_mechanism.py), [CC_MECHANISM_COMPARISON.md](docs/CC_MECHANISM_COMPARISON.md). |
| Observed potential response | Jointly compare redistribution, center response, and width response in reviewed original spectra, including an explicitly reviewed 2176 role. Unknown instrument calibration remains unknown. | [potential_response_workflow.py](sers_core/potential_response_workflow.py), [POTENTIAL_RESPONSE.md](docs/POTENTIAL_RESPONSE.md). |
| Band descriptors and sensitivity | Evaluate finite-window observables and controlled background/shape/identifiability trials under a frozen protocol. | [band_observables.py](sers_core/band_observables.py), [protocols](docs/protocols/). |
| UV/Vis | Load wavelength-based spectra and generate their own summaries/plots. | [uvvis.py](sers_core/uvvis.py). |

The independent CPA API remains available. The current default staged-v2
pipeline does not automatically rerun rejected global fits through CPA;
references to that behavior in older guides concern the earlier policy and
historical independent-result compatibility.

## Installation and entry points

Run the examples from the repository root with **Python 3.13 or newer**, as
declared in [pyproject.toml](pyproject.toml). Check `python --version` before
creating a pip environment. On systems where Python 3 is named `python3`, use
that command for environment creation.

### Environment isolation

Use a separate environment for each installation route: `.venv` for uv,
`.venv-cli` for the pip CLI/Tk examples, and `.venv-panel` for the Windows Panel
launcher. [uv's exact synchronization](https://docs.astral.sh/uv/concepts/projects/sync/#handling-of-extraneous-packages)
removes packages that are outside the selected installation, including manually
installed pip packages. If an existing `.venv` must be retained, choose another
uv environment before running `uv sync` or `uv run`:

```powershell
# Windows PowerShell
$env:UV_PROJECT_ENVIRONMENT = ".venv-uv"
```

```sh
# macOS / Linux
export UV_PROJECT_ENVIRONMENT=.venv-uv
```

### CLI / Tk with pip

**Windows (PowerShell):**

```powershell
python --version
python -m venv .venv-cli
.\.venv-cli\Scripts\python.exe -m pip install -r requirements-lock.txt
.\.venv-cli\Scripts\python.exe "SERS data analysis local.py" --help
.\.venv-cli\Scripts\python.exe "SERS data analysis local.py" --gui
```

**macOS / Linux:**

```sh
python3 --version
python3 -m venv .venv-cli
.venv-cli/bin/python -m pip install -r requirements-lock.txt
.venv-cli/bin/python "SERS data analysis local.py" --help
.venv-cli/bin/python "SERS data analysis local.py" --gui
```

Using the environment's interpreter explicitly avoids ambiguity about which
Python installation runs the analysis. Tk also requires a Python installation
with Tcl/Tk support and a graphical desktop session.

### Panel with pip

**Windows (PowerShell):**

```powershell
python -m venv .venv-panel
.\.venv-panel\Scripts\python.exe -m pip install -r requirements-panel-lock.txt
& ".\SERS panel.cmd"
```

The launcher uses `.venv-panel` and serves on port 5006 (or `SERS_PANEL_PORT`).
Without arguments it first checks whether that port is free or already used by
a running SERS Panel server. With any argument, for example `--port 5010`, the
arguments go straight to the Panel entry point, this check is skipped, and
`SERS_PANEL_PORT` is ignored.

The console displays English by default. To select Korean and keep the
launcher's port check:

```powershell
$env:SERS_UI_LANGUAGE = "ko"
& ".\SERS panel.cmd"
```

**macOS / Linux:**

```sh
python3 -m venv .venv-panel
.venv-panel/bin/python -m pip install -r requirements-panel-lock.txt
.venv-panel/bin/python "SERS data analysis panel.py"
```

With the selected environment active, `python "SERS data analysis panel.py"`
is the same entry point on all three operating systems. Direct Python and uv
launches use `--port` for a custom port and bypass the Windows launcher's port
check. Language selection affects display text; record identities and exported
scientific values are language-independent. A browser folder picker selects
paths on the machine running the Panel server. See [PANEL.md](docs/PANEL.md).

### Packaged application with uv

The [Quick start](#quick-start) installs the base and Panel stacks, including
pandas, from `uv.lock`. Use `--locked` to check the existing lockfile against
project metadata and report mismatches instead of updating it automatically.
For the CLI option reference in that environment:

```sh
uv run --locked python "SERS data analysis local.py" --help
```

For the development environment and test runner:

```sh
uv sync --locked --group dev
uv run --locked python -m pytest -q
```

### Dependency manifests

| File | Meaning |
| --- | --- |
| [requirements.txt](requirements.txt) | Base requirements, mostly with version ranges; pybaselines is exact-pinned. |
| [requirements-lock.txt](requirements-lock.txt) | Exact pins for the eight listed base dependencies. pip still resolves their transitive dependencies. |
| [requirements-panel.txt](requirements-panel.txt) | Includes the base requirements and adds Panel and HoloViews. |
| [requirements-panel-lock.txt](requirements-panel-lock.txt) | Includes the base pins, adds exact Panel/HoloViews pins, and also pins Bokeh and Param. It is not a full transitive lock. |
| [pyproject.toml](pyproject.toml) | Packaged application metadata, Python requirement, base/Panel/pandas dependencies, `sers-panel` entry point, Hatchling build backend, and pytest development group. |
| [uv.lock](uv.lock) | Resolved dependency graph for the packaged project. This is a different level of locking from the pip requirements pin lists. |

### CLI and Python API

`"SERS data analysis local.py" --help` is the option reference. The staged path
supports explicit sources, discovery, saved plans, model decisions, and reports.
For example, to discover candidates and save a plan for review:

```powershell
.\.venv-cli\Scripts\python.exe "SERS data analysis local.py" `
  --base-dir "D:\SERS\acquisition" `
  --analysis-type nir `
  --discover-only `
  --write-analysis-plan "D:\SERS\plans\discovery.json"
```

Relevant options include `--data-root`, `--analysis-plan`, `--report-output`,
`--frozen-protocol`, `--normalization`, `--extra-search`,
`--covariance-conditioning`, and `--width-parametrization`. Extra search requires
an existing `--analysis-plan` and a distinct `--write-analysis-plan`; see
[FIT_WARNINGS.md](docs/FIT_WARNINGS.md) for the constraints.

The default `--normalization none` disables intensity normalization. Despiking,
endpoint leveling, and baseline correction are separate settings; it does not
mean that all preprocessing is disabled.

The CPA convenience API is `sers_core.cpa_band.run_cpa_band_analysis(records,
output_dir)`. Its inputs are the corresponding `SpectralRecord` objects; this
function name is not a CLI flag. The potential-response route starts with
`--task potential_response`, a source, and `--potential-review-output`; running
it requires explicitly reviewed settings as described in
[POTENTIAL_RESPONSE.md](docs/POTENTIAL_RESPONSE.md).

## Code structure

### Repository map

| Path | Responsibility |
| --- | --- |
| [SERS data analysis local.py](SERS%20data%20analysis%20local.py) | CLI parser, modality/task dispatch, plan resolution, and Tk entry point. |
| [SERS data analysis panel.py](SERS%20data%20analysis%20panel.py), [SERS panel.cmd](SERS%20panel.cmd) | Browser-console entry point and Windows launcher. |
| [sers_core/](sers_core/) | Data contracts, preprocessing, numerical analysis, workflows, evidence, plots, and exports. Some notebook/UI compatibility helpers also remain here. |
| [sers_local_gui/](sers_local_gui/) | Tk controller/state, frames, task-specific review, and desktop figure handling. |
| [sers_panel/](sers_panel/) | Panel application shell, session state, six-stage sections, display text, and theme. |
| [config/acquisition_profiles/](config/acquisition_profiles/) | Versioned acquisition/analysis profile settings. |
| [scripts/](scripts/) | Explicit validation, comparison, solver, and band-descriptor research runners. |
| [tests/](tests/) | Unit, contract, regression, UI-state, numerical, and export tests, plus bounded fixtures. |
| [docs/](docs/) | User guides, scientific contracts, design decisions, historical reviews, and frozen research protocols. |
| [SERS data analysis.ipynb](SERS%20data%20analysis.ipynb), [SERS data analysis local.ipynb](SERS%20data%20analysis%20local.ipynb), [SERS UV Vis.ipynb](SERS%20UV%20Vis.ipynb) | Notebook entry surfaces and earlier notebook workflows. The removed marimo surface is a separate historical UI. |

### Core records, preprocessing, and staged fitting

| Modules | Main objects / entry points | Responsibility |
| --- | --- | --- |
| [types.py](sers_core/types.py), [config.py](sers_core/config.py), [run_spec.py](sers_core/run_spec.py), [scenarios.py](sers_core/scenarios.py) | `SpectralRecord`, `AnalysisPlanDraft`, `ResolvedAnalysisPlan`, and result types in `types.py`; `AnalysisConfig` in `config.py`; run specifications | Represent spectra and settings; validate and serialize record identities, candidate/region decisions, model choices, and reproducible run plans. |
| [io.py](sers_core/io.py), [reference_records.py](sers_core/reference_records.py) | `load_spectral_record`, `load_spectral_data`, admission results | Read acquired samples and filename/footer metadata, retain source identity and exclusion reasons, and distinguish applied potentials from reference records. |
| [preprocess.py](sers_core/preprocess.py), [discovery_background.py](sers_core/discovery_background.py) | `despike_spectrum`, `ProjectBaselineProvider`, `als_baseline`, `arpls_baseline` in `preprocess.py`; `prepare_discovery_background` in `discovery_background.py` | Audited despiking, endpoint leveling, baseline estimation, normalization, and noise estimates; keep requested/effective settings and provider provenance. |
| [candidate_discovery.py](sers_core/candidate_discovery.py), [fit_window_review.py](sers_core/fit_window_review.py) | Candidate discovery and region-support evidence | Find candidate bands, retain support information, and review regions before fitting. Discovery decisions are separate from final fit acceptance. |
| [pipeline.py](sers_core/pipeline.py) | `run_analysis`, `run_analysis_on_records` | Prepare recorded inputs, discover/assess alternatives, apply explicit plan decisions, and assemble final native-grid results. |
| [models.py](sers_core/models.py), [fitters.py](sers_core/fitters.py) | Line profiles in `models.py`; `StagedRegionFitter`, `build_voltage_matrices`, `assess_region_models` in `fitters.py` | Evaluate line profiles, optimize bounded multistart fits, share shape within a voltage matrix, compare models, and retain covariance/diagnostic evidence. |
| [background_projection.py](sers_core/background_projection.py), [spectral_projection.py](sers_core/spectral_projection.py) | Linear projection primitives | Separate suitable linear background/amplitude terms from nonlinear spectral parameters, with the constraints defined by the calling analysis. |
| [analysis.py](sers_core/analysis.py) | `compute_correlated_slope_inference` | Estimate potential slopes after peak fitting, using center covariance when it is available and suitable. |
| [extra_search.py](sers_core/extra_search.py) | Fixed-plan reassessment support | Increase optimization budgets and compare old/new per-model evidence without changing the scientific input plan. |
| [spot_summary.py](sers_core/spot_summary.py), [spot_combination.py](sers_core/spot_combination.py) | `summarize_spots`, `build_spot_mean_figure`, `export_spot_summary` in `spot_summary.py`; `combine_spot_records` in `spot_combination.py` | Build descriptive SPOT summaries. Explicit record combination is a separate opt-in operation; a displayed mean is not automatically a fit input. |

### Specialized analyses and evidence

| Modules / families | Responsibility and interpretation |
| --- | --- |
| [cpa_band.py](sers_core/cpa_band.py), [cpa_band_reporting.py](sers_core/cpa_band_reporting.py) | Independent per-record band models, simultaneous polynomial background, component-count/shape comparisons, branch tracking, and sensitivity reports. Components remain empirical. |
| [cpa_batch_evidence.py](sers_core/cpa_batch_evidence.py), [cpa_batch_cache.py](sers_core/cpa_batch_cache.py), [cpa_checkpoint.py](sers_core/cpa_checkpoint.py), [cpa_statistics.py](sers_core/cpa_statistics.py) | Batch evidence, cache identities, resumable checkpoint units, and scoped statistics. The `_cpa_*` modules implement the corresponding internal validation, I/O, identity, and aggregation pieces. |
| [cc_mechanism.py](sers_core/cc_mechanism.py), [cc_mechanism_reporting.py](sers_core/cc_mechanism_reporting.py) | Conditional S-free/E-ratio/F-dark comparison for one declared CC pair, with instrument-calibrated Voigt profiles and explicit nuisance components. |
| [potential_response_inputs.py](sers_core/potential_response_inputs.py), [potential_response_workflow.py](sers_core/potential_response_workflow.py), [potential_response.py](sers_core/potential_response.py), [potential_response_types.py](sers_core/potential_response_types.py) | Raw-input review, role/settings confirmation, joint observed-profile model fitting, and state/result contracts. R, S, RS, R_W, RS_W, and E3 compare redistribution, shifts, and width behavior under different assumptions. |
| [potential_response_observables.py](sers_core/potential_response_observables.py), [potential_response_uncertainty.py](sers_core/potential_response_uncertainty.py), [potential_response_validation.py](sers_core/potential_response_validation.py) | Finite-window observables, registration, model-conditional decompositions, uncertainty/resampling, and explicit synthetic/recovery validation. |
| [multicohort.py](sers_core/multicohort.py), [multicohort_types.py](sers_core/multicohort_types.py), [multicohort_workflow.py](sers_core/multicohort_workflow.py), [multicohort_summary.py](sers_core/multicohort_summary.py), [multicohort_store.py](sers_core/multicohort_store.py), [comparison_plotting.py](sers_core/comparison_plotting.py) | Independent cohort execution, common-window audit by molecule, descriptor reprojection, stored-result replay, and comparison figures. These modules do not pool cohorts into a common fit. |
| [band_observables.py](sers_core/band_observables.py), [band_observables_cli.py](sers_core/band_observables_cli.py) | Native-grid area, finite-window and threshold-defined centroids, second moments, local-apex estimates, and their declared uncertainty calculations. |
| [background_sensitivity.py](sers_core/background_sensitivity.py), [shape_sensitivity.py](sers_core/shape_sensitivity.py), [shape_identifiability.py](sers_core/shape_identifiability.py), associated CLI/reporting modules | Frozen-input background/shape trials and injection-recovery tests of center/shape identifiability. Research protocols do not silently become universal automatic corrections. |
| [publication_estimands.py](sers_core/publication_estimands.py), [publication_inference.py](sers_core/publication_inference.py), [publication_aggregation.py](sers_core/publication_aggregation.py), [publication_metadata.py](sers_core/publication_metadata.py) | Keep the target quantity, estimator, weighting, units, intervals, and aggregation scope explicit. |
| [general_sers_publication.py](sers_core/general_sers_publication.py), `general_sers_corpus*`, [general_sers_validation.py](sers_core/general_sers_validation.py) | Project exact staged final fits into publication evidence and evaluate bounded synthetic/validation corpora. Evidence projection does not numerically refit a final result. |
| [nir_publication_protocol.py](sers_core/nir_publication_protocol.py), [nir_publication_fitting.py](sers_core/nir_publication_fitting.py), other `nir_publication_*` modules | Separate protocol/archive, fitting-variant, benchmark, real-data, recovery, quantity, and plotting layers. Some archived comparisons deliberately retain the legacy-v1 fit policy. |
| [stark_publication_run.py](sers_core/stark_publication_run.py), [stark_hierarchy.py](sers_core/stark_hierarchy.py), other `stark_*` modules | Potential-slope provenance, spectral/interval benchmarks, hierarchy and trend diagnostics, and publication figures. The `stark` module name does not itself provide electric-field calibration. |
| [uvvis.py](sers_core/uvvis.py) | Separate wavelength-domain records, summaries, and plots for the UV/Vis route. |

### User interfaces, result state, and saving

| Layer | Important files | Relationship to the analysis |
| --- | --- | --- |
| CLI | [SERS data analysis local.py](SERS%20data%20analysis%20local.py) | `build_parser`, `resolve_staged_nir_request`, and `run_from_args` dispatch validated task settings and plans to the relevant core route. |
| Tk | [sers_local_gui/app.py](sers_local_gui/app.py), [state.py](sers_local_gui/state.py), [frames.py](sers_local_gui/frames.py), `analysis_*`, `publication_review*` | `AnalysisController` and `SersGuiApp` own desktop state and review. Tk calls the shared pipeline while retaining its own controller. |
| Panel | [sers_panel/app.py](sers_panel/app.py), [state.py](sers_panel/state.py), [sections/](sers_panel/sections/), [display.py](sers_panel/display.py), [theme.py](sers_panel/theme.py) | `SessionState` wraps [SessionWorkflow](sers_core/session_workflow.py). Stage sections present source, summary, candidates, models, results, potential response, and multiple-dataset controls. Worker completion is published through owner-thread state handling. |
| Notebook compatibility | [explorer_redesign.py](sers_core/explorer_redesign.py), [gui.py](sers_core/gui.py) | Notebook/controller widgets remain in `sers_core`; the package should not be described as entirely free of UI helpers. |
| Reports and figures | [reporting.py](sers_core/reporting.py), [plotting.py](sers_core/plotting.py), [gallery_rendering.py](sers_core/gallery_rendering.py), task-specific reporting/plotting modules | Render results, residuals, comparisons, tables, and manifests from the relevant result objects. |
| Reviewed export | [reviewed_a_publication.py](sers_core/reviewed_a_publication.py), [frozen_export.py](sers_core/frozen_export.py), [publication_provenance.py](sers_core/publication_provenance.py), [potential_response_reporting.py](sers_core/potential_response_reporting.py) | Bind evidence, preparation, and approvals to specific result identities. General reports and reviewed A/potential packages have distinct validation and publication rules. |
| Recording and replay | [recording.py](sers_core/recording.py), [multicohort_store.py](sers_core/multicohort_store.py) | Record sessions/notebooks and persist comparison evidence. Saved comparison-store replay can use retained arrays without reopening original ASC files. |

A useful reading order for the staged path is `types.py` / `config.py`, then
`pipeline.py`, `preprocess.py`, `models.py` / `fitters.py`, `analysis.py`, and the
relevant reporting module. For a Panel behavior, start at the corresponding
`sections/` file and follow `SessionState` into `SessionWorkflow`. For a Tk
behavior, start at `AnalysisController` and its task-specific view.

## Scientific and numerical contracts

### Native coordinates and recorded preprocessing

Final staged fits retain the acquired wavenumber coordinates and use the
intensities produced by the recorded preprocessing plan. The default
`--normalization none` preserves the intensity scale, but despiking and
full-range endpoint leveling are separately enabled by default, and the selected
baseline is still estimated/subtracted. Always inspect the saved settings rather
than interpreting “native grid” as “untouched intensities.”

The baseline provider can use an internal uniform grid for an irregular-axis
baseline estimate, then map that baseline back to the original coordinates.
Display interpolation and SPOT averaging do not replace the final fitting
samples. The optional potential-response path has a different contract: it
starts from separately reviewed original spectra and estimates its background
jointly with the spectral model.

### Shared shape and slope inference

Within each staged voltage matrix, component width, Gaussian/Lorentzian mixing,
and optional asymmetry are shared across records. Heights and centers remain
record-specific. This is a constraint within that matrix, not a requirement that
all SPOTs, metals, or cohorts share one shape. The shared-shape fit does not
reward a linear center trajectory or impose the subsequent potential slope.

Potential slopes are estimated after spectral fitting. Shared-fit center
covariance is used where the selected inference permits it; unavailable or
unsafe covariance must not be replaced by fabricated confidence intervals.
The observed quantity is

$$m_U = \frac{d\widetilde{\nu}}{dU},$$

with units of cm⁻¹ V⁻¹. It is not automatically an electric-field-normalized
Stark tuning rate or a local bond-force-constant derivative.

### Profile and observable definitions

| Quantity / implementation | Definition to retain |
| --- | --- |
| `models.pseudo_voigt` | A height-scaled Gaussian/Lorentzian mixture. Its numeric `sigma` is used as Gaussian sigma and Lorentzian gamma; it is not a common component FWHM. |
| `models.asymmetric_pseudo_voigt` | The staged model's project-defined asymmetric profile. Its location parameter must not be silently replaced by a whole-envelope apex or centroid. |
| `models.observed_pseudo_voigt_unit_area` | A separately named profile with common FWHM and unit full-axis area, including normalized split-width behavior. Its coefficient represents component area. |
| Calibrated CC Voigt profile | Gaussian instrumental broadening and Lorentzian width have explicit meanings; calibrated CC requires the appropriate instrumental width. |
| Finite-window centroid / area | Defined by the exact window, background, and integration/threshold rule. A centroid is not the fitted center, registration shift, or global maximum. |
| Empirical component / 2176 role | A model or review label. It does not establish a molecular species, adsorption site, cyanide assignment, or Fermi-resonance mechanism. |

The exact profile formulas and parameter conventions are defined in
[models.py](sers_core/models.py).

### Replication, comparison, and interpretation

SPOT display summaries first average repeats within each SPOT/condition, then
weight SPOT means equally; their spread is between-SPOT sample SD, not SEM or an
independent-electrode confidence interval. Multiple SPOTs on one electrode do
not establish reproducibility across independently prepared electrodes.

Multiple-dataset comparisons keep cohorts independent and keep OCV and
non-electrochemical references separate from applied 0 V. Common-window
reprojection changes the declared descriptive window without silently refitting
or pooling the cohorts. Model selection, numerical convergence, parameter
identifiability, uncertainty calibration, experimental reproducibility, and
mechanism identification are separate conclusions.

## Papers and methodological references

The references below distinguish **recorded sources** named in code or project
guides, **numerical foundations** for the implemented methods, and **software
citations** recommended by dependency maintainers. Numerical foundations explain
the methods; development provenance is recorded separately in the source and
project guides.

### Papers explicitly recorded in code or project guides

**R1 — Despiking.** Whitaker, D. A.; Hayes, K. (2018).
*A simple algorithm for despiking Raman spectra*.
**Chemometrics and Intelligent Laboratory Systems 179**, 82–84.
[DOI: 10.1016/j.chemolab.2018.06.009](https://doi.org/10.1016/j.chemolab.2018.06.009).

[preprocess.py](sers_core/preprocess.py), `despike_spectrum`, explicitly cites
this paper for first-difference modified-Z-score detection. The project adds
opposing-edge, width, sign, shoulder/ambiguity checks and an audit of proposed,
corrected, and rejected samples. These additional decision rules define the
project's adaptation.

**R2 — arPLS baseline.** Baek, S.-J.; Park, A.; Ahn, Y.-J.; Choo, J. (2015).
*Baseline correction using asymmetrically reweighted penalized least squares
smoothing*. **Analyst 140**, 250–257.
[DOI: 10.1039/C4AN01061B](https://doi.org/10.1039/C4AN01061B).

[preprocess.py](sers_core/preprocess.py), `arpls_baseline`, explicitly names this
reference for iterative penalized baseline estimation with reweighting from
negative-residual statistics. The native function and the external pybaselines
provider are different implementation routes. Inspect convergence and
output-stability diagnostics together with the baseline's suitability for the
spectrum; the project protocols describe these checks.

**R3 — Phenylacetylene on silver.** Lee, T. W.; Kim, K.; Kim, M. S. (1992).
*Raman spectroscopy of phenylacetylene adsorbed on silver surfaces*.
**Journal of Molecular Structure 274**, 59–73.
[DOI: 10.1016/0022-2860(92)80146-9](https://doi.org/10.1016/0022-2860(92)80146-9).

The literature-boundary section in
[POTENTIAL_RESPONSE.md](docs/POTENTIAL_RESPONSE.md) records this paper as context
for overlapping alkyne bands and competing interpretations. Assignment of the
present 2176 cm⁻¹ band, fixed-center constraints, and adsorption-site counts
require dataset-specific evidence. The guide treats an area-ratio constraint as
an adaptation because the cited intensity ratio's peak-height versus
integrated-area definition remains unresolved.

**R4 — Alkyne binding on different electrodes.** Feilchenfeld, H.; Weaver, M. J.
(1989). *Binding of alkynes to silver, gold, and underpotential deposited silver
electrodes as deduced by surface-enhanced Raman spectroscopy*.
**The Journal of Physical Chemistry 93**, 4276–4282.
[DOI: 10.1021/j100347a072](https://doi.org/10.1021/j100347a072).

Also recorded in [POTENTIAL_RESPONSE.md](docs/POTENTIAL_RESPONSE.md), this is
background for substrate-dependent alkyne SERS and the interpretation of extra
high-wavenumber bands. Instrument calibration and assignment of the current
dataset's 2176 cm⁻¹ feature require independent evidence.

### Foundations of implemented numerical methods

| ID / method | Reference | Connection to this code |
| --- | --- | --- |
| M1 — Savitzky–Golay | Savitzky, A.; Golay, M. J. E. (1964). *Smoothing and Differentiation of Data by Simplified Least Squares Procedures*. **Analytical Chemistry 36**, 1627–1639. [10.1021/ac60214a047](https://doi.org/10.1021/ac60214a047). | `scipy.signal.savgol_filter` calls in [preprocess.py](sers_core/preprocess.py), [fitters.py](sers_core/fitters.py), and [candidate_discovery.py](sers_core/candidate_discovery.py), including background masking, discovery curvature, and seed/diagnostic processing. Final fitting retains the recorded native-grid inputs. |
| M2 — AIC | Akaike, H. (1974). *A new look at the statistical model identification*. **IEEE Transactions on Automatic Control 19**, 716–723. [10.1109/TAC.1974.1100705](https://doi.org/10.1109/TAC.1974.1100705). | Likelihood-based model comparison in `estimated_noise_information_criteria` and related helpers in [fitters.py](sers_core/fitters.py). Comparable scores require comparable data and likelihood definitions. |
| M3 — AICc | Hurvich, C. M.; Tsai, C.-L. (1989). *Regression and time series model selection in small samples*. **Biometrika 76**, 297–307. [10.1093/biomet/76.2.297](https://doi.org/10.1093/biomet/76.2.297). | Finite-sample correction in fit-metric helpers and the specialized CC/potential models. Its finite-sample properties in constrained nonlinear fits require validation for the selected model. |
| M4 — BIC | Schwarz, G. (1978). *Estimating the Dimension of a Model*. **The Annals of Statistics 6**, 461–464. [10.1214/aos/1176344136](https://doi.org/10.1214/aos/1176344136). | Parameter-count/log-sample-size penalty; the model review retains AICc/BIC disagreement. Warning thresholds follow the project's fit policy. |
| M5 — Separable nonlinear least squares / variable projection | Golub, G. H.; Pereyra, V. (1973). *The Differentiation of Pseudo-Inverses and Nonlinear Least Squares Problems Whose Variables Separate*. **SIAM Journal on Numerical Analysis 10**, 413–432. [10.1137/0710036](https://doi.org/10.1137/0710036). | Separation of linear amplitudes/background from nonlinear spectral parameters in [cc_mechanism.py](sers_core/cc_mechanism.py), [potential_response.py](sers_core/potential_response.py), and projection helpers. The project's constrained, penalized, and noise-profiled variants require their own diagnostics. |

The optional pybaselines algorithms have additional upstream references in the
[AsLS](https://pybaselines.readthedocs.io/en/stable/generated/api/pybaselines.Baseline.asls.html),
[iarPLS](https://pybaselines.readthedocs.io/en/stable/generated/api/pybaselines.Baseline.iarpls.html),
[rolling-ball](https://pybaselines.readthedocs.io/en/stable/generated/api/pybaselines.Baseline.rolling_ball.html),
and [SNIP](https://pybaselines.readthedocs.io/en/stable/generated/api/pybaselines.Baseline.snip.html)
documentation. The frequently cited Eilers–Boelens 2005 AsLS item is an
unpublished report. The pinned
provider and saved settings identify which method actually ran.

### Scientific-software citations

These are acknowledgments for numerical/plotting software actually used, with
bibliographic details supplied by the projects' official citation pages.

| Software | Recommended citation | Official citation guidance |
| --- | --- | --- |
| NumPy | Harris, C. R., et al. (2020). *Array programming with NumPy*. **Nature 585**, 357–362. [10.1038/s41586-020-2649-2](https://doi.org/10.1038/s41586-020-2649-2). | [Citing NumPy](https://numpy.org/citing-numpy/) |
| SciPy | Virtanen, P., et al. (2020). *SciPy 1.0: fundamental algorithms for scientific computing in Python*. **Nature Methods 17**, 261–272. [10.1038/s41592-019-0686-2](https://doi.org/10.1038/s41592-019-0686-2). | [Citing SciPy](https://scipy.org/citing-scipy/) |
| Matplotlib | Hunter, J. D. (2007). *Matplotlib: A 2D Graphics Environment*. **Computing in Science & Engineering 9**(3), 90–95. [10.1109/MCSE.2007.55](https://doi.org/10.1109/MCSE.2007.55). | [Citing Matplotlib](https://matplotlib.org/stable/project/citing.html) |
| pybaselines | Erb, D. *pybaselines: A Python library of algorithms for the baseline correction of experimental data* (software). [10.5281/zenodo.5608581](https://doi.org/10.5281/zenodo.5608581); this concept DOI covers all versions, and Zenodo lists version-specific DOIs. | [Citing pybaselines](https://pybaselines.readthedocs.io/en/stable/citing.html), which also asks that the original algorithm papers be cited. |

When reporting an analysis, cite the algorithms and software actually selected,
and preserve the SERS_analysis commit, package versions, analysis plan, and
relevant protocol/evidence.

## Open-source dependencies and attribution

### Numerical, plotting, and notebook dependencies

The requirement column follows [requirements.txt](requirements.txt); the pin
column follows [requirements-lock.txt](requirements-lock.txt). Links point to
upstream projects or their official documentation.

| Project | Requirement / direct pin | Use in this repository |
| --- | --- | --- |
| [NumPy](https://numpy.org/) | `>=1.24` / `2.4.6` | Native spectral arrays, vectorized profiles, matrix operations, covariance, and numerical summaries throughout `sers_core`. |
| [SciPy](https://scipy.org/) | `>=1.10` / `1.17.1` | Optimization, sparse baseline solves, peak detection/widths, Savitzky–Golay operations, interpolation, distributions, and numerical inference. See `preprocess.py`, `fitters.py`, and the specialized fit engines. |
| [pybaselines](https://pybaselines.readthedocs.io/en/stable/) | `==1.2.1` / `1.2.1` | Direct baseline provider and a comparison reference for native ALS/arPLS implementations; details below. |
| [Matplotlib](https://matplotlib.org/) | `>=3.7` / `3.11.1` | Spectra, residuals, model/uncertainty/comparison figures, and PNG/SVG/PDF figure export. |
| [ipywidgets](https://ipywidgets.readthedocs.io/) | `>=8,<9` / `8.1.9` | Notebook explorer controls in `explorer_redesign.py`, distinct from Panel controls. |
| [jupyterlab_widgets](https://github.com/jupyter-widgets/ipywidgets/tree/main/python/jupyterlab_widgets) | `>=3,<4` / `3.0.17` | JupyterLab frontend support for ipywidgets; a notebook compatibility dependency. |
| [nbformat](https://nbformat.readthedocs.io/) | `>=5,<6` / `5.11.1` | Read, validate, and create recorded/replay notebooks in `recording.py`; notebook contract checks. |
| [pypdf](https://pypdf.readthedocs.io/) | `>=6.16,<7` / `6.16.2` | Declared base dependency used by tests, with no direct application import. Tests use `pypdf.PdfReader` to inspect exported PDFs (for example [test_publication_export.py](tests/test_publication_export.py)); figure rendering is done by Matplotlib. |

### Browser stack, tabular data, and development dependencies

| Project | Manifest / recorded version | Use in this repository |
| --- | --- | --- |
| [Panel](https://panel.holoviz.org/) | Panel requirements and `pyproject.toml`: `1.9.4` | Browser application shell, stage sections, widgets, callbacks, and state presentation in `sers_panel`. |
| [HoloViews](https://holoviews.org/) | Panel requirements and `pyproject.toml`: `1.23.2` | Declared and pinned in the optional Panel environment, but not imported by the repository code. |
| [Bokeh](https://bokeh.org/) | Panel lock and `pyproject.toml`: `3.9.2` | Panel's browser stack and direct `CheckboxGroup` use in [widgets.py](sers_panel/widgets.py). |
| [Param](https://param.holoviz.org/) | Panel lock and `pyproject.toml`: `2.4.2` | Parameters/events in the Panel shell and comparison intake. |
| [pandas](https://pandas.pydata.org/) | `pyproject.toml`: `>=2.2`; `uv.lock`: `3.0.6` | `DataFrame` tables in Panel source, candidate, summary, results, and potential-response sections. The Panel pip requirements files obtain it transitively through Panel. |
| [pytest](https://docs.pytest.org/) | `pyproject.toml` dev group / `uv.lock`: `9.1.1` | Test runner, separate from runtime analysis. |
| [Hatchling](https://hatch.pypa.io/latest/) | `pyproject.toml` build backend; no version pin there | Builds the packaged application. |

### How pybaselines is used

`ProjectBaselineProvider` in [preprocess.py](sers_core/preprocess.py) calls
**pybaselines 1.2.1** directly for `arpls`, `asls`, `iarpls`, `rolling_ball`, and
`snip`. It checks the provider version, records requested/effective settings and
diagnostics, and restores the baseline to the original axis when the selected
irregular-grid policy uses an intermediate grid. The same provider also runs the
project's own `endpoint` method. On the CLI, `--baseline-method` accepts
`arpls` or `endpoint`, and `--baseline-challengers` takes a subset of `iarpls`,
`rolling_ball`, and `snip`; `asls` is not a CLI choice.

The repository also implements native `als_baseline` and `arpls_baseline`
functions. [test_open_source_parity.py](tests/test_open_source_parity.py) contains
bounded synthetic comparisons of those functions against the pinned provider,
with normalized maximum difference and RMSE tolerances. The agreement applies
to those fixtures and tolerances. The native arPLS function cites R2; the direct
provider uses the external package.

The full retained notice is in
[THIRD_PARTY_NOTICES.txt](THIRD_PARTY_NOTICES.txt), corresponding to the upstream
[pybaselines v1.2.1 BSD-3-Clause license](https://github.com/derb12/pybaselines/blob/v1.2.1/LICENSE.txt).

### Licenses and alternatives considered

Dependency licenses belong to their upstream projects.
[Matplotlib uses its PSF-based license](https://matplotlib.org/stable/project/license.html),
and pybaselines uses the BSD-3-Clause notice linked above. A project-level
`LICENSE` and `CITATION.cff` have yet to be added. Confirm SERS_analysis reuse terms
with the maintainers, and record the repository URL and exact commit when
citing an analysis.

The dated [FRONTEND_TECH_SURVEY.md](docs/FRONTEND_TECH_SURVEY.md) discusses
alternatives such as lmfit, RamanSPy, rampy, SpectroChemPy, ramanchada2,
WrightTools, HyperSpy, Fityk, Shiny, PySide6/PyQtGraph, and marimo. It records
options and design references; the dependency tables above describe the adopted
runtime stack. The historical
Panel migration decision is recorded in
[PANEL_MIGRATION_PLAN.md](docs/PANEL_MIGRATION_PLAN.md).

## Development and code-navigation tools

These workstation integrations have separate setup instructions and local
indexes.

| Tool | Documented version / setup | Purpose and scope |
| --- | --- | --- |
| [GitNexus](https://github.com/abhigyanpatwari/GitNexus) | `1.6.12`; [GITNEXUS.md](docs/GITNEXUS.md) | Derived symbol, dependency, impact, and flow queries. Its graph supplements current source reading. Refer to the [upstream license](https://github.com/abhigyanpatwari/GitNexus/blob/main/LICENSE) and the installed distribution's notice. |
| [DeepWiki-Open](https://github.com/AsyncFuncAI/deepwiki-open) | Commit `d92819a9c9f3b99416e3580ff235fc9d3adf8b89`; [DEEPWIKI.md](docs/DEEPWIKI.md) | Local snapshot-based documentation and cited Q&A. The recorded snapshot includes working-tree content; refresh it after source changes. [License at the recorded commit](https://github.com/AsyncFuncAI/deepwiki-open/blob/d92819a9c9f3b99416e3580ff235fc9d3adf8b89/LICENSE). |
| [Serena](https://github.com/oraios/serena) | v1.7.0, commit `949a27ef1e5fda1a6e7b561e777bcece345c6ffd`; [.serena/README.md](.serena/README.md) | Live Python symbol retrieval, references, and symbolic editing, subject to project scope filters. [License at the recorded commit](https://github.com/oraios/serena/blob/949a27ef1e5fda1a6e7b561e777bcece345c6ffd/LICENSE). |
| graphify | [CODE_GRAPH.md](docs/CODE_GRAPH.md) | Additional derived code maps; inspect the guide for its setup and evidence boundaries. |

Refresh derived snapshots and indexes after source changes. When using a
generated guide to support an interpretation, retain its source snapshot and
supporting evidence.

## Verification and reproducibility

The [tests](tests/) cover the layers below. Record the command, environment,
and outcome for each validation run.

| Verification layer | Examples | What it can establish |
| --- | --- | --- |
| Input and preprocessing contracts | [test_io_validation.py](tests/test_io_validation.py), [test_preprocess.py](tests/test_preprocess.py), [test_open_source_parity.py](tests/test_open_source_parity.py), [test_p0_native_axis_preservation.py](tests/test_p0_native_axis_preservation.py) | Defined parsing, axis, preprocessing, and bounded upstream-comparison behavior. |
| Spectral fit and inference contracts | [test_global_contracts.py](tests/test_global_contracts.py), [test_fitters.py](tests/test_fitters.py), [test_covariance_conditioning.py](tests/test_covariance_conditioning.py), [test_extra_search.py](tests/test_extra_search.py) | Model, covariance, finite-solution, and controlled-search behavior on the tested cases. |
| UI and workflow state | [test_panel_staged.py](tests/test_panel_staged.py), [test_local_gui_workflow.py](tests/test_local_gui_workflow.py), [test_multicohort_workflow.py](tests/test_multicohort_workflow.py) | Decisions, state transitions, stale-result handling, and application/core contracts. |
| Export and provenance | [test_publication_provenance_graph.py](tests/test_publication_provenance_graph.py), [test_p0_frozen_export.py](tests/test_p0_frozen_export.py), [test_recording.py](tests/test_recording.py) | Result identity, retained evidence, serialization, and export/replay contracts. |
| Scientific validation runners | [run_general_sers_validation.py](scripts/run_general_sers_validation.py), [run_stark_publication_validation.py](scripts/run_stark_publication_validation.py), [run_cc_mechanism_validation.py](scripts/run_cc_mechanism_validation.py), [run_potential_response_validation.py](scripts/run_potential_response_validation.py) | Explicitly scoped synthetic, recovery, interval, or hierarchy evidence when those runners are actually executed with their documented protocols. |

The band-descriptor, arPLS-convergence, and solver-comparison studies are recorded
under [docs/protocols/](docs/protocols/) and their corresponding scripts. Select
the relevant protocol and distinguish smoke, pilot, and full validation scopes.

For a reproducible result, retain the source acquisition/metadata, repository
commit, Python/dependency environment, selected records and exclusion ledger,
preprocessing settings, saved plan and model decisions, fit diagnostics,
uncertainty status, and output manifests. Keep source changes, analysis-policy
changes, and plotting-only changes distinguishable.

## Documentation map

| Guide | Use it for |
| --- | --- |
| [USER_WORKFLOW.md](docs/USER_WORKFLOW.md) | Current six-stage Panel workflow, single/multiple datasets, guided review, and saving. |
| [PANEL.md](docs/PANEL.md) | Browser setup, entry points, language, and UI contracts. |
| [FIT_WARNINGS.md](docs/FIT_WARNINGS.md) | Current staged-v2 warnings, extra search, covariance conditioning, width parametrization, and automatic-confirm gates. |
| [SCIENTIFIC_SPOT_REVIEW.md](docs/SCIENTIFIC_SPOT_REVIEW.md) | SPOT weighting, display processing, and the staged analysis contract. |
| [MULTICOHORT.md](docs/MULTICOHORT.md) | Independent cohort comparison, common-window evidence, references, and replay. |
| [CC_WORKFLOW_UI.md](docs/CC_WORKFLOW_UI.md), [CC_MECHANISM_COMPARISON.md](docs/CC_MECHANISM_COMPARISON.md) | Calibrated CC input, model comparison, review, and export. |
| [CPA_BAND_COMPARISON.md](docs/CPA_BAND_COMPARISON.md) | Independent empirical CPA fits and sensitivity; earlier fallback descriptions must be read in their policy context. |
| [POTENTIAL_RESPONSE.md](docs/POTENTIAL_RESPONSE.md) | Optional joint observed profiles, raw provenance, literature boundaries, uncertainty, and reviewed packages. |
| [BACKGROUND_NORMALIZATION.md](BACKGROUND_NORMALIZATION.md) | Baseline and normalization behavior. |
| [SCREENING_POLICY.md](docs/SCREENING_POLICY.md) | Evidence-aware screening: the `nir-cn-stable-v2` baseline output-stability profile, saturation evidence, and explicit candidate ranges. |
| [Band-descriptor decision](docs/decisions/2026-10-13-band-descriptor.md), [protocols/](docs/protocols/) | Definition and validation of band observables and targeted numerical studies. |
| [ITERATIVE_FIT_RECOVERY.md](docs/ITERATIVE_FIT_RECOVERY.md) | Historical multi-round recovery behavior; use FIT_WARNINGS for the current v2 action. |
| [VERIFY_PANEL_OUTPUT.md](docs/VERIFY_PANEL_OUTPUT.md) | Comparing console exports with archived real-acquisition results. |
| [DESIGN.md](DESIGN.md), [TK_WORKFLOW_REVIEW.md](docs/TK_WORKFLOW_REVIEW.md), [PANEL_MIGRATION_PLAN.md](docs/PANEL_MIGRATION_PLAN.md) | Design decisions and dated workflow/migration reviews. |
| [GUI_TROUBLESHOOTING.md](GUI_TROUBLESHOOTING.md) | Notebook widget (ipywidgets/Google Colab) display troubleshooting, in Korean. |
| [FRONTEND_TECH_SURVEY.md](docs/FRONTEND_TECH_SURVEY.md) | Dated survey of spectroscopy packages, frontends, skills, and MCP tooling; consideration is not adoption. |
| [THIRD_PARTY_NOTICES.txt](THIRD_PARTY_NOTICES.txt) | Retained third-party license notice. |

