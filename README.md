# SERS analysis

> **Language / 언어:** **English** | [한국어 (README.ko.md)](README.ko.md)

Research software for staged Raman/SERS peak analysis, potential-dependent
spectral comparisons, and an isolated UV/Vis workflow. The project reads raw
acquisition folders, keeps source and quality-control metadata attached to each
record, supports explicit analyst decisions, and evaluates final spectral fits
on the acquired wavenumber coordinates.

The command-line interface and the unified **Panel browser console** (`sers_panel`)
reuse the analysis code in `sers_core`. The Panel console (`SERS data analysis panel.py`
or `SERS data analysis local.py --gui`) is the sole active interactive UI; the
older Tk desktop surface (`sers_local_gui`, opt-in via `--gui --legacy-tk`) and
ipywidgets notebook explorer (`sers_core/explorer_redesign.py`) remain frozen
legacy compatibility layers. The `nir` name in the code and CLI is a historical
modality label for the Raman/SERS path; it does not establish the excitation wavelength of a dataset.
The optional observed-potential-response and calibrated-CC analyses have their
own input, calibration, and interpretation contracts.

This README describes the source reviewed at
[`01946d54`](https://github.com/seunghwaneom/SERS_analysis/tree/01946d54b884950331934b3348aaa8b7e6d1187c)
(2026-12-07). Dependency versions below are repository pins, not a list of the
latest upstream releases. Detailed protocols and historical design decisions
are linked where relevant.

## Contents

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
| 1. Source and cohort | Select files/folders (including server-local browsing, `Default folder` preferences, or opt-in `.sif` conversion when no `.asc` exists; [SIF_TO_ASC.md](docs/SIF_TO_ASC.md)), apply source and preprocessing settings, review admitted/excluded records (including sub-10 mV underscore-decimal potentials and `OCV` ancestor-folder markers), and select a cohort or load saved archives (`Replot / compare saved data`). | Source identities, metadata conflicts, exclusion reasons, and observed spectral coverage. |
| 2. Background and SPOT summary | Inspect corrected records and descriptive SPOT means. Repeats are averaged within a SPOT/condition, then SPOT means receive equal weight. | Baseline behavior, contributing SPOTs, and between-SPOT sample SD. Display means do not replace fitting records. |
| 3. Candidates and regions | Discover supported candidates, select peaks, and create candidate-based or manual bounds-only (`Add a manual range (no candidates)`) fitting regions. | Candidate support, region bounds, overlap, and the model alternatives to compare. |
| 4. Model assessment and final fit | Compare finite solutions across four line-profile families (`pseudo_voigt`, `asymmetric_pseudo_voigt`, `generalized_gaussian`, `uniform_lorentzian`) in parallel, optionally increase the search budget or retry random starts (`Retry random starts`), name component slots (`Apply peak names`), explicitly confirm models, and run final analysis; optionally export a standalone plot archive (`Save fitted data`). | Native-grid fits, minimum-chi-square solutions, AICc recommendations, residuals, parameter boundaries, center-permission diagnostics, descriptive REML/GLS multi-SPOT summaries, covariance, and warnings. |
| 5. Potential-dependent results | Review fitted positions and other spectral quantities; use the separately reviewed joint potential-response route when needed. | The declared estimator, potential range, uncertainty status, and sensitivity of the result to model assumptions. |
| 6. Review and save | Prepare and review figures/data, then save the applicable report or approved export package. | Result identity, settings, source provenance, manifests, and the exact exported quantities. |

In **Multiple datasets** mode, the comparison output is saved during stage 4
and viewed in stage 5; that workflow does not use stage 6. The Panel shell also
supports independent parallel sessions (**New analysis window**) and
non-destructive UI/plot hot-reload (**Update / refresh** via
[live_update.py](sers_panel/live_update.py)) that retains loaded cohorts,
results, and analyst review state without refitting.

**Current model policy.** `best_finite_native_chi2_aicc/v2` evaluates all four
line-profile families across `K = 1…N` on the same native observations, masks,
and noise estimates ([ADAPTIVE_PEAK_SEARCH.md](docs/ADAPTIVE_PEAK_SEARCH.md)),
keeps finite fits available for review, recommends among comparable finite AICc
values, and retains optimization, residual, baseline, and identifiability
warnings. A recommendation is not scientific acceptance. The CLI's
automatic-confirm route has additional warning gates; explicit analyst
decisions remain part of the workflow.

**Extra search.** Panel **Search further**, or CLI `--extra-search FACTOR`
with `FACTOR >= 2`, is available before any model decisions have been made. It
reassesses the same undecided plan with more starts and more evaluations per
start, retaining a comparison with the prior assessment. It does not choose a
model or change the source records/regions. Doubling both budgets means roughly
four times the search work. The older three-to-six-round retry described in
[ITERATIVE_FIT_RECOVERY.md](docs/ITERATIVE_FIT_RECOVERY.md) is historical; it is
not the current staged-v2 search action.

Additional analysis paths are intentionally distinct:

| Path | Purpose and boundary | Implementation / guide |
| --- | --- | --- |
| Multiple datasets | Run each cohort independently, establish molecule-specific common windows, mix/replay saved single-fit archives ([fitted_result_store.py](sers_core/fitted_result_store.py)) and comparison stores ([multicohort_store.py](sers_core/multicohort_store.py)), explicitly map Region/peak correspondence and optional shared Au 0 mV spectral baselines (without inferring electrode references), and view DFT-scaled CN local wavenumber or response summaries ([cn_local_correction.py](sers_core/cn_local_correction.py)) with OCV/non-electrochemical references kept separate. | [multicohort.py](sers_core/multicohort.py), [MULTICOHORT.md](docs/MULTICOHORT.md). |
| Andor SIF conversion | Opt-in conversion from `.sif` to two-column `.asc` (`sers-sif-to-asc` or automatic fallback when a folder tree has no `.asc`), preserving SHA-256 provenance and verifying calibration-axis units (`nm` vs. `raman`). | [sif_to_asc.py](sers_core/sif_to_asc.py), [SIF_TO_ASC.md](docs/SIF_TO_ASC.md). |
| Exploratory adaptive peak search | Separate exploratory API for broad/multi-component line-shape search, block-bootstrap stability, and residual-background sensitivity without modifying staged decisions. | [adaptive_peak_search.py](sers_core/adaptive_peak_search.py), [ADAPTIVE_PEAK_SEARCH.md](docs/ADAPTIVE_PEAK_SEARCH.md). |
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

Run the examples from a repository checkout. The packaged application declares
**Python 3.13 or newer** in [pyproject.toml](pyproject.toml). Use an interpreter
meeting that declaration; older Python 3.11/3.12 compatibility notes in migration
documents describe earlier environments, not a current installation guarantee.

### Active Panel console & base CLI environment on Windows

```powershell
python --version
python -m venv .venv-panel
.\.venv-panel\Scripts\python.exe -m pip install -r requirements-panel-lock.txt
& "./SERS panel.cmd" --port 5006
.\.venv-panel\Scripts\python.exe "SERS data analysis local.py" --help
.\.venv-panel\Scripts\python.exe "SERS data analysis local.py" --gui  # launches Panel
```

Using the environment's interpreter explicitly avoids ambiguity about which
Python installation runs the analysis. The Panel console displays English by default; use
`--lang ko` or `SERS_UI_LANGUAGE=ko` for Korean display text:

```powershell
& "./SERS panel.cmd" --port 5006 --lang ko
```

Language selection changes display text, not record identities, results, or
exported scientific values. A browser folder picker selects paths on the
machine running the Panel server. Details are in [PANEL.md](docs/PANEL.md).
Headless CLI runs only require [requirements-lock.txt](requirements-lock.txt);
the frozen legacy Tk GUI (`--gui --legacy-tk`) additionally requires Tcl/Tk support.
Andor `.sif` reading (`sers-sif-to-asc` or automatic `.sif` fallback in folders
without `.asc`) requires the optional `sif` extra:

```powershell
.\.venv-panel\Scripts\python.exe -m pip install "sif_parser>=0.3.6,<0.4"
# or, for an editable package install:
python -m pip install -e ".[sif]"
```

### Packaged application with uv

The packaged route includes the base and Panel stacks and declares pandas
explicitly. From the checkout, with [uv](https://docs.astral.sh/uv/) installed:

```powershell
uv sync --locked
uv run --locked sers-panel
```

For the development environment and test runner:

```powershell
uv sync --locked --group dev
uv run --locked python -m pytest -q
```

These are execution instructions, not a statement that the full test suite was
run for this documentation update.

### Dependency manifests

| File | Meaning |
| --- | --- |
| [requirements.txt](requirements.txt) | Base requirements, mostly with version ranges; pybaselines is exact-pinned. |
| [requirements-lock.txt](requirements-lock.txt) | Exact pins for the eight listed base dependencies. pip still resolves their transitive dependencies. |
| [requirements-panel.txt](requirements-panel.txt) | Includes the base requirements and adds Panel and HoloViews. |
| [requirements-panel-lock.txt](requirements-panel-lock.txt) | Includes the base pins, adds exact Panel/HoloViews pins, and also pins Bokeh and Param. It is not a full transitive lock. |
| [pyproject.toml](pyproject.toml) | Packaged application metadata, Python requirement, base/Panel/pandas dependencies, optional `[sif]` extra, `sers-panel` and `sers-sif-to-asc` entry points, Hatchling build backend, and pytest development group. |
| [uv.lock](uv.lock) | Resolved dependency graph for the packaged project. This is a different level of locking from the pip requirements pin lists. |

### CLI and Python API

`"SERS data analysis local.py" --help` is the option reference. The staged path
supports explicit sources, discovery, saved plans, model decisions, and reports.
For example, to discover candidates and save a plan for review:

```powershell
.\.venv-panel\Scripts\python.exe "SERS data analysis local.py" `
  --base-dir "D:\SERS\acquisition" `
  --analysis-type nir `
  --discover-only `
  --write-analysis-plan "D:\SERS\plans\discovery.json"
```

(Use `.\.venv\Scripts\python.exe` instead if you installed only headless CLI
dependencies from [requirements-lock.txt](requirements-lock.txt).)

Relevant options include `--data-root`, `--acquisition-profile` (default:
`nir-cn-iarpls-v3`; legacy `nir-cn-stable-v2` and `nir-cn-v1` remain available),
`--analysis-plan`, `--report-output`, `--frozen-protocol`, `--normalization`,
`--minimum-relative-prominence`, `--baseline-method {iarpls,arpls,endpoint}`,
`--extra-search`, `--voltage-solver` (default: `dense-exact`),
`--covariance-conditioning` (default: `column-scaled`), `--noise-model`
(default: `roi-first-diff-mad`), and `--width-parametrization`. Extra search
requires an existing `--analysis-plan` and a distinct `--write-analysis-plan`;
see [FIT_WARNINGS.md](docs/FIT_WARNINGS.md) for the constraints.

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
| [config/acquisition_profiles/](config/acquisition_profiles/) | Versioned acquisition/analysis profile settings (`nir-cn-iarpls-v3.json`, `nir-cn-stable-v2.json`). |
| [scripts/](scripts/) | Explicit validation, comparison, solver, and band-descriptor research runners. |
| [tests/](tests/) | Unit, contract, regression, UI-state, numerical, and export tests, plus bounded fixtures. |
| [docs/](docs/) | User guides, scientific contracts, design decisions, historical reviews, and frozen research protocols. |
| [SERS data analysis.ipynb](SERS%20data%20analysis.ipynb), [SERS data analysis local.ipynb](SERS%20data%20analysis%20local.ipynb), [SERS UV Vis.ipynb](SERS%20UV%20Vis.ipynb) | Notebook entry surfaces and earlier notebook workflows. The removed marimo surface is a separate historical UI. |

### Core records, preprocessing, and staged fitting

| Modules | Main objects / entry points | Responsibility |
| --- | --- | --- |
| [types.py](sers_core/types.py), [config.py](sers_core/config.py), [run_spec.py](sers_core/run_spec.py), [scenarios.py](sers_core/scenarios.py) | `SpectralRecord`, `AnalysisConfig`, `AnalysisPlanDraft`, `ResolvedAnalysisPlan`, result types, run specifications | Represent spectra and settings; validate and serialize record identities, candidate/region decisions, model choices, and reproducible run plans. |
| [io.py](sers_core/io.py), [reference_records.py](sers_core/reference_records.py), [sif_to_asc.py](sers_core/sif_to_asc.py), [sif_auto.py](sers_core/sif_auto.py), [folder_defaults.py](sers_core/folder_defaults.py) | `load_spectral_record`, `load_spectral_data`, admission results, `sers-sif-to-asc` | Read acquired samples and filename/footer metadata (including sub-10 mV underscore decimals and `OCV` ancestor markers), convert `.sif` files with axis provenance, manage saved folder defaults, retain exclusion reasons, and distinguish applied potentials from reference records. |
| [preprocess.py](sers_core/preprocess.py), [discovery_background.py](sers_core/discovery_background.py) | `despike_spectrum`, `ProjectBaselineProvider`, `als_baseline`, `arpls_baseline` | Audited despiking, endpoint leveling, baseline estimation, normalization, and noise estimates; keep requested/effective settings and provider provenance. |
| [candidate_discovery.py](sers_core/candidate_discovery.py), [fit_window_review.py](sers_core/fit_window_review.py) | Candidate discovery and region-support evidence | Find candidate bands, retain support information, and review regions before fitting. Discovery decisions are separate from final fit acceptance. |
| [pipeline.py](sers_core/pipeline.py) | `run_analysis`, `run_analysis_on_records` | Prepare recorded inputs, discover/assess alternatives, apply explicit plan decisions, and assemble final native-grid results. |
| [models.py](sers_core/models.py), [fitters.py](sers_core/fitters.py), [assessment_parallel.py](sers_core/assessment_parallel.py), [random_refit.py](sers_core/random_refit.py), [center_permissions.py](sers_core/center_permissions.py) | `StagedRegionFitter`, `build_voltage_matrices`, `assess_region_models` | Evaluate all four line-profile families (`pseudo_voigt`, `asymmetric_pseudo_voigt`, `generalized_gaussian`, `uniform_lorentzian`), run parallel bounded multistart fits and random-start retries, share shape within a voltage matrix, compare models, and retain center-permission and covariance/diagnostic evidence. |
| [background_projection.py](sers_core/background_projection.py), [spectral_projection.py](sers_core/spectral_projection.py) | Linear projection primitives | Separate suitable linear background/amplitude terms from nonlinear spectral parameters, with the constraints defined by the calling analysis. |
| [analysis.py](sers_core/analysis.py) | `compute_correlated_slope_inference` | Estimate potential slopes after peak fitting, using center covariance when it is available and suitable. |
| [extra_search.py](sers_core/extra_search.py) | Fixed-plan reassessment support | Increase optimization budgets and compare old/new per-model evidence without changing the scientific input plan. |
| [spot_summary.py](sers_core/spot_summary.py), [spot_combination.py](sers_core/spot_combination.py) | `summarize_spots`, `build_spot_mean_figure`, `export_spot_summary` | Build descriptive SPOT summaries. Explicit record combination is a separate opt-in operation; a displayed mean is not automatically a fit input. |

### Specialized analyses and evidence

| Modules / families | Responsibility and interpretation |
| --- | --- |
| [cpa_band.py](sers_core/cpa_band.py), [cpa_band_reporting.py](sers_core/cpa_band_reporting.py) | Independent per-record band models, simultaneous polynomial background, component-count/shape comparisons, branch tracking, and sensitivity reports. Components remain empirical. |
| [cpa_batch_evidence.py](sers_core/cpa_batch_evidence.py), [cpa_batch_cache.py](sers_core/cpa_batch_cache.py), [cpa_checkpoint.py](sers_core/cpa_checkpoint.py), [cpa_statistics.py](sers_core/cpa_statistics.py) | Batch evidence, cache identities, resumable checkpoint units, and scoped statistics. The `_cpa_*` modules implement the corresponding internal validation, I/O, identity, and aggregation pieces. |
| [cc_mechanism.py](sers_core/cc_mechanism.py), [cc_mechanism_reporting.py](sers_core/cc_mechanism_reporting.py) | Conditional S-free/E-ratio/F-dark comparison for one declared CC pair, with instrument-calibrated Voigt profiles and explicit nuisance components. |
| [potential_response_inputs.py](sers_core/potential_response_inputs.py), [potential_response_workflow.py](sers_core/potential_response_workflow.py), [potential_response.py](sers_core/potential_response.py), [potential_response_types.py](sers_core/potential_response_types.py) | Raw-input review, role/settings confirmation, joint observed-profile model fitting, and state/result contracts. R, S, RS, R_W, RS_W, and E3 compare redistribution, shifts, and width behavior under different assumptions. |
| [potential_response_observables.py](sers_core/potential_response_observables.py), [potential_response_uncertainty.py](sers_core/potential_response_uncertainty.py), [potential_response_validation.py](sers_core/potential_response_validation.py) | Finite-window observables, registration, model-conditional decompositions, uncertainty/resampling, and explicit synthetic/recovery validation. |
| [multicohort.py](sers_core/multicohort.py), [multicohort_types.py](sers_core/multicohort_types.py), [multicohort_workflow.py](sers_core/multicohort_workflow.py), [multicohort_summary.py](sers_core/multicohort_summary.py), [multicohort_store.py](sers_core/multicohort_store.py), [fitted_result_store.py](sers_core/fitted_result_store.py), [comparison_plotting.py](sers_core/comparison_plotting.py), [comparison_response_plotting.py](sers_core/comparison_response_plotting.py), [cn_local_correction.py](sers_core/cn_local_correction.py), [region_alignment.py](sers_core/region_alignment.py), [named_peak_shift_plotting.py](sers_core/named_peak_shift_plotting.py), [component_trajectory_plotting.py](sers_core/component_trajectory_plotting.py) | Independent cohort execution, common-window audit by molecule, descriptor reprojection, stored single-fit/comparison replay, DFT-scaled CN local wavenumber estimates, named-peak shift/trajectory plots, and comparison figures. These modules do not pool cohorts into a common fit. |
| [adaptive_peak_search.py](sers_core/adaptive_peak_search.py), [adaptive_peak_workflow.py](sers_core/adaptive_peak_workflow.py), [adaptive_peak_stability.py](sers_core/adaptive_peak_stability.py) | Exploratory broad/multi-component peak search, block-bootstrap stability, and residual-background sensitivity (`none` / `constant` / `linear`) kept separate from staged model acceptance. |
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
| CLI | [SERS data analysis local.py](SERS%20data%20analysis%20local.py) | `build_parser`, `resolve_staged_nir_request`, and `run_from_args` dispatch validated task settings and plans to the relevant core route; `--gui` launches Panel by default (`--legacy-tk` opts into frozen Tk). |
| Panel (Active UI) | [sers_panel/app.py](sers_panel/app.py), [state.py](sers_panel/state.py), [sections/](sers_panel/sections/), [display.py](sers_panel/display.py), [theme.py](sers_panel/theme.py), [live_update.py](sers_panel/live_update.py), [plot_cache.py](sers_panel/plot_cache.py), [saved_fit_state.py](sers_panel/saved_fit_state.py), [spot_selection.py](sers_panel/spot_selection.py), [folder_preferences.py](sers_panel/folder_preferences.py) | `SessionState` wraps [SessionWorkflow](sers_core/session_workflow.py). Sole active interactive UI presenting source, summary, candidates, models, results, folder gallery, saved-fit comparison/replay, potential response, live UI refresh, and multiple-dataset controls. Worker completion is published through owner-thread state handling. |
| Tk (Frozen Legacy) | [sers_local_gui/app.py](sers_local_gui/app.py), [state.py](sers_local_gui/state.py), [frames.py](sers_local_gui/frames.py), `analysis_*`, `publication_review*` | Frozen legacy desktop UI retained for `--gui --legacy-tk` backward compatibility. |
| Notebook compatibility (Frozen Legacy) | [explorer_redesign.py](sers_core/explorer_redesign.py), [staged_views.py](sers_core/staged_views.py), [gui.py](sers_core/gui.py) | Widget-free staged view/controller helpers live in `staged_views.py`; `explorer_redesign.py` is frozen legacy compatibility for notebooks. |
| Reports and figures | [reporting.py](sers_core/reporting.py), [plotting.py](sers_core/plotting.py), [chart_theme.py](sers_core/chart_theme.py), [gallery_rendering.py](sers_core/gallery_rendering.py), task-specific reporting/plotting modules | Render results, residuals, comparisons, tables, and manifests from the relevant result objects. |
| Reviewed export | [reviewed_a_publication.py](sers_core/reviewed_a_publication.py), [frozen_export.py](sers_core/frozen_export.py), [publication_provenance.py](sers_core/publication_provenance.py), [potential_response_reporting.py](sers_core/potential_response_reporting.py) | Bind evidence, preparation, and approvals to specific result identities. General reports and reviewed A/potential packages have distinct validation and publication rules. |
| Recording and replay | [recording.py](sers_core/recording.py), [multicohort_store.py](sers_core/multicohort_store.py), [fitted_result_store.py](sers_core/fitted_result_store.py) | Record sessions/notebooks and persist single-fit or comparison evidence. Saved archive replay uses retained arrays without reopening original ASC files. |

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
| `models.generalized_gaussian` | Height-normalized symmetric super-Gaussian parameterized by exact `fwhm_cm1` and `power` in `[2, 8]` (`power = 2` is Gaussian; larger `power` flattens the apex). `center_cm1` is the symmetric model maximum, not a chemical assignment. |
| `models.uniform_lorentzian` | Height-normalized uniform–Lorentzian convolution parameterized by exact `fwhm_cm1` and `ratio` = uniform half-width / Lorentzian HWHM in `[0, 10]` (`ratio = 0` is Lorentzian). Infinite-support mean is undefined because Lorentzian tails remain. |
| `models.observed_pseudo_voigt_unit_area` | A separately named profile with common FWHM and unit full-axis area, including normalized split-width behavior. Its coefficient represents component area. |
| Calibrated CC Voigt profile | Gaussian instrumental broadening and Lorentzian width have explicit meanings; calibrated CC requires the appropriate instrumental width. |
| `cn_local_correction` (DFT-scaled CN local estimates) | Constant molecule-specific DFT scaling factors applied to explicitly chosen stored peaks (`PhCCCN`, `PhCN`, `CCPhCN`). Presented as DFT-derived estimates, not direct observed bands, and scaling-factor/model uncertainty is excluded from descriptive between-SPOT or repeat SD. |
| Finite-window centroid / area | Defined by the exact window, background, and integration/threshold rule. A centroid is not the fitted center, registration shift, or global maximum. |
| Empirical component / 2176 role | A model or review label. It does not establish a molecular species, adsorption site, cyanide assignment, or Fermi-resonance mechanism. |

The profile formulas live in [models.py](sers_core/models.py); a generic
pseudo-Voigt citation is not evidence that a particular published approximation
was copied into these project-specific implementations.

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

The attribution categories below distinguish **recorded sources** already named
in code/project guides from **method foundations** supplied to explain an
implemented method. A method-foundation entry does not assert that the authors
consulted that exact paper during development. None of these references certifies
the implementation or makes an empirical peak assignment unique.

### Papers explicitly recorded in code or project guides

**R1 — Despiking.** Whitaker, D. A.; Hayes, K. (2018).
*A simple algorithm for despiking Raman spectra*.
**Chemometrics and Intelligent Laboratory Systems 179**, 82–84.
[DOI: 10.1016/j.chemolab.2018.06.009](https://doi.org/10.1016/j.chemolab.2018.06.009).

[preprocess.py](sers_core/preprocess.py), `despike_spectrum`, explicitly cites
this paper for first-difference modified-Z-score detection. The project adds
opposing-edge, width, sign, shoulder/ambiguity checks and an audit of proposed,
corrected, and rejected samples. It is an adaptation with additional decision
rules, not a claim of verbatim reproduction.

**R2 — arPLS baseline.** Baek, S.-J.; Park, A.; Ahn, Y.-J.; Choo, J. (2015).
*Baseline correction using asymmetrically reweighted penalized least squares
smoothing*. **Analyst 140**, 250–257.
[DOI: 10.1039/C4AN01061B](https://doi.org/10.1039/C4AN01061B).

[preprocess.py](sers_core/preprocess.py), `arpls_baseline`, explicitly names this
reference for iterative penalized baseline estimation with reweighting from
negative-residual statistics. The native function and the external pybaselines
provider are different implementation routes. Provider convergence and
output-stability diagnostics are documented in the project protocols; agreement
with a paper's algorithm does not guarantee a scientifically appropriate
baseline for every spectrum.

**R3 — Phenylacetylene on silver.** Lee, T. W.; Kim, K.; Kim, M. S. (1992).
*Raman spectroscopy of phenylacetylene adsorbed on silver surfaces*.
**Journal of Molecular Structure 274**, 59–73.
[DOI: 10.1016/0022-2860(92)80146-9](https://doi.org/10.1016/0022-2860(92)80146-9).

The literature-boundary section in
[POTENTIAL_RESPONSE.md](docs/POTENTIAL_RESPONSE.md) records this paper as context
for overlapping alkyne bands and competing interpretations. It does not assign
the present 2176 cm⁻¹ band or justify fixed centers or exactly three adsorption
sites. The guide explicitly treats an area-ratio constraint as an adaptation:
the cited intensity ratio has not been established there as a peak-height or
integrated-area ratio.

**R4 — Alkyne binding on different electrodes.** Feilchenfeld, H.; Weaver, M. J.
(1989). *Binding of alkynes to silver, gold, and underpotential deposited silver
electrodes as deduced by surface-enhanced Raman spectroscopy*.
**The Journal of Physical Chemistry 93**, 4276–4282.
[DOI: 10.1021/j100347a072](https://doi.org/10.1021/j100347a072).

Also recorded in [POTENTIAL_RESPONSE.md](docs/POTENTIAL_RESPONSE.md), this is
background for substrate-dependent alkyne SERS and the interpretation of extra
high-wavenumber bands. It is not an instrument calibration or a unique chemical
assignment of the current dataset's 2176 cm⁻¹ feature.

### Foundations of implemented numerical methods

| ID / method | Reference | Connection to this code |
| --- | --- | --- |
| M1 — Savitzky–Golay | Savitzky, A.; Golay, M. J. E. (1964). *Smoothing and Differentiation of Data by Simplified Least Squares Procedures*. **Analytical Chemistry 36**, 1627–1639. [10.1021/ac60214a047](https://doi.org/10.1021/ac60214a047). | `scipy.signal.savgol_filter` calls in [preprocess.py](sers_core/preprocess.py) and [fitters.py](sers_core/fitters.py), including background masking and seed/diagnostic processing. This does not mean final fitting operates on a smoothed display spectrum. |
| M2 — AIC | Akaike, H. (1974). *A new look at the statistical model identification*. **IEEE Transactions on Automatic Control 19**, 716–723. [10.1109/TAC.1974.1100705](https://doi.org/10.1109/TAC.1974.1100705). | Likelihood-based model comparison in `estimated_noise_information_criteria` and related helpers in [fitters.py](sers_core/fitters.py). Comparable scores require comparable data and likelihood definitions. |
| M3 — AICc | Hurvich, C. M.; Tsai, C.-L. (1989). *Regression and time series model selection in small samples*. **Biometrika 76**, 297–307. [10.1093/biomet/76.2.297](https://doi.org/10.1093/biomet/76.2.297). | Finite-sample correction in fit-metric helpers and the specialized CC/potential models. Its use in constrained nonlinear fits is a criterion choice, not a proof of exact finite-sample unbiasedness. |
| M4 — BIC | Schwarz, G. (1978). *Estimating the Dimension of a Model*. **The Annals of Statistics 6**, 461–464. [10.1214/aos/1176344136](https://doi.org/10.1214/aos/1176344136). | Parameter-count/log-sample-size penalty; the model review retains AICc/BIC disagreement. Project-specific warning thresholds are not supplied by this citation. |
| M5 — Separable nonlinear least squares / variable projection | Golub, G. H.; Pereyra, V. (1973). *The Differentiation of Pseudo-Inverses and Nonlinear Least Squares Problems Whose Variables Separate*. **SIAM Journal on Numerical Analysis 10**, 413–432. [10.1137/0710036](https://doi.org/10.1137/0710036). | Separation of linear amplitudes/background from nonlinear spectral parameters in [cc_mechanism.py](sers_core/cc_mechanism.py), [potential_response.py](sers_core/potential_response.py), and projection helpers. The project's constrained, penalized, and noise-profiled variants require their own diagnostics. |

The optional pybaselines algorithms have additional upstream references in the
[AsLS](https://pybaselines.readthedocs.io/en/stable/generated/api/pybaselines.Baseline.asls.html),
[iarPLS](https://pybaselines.readthedocs.io/en/stable/generated/api/pybaselines.Baseline.iarpls.html),
[rolling-ball](https://pybaselines.readthedocs.io/en/stable/generated/api/pybaselines.Baseline.rolling_ball.html),
and [SNIP](https://pybaselines.readthedocs.io/en/stable/generated/api/pybaselines.Baseline.snip.html)
documentation. The frequently cited Eilers–Boelens 2005 AsLS item is an
unpublished report, not a journal article with an assumed DOI. The pinned
provider and saved settings identify which method actually ran.

### Scientific-software citations

These are acknowledgments for numerical/plotting software actually used, with
bibliographic details supplied by the projects' official citation pages.

| Software | Recommended paper | Official citation guidance |
| --- | --- | --- |
| NumPy | Harris, C. R., et al. (2020). *Array programming with NumPy*. **Nature 585**, 357–362. [10.1038/s41586-020-2649-2](https://doi.org/10.1038/s41586-020-2649-2). | [Citing NumPy](https://numpy.org/citing-numpy/) |
| SciPy | Virtanen, P., et al. (2020). *SciPy 1.0: fundamental algorithms for scientific computing in Python*. **Nature Methods 17**, 261–272. [10.1038/s41592-019-0686-2](https://doi.org/10.1038/s41592-019-0686-2). | [Citing SciPy](https://scipy.org/citing-scipy/) |
| Matplotlib | Hunter, J. D. (2007). *Matplotlib: A 2D Graphics Environment*. **Computing in Science & Engineering 9**(3), 90–95. [10.1109/MCSE.2007.55](https://doi.org/10.1109/MCSE.2007.55). | [Citing Matplotlib](https://matplotlib.org/stable/project/citing.html) |

When reporting an analysis, cite the algorithms and software actually selected,
and preserve the SERS_analysis commit, package versions, analysis plan, and
relevant protocol/evidence. A bibliography cannot replace those run details.

## Open-source dependencies and attribution

### Numerical, plotting, and notebook dependencies

The requirement column follows [requirements.txt](requirements.txt); the pin
column follows [requirements-lock.txt](requirements-lock.txt). Links point to
upstream projects or their official documentation.

| Project | Requirement / direct pin | Use in this repository |
| --- | --- | --- |
| [NumPy](https://numpy.org/) | `>=1.24` / `2.4.6` | Native spectral arrays, vectorized profiles, matrix operations, covariance, and numerical summaries throughout `sers_core`. |
| [SciPy](https://scipy.org/) | `>=1.16` / `1.17.1` | Optimization, sparse baseline solves, peak detection/widths, Savitzky–Golay operations, interpolation, distributions, and numerical inference. See `preprocess.py`, `fitters.py`, and the specialized fit engines. |
| [pybaselines](https://pybaselines.readthedocs.io/en/stable/) | `==1.2.1` / `1.2.1` | Direct baseline provider and a comparison reference for native ALS/arPLS implementations; details below. |
| [Matplotlib](https://matplotlib.org/) | `>=3.7` / `3.11.1` | Spectra, residuals, model/uncertainty/comparison figures, and PNG/SVG/PDF figure export. |
| [ipywidgets](https://ipywidgets.readthedocs.io/) | `>=8,<9` / `8.1.9` | Notebook explorer controls in `explorer_redesign.py`, distinct from Panel controls. |
| [jupyterlab_widgets](https://github.com/jupyter-widgets/ipywidgets/tree/main/python/jupyterlab_widgets) | `>=3,<4` / `3.0.17` | JupyterLab frontend support for ipywidgets; a notebook compatibility dependency. |
| [nbformat](https://nbformat.readthedocs.io/) | `>=5,<6` / `5.11.1` | Read, validate, and create recorded/replay notebooks in `recording.py`; notebook contract checks. |
| [pypdf](https://pypdf.readthedocs.io/) | `>=6.16,<7` / `6.16.2` | Declared base dependency. A specific direct application call is not established by this documentation audit; figure rendering is attributed to Matplotlib. |

### Browser stack, tabular data, and development dependencies

| Project | Manifest / recorded version | Use in this repository |
| --- | --- | --- |
| [Panel](https://panel.holoviz.org/) | Panel requirements and `pyproject.toml`: `1.9.4` | Browser application shell, stage sections, widgets, callbacks, and state presentation in `sers_panel`. |
| [HoloViews](https://holoviews.org/) | Panel requirements and `pyproject.toml`: `1.23.2` | Declared visualization dependency in the optional Panel environment. |
| [Bokeh](https://bokeh.org/) | Panel lock and `pyproject.toml`: `3.9.2` | Panel's browser stack and direct `CheckboxGroup` use in [widgets.py](sers_panel/widgets.py). |
| [Param](https://param.holoviz.org/) | Panel lock and `pyproject.toml`: `2.4.2` | Parameters/events in the Panel shell and comparison intake. |
| [pandas](https://pandas.pydata.org/) | `pyproject.toml`: `>=2.2`; `uv.lock`: `3.0.6` | `DataFrame` tables in Panel source, candidate, summary, results, and potential-response sections. It is not an explicit line in the requirements pin files. |
| [sif_parser](https://github.com/fujiisoup/sif_parser) | `pyproject.toml` optional `[sif]` extra: `>=0.3.6,<0.4` | Optional Andor `.sif` spectral reading and calibration/metadata extraction in [sif_to_asc.py](sers_core/sif_to_asc.py). |
| [pytest](https://docs.pytest.org/) | `pyproject.toml` dev group / `uv.lock`: `9.1.1` | Test runner, separate from runtime analysis. |
| [Hatchling](https://hatch.pypa.io/latest/) | `pyproject.toml` build backend; no version pin there | Builds the packaged application; not a spectral-analysis algorithm. |

### How pybaselines is used

`ProjectBaselineProvider` in [preprocess.py](sers_core/preprocess.py) calls
**pybaselines 1.2.1** directly for `arpls`, `asls`, `iarpls`, `rolling_ball`, and
`snip`. It checks the provider version, records requested/effective settings and
diagnostics, and restores the baseline to the original axis when the selected
irregular-grid policy uses an intermediate grid.

The repository also implements native `als_baseline` and `arpls_baseline`
functions. [test_open_source_parity.py](tests/test_open_source_parity.py) contains
bounded synthetic comparisons of those functions against the pinned provider,
with normalized maximum difference and RMSE tolerances. The tests describe
fixture-level agreement, not numerical identity for arbitrary spectra. The
native arPLS function cites R2; the presence of the provider and its notice is
not evidence that the native source was copied from pybaselines.

The full retained notice is in
[THIRD_PARTY_NOTICES.txt](THIRD_PARTY_NOTICES.txt), corresponding to the upstream
[pybaselines v1.2.1 BSD-3-Clause license](https://github.com/derb12/pybaselines/blob/v1.2.1/LICENSE.txt).

### Licenses and alternatives considered

Dependency licenses belong to their upstream projects. In particular,
[Matplotlib has its own PSF-based license](https://matplotlib.org/stable/project/license.html),
and pybaselines has the BSD-3-Clause notice linked above. There is no top-level
project `LICENSE` in the reviewed source tree; dependency licenses must not be
presented as the license of SERS_analysis itself.

The dated [FRONTEND_TECH_SURVEY.md](docs/FRONTEND_TECH_SURVEY.md) discusses
alternatives such as lmfit, RamanSPy, rampy, SpectroChemPy, ramanchada2,
WrightTools, HyperSpy, Fityk, Shiny, PySide6/PyQtGraph, and marimo. It records
options and design references. Inclusion in that survey does not establish a
runtime dependency, copied source, or an implemented feature. The historical
Panel migration decision is recorded in
[PANEL_MIGRATION_PLAN.md](docs/PANEL_MIGRATION_PLAN.md).

## Development and code-navigation tools

These are documented workstation integrations. Installing the analysis
requirements does not install their runtimes or generate their local indexes.

| Tool | Documented version / setup | Purpose and scope |
| --- | --- | --- |
| [GitNexus](https://github.com/abhigyanpatwari/GitNexus) | `1.6.12`; [GITNEXUS.md](docs/GITNEXUS.md) | Derived symbol, dependency, impact, and flow queries. Its graph supplements current source reading. Refer to the [upstream license](https://github.com/abhigyanpatwari/GitNexus/blob/main/LICENSE) and the installed distribution's notice; do not assume all navigation tools have the same license. |
| [DeepWiki-Open](https://github.com/AsyncFuncAI/deepwiki-open) | Commit `d92819a9c9f3b99416e3580ff235fc9d3adf8b89`; [DEEPWIKI.md](docs/DEEPWIKI.md) | Local snapshot-based documentation and cited Q&A. The recorded snapshot includes working-tree content and is not a live view of the current Git tree. [License at the recorded commit](https://github.com/AsyncFuncAI/deepwiki-open/blob/d92819a9c9f3b99416e3580ff235fc9d3adf8b89/LICENSE). |
| [Serena](https://github.com/oraios/serena) | v1.7.0, commit `949a27ef1e5fda1a6e7b561e777bcece345c6ffd`; [.serena/README.md](.serena/README.md) | Live Python symbol retrieval, references, and symbolic editing, subject to project scope filters. [License at the recorded commit](https://github.com/oraios/serena/blob/949a27ef1e5fda1a6e7b561e777bcece345c6ffd/LICENSE). |
| graphify | [CODE_GRAPH.md](docs/CODE_GRAPH.md) | Additional derived code maps; inspect the guide for its setup and evidence boundaries. |

Local runtimes, generated wiki exports, workstation state, and derived graphs
are not shipped analysis results. Source changes require a fresh snapshot/index
and renewed documentation review. Preserve the recorded source snapshot and its
evidence when a generated guide is used to support an interpretation.

## Verification and reproducibility

The [tests](tests/) cover several different layers; their existence should not
be confused with a passing result for a particular environment or experimental
dataset.

| Verification layer | Examples | What it can establish |
| --- | --- | --- |
| Input and preprocessing contracts | [test_io_validation.py](tests/test_io_validation.py), [test_preprocess.py](tests/test_preprocess.py), [test_open_source_parity.py](tests/test_open_source_parity.py), [test_p0_native_axis_preservation.py](tests/test_p0_native_axis_preservation.py) | Defined parsing, axis, preprocessing, and bounded upstream-comparison behavior. |
| Spectral fit and inference contracts | [test_global_contracts.py](tests/test_global_contracts.py), [test_fitters.py](tests/test_fitters.py), [test_covariance_conditioning.py](tests/test_covariance_conditioning.py), [test_extra_search.py](tests/test_extra_search.py) | Model, covariance, finite-solution, and controlled-search behavior on the tested cases. |
| UI and workflow state | [test_panel_staged.py](tests/test_panel_staged.py), [test_local_gui_workflow.py](tests/test_local_gui_workflow.py), [test_multicohort_workflow.py](tests/test_multicohort_workflow.py) | Decisions, state transitions, stale-result handling, and application/core contracts. |
| Export and provenance | [test_publication_provenance_graph.py](tests/test_publication_provenance_graph.py), [test_p0_frozen_export.py](tests/test_p0_frozen_export.py), [test_recording.py](tests/test_recording.py) | Result identity, retained evidence, serialization, and export/replay contracts. |
| Scientific validation runners | [run_general_sers_validation.py](scripts/run_general_sers_validation.py), [run_stark_publication_validation.py](scripts/run_stark_publication_validation.py), [run_cc_mechanism_validation.py](scripts/run_cc_mechanism_validation.py), [run_potential_response_validation.py](scripts/run_potential_response_validation.py) | Explicitly scoped synthetic, recovery, interval, or hierarchy evidence when those runners are actually executed with their documented protocols. |

The band-descriptor, arPLS-convergence, and solver-comparison studies are recorded
under [docs/protocols/](docs/protocols/) and their corresponding scripts. Smoke,
pilot, and full validation are different scopes. Opening an application is not
an instruction to run every research protocol.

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
| [ADAPTIVE_PEAK_SEARCH.md](docs/ADAPTIVE_PEAK_SEARCH.md) | Four-family peak model comparison (`pseudo_voigt`, `asymmetric_pseudo_voigt`, `generalized_gaussian`, `uniform_lorentzian`) and exploratory adaptive search. |
| [SIF_TO_ASC.md](docs/SIF_TO_ASC.md) | Andor `.sif` → `.asc` conversion, calibration-axis verification, and automatic fallback rules. |
| [SCIENTIFIC_SPOT_REVIEW.md](docs/SCIENTIFIC_SPOT_REVIEW.md) | SPOT weighting, display processing, and the staged analysis contract. |
| [MULTICOHORT.md](docs/MULTICOHORT.md) | Independent cohort comparison, common-window evidence, references, and replay. |
| [CC_WORKFLOW_UI.md](docs/CC_WORKFLOW_UI.md), [CC_MECHANISM_COMPARISON.md](docs/CC_MECHANISM_COMPARISON.md) | Calibrated CC input, model comparison, review, and export. |
| [CPA_BAND_COMPARISON.md](docs/CPA_BAND_COMPARISON.md) | Independent empirical CPA fits and sensitivity; earlier fallback descriptions must be read in their policy context. |
| [POTENTIAL_RESPONSE.md](docs/POTENTIAL_RESPONSE.md) | Optional joint observed profiles, raw provenance, literature boundaries, uncertainty, and reviewed packages. |
| [BACKGROUND_NORMALIZATION.md](BACKGROUND_NORMALIZATION.md) | Baseline and normalization behavior. |
| [Band-descriptor decision](docs/decisions/2026-10-13-band-descriptor.md), [protocols/](docs/protocols/) | Definition and validation of band observables and targeted numerical studies. |
| [ITERATIVE_FIT_RECOVERY.md](docs/ITERATIVE_FIT_RECOVERY.md) | Historical multi-round recovery behavior; use FIT_WARNINGS for the current v2 action. |
| [VERIFY_PANEL_OUTPUT.md](docs/VERIFY_PANEL_OUTPUT.md) | Comparing console exports with archived real-acquisition results. |
| [DESIGN.md](DESIGN.md), [TK_WORKFLOW_REVIEW.md](docs/TK_WORKFLOW_REVIEW.md), [PANEL_MIGRATION_PLAN.md](docs/PANEL_MIGRATION_PLAN.md) | Design decisions and dated workflow/migration reviews. |
| [GUI_TROUBLESHOOTING.md](GUI_TROUBLESHOOTING.md) | Desktop application troubleshooting. |
| [FRONTEND_TECH_SURVEY.md](docs/FRONTEND_TECH_SURVEY.md) | Dated survey of spectroscopy packages, frontends, skills, and MCP tooling; consideration is not adoption. |
| [THIRD_PARTY_NOTICES.txt](THIRD_PARTY_NOTICES.txt) | Retained third-party license notice. |
| [README.ko.md](README.ko.md) | Korean edition of this project overview, architecture, contracts, and references. |

This project supports quantitative screening, model comparison, and explicit
scientific review. A successful optimization, a favorable information criterion,
a validation fixture, or a publication-style figure does not by itself establish
experimental reproducibility or identify a molecular mechanism.
