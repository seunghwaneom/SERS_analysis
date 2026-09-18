# Deep code review and automation gap analysis (2026-09-17)

Read-only review of the working tree at commit `ec8e984` plus the uncommitted diff
(35 modified tracked files, ~6.4k insertions / ~4.2k deletions, ~40 untracked files).
No code was changed, no tests were modified, nothing was committed.

Method: five parallel read-only review lanes (scientific core, desktop GUI and CLI,
architecture and duplication, test-suite health, repository hygiene) plus direct
static analysis (ruff 0.14.0 via `uvx`, radon, an AST scan for function length,
`pytest --collect-only`). Every High finding and a sample of Medium findings below
were re-read at the cited line by the lead before entering this document. Findings
that were not independently re-read are marked "(agent report)".

## 1. Summary

| Area | Status | Evidence |
|---|---|---|
| Latent runtime bugs (NameError) | 2 confirmed | §2.1 |
| Numerical diagnostics | 2 High confirmed in `analysis.py` | §2.2 |
| Provenance hashing | 1 High latent in `config.py` | §2.3 |
| Fit acceptance | 2 High confirmed in `fitters.py` (sigma bound, covariance gate) | §2.6 |
| Total | 41 findings, 11 High | §2 |
| GUI thread safety | 1 High confirmed in `app.py` | §2.4 |
| Layering | core imports GUI (real cycle, deferred import) | §2.5 |
| Test collection | 0 errors scoped to `tests/`, 214 errors from repo root | §3.1 |
| Lint baseline | 98 ruff errors (4 undefined names, 11 unused vars, 54 unused imports) | §3.2 |
| Complexity | 71 functions ≥150 lines; 5 files >2000 lines | §3.3 |
| Repo hygiene | 337 MB `reports/`, 68 MB `graphify-out/`, 9 `*.py.lock/`, 55 stale pytest temp dirs, all unignored | §3.4 |
| Uncommitted diff | ~2 of 35 files are >95% line-ending churn | §3.5 |

Software status: static analysis and test collection ran fresh this session (commands in §3).
No test suite was executed by the lead. Scientific status: not evaluated; no estimator,
threshold or holdout was touched. Native GUI status: not exercised; findings are from source reading.

## 2. Ranked findings

Severity: High = wrong result or crash on a reachable path. Medium = correctness risk,
silent failure, or maintainability blocker. Low = hygiene.

### 2.1 Undefined names (confirmed by ruff F821 and by reading)

| # | Location | Sev | Evidence | Fix | Automatable |
|---|---|---|---|---|---|
| 1 | `sers_core/reporting.py:94` | High | `resolve_report_output_path` calls `_extract_date_tag(str(base_dir))`; no such symbol exists anywhere in `sers_core/`. Reached from `recording.py:1683` (`export_and_record_nir`) whenever `request.output_dir is None`; GUI export at `app.py:5884` forwards `output_dir` unchanged. Present in HEAD too, so not a regression of the dirty diff. `tests/test_recording.py` imports the function but never exercises the `output_dir=None` branch. | Restore or inline the date-tag helper; add a unit test for the `output_dir=None` path. | yes: ruff F821 in CI |
| 2 | `sers_core/gui.py:283` | High (dead path) | `_load_records_from_paths` calls `load_spectral_data`, but the module only imports `load_spectral_record` (line 7). No caller of `_load_records_from_paths` exists in `sers_core/`, `sers_local_gui/` or `tests/`. | Delete the dead helper or import the loader. | yes: ruff F821 |
| 3 | `sers_core/nir_publication_effect.py:181` | Low | Local annotation `dict[tuple[CohortId, SpotId, ScanId], EffectValues]` names `SpotId`/`ScanId` which are not imported. Not evaluated at runtime (verified on 3.14) but breaks any `get_type_hints` consumer. | Import the two aliases. | yes: ruff F821 |

### 2.2 Numerical diagnostics, `sers_core/analysis.py` (confirmed)

| # | Location | Sev | Evidence | Fix | Automatable |
|---|---|---|---|---|---|
| 4 | `analysis.py:775` | High | `r2 = 1.0 - ... if denom > 0 else 1.0`: constant inlier centers report a perfect linearity score, while the sibling diagnostic at `:712` returns `None` for the same degenerate case. A zero-shift spectrum scores like a textbook linear one. | Return `np.nan` for `denom == 0` and make both diagnostics agree. | yes: unit test with constant `y` |
| 5 | `analysis.py:746` | High | `warnings.simplefilter("ignore", np.exceptions.RankWarning)` wraps two `np.polyfit(..., 1, w=...)` calls (`:750`, `:770`) run with `full=False`, so a rank-deficient fit returns slope/intercept with no flag, unlike `_descriptive_slope` at `:95` which returns `np.nan` when `rank != 2`. | Use `full=True` and expose `rank < 2` in the returned dict. | yes: unit test with collinear `x` |
| 6 | `analysis.py:434` | Medium (agent report) | Per-axis rescans of every fit and component, duplicating the predicate at `:405-411`; O(axes × fits × components). | Build one keyed index in a single pass. | no: benchmark |
| 7 | `analysis.py:65` | Medium (agent report) | Three SVDs per call (`matrix_rank`, `cond` twice) invoked per voltage group per spot. | Compute `cond` once; finite bounded `cond` implies full rank. | no: profile |
| 8 | `analysis.py:721, :747, :520, :841, :30` | Medium (agent report) | Scientific thresholds hardcoded (`sigma_clip=3.0`, three clipping rounds, `< 3` voltage levels, `1e12` condition limit). | Move to `config.py` so they land in provenance. | partly: ruff PLR2004 |

### 2.3 Provenance and configuration, `sers_core/config.py` and `candidate_discovery.py`

| # | Location | Sev | Evidence | Fix | Automatable |
|---|---|---|---|---|---|
| 9 | `config.py:48` and `:90` | High (latent, confirmed) | `_thaw_frozen_json` / `_semantic_value` decide object-vs-array by `type(value).__name__ == "_FrozenJsonObject"` or a "tuple of (str, x) pairs" heuristic. `types.py:161` has a real `_FrozenJsonArray` tag that `_canonical_json_value` dispatches on; `config.py` ignores it. A frozen array of `[str, x]` pairs (shape of `reasons: tuple[tuple[str, str], ...]` at `candidate_discovery.py:74`) collapses into a dict, dropping duplicates and altering `analysis_plan_content_sha256` (`:521`). No provenance key stores such an array today. | Reuse `types._canonical_json_value`, or test `isinstance(value, _FrozenJsonArray)` before the heuristic. | yes: round-trip unit test |
| 10 | `config.py:1039` | Medium (confirmed) | `low = min(window[0] for window in windows)` raises bare `ValueError` on empty candidates. | Explicit empty-input domain error. | yes: unit test |
| 11 | `candidate_discovery.py:588` vs `config.py:1035` | Medium (agent report) | Width heuristics (`0.5 * parent_width`, `2.0 * candidate.width`, `0.25 * separation`) are set in one module and undone in the other; comment at `config.py:1032` acknowledges it. | Hoist the factors to named constants shared by both sites. | no |
| 12 | `config.py:263`, `:141-143`, `:1113`, `:1188` | Medium (agent report) | Validator hard-codes policy literals (`max_iter != 200`, `!= 400`, `!= 0.1`, `6 if ... else 3`) that duplicate the builder. | Single module constants referenced by both. | no |
| 13 | `sers_core/cc_mechanism.py:480-481`, `pipeline.py:1164`, `potential_response_observables.py:585,589,628`, `potential_response_uncertainty.py:1277`, `general_sers_validation.py:460,1673-1674`, `potential_response_reporting.py:185` | Medium | 11 ruff F841 unused locals. Several (`projected_columns`, `projected_y`, `holdout_control`, `holdout_realistic`, `selected_assessment`) are names of computed intermediates that are then never used, which usually means a dropped branch. | Review each; delete or wire through. | yes: ruff F841 |
| 14 | `sers_core/fitters.py:776`, `sers_local_gui/state.py:169` | Low | Loop variable `field` shadows `dataclasses.field` import (ruff F402). | Rename the loop variable. | yes |

### 2.4 Desktop GUI and CLI (`sers_local_gui/`, `SERS data analysis local.py`)

| # | Location | Sev | Evidence | Fix | Automatable |
|---|---|---|---|---|---|
| 15 | `app.py:5353` (`load_spots`), `:5307`, `:5885` | High (confirmed) | `_start` (`:4845`) runs the operation on a daemon `threading.Thread` (`:4868-4869`); the closures call `self._config()` and `self._source()` which read Tk variables (`state.base_dir_var.get()`, `plot_scope_var.get()` at `:4816`). `shutdown()` (`:6523`) sets `_shutting_down` and calls `root.destroy()` (`:6545`) without joining `active_thread`, while `_drain` returns early on `_shutting_down` (`:4920`), so a worker mid-read can hit a torn-down interpreter and its exception is queued to nobody. | Snapshot `AnalysisConfig` and source path on the main thread before `_start`; join or drain the worker before `destroy()`. | partly: ast-grep rule for `*_var.get()` inside closures passed to `_start`; headless Tk test asserting `Variable.get` runs on the main thread |
| 16 | `app.py:5123-5146` | Medium (confirmed) | `_drain` assigns `state.last_result` before `controller.publish`/gallery rendering; the enclosing `except Exception` then reports "error" while the new result is already committed. | Assign `last_result`/`last_config` only after publish succeeds. | no |
| 17 | `app.py:5326`, `:5879`, `:5891`, `:5734-5747` | Medium (agent report) | Worker thread writes `_completed_configs`, `_source_quality_snapshots`, `state.last_export`; closures read live `_potential_review`. | Route all writes through the `_drain` result handler. | no |
| 18 | `app.py:5717` vs CLI `:1170` | Medium (confirmed) | GUI `_run_uvvis` calls `load_uvvis_record` bare so one unreadable file aborts the load; the CLI loader catches per-file errors into a warnings list (`:1174-1177`). | GUI should call the CLI loader and surface warnings. | no |
| 19 | `app.py:4816-4822` vs CLI `:1345-1347` | Medium (agent report) | GUI `_config()` restates argparse defaults (`8.0`, `3`, `2.0`, `0.02`). | Build the GUI config via `nir_run_spec_to_analysis_config` as the CLI does. | no |
| 20 | CLI `:2579` | Medium (confirmed) | `except (FileNotFoundError, OSError, CLIUsageError, ValueError)` returns 2 for all, so a `ValueError` from deep inside fitting is reported as a usage error with no traceback. | Return 2 only for `CLIUsageError`; gate tracebacks behind `--debug`. | yes: ruff BLE001 |
| 21 | CLI `:23` | Medium (confirmed) | `DEFAULT_DATA_ROOT` falls back to `G:/내 드라이브/KAIST/_CCM/SERS/NIR`; `app.py:1861` inherits it. | Default to `Path.cwd()`; require `SERS_DATA_ROOT` or `--data-root`. | yes: `--help` golden test |
| 22 | `app.py:4707, 4741, 5524, 5571, 5632`; `potential_response.py:549` | Medium (agent report) | Bare `except Exception` turns `IndexError`/`KeyError` from stale widget state into user-facing "merge error" dialogs; teardown swallows all errors. Repo-wide: 33 bare `except:`/`except Exception:` sites in `sers_core` + `sers_local_gui`, 16 followed by `pass`. | Narrow to `(ValueError, KeyError)` / `tk.TclError`. | yes: ruff BLE001, S110 |
| 23 | CLI `:2559-2567`, `:2594` | Low (agent report) | `--gui` discards `--matplotlib-backend` (GUI forces `TkAgg` at `app.py:6549`); bare invocation and `main([])` have different contracts; `main()` mutates the module global `GUI_INITIAL_TASK`. | Route both entry points through `main()` with an explicit initial-task argument. | no |

### 2.5 Architecture and layering

| # | Location | Sev | Evidence | Fix | Automatable |
|---|---|---|---|---|---|
| 24 | `sers_core/explorer_redesign.py:1675`, `:2077` | High (confirmed) | Core imports `sers_local_gui.analysis_rendering` at call time; that module imports `sers_core.plotting` and `sers_core.types` at module level (`analysis_rendering.py:4-11`). Real cycle hidden by deferred import. | Inject the renderer as a callback from the GUI; add an import-linter forbidden contract. | yes: import-linter (module-level only) |
| 25 | `sers_core/*.py` | High (confirmed count) | 121 indented `from .x import` deferred imports across `sers_core` (17 in `explorer_redesign.py`). They mask the true import graph from every static tool. | Budget the count and ratchet down; grep lint fails on new ones. | yes: grep lint with a pinned budget |
| 26 | `explorer_redesign.py:1664-3661` | High (confirmed) | A 1998-line `build_explorer_gui` with asyncio, threading, base64 HTML and `savefig` (`:2103`, `:2429`) lives inside `sers_core`. | Move to the GUI layer. | module-size lint |
| 27 | duplication (agent report, spot-checked table) | Medium | Canonical-JSON serialization in 13 modules; plain sha256 digest in 9; domain-separated digest in 4; hex-sha validator in 4; closed-key validator in 5; manifest validate+load in 5; asset record in 4; atomic stage→backup→replace→rollback publish in 6; hardlink-from-temp publish in 5. Full table in Appendix A. | Kernel modules under `sers_core/_kernel/` (canonical, digest, validate, manifest, atomic). Digest variants are not byte-equivalent (`types.py:185` uses `ensure_ascii=False`; stark helpers use the default), so any consolidation needs a byte-equality gate against committed evidence (`sers_core/general_sers_evidence/v3`). | jscpd `--min-tokens 25`; pylint duplicate-code with `min-similarity-lines=4` |
| 28 | `assessment_reporting.py:212,257,277`, `cpa_band_reporting.py:428` | Medium (agent report) | Cross-module imports of private names (`_assessment_payload`, `_plain_json`, `_voltage_panel`). | Promote to public API or move to the kernel. | ruff PLC2701 (preview) |
| 29 | `sers_core/__init__.py` (84 lines) | Medium (agent report) | GUI imports 34 distinct `sers_core` submodules directly; no facade. | Introduce a facade incrementally, starting with the modules the GUI touches most. | import-linter layers contract |
| 30 | `sers_core/` flat namespace | Medium (confirmed) | 126 modules in one directory: 56 `nir_publication_*`, 12 `stark_*`, 8 `general_sers_*`, 8 `potential_response_*`. | First subpackage pilot: `sers_core/nir_publication/` with shim re-exports. | n/a |

### 2.6 Scientific core: `fitters.py`, `preprocess.py`, `models.py`, `pipeline.py`

| # | Location | Sev | Evidence | Fix | Automatable |
|---|---|---|---|---|---|
| 31 | `fitters.py:2586` | High (confirmed) | `_bounds` hardcodes `upper.extend((1e9, bounds_cm1[1], 80.0, 1.0))`, a sigma ceiling of 80 cm⁻¹, while the built-in profile at `config.py:178` sets `maximum_width_cm1=40.0`; the optimizer explores widths the eligibility gate later rejects. | Derive sigma bounds from `profile.discovery.minimum_width_cm1`/`maximum_width_cm1`. | partly: ruff PLR2004; unit test that bounds track the profile |
| 32 | `fitters.py:3512-3516` | High (confirmed) | The accept gate checks finiteness of parameters, prediction, likelihood and FWHM but never `ordered_covariance`, so an all-`inf` covariance from `curve_fit` is recorded as `success=True`. | Add `np.all(np.isfinite(ordered_covariance))` to the conjunction. | unit test with a rank-deficient fixture |
| 33 | `preprocess.py:808`, `:846` | Medium (confirmed) | `spla.spsolve(penalty, weights * y)` is never checked; a singular system yields an all-NaN baseline plus `MatrixRankWarning` instead of an exception. | Assert `np.all(np.isfinite(baseline))` after each solve. | yes: `-W error::scipy.sparse.linalg.MatrixRankWarning` |
| 34 | `preprocess.py:1425-1444` | Medium (agent report) | Short ROIs (`y_roi.size <= 3`) silently fall back from ALS to `linear_endpoint_baseline`; `remove_background_roi` does not record the substitution. | Return the applied method, or raise. | unit test on a 3-point ROI |
| 35 | `fitters.py:84-86` | Medium (confirmed) | No-sigma fallback uses `s = np.std(residual)` then `chi2 = sum((residual/s)**2)`, so reduced chi² ≈ 1 by construction. Latent: the only call site (`:3358`) discards it. | Return `None` for reduced chi² without sigma. | property test: a bad fit must not score ≈1 |
| 36 | `preprocess.py:1975-1977` | Medium (agent report) | `np.polyfit(x, y, 3)` on raw wavenumbers (~2000–2400) gives a Vandermonde spanning ~1 to 1.4e10. | Use `np.polynomial.Polynomial.fit` (domain-scaled). | yes: `-W error::numpy.exceptions.RankWarning` |
| 37 | `pipeline.py:1343-1344` | Medium (agent report) | `except (KeyError, TypeError, ValueError): return False` in the assessment-reuse check turns any bug into a silent full refit. | Log, or re-raise anything that is not a known provenance mismatch. | partly: ruff TRY/BLE |
| 38 | `fitters.py:1753` | Medium (agent report) | `find_peaks(residual, prominence=0.0)` sees only positive excursions; over-predicted features (negative troughs) never count as unresolved. | Also run on `-residual` and union. | unit test with inverted residual |
| 39 | `fitters.py:1356-1360` | Medium (agent report) | Residual acceptance thresholds are literals (`0.25`, `0.5`, `2.0`, `0.30`) unlike the width/prominence limits on `AcquisitionProfile`. | Move onto the profile. | yes: ruff PLR2004 |
| 40 | `fitters.py:3484` | Medium (confirmed) | `jac=jacobian if choice.family == "pseudo_voigt" else None` withholds the analytic Jacobian from the asymmetric family although `models.py:163-166` supports it; those fits fall back to finite differences. | Pass the Jacobian for both, or document the exclusion. | parity test plus benchmark |
| 41 | `models.py:87-88`; `fitters.py:32` | Low | Unused `apex` bindings; unused import `remove_background_roi_with_context` (last link into the legacy baseline stack). | Remove. | yes: ruff F841/F401 |

Positive observations from this lane, worth protecting with lint: no bare `except Exception`
in the reviewed files (all handlers name concrete types, `CancelledError` re-raised first at
`fitters.py:3527`); per-fit RNGs are derived from sha256 over seed, region, filepath and
model choice (`fitters.py:2598-2604`); baseline non-convergence propagates to the assessment
gates (`fitters.py:4176, 4404, 4439`). The peak model exists twice with no agreement test
(`models.py:258-277` loop form vs `:150-212` broadcast form); a Hypothesis property test
comparing values and finite-difference Jacobians would pin both. The robust-scale idiom
(`1.4826 * MAD`) is re-derived at `preprocess.py:48-52, 273-276, 360-365, 1529, 1705`.

## 3. Automation gaps (with fresh evidence)

### 3.1 Test collection is broken from the repository root

```
python -m pytest --collect-only -q            # 3921 collected, 214 errors, 26.8 s
python -m pytest --collect-only -q tests      # 2834 collected,   0 errors,  3.0 s
```

Root cause: no `pytest.ini`/`pyproject.toml` with `testpaths`, so pytest walks
`artifacts/` (113 errors), `runs/`, `task12-*/` and `.omo/`, which contain snapshot
copies of old source trees sharing test basenames with `tests/`. 170 errors are
"import file mismatch", 30 are `PermissionError` on 55 stale pytest basetemp
directories inside the repo (28 under `artifacts/`, 16 under `.omo/`), 8 are
`ModuleNotFoundError: tests_python`. The 600-second timeout recorded in the previous
session handoff is consistent with this root-dir pollution rather than slow tests
(agent-measured: `test_fitters.py` 33 passed in 2.9 s, `test_cli_staged.py` 39 in 3.6 s,
`test_local_gui_workflow.py` 119 in 19.7 s).

Also confirmed: no `tests/conftest.py`, no `tests/__init__.py`, only 21 `@pytest.fixture`
across 187 files, 12 files call `tk.Tk()` unguarded (headless CI errors instead of skipping),
and only two files isolate Tk correctly via subprocess + exit code 77
(`tests/test_tk_quality_ui.py:418`, `tests/test_voltage_independent_ui.py:321`).
`tests/test_gui_figures.py:138` documents that a second Tk root per process is unreliable
on Windows, yet `test_publication_review.py:22` and `test_publication_review_export.py:31`
each define a module-scoped root, so `-n auto` is unsafe for the GUI tier.

Prose pins (AGENTS.md §5 forbids them): at least `tests/test_local_gui_workflow.py:2803`
(`status_var.get() == "Recovered staged analysis"`), `test_ui_workflow_e2e.py:291`,
`test_explorer_staged.py:490`, `:1889`, `test_analysis_visualization.py:858` (agent report;
the `test_cc_mechanism_reporting.py:141` item is a sentinel file check, not a prose pin).

Placeholder rot: none (0 `xfail`, 0 `assert True`, 0 TODO/FIXME in `tests/`).

### 3.2 No lint, type-check, or formatter configuration

No `pyproject.toml`, `ruff.toml`, `mypy.ini`, `.pre-commit-config.yaml`, or CI workflow
exists. ruff, black, mypy, radon, vulture are not installed in the project interpreter.

```
uvx ruff@0.14.0 check sers_core sers_local_gui scripts "SERS data analysis local.py" "SERS data analysis marimo.py" --statistics
54 F401 unused-import   13 E402   11 F841 unused-variable   5 E731   4 E702
 4 F821 undefined-name   2 E701   2 E741   2 F402   1 F842      = 98 errors, 54 auto-fixable
```

Three invalid `# noqa` directives in `sers_local_gui/publication_review_worker.py:205,224,244`.
`print(` appears 46 times in `sers_core/` (library code); there is one TODO in the tree.

### 3.3 Complexity hotspots (radon, AST scan)

71 functions are ≥150 lines. Largest:

| Function | File | Lines | radon CC |
|---|---|---|---|
| `build_explorer_gui` | `sers_core/explorer_redesign.py:1664` | 1998 | — |
| `build_options_frame` | `sers_local_gui/frames.py:681` | 960 | — |
| `StagedRegionFitter._fit_voltage_set` | `sers_core/fitters.py:2807` | 591 | 108 |
| `injection_recovery` | `sers_core/potential_response_uncertainty.py:1157` | 513 | 119 |
| `_run_analysis_on_records` | `sers_core/pipeline.py:1858` | 490 | — |
| `SersGuiApp._update_buttons` | `sers_local_gui/app.py:5900` | 356 | 164 |
| `SersGuiApp._drain` | `sers_local_gui/app.py:4919` | 318 | 108 |
| `ProvenanceGraph._validate_links` | `sers_core/publication_provenance.py:484` | — | 149 |
| `_validate_manifest` | `sers_core/voltage_independent_reporting.py:392` | — | 120 |
| `_validate_global_region_payload` | `sers_core/reporting.py:801` | 334 | 114 |

radon maintainability index is rank C (0.00) for every large module. Five files exceed
2000 lines (`fitters.py` 4441, `explorer_redesign.py` 3661, `plotting.py` 2894,
`pipeline.py` 2401, `reporting.py` 2337).

### 3.4 Repository hygiene

`git check-ignore` returns nothing for all of: `sers_local_gui/frames.py.lock/`, `.hermes/`,
`.playwright-mcp/`, `graphify-out/` (68 MB), `reports/` (337 MB), `config/`,
`~$*.docx`. Nine `*.py.lock/` directories exist (each holds one `info` JSON with a pid and
owner token; matches a symbol-editor lock, most likely Serena). `.gitignore:41` covers
`/sers_core/*.lock*` only. Ten `.orig` files and five `.lock` dirs sit inside `sers_core/`
itself, inflating duplicate-detector and graph counts.

Dependency drift: `requirements-lock.txt` pins numpy 2.4.6 / matplotlib 3.11.1 /
ipywidgets 8.1.9, the environment has 2.3.5 / 3.10.8 / 8.1.8 (behind the lock, not
incompatible). `marimo` is declared in `requirements-marimo.txt` but not installed, so the
marimo surface cannot be verified here; no test imports it, so nothing skips.

`scripts/run_stark_publication_validation.py` has no matching test file.

### 3.5 The uncommitted diff

Real content (agent-read, lead-verified on two files): staged region search-bound clamping
(`pipeline.py:592-679`), cooperative `cancel_check` inside curve_fit closures plus an
analytic pseudo-Voigt Jacobian (`fitters.py:3438-3481, 4178-4210`), a multi-select CC peak
listbox replacing three comboboxes (`app.py`, `frames.py`), and CLI wiring for
`candidate_filter_cm1`. No debug prints or commented-out blocks in the sampled hunks.

Line-ending churn dominates two files:

| File | `git diff --numstat` | `--ignore-all-space --ignore-blank-lines` |
|---|---|---|
| `sers_core/config.py` | 1403 / 1366 | 43 / 6 |
| `tests/test_cli_staged.py` | 1406 / 1405 | 2 / 1 |

HEAD `config.py` has mixed CRLF/LF; the working copy is pure LF. `.gitattributes` sets
`* -text` deliberately (provenance hashes over source bytes), so an editor, not git,
normalized these. Because the previous handoff requires "tracked baseline hashes preserved",
committing these two files as-is would silently change any provenance digest computed over
their bytes. They should be re-normalized to HEAD's line endings or committed as a separate,
explicitly labeled normalization commit after checking which digests depend on them.

## 4. Improvement backlog (pilot-sized, no fixed multipliers)

Each item names the smallest slice that stands alone so the cost can be measured before
committing to the rest. Order is by value per unit of risk.

1. **pytest configuration.** Add `pytest.ini` with `testpaths = tests`,
   `norecursedirs = artifacts runs .omo .omc .tmp_pytest task12-* *.lock`,
   `addopts = --import-mode=importlib --strict-markers`, and four registered markers
   (`unit`, `integration`, `gui`, `slow`). Pilot: the config file alone, then
   `pytest --collect-only` from root must report 0 errors. Measured gate: 26.8 s → ~3 s.
2. **`tests/conftest.py`.** Auto-mark by module inspection (`tkinter` import → `gui`,
   `subprocess.run` → `integration`, else `unit`); one session-scoped Tk probe that skips the
   `gui` tier on `TclError`; pin matplotlib to `Agg`. Explicit `slow` on the high-iteration
   fitter tests (`test_fitters.py:170,287,406,431`, `test_analysis.py:2178,2246,2403`).
   Fast lane: `python -m pytest tests -m "not gui and not integration and not slow" -q`.
   The sub-60-second target is unmeasured; confirm once with `--durations=25`.
3. **Fix the two NameErrors** (`reporting.py:94`, `gui.py:283`) and add the
   `output_dir=None` unit test. Pilot: one commit, two tests.
4. **Ruff baseline.** `pyproject.toml` `[tool.ruff]` selecting `F, E, B, BLE, PLR0915, C901`
   with `per-file-ignores` for the current 98 hits, then ratchet. `--fix` clears 54 unused
   imports mechanically. Pilot: enable `F821, F841, F402` only (17 hits) and fix them.
5. **`.gitignore` and `.gitattributes`.** Add `*.py.lock/`, `~$*`, `/.hermes/`,
   `/.playwright-mcp/`, `/reports/`, `/graphify-out/`, `/config/` (confirm `config/` is
   not meant to be tracked). Keep `* -text` but add a pre-commit check that rejects diffs
   whose `--ignore-all-space` stat is under 5% of the raw stat.
6. **Stale basetemp sweep.** Delete the 55 `pytest-*` directories after owner sign-off; add
   `--basetemp` outside the tree to `addopts`.
7. **`analysis.py` degenerate-case fixes** (findings 4, 5) with the two unit tests named.
   These change reported diagnostics, so they need a scientific sign-off and a note in
   the provenance changelog before merging.
8. **`config.py` frozen-array dispatch** (finding 9) with the round-trip test. Latent
   today; fix before any provenance key stores a `[str, x]` pair array.
9. **JobRunner extraction from `SersGuiApp`.** `_start`, `_drain`, `_is_busy`,
   `_cancel_check`, `cancel`, `_close_unconsumed_gallery` (`app.py:4835-5250`) behind
   `submit(snapshot, operation)`. Makes finding 15 structurally impossible. Pilot: extract
   and keep `load_spots` as the only caller; measure churn before moving the other callers.
   Follow-ups in the same shape: `ButtonStateResolver` (`_update_buttons`,
   `_refresh_workflow_controls`, `_workflow_hint`) as a pure function returning a dict, then
   the PotentialResponse (`app.py:2607-3370`) and CCComparison (`:2313-2607`) controllers.
   The manual-QA scaffolding at `app.py:6288-6512` belongs in a test module.
10. **import-linter.** One forbidden contract (`sers_core` must not import `sers_local_gui`)
    fails today on `explorer_redesign.py:1675`; fix by callback injection at `:2077` first.
    Pair with a grep lint that pins the deferred-import count at 121 and ratchets down.
11. **Shared kernel, lowest-risk pilot first.** Scalar validators
    (`publication_estimands.py:16`, `publication_aggregation.py:29`): pure functions, no
    persisted output. Then plain digest (`stark_interval_validation.py:24` +
    `stark_trend_diagnostics.py:15`, identical bodies) gated by a byte-equality test that
    recomputes every digest under `sers_core/general_sers_evidence/v3` and asserts no change.
    Do not consolidate settings dataclasses; standardize the idiom instead.
12. **First subpackage.** Move the four `nir_publication_*` export/plot-type modules into
    `sers_core/nir_publication/` with shim re-exports; measure GUI churn before the other 52.
13. **CI workflow.** Fast lane on every push (item 2), ruff (item 4), import-linter
    (item 10), `pip check` against `requirements-lock.txt`, and a docs-link check for
    `docs/*.md` and README references. GUI tier on a Windows runner, serial, never `-n auto`.

## 5. Review-time statuses

- `software_status`: fresh static evidence only. ruff, radon, AST scan and
  `pytest --collect-only` (root and `tests/`) ran this session; commands and counts in §3.
  No test suite was executed by the lead; the three per-file timings in §3.1 are from the
  test-review agent and were not re-run.
- `scientific_status`: not evaluated. No estimator, threshold, holdout or evidence root was
  touched. Findings 4, 5 and 9 describe diagnostic edge cases and a latent hash defect; they
  do not change any recorded result until fixed.
- `native_gui_status`: not exercised. GUI findings come from reading `app.py` and the CLI;
  no window was opened.

Not done this cycle: no fixes applied, no `graphify update` (no code changed), no full
test run, no commit. The dirty tree is unchanged.

## 6. Approved defect patch (2026-09-17)

The owner selected **concrete defects plus minimal automation**, not the full
architecture backlog. The read-only findings and review-time statuses above remain
historical evidence.

### Applied changes

- Findings 1–5, 9–10: repaired default report output resolution using the existing
  acquisition-date helper, removed the unreachable loader, imported missing identity
  aliases, made constant-center R² unavailable, exposed numerical regression rank,
  preserved tagged JSON arrays (including duplicate pairs) through plan hashing and
  serialization, and rejected empty candidate selections explicitly.
- Findings 13–23: reviewed unused intermediates without removing validation calls;
  removed field shadowing; captured GUI inputs before worker launch; applied
  completion metadata only on the Tk thread; rolled back result/configuration and
  controller state on publication failure; waited asynchronously for worker exit
  before destroying Tk; reused the resilient UVVis loader and NIR run-spec builder;
  narrowed inappropriate exception handlers; separated CLI usage errors (2) from
  unexpected runtime failures (1, traceback with `--debug`); replaced the
  machine-specific data-root fallback with the current directory; and passed GUI
  initial tasks explicitly. Incompatible GUI plotting backends are rejected.
- Findings 31–38, 40–41: derived sigma bounds from profile **FWHM** limits, retained
  the exact coupled FWHM eligibility gate, rejected nonfinite fit covariance and
  baseline solves, rejected silent short-ROI baseline substitutions, made
  noise-free reduced chi-square unavailable, scaled polynomial baseline fitting,
  logged assessment-provenance failures, included negative residual features, and
  enabled the asymmetric analytic Jacobian with regression coverage.
- Minimal automation: scoped root pytest discovery, registered execution tiers,
  isolated the Tk availability probe in a subprocess, selected an Agg test default,
  enabled Ruff `F821/F841/F402` without baseline suppressions, repaired invalid
  `noqa` comments, and ignored generated local reports/graphs/tool locks.
  `config/` remains trackable; pytest uses its external temporary directory.

### Verification

- Root `python -m pytest --collect-only -q`: **2,888 collected, zero errors**.
- `uvx ruff@0.14.0 check .`: **passed without warnings**.
- Final affected-file regression run: **874 passed, 8 slow cases deselected,
  161 subtests passed**, in 115.14 seconds. Two pybaselines `ParameterWarning`
  messages remain visible; they were not suppressed.
- All eight deselected slow cases passed in the earlier regression run. The
  overlapping asymmetric reference-fit comparison alone took 467.14 seconds
  and is now explicitly in the slow tier.
- All three failures found during integration were corrected and individually
  rerun: **3 passed**. Corrections preserve polynomial precision after a large
  coordinate translation, keep legacy missing leveling provenance disabled,
  and provide the source path required by the GUI's pre-worker snapshot.
- Removed stale gallery-cardinality and exact optimizer-iteration assertions,
  retaining layout, numerical recovery, selection, and provenance checks. The
  staged-reuse fixture now supplies the plan's required preprocessing provenance.
  These cases are included in the 874-test passing run.
- The broader fast-lane run completed in **617.01 seconds** with **2,341 passed,
  9 failed, 538 deselected, and 312 subtests passed**. Three of those failures
  (one recovery test and two staged-reuse cases) were corrected and passed in
  the final affected-file run. The six failures listed below remain; this is
  **not** an all-green full-suite result and does **not** meet the proposed
  sub-60-second fast-lane target.
- An earlier broad run reached its 1,200-second limit in the full-corpus
  calibration fixture. Full confirmatory corpus generation and the two tests
  sharing that calibration fixture are now explicitly `slow`. They remain
  selectable and were not deleted or marked expected-failure. No completed
  scientific recalibration is claimed.
- Real CLI discovery admitted three synthetic native-grid spectra, produced a
  `discovered` plan with one candidate, and exited 0.
- Real Tk smoke loaded the same three records and completed discovery. Guards on
  all Tk variable getter classes recorded zero off-owner-thread reads. Closing
  during another admission job left no live worker after the window closed.
  The actual window was captured and visually inspected.
- `--gui --matplotlib-backend Agg` exited 2 rather than silently replacing the
  requested backend.
- A second real Tk smoke started directly in potential-response mode, then
  plotted a readable UV/Vis record while displaying the unreadable file's warning.
- Native smoke JSON results and the visually inspected screenshot are retained
  under `reports/deep-review-patch-20260917/`; disposable input data and scripts
  are not part of the patch.

### Additional failures outside the approved review patch

These failures were observed rather than suppressed. Publication/despiking
semantics and the deferred export-lock work were not expanded to make this
broader run green.

| Test file | Cases | Observed failure |
|---|---:|---|
| `test_nir_publication_archive_order.py` | 1 | Frozen and replayed candidate evidence differ. |
| `test_nir_publication_plot_boundaries.py` | 2 | Withheld/OCV records remain in quantity or comparison tables where the tests exclude them. |
| `test_open_source_parity.py` | 1 | Endpoint/nearby-spike candidate indices include bridge points 1 and 2. |
| `test_plot_quality_rendering.py` | 1 | The registry manifest omits the optional joint figure keys expected by the test. |
| `test_plot_quality_rendering.py` | 1 | File promotion runs while the Matplotlib lock is held. |

### Explicitly outside this patch

Performance refactors (6–7), threshold/configuration-policy consolidation
(8, 11–12, 39), architecture/kernel/package migrations (24–30), JobRunner extraction,
CI/pre-commit rollout, line-ending normalization, and deletion of pre-existing
temporary folders were not performed. No scientific threshold, source measurement,
or frozen evidence artifact was edited. Corrected numerical bounds and diagnostics
can change new results; software regression checks are not scientific recalibration
or approval of existing publication evidence. No commit was created.

## Appendix A. Duplication table (architecture lane, spot-checked)

| Shared concern | Copies | Proposed home |
|---|---|---|
| Canonical JSON bytes/text | `types.py:185`, `publication_provenance.py:70`, `general_sers_corpus.py:78`, `general_sers_support.py:30`, `general_sers_validation.py:84`, `stark_publication_run.py:40`, `nir_publication_corpus.py:47`, `assessment_reporting.py:34`, `stark_fit_figures.py:81`, `stark_inference_figures.py:27`, `cpa_band_reporting.py:368`, `potential_response_validation.py:75`, `fitters.py:199` | `_kernel/canonical.py` |
| sha256 of payload (plain) | `stark_hierarchy.py:25`, `stark_interval_validation.py:24`, `stark_measured_diagnostics.py:32`, `stark_spectral_benchmark.py:16`, `stark_trend_diagnostics.py:15`, `nir_publication_diagnostics.py:73`, `nir_publication_corpus_types.py:131`, `potential_response_validation.py:85`, `types.py:197` | `_kernel/digest.py` |
| sha256 with domain separation | `stark_validation_protocol.py:25`, `stark_slope_binding.py:24`, `publication_aggregation.py:24`, `publication_estimands.py:54` | same |
| Hex-sha64 shape validator | `stark_hierarchy.py:29`, `publication_aggregation.py:29`, `publication_estimands.py:21`, `assessment_reporting.py:224` | `_kernel/validate.py` |
| Closed-key object validator | `assessment_reporting.py:160`, `reporting.py:443`, `reporting.py:472`, `scenarios.py:402`, `stark_validation_protocol.py:41` | same |
| Scalar field validators | `stark_validation_protocol.py:30,35`, `publication_estimands.py:16,26`, `publication_aggregation.py:29,34` | same |
| Manifest validate + load | `assessment_reporting.py:191`, `potential_response_reporting.py:1394`, `reporting.py:1198`, `general_sers_validation.py:138`, `general_sers_export.py:297` | `_kernel/manifest.py` |
| Asset record (kind/path/bytes/sha256) | `recording.py:168`, `assessment_reporting.py:157`, `potential_response_reporting.py:1303`, `general_sers_publication.py:775` | same |
| Atomic publish: stage → backup → replace → rollback | `assessment_reporting.py:293`, `plotting.py:1370`, `reporting.py:2013`, `cpa_band_reporting.py:763`, `general_sers_validation.py:1219`, `potential_response_workflow.py:725` | `_kernel/atomic.py` |
| Atomic publish: hardlink from temp dir | `nir_publication_protocol.py:143`, `nir_publication_corpus.py:143`, `nir_publication_export.py:78`, `general_sers_export.py:541`, `cc_mechanism_reporting.py:239` | same |

## Appendix B. Coverage

Read in full by a review lane: `analysis.py`, `config.py`, `candidate_discovery.py`,
`preprocess.py`, `models.py`, `spot_combination.py`, `gui.py` (targeted), `app.py`,
`frames.py`, `state.py`, the root CLI, and `tests/` structure. Read in targeted passes:
`fitters.py`, `pipeline.py`, the five report families. Not reviewed beyond lint and
complexity metrics: `plotting.py`, `explorer_redesign.py` internals, `recording.py`,
`scenarios.py`, the marimo entry point, and the ~50 `nir_publication_*` modules.
