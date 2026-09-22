# SERS A/C W0 Qualification Evidence

## Authority and status

This is a source-qualification receipt for G001, not another implementation plan. The controlling plan is `.gjc/_session-01a0bf0f-22e8-7270-bd37-56fcebd7a3e8/plans/ralplan/01a0bf0f-22e8-7270-bd37-56fcebd7a3e8/pending-approval.md`, SHA-256 `c56f44f4a5e08a2c6db3ad3da9c1eed719a79e9c2fd942bf3981f32788565083`. Its planner received Architect CLEAR/APPROVE and Critic OKAY. The user approved ultragoal at the final gate, whose wording retained read-only W0 first and separate implementation/test/scientific authorization boundaries.

Baseline: `8afb776ab200d2f707ec50081f2ddd442a85b6bd`, branch `main`. Original planning documents and user-owned files are preserved.

- `documentary_status`: QUALIFIED_DOCUMENTARY_SCOPED; the normal staged A, frozen CPA, normal C, supported ordinary readers, and fail-closed extension boundaries are specified below.
- `software_status`: NOT RUN; no product change or test execution.
- `scientific_status`: NOT RUN; no fitting, bootstrap or scientific validation.
- `native_gui_status`: NOT RUN.
- `runtime_status`: NOT RUN; no application, rendering or filesystem-behavior exercise.
- G001 completion requires the documentary checkpoint, not this status line alone. G002/G003 are not implemented or completed.

Source inspections and assertions read are not executed tests. Proposed schemas below are explicitly not existing runtime contracts. Missing planned code is an implementation gap, not a circular prerequisite for completing a design worksheet.

## 1. Bounded source inventory

The durable ultragoal ledger contains the complete 204-path product filename whitelist as a `sers-w0-static-source-inventory/v1` annotation. Its canonical JSON SHA-256 is `0049c278d0192c6b60e6dc4fa2320cf28efa919ade0330da8e87119c5b7adcc7`. The ledger is `.gjc/_session-01a0bf0f-22e8-7270-bd37-56fcebd7a3e8/ultragoal/ledger.jsonl`. This is an inventory digest, not a runtime quality-gate source hash.

The whitelist freezes tracked `.py` files in `sers_core`, `sers_panel`, and `sers_local_gui`, plus these exact surfaces:

- `SERS data analysis local.py`
- `SERS data analysis panel.py`
- `SERS panel.cmd`
- `SERS data analysis local.ipynb`
- `SERS data analysis.ipynb`
- `scripts/compare_report_manifests.py`
- `scripts/run_cc_mechanism.py`

Only notebook source cells were inspected; setup, installation, Drive mounting, data discovery, and outputs were not executed. The UV/Vis notebook body, unnamed validation/benchmark script bodies, raw inputs, data roots, sealed/holdout roots, historical reports/checkpoints/evidence, and `node_modules`/package artifacts are excluded. Product modules mentioning validation are not authorization to inspect their data or run them.

An initial basename filename glob returned more product-script/test filenames than intended. Subsequent content searches used explicit product directories and named files. No raw input/evidence/holdout root was explicitly opened by these source-inspection tools. Inventory inclusion does not mean every file body was read. Limited search results do not prove dynamic caller absence.

Primary bounded expressions: `SessionWorkflow`, `CPANumericalCache`, `CPACheckpointStore`, `read_cpa_checkpoint`, `export_and_record_nir`, `load_report_manifest`, `export_result`, `export_potential_response`, `export_cpa_batch`, `record_content_digests`, `instrument_ceiling`, and preprocessing/hash builders. Definition and test-node searches were restricted to named product modules and Python test source. No test collection occurred.

A parent graph query was already performed during the plan work; it was truncated and was not treated as complete caller evidence. Role agents used scoped source inspection where graph execution was unavailable. No graph-absence assertion is made.

## 2. W0-L: actual entrypoint and reader boundaries

| Surface | Located chain and contract | Qualification consequence |
|---|---|---|
| Panel launcher | `SERS data analysis panel.py:31-53`: `main(argv=None)`, default port 5006, loopback only, `--port`, `--no-show`, `pn.config.nthreads=0`, `pn.serve(build_app, ...)`. `SERS panel.cmd` uses `.venv-panel/Scripts/python.exe` and forwards arguments. | Preserve direct launcher; no `panel serve` on the space-named script and no dependency installation in qualification. |
| Panel A save | `sers_panel/sections/results.py:65-67` calls `SessionWorkflow.export_result`; `session_workflow.py:1641-1656` calls ordinary `write_report_manifest` and retains a path. | Existing ordinary save is not a new reviewed-reference authority boundary. |
| Panel CPA | `sers_panel/sections/source.py:307-359` uses existing freeze/run/export actions; `session_workflow.py:1371-1398` verifies sources before frozen export. | Preserve independent CPA and its frozen identities; do not impose A-only final-region prerequisites. |
| Panel C | `sers_panel/sections/potential.py:390-393` calls `export_potential_response`; workflow checks current review/source/ancillary bindings. | Reuse current C pre-run authority; post-run review cannot substitute for it. |
| Panel B | `sers_panel/sections/summary.py:89-132`: submitted build calls `summarize_spots` with selected SPOT IDs; archive calls `spot_summary_zip` through a `FileDownload` callback. It is not `export_result`. Raw is default; baseline requires an existing draft; endpoint targets are display-only. Record changes clear the built summary. | Do not route B through A/C reviewed scientific export. Its PNG/PDF/SVG/CSV archive is a separate display-summary surface. |
| Root CLI | `SERS data analysis local.py:1199-1388,2375-2627`: parser, `run_from_args(args, *, run_plots=True, progress_callback=None, cancel_check=None)`, `main(argv=None)`. Empty argv opens GUI. Default task is staged; modality aliases include NIR/SERS and UV/Vis. | Not a universal SessionWorkflow caller. Preserve current dispatch and side-effect preflights. |
| CLI report | `_complete_staged_outcome` at `local.py:2033-2110` chooses voltage-independent report, resolved `write_report_manifest`, or no-eligible assessment report. Potential and publication tasks dispatch separately. | Root CLI ordinary reports do not call `export_and_record_nir` in the inspected source. Publication diagnose/freeze/prepare-validation are not ordinary save. |
| Tk | `sers_local_gui/app.py:5884-5906,6019-6039`: `save_export` starts an app-owned worker; `export_result(output_dir, *, result, source)` uses independent writer or `export_and_record_nir`. | Preserve app worker/generation semantics and recording outcomes, rather than introducing SessionWorkflow underneath Tk. |
| Local notebook | Source cell 2 builds staged controller callbacks through `load_spectral_data` and `run_analysis_on_records`; cells 3/5/6/7 call `build_explorer_gui`; cell 8 is an opt-in staged example. | Static cell characterization only. Setup cell 1 installs requirements and searches data when run; it was not run. |
| Unified notebook | Source cell 3 has the same pipeline/controller callbacks; cells 4/6/7/8 build explorer UI; cell 9 is opt-in staged API. Setup cell 2 can mount Drive and install packages. | Preserve existing notebook surface without authorizing its setup/data/cloud actions. |
| Explorer export | `sers_core/explorer_redesign.py:3160-3195` uses independent report or `NIRExportRequest` and `export_and_record_nir`. | Recording is not globally Tk-only: the earlier five-file lane's Tk-only finding was bounded to its file set. |
| Package facade | `sers_core/__init__.py:1-61` uses eager and explicit lazy exports; it does not re-export recording APIs. | Direct recording imports remain module-level APIs. |
| Manifest comparison | `scripts/compare_report_manifests.py:35-42,86-133` excludes generated time/assets/plot manifest and incidental runtime/timing diagnostics, reports plan digests separately, and excludes plan content-hash leaves from numerical comparison. | This helper alone cannot prove all identity preservation; T01 needs separate expected identity assertions. |

CLI defaults inspected include normalization `none`, speed `balanced`, four I/O workers, despike/endpoint leveling enabled, endpoint fraction 0.02, plot scope `none`, optional output paths, and potential bootstrap count zero. These are characterization facts, not replacements for A assessment 2/1200, default three rounds, gated six rounds, direct-final 6/6000, or C 3/1200/five-noise-iteration limits. Actual effective settings and overrides remain authoritative.

### Readers and direct recording

| API | Supported schema/behavior | Required separation |
|---|---|---|
| `reporting.load_report_manifest` (`1486-1521`) | Schema-less v1 becomes immutable, non-publishable `LegacyReportManifestView`; current v2 validates; unknown versions reject. | New reviewed wrapper must not redefine this reader or migrate historical IDs. |
| `scenarios.archived_analysis_plan_from_dict` (`1026-1030`) | Restores/authenticates old plan with its original hash; explicitly not a resume reader. | Use for archived evidence. |
| `scenarios.analysis_plan_from_dict` (`1033-1040`) | May reset outdated assessment policy before validation. | Do not use as an interchangeable archived-result reader. |
| `recording.load_recording_content/load_recording_bundle/load_analysis_record` | Exact current v2 and explicit immutable/non-publishable v1 views; future versions reject (`recording.py:705-820,1067-1125`). | No migration, fallback writer, or historical republication authority. |
| `export_and_record_nir(request, recording_context=None)` | Request fields: base directory, completed result, optional output directory/root, save scope=`selected`, group=`all`, generated time, cancellation. Writes ordinary report then optionally publishes a vault record (`1677-1734`). Outcomes are `recorded`, `not_configured`, or `failed`; report-writer errors propagate and later recording failure preserves the report. | No current-review receipt parameter exists. Do not infer reviewed approval from this direct API. Vault side effects are not appropriate for a reviewed private child writer. |
| `load_potential_response_report` | Existing `sers-potential-response/v1` only; accepted root/index/manifest/payload paths all route to the same report root. Reads validated report assets, not original source files (`potential_response_reporting.py:1530-1581,1712-1735`). | Keep portable viewing source-free; reflective constructor handling is not additional schema support. |
| `read_cpa_checkpoint(root, checkpoint_id)` | Explicit six-digit/SHA ID; reads marker, selected manifest, run header and selected unit evidence; checks hashes/schema/ledger/units (`_cpa_checkpoint_reader.py:118-177`). | No source reparse/refit or automatic alternative selection. |

Checkpoint `validate_contents` enumerates collection structure and selected unit directories but does not open unselected artifact bytes (`_cpa_checkpoint_io.py:143-194`). Source-free means no raw-source bytes, not no checkpoint-asset or directory reads. Existing checkpoint storage is append-only collection publication; do not conflate its established protocol with the new immutable reviewed-directory publication protocol.

## 3. W0-I: A producer and field ownership

### Confirmed native-versus-raw distinction

`io.read_asc_text` decodes text (`260-271`), `load_spectral_record` parses it (`460-502`), and admission retains paths/records/reasons (`57-107,573-660`). No original byte-buffer SHA was found in that standard A admission path.

`candidate_discovery.record_content_digests` (`348-382`) hashes a `spectral-record-content/v1` projection: path, datetime, voltage, suffix, SPOT fields, five metadata keys, and contiguous little-endian float64 x/y bytes encoded as hex. It sorts by filepath. `RecordContentDigest` itself contains only record ID and SHA (`types.py:390-405`). Capture is discovery-time; staged pipeline replaces it with digests of its original parsed records after discovery (`pipeline.py:1979-1985`). This is parsed-native identity, not original-file-byte identity.

The five metadata keys are `instrument_ceiling`, `is_voltage_applied`, `metal_group_path`, `sam_compound`, and `voltage_label`. `reference_electrode`, confirmation/source flags, encoding and parse audit are not covered merely because this digest exists.

`reporting._source_content_evidence` (`1733-1746`) reads current file bytes during save. It cannot retroactively prove which bytes were analyzed. `_runtime_provenance` reads the current `analysis.py`, `fitters.py`, `pipeline.py`, and `reporting.py` at save (`1754-1778`); these are code-provenance reads, not stored numerical-producer revision.

### Proposed producer binding, not implemented

Own raw-byte binding at `io.load_spectral_record/load_spectral_data`, from the exact buffer decoded and parsed, before discovery. The proposed `sers-a-admission-binding/v1` has ordered loaded record IDs, skipped record IDs/reasons, and per-record `{record_id, raw_bytes_sha256, raw_byte_length, native_content_schema, native_content_sha256, metadata_projection}`. Preserve original, working, and pre-combination source correspondence. A direct record caller without equivalent producer proof remains supported ordinarily but cannot acquire new reviewed-publication authority from a save-time hash.

| A material | Reviewed result | Reviewed evidence or receipt | Existing owner |
|---|---|---|---|
| Admitted native/raw/acquisition/calibration context | Include the closed scientific input context and producer seals. | Full admission/exclusion and metadata provenance retained. | `io`, `candidate_discovery`, `pipeline`, `SpectralRecord`. |
| Effective preprocessing/profile/fitting settings | Include closed values and meaningful order. | Full retained execution provenance belongs to evidence. | Builders below. |
| Ordered final regions/choices, fit values/scores/status/uncertainty | Include. | Complete alternatives and failed/unselected outcomes also retained. | `pipeline._run_staged_final_fits`, `FitResult`, `RegionAnalysisResult`. |
| Final native arrays/covariance/masks | Bind dtype, shape, native order and values; no display interpolation. | Complete supporting matrix/covariance provenance retained. | `types.py:517-774,1203-1405`; report fit projection `1541-1585`. |
| Decision actor/time/origin and full assessment/start history | Exclude when only audit changes and science is unchanged. | Include with producer/schema ownership. | `FinalRegionDecision`, assessments and future retained W3 audit. |
| Original full plan identity and archived snapshot | Do not blindly use as the scientific projection hash. | Preserve verbatim in evidence and historical links. | `scenarios` archived reader and `config.analysis_plan_content_sha256`. |
| Current source verification, output destination, figure specification and inventory | Not numerical result identity. | Save receipt binds these and both refs. | Existing workflow/export boundary. |
| UI revision, `last_export`, figure/DPI/style, save timestamp | Exclude. | Figure/save fields are receipt-owned; unreviewed operational timing is separately classified. | Session/render/publication. |

**Plan-hash correction:** `config._semantic_value(..., omit_plan_hash=True)` excludes `content_sha256`, `decided_at`, and certain null chi-square fields, but still carries other decision/assessment fields (`config.py:52-91,505-516`). Including the entire old plan hash in `result_ref` can therefore make audit-only changes alter result identity. Preserve that old hash in evidence; derive result identity from the closed scientific projection. Do not rewrite the old hash or silently omit its historical evidence.

### Effective preprocessing producer map

`pipeline._staged_preprocessing_provenance` (`175-193`) owns:

- `profile_id`, `profile_sha256`, `profile_source_kind`, `profile_base_id`.
- The full-range schema/normalization/despike/endpoint/order projection.
- `fitting`: `assessment_fit_attempts`, `assessment_fit_maxfev`, `assessment_fit_tolerance`, `fit_attempts`, `fit_maxfev`, `random_seed`, `likelihood`.

`preprocess.full_range_preprocessing_provenance` (`617-638`) owns:

- `schema = nir-full-range-preprocessing/v2`, `normalization`.
- `despike`: `algorithm`, `enabled`, `threshold`, `max_passes`, `max_width_cm1`.
- `endpoint_leveling`: `enabled`, `fraction`, `algorithm`, `anchor=full_range_midpoint`, `intensity_units=native`.
- Ordered `processing_order`.

The ordinary plan reader accepts a general `preprocessing_provenance` mapping. It is not a closed reviewed schema. The additional supported overlays are classified in section 9; an unrecognized direct-caller overlay cannot enter a new reviewed envelope without schema adjudication.

`instrument_ceiling` is not assigned by standard `io.parse_metadata`; the bounded listed caller search found consumers, not an upstream standard writer. `candidate_discovery._instrument_ceiling` rejects bool/non-numeric/nonfinite/nonpositive values with a warning (`436-446`). For reviewed input, specify absent/available/invalid with source attribution; never invent calibration or infer a ceiling. Remaining external caller-provided metadata authority is explicitly limited.

### Canonical encoding decision

Reuse `types.canonical_json_bytes`: UTF-8, sorted object keys, compact separators, `allow_nan=False`. Closed projection validates types before hashing. Counts/indices are integers, never bool; booleans are booleans; continuous numbers are finite declared floats. Preserve producer signed zero rather than introduce a global normalizer. Preserve meaningful record/region/choice/matrix/covariance order. Arrays require explicit dtype/shape/order and a field-domain-bound digest; unavailable values need declared null-plus-reason semantics. Do not use ordinary permissive `_plain_json` stringification/null conversion as the reviewed validator.

The initial suggestion to encode every scalar with `float.hex()` is not adopted. Existing domain-specific hex/native digests remain unchanged. The normal-route registry and explicit extension rejection rules below define the documentary contract; unknown fields must be adjudicated rather than silently omitted.

## 4. W3 audit semantics discovered during qualification

Current A full start evidence is transient/partial: fitter diagnostics carry round histories, and pipeline conditionally copies a subset into iterative-refit provenance (`fitters.py:2108-2173,3291-3325`; `pipeline.py:769-830`). New retained audit remains W3 work, not an existing feature and not a reason to require implementation before documenting its schema.

`standardized_residual_diagnostics` receives neither native indices nor a record ID (`fitters.py:1314-1366`). Its lag-1 correlates neighboring positions in the retained standardized vector. Global assessment calls it separately for each matrix row (`3980-4025`), so it does not cross records but can bridge masked/native gaps. `cpa_band.BandModelFit.residual_lag1` reuses this diagnostic (`cpa_band.py:11,383`).

Do not relabel that value as native-adjacent or whitened. A proposed W3 diagnostic row owns scope `{record_id, region_id, matrix_id|null, choice_id}`, residual kind, retained-point count, pair count/basis, value/availability/reason, summary diagnostics and flags. Existing values can be honestly labeled `consecutive_retained_fit_vector/v1`. A new `same_record_consecutive_native_index/v1` statistic requires retained source-index mapping and separately authorized production-time work; it must not be fabricated during save or silently alter existing science.

## 5. C producer, uncertainty and reference split

`run_potential_response` constructs the v1 payload and enriches observables before immutable serialization (`potential_response.py:1869-1993`). Normal producer status sets are:

- Root: `complete|partial|fit_failed`; execution: `completed|failed`; currentness `current`; interpretation `conditional`; calibration `observed_profile_uncalibrated`.
- Group: `complete|partial|failed`.
- Model: `converged|qualified|failed|not_attempted`, selected model IDs from settings (`R,S,RS,R_W,RS_W,E3`).

Current manifest/settings schemas are closed; generic `PotentialResponseResult` and report payload validation are not a complete unknown-field-rejecting source schema. A new reviewed validator must distinguish normal producer output from arbitrary manually constructed payloads, without changing the ordinary v1 reader.

| Material | Result projection | Evidence projection |
|---|---|---|
| Input/settings/scientific revision | Existing input/settings seals, closed settings and declared scientific code bindings. | Complete audit/input audit, ancillary provenance and full code map. |
| Groups/identity/order | Group ID, selected models in settings order, admitted record/voltage order, reference state, normalized physical/source context and statuses. | Exclusions, failures and complete metadata evidence. |
| Model science | Parameters/vector/map, fitted scientific quantities, covariance and scientific availability, final noise, WRSS/penalty/objective/logdet/likelihood/AICc/BIC. | Starts, continuations, near-best/final candidates, noise history and work/message detail. |
| Stored derivatives | Typed existing values/status/reason/method/scope/uncertainty; no new estimator. | Full producer payload and supporting diagnostic history. |
| Whole immutable producer payload SHA | **Exclude**: its audit fields can change without changing science. | Include. |
| Rendered plots, report asset inventory, save time and destination | Exclude. | **Receipt/figure-owned, not immutable evidence_ref.** |

The last row corrects a role suggestion that put rendered assets and save timing into evidence identity. That would violate figure/path/DPI-only preservation and create a render-time dependency. Canonical producer-payload bytes can be evidence-bound before rendering; renderer-dependent report/figure bytes belong to the save inventory/receipt.

C already uses the common final noise and logdet-inclusive score path (`potential_response.py:1343-1534,1608-1718`). Preserve it. Noise histories are not interchangeable ranking states. No UI RSS-only score recomputation is authorized.

### Physical versus source SPOT correction

A proposed finding that literal `unavailable` is pooled as a physical SPOT was withdrawn after tracing the producer. `_known` maps blank/none/unknown/other/unavailable to `unknown` (`potential_response_inputs.py:105-111`); `_snapshot` omits unavailable physical ID and supplies path-derived `source_spot_id` (`270-294`). Normal `spot_summaries` prefers physical ID then source ID (`potential_response_observables.py:1905-1931`).

Do not change aggregation from a hypothetical manually injected payload. Such payloads require reviewed-schema rejection/qualification. A path-derived source SPOT is not proof of physical identity or independence. The derivative `spot_id` must represent declared physical identity or null with a reason; source identity remains a separate field. Existing descriptive source-SPOT summaries may retain their explicit replication caveat; do not relabel them as independent physical replicates.

### Uncertainty and true-zero semantics

Keep node-local methods/scopes/status/reasons. There is no payload-wide scientific uncertainty-kind/level enum to reuse blindly. Existing t-interval fields and confidence levels, when present, are source evidence; do not invent an interval from SE/SD or multiply by 1.96 without an existing declared contract. New derivative columns must map each source quantity to method, kind, scope, actual level, optional scale factor, value/endpoints, status/reason and identity.

Finite zero is not missing. A zero finite-window integral can coexist with an unavailable centroid. Positive fitted area is not detection: normal solver records have no detection member; observables default positive areas to `unassessed`, and ratios require separate detection/separation evidence (`potential_response.py:640-697`; `potential_response_observables.py:581-685,803-860`). Existing `approved_band=False` descriptive SPOT summaries do not authorize a new REML/CI/calibration claim.

Section 9 closes the normal-route derivative registry and distinguishes stored bootstrap statistics from a calibrated confidence interval. Generic copying of an arbitrary `observables`/`diagnostics` mapping is not a substitute for that registry.

## 6. CPA identities, cache and checkpoint authority

`FrozenExport.result_sha256` hashes canonical `_results_projection`, not `plan_id` (`frozen_export.py:187-207,268-279`). The projection follows plan record/band order and contains `{target_id, band, band_status, band_reason, payload}`. Payload includes native/model curves, scores, flags, model evidence, review state, metadata and provenance. The frozen manifest is `sers-p0-frozen-export/v1`; it separately binds source manifest, settings, run spec, staged plan, approvals, exclusions, ledger/results/log/report/marker asset hashes (`282-318`). Preserve these meanings. A reviewed wrapper must reference the existing CPA result SHA with its schema/domain, not replace it with an A/C projection or `plan_id`.

`FrozenBatchPlan.verify_sources_current` reads every declared record source and compares its original frozen SHA (`batch_plan.py:269-280`). It is required source integrity, not parser/refit authority.

`cpa_statistics_plan_settings` adds acquisition bindings without reading source paths and preserves admission provenance (`_cpa_statistics_bindings.py:76-92,143-171`). Its documented use is initial freeze -> derive settings -> final freeze; stable target path identities do not make the intermediate plan publishable. Unknown admission counts remain null with explicit reasons. Production qualification still requires connecting this existing helper at the correct final freeze boundary, not inventing another manager.

`CPANumericalCache` (`cpa_batch_cache.py:45-131`) owns exact CC slots plus one complete ordered CN slot, a lock and epoch. `remember` rejects unusable evidence and retired epochs; prune/clear increment the epoch. Do not add a second cache or interpret a stale-approved source as permission to refit.

`CPACheckpointStore.create` requires a fresh collection and writes its established marker/header/units/checkpoints format. Its existing incremental semantics are separate from whole reviewed-package publication. Selected view is source-free; current authorized reuse is a distinct operation with new execution attribution, never inherited historical permission.

## 7. G-P composition and byte authority

### Qualified static composition

C child reports have relative POSIX asset paths and a complete validated inventory. A fresh absent `outer_stage/c_report` can be populated by the existing C writer, which privately stages and publishes that child; the outer wrapper then inventories it and performs one final no-replace directory commit. This is static feasibility, not a runtime filesystem or cancellation PASS.

Ordinary A `write_report_manifest` (`reporting.py:2119-2320`) can likewise stage an ordinary child report at a fresh private child path, but it reads result record paths and current code-provenance files. Its ordinary overwrite/backup/rollback contract remains distinct. New reviewed composition must restrict assets to approved private sources and must not pass an arbitrary callable `provenance_graph` capable of doing unapproved work.

Replacement helpers can be used for fresh files in exclusively owned private staging. They cannot perform final reviewed publication. Do not categorically reject the existing publication figure helper merely because its ordinary promotion uses replacement; enforce ownership and the outer final no-replace boundary instead.

### Commit and cancellation

C `_atomic_rename_noreplace` uses Windows `os.rename`, Linux `renameat2(...,1)`, macOS `renamex_np(...,4)` and fails unsupported operations (`potential_response_reporting.py:1252-1339`). Actual OS/filesystem behavior remains NOT RUN.

CPA `write_frozen_export` checks destination existence and later calls `os.replace(stage, destination)` (`frozen_export.py:321-346`). The commit-time race remains a confirmed source seam, not an experimentally reproduced failure. T16 must rendezvous at that actual commit and preserve concurrently appearing prior bytes; a preflight-only mock is insufficient.

C reporting accepts Boolean cancellation while workflow cancellation can rely on raising callbacks. A future wrapper must normalize its callback and distinguish precommit cleanup from postcommit receipt retention. Never clean user inputs/prior outputs or reattach an old fit snapshot after a late cancellation.

### Per-path permitted reads

| Route | Permitted reads | Forbidden implicit work |
|---|---|---|
| Current reviewed A | Qualified producer-bound raw dependencies; explicitly enumerated existing code-provenance resources; approved assets/fonts. | Discovery, source reparse/refit, save-time creation of missing analyzed-byte proof. |
| Current reviewed C | Stored result plus reviewed raw/ancillary currentness set, approved assets/fonts. | New fitting/bootstrap/validation or replacement of missing review bindings. |
| Current CPA save/reuse | Exact frozen-plan source set and current approved settings/identity dependencies. | Automatic recovery or recomputation under stale approval. |
| Portable C/A historical reader | Report manifest/payload/listed assets and required schema/hash checks. | Original raw source requirements or current reuse authority. |
| Selected checkpoint view | Explicit selected checkpoint assets plus structural directory checks. | Raw-source reads, parsers/refit or selection of another checkpoint. |

`SessionWorkflow.poll` checks retained C source/ancillary evidence even when attaching staged work (`1762-1794`). A source-free checkpoint view must avoid that incidental route; weakening the existing currentness guard globally is not an acceptable fix.

A combined/synthetic A result may carry non-file record identifiers. The ordinary writer is not reusable unchanged under a strict reviewed byte allowlist. Section 9 specifies the minimal private-child source-evidence seam and zero-virtual-path-read rule. This is planned implementation, not permission to probe arbitrary files.

## 8. Exact test anchors: located/read, never executed

All rows are NOT RUN. A located function name is weaker evidence than reading its assertions, and neither is runtime PASS.

| Contract | Existing exact node/anchor | Evidence state and remaining extension |
|---|---|---|
| Legacy ordinary report | `tests/test_reporting.py::StagedReportingV2Tests::test_schema_less_v1_is_byte_immutable_read_only_legacy` | Assertions read: immutable/non-publishable view and byte preservation. |
| Ordinary output layout | `tests/test_reporting.py::StagedReportingV2Tests::test_explicit_v2_png_writer_uses_generic_region_component_assets` | Assertions read: schema and managed asset kinds/names. |
| Direct recording v2 | `tests/test_recording.py::RecordingTests::test_v2_constants_writer_readers_and_validators_round_trip_semantics` | Role assertions read. |
| Recording legacy | `tests/test_recording.py::RecordingTests::test_static_v1_artifacts_are_read_only_byte_immutable_and_not_republishable` | Role assertions read. |
| Recording cancellation | `tests/test_recording.py::RecordingTests::test_cancelled_v2_publication_leaves_no_partial_bundle` | Role assertions read; not a complete direct `export_and_record_nir` status characterization. |
| CLI preflight | `tests/test_local_cli_decisions.py::test_decision_modes_fail_before_side_effects`; `::test_ineligible_and_unauthenticated_decisions_fail_before_load`; `::test_public_output_collision_prevents_all_companion_writes` | Located. |
| CLI C isolation | `tests/test_potential_response_entries.py::test_potential_task_is_opt_in_and_dispatches_before_staged`; `::test_potential_task_rejects_staged_plan_controls_before_source_io`; `::test_potential_task_rejects_uvvis_modality_without_touching_loader` | Located. |
| Notebook thin cells | `tests/test_notebook_review_fixes.py::test_notebook_discovery_routes_through_pipeline_preparation`; `::test_notebooks_call_public_peak_first_global_entrypoints_without_embedded_fit_logic` | Located; notebook cells independently read, never executed. |
| Panel B | `tests/test_panel_workspaces.py::test_building_the_mean_never_fits_and_offers_the_archive`; `::test_a_single_spot_reports_sd_as_unavailable`; `::test_unchecking_a_spot_excludes_it_by_identity` | Assertions read. First test observes no result/candidates and ZIP bytes; its name is not a comprehensive engine-call spy. |
| CPA no-fit save | `tests/test_p0_frozen_export.py::test_no_recomputation_during_assembly_and_write` | Assertions read: patches CPA `_fit_model` and `scipy.optimize.least_squares`; does not prove every parser/scientific seam in all entrypoints. |
| CPA identity | `tests/test_p0_frozen_export.py::test_three_hashes_pairwise_distinct`; `::test_result_sha256_changes_with_different_band_results` | Located. |
| Cache dependencies | `tests/test_p1_cache_identity.py::test_stale_source_native_metadata_and_ancillary_refuse`; `::test_cn_order_membership_and_decision_invalidate`; `::test_invalid_and_unauthorized_inputs_never_open` | Located. |
| Cache presentation | `tests/test_p1_cache_execution.py::test_presentation_and_cross_band_independence` | Previously read assertion; not A/C new reference coverage. |
| Epoch retirement | `tests/test_p1_cache_concurrency.py::test_stale_worker_cannot_repopulate_after_clear`; `::test_stale_worker_cannot_repopulate_after_cohort_prune` | Located. |
| Source-free checkpoint | `tests/test_p1_checkpoint_integrity.py::test_reader_never_opens_sources_or_refits` | Assertions read: raw read guard plus CPA/pipeline/workflow numerical spies. Extend to mixed-session UI/poll attachment. |
| Checkpoint exact schema | `tests/test_p1_checkpoint_integrity.py::test_noncanonical_nonfinite_duplicate_and_unknown_json`; `tests/test_p1_checkpoint.py::test_header_closed_finite_and_exact_specs` | Located. |
| Worker publication | `tests/test_session_workflow.py::test_background_snapshot_publishes_only_from_poll`; `::test_cancelled_result_pending_before_poll_is_not_published` | Located. |
| C commit marker | `tests/test_potential_response_entries.py::test_potential_export_commit_survives_late_cancellation` | Located. |
| C report preservation | `tests/test_potential_response_reporting.py::test_export_reload_preserves_native_payload_and_assets`; `::test_existing_output_is_never_overwritten` | Located. Commit-race and new wrapper tests remain separate. |
| Ordinary A promotion | `tests/test_report_promotion_retry.py::test_new_output_during_retry_is_preserved_with_recoverable_prior`; `::test_promotion_retry_honors_cancellation_and_restores_prior` | Located; ordinary rollback contract, not new no-replace proof. |

A bounded `tests/*.py` search found direct recording names only as imports in `test_recording.py` and a forbidden-global-export monkeypatch in `test_voltage_independent_ui.py`. No direct invocation test for the three `export_and_record_nir` outcomes was found. Add focused characterization only when that boundary is actually changed, preserving existing outcomes. Do not describe this bounded search as proof about every dynamically generated test.

T20 requires new assertions in the affected existing suites for closed result/evidence schemas, scientific versus audit versus figure mutation, producer byte binding, unknown fields/nonfinite/bool/order/signed-zero behavior and retired generations. These nodes do not exist merely because this receipt names their future obligations. No `pytest --collect-only` or fixture execution has occurred.

## 9. Documentary closure and explicit extension boundaries

### 9.1 A overlay registry (U-A1)

The additional bounded pass inspected `pipeline.py`, `spot_combination.py`, `config.py`, `reporting.py`, and `preprocess.py`. These rows classify the existing normal staged route; arbitrary external producer objects are not silently accepted.

| Overlay | Exact producer-owned fields/variants | Reference ownership |
|---|---|---|
| Effective profile | Typed profile and profile content hash; ID/source-kind/base-ID labels. | Effective values/content binding in result; naming/source audit in evidence. Do not change the existing profile hash. |
| Despike execution | Algorithm/settings; aggregate candidate indices/apex/difference/MAD/edge scores/counts/width/criterion; index space; corrected/rejected indices and coordinates; reasons; before/after values; input/output hashes (`preprocess.py:219-233,498-570`). | Settings and working-array identity in result; actual repair/candidate history in evidence. |
| Endpoint execution | Schema/enabled/status/fraction/algorithm; source range/count; support indices/count/ranges; input/output levels; endpoint intensities; anchor/slope/transform/units/rescaling/order/hashes (`preprocess.py:680-750`). | Base settings and working arrays in result; realized support/transform audit in evidence. |
| Normalization | Staged none-native, full-range minmax, or full-range background-match outcome; raw range, peak intervals and match-method audit (`pipeline.py:229-284`; `preprocess.py:1601-1614,1794-1917`). | Effective method and working-grid/value identity in result; execution ranges/intervals in evidence. A separately cropped direct-helper outcome is not silently treated as the staged full-range route. |
| `spot_combination` | `SpotCombinationSpec` has schema/mode/sorted SPOT IDs/source SHA (`spot_combination.py:24-63,182-185`). Per-condition metadata has schema/mode/basis/member IDs/member attestations/condition/contributor count/grid rule/overlap/grid and output SHA (`138-178`). | Scientific mode/contributor bindings/condition/grid/output in result. Existing aggregate source SHA, original member paths/full metadata hashes and complete provenance in evidence. |
| `discovery_execution` | Schema/signal policy/normalization/order/detection settings; per-record input stage, preprocessing audit, baseline context/search/diagnostics, noise estimator/formula/floors/thresholds and smoothing request/applied/irregular-grid (`pipeline.py:441-570,1989-2001`). | Effective settings already included once in result; full execution and diagnostic nodes in evidence. |
| `iterative_refit` | Schema/policy; per-region bounds/candidate IDs/requested rounds; originating assessment SHA/rejections; outcomes/alternatives/matrix round histories (`config.py:1060-1199`; `pipeline.py:769-830`). | Effective approved round policy and final outcome in result; request/attempt/history in evidence. Preserve default-three/exact-scope-six behavior. |
| `baseline_review` | Existing migration record `{from, to, profile_sha256}` (`config.py:1509-1553`). | Effective replacement profile in result; migration narrative in evidence. No new migration feature. |
| Legacy request overlays | `legacy_requested_region` ROI mode/bounds and `legacy_requested_choice` count/family (`pipeline.py:1500-1669,2158-2168`). | Realized region/choice in result; original request and archived identity in evidence. |
| Diagnostics | Assessment-policy schema/strategy/round bound/record IDs/counts/alternatives/settings/work; discovery plot evidence; final optimizer/reuse/counts (`pipeline.py:1219-1268,1382-1494`). | No arbitrary result diagnostics map. Scientific fields have one owner; diagnostic history is evidence; unreviewed performance timing is operational. |

Schema/revision bindings follow their declared producer policy; a bound numerical-code revision may legitimately change result identity even with equal values. Do not infer that every schema label is scientifically irrelevant.

### 9.2 Record lineage and private child policy (U-A2/U-P1)

`pipeline.run_analysis_on_records` retains original caller records before combination and attaches them as `source_records` when combination is active (`1689-1746`). `spot_combination.combine_spot_records` constructs an in-memory `__combined_<digest>.asc` identifier (`167-179`), not an on-disk file. Its member hash collection can read contributor files at combination time (`138-146`); that is not the future exact-buffer admission proof.

1. **Direct admitted record:** raw and working records have matched filepath order (`pipeline.py:286-365`). The future admission binding captures raw bytes and parsed-native identity at the producer. Current reviewed save may read only that declared original path to compare its seal.
2. **Combined virtual record:** result raw/working records are derived virtual spectra; `source_records` are original contributors. Validate declared contributor links and virtual grid/output identity. Never call `exists`, `is_file`, `open`, or `read_bytes` on the virtual identifier.
3. **Other unbound direct/synthetic record:** retain ordinary API behavior, but reject new reviewed publication until it supplies an explicitly qualified producer binding or derived-record schema. Do not probe a path or trust an arbitrary metadata SHA as a substitute.

The minimal reporting seam is a **private reviewed-child** projection consuming an immutable, prevalidated `source_evidence_by_record_id` table at `reporting.py:2168-2180`. It is not a generic callback or a second result store. The reviewed workflow owns currentness reads; the child serializes supplied direct/derived evidence with zero source-file reads. Ordinary public writer behavior stays separate. Code-provenance resources and asset inputs remain explicitly allowlisted.

The outer reviewed wrapper owns its separate schema/version, child relative path and child schema, both immutable refs, figure specification, current authority and complete asset inventory. A child reader validates its original schema; the wrapper reader validates the wrapper and child links without raw-source access. Unknown wrapper versions/keys, unsafe paths, unlisted/mismatched assets and missing authority reject. Asset inventory excludes recursive self-hashing; the manifest/receipt identity is computed over its declared non-self fields. Figure assets cannot enter the pre-render result/evidence hash.

### 9.3 Normal C nested derivative registry (U-C1)

Keys below are source fields, not a claim the current generic payload validator already enforces the proposed closed schema. Model/role/ratio identifiers must belong to ordered settings domains; they are not unconstrained dictionary keys.

| Node | Producer fields/branch variants | Classification |
|---|---|---|
| Model observables root | `status, quantity_scope, model_id, records, components, trajectories, ratios, registration, counterfactuals, timestamp_diagnostics, reference_covariance_status` (`observables.py:1541-1598`). | Typed container, never an opaque copied map. |
| Record/component | Record identity/voltage/time/status/components/envelopes/range/native count/input observations/mechanism scope; shape failure is unavailable+reason+empty components. Component fields include role/candidate, location/center/areas/fit area, area/detection/separation status, FWHM/apex, finite/continuous envelopes, eta/asymmetry (`581-685`). | Scientific values/status in result; raw curves/support audit in evidence. Preserve unassessed detection and true zero. |
| Finite window | Status/integral/centroid/window/integration/count/additional-observation flag, or unavailable+reason (`201-315,513-545`). | Stored scalar quantity and method in result; support details in evidence. Nonpositive integral does not fabricate centroid. |
| Continuous envelope | Status/apex/value/half-height/FWHM/FWHM status/definition/local maxima/count/evaluation points/interpolation/extrapolation/additional observations. | Scalars/status in result; extrema/support arrays in evidence. Qualified boundary and near-equal-maxima states stay qualified. |
| Trajectories | Reference voltage/record/measured flag, U0, voltage/relative axes, center modes, fitted/free/imposed predictions, slopes/deltas/relative area-width, reference uncertainty/separation (`707-801`). | Typed ordered scientific series. Imposed linear predictions are not evidence of linearity; absent reference values remain null. |
| Ratios | Numerator/denominator/series/epsilon; row record ID/voltage/value/log ratio/status/log status (`803-881`). | Available only for detected-positive-separated source evidence; no epsilon or positive-area detection invention. |
| Registration | Unavailable+reason+empty series, or reference identity/voltage/selection/measured flag/series/curve definition/sign/covariance status. Rows retain reference/available/qualified-boundary/multiple-minima/unavailable (`334-442,1127-1189`). | Scalar shifts/status in result; support/minima in evidence. Reference zero is real; unavailable shift is null. |
| Counterfactuals | Reference/features/records/convention/sign/normalized envelope/reference integral/normalization/causal label; features exactly center/relative-proportion/width; quantities apex/centroid/registration shift; Shapley values/base/full/sum/conservation/permutations or unavailable+reason (`1192-1410`). | Stored descriptive scalar decomposition in result; coalition/recomposition/curve detail in evidence. No causal claim. |
| Timestamp diagnostics | Status/reason/timestamp source/no-order-substitution; timestamp count/U-time correlation/design/condition/regressions/loss distinctions; U-only/t-only/U-plus-t fits and optional ridge diagnostic (`1412-1540`). | Diagnostic evidence, not an inferred causal estimand. Never derive timestamps from record order. |
| Root diagnostics | Scope/voltage scope/ratio policy/duplicate groups/SPOT summaries/reference covariance/causal status (`2197-2308`). | One typed coverage/summary projection; do not duplicate arbitrary model maps. |
| SPOT summary | Expected/known/unidentified/used counts, missing IDs/reasons, denominator status, equal weights, mean/arithmetic mean/SD/SEM/single-SPOT status, scope fields/calibration/replication caveat, approved-band flag, REML fields and t-CI (`1614-1808,1905-2197`). | Stored values/status/uncertainty in result; row-level ledger in evidence. Normal producer uses `approved_band=False`; no new REML work. |

Physical identity is `{id: declared_physical_id|null, status: declared_metadata|unavailable, reason}`. Source SPOT and display label are separate. Existing aggregation IDs are tagged `declared_physical` or `source_path`, preserving descriptive source-SPOT summaries without claiming physical independence.

### 9.4 Stored optional uncertainty: closed boundary, not execution authority

Normal C execution enriches observables but does not itself run profile/sensitivity/injection procedures (`potential_response.py:1869-1993`). Optional helpers remain separately authorized and their stored outputs must not be silently promoted into normal science.

The moving-block bootstrap ledger fields are quantity scope/method/model/seed/block size/shared-grid request/effective policy/resampling/native-grid/gap policies/refit/same-replicate declarations, requested/replicate/summary/success-failure counts, reference covariance and scientific status. Replicate states are `ok|fit_failed|bound|multimodal|noise_failed`; failed draws remain in the requested denominator (`potential_response_uncertainty.py:331-672`).

The existing summary has successful/denominator/counts/metrics/joint covariance/calibrated coverage/scope/selection caveat. A metric row is exactly `{n, denominator, quantiles, mean, sd_ddof1, status}`; quantiles are either null or `{q025,q50,q975}`. A covariance row carries ordered metric names, matrix, counts, status and missing metrics (`uncertainty.py:386-509`). These are conditional eligible-draw percentiles with `calibrated_coverage=False`, **not automatically a calibrated 95% CI**. Exporting them must preserve that method/scope/selection caveat. Do not synthesize `confidence_level=0.95` from a field name; CI confidence remains null unless the source explicitly supplies that contract. Quantile probabilities/endpoints may be reported as quantiles with their actual source labels.

The legacy `_flatten_numeric` builds metric names from mapping keys and list record/group/model identifiers, excluding a fixed non-statistic branch set. Its dynamic strings are not a semantic quantity registry. The reviewed design therefore requires a versioned metric descriptor with **typed source-path tokens**, group/model/record/role membership, quantity/unit/method/kind/scope and original metric-name binding. Construct the exact legacy name from the typed path and compare; never split an arbitrary dotted path or guess units from its spelling. Reject collisions and unregistered selected metrics. No bootstrap is run to populate the registry.

This is the exact remaining **conditional implementation gate** for reviewed bootstrap uncertainty: W4c must provide its versioned path-to-quantity mapping and tests before exposing those selected uncertainty values. Until then, the full original ledger remains archival evidence and ordinary readers remain supported, but a new reviewed save requesting an unregistered uncertainty metric rejects explicitly. It must not label existing-but-unmapped uncertainty as missing or silently omit it. This bounded gate is documented rather than misrepresented as completed software.

Profile scans carry their explicit criterion and `confidence_interval.status=not_automatically_estimated`; sensitivity carries declared variants/full alternate fit evidence; injection recovery includes real zero-area controls and detection probabilities/brackets, not confidence upper limits. They remain typed procedure-specific evidence, not a new baseline requirement or permission to compute them.

### 9.5 Supported ordinary families and fixture prerequisites (U-L1)

- `write_voltage_independent_report(result, output_dir, *, cancel_check=None)` is a distinct ordinary precomputed-fit export (`voltage_independent_reporting.py:228-367`). Writer schema is v3; reader explicitly supports v1/v2/v3 (`392-603`). It carries native and working NPZ assets, ledgers and child CPA-band reports. Path-based v3 reading authenticates archived preprocessing via `_validate_staged_working_evidence`; mapping-only input cannot prove disk asset bytes. Source-free does not mean no archived-data consistency work.
- `write_assessment_report(result, output_dir, *, generated_at=None, cancel_check=None)` requires a no-eligible unresolved assessment and emits strict v1 (`assessment_reporting.py:139-309`). It uses replacement with backup/restore, not final no-replace. Its reader is v1-only; unknown schema/keys and inconsistent evidence reject. It is diagnostic evidence, not an accepted final fit.
- These ordinary independent/no-eligible families are preserved, not silently selected as new reviewed child writers. Their uninspected lower helper internals do not block the explicitly selected resolved-A/frozen-CPA/C wrapper composition. Any later proposal to adapt those families must qualify its own helper/cancellation route first.
- `tests/conftest.py:1-29` sets `MPLBACKEND=Agg` and imports/forces Matplotlib during collection; later hooks classify imported test/helper source. No collection occurred.
- `test_voltage_independent_reporting.py` constructs in-memory synthetic records/fits/drafts and calls preprocessing only during test execution. `test_assessment_report_integrity.py` constructs an in-memory no-eligible draft and uses temporary output/cleanup monkeypatches. No fixtures were executed.

Additional exact anchors, assertions read by the qualification lane:

- `tests/test_voltage_independent_reporting.py::test_report_consumer_reloads_curves_tracks_and_complete_native_error_ledger`
- `tests/test_voltage_independent_reporting.py::test_loader_accepts_existing_raw_fit_report_without_promoting_or_rewriting_it`
- `tests/test_voltage_independent_reporting.py::test_collision_and_cancellation_never_replace_existing_data_or_publish_partial_report`
- `tests/test_voltage_independent_reporting.py::test_rehashed_archive_cannot_bypass_shared_preprocessing_authentication`
- `tests/test_assessment_report_integrity.py::test_historical_no_eligible_report_retains_assessment_and_original_hash`
- `tests/test_assessment_report_integrity.py::test_assessment_publication_preserves_backup_after_postcommit_cleanup_failure`

### 9.6 Exit disposition and dependencies

| Exit | Documentary disposition | Remaining implementation/runtime obligation |
|---|---|---|
| G-L/T19 | Qualified for listed supported surfaces/readers, exact static test anchors and bounded caller inventory. No global dynamic completeness claim. | Execute approved characterization only when the corresponding product boundary changes; qualify additional external/dynamic producers before routing them. |
| G-I/T20 A | Qualified closed ownership/overlay/lineage/numeric policy and archive-hash separation for the normal staged route. | Add exact-buffer admission binding, retained audit and reviewed validator/publication seam. Unbound external inputs cannot receive reviewed authority. |
| G-I/T20 C | Qualified normal producer/typed derivative/result-evidence-receipt split. | Implement strict validators and explicit code-revision classification; conditional bootstrap metric registry above is required before that optional reviewed projection. |
| G-P | Qualified nested private staging, source-evidence table, byte allowlists, separate wrapper reader and one final no-replace commit. | Implement the private A seam/CPA race correction; prove actual commit, cancellation and filesystem behavior with authorized tests. |
| G-U | Qualified normal quantity/status/null/physical-source/uncertainty semantics and stored optional-procedure boundaries. | Implement selected column mappings; reject unsupported metrics rather than invent uncertainty. |
| U-R1 | Result = closed scientific projection; evidence = result link plus complete producer/audit/archive evidence; receipt = both refs plus figure/destination/current authority/render inventory. | No implementation or historical rehash is claimed. |
| U-X | Explicitly NOT RUN. | Filesystem/race/cancellation/font/page/pixel/GUI/scientific proof remains separately authorized work. |

W2 admission binding, reviewed serializers/receipts and W3 retained diagnostics are intended implementation deliverables, not circular documentary prerequisites. The source map now identifies their exact owners and refusal conditions. Conditional extension gates are preserved explicitly; documentary qualification does not authorize or complete those product changes.

## 10. Preservation and verification boundary

No numerical model/default/threshold/noise/calibration/estimand/uncertainty policy was changed. No source patch, app launch, pytest/collection, synthetic/real fitting, bootstrap, rendering, scientific validation, data movement, upload, commit or push occurred. Proposed source/test changes remain proposals.

This document is verified by reading and checking source citations, not by a wording-pinning test. The ledger owns G001/G002/G003 status. Do not mark the whole ultragoal complete from this receipt or infer implementation authority from static source qualification.

A native quality-receipt `source-hash` attempt timed out after 25 seconds; receipt validation also timed out at 25 and 180 seconds. A later checkpoint attempt reported a stale goals lock. Its recorded PID was confirmed absent, its owner token matched, and the directory contained only `info`; only that dead lock was removed, with no goal/state contents changed. Receipt validation then returned structured results. Native snapshot/receipt bookkeeping is not source-inspection, product, runtime, or scientific qualification evidence; its internal traversal is not attested here. The separately scoped document/reference and original-artifact checks remain the qualification basis.
