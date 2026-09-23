# SPEC-UPDATE-001 Run Plan (Phase 1/1.5)

Status: produced by manager-strategy; PENDING user decisions D-1..D-5. D-1 blocks TASK-005; TASK-001/002 can start now.
Base: branch feature/SPEC-UPDATE-001 @ 9b7427b (= origin/main, includes SPEC-API-001 readers). SPEC was written against 2f50a90.

## SPEC corrections to apply at run start (spec/plan/acceptance -> 0.2.0)

Line shifts (content unchanged): `potential_response_reporting.py` +19 up to the readers, `reviewed_a_publication.py` +26.

| Cited (2f50a90) | Current (9b7427b) |
|---|---|
| C :80 / :85 / :88; :90-117; :118-127 | :99 / :104 / :107; :109-136; :137-146 |
| :2069-2099; :2946-2990 (assert :2988); :3720; writer :3939 | :2094-2123; :2974-3018 (assert :3016); :3748; :3965-3971 |
| :3947-3981 / :3957-3981 / :3966 / :3971 | :3975-4009 / :3985-4009 / :3994 / :3999 |
| :6652-6675 (:6657); :6714-6778 (:6751-6762, :6776) | :6680-6703 (:6685); :6742-6806 (:6779-6790, :6804) |
| :6922-7030 (:6923-6926, :7026-7029); :7202; :8423, :8479 | :6950-7058 (:6951-6954, :7054-7057); :7230; :8451, :8507 |
| A :50-64, :117-139, :173, :207-219 | :76-90, :143-165, :199, :233-245 |
| A :282-396 (:343-347), :699-709 (:701), ":717 onward, :801" | :308-422 (:369-373), :725-735 (:727), `_validated_receipt` :743 + reader :930/:1062 |
| tests/test_potential_response_reporting.py:1100-1120 | :1111-1120 |

Correct as cited: `types.py:1317-1332`, `nir_publication_quantities.py:15-62`, `potential_response_observables.py:22`, `:1621-1689` (block ends :1693), `potential_response_plotting.py:431/:546/:577`, `docs/POTENTIAL_RESPONSE.md:289/:327-328`.

Factual corrections:

1. §1/AS-4: `uncertainty.spot_summary_uncertainty` holds only identity/status/model_id/quantity/role/voltage/reference_voltage/`t_ci`/`reml` (:7030-7040). `sd_ddof1`, `sem`, `mean`, `n_used`, caveat fields, `units`, `quantity_scope` are in `result_projection["diagnostics"]["spot_summaries"][i]` (:6887-6890, :6940). Read everything from diagnostics.
2. SPOT summaries have no `group_id`: the producer keys them by identity stratum (metal, compound, cohort, electrode_id, batch_id; missing -> "unknown") x model x quantity x role x voltage (x reference_voltage) across groups (observables :1912-1916, :2149-2193). OD-1 needs a matching rule (D-1).
3. REQ-V-04 "no C data reader" is stale: `_C_PACKAGE_DATA_DESCRIPTORS` :8587 / `_c_package_data` :8760 and A twins exist; they are the only data-version gate (writer receipt checks :743 and :4069-4094 are hash-only).
4. Unavailable `t_ci` stores `confidence_level` (requested 0.95) and `df=max(n_used-1,0)` (:1687-1693); REQ-C-02 nulls the level (S-2).
5. `single_spot_status` is `"unavailable_sd_sem"` only for `n_used == 1`; null for `n_used == 0`. Reason = literal `single_spot_status` if non-null, else D-2 token. `n_used == 0` summaries (status `unavailable`, mean null) still emit 3 rows (SD/SEM/CI all `unavailable`), never dropped (REQ-N-02).
6. A has no `uncertainty_value`/`lower`/`upper`; `standard_error` is the value. REQ-U-01/EC-2 for A cover method/kind/scope/`confidence_level`/`scale_factor` only.
7. C `prepared_sha256` excludes CSV (:2641-2648) -> unchanged by v2; A `prepared_sha256` includes rows (:238) -> changes.
8. A center/height SE = sqrt(diag(fit covariance)) (`fitters.py:2986-3002`); area/FWHM SE = first-order joint-Jacobian propagation (`nir_publication_covariance.py:20, :64`). `PublicationQuantities.uncertainty_kind="conditional_local"` is what the CSV calls *scope*.

## Interaction with SPEC-API-001 readers

| Descriptor | Writer | Strict reader | Writer receipt validators |
|---|---|---|---|
| C `.../data/v1` (26 cols) | no longer emitted | accept (existing literal) | hash-only, unchanged |
| C `.../data/v2` (28 cols) | emitted | accept (new literal, same 9 keys) | same |
| A `sers-reviewed-a-data/v1` (13 cols) | no longer emitted | accept (existing literal) | same |
| A `sers-reviewed-a-data/v2` (18 cols) | emitted | accept (new literal, same 8 keys) | same |
| anything else (v3, non-str, missing) | - | reject "Unsupported ... data descriptor schema_version" | - |

- New tuples stay literal (comments :8585-8586 / :928-929) + tie tests `_REVIEWED_DATA_COLUMNS == _C_PACKAGE_DATA_DESCRIPTORS[_REVIEWED_DATA_SCHEMA_VERSION][1]` (and A). Package/receipt schemas and renderer revisions unchanged.
- v1 acceptance: rewrite a fresh package's `data.schema_version`/`data.columns` to v1 via `rewrite_manifest` (readers do not parse the CSV header; TASK-010 optional hardening).
- Must change: `test_reviewed_potential_package_reader.py:283-288` and `test_reviewed_a_package_reader.py:243-245` (v2 is today's rejected example -> v3); `test_potential_response_reporting.py:3849-3913` (literal v1 :3867, all-blank uncertainty assert :3883-3896); model-"R" native/trajectory asserts (:3535, :3567, :4239-4360) only if the :1355 summary matches under D-1. Area/shapley ("RS") counts :3869/:4071 unaffected.
- Must stay green unedited: `:1111` result_ref mutation test, `:1123`, `tests/test_reviewed_package_io.py`, `tests/test_reviewed_workflow.py`, `tests/test_panel_reviewed_publication.py`, `tests/test_reviewed_a_publication.py` (positional `AFigureRow` :254/:286). `sers_panel` (`results.py:175`, `potential.py:1367`) serves `csv_bytes` opaquely; no column dependency.

## OD-1 (resolved) / OD-2 (PROPOSED, pending approval)

OD-1: spec.md:132, `binding_kind="spot_summary"` rows in the same v2 CSV.

| Slot | SPEC draft | Proposed | Rationale |
|---|---|---|---|
| C t-CI method | `student_t_interval` | keep | Producer uses `student_t.ppf` endpoints. |
| C SD method | `sample_sd_ddof1` | keep | Mirrors stored `sd_ddof1`. |
| C SEM method | `sample_sem` | `sample_sem_ddof1` | Stored `sem = sd_ddof1/sqrt(n_used)`; parallel to SD token. |
| C scope | `between_spot` | `between_source_spot` | SPOT id falls back to path-derived `source_spot_id` (W0 :161); producer scope/caveat say "source-SPOT". `between_spot_sd` (types.py:1044, spot_summary.py:417) is the physical-SPOT B surface. |
| A center/height method | `fit_covariance_parameter_se` | `conditional_fit_covariance_diagonal_se` | Reuses `conditional_fit_covariance` root (analysis.py:114, publication_inference.py:29). |
| A area/FWHM method | `covariance_propagation` | `conditional_fit_covariance_jacobian_propagation` | `propagate_covariance` is a joint-Jacobian transform. |
| A scope | `local_model_conditional` | `conditional_local` | Existing A vocabulary (`conditional_local`, `conditional_local_1se`, legend "Conditional local errors (1 SE)"). |
| C family reason | `no_stored_uncertainty_for_observable` | keep | - |
| C sd/sem null, `n_used == 0` | `not_recorded` | `no_used_spots` | Correction 5. |

## User decisions

- D-1 (blocks TASK-005) matching + row identity. PROPOSED: include iff `model_id == selection.model_id` AND stratum == selected group's projected identity (producer rule) AND (`role == component_role` when set); no quantity/voltage filter; order = diagnostics order, then SD, SEM, CI. `group_id` null (nullable only for spot rows), `observable=quantity`, `unit=units` (null -> fail closed), `role_id`, `voltage_V`, `status=summary.status`, `reason` null, `observable_value=mean`; `scope_binding` = anchor selection, stratum, `n_used`, `n_expected(_known)`, `denominator_status`, `approved_band_only`, `calibrated_coverage`, `replication_caveat`, `quantity_scope`, `reference_voltage`, `df`, result/evidence sha. Alternative: `group_id = selection.group_id`.
- D-2 OD-2 table.
- D-3 C `native_fit_residual` curve rows `unavailable` (SPEC) vs A's `not_applicable`: recommend keep SPEC, record asymmetry.
- D-4 A fields: recommend `field(init=False)` on `AFigureRow`, computed in `__post_init__` from (`series`, `uncertainty_status`) via registry (A prepared_sha256 changes as REQ-V-01 says). Alternative: CSV-time derivation keeps A prepared_sha256 v1-identical.
- D-5 S-1/S-2 below.

## Scientific semantics

- S-1 (confirm) Stored t-CI = mean +/- t(df=n_used-1) * SEM over source-SPOT means, `calibrated_coverage=False`, `approved_band_only=False`, independence not established. Row kind `confidence_interval` is a copy, not a new claim; caveats mandatory in `scope_binding`.
- S-2 (confirm) Unavailable t-CI row `confidence_level=null` although source stores the requested level; optionally keep `requested_confidence_level` in `scope_binding`.
- S-3 (invariant) SD/SEM/CI separate rows; no 1.96/critical value at prepare/export; level only from `t_ci.confidence_level`; `scale_factor` null; A stays "1 SE" as rendered; bootstrap/REML fail-closed; 0.0 written `0.0`, null empty + `unavailable` + reason.

## Design

- New `sers_core/_reviewed_uncertainty.py`: frozen registry (source token -> kind/method/scope), `is None`-only builder enforcing SE/SD => level/lower/upper null and `scale_factor` null; shared by A and C.
- C: data v2; `uncertainty_status`, `uncertainty_reason` inserted after `upper`; `_reviewed_data_row(uncertainty=...)`; body renamed `_reviewed_data_family_rows`, wrapper appends `_reviewed_data_spot_summary_rows`. `_c_uncertainty_projection`, result/evidence schemas and hash domains untouched.
- A: `_ROW_COLUMNS` v2 = v1 + method, kind, scope, `confidence_level`, `scale_factor` (appended); `_resolved_rows` SE logic and renderer untouched.

## Tasks

| ID | Description | Depends |
|---|---|---|
| TASK-001 | PRESERVE C: new `tests/test_reviewed_uncertainty_projection.py`; v1 CSV sha256, descriptor, result/evidence ref, C prepared_sha256, asset sha256 per C family (native, trajectory, area component, area ratio, shapley) computed once at 9b7427b and pasted as literals; test helper `v1_view(v2_rows)` | - |
| TASK-002 | PRESERVE A: same literals for potential_position_intensity, area_fwhm, native_fit_residual (CSV, prepared_sha256, figure assets, refs) | - |
| TASK-003 | Registry module + unit tests (EC-2, EC-4, EC-6, unknown token rejected) | 001, 002, D-2 |
| TASK-004 | C family rows v2 (REQ-C-00/C-04, EC-1); update :3849-3913; `v1_view` == frozen v1 bytes | 003, D-3 |
| TASK-005 | C spot-summary rows (AC-1, AC-2, EC-4, EC-6, REQ-C-06); two-strata test; adjust model-R asserts for added rows only | 004, D-1, D-5 |
| TASK-006 | C reader v2 literal + tie test; :283 -> v3 rejected; v1-accepted, v2 round-trip | 004 |
| TASK-007 | A typing (AC-3) per D-4, data v2, reader v2 literal + tie test, :243 -> v3, v1-accepted | 003, D-4 |
| TASK-008 | AC-4 (refs and C prepared_sha256 equal TASK-001/002 literals, A figure bytes equal), EC-3, EC-7 spies (fitter, reviewed-run, `potential_response_uncertainty`, REML, `potential_response_observables.student_t`) | 005, 006, 007 |
| TASK-009 | `docs/POTENTIAL_RESPONSE.md` :289-328 v2 contract; spec.md 0.2.0 HISTORY with OD/D decisions and corrections | 008 |
| TASK-010 | OPTIONAL (opt-in): readers check CSV header == descriptor `columns` | 006, 007 |

## Verification

- Targeted: `.venv-panel/Scripts/python.exe -m pytest tests/test_reviewed_uncertainty_projection.py tests/test_potential_response_reporting.py tests/test_reviewed_a_publication.py tests/test_reviewed_potential_package_reader.py tests/test_reviewed_a_package_reader.py tests/test_reviewed_package_io.py tests/test_reviewed_workflow.py tests/test_panel_reviewed_publication.py -q`
- Lint: `uvx ruff check sers_core sers_panel` -> 0 errors.
- Full suite once at the end in background (~70 min): `.venv-panel/Scripts/python.exe -m pytest -q`; pass = only the 9 known pre-existing failures, matched by test id against a baseline captured before TASK-001.

## Risks

- Edit to `_c_uncertainty_projection`/result projection invalidates every C result_ref -> REQ-V-02, TASK-008 literal equality, :1111 unedited.
- Spot rows bound to the wrong stratum -> D-1 rule, stratum + caveats in `scope_binding`, two-strata test.
- Row-count growth (roles x voltages x 3 per model) -> deterministic order; counts reported in TASK-005.
- Reader accepts a v1 descriptor over v2 bytes (no header parse) -> sha bindings still hold; TASK-010.
