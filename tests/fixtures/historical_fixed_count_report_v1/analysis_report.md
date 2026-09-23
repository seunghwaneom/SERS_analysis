# SERS/Raman analysis methodology report

`summary_manifest.json` is the authoritative machine-readable record for this analysis.

## Analysis identity

```json
{"acquisition_profile_id":"nir-cn-v1","acquisition_profile_schema_version":1,"plan_content_sha256":"12955f4dce524645343a4e8bb4bc52419e50080bda72366bee9a554869fd3e4e","record_count":1,"region_count":1}
```

## Acquisition and preprocessing

### Region search
```json
{"fallback_region_cm1":[2180.0,2280.0],"minimum_points_for_score":3,"minimum_region_points":6,"optimization_iterations":2,"search_range_cm1":[2200.0,2280.0],"selection_policy":"automatic","step_cm1":5.0,"suggested_region_width_cm1":40.0}
```

### Discovery baseline provider, method, and parameters
```json
{"context_pad_cm1":25.0,"irregular_grid_policy":"uniform_baseline_interpolation","method":"arpls","parameters":{"diff_order":2,"lam":100000.0,"max_iter":50,"tol":1e-06},"provider":"pybaselines","provider_version":"1.2.1"}
```

### Challenger protocol
```json
{"center_drift_cm1":1.0,"count_mismatch_is_sensitive":true,"enabled":true,"methods":["iarpls","snip"],"width_relative_drift":0.25}
```

### Preprocessing order

1. Sort the full spectrum.
2. Despike the sorted spectrum when enabled, retaining its audit.
3. Endpoint leveling was not recorded in this legacy plan.
4. The requested normalization was not recorded.
5. Estimate the discovery baseline on the context range and correct the search trace.
6. Estimate noise on the corrected trace, smooth only for detection, then apply the peak threshold.

### Requested normalization, despike audit, and fitting provenance
```json
{}
```

### Executed primary-record preprocessing evidence
```json
{"primary_record_count":0,"primary_records":[],"schema":null}
```

### Noise estimator and peak threshold
```json
{"noise_sigma":"max(1.4826 * median(abs(diff(corrected_search) - median(diff(corrected_search)))) / sqrt(2.0), numpy.finfo(numpy.float64).eps)","numerical_prominence_floor":"sqrt(numpy.finfo(numpy.float64).eps) * max(1.0, max(abs(raw_search)), max(abs(baseline_search)))","prominence_threshold":"max(minimum_prominence_noise_ratio * noise_sigma, numerical_prominence_floor)"}
```

### Smoothing, candidate support, and flags
```json
{"aggregation_tolerance_cm1":2.5,"maximum_candidates":50,"maximum_width_cm1":40.0,"minimum_prominence_noise_ratio":3.0,"minimum_separation_cm1":5.0,"minimum_support_fraction":0.25,"minimum_support_records":2,"minimum_width_cm1":0.5,"search_range_cm1":[2200.0,2280.0],"smoothing_window_cm1":null,"warnings":[]}
```

### Candidate table
```json
[{"candidate_id":"candidate-a","center_cm1":2228.0,"flags":[],"prominence":10.0,"support_fraction":1.0,"support_record_count":1,"total_record_count":1,"width_cm1":4.0},{"candidate_id":"candidate-b","center_cm1":2240.0,"flags":[],"prominence":10.0,"support_fraction":1.0,"support_record_count":1,"total_record_count":1,"width_cm1":4.0}]
```

## Region selection and model decisions

### Region `region-a`
```json
{"final_decision":{"choice":{"component_count":2,"family":"pseudo_voigt"},"decided_at":"2026-08-28T00:00:00Z","decided_by":"fixture","origin":"cli_auto_unambiguous","override_reason":null,"region_id":"region-a"},"recommendation":{"assessment_input_sha256":"3333333333333333333333333333333333333333333333333333333333333333","assessment_operation":"ready","assessments":[{"aic":13.0,"aicc":17.0,"bic":12.58,"chi2":5.0,"chi2_dof":4,"chi2_p_value":null,"choice":{"component_count":2,"family":"pseudo_voigt"},"covariance_condition":10.0,"eligible":true,"fit_status":"fit_success","matrix_fit_provenance":[{"assessment_input_sha256":"3333333333333333333333333333333333333333333333333333333333333333","center_covariance":{"condition_number":12.0,"method":"dense_pinv_normal_matrix","order":[{"candidate_id":"candidate-a","component_id":"component-a","matrix_id":"1111111111111111111111111111111111111111111111111111111111111111","record_id":"record-a","spot_id":"spot-a","voltage_hex":"-0x1.0000000000000p-1"},{"candidate_id":"candidate-a","component_id":"component-a","matrix_id":"1111111111111111111111111111111111111111111111111111111111111111","record_id":"record-b","spot_id":"spot-a","voltage_hex":"0x0.0p+0"},{"candidate_id":"candidate-a","component_id":"component-a","matrix_id":"1111111111111111111111111111111111111111111111111111111111111111","record_id":"record-c","spot_id":"spot-a","voltage_hex":"0x1.0000000000000p-1"}],"source":"winning_full_native_grid_weighted_jacobian","values":[[0.04,0.01,0.0],[0.01,0.05,0.01],[0.0,0.01,0.04]]},"center_covariance_axis_ids":[["1111111111111111111111111111111111111111111111111111111111111111","spot-a","-0x1.0000000000000p-1","record-a","candidate-a","component-a"],["1111111111111111111111111111111111111111111111111111111111111111","spot-a","0x0.0p+0","record-b","candidate-a","component-a"],["1111111111111111111111111111111111111111111111111111111111111111","spot-a","0x1.0000000000000p-1","record-c","candidate-a","component-a"]],"choice_id":"pseudo_voigt_2","covariance_method":"dense_pinv_normal_matrix","covariance_source":"winning_full_native_grid_weighted_jacobian","decision_status":"recommended","fit_status":"fit_success","matrix_id":"1111111111111111111111111111111111111111111111111111111111111111","matrix_input_sha256":"2222222222222222222222222222222222222222222222222222222222222222","objective_row_ids":[["1111111111111111111111111111111111111111111111111111111111111111","spot-a","-0x1.0000000000000p-1","record-a"],["1111111111111111111111111111111111111111111111111111111111111111","spot-a","0x0.0p+0","record-b"],["1111111111111111111111111111111111111111111111111111111111111111","spot-a","0x1.0000000000000p-1","record-c"]],"used_all_active_native_points":true}],"n_parameters":2,"n_points":6,"neg2_log_likelihood":9.0,"record_count":3,"reduced_chi2":1.25,"rejection_reasons":[],"residuals":[{"flags":["white_residuals"],"lag1_autocorrelation":0.1,"max_abs_standardized":2.0,"mean_standardized":0.0,"std_standardized":1.0,"unresolved_peak_count":0}]},{"aic":23.0,"aicc":24.0,"bic":25.0,"chi2":null,"chi2_dof":null,"chi2_p_value":null,"choice":{"component_count":2,"family":"asymmetric_pseudo_voigt"},"covariance_condition":10.0,"eligible":true,"fit_status":"fit_success","matrix_fit_provenance":[],"n_parameters":12,"n_points":80,"neg2_log_likelihood":13.0,"record_count":1,"reduced_chi2":null,"rejection_reasons":[],"residuals":[{"flags":["white_residuals"],"lag1_autocorrelation":0.1,"max_abs_standardized":2.0,"mean_standardized":0.0,"std_standardized":1.0,"unresolved_peak_count":0}]}],"rationale":"Two components are supported.","recommendation":{"component_count":2,"family":"pseudo_voigt"},"region_id":"region-a","status":"recommended"},"region":{"bounds_cm1":[2210.0,2250.0],"candidate_ids":["candidate-a","candidate-b"],"rationale":"Generic two-component region.","region_id":"region-a","selection_origin":"cli_plan"}}
```

## Fit results

### Region `region-a`

```json
{"background_method":"arpls","baseline_provenance":{"challengers":["iarpls","snip"],"provider":"pybaselines","provider_version":"1.2.1"},"components":[{"asymmetry":null,"candidate_id":"candidate-a","center_cm1":2228.0,"component_id":"component-a","eta":0.3,"fwhm_cm1":4.7,"height":100.0,"sigma_cm1":2.0,"standard_errors":[{"name":"center_cm1","standard_error":0.1}]},{"asymmetry":null,"candidate_id":"candidate-b","center_cm1":2240.0,"component_id":"component-b","eta":0.5,"fwhm_cm1":5.9,"height":70.0,"sigma_cm1":2.5,"standard_errors":[{"name":"center_cm1","standard_error":0.2}]}],"error":null,"is_voltage_applied":true,"likelihood":"estimated_noise_gaussian","metrics":{"aic":{"availability":"unavailable","reason":"Metric was not produced by the fit.","value":null},"aicc":{"availability":"available","reason":null,"value":21.0},"background_score":{"availability":"unavailable","reason":"Metric was not produced by the fit.","value":null},"bic":{"availability":"available","reason":null,"value":22.0},"neg2_log_likelihood":{"availability":"unavailable","reason":"Metric was not produced by the fit.","value":null},"r2_like":{"availability":"available","reason":null,"value":0.99},"reduced_chi2":{"availability":"unavailable","reason":"Metric was not produced by the fit.","value":null},"rmse":{"availability":"available","reason":null,"value":0.2}},"model_family":"pseudo_voigt","parameter_order":["component-a.height","component-a.center_cm1"],"region_bounds_cm1":[2210.0,2250.0],"region_id":"region-a","success":true,"voltage":-0.5,"voltage_label":""}
```

#### Region summaries
```json
{"residual_provenance":{"method":"standardized"}}
```

## Managed figures

No managed figures were produced.

## Provenance limits

Raw spectra, absolute source paths, output paths, unstructured diagnostics, timestamps, and UI scenario state are not reproduced here. They remain in the machine manifest or source system as appropriate.

This static report cannot rerun analysis. To recover a published report, validate the managed asset byte size and SHA-256 against `summary_manifest.json` before using the corresponding source-system evidence.
