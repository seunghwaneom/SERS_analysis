# SERS/Raman assessed methodology report

This is an assessment-only report. No model was eligible and no final fit was run.

## Assessment state

```json
{"decision_state":"unresolved","execution_state":"assessment_only","final_fit_state":"not_run","no_eligible_region_ids":["region-cn","region-cn-paired"]}
```

## Analysis identity

```json
{"acquisition_profile_id":"nir-cn-v1","acquisition_profile_schema_version":1,"draft_content_sha256":"fe04a7942db8fa014e21bb1626c3066a95cff5e2ef8278464cc3e0195c6ad7eb"}
```

## Acquisition and preprocessing

### Region search
```json
{"fallback_region_cm1":[2180.0,2280.0],"minimum_points_for_score":3,"minimum_region_points":6,"optimization_iterations":2,"search_range_cm1":[2200.0,2280.0],"selection_policy":"automatic","step_cm1":5.0,"suggested_region_width_cm1":40.0}
```

### Discovery baseline, challenger, and candidate protocol
```json
{"baseline":{"context_pad_cm1":25.0,"irregular_grid_policy":"uniform_baseline_interpolation","method":"arpls","parameters":{"diff_order":2,"lam":100000.0,"max_iter":50,"tol":1e-06},"provider":"pybaselines","provider_version":"1.2.1"},"challengers":{"center_drift_cm1":1.0,"count_mismatch_is_sensitive":true,"enabled":false,"methods":[],"width_relative_drift":0.25},"maximum_width_cm1":40.0,"minimum_prominence_noise_ratio":3.0,"minimum_separation_cm1":5.0,"minimum_width_cm1":0.5,"smoothing_window_cm1":null,"warnings":["arPLS did not converge for record-3","candidate-cn-2228 is baseline sensitive"]}
```

### Executed preprocessing provenance
```json
{"primary_record_count":1,"primary_records":[{"baseline":{"method":"arpls","parameters":{"lam":100000.0},"provider":"pybaselines"},"despike":{"corrected_indices":[7],"enabled":true},"input_stage":"sorted_despiked_normalized_full_range","noise":{"estimator":"first_difference_mad_div_sqrt2/v1","prominence_threshold":0.375,"sigma":0.125},"normalization":{"kind":"background_match_major_peak_excluded_safe"},"smoothing":{"applied":true,"irregular_grid":false,"requested_window_cm1":1.0}}],"schema":"nir-discovery-execution/v1"}
```

## Candidates

```json
[{"candidate_id":"candidate-cn-2228","center_cm1":2228.125,"flags":["baseline_sensitive","width_unavailable"],"prominence":17.25,"support_fraction":0.6,"support_record_count":3,"total_record_count":5,"width_cm1":3.5},{"candidate_id":"candidate-cn-2232","center_cm1":2232.125,"flags":["baseline_sensitive","width_unavailable"],"prominence":17.25,"support_fraction":0.6,"support_record_count":3,"total_record_count":5,"width_cm1":3.5}]
```

## Region assessments and rejections

```json
{"assessment_input_sha256":"4444444444444444444444444444444444444444444444444444444444444444","assessment_operation":"ready","assessments":[{"aic":110.0,"aicc":111.0,"bic":112.0,"chi2":76.0,"chi2_dof":76,"chi2_p_value":0.4784247042568704,"choice":{"component_count":1,"family":"pseudo_voigt"},"covariance_condition":1000.0,"eligible":false,"fit_status":null,"matrix_fit_provenance":[],"n_parameters":5,"n_points":81,"neg2_log_likelihood":100.0,"record_count":5,"reduced_chi2":1.0,"rejection_reasons":["single_component_residual_structure"],"residuals":[{"flags":["residual_shoulders"],"lag1_autocorrelation":0.2,"max_abs_standardized":2.0,"mean_standardized":0.0,"std_standardized":1.0,"unresolved_peak_count":0}]},{"aic":111.0,"aicc":112.0,"bic":113.0,"chi2":76.0,"chi2_dof":76,"chi2_p_value":0.4784247042568704,"choice":{"component_count":1,"family":"asymmetric_pseudo_voigt"},"covariance_condition":10000.0,"eligible":false,"fit_status":null,"matrix_fit_provenance":[],"n_parameters":5,"n_points":81,"neg2_log_likelihood":101.0,"record_count":5,"reduced_chi2":1.0,"rejection_reasons":["asymmetric_covariance_ill_conditioned"],"residuals":[{"flags":["residual_autocorrelation"],"lag1_autocorrelation":1.2,"max_abs_standardized":3.0,"mean_standardized":0.1,"std_standardized":2.0,"unresolved_peak_count":1}]}],"rationale":"Every one-peak alternative was rejected.","recommendation":null,"region_id":"region-cn","status":"no_eligible_model"}
```

```json
{"assessment_input_sha256":"4444444444444444444444444444444444444444444444444444444444444444","assessment_operation":"ready","assessments":[{"aic":110.0,"aicc":111.0,"bic":112.0,"chi2":76.0,"chi2_dof":76,"chi2_p_value":0.4784247042568704,"choice":{"component_count":1,"family":"pseudo_voigt"},"covariance_condition":1000.0,"eligible":false,"fit_status":null,"matrix_fit_provenance":[],"n_parameters":5,"n_points":81,"neg2_log_likelihood":100.0,"record_count":5,"reduced_chi2":1.0,"rejection_reasons":["single_component_residual_structure"],"residuals":[{"flags":["residual_shoulders"],"lag1_autocorrelation":0.2,"max_abs_standardized":2.0,"mean_standardized":0.0,"std_standardized":1.0,"unresolved_peak_count":0}]},{"aic":111.0,"aicc":112.0,"bic":113.0,"chi2":76.0,"chi2_dof":76,"chi2_p_value":0.4784247042568704,"choice":{"component_count":1,"family":"asymmetric_pseudo_voigt"},"covariance_condition":10000.0,"eligible":false,"fit_status":null,"matrix_fit_provenance":[],"n_parameters":5,"n_points":81,"neg2_log_likelihood":101.0,"record_count":5,"reduced_chi2":1.0,"rejection_reasons":["asymmetric_covariance_ill_conditioned"],"residuals":[{"flags":["residual_autocorrelation"],"lag1_autocorrelation":1.2,"max_abs_standardized":3.0,"mean_standardized":0.1,"std_standardized":2.0,"unresolved_peak_count":1}]},{"aic":112.0,"aicc":113.0,"bic":114.0,"chi2":71.0,"chi2_dof":71,"chi2_p_value":0.47767773276922215,"choice":{"component_count":2,"family":"pseudo_voigt"},"covariance_condition":100000.0,"eligible":false,"fit_status":null,"matrix_fit_provenance":[],"n_parameters":10,"n_points":81,"neg2_log_likelihood":102.0,"record_count":5,"reduced_chi2":1.0,"rejection_reasons":["two_component_unresolved_peak"],"residuals":[{"flags":["unresolved_peak"],"lag1_autocorrelation":2.2,"max_abs_standardized":4.0,"mean_standardized":0.2,"std_standardized":3.0,"unresolved_peak_count":2}]},{"aic":113.0,"aicc":114.0,"bic":115.0,"chi2":71.0,"chi2_dof":71,"chi2_p_value":0.47767773276922215,"choice":{"component_count":2,"family":"asymmetric_pseudo_voigt"},"covariance_condition":1000000.0,"eligible":false,"fit_status":null,"matrix_fit_provenance":[],"n_parameters":10,"n_points":81,"neg2_log_likelihood":103.0,"record_count":5,"reduced_chi2":1.0,"rejection_reasons":["asymmetric_two_component_no_converged_basin"],"residuals":[{"flags":["fit_nonconvergence"],"lag1_autocorrelation":3.2,"max_abs_standardized":5.0,"mean_standardized":0.30000000000000004,"std_standardized":4.0,"unresolved_peak_count":3}]}],"rationale":"Every alternative in the two-candidate pool was rejected.","recommendation":null,"region_id":"region-cn-paired","status":"no_eligible_model"}
```

## Global assessment evidence

```json
[{"assessment_input_sha256":"4444444444444444444444444444444444444444444444444444444444444444","assessment_operation":"ready","choices":[{"aic":110.0,"aicc":111.0,"bic":112.0,"chi2":76.0,"chi2_dof":76,"chi2_p_value":null,"choice_id":"pseudo_voigt_1","component_count":1,"covariance_condition":1000.0,"eligible":false,"family":"pseudo_voigt","fit_status":null,"k":5,"matrix_fits":[],"n":81,"neg2_log_likelihood":100.0,"record_count":5,"reduced_chi2":1.0,"rejection_reasons":["single_component_residual_structure"],"residuals":[{"flags":["residual_shoulders"],"lag1_autocorrelation":0.2,"max_abs_standardized":2.0,"mean_standardized":0.0,"std_standardized":1.0,"unresolved_peak_count":0}],"unavailable_reasons":{"chi2_p_value":"not_calibrated_for_estimated_noise"}},{"aic":111.0,"aicc":112.0,"bic":113.0,"chi2":76.0,"chi2_dof":76,"chi2_p_value":null,"choice_id":"asymmetric_pseudo_voigt_1","component_count":1,"covariance_condition":10000.0,"eligible":false,"family":"asymmetric_pseudo_voigt","fit_status":null,"k":5,"matrix_fits":[],"n":81,"neg2_log_likelihood":101.0,"record_count":5,"reduced_chi2":1.0,"rejection_reasons":["asymmetric_covariance_ill_conditioned"],"residuals":[{"flags":["residual_autocorrelation"],"lag1_autocorrelation":1.2,"max_abs_standardized":3.0,"mean_standardized":0.1,"std_standardized":2.0,"unresolved_peak_count":1}],"unavailable_reasons":{"chi2_p_value":"not_calibrated_for_estimated_noise"}}],"decision_status":"no_eligible_model","selected_choice_id":null},{"assessment_input_sha256":"4444444444444444444444444444444444444444444444444444444444444444","assessment_operation":"ready","choices":[{"aic":110.0,"aicc":111.0,"bic":112.0,"chi2":76.0,"chi2_dof":76,"chi2_p_value":null,"choice_id":"pseudo_voigt_1","component_count":1,"covariance_condition":1000.0,"eligible":false,"family":"pseudo_voigt","fit_status":null,"k":5,"matrix_fits":[],"n":81,"neg2_log_likelihood":100.0,"record_count":5,"reduced_chi2":1.0,"rejection_reasons":["single_component_residual_structure"],"residuals":[{"flags":["residual_shoulders"],"lag1_autocorrelation":0.2,"max_abs_standardized":2.0,"mean_standardized":0.0,"std_standardized":1.0,"unresolved_peak_count":0}],"unavailable_reasons":{"chi2_p_value":"not_calibrated_for_estimated_noise"}},{"aic":111.0,"aicc":112.0,"bic":113.0,"chi2":76.0,"chi2_dof":76,"chi2_p_value":null,"choice_id":"asymmetric_pseudo_voigt_1","component_count":1,"covariance_condition":10000.0,"eligible":false,"family":"asymmetric_pseudo_voigt","fit_status":null,"k":5,"matrix_fits":[],"n":81,"neg2_log_likelihood":101.0,"record_count":5,"reduced_chi2":1.0,"rejection_reasons":["asymmetric_covariance_ill_conditioned"],"residuals":[{"flags":["residual_autocorrelation"],"lag1_autocorrelation":1.2,"max_abs_standardized":3.0,"mean_standardized":0.1,"std_standardized":2.0,"unresolved_peak_count":1}],"unavailable_reasons":{"chi2_p_value":"not_calibrated_for_estimated_noise"}},{"aic":112.0,"aicc":113.0,"bic":114.0,"chi2":71.0,"chi2_dof":71,"chi2_p_value":null,"choice_id":"pseudo_voigt_2","component_count":2,"covariance_condition":100000.0,"eligible":false,"family":"pseudo_voigt","fit_status":null,"k":10,"matrix_fits":[],"n":81,"neg2_log_likelihood":102.0,"record_count":5,"reduced_chi2":1.0,"rejection_reasons":["two_component_unresolved_peak"],"residuals":[{"flags":["unresolved_peak"],"lag1_autocorrelation":2.2,"max_abs_standardized":4.0,"mean_standardized":0.2,"std_standardized":3.0,"unresolved_peak_count":2}],"unavailable_reasons":{"chi2_p_value":"not_calibrated_for_estimated_noise"}},{"aic":113.0,"aicc":114.0,"bic":115.0,"chi2":71.0,"chi2_dof":71,"chi2_p_value":null,"choice_id":"asymmetric_pseudo_voigt_2","component_count":2,"covariance_condition":1000000.0,"eligible":false,"family":"asymmetric_pseudo_voigt","fit_status":null,"k":10,"matrix_fits":[],"n":81,"neg2_log_likelihood":103.0,"record_count":5,"reduced_chi2":1.0,"rejection_reasons":["asymmetric_two_component_no_converged_basin"],"residuals":[{"flags":["fit_nonconvergence"],"lag1_autocorrelation":3.2,"max_abs_standardized":5.0,"mean_standardized":0.30000000000000004,"std_standardized":4.0,"unresolved_peak_count":3}],"unavailable_reasons":{"chi2_p_value":"not_calibrated_for_estimated_noise"}}],"decision_status":"no_eligible_model","selected_choice_id":null}]
```

## Diagnostics

```json
{}
```

## Provenance limits

Absolute source and output paths, timestamps, raw spectra, and final-fit output are excluded from this Markdown projection. The assessment manifest is the authoritative machine-readable evidence.
