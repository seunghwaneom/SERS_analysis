# Evidence-aware screening

## Baseline output stability

The existing `nir-cn-v1` default and its baseline parameters remain unchanged.
Select the new policy explicitly:

```powershell
python "SERS data analysis local.py" --base-dir "<spectra-folder>" --acquisition-profile nir-cn-stable-v2 --discover-only --write-analysis-plan "<new-plan.json>"
```

The same profile is available for the GUI's existing profile importer at
`config/acquisition_profiles/nir-cn-stable-v2.json`.

The new profile runs arPLS with `max_iter=200`. If the provider reaches its
iteration limit, one comparison run uses 400 iterations with the same input,
lambda, tolerance and difference order. The primary baseline is retained.
Output stability passes only when the maximum baseline difference on the
original input grid is at most 0.1 times the existing robust first-difference
noise estimate. Missing or nonpositive noise, nonfinite outputs/diagnostics,
and insufficient negative residuals cannot release withholding.

Provider `converged`, `iterations`, and `termination` remain unchanged.
The comparison budgets, noise scale, maximum difference, ratio, outcome and
failure reason are recorded under baseline diagnostics `output_stability`.
Positive stability evidence releases only iteration-limit-based withholding;
challenger count/center/width sensitivity and other eligibility gates remain.
The accurate and balanced CLI speed profiles retain this fixed 200/400
baseline policy when it is selected. An explicit endpoint baseline, including
the fast speed profile, does not use arPLS stability assessment.

This is a numerical stability policy, not proof of an unbiased baseline or a
calibrated scientific recommendation. No recommendation-rate target is used.

## Saturation evidence

The `plateau` warning remains. `possible_saturation` now requires either:

- A valid instrument ceiling satisfying the existing ceiling-fraction rule.
- An exactly repeated global maximum across at least
  `plateau_minimum_samples` contiguous raw samples at the candidate peak.

A smooth top near the record maximum is not enough. Separated equal maxima
are not combined, and a 16-bit ceiling is never assumed. This correction
applies to candidate discovery under existing and new profiles. The profile
hash alone does not describe source-code changes; retain source provenance.
Absence of these signatures does not establish absence of analog saturation.

## Explicit candidate range

`--search-range LOW HIGH` retains candidates whose centers lie in the closed
interval **after full shared-domain discovery**. It does not crop baseline
context, raw spectra or fitting windows. Candidate IDs and full-domain evidence
are retained.

The explicit filter is serialized and hashed as
`region_search.candidate_filter_cm1`. Without a filter, the field is omitted
and existing full-domain discovery and legacy profile/plan hashes are retained.
A range outside shared native coverage is rejected. A covered range with no
candidates returns an empty result with a diagnostic and does not create an
unrelated automatic fallback region. Manual region selection remains explicit.

Inspect the exported analysis plan for candidate/filter evidence.
`STAGED_DIAGNOSTICS` does not contain the candidate list.
