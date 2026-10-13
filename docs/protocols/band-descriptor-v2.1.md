# Band descriptor protocol v2.1

Frozen 2026-10-14, before any v2.1 value was computed. Source: ChatGPT Pro review of the v2 characterization
(`.omc/state/pro-v2-review-20261014/pro-answer.txt`, section 3), accepted by the user ("진행", 2026-10-14).

v2.1 = protocol v2 (`docs/protocols/band-descriptor-v2.md`, `docs/decisions/2026-10-13-band-descriptor.md`)
**unchanged**, plus two supplementary descriptors. The primary descriptor, windows, backgrounds, support rules,
fraction family, regression and reporting rules are exactly those of v2. v2 outputs are not re-labelled.

## Added supplementary descriptors

1. **Signed second central moment on W_full** (`M2_signed`), for B_none and B_endpoint:
   `M2 = sum_i w_i (x_i - C)^2 y_i / A` with the v2 trapezoid weights, `C` and `A` of the same window/background.
   Units (cm-1)^2. Signed intensities are kept, so `M2` may be negative: report `negative_M2_flag`; never convert
   to a width (no sqrt, no FWHM conversion). Refused whenever `C` or `A` is refused (same reasons).
   Conditional SE: linear propagation of independent native-point noise (delta method, as for `C`).
2. **Inner/full area ratio** (`R_core`), B_none only: `A(W_inner, B_none) / A(W_full, B_none)`. Signed; not
   clipped to [0, 1]; refused with a reason when either area is refused or `A(W_full) <= 0`; report
   `ratio_outside_unit_interval_flag`. Conditional SE by the delta method with the covariance of the two areas
   computed from the shared native points (not as independent quantities).

## Status

- For 4AB (already inspected) both are **post-hoc exploratory** descriptors.
- For data acquired after this file's commit they are prospective **supplementary** descriptors; they never replace
  the primary or become a fallback.
- Third moment / skewness are not added (Pro section 3.2).
- Every v2.1 run reports all v2 and v2.1 descriptors regardless of their direction.
