# Band descriptor characterization - extension 1 (pre-registration)

Frozen 2026-10-14, before any extension result was computed. Follows ChatGPT Pro section 5.5 priorities
(`.omc/state/pro-v2-review-20261014/pro-answer.txt`). Extends, does not replace, the registered characterization
(`band-descriptor-v2-characterization.md`, addendum-1). **Report only: no acceptance criteria.** Descriptors:
all v2.1 descriptors (`band-descriptor-v2.1.md`). Regression: per-series OLS with intercept (primary summary) and
WLS (sensitivity), exactly as v2.

## Common elements

- Potentials: -0.6..0.0 V in 0.1 V steps (7). Replicates R = 50 per condition, zero-indexed.
- Seed: `numpy.random.default_rng(20261014 + 100000*block + 1000*condition_index + replicate)`, one generator
  per series, consumed in ascending potential order; `condition_index` is the 1-based row order in each block table.
- Source records: the first record (-0.6 V) of each SPOT in loader order; its native raw grid, its
  preprocessing-derived fixed background (as in Stage 2) and its estimated noise sigma.
- Input range: **full_range** = a synthetic raw record on the source record's full native acquisition grid.
  Outside the context range (region bounds +/- the frozen context pad) its intensities are the source record's
  real raw intensities, unchanged. Inside the context range they are the source record's context arPLS baseline
  + synthetic signal + Gaussian noise (as in Stage 2). **context_only** = the Stage-2 construction (context range
  only). Preprocessing = the unchanged staged path on whatever range the synthetic record contains.
- Base line shapes (asymmetric pseudo-Voigt unless stated; eta 0.3; a 0; height 1000; center 2225.5):
  B1 FWHM 15; B2 FWHM 10; B3 FWHM 20; B4 doublet, two FWHM-10 components at 2222.5 and 2228.5, equal heights 500.
- Scenario changes (linear in (V+0.6)/0.6 from the first to the last potential):
  null; translation +1.5 cm-1/V; translation -1.5 cm-1/V; asymmetry a -0.15 -> +0.15; asymmetry reversed
  +0.15 -> -0.15; two-component ratio (single bases: components at center -/+3 cm-1 with the base FWHM, high
  fraction 0.3 -> 0.7 at fixed total area; B4: its own doublet, high fraction 0.3 -> 0.7 at fixed total area);
  ratio reversed 0.7 -> 0.3; intensity x0.5 -> x1.5; background offset ramp 0 -> +0.05*1000 constant; background
  tilt ramp 0 -> +0.05*1000 end-to-end over W_full (zero at the W_full midpoint); combined translation +1.5 with
  asymmetry reversed.
- Noise: independent Gaussian (default); AR(1) with rho 0.5 and the same marginal sigma (block N); wavenumber
  drift: the signal's x-axis offset grows linearly with acquisition order 0 -> +0.1 cm-1 across the 7 potentials
  (block N).

## Blocks

| Block | Source SPOT(s) | Input | Base | Scenarios | Noise |
| --- | --- | --- | --- | --- | --- |
| 1 P | A | full_range | B1 | null, translation +, asymmetry, ratio, intensity | independent |
| 2 S | B, C, D, E, F, G | full_range | B1 | null, translation +, asymmetry, ratio | independent |
| 3 L | A | full_range | B2, B3, B4 | null, translation +, asymmetry, ratio, intensity | independent |
| 4 D | A | full_range | B1 | translation -, asymmetry reversed, ratio reversed, background offset ramp, background tilt ramp, combined | independent |
| 5 N | A | full_range | B1 | null, translation + | AR(1) rho 0.5; drift 0 -> 0.1 cm-1 |

Condition index order = table row order, then SPOT/base order as listed, then scenario order as listed, then noise
order as listed.

## Reported (per block x condition x descriptor)

Mean, SD (ddof=1), MCSE of mean and SD, n valid/paired, mean and RMS reported SE, refusal counts; reference slopes
`imposed_translation_slope` (position descriptors only; area and M2 and R_core flagged dimensionally invalid),
`clean_native_descriptor_slope` and `noise_free_pipeline_descriptor_slope` computed as in the Stage-2 correction;
per-replicate joint vectors and per-condition covariance. Block 1 is additionally compared with the registered
context_only Stage-2 numbers for the same scenarios (descriptive differences).

## Not done here

No response-matrix inversion, no acceptance criteria, no fitting to 4AB values, no correction of 4AB numbers.
Any 4AB-guided exploration later must be labelled as such.
