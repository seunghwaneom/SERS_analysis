# Band descriptor v2 - characterization pre-registration

Frozen 2026-10-13, before any characterization result was computed. Implements section 5C of
`docs/decisions/2026-10-13-band-descriptor.md`. Purpose: delimit how each descriptor responds to defined
changes. It does not pick a descriptor, correct 4AB values, or identify the cause of the 4AB results.
**No pass/fail or acceptance criteria are defined; all scientific outputs are reported only.** The only
numeric tolerances below are software-correctness checks.

## Descriptors evaluated (v2 definitions)

- Primary: `C` on W_full = [2200.0, 2251.2] cm-1, B_none (arPLS only).
- `A` (area), `C`, `P` on {W_full, W_inner = [2210.0, 2241.0]} x {B_none, B_endpoint}.
- `C_f` for f in {0.25, 0.50, 0.75} on W_full x {B_none, B_endpoint} (f = 0.50 is `C_half`).
- Every value is reported with its unavailable reason when refused.

## Stage 1 - operator characterization (noise-free, native grid)

Grid: the native x coordinates of the first 4AB record (SPOT A, -0.6 V) inside [2195, 2256] cm-1, as used by the
v2 loader; its fit mask applied. Signals are evaluated analytically at those coordinates (no interpolation).

Base signal: `composite_pseudo_voigt` (asymmetric family), height 1000, center 2225.5 cm-1, sigma chosen so the
FWHM is 15 cm-1, eta 0.3, asymmetry 0.

Perturbations (each applied alone unless stated):

| Family | Values |
| --- | --- |
| Translation delta (cm-1) | -3, -1, -0.5, -0.2, 0, +0.2, +0.5, +1, +3 |
| Pixel phase of the base center | +0, +0.25, +0.5, +0.75 native spacings (translation family repeated at each phase) |
| Symmetric width (FWHM factor) | 0.8, 0.9, 1.1, 1.25 - at fixed height and separately at fixed area |
| Asymmetry a (fixed center parameter, height) | -0.3, -0.15, +0.15, +0.3 |
| Two components (fixed total area; centers 2225.5 +/- s/2) | s in {3, 6, 10} cm-1 x high-component fraction r in {0.2, 0.35, 0.5, 0.65, 0.8} |
| Residual constant background (fraction of base height) | -0.05, -0.02, +0.02, +0.05 |
| Residual linear background (end-to-end change over W_full, fraction of base height) | -0.05, -0.02, +0.02, +0.05 |
| Intensity scaling | x0.5, x2, each without and with a fixed +0.05 constant background |
| Interactions | delta +1 with FWHM x1.1; delta +1 with a +0.15; x2 with +0.05 constant background |

Reported per perturbation and descriptor: value, change versus the unperturbed base on the same grid/phase,
response coefficient (change / delta) for translations, the selected run bounds and point counts for `C_f`, and
refusals. Finite-response curves, not only local coefficients.

Degenerate cases (reported as refusals/diagnostics): an in-window masked middle point (complete-support refusal),
a one-point `C_f` run, disconnected above-threshold runs, exact maximum ties, and a near-zero positive area.

Software checks (tolerances): zero perturbation gives zero change within 1e-9; a translation that keeps the
signal symmetric and fully contained moves `C` on an untruncated wide synthetic grid by delta within 1e-6
(sanity of the implementation, not a claim about W_full).

## Stage 2 - full-pipeline characterization

Raw-level synthetic spectra are built on the native raw x grid of the same 4AB record over the plan's context
range. Background: the arPLS baseline of that real raw record as returned by the frozen preprocessing (a fixed
shape; it is not refitted to any potential trend). Noise: Gaussian with the record's estimated noise sigma.
The real staged preprocessing (despike, arPLS with the frozen settings, masks, noise estimation) and the v2
descriptors and per-series OLS/WLS slopes are then run unchanged.

Scenarios - 7 potentials -0.6..0.0 V in 0.1 V steps, base signal as Stage 1:

1. null: no change;
2. translation: center moves +1.5 cm-1/V;
3. asymmetry: center parameter fixed, a varies linearly -0.15 -> +0.15;
4. two-component ratio: s = 6 cm-1, high-component fraction 0.3 -> 0.7 at fixed total area;
5. intensity: height x0.5 -> x1.5 with no other change.

Replicates: R = 50 noise realizations per scenario. Seeds: numpy `default_rng(20261013 + 1000*scenario + replicate)`.
Adaptive selections (maximum, runs, endpoint anchors) are recomputed for every realization.

Reported per scenario and descriptor: mean, SD and RMSE of the OLS slope and of the WLS slope against the
scenario's translation slope (0 except scenario 2); mean reported SE versus the empirical SD of the slopes;
refusal counts.

## Not part of this characterization

No 4AB slope is corrected or re-labelled with these numbers. No holdout is opened. Correlated noise, wavenumber
calibration error and between-sample variation are not simulated. Any later acceptance criterion requires a new,
separately frozen protocol version.
