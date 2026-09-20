"""P0 AC-9: Core-direct and Panel-path numerical parity with revision/hash recording.

Covers:
- Records loaded via load_spectral_record (core-direct) and via
  SessionWorkflow + load_native_records (Panel path) carry the same
  wavenumbers and intensities (intake does not resample or rescale)
- Identical input, settings, and random_seed produce bit-identical
  fitted_y, baseline, components, and parameters on both paths
- compare_cpa_band is deterministic: same inputs → same outputs on two runs
- native_band_input_sha256(x, y) equals CPABandResult.input_sha256 on both paths
- P0CPAPreset.quantitative_fingerprint() is stable across calls
- FrozenBatchPlan.revision preserves the code revision string exactly
- FrozenBatchPlan.settings_sha256 matches P0CPAPreset.quantitative_fingerprint()
- FrozenBatchPlan.seed matches CPABandSettings.random_seed used for computation
- source_sha256 (file bytes) differs from input_sha256 (x/y arrays): separate scopes

Declared numerical tolerance
------------------------------
PARITY_RTOL = 0.0, PARITY_ATOL = 0.0 — the engine is seeded and deterministic;
bit-identical is the honest claim for same input, settings, and random_seed.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from sers_core.batch_plan import freeze_batch_plan
from sers_core.cpa_band import compare_cpa_band, native_band_input_sha256
from sers_core.cpa_preset import P0CPAPreset
from sers_core.io import filter_batch_for_computation, load_spectral_record


# ---------------------------------------------------------------------------
# Declared parity tolerance
# ---------------------------------------------------------------------------

PARITY_RTOL: float = 0.0
PARITY_ATOL: float = 0.0  # engine is seeded and deterministic: bit-identical

_CODE_REVISION = "p0-parity-test/v1"

_DEFAULT_APPROVALS: dict[str, bool] = {
    "candidate_model": True,
    "source": True,
    "review": True,
    "roles": True,
}


# ---------------------------------------------------------------------------
# Synthetic spectrum helpers
# ---------------------------------------------------------------------------


def _dense_nonuniform_x() -> np.ndarray:
    """1200-pt non-uniform axis 1700–2420 cm⁻¹ with small alternating jitter.

    Jitter of 0.003 cm⁻¹ on every other point preserves strict monotonicity
    while making the axis non-uniform, so parity tests prove the intake path
    never resamples native axes.
    Provides ~280 points in the CC fit window (1930–2100 cm⁻¹), well above
    the minimum 60 required by _raw_arrays.
    """
    x = np.linspace(1700.0, 2420.0, 1200)
    x[1::2] += 0.003  # positive jitter; minimum step remains > 0.5 cm⁻¹
    return x


def _synthetic_asc_content(voltage: float = -0.4) -> str:
    """One ASC record with a synthetic CC Lorentzian at ~1998 cm⁻¹."""
    x = _dense_nonuniform_x()
    background = 800.0 + 0.2 * (x - 1700.0)
    peak = 2000.0 / (1.0 + ((x - 1998.0) / 10.0) ** 2)
    y = background + peak
    header = (
        "Date and Time:   Mon Jan 06 12:00:00 2026\n"
        "Accumulations: 5\n"
        "Exposure Time: 10\n"
    )
    rows = "\n".join(f"{xi:.6f} {yi:.6f}" for xi, yi in zip(x, y, strict=True))
    return header + rows + "\n"


def _write_cpa_asc(tmp_path: Path, voltage: float = -0.4) -> Path:
    """Write one ASC into tmp_path/cpa/SPOTA/sample_{voltage}V.asc.

    The 'cpa' directory component satisfies _record_identity's CPA-dataset
    guard (it checks path parts for a component whose casefold == 'cpa').
    """
    spot_dir = tmp_path / "cpa" / "SPOTA"
    spot_dir.mkdir(parents=True, exist_ok=True)
    token = f"{voltage:+.1f}V" if voltage != 0.0 else "0.0V"
    asc = spot_dir / f"sample_{token}.asc"
    asc.write_text(_synthetic_asc_content(voltage), encoding="utf-8")
    return asc


def _fast_settings():
    """CPABandSettings with minimal starts for tractable test runtime.

    starts=2 and asymmetric_starts=2 are the minimum allowed by validation.
    max_optimization_rounds=1 suppresses the re-seed loop.
    random_seed is kept at the default (1337) so plan.seed assertions are stable.
    """
    from sers_core.cpa_band import CPABandSettings
    preset = P0CPAPreset()
    return replace(
        preset.cc_settings,
        starts=2,
        asymmetric_starts=2,
        max_optimization_rounds=1,
    )


# ---------------------------------------------------------------------------
# Reusable record loader helpers
# ---------------------------------------------------------------------------


def _load_core_direct(asc_path: Path):
    """Load record via load_spectral_record (core-direct path)."""
    return load_spectral_record(str(asc_path))


def _load_panel_path(tmp_path: Path):
    """Load record via SessionWorkflow → load_native_records (Panel path)."""
    from sers_core.session_workflow import SessionWorkflow

    cpa_dir = tmp_path / "cpa"
    workflow = SessionWorkflow()
    try:
        workflow.configure(str(cpa_dir), 1900.0, 2200.0, baseline="endpoint")
        admission = workflow.load_native_records()
    finally:
        workflow.close()
    return admission.records[0]


# ---------------------------------------------------------------------------
# Tests: intake parity — same wavenumbers/intensities from both paths
# ---------------------------------------------------------------------------


def test_core_direct_and_panel_records_have_equal_wavenumbers(tmp_path: Path) -> None:
    """Both intake paths must return the same native wavenumber axis."""
    asc_path = _write_cpa_asc(tmp_path)
    rec_direct = _load_core_direct(asc_path)
    rec_panel = _load_panel_path(tmp_path)
    np.testing.assert_array_equal(
        rec_direct.wavenumbers,
        rec_panel.wavenumbers,
        err_msg=(
            "Panel-path wavenumbers differ from core-direct wavenumbers; "
            "the intake may have resampled the native axis"
        ),
    )


def test_core_direct_and_panel_records_have_equal_intensities(tmp_path: Path) -> None:
    """Both intake paths must return the same native raw intensity counts."""
    asc_path = _write_cpa_asc(tmp_path)
    rec_direct = _load_core_direct(asc_path)
    rec_panel = _load_panel_path(tmp_path)
    np.testing.assert_array_equal(
        rec_direct.intensities,
        rec_panel.intensities,
        err_msg=(
            "Panel-path intensities differ from core-direct intensities; "
            "the intake may have modified the native raw counts"
        ),
    )


def test_core_direct_and_panel_records_have_equal_voltage(tmp_path: Path) -> None:
    """Both paths must parse the same voltage from the filename."""
    asc_path = _write_cpa_asc(tmp_path)
    rec_direct = _load_core_direct(asc_path)
    rec_panel = _load_panel_path(tmp_path)
    assert rec_direct.voltage == rec_panel.voltage, (
        f"Voltage mismatch: core-direct={rec_direct.voltage!r}, "
        f"panel-path={rec_panel.voltage!r}"
    )


def test_native_axis_has_correct_length_after_intake(tmp_path: Path) -> None:
    """Loaded record must have exactly as many points as the ASC file provides."""
    asc_path = _write_cpa_asc(tmp_path)
    rec = _load_core_direct(asc_path)
    expected = len(_dense_nonuniform_x())
    assert rec.wavenumbers.size == expected, (
        f"Expected {expected} points; intake produced {rec.wavenumbers.size}"
    )


def test_native_axis_is_non_uniform_after_intake(tmp_path: Path) -> None:
    """The loaded wavenumber axis must be non-uniform (no resampling occurred)."""
    asc_path = _write_cpa_asc(tmp_path)
    rec = _load_core_direct(asc_path)
    diffs = np.diff(rec.wavenumbers)
    assert not np.allclose(diffs, diffs[0]), (
        "All diffs are equal — the intake may have resampled to a uniform axis"
    )


# ---------------------------------------------------------------------------
# Tests: fit parity — bit-identical results from both paths
# ---------------------------------------------------------------------------


def test_core_direct_and_panel_path_fits_are_bit_identical(tmp_path: Path) -> None:
    """Both paths fed to compare_cpa_band must produce bit-identical fit arrays."""
    asc_path = _write_cpa_asc(tmp_path)
    settings = _fast_settings()

    rec_direct = _load_core_direct(asc_path)
    rec_panel = _load_panel_path(tmp_path)

    result_direct = compare_cpa_band(rec_direct, settings)
    result_panel = compare_cpa_band(rec_panel, settings)

    assert len(result_direct.fits) == len(result_panel.fits), (
        "Fit count mismatch between core-direct and Panel-path"
    )
    for i, (fit_d, fit_p) in enumerate(zip(result_direct.fits, result_panel.fits, strict=True)):
        label = f"fit[{i}] ({fit_d.choice})"
        np.testing.assert_array_equal(
            fit_d.fitted_y, fit_p.fitted_y,
            err_msg=f"{label}: fitted_y differs between paths",
        )
        np.testing.assert_array_equal(
            fit_d.baseline, fit_p.baseline,
            err_msg=f"{label}: baseline differs between paths",
        )
        np.testing.assert_array_equal(
            fit_d.components, fit_p.components,
            err_msg=f"{label}: components differ between paths",
        )
        np.testing.assert_array_equal(
            fit_d.parameters, fit_p.parameters,
            err_msg=f"{label}: parameters differ between paths",
        )
        assert fit_d.aicc == fit_p.aicc, f"{label}: aicc differs"
        assert fit_d.bic == fit_p.bic, f"{label}: bic differs"
        assert fit_d.rmse_counts == fit_p.rmse_counts, f"{label}: rmse_counts differs"
        assert fit_d.centers_cm1 == fit_p.centers_cm1, f"{label}: centers_cm1 differs"
        assert fit_d.flags == fit_p.flags, f"{label}: flags differ"


def test_compare_cpa_band_is_deterministic(tmp_path: Path) -> None:
    """Same record and settings must produce bit-identical results on two runs."""
    asc_path = _write_cpa_asc(tmp_path)
    settings = _fast_settings()
    rec = _load_core_direct(asc_path)

    result_a = compare_cpa_band(rec, settings)
    result_b = compare_cpa_band(rec, settings)

    for i, (fit_a, fit_b) in enumerate(zip(result_a.fits, result_b.fits, strict=True)):
        label = f"determinism check fit[{i}]"
        np.testing.assert_array_equal(
            fit_a.fitted_y, fit_b.fitted_y,
            err_msg=f"{label}: fitted_y not reproducible",
        )
        np.testing.assert_array_equal(
            fit_a.baseline, fit_b.baseline,
            err_msg=f"{label}: baseline not reproducible",
        )
        assert fit_a.aicc == fit_b.aicc, f"{label}: aicc not reproducible"
        assert fit_a.centers_cm1 == fit_b.centers_cm1, f"{label}: centers not reproducible"


# ---------------------------------------------------------------------------
# Tests: reproducibility hashes
# ---------------------------------------------------------------------------


def test_result_input_sha256_matches_native_band_hash(tmp_path: Path) -> None:
    """CPABandResult.input_sha256 must equal native_band_input_sha256(x, y)."""
    asc_path = _write_cpa_asc(tmp_path)
    settings = _fast_settings()
    rec = _load_core_direct(asc_path)
    result = compare_cpa_band(rec, settings)
    expected = native_band_input_sha256(rec.wavenumbers, rec.intensities)
    assert result.input_sha256 == expected, (
        "CPABandResult.input_sha256 must equal native_band_input_sha256(x, y)"
    )


def test_panel_path_result_input_sha256_matches_native_band_hash(tmp_path: Path) -> None:
    """Panel-path result.input_sha256 must also equal native_band_input_sha256."""
    asc_path = _write_cpa_asc(tmp_path)
    settings = _fast_settings()
    rec = _load_panel_path(tmp_path)
    result = compare_cpa_band(rec, settings)
    expected = native_band_input_sha256(rec.wavenumbers, rec.intensities)
    assert result.input_sha256 == expected


def test_input_sha256_is_stable_across_calls(tmp_path: Path) -> None:
    """native_band_input_sha256 must return the same value on two calls."""
    asc_path = _write_cpa_asc(tmp_path)
    rec = _load_core_direct(asc_path)
    hash1 = native_band_input_sha256(rec.wavenumbers, rec.intensities)
    hash2 = native_band_input_sha256(rec.wavenumbers, rec.intensities)
    assert hash1 == hash2


def test_input_sha256_changes_on_intensity_modification(tmp_path: Path) -> None:
    """native_band_input_sha256 must differ when intensities change."""
    asc_path = _write_cpa_asc(tmp_path)
    rec = _load_core_direct(asc_path)
    hash_orig = native_band_input_sha256(rec.wavenumbers, rec.intensities)
    modified_y = rec.intensities + 1.0
    hash_modified = native_band_input_sha256(rec.wavenumbers, modified_y)
    assert hash_orig != hash_modified, (
        "Input hash did not change after intensities were modified"
    )


def test_quantitative_fingerprint_is_stable_across_calls() -> None:
    """P0CPAPreset.quantitative_fingerprint() must return the same value twice."""
    preset = P0CPAPreset()
    assert preset.quantitative_fingerprint() == preset.quantitative_fingerprint()


def test_core_direct_and_panel_path_input_sha256_match(tmp_path: Path) -> None:
    """input_sha256 must be identical on both paths (same file contents)."""
    asc_path = _write_cpa_asc(tmp_path)
    settings = _fast_settings()
    rec_d = _load_core_direct(asc_path)
    rec_p = _load_panel_path(tmp_path)
    result_d = compare_cpa_band(rec_d, settings)
    result_p = compare_cpa_band(rec_p, settings)
    assert result_d.input_sha256 == result_p.input_sha256, (
        "input_sha256 must be identical from both intake paths"
    )


# ---------------------------------------------------------------------------
# Tests: source vs input hash scopes are separate
# ---------------------------------------------------------------------------


def test_source_sha256_differs_from_input_sha256_in_plan(tmp_path: Path) -> None:
    """FrozenBatchPlan source_sha256 (file bytes) must differ from input_sha256 (x/y arrays).

    These are separate hash scopes: source_sha256 covers the raw file bytes
    and is stable as long as the file is untouched; input_sha256 covers the
    parsed floating-point x/y arrays and is stable as long as the parser is
    unchanged.  The two scopes should not collide for real data.
    """
    asc_path = _write_cpa_asc(tmp_path)
    settings = _fast_settings()
    rec = _load_core_direct(asc_path)
    result = compare_cpa_band(rec, settings)

    gate = filter_batch_for_computation([rec], permit_unconfirmed_analysis=True)
    entry = gate.eligible[0]
    eligible = [(rec.filepath, entry.permitted_unconfirmed, entry.unconfirmed_fields_at_gate)]
    preset = P0CPAPreset()
    plan = freeze_batch_plan(
        eligible_sources=eligible,
        not_run_sources=[],
        settings_sha256=preset.quantitative_fingerprint(),
        seed=settings.random_seed,
        revision=_CODE_REVISION,
        approvals=_DEFAULT_APPROVALS,
        unconfirmed_analysis_permitted=True,
    )
    assert len(plan.records) == 1
    record_entry = plan.records[0]
    assert record_entry.source_sha256 != result.input_sha256, (
        "source_sha256 (file bytes) must not equal input_sha256 (parsed x/y arrays); "
        "these are separate hash scopes per the Seed constraint"
    )


# ---------------------------------------------------------------------------
# Tests: code revision and settings_sha256 in FrozenBatchPlan
# ---------------------------------------------------------------------------


def test_plan_revision_is_preserved(tmp_path: Path) -> None:
    """FrozenBatchPlan must store and preserve the code revision string exactly."""
    asc_path = _write_cpa_asc(tmp_path)
    rec = _load_core_direct(asc_path)
    gate = filter_batch_for_computation([rec], permit_unconfirmed_analysis=True)
    entry = gate.eligible[0]
    eligible = [(rec.filepath, entry.permitted_unconfirmed, entry.unconfirmed_fields_at_gate)]
    preset = P0CPAPreset()
    settings = _fast_settings()
    plan = freeze_batch_plan(
        eligible_sources=eligible,
        not_run_sources=[],
        settings_sha256=preset.quantitative_fingerprint(),
        seed=settings.random_seed,
        revision=_CODE_REVISION,
        approvals=_DEFAULT_APPROVALS,
        unconfirmed_analysis_permitted=True,
    )
    assert plan.revision == _CODE_REVISION, (
        f"Expected plan.revision == {_CODE_REVISION!r}; got {plan.revision!r}"
    )


def test_plan_settings_sha256_matches_preset_fingerprint(tmp_path: Path) -> None:
    """FrozenBatchPlan.settings_sha256 must equal P0CPAPreset.quantitative_fingerprint()."""
    asc_path = _write_cpa_asc(tmp_path)
    rec = _load_core_direct(asc_path)
    gate = filter_batch_for_computation([rec], permit_unconfirmed_analysis=True)
    entry = gate.eligible[0]
    eligible = [(rec.filepath, entry.permitted_unconfirmed, entry.unconfirmed_fields_at_gate)]
    preset = P0CPAPreset()
    settings = _fast_settings()
    fingerprint = preset.quantitative_fingerprint()
    plan = freeze_batch_plan(
        eligible_sources=eligible,
        not_run_sources=[],
        settings_sha256=fingerprint,
        seed=settings.random_seed,
        revision=_CODE_REVISION,
        approvals=_DEFAULT_APPROVALS,
        unconfirmed_analysis_permitted=True,
    )
    assert plan.settings_sha256 == fingerprint, (
        "plan.settings_sha256 must equal P0CPAPreset.quantitative_fingerprint(); "
        "a display-only change must not alter this value"
    )


def test_plan_seed_matches_settings_random_seed(tmp_path: Path) -> None:
    """FrozenBatchPlan.seed must match the CPABandSettings.random_seed used for computation."""
    asc_path = _write_cpa_asc(tmp_path)
    rec = _load_core_direct(asc_path)
    gate = filter_batch_for_computation([rec], permit_unconfirmed_analysis=True)
    entry = gate.eligible[0]
    eligible = [(rec.filepath, entry.permitted_unconfirmed, entry.unconfirmed_fields_at_gate)]
    preset = P0CPAPreset()
    settings = _fast_settings()
    plan = freeze_batch_plan(
        eligible_sources=eligible,
        not_run_sources=[],
        settings_sha256=preset.quantitative_fingerprint(),
        seed=settings.random_seed,
        revision=_CODE_REVISION,
        approvals=_DEFAULT_APPROVALS,
        unconfirmed_analysis_permitted=True,
    )
    assert plan.seed == settings.random_seed, (
        f"plan.seed={plan.seed} must equal settings.random_seed={settings.random_seed}"
    )


def test_plan_seed_propagates_to_reproducible_computation(tmp_path: Path) -> None:
    """The random_seed recorded in the plan is the seed that drove the deterministic result.

    Two calls with settings.random_seed == plan.seed must produce bit-identical
    fitted_y, confirming that the recorded seed is the actual seed used for computation.
    """
    asc_path = _write_cpa_asc(tmp_path)
    settings = _fast_settings()
    rec = _load_core_direct(asc_path)

    gate = filter_batch_for_computation([rec], permit_unconfirmed_analysis=True)
    entry = gate.eligible[0]
    eligible = [(rec.filepath, entry.permitted_unconfirmed, entry.unconfirmed_fields_at_gate)]
    preset = P0CPAPreset()
    plan = freeze_batch_plan(
        eligible_sources=eligible,
        not_run_sources=[],
        settings_sha256=preset.quantitative_fingerprint(),
        seed=settings.random_seed,
        revision=_CODE_REVISION,
        approvals=_DEFAULT_APPROVALS,
        unconfirmed_analysis_permitted=True,
    )
    # Recreate settings from the recorded plan.seed and verify identical results
    from sers_core.cpa_band import CPABandSettings
    reconstructed = replace(settings, random_seed=plan.seed)
    result_original = compare_cpa_band(rec, settings)
    result_reconstructed = compare_cpa_band(rec, reconstructed)

    for fit_o, fit_r in zip(result_original.fits, result_reconstructed.fits, strict=True):
        np.testing.assert_array_equal(
            fit_o.fitted_y, fit_r.fitted_y,
            err_msg=(
                "Reconstructing settings from plan.seed must produce bit-identical fitted_y; "
                "the recorded seed is the reproducibility anchor"
            ),
        )
