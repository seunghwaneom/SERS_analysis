from __future__ import annotations

import csv
import json
import math
from dataclasses import asdict, replace

import pytest

from sers_core.background_sensitivity_reporting import (
    build_sensitivity_payload,
    delta_category,
    region_scores,
    render_summary_markdown,
    score_and_compare_trials,
    spot_scores,
    write_csv,
)
from sers_core.background_sensitivity_types import (
    CouplingDiagnostics,
    RecordTrialResult,
    SensitivityChoice,
    SensitivitySpec,
    SpotTrial,
)

SPEC = SensitivitySpec()
SYM, ASYM = SPEC.families


def _trial(count=1, family=SYM, mode="none", spot="S1", records=7, aicc=None):
    family = None if count == 0 else family
    local = 2 * records * count
    shared = (2 if family == SYM else 3) * count
    background = SPEC.background_modes.index(mode) * records
    k = local + shared + background
    n = 100 * records
    target = (
        {0: 2500.0, 1: 2000.0, 2: 2000.5}[count]
        + (2.0 if family == ASYM else 0.0)
        - 5.0 * SPEC.background_modes.index(mode)
        if aicc is None else aicc
    )
    d = target - 2.0 * k * (k + 1) / (n - k - 1) - 2.0 * k
    return SpotTrial(
        region_id="R1", spot_id=spot,
        choice=SensitivityChoice(count, family, mode), status="ok", reason=None,
        n_points=n, k_peak_local=local, k_peak_shared=shared, k_background=background,
        chi2=d - 100.0, neg2_log_likelihood=d,
        repeat_convergence_confirmed=True,
        coupling=CouplingDiagnostics(False, 100.0, 0.9),
        records=tuple(
            RecordTrialResult(
                record_id=f"{spot}/r{index}", voltage=-0.1 * index,
                noise_sigma=1.0, n_points=100,
                centers_cm1=tuple(2210.0 + 10.0 * component for component in range(count)),
                heights=(10.0,) * count, fwhm_cm1=(3.0,) * count,
                background_b0=0.0, background_b1_per_cm1=0.0,
                background_z_offset=0.0, background_z_span=0.0, background_z_rms=0.0,
                band_area=100.0 if count else 0.0,
                band_centroid_cm1=2215.0 if count else None,
                peak_max_over_sigma=10.0 if count else 0.0,
            )
            for index in range(records)
        ),
    )


def _grid(spots=("S1",)):
    return [
        _trial(count, family, mode, spot)
        for spot in spots
        for count in SPEC.component_counts
        for family in ((None,) if count == 0 else SPEC.families)
        for mode in SPEC.background_modes
    ]


def _select(rows, **fields):
    return next(row for row in rows if all(row[key] == value for key, value in fields.items()))


def _replace_trial(trials, *, count=1, family=SYM, mode="linear", **updates):
    return [
        replace(trial, **updates)
        if trial.choice == SensitivityChoice(count, family, mode) else trial
        for trial in trials
    ]


def _comparison(trials, *, count=1, family=SYM, mode="linear"):
    return _select(
        score_and_compare_trials(trials)["comparisons"],
        comparison_kind="same_model", component_count=count,
        family=family, background_mode=mode, record_id="S1/r0",
    )


@pytest.mark.parametrize(
    ("count", "family", "expected"),
    [(0, None, (0, 7, 14)), (1, SYM, (16, 23, 30)), (1, ASYM, (17, 24, 31)),
     (2, SYM, (32, 39, 46)), (2, ASYM, (34, 41, 48))],
)
def test_seven_record_parameter_count_table(count, family, expected):
    scores = spot_scores(_grid())
    actual = tuple(
        _select(scores, component_count=count, family=family, background_mode=mode)["k_total"]
        for mode in SPEC.background_modes
    )
    assert actual == expected
    assert all(row["n_points"] == 700 for row in scores)


@pytest.mark.parametrize(("mode", "k"), [("none", 238), ("constant", 287), ("linear", 336)])
def test_region_pools_likelihood_points_and_nominal_parameters(mode, k):
    trials = _grid(tuple(f"S{index}" for index in range(7)))
    pooled = _select(
        region_scores(trials), component_count=2, family=ASYM, background_mode=mode,
    )
    d = sum(
        trial.neg2_log_likelihood for trial in trials
        if trial.choice == SensitivityChoice(2, ASYM, mode)
    )
    assert pooled["k_total"] == k
    assert pooled["n_points"] == 4900
    assert pooled["neg2_log_likelihood"] == pytest.approx(d)
    assert pooled["aic"] == pytest.approx(d + 2 * k)
    assert pooled["aicc"] == pytest.approx(d + 2 * k + 2 * k * (k + 1) / (4900 - k - 1))
    assert pooled["bic"] == pytest.approx(d + k * math.log(4900))
    summed_aicc = sum(
        row["aicc"] for row in spot_scores(trials)
        if row["component_count"] == 2 and row["family"] == ASYM and row["background_mode"] == mode
    )
    assert pooled["aicc"] != pytest.approx(summed_aicc)


def test_family_minimum_is_selected_after_region_pooling():
    trials = [
        _trial(count, family, mode, spot, aicc=target)
        for spot in ("S1", "S2")
        for count in SPEC.component_counts
        for family in ((None,) if count == 0 else SPEC.families)
        for mode in SPEC.background_modes
        for target in (
            1900.0 if count == 1 and ((spot == "S1") == (family == SYM)) else 2200.0,
        )
    ]
    result = score_and_compare_trials(trials)
    actual = _select(result["deltas"]["by_background"], scope="region", background_mode="none")
    pooled_candidates = [
        row["aicc"] for row in result["region_scores"]
        if row["component_count"] == 1 and row["background_mode"] == "none"
    ]
    assert actual["a_by_k"]["1"]["value"] == min(pooled_candidates)
    assert actual["a_by_k"]["1"]["value"] != pytest.approx(3800.0)


def test_aicc_is_null_with_reason_at_n_equal_k_plus_one():
    trial = _trial()
    score = _select(
        spot_scores([replace(trial, n_points=trial.k_total + 1)]),
        component_count=1, family=SYM, background_mode="none",
    )
    assert score["aicc"] is None
    assert score["aicc_reason"] == "n_not_greater_than_k_plus_one"
    assert math.isfinite(score["aic"]) and math.isfinite(score["bic"])


@pytest.mark.parametrize(
    ("value", "expected"),
    [(-10.0, "strong_K1"), (-2.0, "favor_K1"), (0.0, "unresolved"),
     (2.0, "favor_K2"), (10.0, "strong_K2")],
)
def test_inclusive_category_edges(value, expected):
    assert delta_category(value) == expected
    assert delta_category(value, negative="K0", positive="nonzero") == (
        expected.replace("K1", "K0").replace("K2", "nonzero")
    )


@pytest.mark.parametrize("value", [None, math.nan, math.inf, -math.inf])
def test_missing_delta_has_no_category(value):
    assert delta_category(value) is None


def _grid_with_count_deltas(values):
    return [
        _trial(
            count, family, mode,
            aicc=2000.0 + values[SPEC.background_modes.index(mode)] if count == 1
            else 2000.0 if count == 2 else 2500.0,
        )
        for count in SPEC.component_counts
        for family in ((None,) if count == 0 else SPEC.families)
        for mode in SPEC.background_modes
    ]


def test_both_unresolved_never_flag_category_change():
    result = score_and_compare_trials(_grid_with_count_deltas((-1.0, 0.0, 1.0)))
    for row in result["deltas"]["count_changes"]:
        assert not row["count_category_change"]
        assert not row["count_range_flag"]
    assert result["sensitivity_observation"] == "no_flag_on_computable_quantities"


def test_count_range_flags_at_exactly_ten():
    result = score_and_compare_trials(_grid_with_count_deltas((0.0, 5.0, 10.0)))
    for row in result["deltas"]["count_changes"]:
        assert row["delta_count_range"] == 10.0
        assert row["count_range_flag"]
        assert row["count_category_change"]
    assert result["sensitivity_observation"] == "flagged"


@pytest.mark.parametrize(("change", "flag"), [(0.49, False), (0.5, True)])
def test_center_change_inclusive_threshold(change, flag):
    trial = _trial(mode="linear")
    records = tuple(replace(record, centers_cm1=(2210.0 + change,)) for record in trial.records)
    row = _comparison(_replace_trial(_grid(), records=records))
    assert row["components"][0]["center_change_cm1"]["flag"] is flag


@pytest.mark.parametrize(
    ("height", "area", "height_flag", "area_flag"),
    [(12.49, 109.99, False, False), (12.5, 110.0, True, True),
     (7.5, 90.0, True, True)],
)
def test_relative_height_and_area_edges(height, area, height_flag, area_flag):
    trial = _trial(mode="linear")
    records = tuple(replace(record, heights=(height,), band_area=area) for record in trial.records)
    row = _comparison(_replace_trial(_grid(), records=records))
    assert row["components"][0]["height_relative_change"]["flag"] is height_flag
    assert row["band_area_relative_change"]["flag"] is area_flag


@pytest.mark.parametrize(("side", "reason"), [("control", "weak_signal"), ("alternative", "weak_signal")])
def test_weak_component_on_either_side_is_not_evaluable(side, reason):
    mode = "none" if side == "control" else "linear"
    trial = _trial(mode=mode)
    records = tuple(replace(record, heights=(2.99,)) for record in trial.records)
    result = _comparison(_replace_trial(_grid(), mode=mode, records=records))
    for name in ("center_change_cm1", "height_relative_change"):
        quantity = result["components"][0][name]
        assert quantity["status"] == "not_evaluable" and quantity["reason"] == reason
        assert quantity["value"] is None and not quantity["flag"]


@pytest.mark.parametrize("mode", ["none", "linear"])
def test_identity_ambiguity_on_either_side_is_not_evaluable(mode):
    result = _comparison(_replace_trial(_grid(), mode=mode, identity_ambiguous=True))
    assert result["components"][0]["center_change_cm1"]["reason"] == "identity_unverified"
    assert result["components"][0]["height_relative_change"]["reason"] == "identity_unverified"
    assert result["band_area_relative_change"]["status"] == "ok"


def test_signal_to_noise_gate_uses_each_record_sigma_and_includes_three():
    trial = _trial(mode="linear")
    records = tuple(replace(record, noise_sigma=2.0, heights=(6.0,)) for record in trial.records)
    row = _comparison(_replace_trial(_grid(), records=records))
    assert row["components"][0]["center_change_cm1"]["status"] == "ok"
    weak = tuple(replace(record, noise_sigma=2.01) for record in records)
    row = _comparison(_replace_trial(_grid(), records=weak))
    assert row["components"][0]["center_change_cm1"]["reason"] == "weak_signal"


@pytest.mark.parametrize(
    ("area", "snr", "status", "flag"),
    [(100.0, 3.0, "ok", True), (0.0, 3.0, "not_evaluable", False),
     (100.0, 2.99, "not_evaluable", False)],
)
def test_band_centroid_gate_and_inclusive_change(area, snr, status, flag):
    trial = _trial(mode="linear")
    records = tuple(replace(
        record, band_area=area, peak_max_over_sigma=snr, band_centroid_cm1=2215.5,
    ) for record in trial.records)
    row = _comparison(_replace_trial(_grid(), records=records))
    assert row["band_centroid_change_cm1"]["status"] == status
    assert row["band_centroid_change_cm1"]["flag"] is flag
    if status == "not_evaluable":
        assert row["band_centroid_change_cm1"]["reason"] == "weak_signal"


def test_area_requires_only_positive_control_area_not_component_identity_or_snr():
    trial = _trial(mode="linear")
    records = tuple(replace(record, band_area=110.0, peak_max_over_sigma=0.0) for record in trial.records)
    row = _comparison(_replace_trial(_grid(), records=records, identity_ambiguous=True))
    assert row["band_area_relative_change"]["flag"]
    assert row["band_centroid_change_cm1"]["reason"] == "weak_signal"
    control = _trial()
    zero_area = tuple(replace(record, band_area=0.0) for record in control.records)
    row = _comparison(_replace_trial(_grid(), mode="none", records=zero_area))
    assert row["band_area_relative_change"]["reason"] == "weak_signal"


@pytest.mark.parametrize("status", ["failed", "invalid_background_design", "not_run"])
def test_one_failed_spot_prevents_partial_pooling_and_never_reports_no_flag(status):
    trials = _grid(("S1", "S2"))
    failing = _trial(2, ASYM, "linear", "S2")
    trials = [
        replace(trial, status=status, reason="synthetic_failure") if trial == failing else trial
        for trial in trials
    ]
    result = score_and_compare_trials(trials)
    pooled = _select(result["region_scores"], family=ASYM, component_count=2, background_mode="linear")
    assert pooled["status"] == "incomplete"
    assert pooled["failing_spot_ids"] == ["S2"]
    assert all(pooled[name] is None for name in ("aicc", "n_points", "k_total", "neg2_log_likelihood"))
    assert result["assessment_completeness"] == "partial_failure"
    assert result["sensitivity_observation"] != "no_flag_on_computable_quantities"


def test_missing_trial_also_makes_region_incomplete():
    trials = [trial for trial in _grid() if trial.choice != SensitivityChoice(1, SYM, "linear")]
    result = score_and_compare_trials(trials)
    pooled = _select(result["region_scores"], family=SYM, component_count=1, background_mode="linear")
    assert pooled["failing_spot_ids"] == ["S1"]
    assert result["assessment_completeness"] == "partial_failure"
    assert result["sensitivity_observation"] == "not_evaluable"


@pytest.mark.parametrize(("increase", "flag"), [(0.0005, False), (0.002, True)])
def test_nested_objective_audit_uses_simpler_chi2_tolerance(increase, flag):
    trials = _replace_trial(_grid(), mode="constant", chi2=1000.0)
    trials = _replace_trial(trials, chi2=1000.0 + increase)
    result = score_and_compare_trials(trials)
    audit = _select(result["nested_audit"], family=SYM, component_count=1, background_mode="linear")
    assert audit["tolerance"] == 0.001
    assert audit["nested_objective_violation"] is flag
    assert any(row["code"] == "nested_objective_violation" for row in result["flags"]) is flag


@pytest.mark.parametrize(
    ("diagnostics", "flag"),
    [(CouplingDiagnostics(False, 1e6, 0.1), False),
     (CouplingDiagnostics(True, 100.0, 0.9), True),
     (CouplingDiagnostics(False, 1e6 + 1, 0.9), True),
     (CouplingDiagnostics(False, 100.0, 0.099), True)],
)
def test_coupling_uses_strict_condition_and_retained_edges(diagnostics, flag):
    result = score_and_compare_trials(_replace_trial(_grid(), coupling=diagnostics))
    row = _select(result["coupling"], family=SYM, component_count=1, background_mode="linear")
    assert row["flag"] is flag


@pytest.mark.parametrize(("rms", "span"), [(1.0, 0.0), (0.0, 2.0)])
def test_background_magnitude_is_inclusive_and_diagnostic_only(rms, span):
    trial = _trial(mode="linear")
    records = tuple(replace(
        record, background_z_rms=rms, background_z_span=span,
    ) for record in trial.records)
    result = score_and_compare_trials(_replace_trial(_grid(), records=records))
    row = _select(result["background_magnitude"], family=SYM, component_count=1, background_mode="linear")
    assert row["appreciable_fitted_background"] and row["diagnostic_only"]
    assert not result["flags"]
    assert result["sensitivity_observation"] == "no_flag_on_computable_quantities"


def test_complete_provisional_and_not_evaluable_status_axes():
    result = score_and_compare_trials(_grid())
    assert result["assessment_completeness"] == "complete"
    assert result["sensitivity_observation"] == "no_flag_on_computable_quantities"
    result = score_and_compare_trials(_replace_trial(_grid(), repeat_convergence_confirmed=False))
    assert result["assessment_completeness"] == "provisional_optimization"
    assert result["sensitivity_observation"] == "no_flag_on_computable_quantities"
    result = score_and_compare_trials(_replace_trial(_grid(), identity_ambiguous=True))
    assert result["assessment_completeness"] == "complete"
    assert result["sensitivity_observation"] == "not_evaluable"
    result = score_and_compare_trials([])
    assert result["sensitivity_observation"] == "not_evaluable"
    assert result["assessment_completeness"] == "partial_failure"


def test_flag_remains_observed_with_incomplete_or_provisional_assessment():
    trial = _trial(mode="linear")
    records = tuple(replace(record, centers_cm1=(2210.5,)) for record in trial.records)
    trials = _replace_trial(_grid(), records=records, repeat_convergence_confirmed=False)
    result = score_and_compare_trials(trials)
    assert result["sensitivity_observation"] == "flagged"
    assert result["assessment_completeness"] == "provisional_optimization"
    trials = _replace_trial(trials, count=2, family=ASYM, status="failed")
    result = score_and_compare_trials(trials)
    assert result["sensitivity_observation"] == "flagged"
    assert result["assessment_completeness"] == "partial_failure"


def test_payload_is_finite_sorted_and_preserves_every_trial():
    trials = _grid()
    broken = replace(
        trials[0], neg2_log_likelihood=math.nan, chi2=math.inf,
        records=(replace(trials[0].records[0], background_b0=-math.inf),),
    )
    trials[0] = broken
    payload = build_sensitivity_payload(trials, provenance={"z": math.nan, "a": "source"})
    encoded = json.dumps(payload, allow_nan=False)
    assert "NaN" not in encoded and "Infinity" not in encoded
    assert len(payload["trials"]) == len(trials)
    assert payload["trials"][0]["neg2_log_likelihood"] is None
    assert payload["trials"][0]["neg2_log_likelihood_reason"] == "non_finite"
    assert list(payload) == sorted(payload)
    assert payload["spec"] == json.loads(json.dumps(asdict(SPEC)))
    assert not payload["inference_allowed"]


def test_csv_has_one_model_row_per_scope_choice_and_one_record_row_per_record(tmp_path):
    trials = _grid(("S1", "S2"))
    payload = build_sensitivity_payload(trials)
    path = write_csv(tmp_path / "model_comparison.csv", payload["model_comparison"])
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 45
    delta_rows = payload["deltas"]["background"]
    for row in rows:
        expected = _select(
            delta_rows, scope=row["scope"], spot_id=row["spot_id"] or None,
            family=row["family"] or None, component_count=int(row["component_count"]),
            background_mode=row["background_mode"],
        )
        assert float(row["delta_background"]) == expected["delta_background"]["value"]
    path = write_csv(tmp_path / "record_diagnostics.csv", payload["record_diagnostics"])
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == sum(len(trial.records) for trial in trials)
    assert json.loads(rows[0]["centers_cm1"]) == []
    with pytest.raises(FileExistsError):
        write_csv(path, payload["record_diagnostics"])


def test_duplicate_trial_identity_is_rejected():
    trial = _trial()
    with pytest.raises(ValueError, match="Duplicate"):
        build_sensitivity_payload([trial, trial])


def test_summary_is_generated_for_each_status_without_testing_prose():
    for trials in (
        _grid(), _replace_trial(_grid(), repeat_convergence_confirmed=False),
        _replace_trial(_grid(), identity_ambiguous=True),
        _replace_trial(_grid(), status="failed"),
    ):
        payload = build_sensitivity_payload(trials)
        assert isinstance(render_summary_markdown(payload), str)
