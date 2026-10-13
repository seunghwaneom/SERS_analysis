from __future__ import annotations

import csv
import json
import math
from dataclasses import asdict, replace

import pytest

from sers_core.background_sensitivity_types import RecordTrialResult
from sers_core.shape_sensitivity_reporting import (
    build_shape_sensitivity_payload,
    delta_category,
    region_scores,
    render_shape_summary_markdown,
    score_and_compare_shape_trials,
    spot_scores,
    write_csv,
)
from sers_core.shape_sensitivity_types import (
    ComponentSlope,
    ShapeChoice,
    ShapeSensitivitySpec,
    ShapeTrial,
)

SPEC = ShapeSensitivitySpec()
SYM, ASYM = SPEC.families


def _trial(count=1, family=SYM, variant="shared", spot="S1", target=2000.0):
    records = 7
    shape_parameters = 2 if family == SYM else 3
    k = (
        2 * records * count + shape_parameters * count
        if variant == "shared"
        else 3 * records * count + (shape_parameters - 1) * count
        if variant == "width_free"
        else 3 * records * count + 2 * count
    )
    applicable = variant != "asymmetry_free" or family == ASYM
    n = 100 * records
    d = target - 2.0 * k * (k + 1) / (n - k - 1) - 2.0 * k
    return ShapeTrial(
        region_id="R1", spot_id=spot, choice=ShapeChoice(family, count, variant),
        status="ok" if applicable else "not_applicable",
        reason=None if applicable else "variant_not_applicable_to_family",
        n_points=n if applicable else 0, k_total=k if applicable else 0,
        chi2=1000.0 if applicable else None,
        neg2_log_likelihood=d if applicable else None,
        repeat_convergence_confirmed=True if applicable else None,
        records=tuple(
            RecordTrialResult(
                record_id=f"{spot}/r{index}", voltage=-0.1 * index,
                noise_sigma=1.0, n_points=100,
                centers_cm1=tuple(2210.0 + 10.0 * component for component in range(count)),
                heights=(10.0,) * count, fwhm_cm1=(3.0,) * count,
                band_area=100.0, band_centroid_cm1=2215.0,
                peak_max_over_sigma=10.0,
            )
            for index in range(records)
        ) if applicable else (),
        center_slopes=tuple(
            ComponentSlope(component, 0.0) for component in range(count)
        ) if applicable else (),
    )


def _grid(spots=("S1",)):
    return [
        _trial(count, family, variant, spot)
        for spot in spots for family in SPEC.families
        for count in SPEC.component_counts for variant in SPEC.variants
    ]


def _select(rows, **fields):
    return next(row for row in rows if all(row[key] == value for key, value in fields.items()))


def _replace_trial(trials, *, count=1, family=SYM, variant="width_free", spot=None, **updates):
    choice = ShapeChoice(family, count, variant)
    return [
        replace(trial, **updates)
        if trial.choice == choice and (spot is None or trial.spot_id == spot) else trial
        for trial in trials
    ]


def _comparison(trials):
    return _select(
        score_and_compare_shape_trials(trials)["comparisons"],
        family=SYM, component_count=1, variant="width_free", record_id="S1/r0",
    )


@pytest.mark.parametrize(
    ("family", "variant", "count", "k"),
    [(SYM, "shared", 1, 112), (SYM, "width_free", 1, 154),
     (ASYM, "shared", 2, 238), (ASYM, "width_free", 2, 322),
     (ASYM, "asymmetry_free", 2, 322)],
)
def test_region_pools_k_d_and_n_across_seven_spots(family, variant, count, k):
    trials = _grid(tuple(f"S{index}" for index in range(7)))
    score = _select(region_scores(trials), family=family, variant=variant, component_count=count)
    d = sum(
        trial.neg2_log_likelihood for trial in trials
        if trial.choice == ShapeChoice(family, count, variant)
    )
    assert score["k_total"] == k
    assert score["n_points"] == 4900
    assert score["neg2_log_likelihood"] == pytest.approx(d)
    assert score["chi2"] == 7000.0
    assert score["aic"] == pytest.approx(d + 2 * k)
    assert score["aicc"] == pytest.approx(d + 2 * k + 2 * k * (k + 1) / (4900 - k - 1))
    assert score["bic"] == pytest.approx(d + k * math.log(4900))
    summed_aicc = sum(
        row["aicc"] for row in spot_scores(trials)
        if row["family"] == family and row["variant"] == variant
        and row["component_count"] == count
    )
    assert score["aicc"] != pytest.approx(summed_aicc)


def test_aicc_at_n_equal_k_plus_one_is_null_with_reason():
    trial = _trial()
    score = _select(
        spot_scores([replace(trial, n_points=trial.k_total + 1)]),
        family=SYM, component_count=1, variant="shared",
    )
    assert score["aicc"] is None
    assert score["aicc_reason"] == "n_not_greater_than_k_plus_one"
    assert math.isfinite(score["aic"]) and math.isfinite(score["bic"])


@pytest.mark.parametrize(
    ("value", "category"),
    [(-10.0, "strong_shared"), (-2.0, "favor_shared"), (0.0, "unresolved"),
     (2.0, "favor_relaxed"), (10.0, "strong_relaxed")],
)
def test_shape_category_inclusive_edges(value, category):
    assert delta_category(value) == category
    trials = [
        _trial(
            count, family, variant,
            target=2000.0 - value if variant == "width_free" else 2000.0,
        )
        for family in SPEC.families for count in SPEC.component_counts
        for variant in SPEC.variants
    ]
    delta = _select(
        score_and_compare_shape_trials(trials)["deltas"]["shape"],
        scope="spot", family=SYM, component_count=1, variant="width_free",
    )["delta_shape"]
    assert delta["value"] == value
    assert delta["category"] == category


@pytest.mark.parametrize("value", [None, math.nan, math.inf, -math.inf])
def test_non_finite_delta_has_no_category(value):
    assert delta_category(value) is None


def _grid_with_count_deltas(values):
    return [
        _trial(
            count, family, variant,
            target=2000.0 + values[variant] if count == 1 else 2000.0,
        )
        for family in SPEC.families for count in SPEC.component_counts
        for variant in SPEC.variants
    ]


@pytest.mark.parametrize("difference", [-10.0, 10.0])
def test_count_change_flags_at_exactly_ten(difference):
    result = score_and_compare_shape_trials(_grid_with_count_deltas(
        {"shared": 0.0, "width_free": difference, "asymmetry_free": difference},
    ))
    for row in result["deltas"]["count_changes"]:
        assert row["delta_count_change"] == difference
        assert row["count_change_flag"] and row["count_category_change"]
    assert result["sensitivity_observation"] == "flagged"


def test_both_unresolved_count_categories_never_flag():
    result = score_and_compare_shape_trials(_grid_with_count_deltas(
        {"shared": -1.0, "width_free": 0.0, "asymmetry_free": 1.0},
    ))
    for row in result["deltas"]["count_changes"]:
        assert not row["count_category_change"] and not row["count_change_flag"]
    assert not result["flags"]
    assert result["sensitivity_observation"] == "no_flag_on_computable_quantities"


def test_asymmetry_count_uses_asymmetric_only_shared_control():
    trials = [
        _trial(
            count, family, variant,
            target=1900.0 if count == 1 and family == SYM
            else 1990.0 if count == 1 else 2000.0,
        )
        for family in SPEC.families for count in SPEC.component_counts
        for variant in SPEC.variants
    ]
    result = score_and_compare_shape_trials(trials)
    shared = _select(result["deltas"]["by_variant"], scope="spot", variant="shared")
    relaxed = _select(result["deltas"]["by_variant"], scope="spot", variant="asymmetry_free")
    assert shared["delta_count"]["value"] == -100.0
    assert relaxed["delta_count"]["value"] == -10.0
    assert relaxed["shared_delta_count"]["value"] == -10.0
    assert relaxed["family_scope"] == "asymmetric_only"
    assert not _select(
        result["deltas"]["count_changes"], scope="spot", variant="asymmetry_free",
    )["count_change_flag"]


def test_count_family_minimum_is_selected_after_region_pooling():
    trials = [
        _trial(
            count, family, variant, spot,
            target=1900.0 if count == 1 and ((spot == "S1") == (family == SYM))
            else 2200.0,
        )
        for spot in ("S1", "S2") for family in SPEC.families
        for count in SPEC.component_counts for variant in SPEC.variants
    ]
    result = score_and_compare_shape_trials(trials)
    count = _select(result["deltas"]["by_variant"], scope="region", variant="width_free")
    candidates = [
        row["aicc"] for row in result["region_scores"]
        if row["component_count"] == 1 and row["variant"] == "width_free"
    ]
    assert count["a_by_k"]["1"]["value"] == min(candidates)
    assert count["a_by_k"]["1"]["value"] != pytest.approx(3800.0)


@pytest.mark.parametrize(("change", "flag"), [(0.49, False), (0.5, True), (-0.5, True)])
def test_center_change_at_inclusive_half_wavenumber(change, flag):
    records = tuple(
        replace(record, centers_cm1=(2210.0 + change,))
        for record in _trial(variant="width_free").records
    )
    row = _comparison(_replace_trial(_grid(), records=records))
    assert row["components"][0]["center_change_cm1"]["flag"] is flag


@pytest.mark.parametrize(
    ("height", "area", "height_flag", "area_flag"),
    [(12.49, 109.99, False, False), (12.5, 110.0, True, True),
     (7.5, 90.0, True, True)],
)
def test_height_and_area_relative_inclusive_edges(height, area, height_flag, area_flag):
    records = tuple(
        replace(record, heights=(height,), band_area=area)
        for record in _trial(variant="width_free").records
    )
    row = _comparison(_replace_trial(_grid(), records=records))
    assert row["components"][0]["height_relative_change"]["flag"] is height_flag
    assert row["band_area_relative_change"]["flag"] is area_flag


@pytest.mark.parametrize("variant", ["shared", "width_free"])
def test_component_identity_must_be_verified_on_both_sides(variant):
    row = _comparison(_replace_trial(_grid(), variant=variant, identity_ambiguous=True))
    for name in ("center_change_cm1", "height_relative_change"):
        metric = row["components"][0][name]
        assert metric["reason"] == "identity_unverified"
        assert metric["status"] == "not_evaluable"
        assert metric["value"] is None and not metric["flag"]
    assert row["band_area_relative_change"]["status"] == "ok"


@pytest.mark.parametrize("variant", ["shared", "width_free"])
@pytest.mark.parametrize(("sigma", "reason"), [(2.0, None), (2.01, "weak_signal")])
def test_signal_to_noise_gate_on_each_side_includes_three(variant, sigma, reason):
    records = tuple(
        replace(record, heights=(6.0,), noise_sigma=sigma)
        for record in _trial(variant=variant).records
    )
    row = _comparison(_replace_trial(_grid(), variant=variant, records=records))
    for name in ("center_change_cm1", "height_relative_change"):
        assert row["components"][0][name]["reason"] == reason


@pytest.mark.parametrize(
    ("area", "snr", "flag"),
    [(100.0, 3.0, True), (0.0, 3.0, False), (100.0, 2.99, False)],
)
def test_centroid_requires_positive_areas_and_signal(area, snr, flag):
    records = tuple(
        replace(record, band_area=area, peak_max_over_sigma=snr, band_centroid_cm1=2215.5)
        for record in _trial(variant="width_free").records
    )
    row = _comparison(_replace_trial(_grid(), records=records))
    assert row["band_centroid_change_cm1"]["flag"] is flag
    assert row["band_centroid_change_cm1"]["reason"] == (None if flag else "weak_signal")


def test_area_only_requires_positive_shared_area_not_identity_or_peak_signal():
    records = tuple(
        replace(record, band_area=110.0, peak_max_over_sigma=0.0)
        for record in _trial(variant="width_free").records
    )
    row = _comparison(_replace_trial(_grid(), records=records, identity_ambiguous=True))
    assert row["band_area_relative_change"]["flag"]
    assert row["band_centroid_change_cm1"]["reason"] == "weak_signal"
    records = tuple(replace(record, band_area=0.0) for record in _trial().records)
    row = _comparison(_replace_trial(_grid(), variant="shared", records=records))
    assert row["band_area_relative_change"]["reason"] == "weak_signal"


def test_not_applicable_symmetric_asymmetry_rows_do_not_make_region_incomplete():
    result = score_and_compare_shape_trials(_grid(("S1", "S2")))
    assert result["assessment_completeness"] == "complete"
    assert result["sensitivity_observation"] == "no_flag_on_computable_quantities"
    for row in result["region_scores"]:
        if row["family"] == SYM and row["variant"] == "asymmetry_free":
            assert row["status"] == "not_applicable"
            assert row["failing_spot_ids"] == []
        else:
            assert row["status"] == "ok"
    applicable_only = [
        trial for trial in _grid()
        if not (trial.choice.family == SYM and trial.choice.variant == "asymmetry_free")
    ]
    assert score_and_compare_shape_trials(applicable_only)["assessment_completeness"] == "complete"


@pytest.mark.parametrize("status", ["failed", "not_applicable"])
def test_failed_or_incorrectly_inapplicable_trial_prevents_partial_pooling(status):
    trials = _replace_trial(
        _grid(("S1", "S2")), count=2, family=ASYM, variant="asymmetry_free",
        spot="S2", status=status, reason="synthetic_failure",
    )
    result = score_and_compare_shape_trials(trials)
    score = _select(
        result["region_scores"], family=ASYM, component_count=2, variant="asymmetry_free",
    )
    assert score["status"] == "incomplete"
    assert score["failing_spot_ids"] == ["S2"]
    assert all(score[name] is None for name in ("n_points", "k_total", "neg2_log_likelihood", "aicc"))
    assert result["assessment_completeness"] == "partial_failure"
    assert result["sensitivity_observation"] != "no_flag_on_computable_quantities"


def test_missing_trial_is_incomplete_and_record_comparisons_are_not_evaluable():
    trials = [trial for trial in _grid() if trial.choice != ShapeChoice(SYM, 1, "width_free")]
    result = score_and_compare_shape_trials(trials)
    assert result["assessment_completeness"] == "partial_failure"
    row = _select(result["comparisons"], family=SYM, component_count=1, variant="width_free")
    assert row["components"][0]["center_change_cm1"]["reason"] == "incomplete_trial"
    assert row["band_area_relative_change"]["reason"] == "incomplete_trial"


@pytest.mark.parametrize(
    ("shared_chi2", "increase", "flag"),
    [(1000.0, 0.0005, False), (1000.0, 0.002, True),
     (0.1, 0.0000005, False), (0.1, 0.000002, True)],
)
def test_nested_audit_detects_violations_with_frozen_tolerance(shared_chi2, increase, flag):
    trials = _replace_trial(_grid(), variant="shared", chi2=shared_chi2)
    trials = _replace_trial(trials, chi2=shared_chi2 + increase)
    result = score_and_compare_shape_trials(trials)
    audit = _select(result["nested_audit"], family=SYM, component_count=1, variant="width_free")
    assert audit["tolerance"] == 1e-6 * max(1.0, shared_chi2)
    assert audit["nested_objective_violation"] is flag
    assert any(row["code"] == "nested_objective_violation" for row in result["flags"]) is flag


def test_slopes_report_shared_variant_and_difference_without_flag():
    trials = _replace_trial(_grid(), variant="shared", center_slopes=(ComponentSlope(0, -2.0),))
    trials = _replace_trial(trials, center_slopes=(ComponentSlope(0, 100.0),))
    result = score_and_compare_shape_trials(trials)
    row = _select(result["slopes"], family=SYM, component_count=1, variant="width_free")
    assert row["shared_slope_cm1_per_v"] == -2.0
    assert row["variant_slope_cm1_per_v"] == 100.0
    assert row["difference_cm1_per_v"] == 102.0
    assert row["diagnostic_only"] and not result["flags"]


def test_status_axes_separate_provisional_failure_and_observation():
    result = score_and_compare_shape_trials(
        _replace_trial(_grid(), repeat_convergence_confirmed=False),
    )
    assert result["assessment_completeness"] == "provisional_optimization"
    assert result["sensitivity_observation"] == "no_flag_on_computable_quantities"
    records = tuple(
        replace(record, centers_cm1=(2210.5,)) for record in _trial(variant="width_free").records
    )
    trials = _replace_trial(_grid(), records=records, repeat_convergence_confirmed=False)
    trials = _replace_trial(trials, family=ASYM, count=2, status="failed")
    result = score_and_compare_shape_trials(trials)
    assert result["assessment_completeness"] == "partial_failure"
    assert result["sensitivity_observation"] == "flagged"
    result = score_and_compare_shape_trials([])
    assert result["assessment_completeness"] == "partial_failure"
    assert result["sensitivity_observation"] == "not_evaluable"


def test_payload_is_finite_sorted_and_preserves_spec_and_trials():
    trials = _grid()
    trials[0] = replace(
        trials[0], neg2_log_likelihood=math.nan, chi2=math.inf,
        records=(replace(trials[0].records[0], band_area=-math.inf),),
        center_slopes=(ComponentSlope(0, math.nan),),
    )
    payload = build_shape_sensitivity_payload(trials, provenance={"z": math.nan, "a": "source"})
    encoded = json.dumps(payload, allow_nan=False)
    assert "NaN" not in encoded and "Infinity" not in encoded
    assert payload["trials"][0]["neg2_log_likelihood"] is None
    assert payload["trials"][0]["neg2_log_likelihood_reason"] == "non_finite"
    assert payload["trials"][0]["center_slopes"][0]["slope_cm1_per_v"] is None
    assert payload["spec"] == json.loads(json.dumps(asdict(SPEC)))
    assert len(payload["trials"]) == len(trials)
    assert list(payload) == sorted(payload)
    assert list(payload["spec"]) == sorted(payload["spec"])
    assert not payload["inference_allowed"] and not payload["eta_relaxation_tested"]
    assert payload["background_mode"] == "none"


def test_csv_exports_model_and_record_rows_with_no_overwrite(tmp_path):
    trials = _grid(("S1", "S2"))
    payload = build_shape_sensitivity_payload(trials)
    destination = write_csv(tmp_path / "models.csv", payload["model_comparison"])
    with destination.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 36
    for row in rows:
        if row["variant"] == "shared" or row["family"] == SYM and row["variant"] == "asymmetry_free":
            continue
        expected = _select(
            payload["deltas"]["shape"], scope=row["scope"], region_id=row["region_id"],
            spot_id=row["spot_id"] or None, family=row["family"],
            component_count=int(row["component_count"]), variant=row["variant"],
        )
        assert float(row["delta_shape"]) == expected["delta_shape"]["value"]
    destination = write_csv(tmp_path / "records.csv", payload["record_diagnostics"])
    with destination.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == sum(len(trial.records) for trial in trials)
    assert json.loads(rows[0]["centers_cm1"]) == [2210.0]
    with pytest.raises(FileExistsError):
        write_csv(destination, payload["record_diagnostics"])


def test_duplicate_trial_identity_is_rejected():
    trial = _trial()
    with pytest.raises(ValueError, match="Duplicate"):
        build_shape_sensitivity_payload([trial, trial])


def test_summary_renders_every_status_without_pinning_prose():
    for trials in (
        _grid(), _replace_trial(_grid(), repeat_convergence_confirmed=False),
        _replace_trial(_grid(), identity_ambiguous=True),
        _replace_trial(_grid(), status="failed"),
    ):
        assert isinstance(render_shape_summary_markdown(build_shape_sensitivity_payload(trials)), str)
