"""Native-grid validation fixtures; these numbers are not scientific criteria."""
from dataclasses import replace
from hashlib import sha256
import json

import numpy as np
import pytest

from sers_core.publication_estimands import ProjectionDesign, SlopeTarget, WeightDefinition


def _protocol():
    from sers_core.stark_validation_protocol import (
        FrozenStarkProtocol, NativeGrid, TruthScenario, ValidationSplit,
    )
    ids = tuple(f"record-{index}" for index in range(5))
    u = (-0.5, -0.25, 0.0, 0.25, 0.5)
    design = ProjectionDesign(ids, u, (True,) * 5,
        (("region", "a" * 64, "pseudo_voigt_1", "peak", "component", "spot"),),
        "b" * 64, planned_potentials_unavailable_reason="unknown")
    weight = WeightDefinition("fixed_predeclared", "equal original record precision", ids,
        tuple(tuple(float(i == j) for j in range(5)) for i in range(5)),
        declaration_id=sha256(b"fixture declaration before results").hexdigest())
    target = SlopeTarget("design_projection", "observed records", "component_peak_maximum",
        "component", design, None, None, (-0.5, 0.5), 0.0, weight,
        (("reference_scale", "unknown"), ("ir_convention", "unknown")))
    x = (2210.0, 2211.2, 2213.8, 2217.0, 2220.1, 2222.8, 2225.0,
         2227.1, 2230.5, 2234.0, 2238.7, 2241.0)
    grids = tuple(NativeGrid(record_id, x, sha256(record_id.encode()).hexdigest()) for record_id in ids)
    isolated = TruthScenario("isolated", "isolated_symmetric_null", 2225.0, 0.0, 0.0,
        5.0, 30.0, "exact_voigt", 0.2)
    challenge = TruthScenario("overlap", "null_shape_drift", 2225.0, 0.0, 0.0,
        5.0, 30.0, "pseudo_voigt", 0.2, width_drift_per_v=0.3,
        asymmetry_drift_per_v=0.2, fraction_drift_per_v=0.3,
        secondary_separation_cm1=4.0, secondary_height_ratio=0.5)
    curved = TruthScenario("curved", "recovery", 2225.0, 4.0, 6.0,
        5.0, 30.0, "pearson_vii_m2", 0.2, baseline_coefficients=(10.0, 1.0, 2.0))
    splits = (ValidationSplit("development", 11, 2, "dev-producer"),
        ValidationSplit("spectrum_interval_final", 12, 2, "spectrum-producer"),
        ValidationSplit("hierarchy_final", 13, 2, None))
    return FrozenStarkProtocol(target, grids, (isolated, challenge, curved), splits)


def test_unknown_criteria_are_characterization_and_roundtrip_is_strict():
    from sers_core.stark_validation_protocol import FrozenStarkProtocol
    protocol = _protocol()
    assert protocol.mode == "characterize"
    assert "delta_min_cm1_per_v" in protocol.unset_criteria
    payload = json.loads(json.dumps(protocol.to_dict(), allow_nan=False))
    assert FrozenStarkProtocol.from_dict(payload) == protocol
    payload["criteria"]["delta_min_cm1_per_v"] = 0.2
    with pytest.raises(ValueError, match="hash|content|protocol_id"):
        FrozenStarkProtocol.from_dict(payload)


def test_criteria_or_producer_change_invalidates_validation_identity():
    from sers_core.stark_validation_protocol import ValidationCriteria
    protocol = _protocol()
    changed = replace(protocol, criteria=ValidationCriteria(delta_min_cm1_per_v=0.2))
    assert changed.protocol_id != protocol.protocol_id
    assert changed.validation_id("spectrum_interval_final") != protocol.validation_id("spectrum_interval_final")
    splits = tuple(replace(split, producer_id="revised-spectrum") if split.scope == "spectrum_interval_final"
        else split for split in protocol.splits)
    revised = replace(protocol, splits=splits)
    assert revised.validation_id("spectrum_interval_final") != protocol.validation_id("spectrum_interval_final")
    with pytest.raises(ValueError, match="producer"):
        protocol.validation_id("hierarchy_final")


def test_native_grids_truth_and_seed_are_reproducible():
    from sers_core.stark_validation_protocol import generate_stark_trials
    protocol = _protocol()
    first = generate_stark_trials(protocol, "development")
    second = generate_stark_trials(protocol, "development")
    assert len(first) == 6
    assert len({trial.trial_id for trial in first}) == 6
    for left, right in zip(first, second, strict=True):
        assert left.trial_id == right.trial_id
        for index, (x, y) in enumerate(zip(left.x, left.y, strict=True)):
            np.testing.assert_array_equal(x, protocol.grids[index].x_cm1)
            np.testing.assert_array_equal(y, right.y[index])
            assert not x.flags.writeable and not y.flags.writeable
    for trial in first:
        if trial.scenario_id == "curved":
            assert trial.fixed_target_slope == pytest.approx(4.0, abs=1e-10)
        else:
            np.testing.assert_array_equal(trial.centers_cm1, np.full(5, 2225.0))
            assert trial.fixed_target_slope == pytest.approx(0.0, abs=1e-10)
    final = generate_stark_trials(protocol, "spectrum_interval_final")
    assert {trial.trial_id for trial in first}.isdisjoint(trial.trial_id for trial in final)
    assert not np.array_equal(first[0].y[0], final[0].y[0])


def test_duplicate_truth_and_reused_split_seed_are_rejected():
    protocol = _protocol()
    with pytest.raises(ValueError, match="[Dd]uplicate|unique"):
        replace(protocol, scenarios=(*protocol.scenarios, protocol.scenarios[0]))
    with pytest.raises(ValueError, match="seed|distinct"):
        replace(protocol, splits=(protocol.splits[0], replace(protocol.splits[1], seed=11), protocol.splits[2]))
    with pytest.raises(ValueError, match="isolated|control"):
        replace(protocol, scenarios=protocol.scenarios[1:])


def test_isolated_symmetric_width_change_keeps_component_center_fixed():
    from sers_core.stark_validation_protocol import generate_stark_trials
    protocol = _protocol()
    isolated = replace(protocol.scenarios[0], width_drift_per_v=0.3)
    protocol = replace(protocol, scenarios=(isolated, *protocol.scenarios[1:]))
    trial = generate_stark_trials(protocol, "development")[0]
    np.testing.assert_array_equal(trial.centers_cm1, np.full(5, isolated.center_cm1))
    np.testing.assert_allclose(trial.widths_cm1,
        isolated.fwhm_cm1 * (1 + 0.3 * np.asarray(protocol.target.design.potentials_v)))
    assert np.ptp(trial.widths_cm1) > 0
    assert trial.fixed_target_slope == pytest.approx(0.0, abs=1e-10)
    for change in ({"asymmetry": 0.1}, {"asymmetry_drift_per_v": 0.1},
        {"shape": "pseudo_voigt", "fraction_drift_per_v": 0.1},
        {"secondary_separation_cm1": 4.0, "secondary_height_ratio": 0.5},
        {"slope_cm1_per_v": 1.0}):
        with pytest.raises(ValueError, match="control|center"):
            replace(isolated, **change)


def test_missing_predictions_remain_in_denominator_and_no_interval_is_unavailable():
    from sers_core.stark_validation_protocol import TrialOutcome, summarize_trial_outcomes
    summary = summarize_trial_outcomes(tuple(f"trial-{i}" for i in range(1000)),
        tuple(TrialOutcome(f"trial-{i}", True, 0.0, (-1.0, 1.0), 0.0 if i < 855 else 2.0)
            for i in range(900)))
    assert summary["n_trials"] == 1000
    assert summary["n_fit_success"] == 900
    assert summary["n_interval"] == 900
    assert summary["n_covered"] == 855
    assert summary["interval_availability"]["value"] == 0.9
    assert summary["conditional_coverage"]["value"] == 0.95
    assert summary["success_and_coverage"]["value"] == 0.855
    assert summary["conditional_coverage"]["denominator"] == 900
    assert summary["conditional_coverage"]["mcse"] == pytest.approx(np.sqrt(.95 * .05 / 900))
    empty = summarize_trial_outcomes(("a", "b"), ())
    assert empty["conditional_coverage"]["value"] is None
    assert empty["conditional_coverage"]["mcse"] is None
    assert empty["n_missing_prediction"] == 2


def test_immutable_corpus_binds_exact_assets_and_cannot_overwrite(tmp_path):
    from sers_core.stark_validation_protocol import prepare_stark_validation_corpus
    protocol = _protocol()
    first = prepare_stark_validation_corpus(tmp_path / "first", protocol, "development")
    second = prepare_stark_validation_corpus(tmp_path / "second", protocol, "development")
    manifest = json.loads((first / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["mode"] == "characterize"
    assert manifest["corpus_id"] == protocol.corpus_id("development")
    assert {path.name: sha256(path.read_bytes()).hexdigest() for path in first.iterdir()} == {
        path.name: sha256(path.read_bytes()).hexdigest() for path in second.iterdir()}
    for name, digest in manifest["asset_sha256"].items():
        assert sha256((first / name).read_bytes()).hexdigest() == digest
    with pytest.raises(ValueError, match="exists"):
        prepare_stark_validation_corpus(tmp_path / "first", protocol, "development")


def test_missing_fixed_weight_never_becomes_identity_weight():
    from sers_core.stark_validation_protocol import generate_stark_trials
    protocol = _protocol()
    target = replace(protocol.target, fixed_weight=None,
        unknown_reasons=(*protocol.target.unknown_reasons, ("fixed_weight", "not declared")))
    protocol = replace(protocol, target=target)
    assert "fixed_weight" in protocol.unset_criteria
    assert all(trial.fixed_target_slope is None for trial in generate_stark_trials(protocol, "development"))


def test_final_exposure_blocks_reusing_seed_after_method_or_criteria_change():
    from sers_core.stark_validation_protocol import assert_fresh_final_validation, ValidationCriteria
    protocol = _protocol()
    changed = replace(protocol, criteria=ValidationCriteria(delta_min_cm1_per_v=0.2))
    with pytest.raises(ValueError, match="held-out seed"):
        assert_fresh_final_validation(protocol, changed, "spectrum_interval_final")
    changed = replace(changed, splits=tuple(replace(split, seed=25)
        if split.scope == "spectrum_interval_final" else split for split in changed.splits))
    assert_fresh_final_validation(protocol, changed, "spectrum_interval_final")


def test_low_interval_availability_and_mc_precision_are_distinct():
    from sers_core.stark_validation_protocol import TrialOutcome, summarize_trial_outcomes
    outcomes = tuple(TrialOutcome(f"{i}", True, 0.0, (-1.0, 1.0), 0.0 if i < 9 else 2.0) for i in range(10))
    summary = summarize_trial_outcomes(tuple(f"{i}" for i in range(1000)), outcomes, maximum_mcse=0.02)
    assert summary["interval_availability"]["value"] == 0.01
    assert summary["conditional_coverage"]["value"] == 0.9
    assert summary["conditional_coverage"]["precision_status"] == "not_met"
    assert summary["interval_availability"]["precision_status"] == "met"


def test_paired_results_expose_common_subset_and_whole_design_failures():
    from sers_core.stark_validation_protocol import TrialOutcome, compare_paired_outcomes
    left = (TrialOutcome("a", True, 0.0, None, 0.0), TrialOutcome("b", True, 1.0, None, 0.0))
    right = (TrialOutcome("b", True, 2.0, None, 0.0), TrialOutcome("c", True, 3.0, None, 0.0))
    result = compare_paired_outcomes(("a", "b", "c", "d"), left, right)
    assert result["common_estimate_trial_ids"] == ["b"]
    assert result["mean_paired_difference"] == 1.0
    assert result["left"]["fit_failure_fraction"]["value"] == 0.5
    assert result["right"]["fit_failure_fraction"]["value"] == 0.5


def test_hierarchy_truth_requires_explicit_synthetic_structure():
    from sers_core.stark_validation_protocol import generate_stark_trials
    protocol = _protocol()
    varied = replace(protocol.scenarios[2], electrode_slope_sd=1.0, spot_slope_sd=0.5)
    with pytest.raises(ValueError, match="electrode|Electrode"):
        replace(protocol, scenarios=(*protocol.scenarios[:2], varied))
    protocol = replace(protocol, scenarios=(*protocol.scenarios[:2], varied),
        electrode_ids=("e",) * 5, spot_ids=("s",) * 5)
    trial = next(item for item in generate_stark_trials(protocol, "development") if item.scenario_id == "curved")
    u = np.asarray(protocol.target.design.potentials_v)
    residual = trial.centers_cm1 - (2225.0 + 4.0 * u + 6.0 * u**2)
    np.testing.assert_allclose(residual, u * (residual[-1] / u[-1]), atol=1e-12)
