from __future__ import annotations

from dataclasses import dataclass
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

import sers_core.potential_response_validation as validation
from sers_core.potential_response_uncertainty import sensitivity_helper

_RUNNER_SPEC = importlib.util.spec_from_file_location(
    "potential_validation_runner",
    Path(__file__).parents[1] / "scripts" / "run_potential_response_validation.py",
)
assert _RUNNER_SPEC is not None and _RUNNER_SPEC.loader is not None
_RUNNER = importlib.util.module_from_spec(_RUNNER_SPEC)
_RUNNER_SPEC.loader.exec_module(_RUNNER)


@dataclass(frozen=True)
class _Settings:
    models: tuple[str, ...] = ("RS",)

    def to_dict(self) -> dict[str, object]:
        return {"models": list(self.models)}


def _record(
    voltage: float, *, record_id: str | None = None, source: str = "synthetic"
) -> dict[str, object]:
    row: dict[str, object] = {
        "voltage": voltage,
        "metadata": {"source_kind": source},
    }
    if record_id is not None:
        row["record_id"] = record_id
    return row


def _group(*records: dict[str, object]) -> dict[str, object]:
    return {"group_id": "synthetic-test", "records": list(records)}


def _truth(
    *rows: tuple[float, list[float]], ids: tuple[str, ...] | None = None
) -> list[dict[str, object]]:
    return [
        {
            "record_id": ids[index] if ids is not None else None,
            "voltage": voltage,
            "centers_cm1": centers,
        }
        for index, (voltage, centers) in enumerate(rows)
    ]


def _fit_payload(
    rows: list[dict[str, object]], *, model_id: str = "RS"
) -> dict[str, object]:
    return {"models": {model_id: {"records": rows, "flags": []}}}


def test_run_rejects_untagged_case_and_records_before_fit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    called = False

    def fail_fit(*_args: object, **_kwargs: object) -> object:
        nonlocal called
        called = True
        raise AssertionError("fit must not be reached")

    monkeypatch.setattr(validation, "fit_group", fail_fit)
    case = {
        "group": _group(_record(0.0)),
        "settings": _Settings(),
        "truth_records": _truth((0.0, [1.0])),
    }
    with pytest.raises(ValueError, match="source_kind"):
        validation.run_validation_cases([case])
    assert called is False

    case["source_kind"] = "synthetic"
    case["group"] = _group({"voltage": 0.0, "metadata": {}})
    with pytest.raises(ValueError, match="metadata.source_kind"):
        validation.run_validation_cases([case])
    assert called is False


def test_run_rejects_measured_holdout_and_empty_or_nonmapping_records() -> None:
    base = {
        "source_kind": "synthetic",
        "group": _group(_record(0.0)),
        "settings": _Settings(),
        "truth_records": _truth((0.0, [1.0])),
    }
    measured = {**base, "holdout_access": "measured"}
    with pytest.raises(ValueError, match="measured/holdout"):
        validation.run_validation_cases([measured])

    empty = {**base, "group": {"records": []}}
    with pytest.raises(ValueError, match="non-empty"):
        validation.run_validation_cases([empty])

    nonmapping = {**base, "group": {"records": [None]}}
    with pytest.raises(ValueError, match="must be a mapping"):
        validation.run_validation_cases([nonmapping])


def test_direct_validate_requires_synthetic_source_kind() -> None:
    group = _group(_record(0.0))
    truth = _truth((0.0, [1.0]))
    with pytest.raises(TypeError):
        validation.validate_case(group, _Settings(), truth, scenario="direct")  # type: ignore[call-arg]
    with pytest.raises(ValueError, match="source_kind"):
        validation.validate_case(
            group,
            _Settings(),
            truth,
            scenario="direct",
            source_kind="measured",
        )


def test_model_choice_is_explicit_and_forwarded_before_fit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str | None] = []

    def fake_fit(group: object, settings: _Settings) -> dict[str, object]:
        calls.append(None)
        return {
            "models": {
                "RS": {"records": [], "flags": []},
                "E3": {"records": [], "flags": []},
            },
            "records": group.get("records", []),  # type: ignore[union-attr]
        }

    monkeypatch.setattr(validation, "fit_group", fake_fit)
    monkeypatch.setattr(
        validation,
        "enrich_result",
        lambda payload, _settings: {"diagnostics": {}},
    )
    base = {
        "source_kind": "synthetic",
        "group": _group(_record(0.0)),
        "settings": _Settings(("RS", "E3")),
        "truth_records": _truth((0.0, [1.0])),
    }
    with pytest.raises(ValueError, match="model_id"):
        validation.run_validation_cases([base])
    assert calls == []

    invalid = {**base, "model_id": "not-configured"}
    with pytest.raises(ValueError, match="unavailable"):
        validation.run_validation_cases([invalid])
    assert calls == []

    selected = {**base, "model_id": "E3"}
    result = validation.run_validation_cases([selected])
    assert result["results"][0]["score"]["model_id"] == "E3"
    assert calls == [None]


def test_score_matches_retained_coordinates_for_missing_middle_or_end() -> None:
    fit_rows = [
        {"record_id": "r0", "voltage": 0.0, "centers_cm1": [100.0]},
        {"record_id": "r2", "voltage": 2.0, "centers_cm1": [102.0]},
    ]
    truth = _truth(
        (0.0, [100.0]), (1.0, [101.0]), (2.0, [102.0]), ids=("r0", "r1", "r2")
    )
    score = validation.score_case("missing-middle", truth, _fit_payload(fit_rows))
    assert score["matched_pairs"] == [
        {"record_id": "r0", "voltage": 0.0, "truth_voltage": 0.0, "fit_voltage": 0.0},
        {"record_id": "r2", "voltage": 2.0, "truth_voltage": 2.0, "fit_voltage": 2.0},
    ]
    assert score["slope_voltage_delta"] == 2.0
    assert score["matched_pair_count"] == 2
    assert score["matched_pair_denominator"] == 3
    assert score["slope_pair_denominator"] == 1

    end_score = validation.score_case(
        "missing-end",
        truth,
        _fit_payload(
            [fit_rows[0], {"record_id": "r1", "voltage": 1.0, "centers_cm1": [101.0]}]
        ),
    )
    assert end_score["slope_voltage_delta"] == 1.0


def test_score_preserves_nonfinite_component_identity() -> None:
    fit_rows = [
        {"record_id": "r0", "voltage": 0.0, "centers_cm1": [100.0, np.nan, 300.0]},
        {"record_id": "r1", "voltage": 1.0, "centers_cm1": [101.0, 201.0, 301.0]},
    ]
    truth = _truth(
        (0.0, [100.0, 200.0, 300.0]),
        (1.0, [101.0, 201.0, 301.0]),
        ids=("r0", "r1"),
    )
    score = validation.score_case("nonfinite-component", truth, _fit_payload(fit_rows))
    assert score["spectral_error"] == 0.0
    assert score["spectral_error_denominator"] == 5
    assert score["slope_error_denominator"] == 2
    assert "not reindexed" in score["detection"]["component_identity_note"]


def test_score_excludes_ambiguous_voltage_pairs() -> None:
    fitted = [
        {"voltage": 0.0, "centers_cm1": [100.0]},
        {"voltage": 0.0, "centers_cm1": [101.0]},
    ]
    truth = _truth((0.0, [100.0]))
    score = validation.score_case("ambiguous-voltage", truth, _fit_payload(fitted))
    assert score["matched_pair_count"] == 0
    assert score["matching"]["ambiguous_pair_count"] == 1
    assert score["spectral_error"] is None


def test_runner_scenario_construction_and_manual_protocol_contract() -> None:
    redistribution = _RUNNER._scenario_truth("redistribution", 1.0)
    expected_p = 1.0 / (1.0 + np.exp(-(np.log(2.0) + 0.7)))
    assert redistribution["fractions"] == pytest.approx(
        [expected_p * 0.5, expected_p * 0.5, 1.0 - expected_p]
    )
    both = _RUNNER._scenario_truth("both", 1.0)
    assert both["cc_center_shifts"] == pytest.approx([1.2, 1.2, -0.8])
    assert both["width_scale"] == 1.0
    overlap = _RUNNER._scenario_truth("overlap", 1.0)
    assert overlap["width_add"] == pytest.approx(2.2)
    assert overlap["cc_center_shifts"] == [0.0, 0.0, 0.0]
    width = _RUNNER._scenario_truth("width", 1.0)
    assert width["width_scale"] == pytest.approx(np.exp(0.04))
    settings = _RUNNER._settings(seed=1, mode="pilot", model_id="RS_W")
    assert settings.models == ("RS_W",)
    assert settings.window_cm1 == (1700.0, 2400.0)
    assert settings.cc_window_cm1 == (1900.0, 2080.0)
    cn = next(band for band in settings.bands if band.role_id == "CN")
    assert cn.bounds_cm1 == (2210.0, 2260.0)
    assert cn.origin == "manual"
    assert "no chemical assignment" in cn.rationale.casefold()


def test_full_mode_sensitivity_clips_bounds_and_retains_validation_failures() -> None:
    settings = _RUNNER._settings(seed=1, mode="full", model_id="RS")

    def fake_fit(
        _group: object, variant_settings: object, cancel_check: object = None
    ) -> dict[str, object]:
        return {
            "window_cm1": list(variant_settings.window_cm1),
            "bands": {
                band.role: list(band.bounds_cm1) for band in variant_settings.bands
            },
        }

    result = sensitivity_helper(
        {},
        settings,
        fit_callable=fake_fit,
        knot_spacings_cm1=(-1.0, 150.0),
        baseline_penalties=(),
        model_id="RS",
    )
    variants = {row["variant"]: row for row in result["variants"]}

    invalid = variants["knot_spacing_-1"]
    assert invalid["status"] == "failed"
    assert "knot_spacing_cm1 must be positive" in invalid["reason"]
    assert "FrozenInstanceError" not in invalid["reason"]
    assert variants["knot_spacing_150"]["status"] == "available"

    expanded = variants["bounds_plus_minus_50"]
    assert expanded["status"] == "available"
    assert expanded["payload"]["window_cm1"] == [1700.0, 2400.0]
    audit = expanded["bounds_audit"]
    assert audit["measurement_window_cm1"] == [1700.0, 2400.0]
    by_role = {row["role"]: row for row in audit["bands"]}
    assert by_role["CC_high"] == {
        "role": "CC_high",
        "candidate_id": "synthetic-cc-high",
        "role_window": "cc_window_cm1",
        "role_window_cm1": [1900.0, 2080.0],
        "requested_bounds_cm1": [1990.0, 2130.0],
        "effective_bounds_cm1": [1990.0, 2080.0],
        "clipped": True,
    }
    assert expanded["payload"]["bands"]["CC_high"] == [1990.0, 2080.0]
    original = next(band for band in settings.bands if band.role == "CC_high")
    assert original.bounds_cm1 == (2040.0, 2080.0)


def test_runner_generates_endpoint_preserving_native_index_gaps() -> None:
    group, settings, truth = _RUNNER._synthetic_case("shift", seed=7, mode="smoke")
    assert settings.window_cm1 == (1700.0, 2400.0)
    assert all(
        row["record_id"] == target["record_id"]
        for row, target in zip(group["records"], truth["truth"])
    )
    for row in group["records"]:
        x = np.asarray(row["x"], dtype=float)
        native = np.asarray(row["native_indices"], dtype=int)
        assert x[0] == pytest.approx(1700.0)
        assert x[-1] == pytest.approx(2400.0)
        assert np.any(np.diff(native) > 1)
        assert row["metadata"]["source_kind"] == "synthetic"


def test_runner_budgets_reject_nonpositive_and_boolean_overrides() -> None:
    assert _RUNNER._resolve_budgets("pilot") == {
        "max_nfev": 1200,
        "starts": 2,
        "noise_max_iterations": 6,
    }
    assert _RUNNER._resolve_budgets("full") == {
        "max_nfev": 2400,
        "starts": 3,
        "noise_max_iterations": 8,
    }
    for kwargs in (
        {"max_nfev": True},
        {"starts": 0},
        {"noise_max_iterations": 1.5},
    ):
        with pytest.raises(ValueError, match="positive"):
            _RUNNER._resolve_budgets("pilot", **kwargs)


def test_runner_score_delegates_selected_model_and_truth_ids(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observed: dict[str, object] = {}

    def fake_score(
        scenario: str, truth: object, fitted: object, *, model_id: str
    ) -> dict[str, object]:
        observed.update(
            {
                "scenario": scenario,
                "truth": truth,
                "fitted": fitted,
                "model_id": model_id,
            }
        )
        return {"status": "available", "model_id": model_id}

    monkeypatch.setattr(_RUNNER, "_canonical_score_case", fake_score)
    truth_rows = [{"record_id": "r0", "voltage": 0.0}]
    result = _RUNNER._score_case(
        "delegated", {"truth": truth_rows}, {"models": {"E3": {}}}, model_id="E3"
    )
    assert result["model_id"] == "E3"
    assert observed["truth"] == truth_rows
    assert observed["model_id"] == "E3"


def test_runner_atomic_resume_and_numeric_status_counts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_RUNNER, "_code_hashes", lambda: {"runner": "stable"})
    monkeypatch.setattr(
        _RUNNER,
        "_environment_provenance",
        lambda: {"python": "test", "numpy": "test", "scipy": "test"},
    )

    def fake_run_case(
        scenario: str, *, seed: int, mode: str, **kwargs: object
    ) -> dict[str, object]:
        settings = _RUNNER._settings(
            seed=seed,
            mode=mode,
            model_id="RS",
            max_nfev=kwargs["max_nfev"],
            starts=kwargs["starts"],
            noise_max_iterations=kwargs["noise_max_iterations"],
        )
        fit = {
            "models": {
                "RS": {
                    "optimizer": {"converged": True},
                    "noise": {"converged": True},
                }
            }
        }
        return {
            "case_id": f"{scenario}-{seed}",
            "scenario": scenario,
            "seed": seed,
            "model_id": "RS",
            "settings": settings.to_dict(),
            "settings_sha256": _RUNNER._hash(settings.to_dict()),
            "fit": fit,
            "execution_status": "executed",
        }

    monkeypatch.setattr(_RUNNER, "_run_case", fake_run_case)
    output = tmp_path / "validation"
    first = _RUNNER.run_potential_response_validation(
        output, mode="smoke", scenarios=["redistribution"]
    )
    assert first["n_executed_cases"] == 1
    assert first["n_numerically_converged_cases"] == 1
    assert first["n_qualified_cases"] == 1
    summary_path = output / "summary.json"
    summary_bytes = summary_path.read_bytes()
    summary_mtime = summary_path.stat().st_mtime_ns
    resumed = _RUNNER.run_potential_response_validation(
        output, mode="smoke", scenarios=["redistribution"], resume=True
    )
    assert resumed == first
    assert summary_path.read_bytes() == summary_bytes
    assert summary_path.stat().st_mtime_ns == summary_mtime

    receipt_path = output / "receipts" / "000-redistribution.json"
    tampered = json.loads(receipt_path.read_text(encoding="utf-8"))
    tampered["case"]["scenario"] = "tampered"
    receipt_path.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ValueError, match="receipt|resume guard"):
        _RUNNER.run_potential_response_validation(
            output, mode="smoke", scenarios=["redistribution"], resume=True
        )
