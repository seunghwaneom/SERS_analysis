"""Bootstrap and injection draws follow spectral content, not payload order.

Group ids and record ids carry absolute paths and file names, so the order in
which groups and records reach the resampler is not lab metadata.  These tests
permute and relabel the payload and require every group/record to receive the
same perturbation it would have received in the original order.
"""

from __future__ import annotations

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from sers_core.potential_response_uncertainty import (
    injection_recovery,
    moving_block_bootstrap,
)

_VOLTAGES = (-0.2, 0.0, 0.2)


def _record(group_index: int, record_index: int, voltage: float, *, prefix: str) -> dict:
    x = np.linspace(1980.0, 2060.0, 40)
    fitted = 10.0 + record_index + 0.5 * group_index + 0.0 * x
    phase = 0.31 + 0.07 * record_index + 0.05 * group_index
    residual = np.sin(phase * np.arange(x.size)) + 0.1 * np.cos(1.7 * np.arange(x.size))
    native = np.arange(x.size)
    return {
        "record_id": f"{prefix}/SPOT {'AB'[group_index]}/PhCN {voltage:+.1f}V.asc",
        "voltage": voltage,
        "x": x.tolist(),
        "y": (fitted + residual).tolist(),
        "fitted": fitted.tolist(),
        "residual": residual.tolist(),
        "native_indices": native.tolist(),
        "components": [np.zeros_like(x).tolist()],
        "eta": [0.5],
    }


def _group(group_index: int, *, prefix: str) -> dict:
    records = [
        _record(group_index, record_index, voltage, prefix=prefix)
        for record_index, voltage in enumerate(_VOLTAGES)
    ]
    model = {
        "status": "converged",
        "flags": [],
        "records": records,
        "optimizer": {"converged": True},
        "noise": {"converged": True},
    }
    return {
        # Path-derived labels: they differ between the two layouts below.
        "group_id": f"{prefix}-group-{'AB'[group_index]}",
        "identity": {"spot_label": f"SPOT {'AB'[group_index]}", "metal": "Ag"},
        "models": {"R": model},
    }


def _payload(*, prefix: str = "D:/data", group_order=(0, 1), record_order=(0, 1, 2)) -> dict:
    groups = []
    for group_index in group_order:
        group = _group(group_index, prefix=prefix)
        records = group["models"]["R"]["records"]
        group["models"]["R"]["records"] = [records[index] for index in record_order]
        groups.append(group)
    return {"groups": groups}


def _capturing_fit(captures: list[dict]):
    def fit(group, settings, cancel_check=None):
        captures.append(
            {
                "spot": group["identity"]["spot_label"],
                "y": {
                    f"{record['voltage']:+.2f}": np.asarray(record["y"], dtype=float)
                    for record in group["records"]
                },
            }
        )
        return {
            "models": {
                "R": {
                    "status": "converged",
                    "flags": [],
                    "records": deepcopy(group["records"]),
                    "optimizer": {"converged": True},
                    "noise": {"converged": True},
                }
            }
        }

    return fit


def _observables_by_voltage(_group, _model_id, model, _settings):
    return {
        "by_voltage": {
            f"{record['voltage']:+.2f}": {
                "mean": float(np.mean(record["y"])),
                "sd": float(np.std(record["y"])),
            }
            for record in model["records"]
        }
    }


def _per_spot(captures: list[dict]) -> dict[str, list[dict[str, np.ndarray]]]:
    output: dict[str, list[dict[str, np.ndarray]]] = {}
    for item in captures:
        output.setdefault(item["spot"], []).append(item["y"])
    return output


def _assert_same_draws(left: list[dict[str, np.ndarray]], right: list[dict[str, np.ndarray]]) -> None:
    assert len(left) == len(right)
    for first, second in zip(left, right):
        assert first.keys() == second.keys()
        for voltage in first:
            np.testing.assert_array_equal(first[voltage], second[voltage])


def _run_bootstrap(payload: dict, *, seed: int, shared: bool, monkeypatch) -> tuple[dict, list[dict]]:
    monkeypatch.setattr(
        "sers_core.potential_response_uncertainty.derive_model_observables",
        _observables_by_voltage,
    )
    captures: list[dict] = []
    ledger = moving_block_bootstrap(
        payload,
        SimpleNamespace(seed=3, models=("R",)),
        n_replicates=3,
        block_size=4,
        seed=seed,
        shared_across_voltages=shared,
        model_id="R",
        fit_callable=_capturing_fit(captures),
    )
    return ledger, captures


def _rows_by_spot(ledger: dict, payload: dict) -> list[dict[str, object]]:
    spot_of = {group["group_id"]: group["identity"]["spot_label"] for group in payload["groups"]}
    return [
        {spot_of[row["group_id"]]: row["observables"] for row in replicate["rows"]}
        for replicate in ledger["replicates"]
    ]


@pytest.mark.parametrize("shared", [False, True])
def test_bootstrap_group_draws_do_not_depend_on_group_order_or_location(shared, monkeypatch):
    original = _payload(prefix="C:/lab/run", group_order=(0, 1))
    moved = _payload(prefix="E:/backup/elsewhere/run", group_order=(1, 0))

    first_ledger, first = _run_bootstrap(original, seed=11, shared=shared, monkeypatch=monkeypatch)
    second_ledger, second = _run_bootstrap(moved, seed=11, shared=shared, monkeypatch=monkeypatch)

    first_by_spot, second_by_spot = _per_spot(first), _per_spot(second)
    assert first_by_spot.keys() == second_by_spot.keys() == {"SPOT A", "SPOT B"}
    for spot in first_by_spot:
        _assert_same_draws(first_by_spot[spot], second_by_spot[spot])
    assert _rows_by_spot(first_ledger, original) == _rows_by_spot(second_ledger, moved)


def test_bootstrap_record_draws_do_not_depend_on_file_name_order(monkeypatch):
    original = _payload(prefix="C:/lab/run", record_order=(0, 1, 2))
    renamed = _payload(prefix="C:/lab/run", record_order=(2, 0, 1))
    for group in renamed["groups"]:
        for record in group["models"]["R"]["records"]:
            record["record_id"] = record["record_id"].replace("PhCN", "1 PhCN")

    _first_ledger, first = _run_bootstrap(original, seed=11, shared=False, monkeypatch=monkeypatch)
    _second_ledger, second = _run_bootstrap(renamed, seed=11, shared=False, monkeypatch=monkeypatch)

    first_by_spot, second_by_spot = _per_spot(first), _per_spot(second)
    for spot in first_by_spot:
        _assert_same_draws(first_by_spot[spot], second_by_spot[spot])


def test_bootstrap_streams_stay_seeded_and_replicate_specific(monkeypatch):
    payload = _payload()
    _ledger, first = _run_bootstrap(payload, seed=11, shared=False, monkeypatch=monkeypatch)
    _ledger, repeat = _run_bootstrap(deepcopy(payload), seed=11, shared=False, monkeypatch=monkeypatch)
    _ledger, other = _run_bootstrap(deepcopy(payload), seed=12, shared=False, monkeypatch=monkeypatch)

    first_by_spot, repeat_by_spot, other_by_spot = _per_spot(first), _per_spot(repeat), _per_spot(other)
    for spot in first_by_spot:
        _assert_same_draws(first_by_spot[spot], repeat_by_spot[spot])
        assert any(
            not np.array_equal(left[voltage], right[voltage])
            for left, right in zip(first_by_spot[spot], other_by_spot[spot])
            for voltage in left
        )
        replicate_draws = {draw["+0.00"].tobytes() for draw in first_by_spot[spot]}
        assert len(replicate_draws) == len(first_by_spot[spot])


def test_bootstrap_equal_content_records_still_receive_independent_draws(monkeypatch):
    payload = _payload(group_order=(0,))
    records = payload["groups"][0]["models"]["R"]["records"]
    duplicate = deepcopy(records[1])
    duplicate["record_id"] = duplicate["record_id"] + ".copy"
    records.append(duplicate)
    captures: list[dict] = []

    def fit(group, settings, cancel_check=None):
        captures.append([np.asarray(record["y"]) for record in group["records"]])
        return {"models": {}}

    moving_block_bootstrap(
        payload,
        SimpleNamespace(seed=3, models=("R",)),
        n_replicates=2,
        block_size=4,
        seed=11,
        shared_across_voltages=False,
        model_id="R",
        fit_callable=fit,
    )
    assert captures
    for draw in captures:
        assert not np.array_equal(draw[1], draw[3])


def test_bootstrap_ledger_records_content_keyed_seed_derivation(monkeypatch):
    from sers_core.potential_response_uncertainty import BOOTSTRAP_SEED_DERIVATION

    ledger, _captures = _run_bootstrap(_payload(), seed=11, shared=False, monkeypatch=monkeypatch)
    assert ledger["seed_derivation"] == BOOTSTRAP_SEED_DERIVATION


def _injection_settings() -> SimpleNamespace:
    return SimpleNamespace(
        bands=({"role": "CC_low", "candidate_id": "cand-1", "bounds_cm1": (2010.0, 2030.0)},),
        eta=0.5,
        seed=5,
        models=("R",),
    )


def _run_injection(group: dict, *, seed: int, area_grid=(0.0, 2.0), center_grid=(2015.0, 2020.0)):
    captures: list[dict[str, np.ndarray]] = []

    def fit(injected, settings, cancel_check=None):
        captures.append(
            {
                f"{record['voltage']:+.2f}": np.asarray(record["y"], dtype=float)
                for record in injected["records"]
            }
        )
        return {
            "models": {
                "R": {
                    "status": "converged",
                    "flags": [],
                    "records": [],
                    "optimizer": {"converged": True},
                    "noise": {"converged": True},
                }
            }
        }

    result = injection_recovery(
        group,
        _injection_settings(),
        center_grid=center_grid,
        width_grid=(6.0,),
        asymmetry_grid=(0.0,),
        area_grid=area_grid,
        target_role="CC_low",
        seed=seed,
        n_replicates=2,
        model_id="R",
        block_size=4,
        fit_callable=fit,
        candidate_detector=lambda *_args: {"candidate_set": {"candidates": []}},
    )
    assert len(result["cases"]) == len(captures)
    return {
        (case["center"], case["width"], case["asymmetry"], case["area"], case["replicate"]): draw
        for case, draw in zip(result["cases"], captures)
    }


def test_injection_noise_does_not_depend_on_record_or_grid_order():
    original = _group(0, prefix="C:/lab/run")
    reordered = _group(0, prefix="E:/moved/run")
    records = reordered["models"]["R"]["records"]
    reordered["models"]["R"]["records"] = [records[2], records[0], records[1]]

    first = _run_injection(original, seed=9)
    second = _run_injection(reordered, seed=9, area_grid=(2.0, 0.0), center_grid=(2020.0, 2015.0))

    assert first.keys() == second.keys()
    for trial in first:
        assert first[trial].keys() == second[trial].keys()
        for voltage in first[trial]:
            np.testing.assert_array_equal(first[trial][voltage], second[trial][voltage])


def test_injection_streams_stay_seeded_and_trial_specific():
    group = _group(0, prefix="C:/lab/run")
    first = _run_injection(group, seed=9)
    repeat = _run_injection(deepcopy(group), seed=9)
    other = _run_injection(deepcopy(group), seed=10)

    for trial in first:
        for voltage in first[trial]:
            np.testing.assert_array_equal(first[trial][voltage], repeat[trial][voltage])
    assert any(
        not np.array_equal(first[trial][voltage], other[trial][voltage])
        for trial in first
        for voltage in first[trial]
    )
    controls = [draw["+0.00"].tobytes() for trial, draw in first.items() if trial[3] == 0.0]
    assert len(set(controls)) == len(controls)
