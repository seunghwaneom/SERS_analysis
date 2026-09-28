from __future__ import annotations

from concurrent.futures import CancelledError
import copy
import csv
import errno
import hashlib
import io
import json
import os
from pathlib import Path
import struct
from threading import Event, Thread
from types import SimpleNamespace

import numpy as np
from pypdf import PdfReader
from pypdf.generic import ContentStream
import pytest

import sers_core.potential_response_reporting as potential_response_reporting
import sers_core.potential_response_plotting as potential_response_plotting
from sers_core.potential_response_types import PotentialResponseResult
from sers_core.potential_response_plotting import (
    build_selected_potential_response_figure,
)
from sers_core.publication_export import FixedPageSpec
from sers_core.types import canonical_sha256
from sers_core.potential_response_reporting import (
    PotentialFigureSelection,
    PotentialFigureSpec,
    PreparedFigureAsset,
    PreparedPotentialFigure,
    PreparedPotentialFigureData,
    PotentialResponseReportError,
    build_c_references,
    load_potential_response_report,
    prepare_potential_response_figure,
    prepare_potential_response_figure_data,
    save_potential_response_report,
)
from sers_core.potential_response_workflow import write_potential_response_review

_HASH = "a" * 64
_MODEL_IDS = ("R", "S", "RS", "R_W", "RS_W", "E3")


def _figure_spec(
    width_mm: float,
    height_mm: float,
) -> PotentialFigureSpec:
    return PotentialFigureSpec(
        page=FixedPageSpec(width_mm, height_mm, formats=("pdf", "png"))
    )


def _review_payload(writer: str) -> dict[str, object]:
    return {
        "schema_version": "sers-potential-response-review/v1",
        "input_sha256": _HASH,
        "source_review": {
            "input_sha256": _HASH,
            "records": [],
            "exclusions": [],
        },
        "candidate_set": {"candidates": []},
        "writer": writer,
    }


def _payload() -> dict[str, object]:
    x = np.linspace(1700.0, 1710.0, 8)
    y = np.linspace(3.0, 4.0, 8)
    baseline = np.ones_like(x)
    component = np.ones_like(x)
    fitted = baseline + component
    residual = y - fitted
    source = {
        "record_id": "synthetic-0",
        "source_id": "synthetic-0",
        "source_kind": "synthetic",
        "raw_file_sha256": None,
        "x": x.tolist(),
        "y": y.tolist(),
        "native_indices": list(range(x.size)),
        "voltage": 0.0,
        "metadata": {"source_kind": "synthetic"},
    }
    record = {
        "record_id": "synthetic-0",
        "voltage": 0.0,
        "x": x.tolist(),
        "y": y.tolist(),
        "native_indices": list(range(x.size)),
        "baseline": baseline.tolist(),
        "components": [component.tolist()],
        "fitted": fitted.tolist(),
        "residual": residual.tolist(),
        "whitened_residual": residual.tolist(),
        "centers_cm1": [1705.0],
        "fwhm_cm1": [5.0],
        "areas": [10.0],
        "parameters": [1.0],
        "covariance": [[1.0]],
        "status": "converged",
        "flags": [],
        "noise_sigma": [1.0] * x.size,
    }
    models = {
        model_id: {
            "model_id": model_id,
            "status": "converged" if model_id == "R" else "failed",
            "flags": [],
            "records": [copy.deepcopy(record)] if model_id == "R" else [],
            "parameters": {"p0": 1.0},
            "vector": [1.0],
            "covariance": [[1.0]],
        }
        for model_id in _MODEL_IDS
    }
    settings = {
        "bands": [
            {
                "role": "band_2176",
                "candidate_id": "candidate-2176",
                "bounds_cm1": [1700.0, 1710.0],
                "confirmed_by": "reviewer",
            }
        ],
    }
    audit = {"records": [copy.deepcopy(source)], "exclusions": []}
    audit["input_sha256"] = canonical_sha256(audit)
    return {
        "schema_version": "sers-potential-response/v1",
        "status": "complete",
        "settings": settings,
        "settings_sha256": canonical_sha256(settings),
        "input_sha256": audit["input_sha256"],
        "code_hashes": {"potential_response.py": _HASH},
        "provenance": {
            "input_sha256": audit["input_sha256"],
            "code_file_sha256": {"potential_response.py": _HASH},
        },
        "audit": audit,
        "input_audit": copy.deepcopy(audit),
        "groups": [
            {
                "group_id": "group-0",
                "identity": {},
                "status": "complete",
                "models": models,
            }
        ],
        "failures": [],
        "exclusions": [],
    }


def _reviewed_payload() -> dict[str, object]:
    """Return a review fixture with producer-coherent failed model covariance."""
    payload = _payload()
    groups = payload["groups"]
    assert isinstance(groups, list)
    group = groups[0]
    assert isinstance(group, dict)
    models = group["models"]
    assert isinstance(models, dict)
    for model_id, model in models.items():
        assert isinstance(model_id, str)
        assert isinstance(model, dict)
        if model_id == "R":
            continue
        model["covariance"] = None
        model["covariance_diagnostics"] = {
            "status": "unavailable",
            "reason": "no_solution",
        }
    return payload


def _prepared_reviewed_payload() -> dict[str, object]:
    """A producer-coherent fixture with an explicitly non-first native row."""
    payload = _reviewed_payload()
    groups = payload["groups"]
    assert isinstance(groups, list)
    group = groups[0]
    assert isinstance(group, dict)
    models = group["models"]
    assert isinstance(models, dict)
    model = models["R"]
    assert isinstance(model, dict)
    records = model["records"]
    assert isinstance(records, list)
    second = copy.deepcopy(records[0])
    assert isinstance(second, dict)
    second["record_id"] = "synthetic-1"
    second["voltage"] = 1.0
    second["y"] = [value + 0.25 for value in second["y"]]
    second["components"] = [
        [value + 0.1 for value in second["components"][0]]
    ]
    second["fitted"] = [value + 0.1 for value in second["fitted"]]
    second["residual"] = [
        observed - fitted
        for observed, fitted in zip(second["y"], second["fitted"])
    ]
    second["whitened_residual"] = list(second["residual"])
    records.append(second)
    audit = payload["audit"]
    assert isinstance(audit, dict)
    source = copy.deepcopy(audit["records"][0])
    assert isinstance(source, dict)
    source["record_id"] = "synthetic-1"
    source["source_id"] = "synthetic-1"
    source["voltage"] = 1.0
    source["y"] = list(second["y"])
    audit["records"].append(source)
    audit.pop("input_sha256", None)
    audit["input_sha256"] = canonical_sha256(audit)
    payload["input_sha256"] = audit["input_sha256"]
    payload["input_audit"] = copy.deepcopy(audit)
    provenance = payload["provenance"]
    assert isinstance(provenance, dict)
    provenance["input_sha256"] = audit["input_sha256"]
    return payload


def _set_r_status(payload: dict[str, object], status: str) -> None:
    groups = payload["groups"]
    assert isinstance(groups, list)
    group = groups[0]
    assert isinstance(group, dict)
    models = group["models"]
    assert isinstance(models, dict)
    model = models["R"]
    assert isinstance(model, dict)
    model["status"] = status
    records = model.get("records")
    if isinstance(records, list):
        for record in records:
            assert isinstance(record, dict)
            record["status"] = status


def _no_final_candidate_payload(
    failure: str | None,
) -> dict[str, object]:
    payload = _reviewed_payload()
    groups = payload["groups"]
    assert isinstance(groups, list)
    group = groups[0]
    assert isinstance(group, dict)
    group["status"] = "failed"
    payload["status"] = "fit_failed"
    payload["execution_status"] = "failed"
    models = group["models"]
    assert isinstance(models, dict)
    model = models["R"]
    assert isinstance(model, dict)
    model.clear()
    model.update(
        {
            "model_id": "R",
            "status": "failed",
            "flags": ["no_finite_solution", "noise_failure"],
            "parameters": {},
            "parameter_names": [],
            "vector": None,
            "covariance": None,
            "covariance_diagnostics": {
                "status": "unavailable",
                "reason": "no_solution",
            },
            "starts": [],
            "continuations": [],
            "near_best": [],
            "records": [],
            "n_points": 8,
            "noise": {
                "model": "ar1",
                "rho": 0.0,
                "sigma": 1.0,
                "status": "failed",
                "converged": False,
                "history": [],
                "failure": failure,
            },
            "optimizer": {
                "status": "failed",
                "converged": False,
            },
        }
    )
    return payload


def _cc_observable_reviewed_payload() -> dict[str, object]:
    """Shape one normal producer CC derivative with scalar-only result fields."""
    payload = _reviewed_payload()
    settings = payload["settings"]
    assert isinstance(settings, dict)
    settings["bands"] = [
        {
            "role": "CC_low",
            "candidate_id": "candidate-cc-low",
            "bounds_cm1": [1900.0, 1950.0],
            "confirmed_by": "reviewer",
        },
        {
            "role": "CC_mid",
            "candidate_id": "candidate-cc-mid",
            "bounds_cm1": [1950.0, 2000.0],
            "confirmed_by": "reviewer",
        },
        {
            "role": "CC_high",
            "candidate_id": "candidate-cc-high",
            "bounds_cm1": [2000.0, 2080.0],
            "confirmed_by": "reviewer",
        },
    ]
    payload["settings_sha256"] = canonical_sha256(settings)
    groups = payload["groups"]
    assert isinstance(groups, list)
    group = groups[0]
    assert isinstance(group, dict)
    group["u0"] = 0.0
    models = group["models"]
    assert isinstance(models, dict)
    model = models["R"]
    assert isinstance(model, dict)
    record = model["records"][0]
    assert isinstance(record, dict)
    record_id = record["record_id"]
    roles = (
        ("CC_low", "candidate-cc-low", 1925.0),
        ("CC_mid", "candidate-cc-mid", 1975.0),
        ("CC_high", "candidate-cc-high", 2040.0),
    )

    def finite_window(center: float) -> dict[str, object]:
        return {
            "status": "available",
            "integral": 1.0,
            "centroid_cm1": center,
            "window_cm1": [1900.0, 2080.0],
            "integration": "exact_observed_profile_antiderivatives_on_fixed_finite_window",
            "n_points": 8,
            "additional_fitting_observations": 0,
        }

    def continuous_window(center: float) -> dict[str, object]:
        return {
            "status": "available",
            "apex_cm1": center,
            "apex_value": 1.0,
            "half_height": 0.5,
            "fwhm_cm1": 5.0,
            "fwhm_status": "available",
            "fwhm_definition": "connected_half_height_lobe_containing_global_apex",
            "local_maxima": [],
            "n_points": 8,
            "derived_evaluation_points": 8,
            "interpolation": "analytic_sum_of_fitted_observed_profiles",
            "extrapolation": "none",
            "additional_fitting_observations": 0,
        }

    def component(role: str, candidate_id: str, center: float) -> dict[str, object]:
        return {
            "role": role,
            "candidate_id": candidate_id,
            "location_cm1": center,
            "center_cm1": center,
            "full_axis_area": 1.0,
            "area": 1.0,
            "fit_area": 1.0,
            "area_status": "unassessed",
            "detection_evidence": {
                "status": "unassessed",
                "reason": "positive_fitted_area_is_not_detection",
            },
            "separation_status": "unresolved",
            "observed_fwhm_cm1": 5.0,
            "fwhm_cm1": 5.0,
            "observed_fwhm_status": "available",
            "observed_apex_cm1": center,
            "observed_apex_value": 1.0,
            "finite_window": finite_window(center),
            "continuous_envelope": continuous_window(center),
            "eta": 0.5,
            "asymmetry": 0.0,
        }

    component_map = {
        role: component(role, candidate_id, center)
        for role, candidate_id, center in roles
    }
    total_envelope = {
        "status": "available",
        "finite_window": finite_window(1975.0),
        "continuous_envelope": continuous_window(1975.0),
        "curve_definition": "analytic_sum_of_fitted_observed_profiles",
        "roles": [role for role, _, _ in roles],
    }
    registration_row = {
        "record_id": record_id,
        "voltage": 0.0,
        "status": "reference",
        "shift_cm1": 0.0,
        "scale": 1.0,
        "background_intercept": 0.0,
        "background_slope": 0.0,
        "loss": 0.0,
        "n_points": 8,
        "target_native_indices": list(range(8)),
        "mask_fixed_across_shifts": True,
        "positive_shift_convention": "target_higher_wavenumber",
        "interpolation": "analytic_reference_model_only",
        "extrapolation": "none",
        "common_native_range_cm1": [1900.0, 2080.0],
        "reference_range_cm1": [1900.0, 2080.0],
        "target_range_cm1": [1900.0, 2080.0],
        "competing_minima": [],
        "reference_covariance_status": (
            "not_propagated_point_estimate_only_unless_bootstrap"
        ),
        "reference_difference_is_identity": True,
    }
    shapley = {
        quantity: {
            "status": "available",
            "features": ["center", "relative_proportion", "width"],
            "values": {
                "center": 1.0,
                "relative_proportion": 2.0,
                "width": 3.0,
            },
            "base_value": 1.0,
            "full_value": 7.0,
            "sum_of_effects": 6.0,
            "conservation_residual": 0.0,
            "conservation": True,
            "permutations": 6,
        }
        for quantity in (
            "apex_cm1",
            "centroid_cm1",
            "registration_shift_cm1",
        )
    }
    model["observables"] = {
        "status": "available",
        "quantity_scope": (
            "conditional_observed_profile_descriptive_not_mechanism_identification"
        ),
        "model_id": "R",
        "records": [
            {
                "record_id": record_id,
                "voltage": 0.0,
                "timestamp": None,
                "status": "available",
                "components": component_map,
                "total_envelope": total_envelope,
                "cc_envelope": total_envelope,
                "signal_range_cm1": [1700.0, 1710.0],
                "native_points": 8,
                "input_observations": "native_points_only",
                "mechanism_identification": "not_estimated",
            }
        ],
        "components": {
            role: [component_map[role]]
            for role, _, _ in roles
        },
        "trajectories": {
            "status": "available",
            "reference_voltage": 0.0,
            "u_ref_is_measured_record": True,
            "u_ref_record_id": record_id,
            "u0": 0.0,
            "voltage": [0.0],
            "u_relative_to_reference": [0.0],
            "u_relative_to_u0": [0.0],
            "center_modes": {role: "linear" for role, _, _ in roles},
            "fitted_trajectories": {
                "centers_cm1": {role: [center] for role, _, center in roles},
                "areas": {role: [1.0] for role, _, _ in roles},
                "observed_fwhm_cm1": {role: [5.0] for role, _, _ in roles},
            },
            "free_trajectories": {"centers_cm1": {}},
            "imposed_linear_predictions": {
                "centers_cm1": {role: [center] for role, _, center in roles}
            },
            "imposed_quadratic_predictions": {"centers_cm1": {}},
            "parameter_slopes": {
                role: {
                    "center_slope_cm1_per_v": 0.0,
                    "center_curvature_cm1_per_v2": 0.0,
                    "width_log_slope_per_v": 0.0,
                    "center_mode": "linear",
                    "linearity_evidence": "not_established_by_imposed_prediction",
                }
                for role, _, _ in roles
            },
            "center_delta_from_reference_cm1": {
                role: [0.0] for role, _, _ in roles
            },
            "conditional_area_relative_to_reference": {
                role: [1.0] for role, _, _ in roles
            },
            "width_relative_to_reference": {
                role: [1.0] for role, _, _ in roles
            },
            "reference_uncertainty": "not_propagated_except_same_replicate_bootstrap",
            "separation": (
                "Free per-voltage centers are distinct from constrained fitted centers; "
                "imposed curves are not linearity evidence."
            ),
        },
        "ratios": {},
        "registration": {
            "status": "available",
            "reference_record_id": record_id,
            "reference_voltage": 0.0,
            "reference_selection": "measured_record_nearest_median_voltage",
            "reference_is_measured_record": True,
            "series": [registration_row],
            "curve_definition": "fitted_CC_envelope_on_target_native_window",
            "positive_shift_convention": "target_higher_wavenumber",
            "reference_covariance_status": (
                "not_propagated_point_estimate_only_unless_bootstrap"
            ),
        },
        "counterfactuals": {
            "status": "available",
            "reference_record_id": record_id,
            "reference_voltage": 0.0,
            "features": ["center", "relative_proportion", "width"],
            "records": [
                {
                    "record_id": record_id,
                    "voltage": 0.0,
                    "status": "available",
                    "coalitions": {"reference": {"apex_cm1": 1.0}},
                    "shapley": shapley,
                }
            ],
            "feature_convention": (
                "coalition_present_selects_target; absent_selects_reference"
            ),
            "sign": "full_target_minus_reference",
            "normalized_cc_envelope": [
                {
                    "record_id": record_id,
                    "voltage": 0.0,
                    "x": [1900.0, 2000.0],
                    "curve": [1.0, 1.0],
                    "status": "available",
                    "registration": registration_row,
                    "curve_scope": "normalized_fitted_CC_envelope_counterfactual",
                }
            ],
            "reference_cc_integral": 1.0,
            "normalization": (
                "all_actual_CC_curves_divided_by_the_same_reference_finite_window_area"
            ),
            "causal_label": "not_causal; descriptive_fitted_profile_recomposition_only",
        },
        "timestamp_diagnostics": {
            "status": "unavailable",
            "reason": "timestamp_missing; no_time_fabrication_from_ordering",
            "timestamp_source": "actual_record_timestamp_only",
            "no_ordering_time_substitution": True,
        },
        "reference_covariance_status": (
            "not_propagated_point_estimate_only_unless_bootstrap"
        ),
    }
    return payload


def _selected_counterfactual_reviewed_payload() -> dict[str, object]:
    """Build a second-group/non-first-model Shapley review fixture."""

    payload = _cc_observable_reviewed_payload()
    groups = payload["groups"]
    assert isinstance(groups, list)
    first_group = groups[0]
    assert isinstance(first_group, dict)
    first_models = first_group["models"]
    assert isinstance(first_models, dict)
    first_model = first_models["R"]
    assert isinstance(first_model, dict)
    source_records = payload["audit"]["records"]
    assert isinstance(source_records, list)
    reference_source = copy.deepcopy(source_records[0])
    assert isinstance(reference_source, dict)
    target_source = copy.deepcopy(reference_source)
    target_source["record_id"] = "synthetic-target"
    target_source["source_id"] = "synthetic-target"
    # The duplicate voltage is intentional: record identity, not voltage,
    # selects the displayed counterfactual row.
    target_source["voltage"] = 0.0
    source_records.append(target_source)
    target_record = copy.deepcopy(first_model["records"][0])
    assert isinstance(target_record, dict)
    target_record["record_id"] = "synthetic-target"
    target_record["voltage"] = 0.0
    second_group = copy.deepcopy(first_group)
    assert isinstance(second_group, dict)
    second_group["group_id"] = "group-1"
    second_models = second_group["models"]
    assert isinstance(second_models, dict)
    selected_model = copy.deepcopy(first_model)
    selected_model["model_id"] = "RS"
    selected_model["records"] = [
        copy.deepcopy(first_model["records"][0]),
        target_record,
    ]
    observables = selected_model["observables"]
    assert isinstance(observables, dict)
    observables["model_id"] = "RS"
    counterfactuals = observables["counterfactuals"]
    assert isinstance(counterfactuals, dict)
    target_row = copy.deepcopy(counterfactuals["records"][0])
    assert isinstance(target_row, dict)
    target_row["record_id"] = "synthetic-target"
    target_row["voltage"] = 0.0
    shapley = target_row["shapley"]
    assert isinstance(shapley, dict)
    apex = shapley["apex_cm1"]
    assert isinstance(apex, dict)
    apex_values = apex["values"]
    assert isinstance(apex_values, dict)
    apex_values["center"] = 0.0
    centroid = shapley["centroid_cm1"]
    assert isinstance(centroid, dict)
    centroid.clear()
    centroid.update({"status": "unavailable", "reason": "centroid_not_recorded"})
    registration = shapley["registration_shift_cm1"]
    assert isinstance(registration, dict)
    registration["conservation"] = False
    counterfactuals["reference_record_id"] = "synthetic-0"
    # Preserve the original coherent reference row first, then place the
    # selected target later. Both rows intentionally share the voltage.
    counterfactuals["records"] = [
        copy.deepcopy(counterfactuals["records"][0]),
        target_row,
    ]
    second_models["RS"] = selected_model
    second_group["models"] = second_models
    groups.append(second_group)
    _refresh_audit_hash(payload)
    return payload


def test_export_reload_preserves_native_payload_and_assets(tmp_path: Path) -> None:
    payload = _payload()
    payload["groups"][0]["identity"] = {"metal": "Au", "spot": "A1"}
    payload["groups"][0]["models"]["R"]["identity_status"] = "unresolved"
    result = PotentialResponseResult(payload)
    entrypoint = save_potential_response_report(result, tmp_path / "potential")

    assert entrypoint == tmp_path / "potential" / "index.html"
    manifest = json.loads(
        (tmp_path / "potential" / "manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["schema_version"] == "sers-potential-response/v1"
    assert manifest["states"]["identity"] == "unresolved"
    assert {item["path"] for item in manifest["assets"]} >= {
        "potential_response.json",
        "index.html",
        "plots.csv",
        "figures/component_slopes.png",
        "figures/component_slopes.svg",
        "figures/component_slopes.pdf",
    }
    loaded = load_potential_response_report(entrypoint)
    assert loaded.to_payload() == result.to_payload()
    record = loaded.to_payload()["groups"][0]["models"]["R"]["records"][0]
    source = loaded.to_payload()["audit"]["records"][0]
    assert record["x"] == [source["x"][index] for index in record["native_indices"]]
    assert "component_slopes" in entrypoint.read_text(encoding="utf-8")


def test_sample_identity_does_not_imply_component_identity() -> None:
    from sers_core.potential_response_reporting import _state_summary

    payload = _payload()
    payload["groups"][0]["identity"] = {"metal": "Au", "spot": "A1"}
    assert _state_summary(payload)["identity"] == {
        "status": "unavailable",
        "reason": "not_recorded",
    }


def test_existing_output_is_never_overwritten(tmp_path: Path) -> None:
    destination = tmp_path / "potential"
    destination.mkdir()
    sentinel = destination / "sentinel.txt"
    sentinel.write_text("keep", encoding="utf-8")

    with pytest.raises(FileExistsError):
        save_potential_response_report(PotentialResponseResult(_payload()), destination)
    assert sentinel.read_text(encoding="utf-8") == "keep"


@pytest.mark.parametrize("destination_kind", ["empty_dir", "nonempty_dir", "file", "link"])
def test_report_commit_race_is_no_replace_and_cleans_owned_staging(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    destination_kind: str,
) -> None:
    destination = tmp_path / "potential"
    prior = b"prior potential-response output"
    link_target = tmp_path / "prior-target"
    link_target.write_bytes(prior)
    prior_identity: tuple[int, int, int] | None = None
    prior_link_target: str | None = None

    real_rename = potential_response_reporting._atomic_rename_noreplace

    def create_destination_at_commit(stage: Path, output: Path) -> None:
        nonlocal prior_identity, prior_link_target
        if destination_kind == "empty_dir":
            output.mkdir()
        elif destination_kind == "nonempty_dir":
            output.mkdir()
            (output / "sentinel").write_bytes(prior)
        elif destination_kind == "file":
            output.write_bytes(prior)
        else:
            try:
                os.symlink(link_target, output)
            except (NotImplementedError, OSError) as error:
                pytest.skip(f"symlinks unavailable: {error}")
            prior_link_target = os.readlink(output)
        stat = os.lstat(output)
        prior_identity = (stat.st_dev, stat.st_ino, stat.st_mode)
        real_rename(stage, output)

    monkeypatch.setattr(
        potential_response_reporting,
        "_atomic_rename_noreplace",
        create_destination_at_commit,
    )
    with pytest.raises(OSError) as raised:
        save_potential_response_report(PotentialResponseResult(_payload()), destination)

    assert raised.value.errno in {errno.EEXIST, errno.ENOTSUP}
    assert prior_identity is not None
    stat = os.lstat(destination)
    assert (stat.st_dev, stat.st_ino, stat.st_mode) == prior_identity
    if destination_kind == "empty_dir":
        assert destination.is_dir()
        assert not list(destination.iterdir())
    elif destination_kind == "nonempty_dir":
        assert (destination / "sentinel").read_bytes() == prior
    elif destination_kind == "file":
        assert destination.read_bytes() == prior
    else:
        assert destination.is_symlink()
        assert os.readlink(destination) == prior_link_target
        assert link_target.read_bytes() == prior
    assert not list(tmp_path.glob(f".{destination.name}.potential-response-*"))


def test_report_commit_failure_preserves_cancellation_and_cleans_staging(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    destination = tmp_path / "cancelled"

    def cancel_at_commit(_stage: Path, _output: Path) -> None:
        raise CancelledError("publication cancelled")

    monkeypatch.setattr(
        potential_response_reporting,
        "_atomic_rename_noreplace",
        cancel_at_commit,
    )
    with pytest.raises(CancelledError, match="publication cancelled"):
        save_potential_response_report(PotentialResponseResult(_payload()), destination)

    assert not destination.exists()
    assert not list(tmp_path.glob(f".{destination.name}.potential-response-*"))


def test_review_file_concurrent_writers_publish_the_successful_writers_bytes(
    tmp_path: Path,
) -> None:
    destination = tmp_path / "review.json"
    first_review = _review_payload("first")
    second_review = _review_payload("second")
    first_staged = Event()
    second_staged = Event()
    first_finished = Event()
    calls = {"first": 0, "second": 0}
    outputs: dict[str, Path] = {}
    errors: dict[str, BaseException] = {}

    def cancel_first() -> None:
        calls["first"] += 1
        if calls["first"] == 2:
            first_staged.set()
            if not second_staged.wait(5):
                raise AssertionError("second writer did not stage its review")

    def cancel_second() -> None:
        calls["second"] += 1
        if calls["second"] == 2:
            second_staged.set()
            if not first_finished.wait(5):
                raise AssertionError("first writer did not finish publication")

    def publish(
        name: str, review: dict[str, object], cancel_check: object
    ) -> None:
        try:
            outputs[name] = write_potential_response_review(
                review, destination, cancel_check=cancel_check
            )
        except BaseException as error:
            errors[name] = error
        finally:
            if name == "first":
                first_finished.set()

    first = Thread(
        target=publish,
        args=("first", first_review, cancel_first),
        daemon=True,
    )
    first.start()
    assert first_staged.wait(5)
    second = Thread(
        target=publish,
        args=("second", second_review, cancel_second),
        daemon=True,
    )
    second.start()
    assert second_staged.wait(5)
    first.join(5)
    second.join(5)

    assert not first.is_alive() and not second.is_alive()
    assert outputs == {"first": destination.resolve()}
    assert isinstance(errors.get("second"), FileExistsError)
    assert json.loads(destination.read_text(encoding="utf-8")) == first_review
    assert not list(tmp_path.glob(f".{destination.name}.*"))


def test_review_file_collision_and_cancelled_staging_preserve_prior_files(
    tmp_path: Path,
) -> None:
    destination = tmp_path / "review.json"
    destination.write_bytes(b"prior review")
    with pytest.raises(FileExistsError):
        write_potential_response_review(_review_payload("collision"), destination)
    assert destination.read_bytes() == b"prior review"

    unrelated = tmp_path / "prior-analysis.txt"
    unrelated.write_bytes(b"prior analysis")
    cancelled_destination = tmp_path / "cancelled-review.json"
    calls = 0

    def cancel_after_staging() -> None:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise CancelledError()

    with pytest.raises(CancelledError):
        write_potential_response_review(
            _review_payload("cancelled"),
            cancelled_destination,
            cancel_check=cancel_after_staging,
        )
    assert not cancelled_destination.exists()
    assert unrelated.read_bytes() == b"prior analysis"
    assert not list(tmp_path.glob(f".{cancelled_destination.name}.*"))


def test_review_file_publication_is_the_cancellation_commit_point(
    tmp_path: Path,
) -> None:
    destination = tmp_path / "review.json"
    review = _review_payload("committed")

    def cancel_if_already_published() -> None:
        if destination.exists():
            raise CancelledError("published review must remain successful")

    output = write_potential_response_review(
        review, destination, cancel_check=cancel_if_already_published
    )

    assert output == destination.resolve()
    assert json.loads(destination.read_text(encoding="utf-8")) == review


def _refresh_audit_hash(payload: dict[str, object]) -> None:
    audit = payload["audit"]
    assert isinstance(audit, dict)
    audit.pop("input_sha256", None)
    digest = canonical_sha256(audit)
    audit["input_sha256"] = digest
    payload["input_sha256"] = digest
    provenance = payload["provenance"]
    assert isinstance(provenance, dict)
    provenance["input_sha256"] = digest
    payload["input_audit"] = copy.deepcopy(audit)


def test_gapped_native_labels_and_descending_display_order_reconstruct(
    tmp_path: Path,
) -> None:
    payload = _payload()
    source = payload["audit"]["records"][0]
    record = payload["groups"][0]["models"]["R"]["records"][0]
    assert isinstance(source, dict) and isinstance(record, dict)
    source["native_indices"] = [10, 20, 30, 40, 50, 60, 70, 80]
    for key in ("x", "y"):
        source[key] = list(reversed(source[key]))
    source["native_indices"] = list(reversed(source["native_indices"]))
    # Source rows are intentionally descending in acquisition order; fit rows
    # use a gapped, descending native-label sequence too.
    for key in ("x", "y", "baseline", "fitted", "residual", "whitened_residual"):
        record[key] = list(reversed(record[key]))
    record["components"] = [
        list(reversed(component)) for component in record["components"]
    ]
    record["native_indices"] = list(source["native_indices"])
    _refresh_audit_hash(payload)
    entrypoint = save_potential_response_report(
        PotentialResponseResult(payload), tmp_path / "descending"
    )
    loaded = load_potential_response_report(entrypoint)
    loaded_record = loaded.to_payload()["groups"][0]["models"]["R"]["records"][0]
    assert loaded_record["x"] == record["x"]
    assert loaded_record["native_indices"] == record["native_indices"]
    html_bytes = entrypoint.read_bytes()
    for svg in (entrypoint.parent / "figures").glob("*.svg"):
        assert svg.read_bytes() in html_bytes


def test_voltage_mapping_tamper_is_rejected(tmp_path: Path) -> None:
    payload = _payload()
    source = payload["audit"]["records"][0]
    record = payload["groups"][0]["models"]["R"]["records"][0]
    assert isinstance(source, dict) and isinstance(record, dict)
    source["voltage"] = 0.0
    record["voltage"] = 0.25
    _refresh_audit_hash(payload)
    with pytest.raises(ValueError, match="voltage"):
        save_potential_response_report(
            PotentialResponseResult(payload), tmp_path / "voltage-tamper"
        )


def test_file_source_requires_raw_file_sha256(tmp_path: Path) -> None:
    payload = _payload()
    source = payload["audit"]["records"][0]
    assert isinstance(source, dict)
    source.pop("source_kind", None)
    source["metadata"] = {}
    source.pop("raw_file_sha256", None)
    _refresh_audit_hash(payload)
    with pytest.raises(ValueError, match="raw_file_sha256"):
        save_potential_response_report(
            PotentialResponseResult(payload), tmp_path / "missing-raw-hash"
        )


def test_missing_second_band_confirmation_is_rejected(tmp_path: Path) -> None:
    payload = _payload()
    settings = payload["settings"]
    assert isinstance(settings, dict)
    settings["bands"].append(
        {
            "role": "CN",
            "candidate_id": "candidate-cn",
            "bounds_cm1": [1700.0, 1710.0],
            # Deliberately omitted confirmed_by: the first band's confirmation must
            # not be reused for this distinct BandRole.
        }
    )
    payload["settings_sha256"] = canonical_sha256(settings)
    with pytest.raises(ValueError, match="confirmed_by"):
        save_potential_response_report(
            PotentialResponseResult(payload), tmp_path / "missing-confirmation"
        )


def test_payload_tampering_and_native_mapping_are_rejected(tmp_path: Path) -> None:
    destination = tmp_path / "tampered"
    save_potential_response_report(PotentialResponseResult(_payload()), destination)
    payload_path = destination / "potential_response.json"
    payload = json.loads(payload_path.read_text(encoding="utf-8"))
    payload["groups"][0]["models"]["R"]["records"][0]["y"][0] += 1.0
    payload_path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(PotentialResponseReportError):
        load_potential_response_report(destination)

    invalid = _payload()
    invalid["groups"][0]["models"]["R"]["records"][0]["native_indices"][-1] = 1
    with pytest.raises(ValueError):
        save_potential_response_report(
            PotentialResponseResult(invalid), tmp_path / "invalid-mapping"
        )


def test_export_never_invokes_fitter(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import sers_core.potential_response as fitting

    def fail(*args: object, **kwargs: object) -> object:
        raise AssertionError("report export must not refit")

    monkeypatch.setattr(fitting, "run_potential_response", fail)
    save_potential_response_report(
        PotentialResponseResult(_payload()), tmp_path / "no-refit"
    )


def test_shapley_figure_separates_quantities_and_ignores_duplicate_leaves() -> None:
    import warnings
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from sers_core.potential_response_plotting import _plot_counterfactual_shapley

    quantities = ("apex_cm1", "centroid_cm1", "registration_shift_cm1")
    row = {
        "record_id": "long/source/path/" * 30,
        "voltage": 0.2,
        "coalitions": {"full": {"apex_cm1": 2000.0}},
        "shapley": {
            name: {
                "status": "available",
                "conservation": True,
                "values": {
                    "center": scale,
                    "relative_proportion": 2 * scale,
                    "width": 3 * scale,
                },
                "summaries": {"center": 9999.0},
                "full_value": 2000.0,
                "base_value": 1990.0,
            }
            for name, scale in zip(quantities, (1.0, 10.0, 100.0))
        },
    }
    payload = {
        "groups": [
            {"models": {"RS": {"observables": {"counterfactuals": {"records": [row]}}}}}
        ]
    }
    figure = _plot_counterfactual_shapley(payload)
    try:
        FigureCanvasAgg(figure)
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            figure.canvas.draw()
        assert len(figure.axes) == 3
        for axis, scale in zip(figure.axes, (1.0, 10.0, 100.0)):
            curves = [line for line in axis.lines if line.get_label().startswith("RS:")]
            assert len(curves) == 3
            assert [list(line.get_ydata()) for line in curves] == [
                [scale],
                [2 * scale],
                [3 * scale],
            ]
            assert all(list(line.get_xdata()) == [0.2] for line in curves)
    finally:
        figure.clear()
        figure.set_canvas(None)


def _timestamp_example(areas: tuple[float | None, ...]) -> dict[str, object]:
    from sers_core.potential_response_observables import _json_safe, timestamp_diagnostics

    records = [
        {"timestamp": f"2026-01-01T00:00:0{i * i}+00:00", "voltage": float(i)}
        for i in range(len(areas))
    ]
    observed = [
        {"cc_envelope": {"finite_window": {"integral": area}}}
        for area in areas
    ]
    return _json_safe(timestamp_diagnostics(records, observed, None))


@pytest.mark.parametrize("areas", [(None, None, None), (1.0, None, None)])
def test_c_timestamp_no_finite_cc_integrals_uses_unavailable_contract(
    areas: tuple[float | None, ...],
) -> None:
    diagnostics = _timestamp_example(areas)
    assert diagnostics == {
        "status": "unavailable",
        "reason": "fewer_than_two_finite_CC_integrals",
        "timestamp_source": "actual_record_timestamp_only",
        "no_ordering_time_substitution": True,
    }
    payload = _cc_observable_reviewed_payload()
    payload["groups"][0]["models"]["R"]["observables"]["timestamp_diagnostics"] = diagnostics
    refs = build_c_references(PotentialResponseResult(payload))
    assert len(refs.result_ref.sha256) == 64
    assert potential_response_reporting._c_timestamp_diagnostics_projection(
        diagnostics, "timestamp"
    ) == diagnostics


def test_c_timestamp_two_finite_integrals_retains_unavailable_ols_ridge() -> None:
    diagnostics = _timestamp_example((1.0, 2.0, None))
    assert diagnostics["status"] == "available"
    assert diagnostics["regressions"]["U_plus_t"]["status"] == "unavailable"
    assert "ridge_diagnostic" in diagnostics["regressions"]["U_plus_t"]
    assert potential_response_reporting._c_timestamp_diagnostics_projection(
        diagnostics, "timestamp"
    ) == diagnostics


def test_c_timestamp_preserves_prior_unavailable_regression_without_ridge() -> None:
    diagnostics = _timestamp_example((1.0, 2.0, None))
    diagnostics["regressions"]["U_plus_t"].pop("ridge_diagnostic")
    assert potential_response_reporting._c_timestamp_diagnostics_projection(
        diagnostics, "timestamp"
    ) == diagnostics


def test_c_timestamp_rank_deficient_condition_remains_null() -> None:
    diagnostics = _timestamp_example((1.0, 2.0, 3.0))
    regression = diagnostics["regressions"]["U_only"]
    regression["status"] = "qualified_rank_deficient"
    regression["condition_number"] = None  # producer's JSON-safe infinity
    assert potential_response_reporting._c_timestamp_diagnostics_projection(
        diagnostics, "timestamp"
    ) == diagnostics


def test_c_timestamp_unavailable_ridge_retains_reason() -> None:
    diagnostics = _timestamp_example((1.0, 2.0, 3.0))
    diagnostics["regressions"]["U_plus_t"]["ridge_diagnostic"] = {
        "status": "unavailable", "reason": "singular_ridge_system"
    }
    assert potential_response_reporting._c_timestamp_diagnostics_projection(
        diagnostics, "timestamp"
    ) == diagnostics


def test_c_timestamp_rejects_unknown_fields_and_valid_hash_stays_identical() -> None:
    payload = _cc_observable_reviewed_payload()
    refs = build_c_references(PotentialResponseResult(payload))
    assert refs.result_ref.sha256 == "c270e7cc5ee4fde3a778113fffe1ba92a27536c8910429034d2d98694ee73fb6"
    assert refs.evidence_ref.sha256 == "aefe138f89c2ae9b17a3b223545e44c42f0174bbbd0d6f2d84a4c5db93227709"
    value = _timestamp_example((1.0, 2.0, 3.0))
    value["unrecognized"] = True
    with pytest.raises(PotentialResponseReportError, match="unknown fields"):
        potential_response_reporting._c_timestamp_diagnostics_projection(value, "timestamp")


def test_c_reference_keys_are_canonical_and_sequence_is_meaningful() -> None:
    from sers_core.potential_response_reporting import build_c_references

    payload = _reviewed_payload()
    first = build_c_references(PotentialResponseResult(payload))
    reordered = copy.deepcopy(payload)
    settings = reordered["settings"]
    assert isinstance(settings, dict)
    settings["models"] = list(reversed(_MODEL_IDS))
    reordered["settings_sha256"] = canonical_sha256(settings)
    second = build_c_references(PotentialResponseResult(reordered))

    projection = first.result_ref.to_dict()["projection"]
    assert isinstance(projection, dict)
    assert list(projection) == sorted(projection)
    assert first.result_ref.sha256 != second.result_ref.sha256
    assert first.evidence_ref.sha256 != second.evidence_ref.sha256


@pytest.mark.parametrize(
    "mutation",
    [
        lambda payload: payload["groups"][0]["models"]["R"].update(objective=2.0),
        lambda payload: _set_r_status(payload, "qualified"),
        lambda payload: payload["groups"][0]["models"]["R"].update(
            covariance=None,
            covariance_diagnostics={"status": "unavailable", "reason": "test"},
        ),
    ],
)
def test_c_result_science_status_and_uncertainty_mutations_change_result_ref(
    mutation,
) -> None:
    from sers_core.potential_response_reporting import build_c_references

    baseline = build_c_references(PotentialResponseResult(_reviewed_payload()))
    changed = _reviewed_payload()
    mutation(changed)
    changed_refs = build_c_references(PotentialResponseResult(changed))
    assert changed_refs.result_ref.sha256 != baseline.result_ref.sha256


def test_c_evidence_only_payload_hash_and_render_metadata_do_not_change_science_ref() -> None:
    from sers_core.potential_response_reporting import build_c_references

    baseline = build_c_references(PotentialResponseResult(_reviewed_payload()))
    changed = _reviewed_payload()
    changed["payload_sha256"] = "b" * 64
    changed["figure_spec"] = {"selection": ["component_slopes"], "dpi": 600}
    changed["output_path"] = "rendered/report"
    changed_refs = build_c_references(PotentialResponseResult(changed))
    assert changed_refs.result_ref.sha256 == baseline.result_ref.sha256
    assert changed_refs.evidence_ref.sha256 != baseline.evidence_ref.sha256


def test_c_missing_identity_and_uncertainty_are_explicit_and_bootstrap_is_fail_closed() -> None:
    from sers_core.potential_response_reporting import build_c_references

    refs = build_c_references(PotentialResponseResult(_reviewed_payload()))
    projection = refs.result_ref.to_dict()["projection"]
    assert isinstance(projection, dict)
    observations = projection["observations"]
    assert isinstance(observations, list)
    identity = observations[0]["identity"]
    assert identity["status"] == "unavailable"
    assert identity["reason"] == "not_recorded"
    assert identity["physical_spot"]["status"] == "unavailable"
    assert projection["uncertainty"]["status"] == "unavailable"
    assert projection["uncertainty"]["reason"] == "not_recorded"

    unsupported = _reviewed_payload()
    unsupported["validation"] = {
        "status": "available",
        "bootstrap_ledger": {"summary": {"metrics": {"arbitrary": 1.0}},
        },
    }
    with pytest.raises(PotentialResponseReportError, match="Unsupported reviewed"):
        build_c_references(PotentialResponseResult(unsupported))


def test_c_reference_validators_reject_unknown_nonfinite_bool_and_rehashed_tampering() -> None:
    from sers_core.potential_response_reporting import (
        CReference,
        build_c_references,
        validate_c_result_reference,
    )

    refs = build_c_references(PotentialResponseResult(_reviewed_payload()))
    tampered = refs.result_ref.to_dict()
    assert isinstance(tampered["projection"], dict)
    tampered["projection"]["unexpected"] = "reject"
    with pytest.raises(PotentialResponseReportError, match="unknown"):
        validate_c_result_reference(tampered)

    bad_score = refs.result_ref.to_dict()
    projection = bad_score["projection"]
    assert isinstance(projection, dict)
    groups = projection["groups"]
    assert isinstance(groups, list)
    models = groups[0]["models"]
    assert isinstance(models, list)
    scores = models[0]["scores"]
    assert isinstance(scores, dict)
    scores["values"]["objective"] = True
    with pytest.raises(PotentialResponseReportError, match="finite number"):
        validate_c_result_reference(bad_score)

    with pytest.raises(PotentialResponseReportError, match="unknown|does not match"):
        CReference(
            refs.result_ref.schema_version,
            refs.result_ref.sha256,
            tampered["projection"],
        )


def test_c_reference_bundle_rejects_cross_reference_links_and_has_no_science_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from sers_core.potential_response_reporting import (
        CReference,
        CReferenceBundle,
        build_c_references,
    )

    refs = build_c_references(PotentialResponseResult(_reviewed_payload()))
    payload = refs.evidence_ref.to_dict()
    projection = payload["projection"]
    assert isinstance(projection, dict)
    link = projection["result_ref"]
    assert isinstance(link, dict)
    link["sha256"] = "b" * 64
    import hashlib
    from sers_core.types import canonical_json_bytes

    digest = hashlib.sha256(
        b"sers-reviewed-evidence/v1\x00" + canonical_json_bytes(projection)
    ).hexdigest()
    evidence = CReference(payload["schema_version"], digest, projection)
    with pytest.raises(PotentialResponseReportError, match="disagree"):
        CReferenceBundle(refs.result_ref, evidence)

    import sers_core.potential_response as fitting
    import sers_core.potential_response_inputs as inputs
    import sers_core.potential_response_observables as observables
    from pathlib import Path

    monkeypatch.setattr(
        fitting,
        "run_potential_response",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("reviewed reference projection must not fit")
        ),
    )
    monkeypatch.setattr(
        Path,
        "read_bytes",
        lambda self: (_ for _ in ()).throw(
            AssertionError("reviewed reference projection must not read source bytes")
        ),
    )
    monkeypatch.setattr(
        inputs,
        "load_spectral_record_source",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("reviewed reference projection must not parse sources")
        ),
    )
    monkeypatch.setattr(
        observables,
        "enrich_result",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("reviewed reference projection must not derive science")
        ),
    )
    build_c_references(PotentialResponseResult(_reviewed_payload()))


def test_c_no_final_candidate_noise_failure_is_a_typed_failed_result() -> None:
    from sers_core.potential_response_reporting import build_c_references

    payload = _no_final_candidate_payload("no_finite_start_solution")
    refs = build_c_references(PotentialResponseResult(payload))
    model_projection = refs.result_ref.to_dict()["projection"]["groups"][0]["models"][0]
    assert model_projection["status"] == "failed"
    assert model_projection["noise"]["failure"] == "no_finite_start_solution"


def test_c_no_final_candidate_without_noise_detail_preserves_null_failure() -> None:
    from sers_core.potential_response_reporting import build_c_references

    refs = build_c_references(
        PotentialResponseResult(_no_final_candidate_payload(None))
    )
    model_projection = refs.result_ref.to_dict()["projection"]["groups"][0]["models"][0]
    assert model_projection["status"] == "failed"
    assert model_projection["noise"]["failure"] is None


def test_c_actual_cc_registration_and_counterfactual_scalars_are_projected() -> None:
    from sers_core.potential_response_reporting import build_c_references

    refs = build_c_references(
        PotentialResponseResult(_cc_observable_reviewed_payload())
    )
    projection = refs.result_ref.to_dict()["projection"]
    assert isinstance(projection, dict)
    derived = projection["derived"]
    assert isinstance(derived, list)
    r_derivative = next(item for item in derived if item["model_id"] == "R")
    registration = r_derivative["registration"]
    assert registration["series"][0]["status"] == "reference"
    counterfactuals = r_derivative["counterfactuals"]
    assert "normalized_cc_envelope" not in counterfactuals
    row = counterfactuals["records"][0]
    assert "coalitions" not in row
    assert row["shapley"]["registration_shift_cm1"]["status"] == "available"
    assert row["shapley"]["registration_shift_cm1"]["values"]["center"] == 1.0


@pytest.mark.parametrize("reason", [None, "window_not_covered_or_no_roles"])
def test_c_reference_accepts_unavailable_cc_finite_window(reason: str | None) -> None:
    from sers_core.potential_response_reporting import validate_c_result_reference

    payload = _cc_observable_reviewed_payload()
    original_hash = build_c_references(PotentialResponseResult(payload)).result_ref.sha256
    observables = payload["groups"][0]["models"]["R"]["observables"]
    unchanged_observables = copy.deepcopy(observables)
    envelope = copy.deepcopy(observables["records"][0]["cc_envelope"])
    observables["records"][0]["cc_envelope"] = envelope
    envelope.update(
        status="unavailable",
        reason="window_not_covered_or_no_roles",
        finite_window={"status": "unavailable"},
        continuous_envelope={
            "status": "unavailable",
            "reason": "window_not_covered_or_no_roles",
        },
    )
    if reason is not None:
        envelope["finite_window"]["reason"] = reason
    payload["diagnostics"] = {
        "voltage_scope": {
            "status": "unavailable",
            "full_ranges": {},
            "overlap_status": "not_recorded",
            "overlap_au_ag_range": None,
            "actual_common_au_ag_voltages": [],
            "actual_common_au_ag_range": None,
            "unknown_records": [],
            "endpoint_extrapolation": "not_recorded",
        },
        "groups": [{
            "group_id": "group-0",
            "models": {
                model_id: {
                    **copy.deepcopy(observables if model_id == "R" else unchanged_observables),
                    "model_id": model_id,
                }
                for model_id in _MODEL_IDS
            },
        }],
    }
    refs = build_c_references(PotentialResponseResult(payload))
    finite = refs.result_ref.to_dict()["projection"]["derived"][0]["records"][0][
        "cc_envelope"
    ]["finite_window"]
    assert finite["status"] == "unavailable"
    assert finite["reason"] == reason
    assert finite["integral"] is None
    assert finite["centroid_cm1"] is None
    assert validate_c_result_reference(refs.result_ref) == refs.result_ref
    assert build_c_references(
        PotentialResponseResult(_cc_observable_reviewed_payload())
    ).result_ref.sha256 == original_hash


@pytest.mark.parametrize(
    ("finite", "rejection"),
    [
        ({"status": "unknown"}, "status is unsupported"),
        ({"status": "unavailable", "integral": 1.0}, "cannot carry values"),
        ({"status": "unavailable", "centroid_cm1": 1975.0}, "cannot carry values"),
        ({"status": "unavailable", "unexpected": 1}, "unsupported fields"),
    ],
)
def test_c_reference_rejects_invalid_unavailable_finite_window(finite, rejection) -> None:
    payload = _cc_observable_reviewed_payload()
    observables = payload["groups"][0]["models"]["R"]["observables"]
    envelope = copy.deepcopy(observables["records"][0]["cc_envelope"])
    envelope["finite_window"] = finite
    observables["records"][0]["cc_envelope"] = envelope
    with pytest.raises(PotentialResponseReportError, match=rejection):
        build_c_references(PotentialResponseResult(payload))


def test_c_all_unavailable_registration_retains_reference_context() -> None:
    import hashlib
    from sers_core.potential_response_reporting import CReference, build_c_references
    from sers_core.types import canonical_json_bytes

    payload = _cc_observable_reviewed_payload()
    registration = payload["groups"][0]["models"]["R"]["observables"]["registration"]
    original = registration["series"][0]
    registration["status"] = "unavailable"
    registration["series"] = [{
        "record_id": original["record_id"],
        "voltage": original["voltage"],
        "status": "unavailable",
        "reason": "flat_reference_profile",
        "shift_cm1": None,
        "positive_shift_convention": original["positive_shift_convention"],
        "reference_covariance_status": original["reference_covariance_status"],
    }]
    refs = build_c_references(PotentialResponseResult(payload))
    projected = refs.result_ref.to_dict()["projection"]["derived"][0]["registration"]
    assert projected["status"] == "unavailable"
    assert projected["reference_record_id"] == original["record_id"]
    assert projected["series"][0]["shift_cm1"] is None
    assert projected["series"][0]["reason"] == "flat_reference_profile"
    projection = refs.result_ref.to_dict()["projection"]
    projection["derived"][0]["registration"]["status"] = "available"
    digest = hashlib.sha256(
        b"sers-reviewed-result/c/v1\x00" + canonical_json_bytes(projection)
    ).hexdigest()
    with pytest.raises(PotentialResponseReportError, match="status disagrees"):
        CReference(refs.result_ref.schema_version, digest, projection)


def test_c_spot_summary_uncertainty_keeps_identity_and_status_links() -> None:
    import hashlib
    from sers_core.potential_response_reporting import CReference, build_c_references
    from sers_core.types import canonical_json_bytes

    payload = _cc_observable_reviewed_payload()
    payload["diagnostics"] = {
        "scope": "conditional_observed_profile_descriptive_not_mechanism_identification",
        "voltage_scope": {
            "status": "unavailable_missing_known_au_and_ag",
            "full_ranges": {},
            "overlap_status": "unavailable_missing_known_au_and_ag",
            "overlap_au_ag_range": None,
            "actual_common_au_ag_voltages": [],
            "actual_common_au_ag_range": None,
            "unknown_records": [],
            "endpoint_extrapolation": "not_estimated",
        },
        "ratio_comparison_policy": (
            "only_comparable_conditions_and_positive_detected_areas; unknowns_unavailable"
        ),
        "groups": [],
        "spot_summaries": [
            {
                "status": "available",
                "scope": "within_source_spot_sweep_then_equal_spot_weights",
                "n_expected": 1,
                "n_expected_known": 1,
                "n_unidentified_rows": 0,
                "unidentified_rows": [],
                "denominator_status": "declared_identified_spots",
                "n_used": 1,
                "missing": [],
                "missing_ids_reasons": [],
                "equal_spot_weights": True,
                "mean": 1.0,
                "arithmetic_mean": 1.0,
                "sd_ddof1": None,
                "sem": None,
                "single_spot_status": "unavailable_sd_sem",
                "scope_fields": ["metal", "compound", "cohort"],
                "calibrated_coverage": False,
                "replication_caveat": (
                    "Descriptive source-SPOT summaries; physical independence must be "
                    "established by acquisition metadata."
                ),
                "approved_band_only": False,
                "reml": {
                    "status": "not_estimated_without_approved_band_random_effect_context",
                    "tau": None,
                    "mean": None,
                    "variance": None,
                },
                "reml_mean": None,
                "reml_variance": None,
                "tau": None,
                "t_ci": {
                    "status": "unavailable_single_or_missing_spot_variance",
                    "confidence_level": 0.95,
                    "lower": None,
                    "upper": None,
                    "df": 0,
                },
                "identity": {
                    "metal": "unknown",
                    "compound": "unknown",
                    "cohort": "unknown",
                    "electrode_id": "unknown",
                    "batch_id": "unknown",
                },
                "model_id": "R",
                "quantity": "center_cm1",
                "role": "CC_low",
                "voltage": 0.0,
                "reference_voltage": None,
                "rows": [],
                "units": "cm^-1",
                "quantity_scope": (
                    "conditional_observed_profile_not_mechanism_or_detection"
                ),
                "reference_covariance_status": (
                    "not_propagated_point_estimate_only_unless_bootstrap"
                ),
            }
        ],
        "reference_covariance_status": (
            "not_propagated_point_estimate_only_unless_bootstrap"
        ),
        "causal_status": "not_estimated",
    }
    refs = build_c_references(PotentialResponseResult(payload))
    uncertainty = refs.result_ref.to_dict()["projection"]["uncertainty"]
    entry = uncertainty["spot_summary_uncertainty"][0]
    assert entry["status"] == "available"
    assert entry["identity"]["metal"] == "unknown"
    assert entry["t_ci"]["status"] == "unavailable_single_or_missing_spot_variance"
    assert uncertainty["status"] == "unavailable"
    for field, replacement in (
        ("identity", {**entry["identity"], "metal": "Au"}),
        ("quantity", "different_quantity"),
        ("role", "CN"),
        ("voltage", 1.0),
        ("t_ci", {**entry["t_ci"], "confidence_level": 0.90}),
    ):
        projection = refs.result_ref.to_dict()["projection"]
        projection["uncertainty"]["spot_summary_uncertainty"][0][field] = replacement
        digest = hashlib.sha256(
            b"sers-reviewed-result/c/v1\x00" + canonical_json_bytes(projection)
        ).hexdigest()
        with pytest.raises(PotentialResponseReportError, match="diagnostic summaries"):
            CReference(refs.result_ref.schema_version, digest, projection)


@pytest.mark.parametrize(
    "mutation",
    [
        lambda projection: projection["derived"][0]["trajectories"][
            "parameter_slopes"
        ]["CC_low"].update(unexpected=1.0),
        lambda projection: projection["derived"][0]["counterfactuals"]["records"][0][
            "shapley"
        ]["apex_cm1"].update(unexpected=1.0),
    ],
)
def test_c_actual_scalar_derivative_unknowns_are_rejected(mutation) -> None:
    from sers_core.potential_response_reporting import CReference, build_c_references
    from sers_core.types import canonical_json_bytes
    import hashlib

    refs = build_c_references(
        PotentialResponseResult(_cc_observable_reviewed_payload())
    )
    projection = refs.result_ref.to_dict()["projection"]
    assert isinstance(projection, dict)
    mutation(projection)
    digest = hashlib.sha256(
        b"sers-reviewed-result/c/v1\x00" + canonical_json_bytes(projection)
    ).hexdigest()
    with pytest.raises(PotentialResponseReportError, match="unsupported|unknown|missing"):
        CReference(refs.result_ref.schema_version, digest, projection)


def test_c_result_bundle_uses_canonical_bytes_for_type_sensitive_links() -> None:
    from sers_core.potential_response_reporting import (
        CReference,
        CReferenceBundle,
        build_c_references,
    )
    from sers_core.types import canonical_json_bytes
    import hashlib

    refs = build_c_references(PotentialResponseResult(_reviewed_payload()))
    result_projection = refs.result_ref.to_dict()["projection"]
    assert isinstance(result_projection, dict)
    groups = result_projection["groups"]
    assert isinstance(groups, list)
    models = groups[0]["models"]
    assert isinstance(models, list)
    models[0]["parameters"]["p0"] = 1
    result_digest = hashlib.sha256(
        b"sers-reviewed-result/c/v1\x00" + canonical_json_bytes(result_projection)
    ).hexdigest()
    forged_result = CReference(
        refs.result_ref.schema_version,
        result_digest,
        result_projection,
    )
    evidence_projection = refs.evidence_ref.to_dict()["projection"]
    evidence_projection["result_ref"]["sha256"] = forged_result.sha256
    evidence_digest = hashlib.sha256(
        b"sers-reviewed-evidence/v1\x00" + canonical_json_bytes(evidence_projection)
    ).hexdigest()
    forged_evidence = CReference(
        refs.evidence_ref.schema_version, evidence_digest, evidence_projection,
    )
    with pytest.raises(PotentialResponseReportError, match="scientific projections disagree"):
        CReferenceBundle(forged_result, forged_evidence)


def test_c_evidence_mirrors_cannot_diverge_from_sealed_producer_payload() -> None:
    from sers_core.potential_response_reporting import (
        CReference,
        validate_c_evidence_reference,
        build_c_references,
    )
    from sers_core.types import canonical_json_bytes
    import hashlib

    refs = build_c_references(PotentialResponseResult(_reviewed_payload()))
    evidence = refs.evidence_ref.to_dict()
    projection = evidence["projection"]
    assert isinstance(projection, dict)
    audit = projection["audit"]
    assert isinstance(audit, dict)
    audit["tampered"] = True
    digest = hashlib.sha256(
        b"sers-reviewed-evidence/v1\x00" + canonical_json_bytes(projection)
    ).hexdigest()
    with pytest.raises(PotentialResponseReportError, match="does not match producer_payload"):
        forged = CReference(evidence["schema_version"], digest, projection)
        validate_c_evidence_reference(forged, result_ref=refs.result_ref)


def test_c_result_status_and_covariance_uncertainty_links_are_closed() -> None:
    from sers_core.potential_response_reporting import (
        CReference,
        build_c_references,
    )
    from sers_core.types import canonical_json_bytes
    import hashlib

    refs = build_c_references(PotentialResponseResult(_reviewed_payload()))
    projection = refs.result_ref.to_dict()["projection"]
    assert isinstance(projection, dict)
    groups = projection["groups"]
    assert isinstance(groups, list)
    models = groups[0]["models"]
    assert isinstance(models, list)
    model = models[0]
    model["status"] = "qualified"  # reviewed_fixture
    model["records"][0]["status"] = "converged"
    digest = hashlib.sha256(
        b"sers-reviewed-result/c/v1\x00" + canonical_json_bytes(projection)
    ).hexdigest()
    with pytest.raises(PotentialResponseReportError, match="status disagrees"):
        CReference(refs.result_ref.schema_version, digest, projection)

    projection = refs.result_ref.to_dict()["projection"]
    model = projection["groups"][0]["models"][0]
    model["covariance"] = None
    model["uncertainty"] = {"status": "available", "reason": None}
    digest = hashlib.sha256(
        b"sers-reviewed-result/c/v1\x00" + canonical_json_bytes(projection)
    ).hexdigest()
    with pytest.raises(PotentialResponseReportError, match="uncertainty"):
        CReference(refs.result_ref.schema_version, digest, projection)


@pytest.mark.parametrize(
    ("target", "field"),
    [
        ("derived", "unexpected"),
        ("diagnostics", "unexpected"),
        ("selection", "unexpected"),
        ("covariance_diagnostics", "unexpected"),
    ],
)
def test_c_scientific_nested_projections_reject_unknown_fields(target: str, field: str) -> None:
    from sers_core.potential_response_reporting import CReference, build_c_references
    from sers_core.types import canonical_json_bytes
    import hashlib

    payload = _cc_observable_reviewed_payload() if target == "derived" else _reviewed_payload()
    refs = build_c_references(PotentialResponseResult(payload))
    projection = refs.result_ref.to_dict()["projection"]
    assert isinstance(projection, dict)
    if target == "derived":
        projection["derived"][0]["records"][0][field] = 1
    elif target == "diagnostics":
        projection["diagnostics"][field] = 1
    elif target == "selection":
        projection["selection"]["producer_selection"][field] = 1
    else:
        projection["groups"][0]["models"][0]["covariance_diagnostics"][field] = 1
    digest = hashlib.sha256(
        b"sers-reviewed-result/c/v1\x00" + canonical_json_bytes(projection)
    ).hexdigest()
    with pytest.raises(PotentialResponseReportError, match="unsupported|unknown|missing"):
        CReference(refs.result_ref.schema_version, digest, projection)


def test_c_pretagged_frozen_nodes_are_deeply_detached() -> None:
    from sers_core.potential_response_reporting import CReference, build_c_references
    from sers_core.types import _FrozenJsonObject, canonical_json_bytes
    import hashlib

    refs = build_c_references(PotentialResponseResult(_reviewed_payload()))
    projection = refs.result_ref.to_dict()["projection"]
    assert isinstance(projection, dict)
    settings = projection["settings"]
    assert isinstance(settings, dict)
    mutable_bands = settings["bands"]
    assert isinstance(mutable_bands, list)
    tagged_settings = _FrozenJsonObject(
        tuple((key, value) for key, value in settings.items())
    )
    tagged_projection = dict(projection)
    tagged_projection["settings"] = tagged_settings
    digest = hashlib.sha256(
        b"sers-reviewed-result/c/v1\x00"
        + canonical_json_bytes(projection)
    ).hexdigest()
    reference = CReference(
        refs.result_ref.schema_version,
        digest,
        tagged_projection,
    )
    mutable_bands.append({"unexpected": "mutation"})
    assert reference.to_dict()["projection"]["settings"]["bands"] == settings["bands"][:-1]


@pytest.mark.parametrize(
    "mutation",
    [
        lambda item: item["registration"].update(status="unavailable"),
        lambda item: item["registration"]["series"][0].update(status="fabricated"),
        lambda item: item["registration"]["series"][0].update(shift_cm1=1.0),
        lambda item: item["registration"]["series"][0].update(
            reference_difference_is_identity=False,
        ),
        lambda item: item["registration"]["series"][0].update(record_id="unknown"),
        lambda item: item["counterfactuals"].update(status="fabricated"),
        lambda item: item["counterfactuals"]["records"][0].update(status="fabricated"),
        lambda item: item["counterfactuals"].update(records=[{
            "record_id": "unknown", "voltage": 0.0,
            "status": "unavailable", "reason": "nonpositive_target_CC_area",
        }]),
    ],
)
def test_c_portable_derivative_status_and_reference_forgery_rejected(mutation) -> None:
    import hashlib
    from sers_core.potential_response_reporting import CReference, build_c_references
    from sers_core.types import canonical_json_bytes

    refs = build_c_references(PotentialResponseResult(_cc_observable_reviewed_payload()))
    projection = refs.result_ref.to_dict()["projection"]
    mutation(projection["derived"][0])
    digest = hashlib.sha256(
        b"sers-reviewed-result/c/v1\x00" + canonical_json_bytes(projection)
    ).hexdigest()
    with pytest.raises(PotentialResponseReportError, match="unsupported|reference|admitted|status disagrees"):
        CReference(refs.result_ref.schema_version, digest, projection)


def test_reviewed_native_preparation_selects_explicit_nonfirst_row_without_science(
    monkeypatch,
) -> None:
    refs = build_c_references(
        PotentialResponseResult(_prepared_reviewed_payload())
    )
    selection = PotentialFigureSelection(
        "native_fit_residual", "group-0", "R", "synthetic-1"
    )
    spec = _figure_spec(85.0, 100.0)
    monkeypatch.setattr(
        "sers_core.potential_response_reporting.build_c_references",
        lambda *_args, **_kwargs: pytest.fail("C references must not be rebuilt"),
    )
    monkeypatch.setattr(
        "sers_core.potential_response_plotting._acf",
        lambda *_args, **_kwargs: pytest.fail("ACF must not be computed"),
    )
    prepared = prepare_potential_response_figure(refs, selection, spec)
    assert prepared.selection == selection
    assert prepared.result_ref.sha256 == refs.result_ref.sha256
    assert prepared.evidence_ref.sha256 == refs.evidence_ref.sha256
    assert prepared.asset("pdf").startswith(b"%PDF")
    assert prepared.asset("png").startswith(b"\x89PNG\r\n\x1a\n")
    assert prepared.to_dict()["prepared_sha256"] == prepared.prepared_sha256
    assert prepared.metadata["spec"]["page"]["pixel_size"] == list(spec.page.pixel_size)
    assert prepared.metadata["spec"]["matplotlib_version"] == spec.matplotlib_version
    assert "destination" not in prepared.metadata
    assert all(
        asset.sha256 == hashlib.sha256(asset.data).hexdigest()
        and asset.byte_length == len(asset.data)
        for asset in prepared.assets
    )


@pytest.mark.parametrize(
    "selection",
    [
        {"figure_id": "native_fit_residual", "group_id": "unknown", "model_id": "R", "record_id": "synthetic-1"},
        {"figure_id": "native_fit_residual", "group_id": "group-0", "model_id": "S", "record_id": "synthetic-1"},
        {"figure_id": "native_fit_residual", "group_id": "group-0", "model_id": "R", "record_id": "unknown"},
    ],
)
def test_reviewed_native_preparation_rejects_unknown_ids_before_rendering(
    monkeypatch, selection,
) -> None:
    refs = build_c_references(
        PotentialResponseResult(_prepared_reviewed_payload())
    )
    monkeypatch.setattr(
        "sers_core.potential_response_reporting.build_selected_potential_response_figure",
        lambda *_args, **_kwargs: pytest.fail("invalid selection reached renderer"),
    )
    with pytest.raises(ValueError, match="Unknown reviewed"):
        prepare_potential_response_figure(
            refs, selection, _figure_spec(85.0, 100.0)
        )


def test_reviewed_native_preparation_rejects_unsupported_or_missing_selection() -> None:
    refs = build_c_references(
        PotentialResponseResult(_prepared_reviewed_payload())
    )
    with pytest.raises(PotentialResponseReportError, match="Unsupported reviewed figure"):
        prepare_potential_response_figure(
            refs,
            {
                "figure_id": "area_widths",
                "group_id": "group-0",
                "model_id": "R",
                "record_id": "synthetic-1",
            },
            _figure_spec(85.0, 100.0),
        )
    with pytest.raises(PotentialResponseReportError, match="missing fields"):
        prepare_potential_response_figure(
            refs,
            {"figure_id": "native_fit_residual", "group_id": "group-0", "model_id": "R"},
            _figure_spec(85.0, 100.0),
        )


def test_reviewed_native_preparation_requires_explicit_page_geometry() -> None:
    with pytest.raises(TypeError):
        PotentialFigureSpec()

    refs = build_c_references(
        PotentialResponseResult(_prepared_reviewed_payload())
    )
    selection = PotentialFigureSelection(
        "native_fit_residual", "group-0", "R", "synthetic-1"
    )
    with pytest.raises(TypeError, match="PotentialFigureSpec"):
        prepare_potential_response_figure(refs, selection, None)


def test_reviewed_spec_enforces_600_dpi_and_upward_png_density() -> None:
    with pytest.raises(ValueError, match="nominal 600 dpi"):
        FixedPageSpec(85.0, 100.0, dpi=300)

    invalid_page = FixedPageSpec(85.0, 100.0)
    object.__setattr__(invalid_page, "dpi", 599)
    with pytest.raises(ValueError, match="exactly the nominal 600 dpi"):
        PotentialFigureSpec(page=invalid_page)

    spec = _figure_spec(85.0, 100.0)
    assert spec.page.dpi == 600
    assert spec.page.pixel_size == (2008, 2362)
    assert spec.page.png_density_ppm == 23623


def test_reviewed_native_preparation_rejects_missing_required_stored_arrays() -> None:
    payload = _prepared_reviewed_payload()
    groups = payload["groups"]
    assert isinstance(groups, list)
    record = groups[0]["models"]["R"]["records"][1]
    assert isinstance(record, dict)
    del record["residual"]
    with pytest.raises(PotentialResponseReportError, match="missing"):
        build_c_references(PotentialResponseResult(payload))
    with pytest.raises(ValueError, match="requires finite x, y, fitted, and raw residual"):
        build_selected_potential_response_figure(
            payload,
            group_id="group-0",
            model_id="R",
            record_id="synthetic-1",
            figsize=_figure_spec(85.0, 100.0).page.figsize,
        )


def test_reviewed_native_renderer_rejects_duplicate_and_mismatched_ids() -> None:
    payload = _prepared_reviewed_payload()
    group = payload["groups"][0]
    model = group["models"]["R"]
    duplicate = copy.deepcopy(model["records"][1])
    model["records"].append(duplicate)
    with pytest.raises(ValueError, match="Duplicate reviewed record_id"):
        build_selected_potential_response_figure(
            payload,
            group_id="group-0",
            model_id="R",
            record_id="synthetic-1",
            figsize=(85 / 25.4, 100 / 25.4),
        )

    payload = _prepared_reviewed_payload()
    payload["groups"][0]["models"]["R"]["model_id"] = "mismatched"
    with pytest.raises(ValueError, match="Reviewed model ID mismatch"):
        build_selected_potential_response_figure(
            payload,
            group_id="group-0",
            model_id="R",
            record_id="synthetic-1",
            figsize=(85 / 25.4, 100 / 25.4),
        )


def test_reviewed_native_preparation_has_exact_fixed_page_png_geometry_and_density() -> None:
    refs = build_c_references(
        PotentialResponseResult(_prepared_reviewed_payload())
    )
    spec = _figure_spec(85.0, 100.0)
    prepared = prepare_potential_response_figure(
        refs,
        PotentialFigureSelection("native_fit_residual", "group-0", "R", "synthetic-1"),
        spec,
    )
    png = prepared.asset("png")
    width, height = struct.unpack(">II", png[16:24])
    assert (width, height) == (2008, 2362)
    assert (width, height) == spec.page.pixel_size
    phys = png.find(b"pHYs")
    assert phys > 0
    ppm_x, ppm_y, unit = struct.unpack(">IIB", png[phys + 4 : phys + 13])
    assert (ppm_x, ppm_y, unit) == (
        23623,
        23623,
        1,
    )
    assert (ppm_x, ppm_y, unit) == (
        spec.page.png_density_ppm,
        spec.page.png_density_ppm,
        1,
    )
    pdf = prepared.asset("pdf")
    page = PdfReader(io.BytesIO(pdf)).pages[0]
    width_pt = float(page.mediabox.width)
    height_pt = float(page.mediabox.height)
    assert width_pt == pytest.approx(spec.page.width_mm / 25.4 * 72, abs=0.01)
    assert height_pt == pytest.approx(spec.page.height_mm / 25.4 * 72, abs=0.01)


@pytest.mark.parametrize("pathology", ["flags", "record_id"])
def test_reviewed_native_preparation_rejects_pathological_fixed_page_text(
    pathology: str,
) -> None:
    payload = _prepared_reviewed_payload()
    groups = payload["groups"]
    assert isinstance(groups, list)
    record = groups[0]["models"]["R"]["records"][1]
    assert isinstance(record, dict)
    selected_record_id = "synthetic-1"
    if pathology == "flags":
        record["flags"] = ["F" * 4000]
    else:
        selected_record_id = "record-" + ("X" * 4000)
        record["record_id"] = selected_record_id
        audit = payload["audit"]
        assert isinstance(audit, dict)
        source = audit["records"][1]
        assert isinstance(source, dict)
        source["record_id"] = selected_record_id
        source["source_id"] = selected_record_id
        audit.pop("input_sha256", None)
        audit["input_sha256"] = canonical_sha256(audit)
        payload["input_sha256"] = audit["input_sha256"]
        payload["input_audit"] = copy.deepcopy(audit)
        provenance = payload["provenance"]
        assert isinstance(provenance, dict)
        provenance["input_sha256"] = audit["input_sha256"]
    refs = build_c_references(PotentialResponseResult(payload))
    with pytest.raises(PotentialResponseReportError, match="caption|selection label"):
        prepare_potential_response_figure(
            refs,
            PotentialFigureSelection(
                "native_fit_residual", "group-0", "R", selected_record_id
            ),
            _figure_spec(85.0, 100.0),
        )


def test_reviewed_native_layout_keeps_long_ids_and_legend_outside_curves() -> None:
    payload = _prepared_reviewed_payload()
    group = payload["groups"][0]
    group["group_id"] = _HASH
    record = group["models"]["R"]["records"][1]
    record["record_id"] = "synthetic/native-source/cohort-A/individual-record-1.asc"
    record["components"] = [
        [value / 5 for value in record["components"][0]] for _ in range(5)
    ]
    figure = build_selected_potential_response_figure(
        payload,
        group_id=_HASH,
        model_id="R",
        record_id=record["record_id"],
        figsize=(85 / 25.4, 140 / 25.4),
    )
    try:
        observed, residual = figure.axes
        renderer = figure.canvas.get_renderer()
        legend = observed.get_legend().get_window_extent(renderer)
        assert not legend.overlaps(observed.get_window_extent(renderer))
        assert not legend.overlaps(residual.get_window_extent(renderer))
        assert figure.bbox.contains(legend.x0, legend.y0)
        assert figure.bbox.contains(legend.x1, legend.y1)
        assert not observed.get_xlabel()
        assert not legend.overlaps(residual.xaxis.label.get_window_extent(renderer))
        np.testing.assert_array_equal(observed.lines[0].get_ydata(), record["y"])
        np.testing.assert_array_equal(residual.lines[0].get_ydata(), record["residual"])
        assert residual.get_legend() is None
        assert not residual.texts
        assert "whitened residuals not shown" in " ".join(
            figure.texts[0].get_text().split()
        )
        assert "uncalibrated" not in figure.texts[0].get_text()
    finally:
        figure.clear()


def test_reviewed_native_preparation_failure_and_cancel_leave_no_prepared_bytes(
    monkeypatch,
) -> None:
    refs = build_c_references(
        PotentialResponseResult(_prepared_reviewed_payload())
    )
    selection = PotentialFigureSelection(
        "native_fit_residual", "group-0", "R", "synthetic-1"
    )
    with pytest.raises(RuntimeError, match="cancelled"):
        prepare_potential_response_figure(
            refs,
            selection,
            _figure_spec(85.0, 100.0),
            cancel_check=lambda: True,
        )
    def fail_export(*_args, **_kwargs):
        raise RuntimeError("staging failure")

    real_export = potential_response_reporting.export_fixed_page_figure
    monkeypatch.setattr(
        potential_response_reporting, "export_fixed_page_figure", fail_export
    )
    with pytest.raises(RuntimeError, match="staging failure"):
        prepare_potential_response_figure(
            refs, selection, _figure_spec(85.0, 100.0)
        )

    staging_paths: list[Path] = []
    real_rmtree = potential_response_reporting.shutil.rmtree

    def fail_cleanup(path, *args, **kwargs):
        staging_paths.append(Path(path))
        raise OSError("owned staging deletion denied")

    monkeypatch.setattr(
        "sers_core.potential_response_reporting.shutil",
        SimpleNamespace(rmtree=fail_cleanup),
    )
    monkeypatch.setattr(
        potential_response_reporting, "export_fixed_page_figure", real_export
    )
    with pytest.raises(PotentialResponseReportError, match="cleanup failed"):
        prepare_potential_response_figure(
            refs, selection, _figure_spec(85.0, 100.0)
        )
    for path in staging_paths:
        real_rmtree(path, ignore_errors=True)

    staging_paths.clear()
    monkeypatch.setattr(
        potential_response_reporting, "export_fixed_page_figure", fail_export
    )
    with pytest.raises(RuntimeError, match="staging failure") as primary:
        prepare_potential_response_figure(
            refs, selection, _figure_spec(85.0, 100.0)
        )
    assert any("cleanup failed" in note for note in primary.value.__notes__)
    for path in staging_paths:
        real_rmtree(path, ignore_errors=True)


def _counterfactual_figure_spec() -> PotentialFigureSpec:
    return PotentialFigureSpec(
        page=FixedPageSpec(85.0, 140.0, formats=("pdf", "png")),
        layout_revision="counterfactual-shapley/v1",
        renderer_policy=(
            "matplotlib-publication-fixed-page/counterfactual-shapley/v1"
        ),
    )


def test_reviewed_shapley_preparation_selects_explicit_target_and_preserves_reference(
    monkeypatch,
) -> None:
    payload = _selected_counterfactual_reviewed_payload()
    counterfactual_rows = payload["groups"][1]["models"]["RS"]["observables"][
        "counterfactuals"
    ]["records"]
    assert [row["record_id"] for row in counterfactual_rows] == [
        "synthetic-0",
        "synthetic-target",
    ]
    refs = build_c_references(PotentialResponseResult(payload))
    selection = PotentialFigureSelection(
        "counterfactual_shapley",
        "group-1",
        "RS",
        "synthetic-target",
    )
    spec = _counterfactual_figure_spec()
    monkeypatch.setattr(
        "sers_core.potential_response_reporting.build_c_references",
        lambda *_args, **_kwargs: pytest.fail("C references must not be rebuilt"),
    )
    prepared = prepare_potential_response_figure(refs, selection, spec)
    assert prepared.selection == selection
    assert prepared.result_ref.sha256 == refs.result_ref.sha256
    assert prepared.evidence_ref.sha256 == refs.evidence_ref.sha256
    assert prepared.asset("pdf").startswith(b"%PDF")
    assert prepared.asset("png").startswith(b"\x89PNG\r\n\x1a\n")
    assert prepared.prepared_sha256 == prepared.to_dict()["prepared_sha256"]
    png = prepared.asset("png")
    assert struct.unpack(">II", png[16:24]) == spec.page.pixel_size
    phys = png.find(b"pHYs")
    assert phys > 0
    assert struct.unpack(">IIB", png[phys + 4 : phys + 13]) == (
        spec.page.png_density_ppm,
        spec.page.png_density_ppm,
        1,
    )
    page = PdfReader(io.BytesIO(prepared.asset("pdf"))).pages[0]
    assert float(page.mediabox.width) == pytest.approx(
        spec.page.width_mm / 25.4 * 72,
        abs=0.01,
    )
    assert float(page.mediabox.height) == pytest.approx(
        spec.page.height_mm / 25.4 * 72,
        abs=0.01,
    )
    assert all(
        asset.sha256 == hashlib.sha256(asset.data).hexdigest()
        and asset.byte_length == len(asset.data)
        for asset in prepared.assets
    )


    figure = build_selected_potential_response_figure(
        payload,
        group_id="group-1",
        model_id="RS",
        record_id="synthetic-target",
        figsize=spec.page.figsize,
        figure_id="counterfactual_shapley",
    )
    try:
        assert len(figure.axes) == 3
        assert [patch.get_height() for patch in figure.axes[0].patches] == [
            0.0,
            2.0,
            3.0,
        ]
        assert not figure.axes[1].patches
        assert not figure.axes[2].patches
        assert [
            label.get_text() for label in figure.axes[0].get_xticklabels()
        ] == ["center", "relative_proportion", "width"]
        assert [axis.get_title() for axis in figure.axes] == [
            "Analytic summed-profile apex",
            "Finite-window centroid",
            "Rigid registration shift",
        ]
        caption = " ".join(figure.texts[0].get_text().split())
        panel_text = " ".join(
            text.get_text() for axis in figure.axes for text in axis.texts
        )
        assert "synthetic-target" in caption
        assert "synthetic-0" in caption
        assert "group status: complete" in caption
        assert "model status: converged" in caption
        assert "model flags: none recorded" in caption
        assert "centroid_not_recorded" in panel_text
        assert "conservation_false" in panel_text
        assert "(not_recorded)" not in caption
        renderer = figure.canvas.get_renderer()
        inverse = figure.transFigure.inverted()
        for axis in figure.axes:
            status_artist = next(
                text for text in axis.texts if text.get_text().startswith("status:")
            )
            status_bbox = status_artist.get_window_extent(renderer).transformed(
                inverse
            )
            axis_bbox = axis.get_position()
            assert status_bbox.y0 >= axis_bbox.y1
            assert not status_bbox.overlaps(axis_bbox)
            assert not status_bbox.overlaps(
                axis.title.get_window_extent(renderer).transformed(inverse)
            )
            assert all(
                not status_bbox.overlaps(other.get_position())
                for other in figure.axes
                if other is not axis
            )
    finally:
        figure.clear()
        figure.set_canvas(None)


def _area_width_reviewed_payload() -> dict[str, object]:
    """Coherent closed-C fixture with a non-first group/model/observable row."""

    payload = _cc_observable_reviewed_payload()
    groups = payload["groups"]
    assert isinstance(groups, list)
    source_group = groups[0]
    assert isinstance(source_group, dict)
    source_models = source_group["models"]
    assert isinstance(source_models, dict)
    source_model = source_models["R"]
    assert isinstance(source_model, dict)
    source_record = copy.deepcopy(source_model["records"][0])
    assert isinstance(source_record, dict)
    source_record["record_id"] = "area-target"
    source_record["voltage"] = 0.0  # Same voltage; record ID remains identity.
    source_audit = payload["audit"]["records"]
    assert isinstance(source_audit, list)
    source = copy.deepcopy(source_audit[0])
    assert isinstance(source, dict)
    source["record_id"] = "area-target"
    source["source_id"] = "area-target"
    source["voltage"] = 0.0
    source_audit.append(source)

    selected_model = copy.deepcopy(source_model)
    selected_model["model_id"] = "RS"
    selected_model["records"] = [
        copy.deepcopy(source_model["records"][0]),
        source_record,
    ]
    selected_observables = selected_model["observables"]
    assert isinstance(selected_observables, dict)
    selected_observables["model_id"] = "RS"
    first_observable = copy.deepcopy(selected_observables["records"][0])
    target_observable = copy.deepcopy(first_observable)
    assert isinstance(first_observable, dict)
    assert isinstance(target_observable, dict)
    target_observable["record_id"] = "area-target"
    target_observable["voltage"] = 0.0
    target_components = target_observable["components"]
    assert isinstance(target_components, dict)
    target_components["CC_low"]["full_axis_area"] = 7.5
    target_components["CC_low"]["area"] = 7.5
    target_components["CC_low"]["fit_area"] = 7.5
    target_components["CC_low"]["observed_fwhm_cm1"] = None
    target_components["CC_low"]["fwhm_cm1"] = None
    target_components["CC_low"]["observed_fwhm_status"] = "unavailable"
    target_components["CC_low"]["continuous_envelope"]["fwhm_cm1"] = None
    target_components["CC_low"]["continuous_envelope"]["fwhm_status"] = "unavailable"
    selected_observables["records"] = [first_observable, target_observable]
    selected_observables["components"]["CC_low"].append(
        copy.deepcopy(target_components["CC_low"])
    )
    selected_observables["components"]["CC_mid"].append(
        copy.deepcopy(target_components["CC_mid"])
    )
    selected_observables["components"]["CC_high"].append(
        copy.deepcopy(target_components["CC_high"])
    )
    selected_observables["ratios"] = {
        "CC_low/CC_mid": {
            "numerator": "CC_low",
            "denominator": "CC_mid",
            "series": [
                {
                    "record_id": "synthetic-0",
                    "voltage": 0.0,
                    "value": 1.25,
                    "log_ratio": float(np.log(1.25)),
                    "status": "available",
                    "log_status": "available",
                },
                {
                    "record_id": "area-target",
                    "voltage": 0.0,
                    "value": 3.25,
                    "log_ratio": float(np.log(3.25)),
                    "status": "available",
                    "log_status": "available",
                },
            ],
            "epsilon": "none",
        }
    }
    target_group = copy.deepcopy(source_group)
    assert isinstance(target_group, dict)
    target_group["group_id"] = "area-group"
    target_models = target_group["models"]
    assert isinstance(target_models, dict)
    target_models["RS"] = selected_model
    target_group["models"] = target_models
    groups.append(target_group)
    _refresh_audit_hash(payload)
    return payload


def test_area_width_selection_is_closed_and_keeps_legacy_serialization() -> None:
    native = PotentialFigureSelection(
        "native_fit_residual", "group-0", "R", "synthetic-1"
    )
    assert native.to_dict() == {
        "figure_id": "native_fit_residual",
        "group_id": "group-0",
        "model_id": "R",
        "record_id": "synthetic-1",
    }
    with pytest.raises(PotentialResponseReportError, match="does not accept"):
        PotentialFigureSelection(
            "native_fit_residual",
            "group-0",
            "R",
            "synthetic-1",
            component_role="CC_low",
        )
    component = PotentialFigureSelection(
        "area_widths",
        "area-group",
        "RS",
        "area-target",
        component_role="CC_low",
        component_candidate_id="candidate-cc-low",
    )
    assert component.to_dict()["component_role"] == "CC_low"
    with pytest.raises(PotentialResponseReportError, match="requires both"):
        PotentialFigureSelection(
            "area_widths",
            "area-group",
            "RS",
            "area-target",
            component_role="CC_low",
        )
    ratio = PotentialFigureSelection(
        "area_widths",
        "area-group",
        "RS",
        "area-target",
        ratio_numerator="CC_low",
        ratio_denominator="CC_mid",
    )
    assert ratio.to_dict()["ratio_numerator"] == "CC_low"
    assert ratio.to_dict()["ratio_denominator"] == "CC_mid"
    with pytest.raises(PotentialResponseReportError, match="ordered"):
        PotentialFigureSelection(
            "area_widths",
            "area-group",
            "RS",
            "area-target",
            ratio_numerator="CC_mid",
        )


def test_area_width_component_uses_recorded_area_and_analytic_width_only() -> None:
    payload = _area_width_reviewed_payload()
    figure = build_selected_potential_response_figure(
        payload,
        group_id="area-group",
        model_id="RS",
        record_id="area-target",
        figsize=(85 / 25.4, 100 / 25.4),
        figure_id="area_widths",
        component_role="CC_low",
        component_candidate_id="candidate-cc-low",
    )
    try:
        area_axis, width_axis = figure.axes
        assert area_axis.patches[0].get_height() == pytest.approx(7.5)
        # Analytic width is deliberately unavailable despite a finite raw
        # parameter width in the admitted model record.
        assert not width_axis.patches
        assert any(
            "width status=unavailable" in " ".join(text.get_text().split())
            for text in width_axis.texts
        )
        caption = " ".join(text.get_text() for text in figure.texts)
        assert "area-target" in caption
        assert width_axis.get_title() == "Analytic observed FWHM\n(cm^-1)"
        assert area_axis.get_ylabel() == "Area (counts*cm^-1)"
        assert "fwhm_cm1" not in caption
    finally:
        figure.clear()


def test_area_width_ratio_preserves_order_and_stored_status_without_recomputation() -> None:
    payload = _area_width_reviewed_payload()
    figure = build_selected_potential_response_figure(
        payload,
        group_id="area-group",
        model_id="RS",
        record_id="area-target",
        figsize=(85 / 25.4, 100 / 25.4),
        figure_id="area_widths",
        ratio_numerator="CC_low",
        ratio_denominator="CC_mid",
    )
    try:
        axis = figure.axes[0]
        assert axis.patches[0].get_height() == pytest.approx(3.25)
        assert "CC_low/CC_mid" in " ".join(text.get_text() for text in figure.texts)
    finally:
        figure.clear()
    with pytest.raises(ValueError, match="not recorded"):
        build_selected_potential_response_figure(
            payload,
            group_id="area-group",
            model_id="RS",
            record_id="area-target",
            figsize=(85 / 25.4, 100 / 25.4),
            figure_id="area_widths",
            ratio_numerator="CC_mid",
            ratio_denominator="CC_low",
        )
    ratios = payload["groups"][1]["models"]["RS"]["observables"]["ratios"]
    ratios["CC_low/CC_mid"]["series"][1].update(
        value=None,
        log_ratio=None,
        status="unavailable_requires_detected_positive_separated_areas",
        log_status="unavailable_requires_detected_positive_separated_areas",
    )
    figure = build_selected_potential_response_figure(
        payload,
        group_id="area-group",
        model_id="RS",
        record_id="area-target",
        figsize=(85 / 25.4, 100 / 25.4),
        figure_id="area_widths",
        ratio_numerator="CC_low",
        ratio_denominator="CC_mid",
    )
    try:
        assert not figure.axes[0].patches
        all_text = " ".join(
            [
                *(text.get_text() for text in figure.texts),
                *(text.get_text() for axis in figure.axes for text in axis.texts),
            ]
        )
        assert "detected-positive-separated" in "".join(all_text.split())
    finally:
        figure.clear()


@pytest.mark.parametrize("mode", ["component", "ratio"])
def test_area_width_full_preparation_preserves_refs_assets_and_geometry(
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
) -> None:
    payload = _area_width_reviewed_payload()
    refs = build_c_references(PotentialResponseResult(payload))
    selection = (
        PotentialFigureSelection(
            "area_widths",
            "area-group",
            "RS",
            "area-target",
            component_role="CC_low",
            component_candidate_id="candidate-cc-low",
        )
        if mode == "component"
        else PotentialFigureSelection(
            "area_widths",
            "area-group",
            "RS",
            "area-target",
            ratio_numerator="CC_low",
            ratio_denominator="CC_mid",
        )
    )
    spec = PotentialFigureSpec.for_figure(
        "area_widths",
        page=FixedPageSpec(85.0, 100.0, formats=("pdf", "png")),
    )
    monkeypatch.setattr(
        "sers_core.potential_response_reporting.build_c_references",
        lambda *_args, **_kwargs: pytest.fail(
            "area preparation must not rebuild C references"
        ),
    )
    monkeypatch.setattr(
        "sers_core.potential_response_plotting._acf",
        lambda *_args, **_kwargs: pytest.fail(
            "area preparation must not compute diagnostics"
        ),
    )
    prepared = prepare_potential_response_figure(refs, selection, spec)
    assert prepared.selection == selection
    assert prepared.result_sha256 == refs.result_ref.sha256
    assert prepared.evidence_sha256 == refs.evidence_ref.sha256
    assert prepared.prepared_sha256 == prepared.to_dict()["prepared_sha256"]
    assert set(asset.format for asset in prepared.assets) == {"pdf", "png"}
    assert all(
        asset.sha256 == hashlib.sha256(asset.data).hexdigest()
        and asset.byte_length == len(asset.data)
        for asset in prepared.assets
    )
    png = prepared.asset("png")
    assert struct.unpack(">II", png[16:24]) == spec.page.pixel_size
    phys = png.find(b"pHYs")
    assert phys > 0
    assert struct.unpack(">IIB", png[phys + 4 : phys + 13]) == (
        spec.page.png_density_ppm,
        spec.page.png_density_ppm,
        1,
    )
    page = PdfReader(io.BytesIO(prepared.asset("pdf"))).pages[0]
    assert float(page.mediabox.width) == pytest.approx(
        spec.page.width_mm / 25.4 * 72,
        abs=0.01,
    )
    assert float(page.mediabox.height) == pytest.approx(
        spec.page.height_mm / 25.4 * 72,
        abs=0.01,
    )


@pytest.mark.parametrize("mode", ["component", "ratio"])
@pytest.mark.parametrize("value", [1e-8, 1e8])
def test_area_width_scaled_ticks_do_not_overlap_status_headers(
    mode: str, value: float,
) -> None:
    payload = _area_width_reviewed_payload()
    observables = payload["groups"][1]["models"]["RS"]["observables"]
    if mode == "component":
        metric = observables["records"][1]["components"]["CC_low"]
        for name in ("full_axis_area", "area", "fit_area"):
            metric[name] = value
        observables["components"]["CC_low"][1] = copy.deepcopy(metric)
        selection = {
            "component_role": "CC_low",
            "component_candidate_id": "candidate-cc-low",
        }
    else:
        observables["ratios"]["CC_low/CC_mid"]["series"][1].update(
            value=value, log_ratio=float(np.log(value))
        )
        selection = {
            "ratio_numerator": "CC_low",
            "ratio_denominator": "CC_mid",
        }
    figure = build_selected_potential_response_figure(
        payload,
        group_id="area-group",
        model_id="RS",
        record_id="area-target",
        figsize=(85 / 25.4, 100 / 25.4),
        figure_id="area_widths",
        **selection,
    )
    try:
        axis = figure.axes[0]
        assert axis.patches[0].get_height() == value
        assert axis.yaxis.get_offset_text().get_text() == ""
        assert any("e" in label.get_text() for label in axis.get_yticklabels())
    finally:
        figure.clear()


@pytest.mark.parametrize(
    ("component_role", "component_candidate_id", "expected"),
    [
        ("unknown-role", "candidate-cc-low", "not declared"),
        ("CC_low", "unknown-candidate", "does not match sealed settings"),
    ],
)
def test_area_width_unavailable_preparation_rejects_unknown_component_identity(
    component_role: str,
    component_candidate_id: str,
    expected: str,
) -> None:
    payload = _area_width_reviewed_payload()
    target_observable = payload["groups"][1]["models"]["RS"]["observables"][
        "records"
    ][1]
    target_observable.clear()
    target_observable.update(
        {
            "record_id": "area-target",
            "status": "unavailable",
            "reason": "component_observables_not_recorded",
            "components": {},
        }
    )
    mirrors = payload["groups"][1]["models"]["RS"]["observables"]["components"]
    for series in mirrors.values():
        series[1] = {}
    refs = build_c_references(PotentialResponseResult(payload))
    spec = PotentialFigureSpec.for_figure(
        "area_widths",
        page=FixedPageSpec(85.0, 100.0, formats=("pdf", "png")),
    )
    with pytest.raises(PotentialResponseReportError, match=expected):
        prepare_potential_response_figure(
            refs,
            PotentialFigureSelection(
                "area_widths",
                "area-group",
                "RS",
                "area-target",
                component_role=component_role,
                component_candidate_id=component_candidate_id,
            ),
            spec,
        )


def test_area_width_unavailable_component_shows_observable_status_and_reason() -> None:
    payload = _area_width_reviewed_payload()
    target_observable = payload["groups"][1]["models"]["RS"]["observables"][
        "records"
    ][1]
    target_observable.clear()
    target_observable.update(
        {
            "record_id": "area-target",
            "status": "unavailable",
            "reason": "component_observables_not_recorded",
            "components": {},
        }
    )
    mirrors = payload["groups"][1]["models"]["RS"]["observables"]["components"]
    for series in mirrors.values():
        series[1] = {}
    figure = build_selected_potential_response_figure(
        payload,
        group_id="area-group",
        model_id="RS",
        record_id="area-target",
        figsize=(85 / 25.4, 100 / 25.4),
        figure_id="area_widths",
        component_role="CC_low",
        component_candidate_id="candidate-cc-low",
    )
    try:
        headers = "".join(
            text.get_text() for axis in figure.axes for text in axis.texts
        )
        headers = "".join(headers.split())
        caption = "".join(
            "".join(text.get_text() for text in figure.texts).split()
        )
        assert "areastatus=unavailable" in headers
        assert "widthstatus=unavailable" in headers
        assert "value=unavailable" in headers
        assert "component_observables_not_recorded" in caption
        assert figure.axes[0].get_ylabel() == "Area (counts*cm^-1)"
        assert figure.axes[1].get_title() == "Analytic observed FWHM\n(cm^-1)"
    finally:
        figure.clear()
    refs = build_c_references(PotentialResponseResult(payload))
    projected = next(
        item
        for item in refs.result_ref.to_dict()["projection"]["derived"]
        if item["group_id"] == "area-group" and item["model_id"] == "RS"
    )
    assert projected["records"][1]["status"] == "unavailable"
    assert not projected["records"][1]["components"]
    assert len(projected["components"]["CC_low"]) == 1
    prepared = prepare_potential_response_figure(
        refs,
        PotentialFigureSelection(
            "area_widths",
            "area-group",
            "RS",
            "area-target",
            component_role="CC_low",
            component_candidate_id="candidate-cc-low",
        ),
        PotentialFigureSpec.for_figure(
            "area_widths",
            page=FixedPageSpec(85.0, 100.0, formats=("pdf", "png")),
        ),
    )
    assert prepared.asset("png").startswith(b"\x89PNG\r\n\x1a\n")


@pytest.mark.parametrize("components", [None, [], {"unknown": 1}])
def test_area_width_unavailable_components_fail_closed(components: object) -> None:
    payload = _area_width_reviewed_payload()
    payload["groups"][1]["models"]["RS"]["observables"]["records"][1] = {
        "record_id": "area-target",
        "status": "unavailable",
        "reason": "component_observables_not_recorded",
        "components": components,
    }
    with pytest.raises(PotentialResponseReportError, match="empty object"):
        build_c_references(PotentialResponseResult(payload))


@pytest.mark.parametrize("mutation", ["nonempty", "nonmapping", "missing", "available_empty"])
def test_area_width_unavailable_mirror_is_bound_to_record_status(mutation: str) -> None:
    payload = _area_width_reviewed_payload()
    observables = payload["groups"][1]["models"]["RS"]["observables"]
    observables["records"][1] = {
        "record_id": "area-target",
        "status": "unavailable",
        "reason": "component_observables_not_recorded",
        "components": {},
    }
    for series in observables["components"].values():
        series[1] = {}
    series = observables["components"]["CC_low"]
    if mutation == "nonempty":
        series[1] = copy.deepcopy(series[0])
    elif mutation == "nonmapping":
        series[1] = []
    elif mutation == "missing":
        series.pop()
    else:
        series[0] = {}
    with pytest.raises(PotentialResponseReportError):
        build_c_references(PotentialResponseResult(payload))


def test_area_width_spec_factory_and_join_integrity_fail_before_render() -> None:
    spec = PotentialFigureSpec.for_figure(
        "area_widths",
        page=FixedPageSpec(85.0, 100.0, formats=("pdf", "png")),
    )
    assert spec.layout_revision == "area-widths/v1"
    with pytest.raises(PotentialResponseReportError, match="Unsupported reviewed"):
        PotentialFigureSpec.for_figure(
            "unknown",
            page=FixedPageSpec(85.0, 100.0, formats=("pdf", "png")),
        )
    payload = _area_width_reviewed_payload()
    model = payload["groups"][1]["models"]["RS"]
    model["observables"]["records"][1]["voltage"] = 1.0
    with pytest.raises(ValueError, match="voltage mismatch"):
        build_selected_potential_response_figure(
            payload,
            group_id="area-group",
            model_id="RS",
            record_id="area-target",
            figsize=spec.page.figsize,
            figure_id="area_widths",
            component_role="CC_low",
            component_candidate_id="candidate-cc-low",
        )
    tampered = _area_width_reviewed_payload()
    tampered["groups"][1]["models"]["RS"]["observables"]["records"][1][
        "voltage"
    ] = 1.0
    tampered_refs = build_c_references(PotentialResponseResult(tampered))
    with pytest.raises(PotentialResponseReportError, match="voltage mismatch"):
        prepare_potential_response_figure(
            tampered_refs,
            PotentialFigureSelection(
                "area_widths",
                "area-group",
                "RS",
                "area-target",
                component_role="CC_low",
                component_candidate_id="candidate-cc-low",
            ),
            spec,
        )


def test_area_width_rejects_impossible_caption_without_truncation() -> None:
    payload = _area_width_reviewed_payload()
    payload["groups"][1]["group_id"] = "area-group-" + ("X" * 4000)
    with pytest.raises(ValueError, match="area-widths caption"):
        build_selected_potential_response_figure(
            payload,
            group_id=payload["groups"][1]["group_id"],
            model_id="RS",
            record_id="area-target",
            figsize=(85 / 25.4, 100 / 25.4),
            figure_id="area_widths",
            component_role="CC_low",
            component_candidate_id="candidate-cc-low",
        )


def test_area_width_rejects_impossible_component_identity_without_truncation() -> None:
    payload = _area_width_reviewed_payload()
    long_candidate = "candidate-" + ("X" * 4000)
    settings = payload["settings"]
    settings["bands"][0]["candidate_id"] = long_candidate
    payload["settings_sha256"] = canonical_sha256(settings)
    component = payload["groups"][1]["models"]["RS"]["observables"]["records"][1][
        "components"
    ]["CC_low"]
    component["candidate_id"] = long_candidate
    with pytest.raises(ValueError, match="caption|axis label|fixed-page bounds"):
        build_selected_potential_response_figure(
            payload,
            group_id="area-group",
            model_id="RS",
            record_id="area-target",
            figsize=(85 / 25.4, 100 / 25.4),
            figure_id="area_widths",
            component_role="CC_low",
            component_candidate_id=long_candidate,
        )


def test_reviewed_shapley_tiny_values_do_not_overlap_status_annotations() -> None:
    payload = _selected_counterfactual_reviewed_payload()
    target = payload["groups"][1]["models"]["RS"]["observables"]["counterfactuals"][
        "records"
    ][1]
    values = {"center": 1e-16, "relative_proportion": 2e-16, "width": 3e-16}
    target["shapley"]["apex_cm1"]["values"] = values
    figure = build_selected_potential_response_figure(
        payload,
        group_id="group-1",
        model_id="RS",
        record_id="synthetic-target",
        figsize=(180 / 25.4, 180 / 25.4),
        figure_id="counterfactual_shapley",
    )
    try:
        renderer = figure.canvas.get_renderer()
        axis = figure.axes[0]
        assert [bar.get_height() for bar in axis.patches] == list(values.values())
        assert len(axis.texts) == 1
        offset = axis.yaxis.get_offset_text()
        if offset.get_text():
            assert not offset.get_window_extent(renderer).overlaps(
                axis.texts[0].get_window_extent(renderer)
            )
    finally:
        figure.clear()
        figure.set_canvas(None)


def test_reviewed_shapley_omits_absent_reference_status_as_unavailable() -> None:
    payload = _selected_counterfactual_reviewed_payload()
    reference_record = payload["groups"][1]["models"]["RS"]["records"][0]
    assert isinstance(reference_record, dict)
    reference_record.pop("status")
    _refresh_audit_hash(payload)
    figure = build_selected_potential_response_figure(
        payload,
        group_id="group-1",
        model_id="RS",
        record_id="synthetic-target",
        figsize=_counterfactual_figure_spec().page.figsize,
        figure_id="counterfactual_shapley",
    )
    try:
        caption = " ".join(figure.texts[0].get_text().split())
        assert "synthetic-0 (0 V, status: not recorded)" in caption
        assert "synthetic-0 (0 V, status: unavailable)" not in caption
    finally:
        figure.clear()
        figure.set_canvas(None)


def test_reviewed_shapley_rejects_selection_spec_family_mismatch() -> None:
    refs = build_c_references(
        PotentialResponseResult(_selected_counterfactual_reviewed_payload())
    )
    with pytest.raises(PotentialResponseReportError, match="family mismatch"):
        prepare_potential_response_figure(
            refs,
            PotentialFigureSelection(
                "counterfactual_shapley",
                "group-1",
                "RS",
                "synthetic-target",
            ),
            _figure_spec(85.0, 140.0),
        )


@pytest.mark.parametrize(
    "case",
    ["wrong_scope", "duplicate"],
)
def test_reviewed_shapley_rejects_duplicate_or_wrong_scope_ids(
    case,
) -> None:
    payload = _selected_counterfactual_reviewed_payload()
    counterfactuals = payload["groups"][1]["models"]["RS"]["observables"][
        "counterfactuals"
    ]
    assert isinstance(counterfactuals, dict)
    if case == "wrong_scope":
        source_records = payload["audit"]["records"]
        assert isinstance(source_records, list)
        outside = copy.deepcopy(source_records[0])
        assert isinstance(outside, dict)
        outside["record_id"] = "outside-model"
        outside["source_id"] = "outside-model"
        source_records.append(outside)
        counterfactuals["reference_record_id"] = "outside-model"
        expected = "outside model_id"
    else:
        counterfactuals["records"].append(copy.deepcopy(counterfactuals["records"][0]))
        expected = "Duplicate reviewed counterfactual"
    _refresh_audit_hash(payload)
    refs = build_c_references(PotentialResponseResult(payload))
    with pytest.raises(PotentialResponseReportError, match=expected):
        prepare_potential_response_figure(
            refs,
            PotentialFigureSelection(
                "counterfactual_shapley",
                "group-1",
                "RS",
                "synthetic-target",
            ),
            _counterfactual_figure_spec(),
        )


@pytest.mark.parametrize("mismatch", ["target", "reference"])
def test_reviewed_shapley_rejects_counterfactual_voltage_mismatch(
    mismatch,
) -> None:
    payload = _selected_counterfactual_reviewed_payload()
    counterfactuals = payload["groups"][1]["models"]["RS"]["observables"][
        "counterfactuals"
    ]
    assert isinstance(counterfactuals, dict)
    rows = counterfactuals["records"]
    assert isinstance(rows, list)
    if mismatch == "target":
        target_row = rows[1]
        assert isinstance(target_row, dict)
        target_row["voltage"] = 0.25
    else:
        counterfactuals["reference_voltage"] = 0.25
    # Keep the source/audit seal coherent while exercising the reviewed-path
    # binding that ordinary C projection validation intentionally does not add.
    _refresh_audit_hash(payload)
    refs = build_c_references(PotentialResponseResult(payload))
    with pytest.raises(PotentialResponseReportError, match="voltage mismatch"):
        prepare_potential_response_figure(
            refs,
            PotentialFigureSelection(
                "counterfactual_shapley",
                "group-1",
                "RS",
                "synthetic-target",
            ),
            _counterfactual_figure_spec(),
        )


def test_reviewed_shapley_rejects_long_reason_outside_own_panel() -> None:
    payload = _selected_counterfactual_reviewed_payload()
    counterfactuals = payload["groups"][1]["models"]["RS"]["observables"][
        "counterfactuals"
    ]
    assert isinstance(counterfactuals, dict)
    target_row = counterfactuals["records"][1]
    assert isinstance(target_row, dict)
    shapley = target_row["shapley"]
    assert isinstance(shapley, dict)
    centroid = shapley["centroid_cm1"]
    assert isinstance(centroid, dict)
    centroid["reason"] = "unavailable-" + ("reason-" * 1000)
    _refresh_audit_hash(payload)
    refs = build_c_references(PotentialResponseResult(payload))
    with pytest.raises(
        PotentialResponseReportError,
        match=(
            "status text exceeds its own fixed-page panel"
            "|panels exceed the fixed-page layout"
            "|quantity title exceeds its dedicated header band"
        ),
    ):
        prepare_potential_response_figure(
            refs,
            PotentialFigureSelection(
                "counterfactual_shapley",
                "group-1",
                "RS",
                "synthetic-target",
            ),
            _counterfactual_figure_spec(),
        )


def _voltage_trajectories_reviewed_payload() -> dict[str, object]:
    """Build a closed-C trajectory fixture with duplicate voltages and gaps."""

    payload = _cc_observable_reviewed_payload()
    group = payload["groups"][0]
    assert isinstance(group, dict)
    model = group["models"]["R"]
    assert isinstance(model, dict)
    base_record = copy.deepcopy(model["records"][0])
    base_observable = copy.deepcopy(model["observables"]["records"][0])
    base_source = copy.deepcopy(payload["audit"]["records"][0])
    assert isinstance(base_record, dict)
    assert isinstance(base_observable, dict)
    assert isinstance(base_source, dict)
    record_ids = ("trajectory-0", "trajectory-1", "trajectory-2", "trajectory-3")
    voltages = (0.0, 0.0, 1.0, 1.0)
    role_centers = {
        "CC_low": (1925.0, 1926.0, 1927.0, 1928.0),
        "CC_mid": (1975.0, 1976.0, 1977.0, 1978.0),
        "CC_high": (2040.0, 2041.0, 2042.0, 2043.0),
    }
    records: list[dict[str, object]] = []
    observables: list[dict[str, object]] = []
    sources: list[dict[str, object]] = []
    for index, (record_id, voltage) in enumerate(zip(record_ids, voltages)):
        record = copy.deepcopy(base_record)
        assert isinstance(record, dict)
        record["record_id"] = record_id
        record["voltage"] = voltage
        record["y"] = [value + index * 0.1 for value in record["y"]]
        record["components"] = [
            [value + index * 0.1 for value in component]
            for component in record["components"]
        ]
        record["fitted"] = [value + index * 0.1 for value in record["fitted"]]
        record["residual"] = [
            observed - fitted
            for observed, fitted in zip(record["y"], record["fitted"])
        ]
        record["whitened_residual"] = list(record["residual"])
        records.append(record)

        observable = copy.deepcopy(base_observable)
        assert isinstance(observable, dict)
        observable["record_id"] = record_id
        observable["voltage"] = voltage
        components = observable["components"]
        assert isinstance(components, dict)
        for role, centers in role_centers.items():
            component = components[role]
            assert isinstance(component, dict)
            component["location_cm1"] = centers[index]
            component["center_cm1"] = centers[index]
            component["observed_apex_cm1"] = centers[index]
            envelope = component["continuous_envelope"]
            assert isinstance(envelope, dict)
            envelope["apex_cm1"] = centers[index]
            observable["components"][role] = component
        observables.append(observable)

        source = copy.deepcopy(base_source)
        assert isinstance(source, dict)
        source["record_id"] = record_id
        source["source_id"] = record_id
        source["voltage"] = voltage
        source["y"] = list(record["y"])
        sources.append(source)

    model["records"] = records
    model_observables = model["observables"]
    assert isinstance(model_observables, dict)
    model_observables["records"] = observables
    model_observables["components"] = {
        role: [copy.deepcopy(row["components"][role]) for row in observables]
        for role in role_centers
    }
    trajectories = model_observables["trajectories"]
    assert isinstance(trajectories, dict)
    trajectories.update(
        {
            "reference_voltage": 0.0,
            "u_ref_is_measured_record": True,
            "u_ref_record_id": "trajectory-0",
            "u0": 0.25,
            "voltage": list(voltages),
            "u_relative_to_reference": list(voltages),
            "u_relative_to_u0": [voltage - 0.25 for voltage in voltages],
            "center_modes": {
                "CC_low": "free",
                "CC_mid": "linear",
                "CC_high": "quadratic",
            },
            "fitted_trajectories": {
                "centers_cm1": {
                    role: list(centers) for role, centers in role_centers.items()
                },
                "areas": {role: [1.0] * 4 for role in role_centers},
                "observed_fwhm_cm1": {role: [5.0] * 4 for role in role_centers},
            },
            "free_trajectories": {
                "centers_cm1": {"CC_low": [1925.1, 1926.1, 1927.1, 1928.1]}
            },
            "imposed_linear_predictions": {
                "centers_cm1": {"CC_mid": [1975.2, 1976.2, 1977.2, 1978.2]}
            },
            "imposed_quadratic_predictions": {
                "centers_cm1": {"CC_high": [2040.3, 2041.3, 2042.3, 2043.3]}
            },
            "parameter_slopes": {
                "CC_low": {
                    "center_slope_cm1_per_v": None,
                    "center_curvature_cm1_per_v2": None,
                    "width_log_slope_per_v": None,
                    "center_mode": "free",
                    "linearity_evidence": "not_established_by_imposed_prediction",
                },
                "CC_mid": {
                    "center_slope_cm1_per_v": None,
                    "center_curvature_cm1_per_v2": None,
                    "width_log_slope_per_v": None,
                    "center_mode": "linear",
                    "linearity_evidence": "not_established_by_imposed_prediction",
                },
                "CC_high": {
                    "center_slope_cm1_per_v": None,
                    "center_curvature_cm1_per_v2": None,
                    "width_log_slope_per_v": None,
                    "center_mode": "quadratic",
                    "linearity_evidence": "not_established_by_imposed_prediction",
                },
            },
            "center_delta_from_reference_cm1": {
                role: [0.0, 1.0, 2.0, 3.0] for role in role_centers
            },
            "conditional_area_relative_to_reference": {
                role: [1.0] * 4 for role in role_centers
            },
            "width_relative_to_reference": {
                role: [1.0] * 4 for role in role_centers
            },
        }
    )
    registration = model_observables["registration"]
    assert isinstance(registration, dict)
    registration_rows = []
    for index, (record_id, voltage) in enumerate(zip(record_ids, voltages)):
        row = copy.deepcopy(registration["series"][0])
        assert isinstance(row, dict)
        row["record_id"] = record_id
        row["voltage"] = voltage
        if index == 0:
            row.update(
                status="reference",
                shift_cm1=0.0,
                scale=1.0,
                loss=0.0,
                reference_difference_is_identity=True,
            )
        elif index == 2:
            row = {
                "record_id": record_id,
                "voltage": voltage,
                "status": "unavailable",
                "reason": "registration_failed",
                "shift_cm1": None,
                "positive_shift_convention": "target_higher_wavenumber",
                "reference_covariance_status": (
                    "not_propagated_point_estimate_only_unless_bootstrap"
                ),
            }
        else:
            row.update(
                status="available",
                reason=None,
                shift_cm1=0.1 * index,
                scale=1.0,
                loss=0.1,
                reference_difference_is_identity=None,
            )
        registration_rows.append(row)
    registration["series"] = registration_rows
    registration["reference_record_id"] = "trajectory-0"
    registration["reference_voltage"] = 0.0
    registration["status"] = "available"

    counterfactuals = model_observables["counterfactuals"]
    assert isinstance(counterfactuals, dict)
    counterfactuals["reference_record_id"] = "trajectory-0"
    counterfactuals["reference_voltage"] = 0.0
    for row in counterfactuals["records"]:
        assert isinstance(row, dict)
        row["record_id"] = "trajectory-0"
        row["voltage"] = 0.0
    for row in counterfactuals["normalized_cc_envelope"]:
        assert isinstance(row, dict)
        row["record_id"] = "trajectory-0"
        row["voltage"] = 0.0
        nested_registration = row.get("registration")
        if isinstance(nested_registration, dict):
            nested_registration["record_id"] = "trajectory-0"
            nested_registration["voltage"] = 0.0

    group["u0"] = model_observables["trajectories"]["u0"]
    payload["settings"]["u0"] = 0.25
    payload["settings_sha256"] = canonical_sha256(payload["settings"])
    if "settings_sha256" in payload["provenance"]:
        payload["provenance"]["settings_sha256"] = payload["settings_sha256"]
    payload["audit"]["records"] = sources
    _refresh_audit_hash(payload)
    return payload


def _retained_linear_trajectory_payload() -> dict[str, object]:
    """Retained-producer-shaped five-row, linear-only trajectory evidence."""

    payload = _voltage_trajectories_reviewed_payload()
    group = payload["groups"][0]
    assert isinstance(group, dict)
    model = group["models"]["R"]
    assert isinstance(model, dict)
    observables = model["observables"]
    assert isinstance(observables, dict)
    records = model["records"]
    observable_records = observables["records"]
    sources = payload["audit"]["records"]
    assert isinstance(records, list)
    assert isinstance(observable_records, list)
    assert isinstance(sources, list)
    retained_voltages = [-0.4, -0.2, 0.0, 0.2, 0.4]
    retained_voltage = retained_voltages[-1]
    for record, observable, source, voltage in zip(
        records, observable_records, sources, retained_voltages
    ):
        assert isinstance(record, dict)
        assert isinstance(observable, dict)
        assert isinstance(source, dict)
        record["voltage"] = voltage
        observable["voltage"] = voltage
        source["voltage"] = voltage

    extra_record = copy.deepcopy(records[-1])
    assert isinstance(extra_record, dict)
    extra_record["record_id"] = "trajectory-4"
    extra_record["voltage"] = retained_voltage
    records.append(extra_record)

    extra_observable = copy.deepcopy(observable_records[-1])
    assert isinstance(extra_observable, dict)
    extra_observable["record_id"] = "trajectory-4"
    extra_observable["voltage"] = retained_voltage
    observable_records.append(extra_observable)

    extra_source = copy.deepcopy(sources[-1])
    assert isinstance(extra_source, dict)
    extra_source["record_id"] = "trajectory-4"
    extra_source["source_id"] = "trajectory-4"
    extra_source["voltage"] = retained_voltage
    extra_source["y"] = list(extra_record["y"])
    sources.append(extra_source)

    component_mirrors = observables["components"]
    assert isinstance(component_mirrors, dict)
    extra_components = extra_observable["components"]
    assert isinstance(extra_components, dict)
    for role, series in component_mirrors.items():
        assert isinstance(series, list)
        series.append(copy.deepcopy(extra_components[role]))

    trajectories = observables["trajectories"]
    assert isinstance(trajectories, dict)
    fitted_centers = trajectories["fitted_trajectories"]["centers_cm1"]
    assert isinstance(fitted_centers, dict)
    linear_predictions: dict[str, list[float]] = {}
    for role, values in fitted_centers.items():
        assert isinstance(values, list)
        values.append(float(values[-1]) + 1.0)
        linear_predictions[role] = [float(value) + 0.2 for value in values]
    for field in ("areas", "observed_fwhm_cm1"):
        series_map = trajectories["fitted_trajectories"][field]
        assert isinstance(series_map, dict)
        for values in series_map.values():
            assert isinstance(values, list)
            values.append(float(values[-1]))
    trajectories.update(
        {
            "reference_voltage": 0.0,
            "u_ref_is_measured_record": True,
            "u_ref_record_id": "trajectory-2",
            "u0": -1.1102230246251566e-17,
            "voltage": retained_voltages,
            "u_relative_to_reference": retained_voltages,
            "u_relative_to_u0": [
                voltage - (-1.1102230246251566e-17)
                for voltage in retained_voltages
            ],
            "center_modes": {
                role: "linear" for role in fitted_centers
            },
            "free_trajectories": {"centers_cm1": {}},
            "imposed_linear_predictions": {
                "centers_cm1": linear_predictions
            },
            "imposed_quadratic_predictions": {"centers_cm1": {}},
            "center_delta_from_reference_cm1": {
                role: [0.0, 1.0, 2.0, 3.0, 4.0]
                for role in fitted_centers
            },
            "conditional_area_relative_to_reference": {
                role: [1.0] * 5 for role in fitted_centers
            },
            "width_relative_to_reference": {
                role: [1.0] * 5 for role in fitted_centers
            },
        }
    )
    for role, slope in trajectories["parameter_slopes"].items():
        assert isinstance(slope, dict)
        slope.update(
            {
                "center_slope_cm1_per_v": 1.0,
                "center_curvature_cm1_per_v2": 0.0,
                "center_mode": "linear",
            }
        )

    counterfactuals = observables["counterfactuals"]
    assert isinstance(counterfactuals, dict)
    counterfactuals["reference_voltage"] = retained_voltages[0]
    for row in counterfactuals["records"]:
        assert isinstance(row, dict)
        row["voltage"] = retained_voltages[0]
    for row in counterfactuals["normalized_cc_envelope"]:
        assert isinstance(row, dict)
        row["voltage"] = retained_voltages[0]
        nested_registration = row.get("registration")
        if isinstance(nested_registration, dict):
            nested_registration["voltage"] = retained_voltages[0]

    registration = observables["registration"]
    assert isinstance(registration, dict)
    registration_rows = registration["series"]
    assert isinstance(registration_rows, list)
    extra_registration = copy.deepcopy(registration_rows[-1])
    assert isinstance(extra_registration, dict)
    extra_registration["record_id"] = "trajectory-4"
    extra_registration["voltage"] = retained_voltage
    registration_rows.append(extra_registration)
    for index, (row, record_id, voltage) in enumerate(
        zip(registration_rows, records, retained_voltages)
    ):
        assert isinstance(row, dict)
        assert isinstance(record_id, dict)
        if index == 2 and "target_native_indices" not in row:
            row = copy.deepcopy(registration_rows[1])
            registration_rows[index] = row
        row["record_id"] = record_id["record_id"]
        row["voltage"] = voltage
        if index == 2:
            row.update(
                status="reference",
                reason=None,
                shift_cm1=0.0,
                scale=1.0,
                loss=0.0,
                reference_difference_is_identity=True,
            )
        else:
            row.update(
                status="available",
                reason=None,
                shift_cm1=float(index - 2) * 0.1,
                scale=1.0,
                loss=0.1,
                reference_difference_is_identity=None,
            )
    registration.update(
        {
            "status": "available",
            "reference_record_id": "trajectory-2",
            "reference_voltage": 0.0,
        }
    )
    group["u0"] = trajectories["u0"]
    model["model_id"] = "RS"
    observables["model_id"] = "RS"
    group["models"] = {"RS": model}
    payload["settings"]["models"] = ["RS"]
    payload["settings"].pop("u0")
    payload["settings_sha256"] = canonical_sha256(payload["settings"])
    _refresh_audit_hash(payload)
    return payload


def _voltage_trajectory_selection(
    role: str = "CC_low",
    candidate: str = "candidate-cc-low",
    record_ids: tuple[str, ...] = ("trajectory-2", "trajectory-3"),
) -> PotentialFigureSelection:
    return PotentialFigureSelection(
        "voltage_trajectories",
        "group-0",
        "R",
        component_role=role,
        component_candidate_id=candidate,
        record_ids=record_ids,
    )


def _voltage_trajectory_figure_spec() -> PotentialFigureSpec:
    return PotentialFigureSpec.for_figure(
        "voltage_trajectories",
        page=FixedPageSpec(85.0, 180.0, formats=("pdf", "png")),
    )


def test_voltage_trajectory_selection_is_family_closed_and_legacy_identity_stable() -> None:
    native = PotentialFigureSelection(
        "native_fit_residual", "group-0", "R", "synthetic-1"
    )
    assert native.to_dict() == {
        "figure_id": "native_fit_residual",
        "group_id": "group-0",
        "model_id": "R",
        "record_id": "synthetic-1",
    }
    assert hash(native) == hash(
        ("native_fit_residual", "group-0", "R", "synthetic-1")
    )
    with pytest.raises(PotentialResponseReportError, match="record_id"):
        PotentialFigureSelection("native_fit_residual", "group-0", "R")
    with pytest.raises(PotentialResponseReportError, match="record_ids"):
        PotentialFigureSelection(
            "native_fit_residual",
            "group-0",
            "R",
            "synthetic-1",
            record_ids=("synthetic-1",),
        )
    selection = _voltage_trajectory_selection()
    assert selection.record_id is None
    assert selection.record_ids == ("trajectory-2", "trajectory-3")
    assert selection.to_dict() == {
        "figure_id": "voltage_trajectories",
        "group_id": "group-0",
        "model_id": "R",
        "record_id": None,
        "record_ids": ["trajectory-2", "trajectory-3"],
        "component_role": "CC_low",
        "component_candidate_id": "candidate-cc-low",
    }
    assert PotentialFigureSelection.from_dict(selection.to_dict()) == selection
    reordered = PotentialFigureSelection(
        "voltage_trajectories",
        "group-0",
        "R",
        record_ids=("trajectory-3", "trajectory-2"),
        component_role="CC_low",
        component_candidate_id="candidate-cc-low",
    )
    assert reordered.record_ids == ("trajectory-3", "trajectory-2")
    with pytest.raises(PotentialResponseReportError, match="unique"):
        PotentialFigureSelection(
            "voltage_trajectories",
            "group-0",
            "R",
            record_ids=("trajectory-2", "trajectory-2"),
            component_role="CC_low",
            component_candidate_id="candidate-cc-low",
        )


def test_voltage_trajectory_preparation_preserves_refs_bytes_geometry_and_scope(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = _voltage_trajectories_reviewed_payload()
    refs = build_c_references(PotentialResponseResult(payload))
    selection = _voltage_trajectory_selection()
    spec = _voltage_trajectory_figure_spec()
    monkeypatch.setattr(
        "sers_core.potential_response_reporting.build_c_references",
        lambda *_args, **_kwargs: pytest.fail(
            "trajectory preparation must not rebuild C references"
        ),
    )
    monkeypatch.setattr(
        "sers_core.potential_response_plotting.build_potential_response_figures",
        lambda *_args, **_kwargs: pytest.fail(
            "trajectory preparation must not use the ordinary dispatcher"
        ),
    )
    monkeypatch.setattr(
        "sers_core.potential_response_plotting._acf",
        lambda *_args, **_kwargs: pytest.fail(
            "trajectory preparation must not compute diagnostics"
        ),
    )
    prepared = prepare_potential_response_figure(refs, selection, spec)
    assert prepared.result_sha256 == refs.result_ref.sha256
    assert prepared.evidence_sha256 == refs.evidence_ref.sha256
    assert prepared.prepared_sha256 == prepared.to_dict()["prepared_sha256"]
    assert set(asset.format for asset in prepared.assets) == {"pdf", "png"}
    assert all(
        asset.sha256 == hashlib.sha256(asset.data).hexdigest()
        and asset.byte_length == len(asset.data)
        for asset in prepared.assets
    )
    png = prepared.asset("png")
    assert struct.unpack(">II", png[16:24]) == spec.page.pixel_size
    phys = png.find(b"pHYs")
    assert phys > 0
    assert struct.unpack(">IIB", png[phys + 4 : phys + 13]) == (
        spec.page.png_density_ppm,
        spec.page.png_density_ppm,
        1,
    )
    page = PdfReader(io.BytesIO(prepared.asset("pdf"))).pages[0]
    assert float(page.mediabox.width) == pytest.approx(
        spec.page.width_mm / 25.4 * 72, abs=0.01
    )
    assert float(page.mediabox.height) == pytest.approx(
        spec.page.height_mm / 25.4 * 72, abs=0.01
    )
    figure = build_selected_potential_response_figure(
        payload,
        group_id="group-0",
        model_id="R",
        record_id=None,
        record_ids=selection.record_ids,
        figsize=spec.page.figsize,
        figure_id="voltage_trajectories",
        component_role="CC_low",
        component_candidate_id="candidate-cc-low",
    )
    try:
        assert len(figure.axes) == 2
        assert "trajectory-0" in " ".join(
            text.get_text() for text in figure.texts
        )
        renderer = figure.canvas.get_renderer()
        for axis in figure.axes:
            legend = axis.get_legend()
            assert legend is not None
            assert not legend.get_window_extent(renderer).overlaps(
                axis.get_window_extent(renderer)
            )
        assert list(figure.axes[0].lines[0].get_xdata()) == [1.0, 1.0]
        assert list(figure.axes[0].lines[0].get_ydata()) == [1927.0, 1928.0]
        assert np.isnan(figure.axes[1].lines[0].get_ydata()[0])
        assert figure.axes[1].lines[0].get_ydata()[1] == pytest.approx(0.3)
    finally:
        figure.clear()
        figure.set_canvas(None)


def test_voltage_trajectory_retained_five_record_linear_shape_prepares() -> None:
    payload = _retained_linear_trajectory_payload()
    refs = build_c_references(PotentialResponseResult(payload))
    selection = PotentialFigureSelection(
        "voltage_trajectories",
        "group-0",
        "RS",
        record_ids=("trajectory-3", "trajectory-4"),
        component_role="CC_mid",
        component_candidate_id="candidate-cc-mid",
    )
    prepared = prepare_potential_response_figure(
        refs,
        selection,
        _voltage_trajectory_figure_spec(),
    )
    assert prepared.asset("pdf").startswith(b"%PDF")
    assert prepared.asset("png").startswith(b"\x89PNG\r\n\x1a\n")
    reader = PdfReader(io.BytesIO(prepared.asset("pdf")))
    page = reader.pages[0]
    text = " ".join(page.extract_text().split())
    assert "U0=-1.1102230246251566e-17 V" in text
    assert "Uref=trajectory-2 @ 0 V" in text
    fonts = page["/Resources"]["/Font"].get_object()
    assert fonts
    for reference in fonts.values():
        font = reference.get_object()
        assert font["/Subtype"] == "/Type0"
        assert font.get("/ToUnicode")
        for descendant in font["/DescendantFonts"]:
            descriptor = descendant.get_object()["/FontDescriptor"].get_object()
            assert descriptor["/FontFile2"].get_object().get_data()
    text_sizes = [
        float(operands[1])
        for operands, operator in ContentStream(page.get_contents(), reader).operations
        if operator == b"Tf"
    ]
    assert text_sizes and min(text_sizes) >= 7.0


def test_voltage_trajectory_rejects_undersized_fixed_page_without_shrink() -> None:
    refs = build_c_references(
        PotentialResponseResult(_voltage_trajectories_reviewed_payload())
    )
    spec = PotentialFigureSpec.for_figure(
        "voltage_trajectories",
        page=FixedPageSpec(85.0, 55.0, formats=("pdf", "png")),
    )
    with pytest.raises(PotentialResponseReportError, match="fixed-page|header band"):
        prepare_potential_response_figure(
            refs, _voltage_trajectory_selection(), spec,
        )


def test_voltage_trajectory_rejects_mismatched_group_origin_after_sealing() -> None:
    payload = _voltage_trajectories_reviewed_payload()
    payload["groups"][0]["u0"] = 42.0
    refs = build_c_references(PotentialResponseResult(payload))
    with pytest.raises(PotentialResponseReportError, match="origin disagrees"):
        prepare_potential_response_figure(
            refs, _voltage_trajectory_selection(), _voltage_trajectory_figure_spec(),
        )


@pytest.mark.parametrize("explicit", [True, False])
def test_voltage_trajectory_rejects_settings_origin_mismatch_after_sealing(explicit) -> None:
    payload = _voltage_trajectories_reviewed_payload()
    if not explicit:
        payload["settings"].pop("u0")
        payload["settings_sha256"] = canonical_sha256(payload["settings"])
    payload["groups"][0]["u0"] = 4.0
    payload["groups"][0]["models"]["R"]["observables"]["trajectories"]["u0"] = 4.0
    refs = build_c_references(PotentialResponseResult(payload))

    with pytest.raises(ValueError, match="origin"):
        prepare_potential_response_figure(
            refs, _voltage_trajectory_selection(), _voltage_trajectory_figure_spec(),
        )


def test_reviewed_trajectory_data_preserves_selected_order_status_and_metric_definitions() -> None:
    payload = _voltage_trajectories_reviewed_payload()
    selection = _voltage_trajectory_selection(record_ids=("trajectory-0", "trajectory-2"))
    prepared = _prepared_data_fixture(payload, selection)

    data = prepare_potential_response_figure_data(prepared)

    rows = _companion_csv_rows(data)
    centers = [row for row in rows if row["observable"] == "fitted_center_cm1"]
    assert [row["source_id"] for row in centers] == ["trajectory-0", "trajectory-2"]
    assert [float(row["voltage_V"]) for row in centers] == [0.0, 1.0]
    assert [float(row["observable_value"]) for row in centers] == [1925.0, 1927.0]
    free = [row for row in rows if row["observable"] == "free_center_cm1"]
    assert [float(row["observable_value"]) for row in free] == [1925.1, 1927.1]
    registration = [row for row in rows if row["observable"] == "registration_shift_cm1"]
    assert [row["status"] for row in registration] == ["reference", "unavailable"]
    assert registration[0]["observable_value"] == "0.0"
    assert registration[1]["observable_value"] == ""
    assert registration[1]["reason"] == "registration_failed"
    assert data.selection == selection


def test_reviewed_potential_metrics_use_stored_values_without_new_observables(monkeypatch) -> None:
    payload = _voltage_trajectories_reviewed_payload()
    model = payload["groups"][0]["models"]["R"]
    for index, row in enumerate(model["observables"]["records"]):
        component = row["components"]["CC_low"]
        component["observed_apex_value"] = 10.0 + index
        component["full_axis_area"] = 100.0 + 2 * index
        component["observed_fwhm_cm1"] = 4.0 + 0.1 * index
        model["observables"]["components"]["CC_low"][index] = copy.deepcopy(component)
    refs = build_c_references(PotentialResponseResult(payload))
    selection = PotentialFigureSelection(
        "voltage_trajectories", "group-0", "R",
        component_role="CC_low", component_candidate_id="candidate-cc-low",
        record_ids=("trajectory-0", "trajectory-2"),
        trajectory_content="component_metrics",
    )
    spec = PotentialFigureSpec.for_figure(
        "voltage_trajectories", page=FixedPageSpec(180, 180, formats=("pdf", "png")),
    )
    monkeypatch.setattr(
        potential_response_reporting, "_plot_csv_rows",
        lambda *_args, **_kwargs: pytest.fail("ordinary numeric export is not preparation"),
    )

    prepared = prepare_potential_response_figure(refs, selection, spec)
    data = prepare_potential_response_figure_data(prepared)

    rows = _companion_csv_rows(data)
    for observable, expected in {
        "observed_apex_value": [10.0, 12.0],
        "full_axis_area": [100.0, 104.0],
        "observed_fwhm_cm1": [4.0, 4.2],
    }.items():
        selected = [row for row in rows if row["observable"] == observable]
        assert [float(row["observable_value"]) for row in selected] == expected
        assert [row["source_id"] for row in selected] == ["trajectory-0", "trajectory-2"]
    assert prepared.selection.to_dict()["trajectory_content"] == "component_metrics"
    legacy = _voltage_trajectory_selection()
    assert "trajectory_content" not in legacy.to_dict()
    assert PotentialFigureSelection.from_dict(legacy.to_dict()) == legacy


def test_voltage_trajectory_rejects_non_cc_registration_definition_after_sealing() -> None:
    payload = _voltage_trajectories_reviewed_payload()
    registration = payload["groups"][0]["models"]["R"]["observables"]["registration"]
    registration["curve_definition"] = "raw_signal"
    refs = build_c_references(PotentialResponseResult(payload))
    with pytest.raises(
        PotentialResponseReportError,
        match="fitted CC-envelope target-native-window",
    ):
        prepare_potential_response_figure(
            refs,
            _voltage_trajectory_selection(),
            _voltage_trajectory_figure_spec(),
        )


def test_voltage_trajectory_unavailable_empty_registration_prepares_with_reason() -> None:
    payload = _voltage_trajectories_reviewed_payload()
    payload["groups"][0]["models"]["R"]["observables"]["registration"] = {
        "status": "unavailable",
        "reason": "registration_not_recorded",
        "series": [],
    }
    refs = build_c_references(PotentialResponseResult(payload))
    prepared = prepare_potential_response_figure(
        refs,
        _voltage_trajectory_selection(),
        _voltage_trajectory_figure_spec(),
    )
    assert prepared.asset("png").startswith(b"\x89PNG\r\n\x1a\n")
    figure = build_selected_potential_response_figure(
        payload,
        group_id="group-0",
        model_id="R",
        record_id=None,
        record_ids=("trajectory-2", "trajectory-3"),
        figsize=_voltage_trajectory_figure_spec().page.figsize,
        figure_id="voltage_trajectories",
        component_role="CC_low",
        component_candidate_id="candidate-cc-low",
    )
    try:
        assert not figure.axes[1].lines
        text = " ".join(
            [
                *(artist.get_text() for artist in figure.texts),
                *(artist.get_text() for artist in figure.axes[1].texts),
            ]
        )
        assert "registration_not_recorded" in text
        assert "Unavailable: no stored registration values" in text
        normalized = " ".join(text.split())
        assert "registration Uref=unavailable" in normalized
        assert "Trajectory Uref=trajectory-0 @ 0 V" in normalized
    finally:
        figure.clear()
        figure.set_canvas(None)


def test_voltage_trajectory_rejects_forced_adjacent_panel_header_collision(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = _voltage_trajectories_reviewed_payload()
    original_draw = potential_response_plotting.FigureCanvasAgg.draw
    draws = 0

    def colliding_draw(canvas, *args, **kwargs):
        nonlocal draws
        result = original_draw(canvas, *args, **kwargs)
        draws += 1
        if draws < 2:
            return result
        first, second = canvas.figure.axes
        header = next(
            text for text in first.texts if text.get_text().startswith("status=")
        )
        collision = header.get_window_extent(canvas.get_renderer()).transformed(
            canvas.figure.transFigure.inverted()
        ).frozen()
        second.get_position = lambda *args, **kwargs: collision
        return result

    monkeypatch.setattr(
        potential_response_plotting.FigureCanvasAgg,
        "draw",
        colliding_draw,
    )
    with pytest.raises(ValueError, match="adjacent data panel"):
        build_selected_potential_response_figure(
            payload,
            group_id="group-0",
            model_id="R",
            record_id=None,
            record_ids=("trajectory-2", "trajectory-3"),
            figsize=_voltage_trajectory_figure_spec().page.figsize,
            figure_id="voltage_trajectories",
            component_role="CC_low",
            component_candidate_id="candidate-cc-low",
        )


@pytest.mark.parametrize(
    ("role", "candidate", "label"),
    [
        ("CC_low", "candidate-cc-low", "stored free center"),
        ("CC_mid", "candidate-cc-mid", "imposed linear prediction"),
        ("CC_high", "candidate-cc-high", "imposed quadratic prediction"),
    ],
)
def test_voltage_trajectory_modes_are_stored_and_role_bound(
    role: str, candidate: str, label: str
) -> None:
    payload = _voltage_trajectories_reviewed_payload()
    figure = build_selected_potential_response_figure(
        payload,
        group_id="group-0",
        model_id="R",
        record_id=None,
        record_ids=("trajectory-0", "trajectory-1"),
        figsize=_voltage_trajectory_figure_spec().page.figsize,
        figure_id="voltage_trajectories",
        component_role=role,
        component_candidate_id=candidate,
    )
    try:
        legend_text = " ".join(
            text.get_text()
            for legend in (
                axis.get_legend() for axis in figure.axes if axis.get_legend()
            )
            for text in legend.get_texts()
        )
        assert label in legend_text
        assert "not linearity evidence" in " ".join(
            " ".join(text.get_text() for text in figure.texts).split()
        )
    finally:
        figure.clear()
        figure.set_canvas(None)


@pytest.mark.parametrize(
    ("mutation", "expected"),
    [
        ("reordered", "in-order"),
        ("unknown", "Unknown reviewed"),
        ("observable_order", "exact original model-record order"),
        ("trajectory_length", "length"),
        ("voltage_mismatch", "voltage axis"),
        ("registration_order", "exact original model-record order"),
    ],
)
def test_voltage_trajectory_alignment_attacks_fail_closed(
    mutation: str, expected: str
) -> None:
    payload = _voltage_trajectories_reviewed_payload()
    if mutation == "observable_order":
        records = payload["groups"][0]["models"]["R"]["observables"]["records"]
        records[1], records[2] = records[2], records[1]
    elif mutation == "trajectory_length":
        payload["groups"][0]["models"]["R"]["observables"]["trajectories"][
            "voltage"
        ].pop()
    elif mutation == "voltage_mismatch":
        payload["groups"][0]["models"]["R"]["observables"]["trajectories"][
            "voltage"
        ][2] = 2.0
    elif mutation == "registration_order":
        series = payload["groups"][0]["models"]["R"]["observables"]["registration"][
            "series"
        ]
        series[1], series[2] = series[2], series[1]
    refs = build_c_references(PotentialResponseResult(payload))
    selection = _voltage_trajectory_selection(
        record_ids=(
            ("trajectory-3", "trajectory-2")
            if mutation == "reordered"
            else ("unknown", "trajectory-3")
            if mutation == "unknown"
            else ("trajectory-2", "trajectory-3")
        )
    )
    with pytest.raises(PotentialResponseReportError, match=expected):
        prepare_potential_response_figure(
            refs,
            selection,
            PotentialFigureSpec.for_figure(
                "voltage_trajectories",
                page=FixedPageSpec(85.0, 180.0, formats=("pdf", "png")),
            ),
        )


def test_voltage_trajectory_nulls_zero_and_original_reference_remain_honest() -> None:
    payload = _voltage_trajectories_reviewed_payload()
    payload["groups"][0]["models"]["R"]["observables"]["registration"]["series"][
        3
    ]["shift_cm1"] = 0.0
    figure = build_selected_potential_response_figure(
        payload,
        group_id="group-0",
        model_id="R",
        record_id=None,
        record_ids=("trajectory-2", "trajectory-3"),
        figsize=_voltage_trajectory_figure_spec().page.figsize,
        figure_id="voltage_trajectories",
        component_role="CC_low",
        component_candidate_id="candidate-cc-low",
    )
    try:
        assert np.isnan(figure.axes[1].lines[0].get_ydata()[0])
        assert figure.axes[1].lines[0].get_ydata()[1] == 0.0
        caption = " ".join(
            " ".join(text.get_text() for text in figure.texts).split()
        )
        assert "Uref=trajectory-0 @ 0 V" in caption
        assert "U0=0.25 V" in caption
    finally:
        figure.clear()
        figure.set_canvas(None)


def _prepared_data_fixture(
    payload: dict[str, object],
    selection: PotentialFigureSelection,
) -> PreparedPotentialFigure:
    refs = build_c_references(PotentialResponseResult(payload))
    height = 140.0 if selection.figure_id == "counterfactual_shapley" else 100.0
    spec = PotentialFigureSpec.for_figure(
        selection.figure_id,
        page=FixedPageSpec(85.0, height, formats=("pdf", "png")),
    )
    return PreparedPotentialFigure(
        selection=selection,
        spec=spec,
        result_ref=refs.result_ref,
        evidence_ref=refs.evidence_ref,
        assets=(
            PreparedFigureAsset("pdf", b"prepared-pdf"),
            PreparedFigureAsset("png", b"prepared-png"),
        ),
    )


def _companion_csv_rows(
    data: PreparedPotentialFigureData,
) -> list[dict[str, str]]:
    return list(csv.DictReader(io.StringIO(data.csv_bytes.decode("utf-8"))))


def test_reviewed_data_companion_is_exactly_bound_and_deterministic() -> None:
    payload = _area_width_reviewed_payload()
    selection = PotentialFigureSelection(
        "area_widths",
        "area-group",
        "RS",
        "area-target",
        component_role="CC_low",
        component_candidate_id="candidate-cc-low",
    )
    prepared = _prepared_data_fixture(payload, selection)
    first = prepare_potential_response_figure_data(prepared)
    second = prepare_potential_response_figure_data(prepared)

    assert first.csv_bytes == second.csv_bytes
    assert first.csv_sha256 == hashlib.sha256(first.csv_bytes).hexdigest()
    assert first.byte_length == len(first.csv_bytes)
    assert first.descriptor == {
        "schema_version": "sers-reviewed-potential-response-data/v2",
        "columns": list(potential_response_reporting._REVIEWED_DATA_COLUMNS),
        "row_count": 2,
        "byte_length": len(first.csv_bytes),
        "sha256": first.csv_sha256,
        "result_sha256": prepared.result_sha256,
        "evidence_sha256": prepared.evidence_sha256,
        "prepared_sha256": prepared.prepared_sha256,
        "selection": selection.to_dict(),
    }
    rows = _companion_csv_rows(first)
    assert tuple(rows[0]) == potential_response_reporting._REVIEWED_DATA_COLUMNS
    assert {row["observable"] for row in rows} == {
        "full_axis_area",
        "observed_fwhm_cm1",
    }
    assert all(
        row[name] == ""
        for row in rows
        for name in (
            "uncertainty_method",
            "uncertainty_scope",
            "confidence_level",
            "scale_factor",
            "uncertainty_value",
            "lower",
            "upper",
        )
    )
    # Family observables carry no stored uncertainty: typed, never blank.
    assert all(
        (row["uncertainty_kind"], row["uncertainty_status"], row["uncertainty_reason"])
        == ("unavailable", "unavailable", "no_stored_uncertainty_for_observable")
        for row in rows
    )
    for row in rows:
        scope = json.loads(row["scope_binding"])
        assert row["scope_binding"] == json.dumps(
            scope,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        assert scope["binding_kind"] == "selected_single_source"
        assert scope["source"]["record_id"] == "area-target"
    assert first.descriptor["selection"] == selection.to_dict()
    detached = first.descriptor
    detached["selection"]["record_id"] = "forged"
    detached["columns"].clear()
    detached["sha256"] = "0" * 64
    assert first.descriptor == second.descriptor
    assert first.csv_sha256 == hashlib.sha256(first.csv_bytes).hexdigest()


def test_reviewed_data_component_preserves_zero_null_status_reason_and_physical_identity(
) -> None:
    payload = _area_width_reviewed_payload()
    source_records = payload["audit"]["records"]
    assert isinstance(source_records, list)
    for source in source_records:
        assert isinstance(source, dict)
        source["identity"] = {
            "source_spot_id": "path-derived-spot",
            "spot_label": "display-A1",
            "physical_spot_id": None,
        }
    target_observable = payload["groups"][1]["models"]["RS"]["observables"]["records"][1]
    assert isinstance(target_observable, dict)
    target_observable.clear()
    target_observable.update(
        {
            "record_id": "area-target",
            "status": "unavailable",
            "reason": "component_not_fitted",
            "components": {},
        }
    )
    for role in ("CC_low", "CC_mid", "CC_high"):
        payload["groups"][1]["models"]["RS"]["observables"]["components"][role][1] = {}
    for ratio in payload["groups"][1]["models"]["RS"]["observables"]["ratios"].values():
        for row in ratio["series"]:
            if row["record_id"] == "area-target":
                row.update(
                    value=None,
                    log_ratio=None,
                    status="unavailable_requires_detected_positive_separated_areas",
                    log_status="unavailable_requires_detected_positive_separated_areas",
                )
    _refresh_audit_hash(payload)
    selection = PotentialFigureSelection(
        "area_widths",
        "area-group",
        "RS",
        "area-target",
        component_role="CC_low",
        component_candidate_id="candidate-cc-low",
    )
    data = prepare_potential_response_figure_data(
        _prepared_data_fixture(payload, selection)
    )
    rows = _companion_csv_rows(data)
    by_observable = {row["observable"]: row for row in rows}
    assert by_observable["full_axis_area"]["observable_value"] == ""
    assert by_observable["observed_fwhm_cm1"]["observable_value"] == ""
    assert by_observable["full_axis_area"]["status"] == "unavailable"
    assert by_observable["full_axis_area"]["reason"] == "component_not_fitted"
    assert all(row["spot_id"] == "" for row in rows)
    scope = json.loads(by_observable["full_axis_area"]["scope_binding"])
    assert scope["source"]["source_spot_id"] == "path-derived-spot"
    assert scope["source"]["physical_spot"]["status"] == "unavailable"

    payload = _area_width_reviewed_payload()
    target_component = payload["groups"][1]["models"]["RS"]["observables"][
        "records"
    ][1]["components"]["CC_low"]
    target_component["full_axis_area"] = None
    target_component["area"] = None
    target_component["fit_area"] = 0.0
    target_component["area_status"] = "nonpositive_fit_not_detection"
    target_component["detection_evidence"]["reason"] = (
        "positive_fitted_area_is_not_detection"
    )
    selection = PotentialFigureSelection(
        "area_widths",
        "area-group",
        "RS",
        "area-target",
        component_role="CC_low",
        component_candidate_id="candidate-cc-low",
    )
    rows = _companion_csv_rows(
        prepare_potential_response_figure_data(
            _prepared_data_fixture(payload, selection)
        )
    )
    by_observable = {row["observable"]: row for row in rows}
    assert by_observable["full_axis_area"]["observable_value"] == ""
    assert (
        by_observable["full_axis_area"]["reason"]
        == "positive_fitted_area_is_not_detection"
    )


def test_reviewed_data_ratio_keeps_order_and_stored_zero_log_ratio() -> None:
    payload = _area_width_reviewed_payload()
    ratio_row = payload["groups"][1]["models"]["RS"]["observables"]["ratios"][
        "CC_low/CC_mid"
    ]["series"][1]
    ratio_row["value"] = 1.0
    ratio_row["log_ratio"] = 0.0
    ratio_row["log_status"] = "available"
    selection = PotentialFigureSelection(
        "area_widths",
        "area-group",
        "RS",
        "area-target",
        ratio_numerator="CC_low",
        ratio_denominator="CC_mid",
    )
    rows = _companion_csv_rows(
        prepare_potential_response_figure_data(
            _prepared_data_fixture(payload, selection)
        )
    )
    assert [row["observable"] for row in rows] == ["value", "log_ratio"]
    assert [row["ratio_numerator"] for row in rows] == ["CC_low", "CC_low"]
    assert [row["ratio_denominator"] for row in rows] == ["CC_mid", "CC_mid"]
    assert rows[0]["observable_value"] == "1.0"
    assert rows[0]["status"] == "available"
    assert rows[1]["observable_value"] == "0.0"
    assert rows[1]["status"] == "available"
    scope = json.loads(rows[0]["scope_binding"])
    assert scope["ratio"]["ratio_numerator"] == "CC_low"
    assert scope["ratio"]["ratio_denominator"] == "CC_mid"
    assert scope["ratio"]["epsilon"] == "none"


def test_reviewed_data_shapley_is_target_reference_bound_without_physical_fallback() -> None:
    payload = _selected_counterfactual_reviewed_payload()
    observables = payload["groups"][1]["models"]["RS"]["observables"]
    # Sparse observable rows must not replace complete native model membership.
    observables["records"] = []
    observables["components"] = {
        role: [] for role in observables["components"]
    }
    source_records = payload["audit"]["records"]
    assert isinstance(source_records, list)
    for source in source_records:
        assert isinstance(source, dict)
        source["identity"] = {
            "source_spot_id": f"path-{source['record_id']}",
            "physical_spot_id": (
                "physical-reference"
                if source["record_id"] == "synthetic-0"
                else None
            ),
        }
    _refresh_audit_hash(payload)
    selection = PotentialFigureSelection(
        "counterfactual_shapley",
        "group-1",
        "RS",
        "synthetic-target",
    )
    rows = _companion_csv_rows(
        prepare_potential_response_figure_data(
            _prepared_data_fixture(payload, selection)
        )
    )
    assert len(rows) == 9
    assert {row["observable"] for row in rows} == {
        "apex_cm1",
        "centroid_cm1",
        "registration_shift_cm1",
    }
    assert {row["feature"] for row in rows} == {
        "center",
        "relative_proportion",
        "width",
    }
    assert all(row["source_id"] == "" and row["spot_id"] == "" for row in rows)
    scope = json.loads(rows[0]["scope_binding"])
    assert scope["binding_kind"] == "target_reference_contrast"
    assert scope["target"]["record_id"] == "synthetic-target"
    assert scope["reference"]["record_id"] == "synthetic-0"
    assert scope["target"]["physical_spot"]["status"] == "unavailable"
    assert scope["reference"]["physical_spot"]["id"] == "physical-reference"
    assert scope["causal_label"].startswith("not_causal")
    assert scope["model_context"]["model_id"] == "RS"
    assert scope["model_record_order"] == ["synthetic-0", "synthetic-target"]
    by_quantity = {
        quantity: [row for row in rows if row["observable"] == quantity]
        for quantity in ("apex_cm1", "centroid_cm1", "registration_shift_cm1")
    }
    center = next(row for row in by_quantity["apex_cm1"] if row["feature"] == "center")
    assert center["observable_value"] == "0.0"
    assert center["status"] == "available"
    for row in by_quantity["centroid_cm1"]:
        assert row["observable_value"] == ""
        assert row["status"] == "unavailable"
        assert row["reason"] == "centroid_not_recorded"
    for row in by_quantity["registration_shift_cm1"]:
        assert row["observable_value"] == ""
        assert row["status"] == "unavailable"
        assert row["reason"] == "conservation_false"
        stored = json.loads(row["scope_binding"])["quantities"]["registration_shift_cm1"]
        assert stored["status"] == "available"
        assert stored["conservation"] is False


def test_reviewed_data_rejects_forged_selection_and_cross_referenced_refs() -> None:
    payload = _area_width_reviewed_payload()
    selection = PotentialFigureSelection(
        "area_widths",
        "area-group",
        "RS",
        "area-target",
        component_role="CC_low",
        component_candidate_id="candidate-cc-low",
    )
    prepared = _prepared_data_fixture(payload, selection)
    forged_selection = PotentialFigureSelection(
        "area_widths",
        "missing-group",
        "RS",
        "area-target",
        component_role="CC_low",
        component_candidate_id="candidate-cc-low",
    )
    forged = PreparedPotentialFigure(
        selection=forged_selection,
        spec=prepared.spec,
        result_ref=prepared.result_ref,
        evidence_ref=prepared.evidence_ref,
        assets=prepared.assets,
    )
    with pytest.raises(PotentialResponseReportError, match="group/model"):
        prepare_potential_response_figure_data(forged)

    other_payload = _area_width_reviewed_payload()
    other_payload["groups"][1]["models"]["RS"]["observables"]["ratios"][
        "CC_low/CC_mid"
    ]["series"][1]["value"] = 9.0
    other_refs = build_c_references(PotentialResponseResult(other_payload))
    with pytest.raises(PotentialResponseReportError, match="references disagree"):
        PreparedPotentialFigure(
            selection=selection,
            spec=prepared.spec,
            result_ref=prepared.result_ref,
            evidence_ref=other_refs.evidence_ref,
            assets=prepared.assets,
        )


@pytest.mark.parametrize(
    ("payload_factory", "selection"),
    [
        (
            _prepared_reviewed_payload,
            PotentialFigureSelection(
                "native_fit_residual",
                "group-0",
                "R",
                "synthetic-0",
            ),
        ),
        (
            _voltage_trajectories_reviewed_payload,
            _voltage_trajectory_selection(
                record_ids=("trajectory-0", "trajectory-1"),
            ),
        ),
    ],
)
def test_reviewed_data_family_support_is_explicit(
    payload_factory,
    selection: PotentialFigureSelection,
) -> None:
    if selection.figure_id == "native_fit_residual":
        payload = payload_factory()
        data = prepare_potential_response_figure_data(
            _prepared_data_fixture(payload, selection)
        )
        rows = _companion_csv_rows(data)
        observed = [row for row in rows if row["observable"] == "observed_intensity"]
        expected = payload["groups"][0]["models"]["R"]["records"][0]
        assert [float(row["axis_x_cm1"]) for row in observed] == expected["x"]
        assert [float(row["observable_value"]) for row in observed] == expected["y"]
        return
    data = prepare_potential_response_figure_data(
        _prepared_data_fixture(payload_factory(), selection)
    )
    rows = [
        row for row in _companion_csv_rows(data)
        if row["observable"] == "fitted_center_cm1"
    ]
    assert [row["source_id"] for row in rows] == ["trajectory-0", "trajectory-1"]
    assert [float(row["voltage_V"]) for row in rows] == [0.0, 0.0]
    assert [float(row["observable_value"]) for row in rows] == [1925.0, 1926.0]


def test_reviewed_data_does_not_touch_ordinary_csv_or_scientific_sources(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = _area_width_reviewed_payload()
    selection = PotentialFigureSelection(
        "area_widths",
        "area-group",
        "RS",
        "area-target",
        component_role="CC_low",
        component_candidate_id="candidate-cc-low",
    )
    prepared = _prepared_data_fixture(payload, selection)
    ordinary_before = list(potential_response_reporting._plot_csv_rows(payload))
    monkeypatch.setattr(
        potential_response_reporting,
        "build_c_references",
        lambda *_args, **_kwargs: pytest.fail("CSV must not rebuild references"),
    )
    monkeypatch.setattr(
        potential_response_reporting,
        "_selected_area_width_records",
        lambda *_args, **_kwargs: pytest.fail(
            "CSV must not invoke plotting selection helpers"
        ),
    )
    monkeypatch.setattr(
        potential_response_reporting.Path,
        "read_bytes",
        lambda *_args, **_kwargs: pytest.fail("CSV must not read source or image bytes"),
    )
    data = prepare_potential_response_figure_data(prepared)
    assert list(potential_response_reporting._plot_csv_rows(payload)) == ordinary_before
    assert data.byte_length > 0


def test_reviewed_native_data_companion_matches_selected_plotted_series_without_recomputation(
    monkeypatch,
) -> None:
    payload = _prepared_reviewed_payload()
    record = payload["groups"][0]["models"]["R"]["records"][1]
    record["voltage"] = 0.0
    payload["audit"]["records"][1]["voltage"] = 0.0
    _refresh_audit_hash(payload)
    selection = PotentialFigureSelection(
        "native_fit_residual", "group-0", "R", "synthetic-1",
    )
    prepared = _prepared_data_fixture(payload, selection)
    monkeypatch.setattr(
        potential_response_reporting, "build_potential_response_figures",
        lambda *_args, **_kwargs: pytest.fail("CSV must not render or recompute"),
    )
    monkeypatch.setattr(
        potential_response_reporting, "_plot_csv_rows",
        lambda *_args, **_kwargs: pytest.fail("CSV must not use ordinary export"),
    )

    data = prepare_potential_response_figure_data(prepared)

    rows = _companion_csv_rows(data)
    for observable, field in {
        "observed_intensity": "y",
        "fitted_intensity": "fitted",
        "background_intensity": "baseline",
        "residual": "residual",
        "whitened_residual": "whitened_residual",
    }.items():
        series = [row for row in rows if row["observable"] == observable]
        assert [float(row["axis_x_cm1"]) for row in series] == record["x"]
        assert [float(row["observable_value"]) for row in series] == record[field]
        assert {row["source_id"] for row in series} == {"synthetic-1"}
        assert {float(row["voltage_V"]) for row in series} == {0.0}
        assert {row["status"] for row in series} == {"converged"}
    components = [row for row in rows if row["observable"] == "component_intensity"]
    assert [float(row["observable_value"]) for row in components] == record["components"][0]
    assert {row["feature"] for row in components} == {"component_1"}
    assert all(row["spot_id"] == "" for row in rows)
    assert data.csv_bytes == prepare_potential_response_figure_data(prepared).csv_bytes
    assert data.descriptor["prepared_sha256"] == prepared.prepared_sha256


def _reviewed_package_fixture(destination):
    prepared = prepare_potential_response_figure(
        build_c_references(PotentialResponseResult(_prepared_reviewed_payload())),
        PotentialFigureSelection("native_fit_residual", "group-0", "R", "synthetic-1"),
        _figure_spec(85.0, 100.0),
    )
    data = prepare_potential_response_figure_data(prepared)
    receipt = {
        "schema_version": "sers-reviewed-figure-approval/v1",
        "domain": "C",
        "result_sha256": prepared.result_sha256,
        "evidence_sha256": prepared.evidence_sha256,
        "result_review_sha256": "b" * 64,
        "prepared_sha256": prepared.prepared_sha256,
        "data_sha256": data.csv_sha256,
        "destination": str(destination.resolve()),
        "reviewer": "synthetic-reviewer",
        "reviewed_at": None,
    }
    return prepared, data, receipt


def test_native_data_retains_joint_model_status_when_records_have_no_status():
    payload = _prepared_reviewed_payload()
    model = payload["groups"][0]["models"]["R"]
    record = model["records"][1]
    record.pop("status")
    selection = PotentialFigureSelection(
        "native_fit_residual", "group-0", "R", "synthetic-1",
    )
    prepared = _prepared_data_fixture(payload, selection)
    data = prepare_potential_response_figure_data(prepared)
    rows = _companion_csv_rows(data)
    assert rows
    assert {row["status"] for row in rows} == {model["status"]}
    assert all(
        json.loads(row["scope_binding"])["status_scope"] == "model" for row in rows
    )


def test_voltage_trajectory_path_labels_preserve_full_source_ids_in_data():
    payload = _voltage_trajectories_reviewed_payload()
    original_ids = [
        row["record_id"] for row in payload["groups"][0]["models"]["R"]["records"]
    ]
    full_ids = {
        record_id: "C:/synthetic/" + "source-directory/" * 16 + f"{record_id}.asc"
        for record_id in original_ids
    }

    def replace_ids(value):
        if isinstance(value, dict):
            return {full_ids.get(key, key): replace_ids(item) for key, item in value.items()}
        if isinstance(value, list):
            return [replace_ids(item) for item in value]
        if isinstance(value, str):
            return full_ids.get(value, value)
        return value

    payload = replace_ids(payload)
    _refresh_audit_hash(payload)
    references = build_c_references(PotentialResponseResult(payload))
    selection = PotentialFigureSelection(
        "voltage_trajectories", "group-0", "R",
        record_ids=tuple(full_ids.values()),
        component_role="CC_mid", component_candidate_id="candidate-cc-mid",
    )
    prepared = prepare_potential_response_figure(
        references, selection, _voltage_trajectory_figure_spec(),
    )
    data = prepare_potential_response_figure_data(prepared)
    rows = _companion_csv_rows(data)
    assert {row["source_id"] for row in rows} == set(full_ids.values())
    assert data.selection.record_ids == tuple(full_ids.values())


def test_reviewed_package_writer_publishes_exact_prepared_pdf_png_csv_and_hash_bound_manifest(
    tmp_path, monkeypatch,
) -> None:
    writer = getattr(potential_response_reporting, "save_reviewed_potential_response_package", None)
    assert callable(writer), "Reviewed C prepared-byte package saving is not implemented."
    destination = tmp_path / "reviewed"
    prepared, data, receipt = _reviewed_package_fixture(destination)
    monkeypatch.setattr(
        potential_response_reporting, "prepare_potential_response_figure",
        lambda *_args, **_kwargs: pytest.fail("Save must not prepare another figure"),
    )
    monkeypatch.setattr(
        potential_response_reporting, "build_potential_response_figures",
        lambda *_args, **_kwargs: pytest.fail("Save must not render ordinary figures"),
    )

    manifest_path = writer(prepared, data, receipt, destination)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["schema_version"] == "sers-reviewed-potential-response-package/v2"
    summary = (destination / "summary_ko.csv").read_bytes()
    assert summary.startswith(b"\xef\xbb\xbf")
    summary_rows = list(csv.DictReader(io.StringIO(summary.decode("utf-8-sig"))))
    assert summary_rows
    assert "전위 (V)" in summary_rows[0]
    assert "파수 (cm^-1)" in summary_rows[0]
    assert "불확도 없음" in summary.decode("utf-8-sig")
    observed = next(row for row in summary_rows if row["관측 항목"] == "관측 강도")
    assert observed["전위 (V)"] == "1.000"
    assert observed["파수 (cm^-1)"] == "1700.00"
    assert observed["불확도 (표시 단위)"] == "불확도 없음"
    assert {asset["path"] for asset in manifest["assets"]} == {
        "figure.pdf", "figure.png", "plotted-data.csv", "summary_ko.csv",
    }
    assert manifest["receipt"] == receipt
    assert manifest["prepared"] == prepared.to_dict()
    assert manifest["data"] == data.descriptor
    assert manifest["references"]["result"]["sha256"] == prepared.result_sha256
    assert manifest["references"]["evidence"]["sha256"] == prepared.evidence_sha256
    assert (destination / "figure.pdf").read_bytes() == prepared.asset("pdf")
    assert (destination / "figure.png").read_bytes() == prepared.asset("png")
    assert (destination / "plotted-data.csv").read_bytes() == data.csv_bytes
    for asset in manifest["assets"]:
        content = (destination / asset["path"]).read_bytes()
        assert hashlib.sha256(content).hexdigest() == asset["sha256"]
        assert len(content) == asset["byte_length"]
    page = PdfReader(destination / "figure.pdf").pages[0]
    assert float(page.mediabox.width) == pytest.approx(85 / 25.4 * 72, abs=0.01)
    png = (destination / "figure.png").read_bytes()
    phys = png.find(b"pHYs")
    assert struct.unpack(">IIB", png[phys + 4:phys + 13]) == (23623, 23623, 1)
    with pytest.raises(FileExistsError):
        writer(prepared, data, receipt, destination)


@pytest.mark.parametrize("failure", ["collision", "cancel", "stale"])
def test_reviewed_package_writer_is_atomic_no_replace_and_cleans_cancelled_staging(
    tmp_path, failure,
) -> None:
    writer = getattr(potential_response_reporting, "save_reviewed_potential_response_package", None)
    assert callable(writer), "Reviewed C prepared-byte package saving is not implemented."
    destination = tmp_path / "reviewed"
    prepared, data, receipt = _reviewed_package_fixture(destination)
    cancelled = Event()

    def before_commit():
        if failure == "collision":
            destination.mkdir()
            (destination / "prior.txt").write_bytes(b"untouched")
        elif failure == "cancel":
            cancelled.set()
        else:
            raise ValueError("source binding changed")

    expected = {"collision": FileExistsError, "cancel": RuntimeError, "stale": ValueError}
    with pytest.raises(expected[failure]):
        writer(
            prepared, data, receipt, destination,
            cancel_check=cancelled.is_set, before_commit=before_commit,
        )
    if failure == "collision":
        assert list(destination.iterdir()) == [destination / "prior.txt"]
        assert (destination / "prior.txt").read_bytes() == b"untouched"
    else:
        assert not destination.exists()
    assert not [path for path in tmp_path.iterdir() if path.name.startswith(".")]
