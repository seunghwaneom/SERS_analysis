from __future__ import annotations

from concurrent.futures import CancelledError
import copy
import json
from pathlib import Path
from threading import Event, Thread

import numpy as np
import pytest

from sers_core.potential_response_types import PotentialResponseResult
from sers_core.types import canonical_sha256
from sers_core.potential_response_reporting import (
    PotentialResponseReportError,
    load_potential_response_report,
    save_potential_response_report,
)
from sers_core.potential_response_workflow import write_potential_response_review

_HASH = "a" * 64
_MODEL_IDS = ("R", "S", "RS", "R_W", "RS_W", "E3")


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
