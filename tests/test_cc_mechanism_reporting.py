from __future__ import annotations

import copy
import csv
import json
import os
from concurrent.futures import CancelledError
from pathlib import Path

import pytest

import sers_core.cc_mechanism_reporting as reporting
from sers_core.cc_mechanism_reporting import save_cc_mechanism_report


def _payload():
    record = {
        "record_id": "synthetic.asc", "voltage": -0.2,
        "x": [2000.0, 2001.0, 2174.0, 2175.0],
        "y": [3.2, 4.1, 2.0, 2.2], "noise_sigma": [0.3] * 4,
        "baseline": [1.0] * 4,
        "components": [[2.0, 3.0, 0.0, 0.0], [0.0, 0.0, 0.8, 1.0], [0.1] * 4],
        "fitted": [3.1, 4.1, 1.9, 2.1], "residual": [0.1, 0.0, 0.1, 0.1],
        "centers_cm1": [2001.0, 2175.0, 2225.0], "areas": [30.0, 3.0, 5.0],
        "fwhm_cm1": [12.0, 8.0, 7.0], "native_indices": [0, 1, 100, 101],
    }
    models = []
    for model_id in ("S-free", "E-ratio", "F-dark"):
        models.append({"model_id": model_id, "status": "fit_success", "flags": [],
                       "parameters": {}, "n_points": 4, "n_parameters": 2, "chi2": 1.0,
                       "neg2_log_likelihood": 1.0, "aicc": 17.0, "bic": 3.77,
                       "starts": [], "records": [copy.deepcopy(record)]})
    return {"schema_version": "sers-cc-mechanism/v1", "status": "identification_withheld",
            "preferred_model": None, "notes": ["Synthetic report fixture, not physical evidence."],
            "settings": {"windows_cm1": [[1990, 2050], [2150, 2250]]},
            "provenance": {"metal": "Au", "spot": "A", "assumptions": []},
            "profile": {"status": "profile_not_run", "flags": []}, "models": models}


def _payload_with_source_snapshots():
    payload = _payload()
    payload["provenance"]["records"] = [{
        "record_id": "synthetic.asc",
        "x": [2000.0, 2001.0] + [float(value) for value in range(2002, 2100)] + [2174.0, 2175.0],
        "y": [3.2, 4.1] + [0.0] * 98 + [2.0, 2.2],
        "metadata": {}, "datetime": None, "suffix": "",
        "spot_folder": "SPOTA1", "spot_letter": "A", "source_spot_id": "synthetic/SPOTA1",
        "voltage": -0.2, "metal": "Au",
    }]
    return payload


def test_report_refuses_residuals_inconsistent_with_observations(tmp_path):
    payload = _payload()
    for model in payload["models"]:
        model["records"][0]["residual"][0] = 999.0
    destination = tmp_path / "inconsistent-residuals"
    with pytest.raises(ValueError):
        save_cc_mechanism_report(payload, destination)
    assert not destination.exists()


@pytest.mark.parametrize("indices", [
    [0],
    [0, 1, 100, 101, 102],
    [0, 1.0, 100, 101],
    [False, 1, 100, 101],
    [0, "1", 100, 101],
    [-1, 1, 100, 101],
    [0, 1, 1, 101],
    [0, 100, 1, 101],
    [[0], [1], [100], [101]],
    None,
], ids=["short", "long", "float", "boolean", "string", "negative", "duplicate", "decreasing", "nested", "missing"])
def test_report_refuses_invalid_native_indices_shared_by_all_models(tmp_path, indices):
    payload = _payload()
    for model in payload["models"]:
        model["records"][0]["native_indices"] = copy.deepcopy(indices)
    destination = tmp_path / "invalid-indices"
    with pytest.raises(ValueError):
        save_cc_mechanism_report(payload, destination)
    assert not destination.exists()


@pytest.mark.parametrize("corruption", ["out_of_range", "wrong_indices", "source_x", "source_y", "missing_record"])
def test_native_indices_must_reference_the_source_snapshot(tmp_path, corruption):
    payload = _payload_with_source_snapshots()
    source = payload["provenance"]["records"][0]
    if corruption == "out_of_range":
        for model in payload["models"]:
            model["records"][0]["native_indices"][-1] = len(source["x"])
    elif corruption == "wrong_indices":
        for model in payload["models"]:
            model["records"][0]["native_indices"] = [0, 1, 99, 100]
    elif corruption == "source_x":
        source["x"][100] += 0.5
    elif corruption == "source_y":
        source["y"][100] += 0.5
    else:
        payload["provenance"]["records"] = []
    destination = tmp_path / "invalid-source-mapping"
    with pytest.raises(ValueError):
        save_cc_mechanism_report(payload, destination)
    assert not destination.exists()


def test_valid_gapped_source_mapping_and_rounded_residuals_publish_complete_report(tmp_path):
    destination = tmp_path / "valid-source-mapping"
    entrypoint = save_cc_mechanism_report(_payload_with_source_snapshots(), destination)
    assert entrypoint == destination / "index.html"
    assert {path.name for path in destination.iterdir()} == {
        "index.html", "comparison.json", "models.csv", "components.csv",
    }
    exported = json.loads((destination / "comparison.json").read_text(encoding="utf-8"))
    source = exported["provenance"]["records"][0]
    for model in exported["models"]:
        record = model["records"][0]
        for name in ("x", "y"):
            assert record[name] == [source[name][index] for index in record["native_indices"]]
        assert record["residual"] == pytest.approx([
            y - fitted for y, fitted in zip(record["y"], record["fitted"])
        ])


def test_report_refuses_incomparable_noise_without_publishing(tmp_path):
    payload = _payload()
    payload["models"][1]["records"][0]["noise_sigma"][0] = 0.6
    destination = tmp_path / "comparison"
    with pytest.raises(ValueError, match="identical native"):
        save_cc_mechanism_report(payload, destination)
    assert not destination.exists()


def test_existing_report_is_not_overwritten(tmp_path):
    destination = tmp_path / "comparison"
    destination.mkdir()
    sentinel = destination / "index.html"
    sentinel.write_text("Existing analyst result", encoding="utf-8")
    with pytest.raises(FileExistsError):
        save_cc_mechanism_report(_payload(), destination)
    assert sentinel.read_text(encoding="utf-8") == "Existing analyst result"


def test_concurrent_destination_file_is_preserved(tmp_path):
    destination = tmp_path / "comparison"
    collision = destination / "index.html"
    injected = False

    def another_writer():
        nonlocal injected
        if destination.is_dir() and not injected:
            collision.write_text("Concurrent analyst result", encoding="utf-8")
            injected = True

    with pytest.raises(FileExistsError):
        save_cc_mechanism_report(_payload(), destination, cancel_check=another_writer)
    assert collision.read_text(encoding="utf-8") == "Concurrent analyst result"
    assert not (destination / "comparison.json").exists()


def test_cancelled_publication_removes_only_its_own_files(tmp_path):
    destination = tmp_path / "comparison"
    unrelated = tmp_path / "analyst-data.txt"
    unrelated.write_text("retain", encoding="utf-8")
    calls = 0

    def cancel():
        nonlocal calls
        calls += 1
        if calls == 4:
            raise CancelledError()

    with pytest.raises(CancelledError):
        save_cc_mechanism_report(_payload(), destination, cancel_check=cancel)
    assert not destination.exists()
    assert unrelated.read_text(encoding="utf-8") == "retain"


@pytest.mark.parametrize("replace_before_link_returns", [False, True], ids=["WEB-05", "before-link-returns"])
def test_cancellation_preserves_replaced_publication(tmp_path, monkeypatch, replace_before_link_returns):
    destination = tmp_path / "comparison"
    target = destination / "comparison.json"
    foreign = b"concurrent analyst replacement"
    cancellation = CancelledError("cancel after replacement")
    calls = 0
    real_link = os.link

    def replace_asset():
        assert target.is_file()
        target.unlink()
        target.write_bytes(foreign)

    def link_then_replace(source, linked_target):
        real_link(source, linked_target)
        if linked_target == target:
            replace_asset()

    if replace_before_link_returns:
        monkeypatch.setattr(reporting.os, "link", link_then_replace)

    def cancel():
        nonlocal calls
        calls += 1
        if calls == 4:
            if not replace_before_link_returns:
                replace_asset()
            raise cancellation

    with pytest.raises(CancelledError) as caught:
        save_cc_mechanism_report(_payload(), destination, cancel_check=cancel)
    assert caught.value is cancellation
    assert target.read_bytes() == foreign
    assert {path.name for path in destination.iterdir()} == {"comparison.json"}


def test_cancellation_preserves_in_place_edit_even_with_restored_size_and_mtime(tmp_path):
    destination = tmp_path / "comparison"
    target = destination / "comparison.json"
    cancellation = CancelledError("cancel after in-place edit")
    calls = 0
    foreign = None

    def edit_then_cancel():
        nonlocal calls, foreign
        calls += 1
        if calls == 4:
            original = target.stat()
            foreign = b"x" * original.st_size
            target.write_bytes(foreign)
            os.utime(target, ns=(original.st_atime_ns, original.st_mtime_ns))
            raise cancellation

    with pytest.raises(CancelledError) as caught:
        save_cc_mechanism_report(_payload(), destination, cancel_check=edit_then_cancel)
    assert caught.value is cancellation
    assert target.read_bytes() == foreign


def test_missing_published_file_does_not_mask_cancellation(tmp_path):
    destination = tmp_path / "comparison"
    cancellation = CancelledError("cancel after external removal")
    calls = 0

    def remove_then_cancel():
        nonlocal calls
        calls += 1
        if calls == 4:
            (destination / "comparison.json").unlink()
            raise cancellation

    with pytest.raises(CancelledError) as caught:
        save_cc_mechanism_report(_payload(), destination, cancel_check=remove_then_cancel)
    assert caught.value is cancellation
    assert not destination.exists()


def test_rollback_access_error_does_not_mask_cancellation(tmp_path, monkeypatch):
    destination = tmp_path / "comparison"
    target = destination / "comparison.json"
    cancellation = CancelledError("original cancellation")
    real_unlink = Path.unlink
    calls = 0

    def refuse_owned_unlink(path, *args, **kwargs):
        if path == target:
            raise PermissionError("another actor locked the published asset")
        return real_unlink(path, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", refuse_owned_unlink)

    def cancel():
        nonlocal calls
        calls += 1
        if calls == 4:
            raise cancellation

    with pytest.raises(CancelledError) as caught:
        save_cc_mechanism_report(_payload(), destination, cancel_check=cancel)
    assert caught.value is cancellation
    assert json.loads(target.read_text(encoding="utf-8"))["schema_version"] == "sers-cc-mechanism/v1"


def test_unavailable_models_cannot_publish_empty_scientific_report(tmp_path):
    payload = _payload()
    for model in payload["models"]:
        model["records"] = []
    with pytest.raises(ValueError, match="No numerical CC fit"):
        save_cc_mechanism_report(payload, tmp_path / "empty")
    assert not (tmp_path / "empty").exists()


def test_csv_protects_formula_like_record_names_without_corrupting_json(tmp_path):
    payload = _payload()
    malicious = '=HYPERLINK("https://invalid.example","run")'
    for model in payload["models"]:
        model["records"][0]["record_id"] = malicious
    destination = tmp_path / "comparison"
    save_cc_mechanism_report(payload, destination)
    with (destination / "components.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert rows[0]["record_id"] == "'" + malicious
    assert float(rows[0]["voltage_V"]) == -0.2
    exported = json.loads((destination / "comparison.json").read_text(encoding="utf-8"))
    assert exported["models"][0]["records"][0]["record_id"] == malicious
