from __future__ import annotations

import hashlib
import itertools
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from sers_core.nir_publication_types import JsonObject
from sers_core.nir_publication_corpus import prepare_validation_corpus


ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = ROOT / "SERS data analysis local.py"
ASSETS = ("observations.npz", "truth.npz", "records.json", "design.json")
TRUTH_FIELDS = {"component_count", "center_cm1", "fwhm_cm1", "height", "area"}
CASE_COUNTS = {
    "synthetic-spectrum-grid-v1": 2,
    "null-voltage-cohorts-v1": 4,
    "known-changing-cohorts-v1": 8,
    "paired-full-archive-v1": 0,
    "deterministic-replay-v1": 0,
    "model-baseline-hierarchy-sensitivity-v1": 0,
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _protocol_sha256(protocol: JsonObject) -> str:
    projection = {key: value for key, value in protocol.items() if key != "protocol_sha256"}
    encoded = json.dumps(projection, ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode()
    return hashlib.sha256(encoded).hexdigest()


def _run(output: Path, protocol: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable, str(LAUNCHER), "--publication-phase", "prepare-validation",
            "--publication-output", str(output), "--frozen-protocol", str(protocol),
        ],
        cwd=ROOT, capture_output=True, check=False, text=True, timeout=30,
    )


@pytest.fixture(scope="session")
def tiny_protocol(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, str]:
    # This is a self-contained unit fixture, not a modified real protocol.
    case_specs = (
        ("synthetic-spectrum-grid-v1", "synthetic_recovery_and_intervals"),
        ("null-voltage-cohorts-v1", "null_voltage_effect"),
        ("known-changing-cohorts-v1", "known_voltage_change_recovery"),
        ("paired-full-archive-v1", "real_data_comparison"),
        ("deterministic-replay-v1", "repeatability"),
        ("model-baseline-hierarchy-sensitivity-v1", "model_and_baseline_sensitivity"),
    )
    cases = [
        {"case_id": case_id, "kind": kind, "metric_ids": ["fixture"], "rng": {"algorithm": "PCG64", "seed": 4123}}
        for case_id, kind in case_specs
    ]
    cases[0].update({
        "cells": 1, "replicates_per_cell": 2,
        "factors": {
            "axis_center_cm1": [1200], "baseline": ["linear"], "components": ["isolated"],
            "fwhm_cm1": [8], "height_to_noise_snr": [12], "noise": ["gaussian"],
            "sampling_step_cm1": [0.74], "secondary_height_ratio": [0.5], "shape": ["gaussian"],
        },
    })
    for case, cohorts in ((cases[1], 2), (cases[2], 4)):
        case.update({"cohorts": cohorts, "physical_spots": 1, "scans_per_spot": 1, "voltage_grid_v": [-0.4, 0.4]})
    protocol: JsonObject = {
        "schema_version": 1, "protocol_id": "fixture-corpus", "diagnostic_sha256": "1" * 64,
        "metric_definitions": {"fixture": {"unit": "fraction", "acceptance_direction": "minimum"}},
        "concrete_thresholds": {"fixture": 0.5}, "validation_cases": cases,
        "comparison_rules": {"reference_method": "ORIGINAL", "decision": "fixture"},
        "exclusion_rules": [{"rule_id": "fixture", "diagnostic_state": "no_candidate"}],
        "frozen_at": "2026-01-01T00:00:00+00:00",
    }
    digest = _protocol_sha256(protocol)
    protocol["protocol_sha256"] = digest
    path = tmp_path_factory.mktemp("protocol") / "frozen-protocol.json"
    path.write_text(json.dumps(protocol, sort_keys=True) + "\n", encoding="utf-8")
    return path, digest


@pytest.fixture(scope="session")
def corpora(
    tmp_path_factory: pytest.TempPathFactory, tiny_protocol: tuple[Path, str],
) -> tuple[Path, Path, str]:
    protocol, digest = tiny_protocol
    outputs = [tmp_path_factory.mktemp(f"publication-{index}") for index in range(2)]
    for output in outputs:
        completed = _run(output, protocol)
        assert completed.returncode == 0, completed.stderr
    return outputs[0] / "validation-corpus", outputs[1] / "validation-corpus", digest


def test_corpus_content_is_reproduced_when_output_directory_differs(corpora: tuple[Path, Path, str]) -> None:
    # Given two real CLI generations, when their assets are compared, then content is identical.
    first, second, _ = corpora
    expected = {"manifest.json", *ASSETS}
    assert {path.name for path in first.iterdir()} == expected
    assert {name: _sha256(first / name) for name in expected} == {name: _sha256(second / name) for name in expected}
    with np.load(first / "observations.npz", allow_pickle=False) as left, np.load(second / "observations.npz", allow_pickle=False) as right:
        assert set(left.files) == {"x", "y", "offsets"}
        for name in left.files:
            np.testing.assert_array_equal(left[name], right[name])


def test_manifest_records_expected_case_counts_and_asset_hashes(corpora: tuple[Path, Path, str]) -> None:
    # Given the corpus, when its manifest is read, then all planned records/assets are accounted for.
    corpus, _, digest = corpora
    manifest = json.loads((corpus / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["protocol_sha256"] == digest
    assert manifest["record_count"] == 14
    assert manifest["case_record_counts"] == CASE_COUNTS
    assert manifest["asset_sha256"] == {name: _sha256(corpus / name) for name in ASSETS}


def test_records_preserve_expected_synthetic_null_and_known_identities(corpora: tuple[Path, Path, str]) -> None:
    # Given the corpus, when identities are inspected, then physical spots/scans remain distinct.
    corpus, _, _ = corpora
    records = json.loads((corpus / "records.json").read_text(encoding="utf-8"))
    assert len({record["record_id"] for record in records}) == 14
    synthetic = [record for record in records if record["kind"] == "synthetic_recovery_and_intervals"]
    assert {(record["cell_index"], record["replicate_index"]) for record in synthetic} == {(0, 0), (0, 1)}
    for kind, cohorts in (("null_voltage_effect", 2), ("known_voltage_change_recovery", 4)):
        identities = {
            (record["cohort_index"], record["physical_spot_index"], record["scan_index"], record["voltage_v"])
            for record in records if record["kind"] == kind
        }
        assert identities == set(itertools.product(range(cohorts), [0], [0], [-0.4, 0.4]))


def test_observations_are_finite_partitioned_and_exclude_truth(corpora: tuple[Path, Path, str]) -> None:
    # Given the corpus, when observations are loaded, then no truth leaks into the fit inputs.
    corpus, _, _ = corpora
    records = json.loads((corpus / "records.json").read_text(encoding="utf-8"))
    assert all(TRUTH_FIELDS.isdisjoint(record) for record in records)
    with np.load(corpus / "observations.npz", allow_pickle=False) as data:
        x, y, offsets = data["x"], data["y"], data["offsets"]
        assert np.isfinite(x).all() and np.isfinite(y).all()
        assert offsets[0] == 0 and offsets[-1] == x.size == y.size
        assert offsets.size == len(records) + 1
        assert (np.diff(offsets) > 0).all()


def test_truth_is_separate_numeric_and_matches_simple_gaussian(corpora: tuple[Path, Path, str]) -> None:
    # Given a Gaussian fixture, when truth is loaded, then independently known quantities match.
    corpus, _, _ = corpora
    expected_area = 12 * 8 * math.sqrt(math.pi) / (2 * math.sqrt(math.log(2)))
    with np.load(corpus / "truth.npz", allow_pickle=False) as truth:
        assert set(truth.files) == TRUTH_FIELDS
        assert all(np.issubdtype(truth[name].dtype, np.number) for name in truth.files)
        assert truth["component_count"][0] == 1
        values = [truth[name][0, 0] for name in ("center_cm1", "fwhm_cm1", "height", "area")]
        np.testing.assert_allclose(values, [1200, 8, 12, expected_area], rtol=1e-12, atol=1e-12)


def test_prepare_validation_rejects_corrupt_protocol_self_hash(tmp_path: Path, tiny_protocol: tuple[Path, str]) -> None:
    # Given a corrupt self-hash, when preparation runs, then nothing is published.
    protocol = json.loads(tiny_protocol[0].read_text(encoding="utf-8"))
    protocol["validation_cases"][0]["cells"] = 2
    corrupt = tmp_path / "corrupt.json"
    corrupt.write_text(json.dumps(protocol), encoding="utf-8")
    output = tmp_path / "output"
    assert _run(output, corrupt).returncode != 0
    assert not (output / "validation-corpus").exists()


def test_prepare_validation_refuses_to_overwrite_existing_corpus(
    corpora: tuple[Path, Path, str], tiny_protocol: tuple[Path, str],
) -> None:
    # Given an existing corpus, when another preparation is requested, then its bytes are retained.
    corpus, _, _ = corpora
    before = {path.name: _sha256(path) for path in corpus.iterdir()}
    assert _run(corpus.parent, tiny_protocol[0]).returncode != 0
    assert {path.name: _sha256(path) for path in corpus.iterdir()} == before


def test_corpus_publishes_when_directory_rename_is_denied(
    tmp_path: Path, tiny_protocol: tuple[Path, str], monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: the source filesystem supports files but denies directory renames.
    original_rename = Path.rename

    def deny_directory_rename(path: Path, target: Path) -> Path:
        if path.is_dir():
            raise PermissionError(5, "Directory rename denied", str(path))
        return original_rename(path, target)

    monkeypatch.setattr(Path, "rename", deny_directory_rename)
    # When: the real generator publishes its temporary corpus.
    result = prepare_validation_corpus(tmp_path / "output", tiny_protocol[0])
    # Then: a complete committed manifest binds every actual asset.
    manifest = json.loads((result.output_path / "manifest.json").read_text(encoding="utf-8"))
    assert result.record_count == manifest["record_count"] == 14
    assert manifest["asset_sha256"] == {name: _sha256(result.output_path / name) for name in ASSETS}
