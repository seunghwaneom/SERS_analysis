from __future__ import annotations

from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

import pytest

from sers_core.nir_publication_diagnostics import _NUMERICAL_SOURCES
from sers_core.nir_publication_types import JsonObject


PROJECT_ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = PROJECT_ROOT / "SERS data analysis local.py"


def _canonical_sha256(payload: JsonObject) -> str:
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode()
    return sha256(encoded).hexdigest()


def _write_json(path: Path, payload: JsonObject) -> bytes:
    encoded = (json.dumps(payload, sort_keys=True, ensure_ascii=False, allow_nan=True) + "\n").encode()
    path.write_bytes(encoded)
    return encoded


def _complete_diagnostic() -> JsonObject:
    numerical_hashes = {
        name: sha256((PROJECT_ROOT / name).read_bytes()).hexdigest()
        for name in _NUMERICAL_SOURCES
    }
    return {
        "schema_version": 1,
        "phase": "diagnose",
        "method": "ORIGINAL",
        "status": "complete",
        "inventory": {
            "denominator": {"total_files": 2, "classified_files": 2},
            "counts_by_classification": {"analysis_asc": 2},
            "files": [
                {"path": f"cohort/{name}.asc", "classification": "analysis_asc"}
                for name in ("sample-a", "sample-b")
            ],
        },
        "records": {
            "denominator": {"analysis_sources": 2, "loaded": 2, "malformed": 0, "accounted": 2},
            "counts_by_state": {"fit_evidence": 2},
            "items": [
                {
                    "path": f"cohort/{name}.asc",
                    "diagnostic_state": "fit_evidence",
                    "fits": [{"success": True, "model_family": "pseudo_voigt"}],
                }
                for name in ("sample-a", "sample-b")
            ],
        },
        "provenance": {
            "source_tree_sha256": sha256(b"fixture source tree").hexdigest(),
            "configuration_sha256": sha256(b"fixture configuration").hexdigest(),
            "numerical_source_sha256_before": numerical_hashes,
            "numerical_source_sha256_after": dict(numerical_hashes),
            "numerical_sources_unchanged": True,
        },
    }


def _candidate(diagnostic_sha256: str) -> JsonObject:
    # These values exercise the validator, not the real scientific protocol.
    return {
        "schema_version": 1,
        "protocol_id": "fixture-protocol-v1",
        "diagnostic_sha256": diagnostic_sha256,
        "metric_definitions": {
            "center_error_cm1": {"unit": "cm-1", "acceptance_direction": "maximum"},
            "coverage_fraction": {"unit": "fraction", "acceptance_direction": "minimum"},
        },
        "concrete_thresholds": {"center_error_cm1": 1.25, "coverage_fraction": 0.8},
        "validation_cases": [
            {"case_id": "fixture-synthetic-recovery", "metric_ids": ["center_error_cm1", "coverage_fraction"]}
        ],
        "comparison_rules": {"reference_method": "ORIGINAL", "decision": "all_metrics"},
        "exclusion_rules": [{"rule_id": "fixture-unsupported-region", "diagnostic_state": "no_candidate"}],
    }


def _invoke_freeze(output_dir: Path, candidate_path: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable, str(LAUNCHER), "--publication-phase", "freeze",
            "--publication-output", str(output_dir), "--protocol-input", str(candidate_path),
        ],
        cwd=PROJECT_ROOT, capture_output=True, text=True, check=False, timeout=30,
    )


def _arrange_valid_inputs(tmp_path: Path) -> tuple[Path, Path, JsonObject]:
    output_dir = tmp_path / "report"
    output_dir.mkdir()
    diagnostic_bytes = _write_json(output_dir / "diagnostic.json", _complete_diagnostic())
    candidate = _candidate(sha256(diagnostic_bytes).hexdigest())
    candidate_path = tmp_path / "candidate.json"
    _write_json(candidate_path, candidate)
    return output_dir, candidate_path, candidate


def test_freeze_writes_canonical_immutable_protocol_when_evidence_is_complete(tmp_path: Path) -> None:
    # Given: complete evidence and concrete fixture-only criteria.
    output_dir, candidate_path, candidate = _arrange_valid_inputs(tmp_path)
    # When: the existing CLI is asked to freeze that protocol.
    completed = _invoke_freeze(output_dir, candidate_path)
    # Then: input values survive and the frozen artifact has a verifiable identity.
    assert completed.returncode == 0, completed.stderr
    frozen = json.loads((output_dir / "frozen-protocol.json").read_text(encoding="utf-8"))
    assert all(frozen[field] == value for field, value in candidate.items())
    assert datetime.fromisoformat(frozen["frozen_at"]).tzinfo is not None
    projection = {field: value for field, value in frozen.items() if field != "protocol_sha256"}
    assert frozen["protocol_sha256"] == _canonical_sha256(projection)


@pytest.mark.parametrize("diagnostic_present", [False, True])
def test_freeze_rejects_absent_or_incomplete_diagnosis(tmp_path: Path, diagnostic_present: bool) -> None:
    # Given: no diagnostic, or one that is still running.
    output_dir = tmp_path / "report"
    output_dir.mkdir()
    diagnostic_hash = "0" * 64
    if diagnostic_present:
        diagnostic = _complete_diagnostic()
        diagnostic["status"] = "running"
        diagnostic_hash = sha256(_write_json(output_dir / "diagnostic.json", diagnostic)).hexdigest()
    candidate_path = tmp_path / "candidate.json"
    _write_json(candidate_path, _candidate(diagnostic_hash))
    # When: freeze is requested.
    completed = _invoke_freeze(output_dir, candidate_path)
    # Then: no frozen decision is published.
    assert completed.returncode == 2
    assert not (output_dir / "frozen-protocol.json").exists()


def test_freeze_rejects_diagnostic_identity_mismatch(tmp_path: Path) -> None:
    # Given: a candidate tied to different evidence.
    output_dir, candidate_path, candidate = _arrange_valid_inputs(tmp_path)
    candidate["diagnostic_sha256"] = "f" * 64
    _write_json(candidate_path, candidate)
    # When: freeze is requested.
    completed = _invoke_freeze(output_dir, candidate_path)
    # Then: the mismatched decision is rejected without publication.
    assert completed.returncode == 2
    assert not (output_dir / "frozen-protocol.json").exists()


@pytest.mark.parametrize("thresholds", [
    {"coverage_fraction": 0.8},
    {"center_error_cm1": float("nan"), "coverage_fraction": 0.8},
    {"center_error_cm1": True, "coverage_fraction": 0.8},
])
def test_freeze_rejects_missing_nonfinite_or_boolean_thresholds(tmp_path: Path, thresholds: JsonObject) -> None:
    # Given: criteria with missing or non-numeric decision values.
    output_dir, candidate_path, candidate = _arrange_valid_inputs(tmp_path)
    candidate["concrete_thresholds"] = thresholds
    _write_json(candidate_path, candidate)
    # When: freeze is requested.
    completed = _invoke_freeze(output_dir, candidate_path)
    # Then: no placeholder protocol can become immutable.
    assert completed.returncode == 2
    assert not (output_dir / "frozen-protocol.json").exists()


def test_freeze_refuses_to_replace_existing_protocol(tmp_path: Path) -> None:
    # Given: a valid, self-hashed protocol is already frozen.
    output_dir, candidate_path, candidate = _arrange_valid_inputs(tmp_path)
    original = {**candidate, "frozen_at": "2026-01-01T00:00:00+00:00"}
    original["protocol_sha256"] = _canonical_sha256(original)
    frozen_path = output_dir / "frozen-protocol.json"
    original_bytes = _write_json(frozen_path, original)
    candidate["protocol_id"] = "replacement-protocol"
    _write_json(candidate_path, candidate)
    # When: a replacement is requested.
    completed = _invoke_freeze(output_dir, candidate_path)
    # Then: the original bytes are retained.
    assert completed.returncode == 2
    assert frozen_path.read_bytes() == original_bytes
