"""Potential response entries fixtures."""

from __future__ import annotations

from hashlib import sha256
import importlib.util
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]


def _runner():
    path = ROOT / "SERS data analysis local.py"
    spec = importlib.util.spec_from_file_location("potential_response_cli_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _review() -> dict[str, object]:
    return {
        "schema_version": "sers-potential-response-review/v1",
        "input_sha256": "a" * 64,
        "source_review": {
            "input_sha256": "a" * 64,
            "records": [],
            "exclusions": [],
            "calibration_status": "observed_profile_uncalibrated",
        },
        "candidate_set": {"candidates": []},
    }


def _file_review(source: Path) -> dict[str, object]:
    review = _review()
    source_review = review["source_review"]
    assert isinstance(source_review, dict)
    source_review["records"] = [{
        "record_id": str(source),
        "source_id": str(source),
        "raw_file_sha256": sha256(source.read_bytes()).hexdigest(),
    }]
    return review
