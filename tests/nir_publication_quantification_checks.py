"""Full-artifact checks used by the Seed's canonical quantification test."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import subprocess
import sys

import numpy as np


def verify_full_quantification(launcher: Path) -> None:
    artifact_root = launcher.parent / "artifacts" / "nir-publication"
    protocol_path = artifact_root / "frozen-protocol.json"
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    summary = json.loads((artifact_root / "diagnostic-summary.json").read_text(encoding="utf-8"))
    seal = json.loads((artifact_root / "validation-corpus-seal.json").read_text(encoding="utf-8"))
    metric_ids = set(protocol["metric_definitions"])
    assert len(metric_ids) == 24
    assert seal["record_count"] == 30720
    completed = subprocess.run(
        [
            sys.executable, str(launcher), "--publication-phase", "quantify",
            "--publication-output", str(artifact_root),
            "--frozen-protocol", str(protocol_path), "--matplotlib-backend", "Agg",
        ],
        cwd=launcher.parent, capture_output=True, text=True, check=False, timeout=86400,
    )
    assert completed.returncode == 0, completed.stderr
    quantification_path = artifact_root / "quantification.csv"
    validation_path = artifact_root / "validation.json"
    validation = json.loads(validation_path.read_text(encoding="utf-8"))
    assert validation["phase"] == "quantify"
    assert validation["diagnostic_sha256"] == protocol["diagnostic_sha256"]
    assert validation["protocol_sha256"] == protocol["protocol_sha256"]
    assert validation["corpus_manifest_sha256"] == seal["manifest_sha256"]
    assert validation["accounting"] == {
        "archive_files": summary["files"],
        "analysis_records": summary["analysis_records"],
        "cohorts": summary["cohorts"],
        "frozen_regions": summary["unique_cohort_regions"],
        "reference_fit_rows": summary["original_fit_records"],
        "validation_records": seal["record_count"],
        "observation_points": seal["observation_points"],
    }
    metrics = validation["metrics"]
    assert set(metrics) == metric_ids
    for metric_id, result in metrics.items():
        assert result["threshold"] == protocol["concrete_thresholds"][metric_id]
        assert result["acceptance_direction"] == protocol["metric_definitions"][metric_id]["acceptance_direction"]
        assert type(result["passed"]) is bool
        assert isinstance(result["denominators"], dict) and result["denominators"]
        value = result["value"]
        if value is None:
            assert result["passed"] is False
            assert result["reasons"]
        else:
            assert type(value) in {int, float}
            assert np.isfinite(value)
            threshold = protocol["concrete_thresholds"][metric_id]
            direction = protocol["metric_definitions"][metric_id]["acceptance_direction"]
            expected_pass = value >= threshold if direction == "minimum" else value <= threshold
            assert result["passed"] is expected_pass
    assert validation["publication_ready"] is all(result["passed"] for result in metrics.values())
    assert validation["publication_ready"] is True
    required_columns = {
        "record_id", "cohort_id", "region_id", "variant_id", "published_variant_id",
        "component_id", "candidate_id", "baseline_method", "model_family",
        "noise_identity", "configuration_sha256", "operational_status",
        "operational_reasons", "publication_status", "publication_reasons",
        "fit_center_cm1", "fit_fwhm_cm1", "fit_height", "fit_area",
        "publication_center_cm1", "publication_fwhm_cm1", "publication_height",
        "publication_area", "uncertainty_kind", "uncertainty_unavailable_reason",
        "diagnostic_sha256", "protocol_sha256", "corpus_manifest_sha256",
    }
    variant_statuses: dict[tuple[str, str, str], set[str]] = {}
    published_references: set[tuple[str, str, str]] = set()
    row_count = 0
    with quantification_path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        assert required_columns <= set(reader.fieldnames or ())
        for row in reader:
            row_count += 1
            assert row["operational_status"] in {"fit_succeeded", "fit_failed", "not_attempted"}
            assert row["publication_status"] in {"supported", "withheld", "unavailable"}
            assert row["protocol_sha256"] == protocol["protocol_sha256"]
            assert row["corpus_manifest_sha256"] == seal["manifest_sha256"]
            if row["publication_status"] != "supported":
                assert all(row[column] == "" for column in (
                    "publication_center_cm1", "publication_fwhm_cm1",
                    "publication_height", "publication_area",
                ))
            if row["variant_id"]:
                key = (row["record_id"], row["region_id"], row["variant_id"])
                variant_statuses.setdefault(key, set()).add(row["publication_status"])
            if row["published_variant_id"]:
                published_references.add((row["record_id"], row["region_id"], row["published_variant_id"]))
    assert row_count >= summary["analysis_records"]
    assert all("supported" in variant_statuses[reference] for reference in published_references)
