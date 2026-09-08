from __future__ import annotations

from hashlib import sha256
from collections.abc import Mapping
import json
from pathlib import Path

import numpy as np
import pytest

from sers_core.nir_publication_types import JsonObject
from sers_core.types import CandidateSet, SpectralRecord
from sers_core.candidate_discovery import discover_peak_candidates
from sers_core.config import (
    AnalysisConfig,
    acquisition_profile_sha256,
    build_analysis_plan_draft,
    built_in_acquisition_profile,
    candidate_region_bounds,
)
from sers_core.io import load_spectral_record
from sers_core.nir_publication_diagnostics import _configuration
from sers_core.nir_publication_identity import (
    acquisition_identity,
    cohort_id,
    identity_projection,
)
from sers_core.nir_publication_inventory import (
    inventory_archive,
    inventory_projection,
)
from sers_core.nir_publication_original import _candidate_projection
from sers_core.pipeline import _prepare_staged_working_records
from sers_core.preprocess import ProjectBaselineProvider
from sers_core.scenarios import analysis_plan_to_dict


def _write_spectrum(path: Path, center: float) -> None:
    path.parent.mkdir(parents=True)
    x = np.linspace(548.3468, 1782.2109, 301)
    y = (
        30.0
        + 0.002 * (x - x[0])
        + 150.0 * np.exp(-0.5 * ((x - center) / 12.0) ** 2)
    )
    path.write_text(
        "Date and Time: Thu Sep 12 14:10:11.123 2024\n"
        + "\n".join(
            f"{x_value:.8f} {y_value:.9f}"
            for x_value, y_value in zip(x, y, strict=True)
        )
        + "\n",
        encoding="utf-8",
    )


def _protocol(diagnostic_sha256: str) -> JsonObject:
    cases = {
        "synthetic-spectrum-grid-v1": "synthetic_recovery_and_intervals",
        "null-voltage-cohorts-v1": "null_voltage_effect",
        "known-changing-cohorts-v1": "known_voltage_change_recovery",
        "paired-full-archive-v1": "real_data_comparison",
        "deterministic-replay-v1": "repeatability",
        "model-baseline-hierarchy-sensitivity-v1":
            "model_and_baseline_sensitivity",
    }
    payload: JsonObject = {
        "schema_version": 1,
        "protocol_id": "archive-fixture",
        "diagnostic_sha256": diagnostic_sha256,
        "metric_definitions": {
            "fixture_metric": {
                "unit": "indicator",
                "acceptance_direction": "minimum",
            },
        },
        "concrete_thresholds": {"fixture_metric": 1},
        "validation_cases": [
            {
                "case_id": case_id,
                "kind": kind,
                "metric_ids": ["fixture_metric"],
            }
            for case_id, kind in cases.items()
        ],
        "comparison_rules": {
            "reference_method": "ORIGINAL",
            "decision": "fixture",
        },
        "exclusion_rules": [
            {"rule_id": "malformed", "diagnostic_state": "malformed"},
        ],
        "frozen_at": "2026-09-07T00:00:00+00:00",
    }
    canonical = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode()
    return {**payload, "protocol_sha256": sha256(canonical).hexdigest()}


def _discover(record: SpectralRecord, config: AnalysisConfig) -> CandidateSet:
    working = _prepare_staged_working_records(
        [record],
        config,
        config.acquisition_profile,
        cancel_check=None,
    )
    provider = ProjectBaselineProvider(
        maximum_spacing_ratio=(
            config.acquisition_profile.discovery.maximum_spacing_ratio
        )
    )
    return discover_peak_candidates(
        working,
        config.acquisition_profile,
        provider,
    )


def build_archive_fixture(tmp_path: Path) -> tuple[Path, Path, Path, Mapping[str, str], int]:
    root = tmp_path / "archive"
    paths = (
        root / "Experiment A" / "SPOTA1" / "sample 0V.asc",
        root / "Experiment B" / "SPOTB1" / "sample 0V.asc",
    )
    _write_spectrum(paths[0], 701.0)
    _write_spectrum(paths[1], 808.5)
    malformed = root / "Experiment A" / "SPOTA1" / "broken 0.1V.asc"
    malformed.parent.mkdir(parents=True, exist_ok=True)
    malformed.write_text("548 nan\n", encoding="utf-8")
    before = {
        path.relative_to(root).as_posix(): sha256(path.read_bytes()).hexdigest()
        for path in root.rglob("*")
        if path.is_file()
    }

    profile = built_in_acquisition_profile()
    config = AnalysisConfig(
        base_dir=str(root),
        acquisition_profile=profile,
        acquisition_profile_sha256=acquisition_profile_sha256(profile),
        profile_source_kind="built_in",
        profile_base_id=profile.profile_id,
        fit_attempts=1,
        fit_maxfev=1200,
        assessment_fit_attempts=1,
        assessment_fit_maxfev=600,
        despike_enabled=False,
        spectrum_normalization="none",
        verbose=False,
    )
    plan = build_analysis_plan_draft(
        lifecycle="needs_discovery",
        acquisition_profile=profile,
        preprocessing_provenance={},
    )
    profile_payload = analysis_plan_to_dict(plan)["acquisition_profile"]
    inventory = inventory_archive(root)
    rows: list[JsonObject] = []
    cohorts: list[JsonObject] = []
    expected_regions = 0

    for index, path in enumerate(paths):
        record = load_spectral_record(str(path))
        identity = acquisition_identity(root, record)
        candidates = _discover(record, config)
        assert candidates.candidates
        assert candidates.search_range_cm1[1] < 2200.0
        expected_regions += len(candidates.candidates)
        rows.append(
            {
                "path": identity.archive_relative_path,
                "cohort_id": cohort_id(identity),
                "identity": identity_projection(identity),
                "candidates": [
                    _candidate_projection(candidate, record.filepath)
                    for candidate in candidates.candidates
                ],
                "fits": [
                    {
                        "success": True,
                        "profile_provenance": {
                            "profile_sha256":
                                config.acquisition_profile_sha256,
                            "profile": profile_payload,
                        },
                    }
                    for candidate in candidates.candidates
                ],
                "diagnostic_state": "fit_evidence",
                "reason": None,
            }
        )
        record_paths = [identity.archive_relative_path]
        if index == 0:
            record_paths.append(malformed.relative_to(root).as_posix())
        cohorts.append(
            {
                "cohort_id": cohort_id(identity),
                "record_paths": record_paths,
                "warnings": list(candidates.warnings),
            }
        )

    malformed_relative = malformed.relative_to(root).as_posix()
    rows.append(
        {
            "path": malformed_relative,
            "cohort_id": None,
            "identity": None,
            "candidates": [],
            "fits": [],
            "diagnostic_state": "malformed",
            "reason": "MalformedSpectrumError: fixture",
        }
    )
    configuration = _configuration(config)
    payload = {
        "schema_version": 1,
        "phase": "diagnose",
        "method": "ORIGINAL",
        "status": "complete",
        "inventory": inventory_projection(inventory),
        "cohorts": cohorts,
        "records": {
            "counts_by_state": {"fit_evidence": 2, "malformed": 1},
            "denominator": {
                "analysis_sources": 3,
                "loaded": 2,
                "malformed": 1,
                "accounted": 3,
            },
            "items": rows,
        },
        "provenance": {
            "source_tree_sha256": inventory.source_tree_sha256,
            "configuration": configuration,
            "configuration_sha256": sha256(
                json.dumps(
                    configuration,
                    sort_keys=True,
                    separators=(",", ":"),
                    ensure_ascii=False,
                ).encode()
            ).hexdigest(),
        },
    }
    diagnostic_path = tmp_path / "diagnostic.json"
    diagnostic_path.write_text(json.dumps(payload), encoding="utf-8")
    protocol_path = tmp_path / "frozen-protocol.json"
    protocol_path.write_text(
        json.dumps(
            _protocol(sha256(diagnostic_path.read_bytes()).hexdigest())
        ),
        encoding="utf-8",
    )
    return root, diagnostic_path, protocol_path, before, expected_regions
