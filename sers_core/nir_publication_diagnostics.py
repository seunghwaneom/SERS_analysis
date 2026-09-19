"""Orchestration and canonical artifact writing for ORIGINAL-method diagnosis."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import platform
import sys
from typing import Callable

import numpy as np

from .config import AnalysisConfig
from .io import MalformedSpectrumError, load_spectral_record
from .nir_publication_identity import AcquisitionIdentity, acquisition_identity, cohort_id, identity_projection
from .nir_publication_inventory import inventory_archive, inventory_projection
from .nir_publication_original import CohortEvidence, RecordEvidence, diagnose_original_cohort
from .nir_publication_types import JsonObject
from .types import CancelCheck, SpectralRecord


_NUMERICAL_SOURCES = (
    "sers_core/io.py", "sers_core/config.py", "sers_core/candidate_discovery.py",
    "sers_core/pipeline.py", "sers_core/fitters.py", "sers_core/preprocess.py",
    "sers_core/models.py", "sers_core/types.py", "sers_core/analysis.py", "sers_core/cpa_band.py",
)


@dataclass(frozen=True, slots=True)
class PublicationDiagnosticResult:
    output_path: Path
    payload: JsonObject


def _package_versions() -> dict[str, str]:
    values: dict[str, str] = {}
    for package in ("matplotlib", "numpy", "pybaselines", "scipy"):
        try:
            values[package] = version(package)
        except PackageNotFoundError:
            values[package] = "unavailable"
    return values


def _configuration(config: AnalysisConfig) -> JsonObject:
    return {
        "profile_id": config.acquisition_profile.profile_id,
        "profile_sha256": config.acquisition_profile_sha256,
        "profile_source_kind": config.profile_source_kind,
        "profile_base_id": config.profile_base_id,
        "normalization": config.spectrum_normalization,
        "despike": {
            "enabled": config.despike_enabled,
            "threshold": config.despike_threshold,
            "max_passes": config.despike_max_passes,
            "max_width_cm1": config.despike_max_width_cm1,
        },
        "fitting": {
            "assessment_fit_attempts": config.assessment_fit_attempts,
            "assessment_fit_maxfev": config.assessment_fit_maxfev,
            "assessment_fit_tolerance": config.assessment_fit_tolerance,
            "fit_attempts": config.fit_attempts,
            "fit_maxfev": config.fit_maxfev,
            "random_seed": config.random_seed,
        },
    }


def _digest_json(value: JsonObject) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()
    return sha256(encoded).hexdigest()


def _numerical_hashes(project_root: Path) -> dict[str, str]:
    return {
        relative: sha256((project_root / relative).read_bytes()).hexdigest()
        for relative in _NUMERICAL_SOURCES
    }


def _failed_evidence(records: list[SpectralRecord], reason: str) -> CohortEvidence:
    return CohortEvidence(
        tuple(RecordEvidence(record.filepath, "numerical_failure", reason, (), ()) for record in records),
        (reason,),
    )


def run_publication_diagnosis(
    source_root: Path,
    output_dir: Path,
    config: AnalysisConfig,
    *,
    progress_callback: Callable[[str, int, int], None] | None = None,
    cancel_check: CancelCheck | None = None,
) -> PublicationDiagnosticResult:
    """Inventory, admit, partition, fit, reconcile, and atomically publish one archive."""
    project_root = Path(__file__).resolve().parents[1]
    numerical_before = _numerical_hashes(project_root)
    inventory = inventory_archive(source_root, cancel_check=cancel_check)
    loaded: list[SpectralRecord] = []
    identities: dict[str, AcquisitionIdentity] = {}
    malformed: dict[str, str] = {}
    total_sources = len(inventory.analysis_sources)
    for index, item in enumerate(inventory.analysis_sources, start=1):
        if cancel_check is not None:
            cancel_check()
        try:
            record = load_spectral_record(str(item.path))
        except (MalformedSpectrumError, OSError, UnicodeError, ValueError) as exc:
            malformed[str(item.path)] = f"source_load_failed:{type(exc).__name__}:{exc}"
        else:
            try:
                identity = acquisition_identity(inventory.root, record)
            except (OSError, UnicodeError, ValueError, TypeError) as exc:
                malformed[str(item.path)] = f"identity_failed:{type(exc).__name__}:{exc}"
            else:
                identities[record.filepath] = identity
                loaded.append(record)
        if progress_callback is not None:
            progress_callback("publication_admission", index, total_sources)

    cohorts: dict[str, list[SpectralRecord]] = defaultdict(list)
    for record in loaded:
        cohorts[cohort_id(identities[record.filepath])].append(record)
    evidence_by_record: dict[str, RecordEvidence] = {}
    cohort_rows: list[JsonObject] = []
    for index, (cohort, records) in enumerate(sorted(cohorts.items()), start=1):
        ordered = sorted(records, key=lambda item: item.filepath.casefold())
        try:
            evidence = diagnose_original_cohort(
                ordered, config, progress_callback=progress_callback, cancel_check=cancel_check
            )
        except (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError) as exc:
            reason = f"original_method_failed:{type(exc).__name__}:{exc}"
            evidence = _failed_evidence(ordered, reason)
        evidence_by_record.update({item.record_id: item for item in evidence.records})
        cohort_rows.append({
            "cohort_id": cohort,
            "record_paths": [identities[item.filepath].archive_relative_path for item in ordered],
            "warnings": list(evidence.warnings),
        })
        if progress_callback is not None:
            progress_callback("publication_cohort", index, len(cohorts))

    record_rows: list[JsonObject] = []
    for item in inventory.analysis_sources:
        absolute = str(item.path)
        if absolute in malformed:
            record_rows.append({
                "path": item.relative_path,
                "diagnostic_state": "malformed",
                "reason": malformed[absolute],
                "cohort_id": None,
                "identity": None,
                "candidates": [],
                "fits": [],
            })
            continue
        identity = identities[absolute]
        evidence = evidence_by_record[absolute]
        record_rows.append({
            "path": item.relative_path,
            "diagnostic_state": evidence.state,
            "reason": evidence.reason,
            "cohort_id": cohort_id(identity),
            "identity": identity_projection(identity),
            "candidates": list(evidence.candidates),
            "fits": list(evidence.fits),
        })
    states = Counter(str(item["diagnostic_state"]) for item in record_rows)
    configuration = _configuration(config)
    numerical_after = _numerical_hashes(project_root)
    payload: JsonObject = {
        "schema_version": 1,
        "phase": "diagnose",
        "method": "ORIGINAL",
        "status": "complete",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "inventory": inventory_projection(inventory),
        "cohorts": cohort_rows,
        "records": {
            "denominator": {
                "analysis_sources": total_sources,
                "loaded": len(loaded),
                "malformed": len(malformed),
                "accounted": len(record_rows),
            },
            "counts_by_state": dict(sorted(states.items())),
            "items": record_rows,
        },
        "provenance": {
            "source_tree_sha256": inventory.source_tree_sha256,
            "configuration": configuration,
            "configuration_sha256": _digest_json(configuration),
            "random_seed": config.random_seed,
            "numerical_source_sha256_before": numerical_before,
            "numerical_source_sha256_after": numerical_after,
            "numerical_sources_unchanged": numerical_before == numerical_after,
            "runtime": {
                "python": sys.version,
                "platform": platform.platform(),
                "packages": _package_versions(),
            },
        },
    }
    destination = output_dir.expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=True)
    output_path = destination / "diagnostic.json"
    temporary = destination / ".diagnostic.json.tmp"
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(output_path)
    return PublicationDiagnosticResult(output_path, payload)
