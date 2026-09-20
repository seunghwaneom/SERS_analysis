#!/usr/bin/env python
# /// script
# requires-python = ">=3.14"
# dependencies = []
# ///

# ─── How to run ───
# From D:/Google/.SERS_analysis with its verified scientific environment:
#   python -m scripts.nir_benchmark_support.run_nir_publication_benchmark
# This predicts and seals all observations before opening truth/design for scoring.
# ──────────────────

"""Run the complete sealed publication benchmark without truth leakage."""
from __future__ import annotations

from dataclasses import asdict, replace
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import platform
import sys
from time import perf_counter
from typing import Final

EXECUTION_ROOT: Final = Path(__file__).resolve().parent
ROOT: Final = EXECUTION_ROOT.parents[1]
for import_root in (ROOT,):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from .nir_benchmark_effects import effect_observations  # noqa: E402
from .nir_benchmark_evidence import persist_prediction_evidence  # noqa: E402
from .nir_benchmark_hashes import CODE_PATHS  # noqa: E402
from .nir_benchmark_protocol import load_recovery_protocol  # noqa: E402
from .nir_benchmark_truth import load_known_effect_truth, load_recovery_truth  # noqa: E402
from .nir_candidate_inputs import (  # noqa: E402
    CandidateDriverError,
    append_progress,
    code_hashes,
    file_sha256,
    package_versions,
    peak_working_set_bytes,
    write_json,
)
from .nir_candidate_projection import baseline_projection  # noqa: E402
from sers_core import pipeline  # noqa: E402
from sers_core.config import AnalysisConfig, acquisition_profile_sha256, built_in_acquisition_profile  # noqa: E402
from sers_core.nir_publication_benchmark_types import (  # noqa: E402
    FULL_PUBLICATION_BENCHMARK_SEAL,
    PublicationBenchmarkFitRequest,
)
from sers_core.nir_publication_effect_protocol import load_effect_protocol  # noqa: E402
from sers_core.nir_publication_effect_types import EffectScoringInput, EffectValidationScore  # noqa: E402
from sers_core.nir_publication_recovery_types import RecoveryScore  # noqa: E402
from sers_core.nir_publication_types import JsonObject  # noqa: E402
from sers_core.types import BaselineSpec, canonical_sha256  # noqa: E402

CORPUS_ROOT: Final = ROOT / "artifacts" / "nir-publication" / "validation-corpus"
PROTOCOL_PATH: Final = ROOT / "artifacts" / "nir-publication" / "frozen-protocol.json"
SEAL_PATH: Final = ROOT / "artifacts" / "nir-publication" / "validation-corpus-seal.json"
OUTPUT_ROOT: Final = ROOT / "artifacts" / "nir-publication-benchmark"
PROGRESS_PATH: Final = OUTPUT_ROOT / "benchmark-progress.jsonl"
WORKER_COUNT: Final = 12


def _configuration() -> tuple[AnalysisConfig, tuple[BaselineSpec, BaselineSpec]]:
    profile = built_in_acquisition_profile()
    original = profile.discovery.baseline
    if original.method != "arpls":
        raise CandidateDriverError("Recorded publication profile is not arPLS.")
    candidate = replace(original, method="iarpls")
    config = AnalysisConfig(
        base_dir=str(CORPUS_ROOT),
        acquisition_profile=profile,
        acquisition_profile_sha256=acquisition_profile_sha256(profile),
        profile_source_kind="built_in",
        profile_base_id=profile.profile_id,
        fit_maxfev=6000,
        assessment_fit_maxfev=1200,
        assessment_fit_attempts=2,
        assessment_fit_tolerance=1e-8,
        fit_attempts=6,
        refinement_iterations=3,
        random_seed=0,
        spectrum_normalization="none",
        despike_enabled=False,
        verbose=False,
    )
    return config, (candidate, original)


def _metric_rows(recovery_score: RecoveryScore, effect_score: EffectValidationScore) -> list[JsonObject]:
    rows = []
    for metric in (*recovery_score.metrics, *effect_score.metrics):
        rows.append(asdict(metric))
    return rows


def main() -> None:
    started_at = datetime.now(timezone.utc)
    started = perf_counter()
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    manifest_path = CORPUS_ROOT / "manifest.json"
    seal = json.loads(SEAL_PATH.read_text(encoding="utf-8"))
    manifest_hash = file_sha256(manifest_path)
    if manifest_hash != seal["manifest_sha256"]:
        raise CandidateDriverError("Corpus manifest differs from the independent seal.")
    protocol_hash = file_sha256(PROTOCOL_PATH)
    initial_hashes = code_hashes(ROOT, CODE_PATHS)
    config, baselines = _configuration()
    summary_solver_settings = {
        "assessment_fit_attempts": config.assessment_fit_attempts,
        "assessment_fit_maxfev": config.assessment_fit_maxfev,
        "assessment_fit_tolerance": config.assessment_fit_tolerance,
        "fit_attempts": config.fit_attempts,
        "fit_maxfev": config.fit_maxfev,
        "refinement_iterations": config.refinement_iterations,
        "random_seed": config.random_seed,
    }
    configuration_hash = canonical_sha256({
        "profile_sha256": config.acquisition_profile_sha256,
        "normalization": config.spectrum_normalization,
        "despike_enabled": config.despike_enabled,
        "solver_settings": summary_solver_settings,
        "baseline_specs": [baseline_projection(item) for item in baselines],
    })
    append_progress(PROGRESS_PATH, {"stage": "starting", "completed": 0, "total": FULL_PUBLICATION_BENCHMARK_SEAL.record_count})

    def progress(stage: str, completed: int, total: int) -> None:
        append_progress(PROGRESS_PATH, {"stage": stage, "completed": completed, "total": total})
        if completed % 100 == 0 or completed == total:
            print(f"{stage}: {completed}/{total}", flush=True)

    gc.collect()
    result = pipeline.fit_publication_benchmark(
        PublicationBenchmarkFitRequest(
            corpus_root=CORPUS_ROOT,
            corpus_manifest_sha256=manifest_hash,
            config=config,
            baseline_specs=baselines,
            seal=FULL_PUBLICATION_BENCHMARK_SEAL,
            max_workers=WORKER_COUNT,
        ),
        progress_callback=progress,
    )
    if result.record_count != len(result.observations):
        raise CandidateDriverError("Benchmark prediction omitted observations.")

    prediction_seal = persist_prediction_evidence(result, OUTPUT_ROOT)
    prediction_seal_path = OUTPUT_ROOT / "prediction-seal.json"
    prediction_seal_hash = file_sha256(prediction_seal_path)
    prediction_boundary = {
        "stage": "predictions_sealed_before_truth",
        "configuration_sha256": configuration_hash,
        "code_sha256": initial_hashes,
        "protocol_file_sha256": protocol_hash,
        "corpus_manifest_sha256": manifest_hash,
        "prediction_seal_sha256": prediction_seal_hash,
        "prediction_jsonl_sha256": prediction_seal["jsonl_sha256"],
        "prediction_npz_sha256": prediction_seal["npz_sha256"],
    }
    write_json(OUTPUT_ROOT / "prediction-boundary.json", prediction_boundary)
    prediction_boundary_hash = file_sha256(OUTPUT_ROOT / "prediction-boundary.json")
    append_progress(PROGRESS_PATH, {"stage": "predictions_sealed_before_truth", "completed": result.record_count, "total": result.record_count, "prediction_boundary_sha256": prediction_boundary_hash})

    identities = tuple(item.identity for item in result.observations)
    recovery_protocol = load_recovery_protocol(PROTOCOL_PATH)
    recovery_truth = load_recovery_truth(CORPUS_ROOT, identities)
    synthetic_ids = {
        item.record_id
        for item in result.observations
        if item.identity.kind == "synthetic_recovery_and_intervals"
    }
    recovery_predictions = tuple(
        item for item in result.predictions if item.record_id in synthetic_ids
    )
    recovery_score = pipeline.score_publication_recovery(
        recovery_truth,
        recovery_predictions,
        recovery_protocol,
    )
    effect_protocol = load_effect_protocol(PROTOCOL_PATH)
    null_observations = effect_observations(result.observations, "null_voltage_effect")
    known_observations = effect_observations(result.observations, "known_voltage_change_recovery")
    null_analysis = pipeline.infer_publication_voltage_effects(null_observations, effect_protocol.null_case, effect_protocol.interval_level)
    known_analysis = pipeline.infer_publication_voltage_effects(known_observations, effect_protocol.known_case, effect_protocol.interval_level)
    known_truth = load_known_effect_truth(CORPUS_ROOT, identities)
    effect_score = pipeline.score_publication_voltage_effects(EffectScoringInput(null_analysis, known_analysis, known_truth, effect_protocol))

    scoring_evidence = {
        "recovery_metrics": [asdict(item) for item in recovery_score.metrics],
        "recovery_accounting": [asdict(item) for item in recovery_score.accounting],
        "recovery_extra_claims": [asdict(item) for item in recovery_score.extra_claims],
        "null_effects": [asdict(item) for item in null_analysis.cohorts],
        "known_effects": [asdict(item) for item in known_analysis.cohorts],
        "known_truth": [asdict(item) for item in known_truth],
        "effect_metrics": [asdict(item) for item in effect_score.metrics],
    }
    write_json(OUTPUT_ROOT / "benchmark-scoring-evidence.json", scoring_evidence)
    if code_hashes(ROOT, CODE_PATHS) != initial_hashes or file_sha256(manifest_path) != manifest_hash or file_sha256(PROTOCOL_PATH) != protocol_hash:
        raise CandidateDriverError("Executed code or frozen inputs changed during the run.")
    metrics = _metric_rows(recovery_score, effect_score)
    expected_metric_ids = tuple(item.metric_id for item in (*recovery_protocol.metric_specs, *effect_protocol.metric_specs))
    if tuple(item["metric_id"] for item in metrics) != expected_metric_ids:
        raise CandidateDriverError("Scoring did not return every protocol-applicable metric exactly once.")
    summary = {
        "schema": "sers-nir-publication-benchmark-summary/v1",
        "started_at": started_at.isoformat(),
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": perf_counter() - started,
        "metrics": metrics,
        "metric_count": len(metrics),
        "counts": {
            "records": result.record_count,
            "points": result.point_count,
            "predictions": len(result.predictions),
            "recovery_predictions": len(recovery_predictions),
            "recovery_truth_records": len(recovery_truth),
            "recovery_components": len(recovery_score.accounting),
            "null_observations": len(null_observations),
            "null_cohorts": len(null_analysis.cohorts),
            "known_observations": len(known_observations),
            "known_cohorts": len(known_analysis.cohorts),
            "prediction_statuses": prediction_seal["statuses"],
            "association_statuses": prediction_seal["single_band_association_statuses"],
        },
        "baseline_spec_order": ["iarpls_candidate_primary", "arpls_alternative"],
        "baseline_specs": [baseline_projection(item) for item in baselines],
        "solver_settings": summary_solver_settings,
        "supplemental_generalization_checks": {
            "included_in_sealed_metrics": False,
            "execution_order": "after_current_sealed_validation",
            "production_surface": "sers_core.pipeline.fit_publication_region",
            "scope": "Arbitrary supplied spectral arrays, domains, identifiers, and retained model/baseline alternatives.",
            "command": "python -m pytest -q tests/test_nir_publication_fitting.py tests/test_nir_benchmark_driver_evidence.py",
        },
        "runtime": {
            "python": sys.version,
            "platform": platform.platform(),
            "packages": package_versions(),
            "worker_count": WORKER_COUNT,
            "peak_working_set_bytes": peak_working_set_bytes(),
        },
        "hashes": {
            "configuration_sha256": configuration_hash,
            "prediction_boundary_sha256": prediction_boundary_hash,
            "protocol_file_sha256": protocol_hash,
            "protocol_sha256": result.protocol_sha256,
            "corpus_manifest_sha256": manifest_hash,
            "corpus_assets": seal["asset_sha256"],
            "prediction_seal_sha256": prediction_seal_hash,
            "prediction_jsonl_sha256": prediction_seal["jsonl_sha256"],
            "prediction_npz_sha256": prediction_seal["npz_sha256"],
            "scoring_evidence_sha256": file_sha256(OUTPUT_ROOT / "benchmark-scoring-evidence.json"),
            "code_sha256": initial_hashes,
        },
    }
    write_json(OUTPUT_ROOT / "benchmark-summary.json", summary)
    append_progress(PROGRESS_PATH, {"stage": "complete", "completed": result.record_count, "total": result.record_count})
    print(json.dumps({"metrics": metrics, "counts": summary["counts"]}, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
