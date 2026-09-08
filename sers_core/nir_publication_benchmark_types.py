"""Truth-free contracts for sealed validation-corpus prediction."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Final, Literal

from .config import AnalysisConfig
from .nir_publication_recovery_types import RecoveryPredictionRecord
from .nir_publication_result import PublicationRecordRegionResult
from .types import BaselineSpec, CandidateSet


BenchmarkKind = Literal[
    "synthetic_recovery_and_intervals",
    "null_voltage_effect",
    "known_voltage_change_recovery",
]
BenchmarkStatus = Literal[
    "predeclared_numeric_evidence",
    "insufficient_numeric_evidence",
    "no_candidate",
    "numerical_failure",
]
BenchmarkErrorReason = Literal[
    "invalid_manifest_hash",
    "invalid_asset_hash",
    "invalid_manifest",
    "invalid_records",
    "invalid_observations",
    "seal_mismatch",
    "invalid_worker_count",
    "empty_baselines",
]


class PublicationBenchmarkError(ValueError):
    """The sealed prediction boundary is invalid."""

    def __init__(
        self,
        reason: BenchmarkErrorReason,
        detail: str,
    ) -> None:
        self.reason = reason
        self.detail = detail
        super().__init__(detail)


@dataclass(frozen=True, slots=True)
class BenchmarkSeal:
    record_count: int
    point_count: int
    case_record_counts: tuple[tuple[str, int], ...]


FULL_PUBLICATION_BENCHMARK_SEAL: Final = BenchmarkSeal(
    record_count=30_720,
    point_count=9_366_204,
    case_record_counts=(
        ("synthetic-spectrum-grid-v1", 4_800),
        ("null-voltage-cohorts-v1", 21_600),
        ("known-changing-cohorts-v1", 4_320),
        ("paired-full-archive-v1", 0),
        ("deterministic-replay-v1", 0),
        ("model-baseline-hierarchy-sensitivity-v1", 0),
    ),
)


@dataclass(frozen=True, slots=True)
class BenchmarkIdentity:
    record_id: str
    case_id: str
    kind: BenchmarkKind
    cell_index: int | None
    replicate_index: int | None
    cohort_index: int | None
    physical_spot_index: int | None
    scan_index: int | None
    voltage_v: float | None


@dataclass(frozen=True, slots=True)
class BenchmarkObservationResult:
    record_id: str
    identity: BenchmarkIdentity
    status: BenchmarkStatus
    reasons: tuple[str, ...]
    candidates: CandidateSet | None
    region_results: tuple[PublicationRecordRegionResult, ...]
    prediction: RecoveryPredictionRecord | None


@dataclass(frozen=True, slots=True)
class PublicationBenchmarkFitRequest:
    corpus_root: Path
    corpus_manifest_sha256: str
    config: AnalysisConfig
    baseline_specs: tuple[BaselineSpec, ...]
    seal: BenchmarkSeal = FULL_PUBLICATION_BENCHMARK_SEAL
    max_workers: int = 1

    def __post_init__(self) -> None:
        if re.fullmatch(
            r"[0-9a-f]{64}",
            self.corpus_manifest_sha256,
        ) is None:
            raise PublicationBenchmarkError(
                "invalid_manifest_hash",
                "corpus_manifest_sha256 must be a lowercase SHA-256 digest.",
            )
        if not self.baseline_specs:
            raise PublicationBenchmarkError(
                "empty_baselines",
                "Benchmark fitting requires explicit baseline_specs.",
            )
        if self.max_workers < 1:
            raise PublicationBenchmarkError(
                "invalid_worker_count",
                "max_workers must be positive.",
            )


@dataclass(frozen=True, slots=True)
class PublicationBenchmarkResult:
    corpus_manifest_sha256: str
    protocol_sha256: str
    record_count: int
    point_count: int
    observations: tuple[BenchmarkObservationResult, ...]
    predictions: tuple[RecoveryPredictionRecord, ...]
