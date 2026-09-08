"""Full-archive candidate fitting through the verified region pipeline."""
from __future__ import annotations

from dataclasses import replace
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

import numpy as np

from . import pipeline
from .nir_publication_archive_cohorts import prepare_archive_cohorts
from .nir_publication_archive_evidence import read_archive_evidence
from .nir_publication_archive_types import PublicationArchiveFitRequest
from .nir_publication_fitting_types import PublicationRegionFitRequest
from .nir_publication_result import (
    PublicationQuantificationResult,
    PublicationRecordFailure,
    PublicationRecordRegionResult,
)
from .types import CancelCheck



def fit_publication_archive(
    request: PublicationArchiveFitRequest,
    *,
    progress_callback: Callable[[str, int, int], None] | None = None,
    cancel_check: CancelCheck | None = None,
) -> PublicationQuantificationResult:
    """Fit every replay-verified frozen candidate without scoring publication."""
    evidence = read_archive_evidence(request, cancel_check=cancel_check)
    prepared = prepare_archive_cohorts(
        request.source_root.expanduser().resolve(),
        evidence,
        cancel_check=cancel_check,
    )
    records: list[PublicationRecordRegionResult] = []
    failures = list(prepared.failures)
    total = len(prepared.requests)

    def fit_one(
        region_request: PublicationRegionFitRequest,
    ) -> tuple[tuple[PublicationRecordRegionResult, ...], tuple[PublicationRecordFailure, ...]]:
        if cancel_check is not None:
            cancel_check()
        try:
            fitted = pipeline.fit_publication_region(
                replace(region_request, baseline_specs=request.baseline_specs),
                cancel_check=cancel_check,
            )
            return fitted, ()
        except (
            ValueError,
            RuntimeError,
            FloatingPointError,
            np.linalg.LinAlgError,
        ) as exc:
            reason = (
                f"publication_region_failed:{region_request.region.region_id}:"
                f"{type(exc).__name__}:{exc}"
            )
            failed = tuple(
                PublicationRecordFailure(
                    record_id=identity.archive_relative_path,
                    archive_relative_path=identity.archive_relative_path,
                    diagnostic_state="numerical_failure",
                    reasons=(reason,),
                )
                for identity in region_request.identities
            )
            return (), failed

    with ThreadPoolExecutor(max_workers=request.max_workers) as executor:
        for index, (fitted, failed) in enumerate(executor.map(fit_one, prepared.requests), start=1):
            records.extend(fitted)
            failures.extend(failed)
            if progress_callback is not None:
                progress_callback("publication_archive_fit", index, total)

    return PublicationQuantificationResult(
        diagnostic_sha256=evidence.diagnostic_sha256,
        protocol_sha256=evidence.protocol.protocol_sha256,
        corpus_manifest_sha256=request.corpus_manifest_sha256,
        source_tree_sha256=evidence.source_tree_sha256,
        records=tuple(records),
        failures=tuple(failures),
    )
