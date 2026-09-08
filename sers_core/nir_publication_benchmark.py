"""Predict every sealed observation through publication-region fitting."""
from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import replace
from typing import Callable

import numpy as np

from . import pipeline
from .candidate_discovery import discover_peak_candidates
from .config import (
    acquisition_profile_sha256,
    derive_acquisition_profile,
)
from .nir_publication_benchmark_corpus import (
    BenchmarkObservation,
    load_benchmark_corpus,
)
from .nir_publication_benchmark_types import (
    BenchmarkObservationResult,
    PublicationBenchmarkFitRequest,
    PublicationBenchmarkResult,
)
from .nir_publication_conditions import AcquisitionSettings
from .nir_publication_fitting_types import PublicationRegionFitRequest
from .nir_publication_identity import AcquisitionIdentity
from .nir_publication_recovery_types import (
    ComponentId,
    PredictedComponent,
    RecordId,
    RecoveryPredictionRecord,
)
from .pipeline import _prepare_staged_working_records
from .preprocess import ProjectBaselineProvider
from .types import CancelCheck, CandidateSet, SelectedRegion, SpectralRecord


from .nir_publication_benchmark_support import _empty_result, _identity, _prediction, _record


def _fit_observation_impl(
    observation: BenchmarkObservation,
    request: PublicationBenchmarkFitRequest,
    cancel_check: CancelCheck | None,
) -> BenchmarkObservationResult:
    if cancel_check is not None:
        cancel_check()
    record = _record(observation)
    bounds = (
        float(observation.x[0]),
        float(observation.x[-1]),
    )
    profile = derive_acquisition_profile(
        request.config.acquisition_profile,
        region_search=replace(
            request.config.acquisition_profile.region_search,
            search_range_cm1=bounds,
            fallback_region_cm1=bounds,
        ),
    )
    config = replace(
        request.config,
        base_dir=str(request.corpus_root.expanduser().resolve()),
        acquisition_profile=profile,
        acquisition_profile_sha256=acquisition_profile_sha256(profile),
    )
    working = _prepare_staged_working_records(
        [record],
        config,
        profile,
        cancel_check=cancel_check,
    )
    candidates = discover_peak_candidates(
        working,
        profile,
        ProjectBaselineProvider(
            maximum_spacing_ratio=profile.discovery.maximum_spacing_ratio,
        ),
        cancel_check=cancel_check,
    )
    if not candidates.candidates:
        return _empty_result(
            observation,
            candidates,
            "no_candidate",
            candidates.warnings or ("no_candidates_found",),
        )
    region = SelectedRegion(
        region_id=f"benchmark-{observation.identity.record_id}",
        bounds_cm1=bounds,
        candidate_ids=tuple(
            candidate.candidate_id
            for candidate in candidates.candidates
        ),
        selection_origin="automatic",
        rationale="Full fixed observation support.",
    )
    try:
        results = pipeline.fit_publication_region(
            PublicationRegionFitRequest(
                cohort_id=f"benchmark-{observation.identity.record_id}",
                records=(record,),
                identities=(_identity(observation),),
                region=region,
                candidates=candidates,
                config=config,
                baseline_specs=request.baseline_specs,
            ),
            cancel_check=cancel_check,
        )
    except (
        ValueError,
        RuntimeError,
        FloatingPointError,
        np.linalg.LinAlgError,
    ) as exc:
        return _empty_result(
            observation,
            candidates,
            "numerical_failure",
            (f"{type(exc).__name__}:{exc}",),
        )
    result = results[0]
    prediction, reasons = _prediction(result)
    status = (
        "predeclared_numeric_evidence"
        if prediction is not None
        and prediction.components
        and all(
            component.supported_before_truth
            for component in prediction.components
        )
        else "insufficient_numeric_evidence"
    )
    return BenchmarkObservationResult(
        record_id=observation.identity.record_id,
        identity=observation.identity,
        status=status,
        reasons=reasons,
        candidates=candidates,
        region_results=results,
        prediction=prediction,
    )


def _fit_observation(
    observation: BenchmarkObservation,
    request: PublicationBenchmarkFitRequest,
    cancel_check: CancelCheck | None,
) -> BenchmarkObservationResult:
    try:
        return _fit_observation_impl(observation, request, cancel_check)
    except (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError) as exc:
        return _empty_result(observation, None, "numerical_failure", (f"{type(exc).__name__}:{exc}",))


def _fit_all(
    observations: tuple[BenchmarkObservation, ...],
    request: PublicationBenchmarkFitRequest,
    progress_callback: Callable[[str, int, int], None] | None,
    cancel_check: CancelCheck | None,
) -> tuple[BenchmarkObservationResult, ...]:
    if request.max_workers == 1:
        results = []
        for index, observation in enumerate(observations, start=1):
            results.append(_fit_observation(observation, request, cancel_check))
            if progress_callback is not None:
                progress_callback("publication_benchmark_fit", index, len(observations))
        return tuple(results)

    ordered: list[BenchmarkObservationResult | None] = [None] * len(observations)
    with ThreadPoolExecutor(max_workers=request.max_workers) as executor:
        pending: dict[Future[BenchmarkObservationResult], int] = {}
        source = iter(enumerate(observations))
        for _ in range(min(request.max_workers, len(observations))):
            index, observation = next(source)
            pending[
                executor.submit(
                    _fit_observation,
                    observation,
                    request,
                    cancel_check,
                )
            ] = index
        completed = 0
        while pending:
            if cancel_check is not None:
                cancel_check()
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                index = pending.pop(future)
                ordered[index] = future.result()
                completed += 1
                if progress_callback is not None:
                    progress_callback(
                        "publication_benchmark_fit",
                        completed,
                        len(observations),
                    )
                following = next(source, None)
                if following is not None:
                    next_index, next_observation = following
                    pending[
                        executor.submit(
                            _fit_observation,
                            next_observation,
                            request,
                            cancel_check,
                        )
                    ] = next_index
    return tuple(item for item in ordered if item is not None)


def fit_publication_benchmark(
    request: PublicationBenchmarkFitRequest,
    *,
    progress_callback: Callable[[str, int, int], None] | None = None,
    cancel_check: CancelCheck | None = None,
) -> PublicationBenchmarkResult:
    """Predict the complete authenticated corpus without reading truth values."""
    loaded = load_benchmark_corpus(request)
    observations = _fit_all(
        loaded.observations,
        request,
        progress_callback,
        cancel_check,
    )
    return PublicationBenchmarkResult(
        corpus_manifest_sha256=request.corpus_manifest_sha256,
        protocol_sha256=loaded.protocol_sha256,
        record_count=len(observations),
        point_count=loaded.point_count,
        observations=observations,
        predictions=tuple(
            item.prediction
            for item in observations
            if item.prediction is not None
        ),
    )
