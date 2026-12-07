"""Prepare exploratory fits through the existing native staged input path."""
from __future__ import annotations

from dataclasses import asdict
from hashlib import sha256
import json
from typing import TYPE_CHECKING

from .adaptive_peak_search import AdaptivePeakSearchResult, run_adaptive_peak_search
from .config import _thaw_frozen_json, acquisition_profile_sha256, validate_analysis_plan_draft
from .pipeline import (
    _build_staged_region_input,
    _prepare_staged_working_records,
    _validate_input_records,
    _validate_staged_plan_config,
    _validate_staged_record_identity,
)
from .preprocess import ProjectBaselineProvider

if TYPE_CHECKING:
    from .adaptive_peak_search import AdaptivePeakSearchConfig
    from .config import AnalysisConfig
    from .types import AnalysisPlanDraft, SpectralRecord


def search_staged_region(
    records: list[SpectralRecord], config: AnalysisConfig,
    draft: AnalysisPlanDraft, region_id: str, settings: AdaptivePeakSearchConfig,
    *, cancel_check=None, progress_callback=None,
) -> AdaptivePeakSearchResult:
    """Use the same preparation, baseline, native mask and noise as assessment."""
    validate_analysis_plan_draft(draft)
    _validate_input_records(records)
    _validate_staged_record_identity(records, draft)
    _validate_staged_plan_config(draft, config, require_scientific_provenance=True)
    region = next((item for item in draft.selected_regions if item.region_id == region_id), None)
    if region is None:
        raise ValueError("Select a current region before exploratory peak search.")
    working = _prepare_staged_working_records(
        records, config, draft.acquisition_profile, cancel_check=cancel_check,
    )
    provider = ProjectBaselineProvider(
        maximum_spacing_ratio=draft.acquisition_profile.discovery.maximum_spacing_ratio,
    )
    inputs = _build_staged_region_input(
        working, region, draft, provider, cancel_check=cancel_check,
    )
    result = run_adaptive_peak_search(
        inputs, region, draft.acquisition_profile, settings,
        cancel_check=cancel_check, progress_callback=progress_callback,
    ).to_dict()
    result["workflow_input"] = {
        "plan_sha256": draft.content_sha256,
        "profile_sha256": acquisition_profile_sha256(draft.acquisition_profile),
        "preprocessing_provenance": _thaw_frozen_json(draft.preprocessing_provenance),
        "baseline_provenance": _thaw_frozen_json(inputs.baseline_provenance),
        "region_bounds_cm1": list(region.bounds_cm1),
        "admitted_records": [asdict(record.admission_binding) if record.admission_binding else None
                             for record in records],
    }
    result.pop("evidence_sha256")
    encoded = json.dumps(result, sort_keys=True, separators=(",", ":"), allow_nan=False)
    result["evidence_sha256"] = sha256(encoded.encode()).hexdigest()
    return AdaptivePeakSearchResult.from_dict(result)
