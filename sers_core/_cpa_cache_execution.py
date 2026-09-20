"""Exact effective execution specifications for CPA numerical cache units."""
from __future__ import annotations

from dataclasses import asdict, fields
from typing import Final, Literal, assert_never

from ._cpa_evidence_schema import (
    _EXECUTION_SCHEMA,
    _fail,
    _frozen_map,
    _plain_frozen,
)
from .config import AnalysisConfig, validate_resolved_analysis_plan
from .cpa_band import CPA_BAND_MODELS, CPABandSettings
from .cpa_batch_evidence import CPAExecutionSpec
from .pipeline import _validate_staged_plan_config
from .scenarios import analysis_plan_from_dict, analysis_plan_to_dict
from .types import (
    AnalysisPlanDraft,
    FrozenJsonMap,
    ResolvedAnalysisPlan,
    canonical_json_bytes,
    canonical_sha256,
    freeze_json_mapping,
)


_REVISION_SCHEMA: Final = "sers-cpa-numerical-revision/v1"
_REVISION_FIELDS: Final = frozenset({
    "schema_version",
    "band",
    "sources",
    "codec",
    "python",
    "dependencies",
    "optional_backends",
    "thread_environment",
})
_CC_FIELDS: Final = frozenset({
    "bounds_cm1",
    "maximum_fwhm_cm1",
    "starts",
    "asymmetric_starts",
    "max_nfev",
    "random_seed",
    "check_sensitivity",
    "center_drift_limit_cm1",
    "max_optimization_rounds",
})
_CN_INCLUDED_FIELDS: Final = frozenset({
    "acquisition_profile",
    "acquisition_profile_sha256",
    "profile_source_kind",
    "profile_base_id",
    "fit_maxfev",
    "assessment_fit_maxfev",
    "assessment_fit_attempts",
    "assessment_fit_tolerance",
    "fit_attempts",
    "refinement_iterations",
    "center_max_deviation",
    "spectrum_normalization",
    "endpoint_leveling_enabled",
    "endpoint_leveling_fraction",
    "despike_enabled",
    "despike_threshold",
    "despike_max_passes",
    "despike_max_width_cm1",
    "group_kinds",
    "random_seed",
})
_CN_EXCLUDED_FIELDS: Final = frozenset({
    "base_dir",
    "plot_scope",
    "verbose",
    "max_plots",
    "io_workers",
})


def _validated_revision(
    numerical_revision: FrozenJsonMap,
    band: Literal["CC", "CN"],
) -> FrozenJsonMap:
    revision = _frozen_map(numerical_revision, "numerical_revision")
    plain = _plain_frozen(revision)
    if set(plain) != _REVISION_FIELDS:
        _fail("numerical_revision", "must use the exact closed revision fields")
    if plain["schema_version"] != _REVISION_SCHEMA:
        _fail("numerical_revision.schema_version", f"must be {_REVISION_SCHEMA}")
    if plain["band"] != band:
        _fail("numerical_revision.band", f"must match execution band {band}")
    return revision


def _execution_spec(
    band: Literal["CC", "CN"],
    effective_settings: FrozenJsonMap,
    numerical_revision: FrozenJsonMap,
) -> CPAExecutionSpec:
    revision_sha256 = canonical_sha256(numerical_revision)
    execution_sha256 = canonical_sha256({
        "schema_version": _EXECUTION_SCHEMA,
        "band": band,
        "effective_settings": effective_settings,
        "numerical_revision_sha256": revision_sha256,
    })
    return CPAExecutionSpec(
        band,
        effective_settings,
        numerical_revision,
        revision_sha256,
        execution_sha256,
    )


def cc_execution_spec(
    settings: CPABandSettings,
    *,
    numerical_revision: FrozenJsonMap,
) -> CPAExecutionSpec:
    """Bind the complete native CC fitting policy to its numerical revision."""
    if frozenset(item.name for item in fields(CPABandSettings)) != _CC_FIELDS:
        _fail("CPABandSettings", "contains a newly unclassified field")
    revision = _validated_revision(numerical_revision, "CC")
    effective = freeze_json_mapping({
        "schema_version": "sers-cpa-effective-cc/v1",
        "cc_settings": asdict(settings),
        "models": [asdict(model) for model in CPA_BAND_MODELS],
        "input_policy": {
            "native": True,
            "normalization": "none",
            "despike": False,
            "endpoint_leveling": False,
            "background": "joint_centered_polynomial",
        },
    })
    return _execution_spec("CC", effective, revision)


def cn_execution_spec(
    config: AnalysisConfig,
    resolved_plan: ResolvedAnalysisPlan,
    *,
    numerical_revision: FrozenJsonMap,
) -> CPAExecutionSpec:
    """Bind the current resolved CN invocation without loading or fitting spectra."""
    config_fields = frozenset(item.name for item in fields(AnalysisConfig))
    if config_fields != _CN_INCLUDED_FIELDS | _CN_EXCLUDED_FIELDS:
        _fail("AnalysisConfig", "contains a newly unclassified field")
    validate_resolved_analysis_plan(resolved_plan)
    if len(resolved_plan.selected_regions) != 1:
        _fail("resolved_plan.selected_regions", "must contain exactly one CN region")
    plan_payload = analysis_plan_to_dict(resolved_plan)
    restored = analysis_plan_from_dict(plan_payload)
    match restored:
        case ResolvedAnalysisPlan():
            restored_payload = analysis_plan_to_dict(restored)
        case AnalysisPlanDraft():
            _fail("resolved_plan", "decoder roundtrip returned a draft plan")
        case unreachable:
            assert_never(unreachable)
    if canonical_json_bytes(restored_payload) != canonical_json_bytes(plan_payload):
        _fail("resolved_plan", "is not current under the resumable plan decoder")
    _validate_staged_plan_config(
        resolved_plan,
        config,
        require_scientific_provenance=True,
    )
    revision = _validated_revision(numerical_revision, "CN")
    projected_config = asdict(config)
    for field_name in _CN_EXCLUDED_FIELDS:
        projected_config.pop(field_name)
    effective = freeze_json_mapping({
        "schema_version": "sers-cpa-effective-cn/v1",
        "analysis_config": projected_config,
        "resolved_plan": plan_payload,
        "staged_plan_sha256": resolved_plan.content_sha256,
        "input_policy": {
            "native": True,
            "execution": "resolved_staged_analysis_plan",
            "assessment_only": False,
        },
    })
    return _execution_spec("CN", effective, revision)
