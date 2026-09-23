from __future__ import annotations

import math
from dataclasses import replace

import pytest

from sers_core.config import replace_migration_baseline
from sers_core.scenarios import (
    analysis_plan_from_dict,
    migrate_legacy_workspace_to_staged_draft,
    workspace_state_from_dict,
    workspace_state_to_dict,
    workspace_state_to_dict,
)
from sers_core.scenarios import ExplorerWorkspaceState
from sers_core.types import BaselineChallengeSpec, BaselineSpec, freeze_json_mapping


def legacy_workspace(
    *,
    schema_version: int = 2,
    background_method: str = "arpls",
    use_als: bool = False,
    peak_mode: str = "single",
    **overrides: object,
) -> dict[str, object]:
    payload: dict[str, object] = {
        "schema_version": schema_version,
        "kind": "explorer_workspace",
        "name": "legacy fixture",
        "background_method": background_method,
        "use_als": use_als,
        "arpls_lambda": 123456.0,
        "arpls_ratio": 0.00002,
        "arpls_niter": 37,
        "als_lambda": 765432.0,
        "als_p": 0.02,
        "als_niter": 11,
        "background_context_pad_cm1": 12.5,
        "normalization": "background_match",
        "despike_enabled": True,
        "despike_threshold": 7.5,
        "despike_max_passes": 2,
        "despike_max_width_cm1": 0.75,
        "speed_profile": "accurate",
        "peak_mode": peak_mode,
        "roi_mode": "fixed",
        "roi_start": 2210.0,
        "roi_end": 2250.0,
        "search_start": 2200.0,
        "search_end": 2280.0,
        "roi_width": 40.0,
        "roi_step": 5.0,
        "roi_optimization_iterations": 2,
        "minimum_points_for_score": 3,
        "fit_maxfev": 6000,
        "fit_attempts": 6,
        "refinement_iterations": 3,
        "center_max_deviation": 5.0,
        "random_seed": 0,
        "io_workers": 2,
        "single_peak_use_asymmetry": True,
        "dual_peak_use_asymmetry": False,
        "plot_scope": "core",
        "group_kinds": ["folder", "letter", "all"],
        "verbose": True,
        "max_plots": 12,
    }
    payload.update(overrides)
    return payload


def thaw(value):
    if isinstance(value, tuple):
        if all(isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], str) for item in value):
            return {key: thaw(nested) for key, nested in value}
        return [thaw(item) for item in value]
    return value


def frozen_map(value) -> dict[str, object]:
    return thaw(value)


@pytest.mark.parametrize(
    ("method", "use_als", "expected_method", "expected_provider", "expected_parameters", "lifecycle"),
    [
        (
            "arpls",
            False,
            "arpls",
            "pybaselines",
            {"lam": 123456.0, "tol": 0.00002, "max_iter": 37, "diff_order": 2},
            "needs_discovery",
        ),
        (
            "endpoint",
            False,
            "endpoint",
            "project_endpoint",
            {},
            "needs_discovery",
        ),
        (
            "als",
            False,
            "asls",
            "pybaselines",
            {"lam": 765432.0, "p": 0.02, "max_iter": 11, "tol": 0.0, "diff_order": 2},
            "needs_baseline_review",
        ),
        (
            "auto",
            True,
            "asls",
            "pybaselines",
            {"lam": 765432.0, "p": 0.02, "max_iter": 11, "tol": 0.0, "diff_order": 2},
            "needs_baseline_review",
        ),
        ("auto", False, "endpoint", "project_endpoint", {}, "needs_discovery"),
    ],
)
def test_legacy_baseline_migration_table_is_exact_and_non_executable(
    method: str,
    use_als: bool,
    expected_method: str,
    expected_provider: str,
    expected_parameters: dict[str, object],
    lifecycle: str,
) -> None:
    draft = migrate_legacy_workspace_to_staged_draft(
        legacy_workspace(background_method=method, use_als=use_als)
    )
    baseline = draft.acquisition_profile.discovery.baseline

    assert draft.lifecycle == lifecycle
    assert baseline.method == expected_method
    assert baseline.provider == expected_provider
    assert frozen_map(baseline.parameters) == expected_parameters
    assert baseline.context_pad_cm1 == 12.5
    assert draft.acquisition_profile.discovery.challengers.enabled is False
    assert draft.acquisition_profile.discovery.challengers.methods == ()
    provenance = frozen_map(draft.preprocessing_provenance)
    assert provenance["speed_profile"] == "accurate"
    assert provenance["normalization"] == "background_match"
    assert provenance["despike"] == {
        "algorithm": "guarded_modified_z_aggregate_edges/v2",
        "enabled": True,
        "threshold": 7.5,
        "max_passes": 2,
        "max_width_cm1": 0.75,
    }


def test_migrated_inactive_baseline_fields_are_provenance_only() -> None:
    draft = migrate_legacy_workspace_to_staged_draft(legacy_workspace(background_method="endpoint"))
    provenance = frozen_map(draft.preprocessing_provenance)

    assert draft.acquisition_profile.discovery.baseline.parameters == ()
    assert provenance["legacy_source_config"]["arpls_lambda"] == 123456.0
    assert provenance["legacy_source_config"]["als_lambda"] == 765432.0


@pytest.mark.parametrize("enabled,fraction", [(True, 0.02), (False, 0.1)])
def test_migration_emits_current_full_range_preprocessing_contract(enabled, fraction) -> None:
    from sers_core.preprocess import full_range_preprocessing_provenance
    from sers_core.config import AnalysisConfig, acquisition_profile_sha256

    draft = migrate_legacy_workspace_to_staged_draft(legacy_workspace(
        endpoint_leveling_enabled=enabled, endpoint_leveling_fraction=fraction,
    ))
    config = AnalysisConfig(
        base_dir=".", acquisition_profile=draft.acquisition_profile,
        acquisition_profile_sha256=acquisition_profile_sha256(draft.acquisition_profile),
        profile_source_kind="workspace", profile_base_id="nir-cn-v1",
        spectrum_normalization="background_match", despike_enabled=True,
        despike_threshold=7.5, despike_max_passes=2, despike_max_width_cm1=0.75,
        endpoint_leveling_enabled=enabled, endpoint_leveling_fraction=fraction,
    )
    actual = frozen_map(draft.preprocessing_provenance)
    for key, expected in full_range_preprocessing_provenance(config).items():
        assert actual[key] == expected


@pytest.mark.parametrize(
    ("peak_mode", "expected_choice"),
    [("single", 1), ("dual", 2), ("auto", None)],
)
def test_legacy_mode_is_retained_only_as_non_executable_migration_intent(
    peak_mode: str,
    expected_choice: int | None,
) -> None:
    draft = migrate_legacy_workspace_to_staged_draft(legacy_workspace(peak_mode=peak_mode))
    provenance = frozen_map(draft.preprocessing_provenance)

    assert draft.lifecycle == "needs_discovery"
    assert provenance["legacy_requested_choice"] == (
        None if expected_choice is None else {"component_count": expected_choice}
    )
    assert draft.selected_regions == ()
    assert draft.recommendations == ()
    assert draft.partial_decisions == ()


def test_legacy_poly_and_invalid_states_have_deterministic_errors() -> None:
    with pytest.raises(ValueError, match="legacy_poly_requires_review"):
        migrate_legacy_workspace_to_staged_draft(legacy_workspace(background_method="poly"))
    with pytest.raises(ValueError, match="legacy_background_method"):
        migrate_legacy_workspace_to_staged_draft(legacy_workspace(background_method="unknown"))
    with pytest.raises(ValueError, match="arpls_lambda"):
        migrate_legacy_workspace_to_staged_draft(
            legacy_workspace(background_method="arpls", arpls_lambda=math.inf)
        )
    with pytest.raises(ValueError, match="normalization"):
        migrate_legacy_workspace_to_staged_draft(legacy_workspace(normalization="mystery"))
    with pytest.raises(ValueError, match="despike_max_passes"):
        migrate_legacy_workspace_to_staged_draft(legacy_workspace(despike_max_passes=0))


def test_workspace_v1_normalizes_then_uses_the_same_migration_table() -> None:
    draft = migrate_legacy_workspace_to_staged_draft(
        legacy_workspace(schema_version=1, background_method="auto", use_als=False)
    )
    provenance = frozen_map(draft.preprocessing_provenance)

    assert draft.lifecycle == "needs_discovery"
    assert draft.acquisition_profile.discovery.baseline.method == "endpoint"
    assert provenance["legacy_workspace_schema"] == 1
    assert draft.acquisition_profile.profile_id.startswith("nir-cn-v1@")


def test_migrated_asls_requires_explicit_review_then_invalidates_evidence() -> None:
    migrated = migrate_legacy_workspace_to_staged_draft(
        legacy_workspace(background_method="als", peak_mode="dual")
    )
    arpls = BaselineSpec(
        method="arpls",
        parameters=freeze_json_mapping({"lam": 100000.0, "tol": 0.000001, "max_iter": 50, "diff_order": 2}),
        context_pad_cm1=migrated.acquisition_profile.discovery.baseline.context_pad_cm1,
        provider="pybaselines",
        provider_version="1.2.1",
        irregular_grid_policy="uniform_baseline_interpolation",
    )
    challengers = BaselineChallengeSpec(
        enabled=True,
        methods=("snip",),
        center_drift_cm1=1.0,
        width_relative_drift=0.25,
        count_mismatch_is_sensitive=True,
    )
    reviewed = replace_migration_baseline(migrated, arpls, challengers=challengers)

    assert migrated.lifecycle == "needs_baseline_review"
    assert reviewed.lifecycle == "needs_discovery"
    assert reviewed.acquisition_profile.discovery.baseline.method == "arpls"
    assert reviewed.acquisition_profile.discovery.challengers.methods == ("snip",)
    assert reviewed.candidates is None
    assert reviewed.selected_regions == ()
    assert reviewed.recommendations == ()
    assert reviewed.partial_decisions == ()
    assert reviewed.acquisition_profile.profile_id != migrated.acquisition_profile.profile_id
    assert reviewed.content_sha256 != migrated.content_sha256

    endpoint = replace(
        arpls,
        method="endpoint",
        parameters=(),
        provider="project_endpoint",
        provider_version="project-endpoint/v1",
    )
    endpoint_review = replace_migration_baseline(migrated, endpoint)
    assert endpoint_review.acquisition_profile.discovery.baseline.method == "endpoint"
    assert endpoint_review.acquisition_profile.discovery.challengers.enabled is False


def test_staged_workspace_v3_contains_only_staged_plan_state_and_validates_profile_snapshot() -> None:
    draft = migrate_legacy_workspace_to_staged_draft(legacy_workspace())
    payload = workspace_state_to_dict(ExplorerWorkspaceState(name="migrated"), draft)

    assert payload["schema_version"] == 3
    assert payload["analysis_plan"]["content_sha256"] == draft.content_sha256
    assert not {"peak_mode", "selected_roi", "roi_start", "roi_end"}.intersection(payload)

    missing_plan = dict(payload["analysis_plan"])
    missing_plan.pop("acquisition_profile")
    with pytest.raises(ValueError, match="acquisition_profile"):
        analysis_plan_from_dict(missing_plan)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("fit_maxfev", 0),
        ("fit_attempts", 0),
        ("refinement_iterations", 0),
        ("center_max_deviation", math.nan),
        ("random_seed", "not-an-integer"),
        ("io_workers", 0),
        ("plot_scope", "invalid"),
        ("group_kinds", ["folder", "unexpected"]),
        ("verbose", "true"),
        ("max_plots", 0),
        ("single_peak_use_asymmetry", 1),
        ("dual_peak_use_asymmetry", None),
    ],
)
def test_legacy_migration_rejects_invalid_retained_execution_configuration(
    field: str,
    value: object,
) -> None:
    with pytest.raises(ValueError, match=field):
        migrate_legacy_workspace_to_staged_draft(legacy_workspace(**{field: value}))


def test_workspace_round_trips_v2_warning_choices_without_auto_aicc() -> None:
    from sers_core.config import build_analysis_plan_draft
    from sers_core.explorer_redesign import build_staged_decision_cards
    from sers_core.types import SelectedRegion
    from tests.test_explorer_staged import _candidate_set, _profile, _recommendation

    profile = _profile()
    candidates = _candidate_set(profile)
    recommendation = _recommendation("region-1")
    review = replace(
        recommendation, status="review_required_no_finite_aicc", recommendation=None,
        assessments=tuple(replace(item, aicc=None, warning_codes=("aicc_undefined",))
                          for item in recommendation.assessments),
    )
    plan = build_analysis_plan_draft(
        lifecycle="assessed", acquisition_profile=profile, candidates=candidates,
        selected_regions=(SelectedRegion("region-1", (2220.0, 2225.0),
                                         ("candidate-a",), "automatic", "review"),),
        recommendations=(review,),
    )
    payload = workspace_state_to_dict(ExplorerWorkspaceState(name="review"), plan)
    restored = analysis_plan_from_dict(payload["analysis_plan"])
    card, = build_staged_decision_cards(restored)
    assert restored.schema_version == 2
    assert card.status == "review_required_no_finite_aicc"
    assert card.recommendation is None
    assert len(card.choices) == len(review.assessments)
    assert card.warning_codes == (("aicc_undefined",), ("aicc_undefined",))


def test_staged_workspace_v3_round_trips_a_valid_plan_and_rejects_missing_profile() -> None:
    from sers_core.scenarios import load_workspace_state

    plan = migrate_legacy_workspace_to_staged_draft(legacy_workspace())
    payload = workspace_state_to_dict(
        ExplorerWorkspaceState(name="staged restore"),
        plan,
    )
    restored = load_workspace_state(payload)
    assert restored.workspace_state.name == "staged restore"
    assert restored.analysis_plan == plan

    missing_profile = dict(payload)
    missing_plan = dict(payload["analysis_plan"])
    missing_plan.pop("acquisition_profile")
    missing_profile["analysis_plan"] = missing_plan
    with pytest.raises(ValueError, match="missing_acquisition_profile"):
        load_workspace_state(missing_profile)


def test_migration_preserves_nondefault_fitting_provenance_for_replay() -> None:
    draft = migrate_legacy_workspace_to_staged_draft(
        legacy_workspace(
            fit_maxfev=4321,
            fit_attempts=5,
            refinement_iterations=4,
            random_seed=17,
        )
    )
    provenance = frozen_map(draft.preprocessing_provenance)

    assert provenance["fitting"] == {
        "assessment_fit_attempts": 2,
        "assessment_fit_maxfev": 1200,
        "assessment_fit_tolerance": 1e-8,
        "fit_attempts": 5,
        "fit_maxfev": 4321,
        "random_seed": 17,
        "likelihood": "estimated_noise_gaussian",
    }


def test_widget_global_result_replaces_old_outputs_without_leaking_figures(tmp_path) -> None:
    import ipywidgets as widgets

    from sers_core.explorer_redesign import build_explorer_gui

    def descendants(widget):
        yield widget
        for child in getattr(widget, "children", ()):
            yield from descendants(child)

    app = build_explorer_gui(str(tmp_path))
    previous_image_ids = set()
    try:
        for selected_peak_count in (1, 2):
            app.load_manual_qa_scenario(
                f"replacement-{selected_peak_count}",
                {
                    "fixture": "happy",
                    "selected_peak_count": selected_peak_count,
                    "voltage_count": 4,
                },
                tmp_path,
            )
            for description in (
                "3  Build matrices & assess globally",
                "4  Save decision",
                "5  Run final analysis",
            ):
                next(
                    item
                    for item in descendants(app)
                    if isinstance(item, widgets.Button)
                    and item.description == description
                ).click()
            app.manual_qa_wait_idle()
            assert sum(app.manual_qa_owned_resources().values()) == 0
            snapshot = app.manual_qa_snapshot()
            assert snapshot["final_status"] == "complete"
            images = tuple(
                item for item in descendants(app)
                if isinstance(item, widgets.Image) and bytes(item.value)
            )
            assert len(images) == len(snapshot["figure_keys"]) > 0
            current_image_ids = {image.model_id for image in images}
            assert current_image_ids.isdisjoint(previous_image_ids)
            previous_image_ids = current_image_ids

        snapshot = app.manual_qa_snapshot()
        assert snapshot["selected_peak_count"] == 2
        assert len(snapshot["figure_keys"]) == len(set(snapshot["figure_keys"]))
    finally:
        app.close()
