from __future__ import annotations

import ast
from dataclasses import fields, replace
import importlib
import importlib.util
import inspect
from pathlib import Path
import subprocess
import sys
from types import ModuleType
from unittest.mock import patch

import nbformat
import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
LOCAL_RUNNER = ROOT / "SERS data analysis local.py"
NIR_NOTEBOOKS = (
    ROOT / "SERS data analysis.ipynb",
    ROOT / "SERS data analysis local.ipynb",
)

# These are historical public/runtime names. The only permitted final occurrence is
# a string literal consumed by the named v1/v2 -> v3 migration reader in scenarios.py.
LEGACY_SCALAR_SYMBOLS = frozenset(
    {
        "PEAK_MODE",
        "peak_mode",
        "resolved_peak_mode",
        "selected_roi",
        "ROIConfig",
        "SinglePeakFitter",
        "DualPeakFitter",
        "pseudo_voigt_double",
        "detect_peak_mode",
        "launch_nir_selector_gui_legacy",
        "run_single_peak_batch",
        "run_dual_peak_batch",
        "run_dual_peak_advanced",
        "main_double_peak",
        "main_with_auto_roi",
        "center1",
        "center2",
    }
)
MIGRATION_LITERAL_ALLOWLIST = {
    "sers_core/scenarios.py": {
        "migrate_legacy_workspace_to_staged_draft": frozenset(
            {
                "peak_mode",
                "ROIConfig",
                "selected_roi",
                "center1",
                "center2",
            }
        )
    }
}
LEGACY_MODULES = (
    "sers_core.compat",
    "sers_core.auto_detect",
    "sers_core.peak_detect",
)
LEGACY_PUBLIC_EXPORTS = (
    "ROIConfig",
    "launch_nir_selector_gui_legacy",
    "run_single_peak_batch",
    "run_dual_peak_batch",
    "run_dual_peak_advanced",
    "main_double_peak",
    "main_with_auto_roi",
)


def _load_local_runner() -> ModuleType:
    spec = importlib.util.spec_from_file_location("atomic_cutover_local_runner", LOCAL_RUNNER)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load local runner from {LOCAL_RUNNER}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _field_names(contract: type[object]) -> set[str]:
    return {item.name for item in fields(contract)}


def _notebook_code(path: Path) -> str:
    notebook = nbformat.read(path, as_version=4)
    return "\n".join(
        cell.source for cell in notebook.cells if cell.cell_type == "code"
    )


def _production_python_files() -> tuple[Path, ...]:
    roots = (ROOT / "sers_core", ROOT / "sers_local_gui")
    files = [LOCAL_RUNNER]
    for source_root in roots:
        files.extend(
            path
            for path in source_root.rglob("*.py")
            if "__pycache__" not in path.parts
        )
    return tuple(sorted(files))


def _symbol_hits(path: Path) -> list[str]:
    relative_path = path.relative_to(ROOT).as_posix()
    allowed_by_function = MIGRATION_LITERAL_ALLOWLIST.get(relative_path, {})
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    hits: list[str] = []

    class Visitor(ast.NodeVisitor):
        function_stack: list[str]

        def __init__(self) -> None:
            self.function_stack = []

        def _record(self, symbol: str, node: ast.AST) -> None:
            hits.append(f"{relative_path}:{node.lineno}:{symbol}")

        def _visit_function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
            self.function_stack.append(node.name)
            self.generic_visit(node)
            self.function_stack.pop()

        def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
            self._visit_function(node)

        def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
            self._visit_function(node)

        def visit_Name(self, node: ast.Name) -> None:
            if node.id in LEGACY_SCALAR_SYMBOLS:
                self._record(node.id, node)
            self.generic_visit(node)

        def visit_Attribute(self, node: ast.Attribute) -> None:
            if node.attr in LEGACY_SCALAR_SYMBOLS:
                self._record(node.attr, node)
            self.generic_visit(node)

        def visit_Constant(self, node: ast.Constant) -> None:
            allowed_literals = allowed_by_function.get(
                self.function_stack[-1] if self.function_stack else "",
                frozenset(),
            )
            if isinstance(node.value, str):
                for symbol in LEGACY_SCALAR_SYMBOLS:
                    if symbol in node.value and symbol not in allowed_literals:
                        self._record(symbol, node)
            self.generic_visit(node)

    Visitor().visit(tree)
    return hits


def test_final_contract_names_are_staged_semantics_without_staged_duplicates() -> None:
    from sers_core import config, run_spec, types

    contracts = (
        (
            config,
            "AnalysisConfig",
            "StagedAnalysisConfig",
            {
                "base_dir",
                "acquisition_profile",
                "acquisition_profile_sha256",
                "profile_source_kind",
                "profile_base_id",
            },
            {"peak_mode", "roi_config", "use_als", "single_peak_use_asymmetry", "dual_peak_use_asymmetry"},
        ),
        (
            run_spec,
            "NIRRunInputs",
            "StagedNIRRunInputs",
            {"source_paths", "profile_id", "acquisition_profile", "profile_source_kind"},
            {"peak_mode", "roi_mode", "default_roi", "single_peak_use_asymmetry"},
        ),
        (
            run_spec,
            "NIRRunSpec",
            "StagedNIRRunSpec",
            {"source_paths", "profile_id", "acquisition_profile", "acquisition_profile_sha256"},
            {"peak_mode", "roi_mode", "default_roi", "single_peak_use_asymmetry"},
        ),
        (
            types,
            "FitResult",
            "StagedFitResult",
            {"filepath", "region_id", "region_bounds_cm1", "model_family", "components"},
            {"mode", "params", "param_names", "roi"},
        ),
        (
            types,
            "AnalysisResult",
            "StagedAnalysisResult",
            {"records", "raw_records", "draft", "plan", "region_results", "diagnostics"},
            {"fit_results", "grouped_results", "selected_roi"},
        ),
    )

    for module, final_name, staged_name, required_fields, removed_fields in contracts:
        final_contract = getattr(module, final_name)
        assert required_fields <= _field_names(final_contract)
        assert not (_field_names(final_contract) & removed_fields)
        assert not hasattr(module, staged_name), (
            f"{module.__name__}.{staged_name} must be promoted to {final_name}; "
            "the atomic cutover leaves no public duplicate."
        )


def test_default_pipeline_is_the_resolved_plan_flow_without_staged_duplicate() -> None:
    from sers_core import pipeline

    assert callable(pipeline.run_analysis_on_records)
    assert "plan" in inspect.signature(pipeline.run_analysis_on_records).parameters
    assert not hasattr(pipeline, "run_staged_analysis_on_records")
    assert not hasattr(pipeline, "find_optimal_roi")


def test_compatible_saved_peak_first_plan_reaches_final_ready_without_rewrite() -> None:
    from sers_core.config import (
        build_analysis_plan_draft,
        built_in_acquisition_profile,
        resolve_analysis_plan,
    )
    from sers_core.scenarios import analysis_plan_from_dict, analysis_plan_to_dict
    from sers_core.types import (
        CandidateSet,
        CenterCovariance,
        CenterCovarianceOrderEntry,
        ComponentRecommendation,
        FinalRegionDecision,
        ModelAssessment,
        ModelChoice,
        MatrixFitProvenance,
        PeakCandidate,
        SelectedRegion,
    )

    profile = built_in_acquisition_profile()
    candidate = PeakCandidate(
        candidate_id="peak-a",
        center_cm1=2220.0,
        prominence=1.0,
        width_cm1=1.0,
        support_record_count=1,
        total_record_count=1,
        support_fraction=1.0,
        observations=(),
    )
    region = SelectedRegion(
        "saved-peak-first-region",
        (2210.0, 2250.0),
        (candidate.candidate_id,),
        "cli_plan",
        "Saved peak-first selection.",
    )
    choices = (
        ModelChoice("pseudo_voigt", 1),
        ModelChoice("asymmetric_pseudo_voigt", 1),
    )
    covariance_order = CenterCovarianceOrderEntry(
        matrix_id="b" * 64,
        spot_id="spot-a",
        voltage_hex="0x0.0p+0",
        record_id="record.asc",
        candidate_id=candidate.candidate_id,
        component_id="component-0",
    )
    covariance = CenterCovariance(
        values=np.array([[1.0]]),
        order=(covariance_order,),
        source="winning_full_native_grid_weighted_jacobian",
        method="dense",
        condition_number=1.0,
    )
    provenance = MatrixFitProvenance(
        matrix_id="b" * 64,
        matrix_input_sha256="c" * 64,
        assessment_input_sha256="a" * 64,
        choice_id="pseudo_voigt_1",
        fit_status="fit_success",
        decision_status="recommended",
        objective_row_ids=(("b" * 64, "spot-a", "0x0.0p+0", "record.asc"),),
        center_covariance=covariance,
        covariance_method="dense",
        covariance_source="winning_full_native_grid_weighted_jacobian",
        used_all_active_native_points=True,
        center_covariance_axis_ids=(covariance_order.identity,),
    )
    assessment = lambda choice, warned: ModelAssessment(
        choice=choice,
        record_count=1,
        n_points=40,
        n_parameters=5,
        neg2_log_likelihood=10.0,
        aic=20.0,
        aicc=21.0 + (1.0 if warned else 0.0),
        bic=22.0,
        covariance_condition=10.0,
        eligible=True,
        rejection_reasons=(),
        warning_codes=("below_minimum_prominence",) if warned else (),
        residuals=(),
        fit_status="fit_success",
        matrix_fit_provenance=(replace(provenance, choice_id=f"{choice.family}_{choice.component_count}"),),
    )
    recommendation = ComponentRecommendation(
        region_id=region.region_id,
        status="recommended",
        recommendation=choices[0],
        assessments=(assessment(choices[0], False), assessment(choices[1], True)),
        rationale="Saved pooled global assessment.",
        assessment_operation="ready",
        assessment_input_sha256="a" * 64,
    )
    plan = resolve_analysis_plan(build_analysis_plan_draft(
        lifecycle="assessed",
        acquisition_profile=profile,
        candidates=CandidateSet(
            search_range_cm1=profile.region_search.search_range_cm1,
            candidates=(candidate,),
            config=profile.discovery,
            record_ids=("record.asc",),
        ),
        selected_regions=(region,),
        recommendations=(recommendation,),
        partial_decisions=(FinalRegionDecision(
            region_id=region.region_id,
            choice=choices[0],
            origin="analyst_accept",
            override_reason=None,
            decided_by="test",
            decided_at=None,
        ),),
        preprocessing_provenance={},
    ))
    payload = analysis_plan_to_dict(plan)
    restored = analysis_plan_from_dict(payload)

    assert restored.final_decisions == plan.final_decisions
    assert analysis_plan_to_dict(restored) == payload


def test_default_cli_parser_and_main_use_staged_lifecycle_without_peak_mode_alias(
    capsys: pytest.CaptureFixture[str],
) -> None:
    runner = _load_local_runner()

    parser = runner.build_parser()
    option_strings = set(parser._option_string_actions)
    assert {
        "--analysis-plan",
        "--write-analysis-plan",
        "--discover-only",
        "--region",
        "--acquisition-profile",
        "--baseline-method",
        "--baseline-challengers",
    } <= option_strings
    assert not hasattr(runner, "build_staged_parser")
    assert not hasattr(runner, "run_staged_from_args")
    assert not hasattr(runner, "staged_main")
    assert "run_from_args" in runner.main.__code__.co_names

    with pytest.raises(SystemExit) as error:
        parser.parse_args(("--peak-mode", "single"))
    assert error.value.code == 2
    assert "unrecognized arguments: --peak-mode single" in capsys.readouterr().err


def test_local_tk_default_is_the_staged_workflow_without_peak_mode_selector() -> None:
    app_source = (ROOT / "sers_local_gui" / "app.py").read_text(encoding="utf-8")
    frames_source = (ROOT / "sers_local_gui" / "frames.py").read_text(encoding="utf-8")
    state_source = (ROOT / "sers_local_gui" / "state.py").read_text(encoding="utf-8")
    combined = "\n".join((app_source, frames_source, state_source))

    # The separate CC comparison navigation still has a peak-return button.
    assert "peak_mode" not in combined.replace("peak_mode_button", "")
    assert combined.count("peak_mode_button") == 3
    assert "Peak mode" not in combined
    assert "StagedTkController" not in combined
    assert "build_staged_workflow_frame" not in combined


def test_modern_explorer_wrappers_delegate_and_exact_legacy_wrapper_is_absent() -> None:
    from sers_core import explorer_redesign, gui

    sentinel = object()
    with patch.object(explorer_redesign, "build_explorer_gui", return_value=sentinel) as build:
        assert gui.launch_nir_explorer_gui("/analysis-root") is sentinel
        assert gui.launch_nir_selector_gui("/analysis-root") is sentinel

    assert build.call_count == 2
    assert build.call_args_list[0].kwargs == {"base_root": "/analysis-root"}
    assert build.call_args_list[1].kwargs == {"base_root": "/analysis-root"}
    assert not hasattr(gui, "launch_nir_selector_gui_legacy")


def test_default_report_and_record_writers_are_v2_without_parallel_v2_exports() -> None:
    from sers_core import recording, reporting

    assert reporting.REPORT_MANIFEST_SCHEMA_VERSION == "sers-report-manifest/v2"
    assert recording.CONTENT_SCHEMA_VERSION == "sers-recording-content/v2"
    assert recording.BUNDLE_SCHEMA_VERSION == "sers-recording-bundle/v2"
    assert recording.RECORD_SCHEMA_VERSION == "sers-analysis-record/v2"
    assert not hasattr(reporting, "all_data_summary_to_png_v2")
    assert not hasattr(reporting, "write_report_manifest_v2")
    assert not hasattr(recording, "publish_completed_export_v2")
    assert not hasattr(recording, "has_recording_bundle_marker_v2")


def test_notebooks_contain_no_scalar_cutover_symbols_or_legacy_wrappers() -> None:
    for notebook_path in NIR_NOTEBOOKS:
        source = _notebook_code(notebook_path)
        present = sorted(
            symbol for symbol in LEGACY_SCALAR_SYMBOLS if symbol in source
        )
        assert not present, f"{notebook_path.name} retains: {', '.join(present)}"


def test_production_has_no_legacy_runtime_symbols_outside_migration_literals() -> None:
    hits = [
        hit
        for path in _production_python_files()
        for hit in _symbol_hits(path)
    ]
    assert not hits, "Unexpected legacy production symbols:\n" + "\n".join(hits)


def test_removed_modules_and_root_exports_fail_clearly() -> None:
    import sers_core

    for module_name in LEGACY_MODULES:
        assert importlib.util.find_spec(module_name) is None
        with pytest.raises(ModuleNotFoundError, match=module_name):
            importlib.import_module(module_name)

    for export_name in LEGACY_PUBLIC_EXPORTS:
        assert export_name not in sers_core.__all__
        with pytest.raises(AttributeError, match=export_name):
            getattr(sers_core, export_name)


def test_uvvis_run_spec_remains_available_without_nir_staged_dependencies() -> None:
    from sers_core.run_spec import UVVisRunInputs, UVVisRunSpec, build_run_spec

    result = build_run_spec(
        "uvvis",
        UVVisRunInputs(("sample.csv",), (300.0, 900.0), False, "core"),
    )
    assert isinstance(result, UVVisRunSpec)
    assert result.modality == "uvvis"
    assert result.source_paths == ("sample.csv",)


def test_final_import_smoke_uses_all_default_surfaces() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sers_core; import sers_core.gui; import sers_core.pipeline; "
            "import sers_core.reporting; import sers_core.recording; import sers_local_gui",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_final_analysis_config_validation_never_exposes_removed_staged_name() -> None:
    from sers_core.config import AnalysisConfig, built_in_acquisition_profile

    profile = built_in_acquisition_profile()
    with pytest.raises(ValueError) as error:
        AnalysisConfig(
            base_dir="/analysis",
            acquisition_profile=profile,
            acquisition_profile_sha256="0" * 64,
            profile_source_kind="built_in",
            profile_base_id="nir-cn-v1",
        )

    assert "AnalysisConfig" in str(error.value)
    assert "StagedAnalysisConfig" not in str(error.value)
