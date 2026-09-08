from __future__ import annotations

from importlib import import_module
from typing import Any

from .config import AnalysisConfig
from .io import load_spectral_data, parse_voltage
from .types import (
    AcquisitionProfile,
    AnalysisPlanDraft,
    AnalysisResult,
    FitResult,
    PeakComponentFit,
    RegionAnalysisResult,
    ResolvedAnalysisPlan,
    SpectralRecord,
)

_LAZY_EXPORTS = {
    "GUI_VERSION": ("gui", "GUI_VERSION"),
    "count_asc_files": ("gui", "count_asc_files"),
    "find_metal_directories": ("gui", "find_metal_directories"),
    "launch_nir_explorer_gui": ("gui", "launch_nir_explorer_gui"),
    "launch_nir_selector_gui": ("gui", "launch_nir_selector_gui"),
    "list_available_dates": ("gui", "list_available_dates"),
    "test_simple_gui": ("gui", "test_simple_gui"),
    "run_analysis": ("pipeline", "run_analysis"),
    "run_analysis_on_records": ("pipeline", "run_analysis_on_records"),
    "run_core_plots": ("pipeline", "run_core_plots"),
    "run_dashboard_plots": ("pipeline", "run_dashboard_plots"),
    "run_extended_plots": ("pipeline", "run_extended_plots"),
    "all_data_summary_to_png": ("reporting", "all_data_summary_to_png"),
    "UVVisRecord": ("uvvis", "UVVisRecord"),
    "UVVisSummary": ("uvvis", "UVVisSummary"),
    "load_uvvis_data": ("uvvis", "load_uvvis_data"),
    "load_uvvis_record": ("uvvis", "load_uvvis_record"),
    "plot_uvvis_summary": ("uvvis", "plot_uvvis_summary"),
    "summarize_uvvis_record": ("uvvis", "summarize_uvvis_record"),
    "summarize_uvvis_records": ("uvvis", "summarize_uvvis_records"),
}

__all__ = [
    "AcquisitionProfile",
    "AnalysisConfig",
    "AnalysisPlanDraft",
    "AnalysisResult",
    "FitResult",
    "PeakComponentFit",
    "RegionAnalysisResult",
    "ResolvedAnalysisPlan",
    "SpectralRecord",
    "UVVisRecord",
    "UVVisSummary",
    "GUI_VERSION",
    "all_data_summary_to_png",
    "count_asc_files",
    "find_metal_directories",
    "launch_nir_explorer_gui",
    "launch_nir_selector_gui",
    "list_available_dates",
    "load_spectral_data",
    "load_uvvis_data",
    "load_uvvis_record",
    "parse_voltage",
    "plot_uvvis_summary",
    "run_analysis",
    "run_analysis_on_records",
    "run_core_plots",
    "run_dashboard_plots",
    "run_extended_plots",
    "summarize_uvvis_record",
    "summarize_uvvis_records",
    "test_simple_gui",
]


def __getattr__(name: str) -> Any:
    if name not in _LAZY_EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attribute_name = _LAZY_EXPORTS[name]
    module = import_module(f"{__name__}.{module_name}")
    value = getattr(module, attribute_name)
    globals()[name] = value
    return value
