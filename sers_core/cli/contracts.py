"""Shared CLI outcomes, defaults and input errors."""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parents[2]
UVVIS_FILE_EXTENSIONS = (".asc", ".csv", ".tsv", ".txt")


@dataclass(frozen=True, slots=True)
class NIRSpeedProfile:
    fit_attempts: int
    refinement_iterations: int
    optimization_iterations: int
    baseline_method: str
    arpls_max_iter: int


NIR_SPEED_PROFILES: Mapping[str, NIRSpeedProfile] = MappingProxyType(
    {
        "accurate": NIRSpeedProfile(6, 3, 2, "iarpls", 50),
        "balanced": NIRSpeedProfile(4, 2, 1, "iarpls", 30),
        "fast": NIRSpeedProfile(2, 1, 1, "endpoint", 15),
    }
)


class CLIUsageError(ValueError):
    """Invalid CLI/profile/plan input (exit status 2)."""


class MissingProviderError(RuntimeError):
    """A selected baseline provider is unavailable (exit status 5)."""


@dataclass(frozen=True, slots=True)
class CLIOutcome:
    exit_code: int
    result: Any
    config: Any
    run_spec: Any | None
    analysis_plan: Any | None


@dataclass(slots=True)
class UVVisRunConfig:
    """UV/Vis CLI config; normalize affects plots only and summaries remain raw."""

    source_paths: list[str]
    wavelength_range: tuple[float, float]
    normalize: bool = False
    plot_scope: str = "dashboard"
    analysis_type: str = "uvvis"


@dataclass(slots=True)
class UVVisRunResult:
    records: list[Any]
    summaries: list[Any]
    diagnostics: dict[str, Any]


def ensure_project_on_path() -> None:
    if not (PROJECT_DIR / "sers_core").is_dir():
        raise FileNotFoundError(
            f"Could not find sers_core next to this script: {PROJECT_DIR}"
        )
    project_dir_text = str(PROJECT_DIR)
    if project_dir_text not in sys.path:
        sys.path.insert(0, project_dir_text)


def json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return [json_safe(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        return value.item()
    return value
