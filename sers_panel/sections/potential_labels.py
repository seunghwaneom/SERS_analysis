"""Stable table keys, localized titles and defaults for the potential section."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from sers_core.ui_text import tr

from ..folder_preferences import default_folder

CANDIDATE_COLUMNS = ["candidate_id", "center_cm1", "width_cm1", "bounds",
                     "support", "total", "flags"]
SOURCE_COLUMNS = ["record", "voltage", "calibration", "conflicts", "unverified",
                  "raw_file_sha256"]
MODEL_COLUMNS = ["group_id", "model_id", "status", "fit_records",
                 "covariance_available", "flags", "wrss", "penalty", "objective",
                 "logdet", "neg2_log_likelihood", "aicc", "bic", "n_points",
                 "n_parameters", "information_criterion_scope", "record_ids",
                 "declared_window_cm1", "profile_id", "background",
                 "background_method",
                 "noise_model", "noise_rho", "noise_sigma", "noise_status",
                 "noise_converged", "declared_noise_max_iterations",
                 "optimizer_status", "optimizer_converged",
                 "optimizer_starts_requested",
                 "optimizer_starts_evaluated", "optimizer_final_noise_starts",
                 "optimizer_continuations", "optimizer_total_nfev",
                 "declared_max_nfev"]


# Stable summary-table keys. Display titles follow the interface language
# through ``summary_column_titles``; the keys never change with it.
SUMMARY_COLUMNS = ["Region", "Component", "File", "SPOT", "Potential (V)",
                   "Center (cm⁻¹)", "Height", "Area", "FWHM (cm⁻¹)",
                   "Reduced χ²", "Warnings", "Uncertainty"]
# Keys of ``ux.applied_settings_rows``; only their titles are translated.
APPLIED_COLUMNS = ["항목", "값"]


def summary_column_titles() -> dict[str, str]:
    return {
        "Region": tr("Region", "영역"),
        "Component": tr("Component", "성분"),
        "File": tr("File", "파일"),
        "SPOT": "SPOT",
        "Potential (V)": tr("Potential (V)", "전위 (V)"),
        "Center (cm⁻¹)": tr("Center (cm⁻¹)", "중심 (cm⁻¹)"),
        "Height": tr("Height", "높이"),
        "Area": tr("Area", "면적"),
        "FWHM (cm⁻¹)": "FWHM (cm⁻¹)",
        "Reduced χ²": tr("Reduced χ²", "축소 χ²"),
        "Warnings": tr("Warnings", "경고"),
        "Uncertainty": tr("Uncertainty", "불확도"),
    }


def applied_column_titles() -> dict[str, str]:
    return {"항목": tr("Setting", "항목"), "값": tr("Value", "값")}


def source_column_titles() -> dict[str, str]:
    return {
        "record": tr("Record", "기록"),
        "voltage": tr("Voltage", "전위"),
        "calibration": tr("Calibration", "보정"),
        "conflicts": tr("Conflicts", "충돌"),
        "unverified": tr("Unverified", "미검증"),
        "raw_file_sha256": tr("Raw file SHA-256", "원본 파일 SHA-256"),
    }


def candidate_column_titles() -> dict[str, str]:
    return {
        "candidate_id": tr("Candidate ID", "후보 ID"),
        "center_cm1": tr("Center (cm⁻¹)", "중심 (cm⁻¹)"),
        "width_cm1": tr("Width (cm⁻¹)", "선폭 (cm⁻¹)"),
        "bounds": tr("Bounds", "범위"),
        "support": tr("Support", "지지"),
        "total": tr("Total", "전체"),
        "flags": tr("Flags", "플래그"),
    }


def model_column_titles() -> dict[str, str]:
    return {
        "group_id": tr("Group ID", "그룹 ID"),
        "model_id": tr("Model ID", "모형 ID"),
        "status": tr("Status", "상태"),
        "fit_records": tr("Fit records", "피팅 기록"),
        "covariance_available": tr("Covariance", "공분산"),
        "flags": tr("Flags", "플래그"),
    }


def _region_placeholder() -> str:
    return tr("Choose · region", "선택 · 영역")


def _component_placeholder() -> str:
    return tr("Choose · component", "선택 · 성분")


def _not_selected() -> str:
    return tr("Not selected", "선택 안 함")


def default_source() -> str:
    return default_folder()


def default_export_dir() -> str:
    return str(Path(default_folder()) / "output" / "potential-response")


def _frame(rows: Any, columns: list[str]) -> pd.DataFrame:
    return pd.DataFrame([dict(row) for row in rows], columns=columns)
