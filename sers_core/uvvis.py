from __future__ import annotations

from concurrent.futures import CancelledError
import csv
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from .types import CancelCheck


UVVIS_EXTENSIONS = (".asc", ".csv", ".tsv", ".txt")


@dataclass(slots=True)
class UVVisRecord:
    filepath: str
    wavelengths: np.ndarray
    absorbance: np.ndarray
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class UVVisSummary:
    filepath: str
    sample_name: str
    point_count: int
    wavelength_min: float
    wavelength_max: float
    peak_wavelength: float
    peak_absorbance: float
    baseline_absorbance: float
    area: float
    fwhm: float | None = None


def iter_uvvis_filepaths(
    base_dir: str,
    extensions: Sequence[str] = UVVIS_EXTENSIONS,
    *,
    cancel_check: CancelCheck | None = None,
) -> Iterable[str]:
    allowed = tuple(ext.lower() for ext in extensions)
    if cancel_check is not None:
        cancel_check()
    for root, _, files in os.walk(base_dir):
        if cancel_check is not None:
            cancel_check()
        for name in files:
            if cancel_check is not None:
                cancel_check()
            lowered = name.lower()
            if lowered.endswith(allowed):
                yield os.path.join(root, name)


def _split_numeric_line(line: str) -> list[str]:
    if "," in line:
        return next(csv.reader([line]))
    if "\t" in line:
        return line.split("\t")
    if ";" in line:
        return line.split(";")
    return line.split()


def parse_uvvis_text(content: str) -> tuple[np.ndarray, np.ndarray]:
    wavelengths: list[float] = []
    absorbance: list[float] = []
    for line in content.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith(("#", "//")):
            continue
        parts = _split_numeric_line(stripped)
        if len(parts) < 2:
            continue
        try:
            wavelength = float(parts[0].strip())
            absorbance_value = float(parts[1].strip())
        except ValueError:
            continue
        if not np.isfinite(wavelength) or not np.isfinite(absorbance_value):
            continue
        wavelengths.append(wavelength)
        absorbance.append(absorbance_value)
    return np.asarray(wavelengths, dtype=float), np.asarray(absorbance, dtype=float)


def load_uvvis_record(filepath: str, encodings: Sequence[str] = ("utf-8", "cp949", "latin-1")) -> UVVisRecord:
    last_error: Exception | None = None
    for encoding in encodings:
        try:
            content = Path(filepath).read_text(encoding=encoding)
            break
        except UnicodeDecodeError as error:
            last_error = error
    else:
        if last_error is not None:
            raise last_error
        raise RuntimeError(f"Failed to read file: {filepath}")

    wavelengths, absorbance = parse_uvvis_text(content)
    if wavelengths.size < 2:
        raise ValueError(f"UV/Vis file has fewer than two numeric points: {filepath}")

    order = np.argsort(wavelengths)
    wavelengths = wavelengths[order]
    absorbance = absorbance[order]
    return UVVisRecord(
        filepath=filepath,
        wavelengths=wavelengths,
        absorbance=absorbance,
        metadata={
            "sample_name": Path(filepath).stem,
            "encoding": encoding,
            "source_type": "uvvis",
        },
    )


def load_uvvis_data(
    base_dir: str,
    *,
    cancel_check: CancelCheck | None = None,
) -> list[UVVisRecord]:
    import warnings

    records: list[UVVisRecord] = []
    for path in sorted(iter_uvvis_filepaths(base_dir, cancel_check=cancel_check)):
        if cancel_check is not None:
            cancel_check()
        try:
            record = load_uvvis_record(path)
        except CancelledError:
            raise
        except Exception as exc:
            if cancel_check is not None:
                cancel_check()
            warnings.warn(f"Skipping UV/Vis file {path}: {exc}")
            continue
        if cancel_check is not None:
            cancel_check()
        records.append(record)
    return records


def _estimate_fwhm(wavelengths: np.ndarray, absorbance: np.ndarray, peak_index: int) -> float | None:
    baseline = float(np.nanmin(absorbance))
    half_height = baseline + (float(absorbance[peak_index]) - baseline) / 2.0
    above = absorbance >= half_height
    if not np.any(above):
        return None
    left = peak_index
    while left > 0 and above[left - 1]:
        left -= 1
    right = peak_index
    while right + 1 < absorbance.size and above[right + 1]:
        right += 1
    if left == right:
        return None
    left_wavelength = float(wavelengths[left])
    if left > 0 and absorbance[left - 1] < half_height:
        left_wavelength = float(
            np.interp(
                half_height,
                [absorbance[left - 1], absorbance[left]],
                [wavelengths[left - 1], wavelengths[left]],
            )
        )
    right_wavelength = float(wavelengths[right])
    if right + 1 < absorbance.size and absorbance[right + 1] < half_height:
        right_wavelength = float(
            np.interp(
                half_height,
                [absorbance[right + 1], absorbance[right]],
                [wavelengths[right + 1], wavelengths[right]],
            )
        )
    return right_wavelength - left_wavelength


def _trapezoid_area(y: np.ndarray, x: np.ndarray) -> float:
    trapezoid = getattr(np, "trapezoid", None)
    if trapezoid is not None:
        return float(trapezoid(y, x))
    return float(np.trapz(y, x))


def summarize_uvvis_record(record: UVVisRecord, wavelength_range: tuple[float, float] | None = None) -> UVVisSummary:
    wavelengths = record.wavelengths
    absorbance = record.absorbance
    if wavelength_range is not None:
        start, end = sorted((float(wavelength_range[0]), float(wavelength_range[1])))
        mask = (wavelengths >= start) & (wavelengths <= end)
        if not np.any(mask):
            raise ValueError(
                f"UV/Vis wavelength range {start:g}-{end:g} nm does not overlap {record.filepath}"
            )
        wavelengths = wavelengths[mask]
        absorbance = absorbance[mask]
    if wavelengths.size < 2:
        raise ValueError(f"Not enough UV/Vis points to summarize: {record.filepath}")

    peak_index = int(np.nanargmax(absorbance))
    sample_name = str(record.metadata.get("sample_name") or Path(record.filepath).stem)
    return UVVisSummary(
        filepath=record.filepath,
        sample_name=sample_name,
        point_count=int(wavelengths.size),
        wavelength_min=float(np.nanmin(wavelengths)),
        wavelength_max=float(np.nanmax(wavelengths)),
        peak_wavelength=float(wavelengths[peak_index]),
        peak_absorbance=float(absorbance[peak_index]),
        baseline_absorbance=float(np.nanmin(absorbance)),
        area=_trapezoid_area(absorbance, wavelengths),
        fwhm=_estimate_fwhm(wavelengths, absorbance, peak_index),
    )


def summarize_uvvis_records(
    records: list[UVVisRecord],
    wavelength_range: tuple[float, float] | None = None,
    *,
    cancel_check: CancelCheck | None = None,
) -> list[UVVisSummary]:
    summaries: list[UVVisSummary] = []
    for record in records:
        if cancel_check is not None:
            cancel_check()
        summary = summarize_uvvis_record(record, wavelength_range=wavelength_range)
        if cancel_check is not None:
            cancel_check()
        summaries.append(summary)
    return summaries


def plot_uvvis_summary(
    records: list[UVVisRecord],
    *,
    wavelength_range: tuple[float, float] | None = None,
    normalize: bool = False,
    title: str = "UV/Vis intensity",
):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(8, 4.8))
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    for record in records:
        wavelengths = record.wavelengths
        absorbance = record.absorbance
        if wavelength_range is not None:
            start, end = sorted((float(wavelength_range[0]), float(wavelength_range[1])))
            mask = (wavelengths >= start) & (wavelengths <= end)
            wavelengths = wavelengths[mask]
            absorbance = absorbance[mask]
        if wavelengths.size == 0:
            continue
        y = absorbance.astype(float)
        if normalize:
            denom = float(np.nanmax(y) - np.nanmin(y))
            if denom > 0:
                y = (y - float(np.nanmin(y))) / denom
        label = str(record.metadata.get("sample_name") or Path(record.filepath).stem)
        axis.plot(wavelengths, y, linewidth=1.8, label=label)

    axis.set_title(title)
    axis.set_xlabel("Wavelength (nm)")
    axis.set_ylabel("Normalized intensity" if normalize else "Intensity")
    axis.grid(True, alpha=0.25)
    if records:
        axis.legend(loc="best", fontsize=8)
    figure.tight_layout()
    return figure
