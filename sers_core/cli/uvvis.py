"""Load UV/Vis records and dispatch their independent analysis."""
from __future__ import annotations

import argparse
import json
import time
import warnings
from concurrent.futures import CancelledError
from dataclasses import asdict
from pathlib import Path
from typing import Any, cast

import numpy as np

from sers_core.types import CancelCheck

from .contracts import (
    PROJECT_DIR,
    UVVIS_FILE_EXTENSIONS,
    CLIUsageError,
    UVVisRunConfig,
    UVVisRunResult,
    ensure_project_on_path,
    json_safe,
)
from .source_scope import resolve_analysis_paths


def is_uvvis_file(path: Path) -> bool:
    suffix = path.suffix.lower()
    return suffix in UVVIS_FILE_EXTENSIONS


def load_uvvis_records_from_paths(
    paths: list[Path],
    *,
    cancel_check: CancelCheck | None = None,
) -> tuple[list[Any], dict[str, int], list[str]]:
    from sers_core.uvvis import iter_uvvis_filepaths, load_uvvis_record

    if cancel_check is not None:
        cancel_check()
    records_by_path: dict[str, Any] = {}
    counts: dict[str, int] = {}
    warnings: list[str] = []
    for source in paths:
        if cancel_check is not None:
            cancel_check()
        candidates: list[str] = []
        if source.is_file() and is_uvvis_file(source):
            candidates = [str(source)]
        elif source.is_dir():
            candidates = list(
                iter_uvvis_filepaths(
                    str(source),
                    cancel_check=cancel_check,
                )
            )
        if cancel_check is not None:
            cancel_check()

        loaded_count = 0
        for candidate in candidates:
            if cancel_check is not None:
                cancel_check()
            try:
                record = load_uvvis_record(candidate)
            except CancelledError:
                raise
            except Exception as exc:
                if cancel_check is not None:
                    cancel_check()
                warnings.append(f"{candidate}: {exc}")
                continue
            if cancel_check is not None:
                cancel_check()
            key = str(Path(record.filepath).expanduser().resolve()).casefold()
            if key not in records_by_path:
                loaded_count += 1
            records_by_path[key] = record
        counts[str(source)] = loaded_count

    records = sorted(
        records_by_path.values(),
        key=lambda record: (
            str(record.metadata.get("sample_name", "")).lower(),
            str(record.filepath).lower(),
        ),
    )
    if cancel_check is not None:
        cancel_check()
    return records, counts, warnings


def run_uvvis_from_args(
    args: argparse.Namespace,
    *,
    run_plots: bool = True,
    cancel_check: CancelCheck | None = None,
) -> tuple[UVVisRunResult, UVVisRunConfig]:
    if cancel_check is not None:
        cancel_check()
    ensure_project_on_path()

    from sers_core.uvvis import plot_uvvis_summary, summarize_uvvis_records

    data_root = Path(args.data_root).expanduser().resolve()
    analysis_paths = resolve_analysis_paths(args, data_root)
    wavelength_range = cast(
        tuple[float, float],
        tuple(float(value) for value in args.uvvis_wavelength_range),
    )
    if not all(np.isfinite(value) for value in wavelength_range) or wavelength_range[0] >= wavelength_range[1]:
        raise CLIUsageError("UV/Vis wavelength range must be finite with start < end.")

    load_started = time.perf_counter()
    records, path_counts, load_warnings = load_uvvis_records_from_paths(
        analysis_paths,
        cancel_check=cancel_check,
    )
    if cancel_check is not None:
        cancel_check()
    load_elapsed = time.perf_counter() - load_started

    print(f"PROJECT_DIR: {PROJECT_DIR}")
    print("ANALYSIS_TYPE: UV/Vis")
    print(f"DATA_ROOT: {data_root} | exists: {data_root.exists()}")
    print(
        f"UVVIS_SOURCES: {len(analysis_paths)} | loaded records: {len(records)} "
        f"| load: {load_elapsed:.2f}s"
    )
    for source, count in path_counts.items():
        if cancel_check is not None:
            cancel_check()
        print(f"  - {source}: {count} UV/Vis records")
    for warning in load_warnings:
        if cancel_check is not None:
            cancel_check()
        print(f"UVVIS_LOAD_WARNING: {warning}")

    if not records:
        raise CLIUsageError(
            "No readable UV/Vis ASC/CSV/TSV/TXT files found under selected paths. "
            "Choose a UV/Vis file/folder, or pass --base-dir."
        )

    summaries = summarize_uvvis_records(
        records,
        wavelength_range=wavelength_range,
        cancel_check=cancel_check,
    )
    if cancel_check is not None:
        cancel_check()
    config = UVVisRunConfig(
        source_paths=[str(path) for path in analysis_paths],
        wavelength_range=wavelength_range,
        normalize=bool(args.uvvis_normalize),
        plot_scope=args.plot_scope,
    )
    plot_normalized = config.normalize
    diagnostics = {
        "analysis_type": "uvvis",
        "source_paths": [str(path) for path in analysis_paths],
        "path_counts": path_counts,
        "record_count": len(records),
        "wavelength_range": wavelength_range,
        "normalize": config.normalize,
        "plot_normalized": plot_normalized,
        "normalization_scope": "plot_only" if plot_normalized else "none",
        "summary_metrics_scope": "raw",
        "load_warnings": load_warnings,
        "summaries": [asdict(summary) for summary in summaries],
    }
    result = UVVisRunResult(records=records, summaries=summaries, diagnostics=diagnostics)

    print("UVVIS_SUMMARY:")
    for summary in summaries:
        if cancel_check is not None:
            cancel_check()
        fwhm_text = "n/a" if summary.fwhm is None else f"{summary.fwhm:.2f}"
        print(
            f"  - {summary.sample_name}: peak={summary.peak_wavelength:.2f} nm, "
            f"intensity={summary.peak_absorbance:.5g}, baseline={summary.baseline_absorbance:.5g}, "
            f"area={summary.area:.5g}, fwhm={fwhm_text}, points={summary.point_count}"
        )

    cancellation_open = True

    def check_open_cancellation() -> None:
        if cancellation_open and cancel_check is not None:
            cancel_check()

    if args.save_diagnostics:
        output_path = Path(args.save_diagnostics).expanduser().resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        serialized_diagnostics = json.dumps(
            json_safe(diagnostics),
            ensure_ascii=False,
            indent=2,
        )
        check_open_cancellation()
        output_path.write_text(serialized_diagnostics, encoding="utf-8")
        cancellation_open = False
        print(f"Saved diagnostics: {output_path}")

    if run_plots and args.plot_scope != "none":
        check_open_cancellation()
        plot_uvvis_summary(
            records,
            wavelength_range=wavelength_range,
            normalize=bool(args.uvvis_normalize),
            title="UV/Vis intensity",
        )
        check_open_cancellation()
        import matplotlib.pyplot as plt

        plt.show()
        check_open_cancellation()

    check_open_cancellation()

    return result, config
