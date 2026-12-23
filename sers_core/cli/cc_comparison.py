"""Run a CC comparison over admitted records."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Sequence

from sers_core.types import CancelCheck


def run_cc_comparison(
    source_paths: Sequence[str | Path],
    settings: Any,
    *,
    output_dir: str | Path | None = None,
    cancel_check: CancelCheck | None = None,
) -> tuple[Any, Path | None]:
    """Compare one explicitly selected raw ASC spot series for the desktop GUI.

    ``settings`` must be caller-declared ``CCFitSettings``. Directories use
    complete recursive admission; explicit files are parsed without loading
    their unselected siblings. Missing, empty, or malformed sources fail the
    whole request. No preprocessing, normalization, or spot pooling is applied.
    An optional report destination must be new; the returned path is index.html.
    """
    from sers_core.cc_mechanism import CCFitSettings, compare_cc_models
    from sers_core.cc_mechanism_reporting import save_cc_mechanism_report
    from sers_core.io import load_spectral_data, load_spectral_record

    if cancel_check is not None:
        cancel_check()
    if not isinstance(settings, CCFitSettings):
        raise TypeError("settings must be CCFitSettings")
    if isinstance(source_paths, (str, bytes, Path)):
        raise TypeError("source_paths must be a sequence of explicit files or directories")
    if not source_paths:
        raise ValueError("Select at least one ASC file or directory for CC comparison")

    records_by_path: dict[str, Any] = {}
    for source in source_paths:
        if cancel_check is not None:
            cancel_check()
        if isinstance(source, str) and not source.strip():
            raise ValueError("CC source paths must not be empty")
        path = Path(source).expanduser().resolve(strict=True)
        if path.is_dir():
            records = load_spectral_data(
                str(path), cancel_check=cancel_check,
            ).require_complete().records
        elif path.is_file():
            records = (load_spectral_record(str(path)),)
        else:
            raise ValueError(f"CC source must be an ASC file or directory: {path}")
        for record in records:
            if cancel_check is not None:
                cancel_check()
            key = os.path.normcase(str(Path(record.filepath).resolve()))
            records_by_path.setdefault(key, record)

    records = sorted(
        records_by_path.values(),
        key=lambda record: (record.voltage, record.suffix, record.filepath),
    )
    result = compare_cc_models(records, settings, cancel_check=cancel_check)
    if cancel_check is not None:
        cancel_check()
    report_path = (
        save_cc_mechanism_report(result, output_dir, cancel_check=cancel_check)
        if output_dir is not None else None
    )
    return result, report_path
