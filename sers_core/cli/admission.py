"""Load staged records and preserve the input-admission ledger."""
from __future__ import annotations

import threading
from pathlib import Path
from typing import Any, Mapping, Sequence

from sers_core.types import CancelCheck

from .contracts import CLIUsageError

_CLI_LOAD_STATE = threading.local()


def load_records_from_dirs(
    directories: list[Path],
    max_workers: int,
    *,
    cancel_check: CancelCheck | None = None,
) -> tuple[list[Any], dict[str, int]]:
    from sers_core.io import (
        InputAdmissionError,
        NoReadableSpectraError,
        load_spectral_data,
        partial_parse_warnings,
    )

    if cancel_check is not None:
        cancel_check()
    _CLI_LOAD_STATE.admissions = ()
    records_by_path: dict[str, Any] = {}
    counts: dict[str, int] = {}
    loaded_admissions: list[Any] = []
    for directory in directories:
        if cancel_check is not None:
            cancel_check()
        if not directory.exists():
            counts[str(directory)] = 0
            continue
        admission = load_spectral_data(
            str(directory),
            max_workers=max_workers,
            cancel_check=cancel_check,
        )
        try:
            admission.require_complete()
        except NoReadableSpectraError as exc:
            raise CLIUsageError(
                f"{exc} Folder: {directory}. Choose a folder that contains "
                "readable .asc spectra."
            ) from exc
        except InputAdmissionError as exc:
            skipped = "; ".join(
                f"{Path(entry.filepath).name}: {entry.reason}"
                for entry in admission.skipped
            )
            raise CLIUsageError(
                f"{len(admission.skipped)} of {len(admission.discovered)} .asc "
                f"file(s) in {directory} could not be read and the CLI does not "
                f"skip files silently. Move or fix them, then rerun. Excluded: "
                f"{skipped}"
            ) from exc
        loaded_admissions.append(admission)
        loaded = admission.records
        if cancel_check is not None:
            cancel_check()
        counts[str(directory)] = len(loaded)
        for record in loaded:
            if cancel_check is not None:
                cancel_check()
            records_by_path[record.filepath] = record
    records = sorted(
        records_by_path.values(),
        key=lambda record: (record.voltage, record.suffix, record.filepath),
    )
    if cancel_check is not None:
        cancel_check()
    _CLI_LOAD_STATE.admissions = tuple(loaded_admissions)
    for warning in partial_parse_warnings(records):
        print(warning)
    return records, counts


def _merge_cli_admissions(
    admissions: Sequence[Any],
    selected_records: Sequence[Any],
) -> Any | None:
    if not admissions or not selected_records:
        return None
    if any(getattr(record, "admission_binding", None) is None for record in selected_records):
        return None
    if len(admissions) == 1 and {
        record.filepath for record in admissions[0].records
    } == {record.filepath for record in selected_records}:
        return admissions[0]
    from sers_core.io import AdmissionResult

    discovered = tuple(dict.fromkeys(
        filepath for admission in admissions for filepath in admission.discovered
    ))
    loaded_by_path: dict[str, Any] = {}
    skipped_by_path: dict[str, Any] = {}
    for admission in admissions:
        for entry in admission.loaded:
            loaded_by_path[entry.filepath] = entry
        for entry in admission.skipped:
            if entry.filepath not in loaded_by_path:
                skipped_by_path[entry.filepath] = entry
    loaded = tuple(
        loaded_by_path[filepath]
        for filepath in discovered
        if filepath in loaded_by_path
    )
    skipped = tuple(
        skipped_by_path[filepath]
        for filepath in discovered
        if filepath in skipped_by_path
    )
    return AdmissionResult(
        discovered=discovered,
        loaded=loaded,
        skipped=skipped,
    )


def _staged_nir_scope_summary(
    records: Sequence[Any],
    source_paths: Sequence[str],
) -> dict[str, object]:
    spot_counts: dict[str, int] = {}
    voltage_counts: dict[str, int] = {}
    for record in records:
        spot_folder = getattr(record, "spot_folder", None)
        if spot_folder is not None:
            spot_key = str(spot_folder)
            spot_counts[spot_key] = spot_counts.get(spot_key, 0) + 1
        metadata = getattr(record, "metadata", {})
        voltage_label = (
            metadata.get("voltage_label")
            if isinstance(metadata, Mapping)
            else None
        )
        voltage = voltage_label or getattr(record, "voltage", None)
        if voltage is not None:
            voltage_key = str(voltage)
            voltage_counts[voltage_key] = voltage_counts.get(voltage_key, 0) + 1
    selected_records = len(records)
    return {
        "discovered_asc": selected_records,
        "selected_records": selected_records,
        "excluded_asc": 0,
        "spot_count": len(spot_counts),
        "spot_counts": dict(sorted(spot_counts.items())),
        "voltage_counts": dict(sorted(voltage_counts.items())),
        "source_paths": list(source_paths),
    }
