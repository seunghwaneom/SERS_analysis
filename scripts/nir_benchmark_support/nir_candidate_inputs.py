"""Frozen-input and runtime provenance helpers for the candidate driver."""
from __future__ import annotations

import ctypes
from dataclasses import dataclass, replace
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
from typing import Mapping

from sers_core.config import acquisition_profile_sha256
from sers_core.nir_publication_types import JsonObject, JsonValue
from sers_core.scenarios import _profile_from_dict
from sers_core.types import BaselineSpec, canonical_sha256


class CandidateDriverError(RuntimeError):
    """Frozen inputs or execution provenance changed unexpectedly."""


@dataclass(frozen=True, slots=True)
class FrozenInputs:
    configuration: JsonObject
    configuration_sha256: str
    profile_sha256: str
    original_baseline: BaselineSpec
    replacement_baseline: BaselineSpec
    raw_references: Mapping[tuple[str, str], tuple[int, int]]


class _ProcessMemoryCounters(ctypes.Structure):
    _fields_ = (
        ("cb", ctypes.c_ulong),
        ("PageFaultCount", ctypes.c_ulong),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    )


def file_sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, payload: JsonObject) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def append_progress(path: Path, payload: JsonObject) -> None:
    """Append complete progress events without replacing a cloud-synchronized file."""
    with path.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(payload, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n")


def package_versions() -> JsonObject:
    packages: JsonObject = {}
    for package in ("matplotlib", "numpy", "pybaselines", "scipy"):
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            packages[package] = "unavailable"
    return packages


def peak_working_set_bytes() -> int:
    """Read the OS-maintained process peak working set through Win32 PSAPI."""
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    psapi.GetProcessMemoryInfo.argtypes = (
        ctypes.c_void_p,
        ctypes.POINTER(_ProcessMemoryCounters),
        ctypes.c_ulong,
    )
    psapi.GetProcessMemoryInfo.restype = ctypes.c_int
    counters = _ProcessMemoryCounters()
    counters.cb = ctypes.sizeof(counters)
    succeeded = psapi.GetProcessMemoryInfo(
        kernel32.GetCurrentProcess(),
        ctypes.byref(counters),
        counters.cb,
    )
    if not succeeded:
        raise ctypes.WinError(ctypes.get_last_error())
    return int(counters.PeakWorkingSetSize)


def code_hashes(root: Path, relative_paths: tuple[str, ...]) -> JsonObject:
    return {relative: file_sha256(root / relative) for relative in relative_paths}


def load_frozen_inputs(
    diagnostic_path: Path,
    expected_counts: Mapping[str, int],
) -> FrozenInputs:
    with diagnostic_path.open(encoding="utf-8") as stream:
        diagnostic: JsonObject = json.load(stream)
    provenance = diagnostic["provenance"]
    assert isinstance(provenance, dict)
    configuration = provenance["configuration"]
    configuration_sha256 = provenance["configuration_sha256"]
    assert isinstance(configuration, dict) and isinstance(configuration_sha256, str)
    if canonical_sha256(configuration) != configuration_sha256:
        raise CandidateDriverError("Frozen diagnostic configuration hash mismatch.")

    inventory = diagnostic["inventory"]
    records = diagnostic["records"]
    cohorts = diagnostic["cohorts"]
    assert isinstance(inventory, dict) and isinstance(records, dict) and isinstance(cohorts, list)
    inventory_denominator = inventory["denominator"]
    record_denominator = records["denominator"]
    items = records["items"]
    assert isinstance(inventory_denominator, dict) and isinstance(record_denominator, dict)
    assert isinstance(items, list)
    counts = (
        inventory_denominator["total_files"],
        record_denominator["accounted"],
        len(cohorts),
    )
    expected = tuple(expected_counts[name] for name in ("source_files", "analysis_records", "cohorts"))
    if counts != expected:
        raise CandidateDriverError("Frozen archive accounting differs from the approved full domain.")

    references: dict[tuple[str, str], tuple[int, int]] = {}
    profile_payload: JsonValue | None = None
    for record_index, row in enumerate(items):
        assert isinstance(row, dict)
        path, fits = row["path"], row["fits"]
        assert isinstance(path, str) and isinstance(fits, list)
        for fit_index, fit in enumerate(fits):
            assert isinstance(fit, dict)
            region_id = fit["region_id"]
            assert isinstance(region_id, str)
            references[(path, region_id)] = (record_index, fit_index)
            if profile_payload is None:
                profile_provenance = fit["profile_provenance"]
                assert isinstance(profile_provenance, dict)
                profile_payload = profile_provenance["profile"]
    if profile_payload is None:
        raise CandidateDriverError("Frozen diagnostic contains no fit profile evidence.")
    profile = _profile_from_dict(profile_payload)
    profile_sha256 = acquisition_profile_sha256(profile)
    if profile_sha256 != configuration["profile_sha256"]:
        raise CandidateDriverError("Frozen fit profile does not match its configuration hash.")
    original = profile.discovery.baseline
    if original.method != "arpls":
        raise CandidateDriverError("Frozen discovery baseline is not arPLS.")
    return FrozenInputs(
        configuration=configuration,
        configuration_sha256=configuration_sha256,
        profile_sha256=profile_sha256,
        original_baseline=original,
        replacement_baseline=replace(original, method="iarpls"),
        raw_references=references,
    )
