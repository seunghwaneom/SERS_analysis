"""Raw-source review for the opt-in observed potential-response protocol.

Discovery may estimate a background; the arrays admitted for fitting never do.
Original numeric-row indices survive sorting and malformed-row rejection.
"""

from __future__ import annotations

from dataclasses import asdict, replace
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

import numpy as np

from .io import load_spectral_data, load_spectral_record, load_spectral_record_source
from concurrent.futures import CancelledError
from .types import SpectralRecord, canonical_sha256


class PotentialResponseInputError(ValueError):
    """Raw inputs cannot form a valid potential-response discovery cohort."""


def strict_json(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return [strict_json(v) for v in value.tolist()]
    if isinstance(value, np.generic):
        return strict_json(value.item())
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(k): strict_json(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [strict_json(v) for v in value]
    return value


def content_hash(value: Any) -> str:
    return canonical_sha256(strict_json(value))


def _check(cancel_check: Any) -> None:
    if cancel_check is not None:
        cancel_check()


def _raw_pixel_indices(content: str) -> list[int]:
    indices: list[int] = []
    pixel = 0
    for line in content.splitlines():
        fields = line.split()
        if not fields:
            continue
        try:
            x = float(fields[0])
        except ValueError:
            continue
        current = pixel
        pixel += 1
        try:
            y = float(fields[1])
        except (IndexError, ValueError):
            continue
        if np.isfinite(x) and np.isfinite(y):
            indices.append(current)
    return indices


def _footer_metadata(content: str) -> dict[str, list[str]]:
    # Keep literal values, including units, rather than assuming an instrument.
    aliases = {
        "slit": "slit",
        "slit width": "slit",
        "slitwidth": "slit",
        "grating": "grating",
        "objective": "objective",
        "exposure": "exposure",
        "exposure time": "exposure",
        "integration time": "exposure",
        "laser wavelength": "laser_wavelength",
        "wavelength": "laser_wavelength",
        "laser power": "laser_power",
        "power": "laser_power",
        "calibration id": "calibration_id",
        "reference electrode": "reference_electrode",
        "electrode id": "electrode_id",
        "batch id": "batch_id",
        "sweep id": "sweep_id",
    }
    result: dict[str, list[str]] = {}
    for line in content.splitlines():
        match = re.match(r"\s*([^:=\t]+?)\s*[:=\t]\s*(.+?)\s*$", line)
        if not match:
            continue
        key = re.sub(r"[_-]+", " ", match[1]).strip().casefold()
        if key in aliases:
            result.setdefault(aliases[key], []).append(match[2])
    return result


def _known(value: Any) -> str:
    text = str(value).strip() if value is not None else ""
    return (
        text
        if text.casefold() not in {"", "none", "unknown", "other", "unavailable"}
        else "unknown"
    )


def _metadata_evidence(record: SpectralRecord, content: str | None) -> dict[str, Any]:
    original = strict_json(record.metadata)
    json.dumps(original, allow_nan=False)
    footer = _footer_metadata(content) if content is not None else {}
    stem = Path(record.filepath).stem
    wavelength = re.search(r"(?<![\d.])(\d+(?:\.\d+)?)\s*nm", stem, re.I)
    slit = re.search(r"(?<![\d.])(\d+(?:\.\d+)?)\s*(?:um|µm)", stem, re.I)
    filename = {
        "laser_wavelength": wavelength[0] if wavelength else None,
        "slit": slit[0] if slit else None,
        "slit_assignment": "unverified_filename_um_token" if slit else "unavailable",
    }
    conflicts = list(original.get("metadata_conflicts", []))
    for key in ("slit", "laser_wavelength"):
        token = filename[key]
        if token and key in footer:
            numbers = [re.search(r"[-+]?\d+(?:\.\d+)?", v) for v in footer[key]]
            fn = float(re.search(r"\d+(?:\.\d+)?", token)[0])
            if any(n is not None and float(n[0]) != fn for n in numbers):
                conflicts.append(
                    {
                        "field": key,
                        "filename": token,
                        "footer": footer[key],
                        "status": "unresolved",
                    }
                )
    for key, values in footer.items():
        if key in original and _known(original[key]) != "unknown":
            if any(
                str(original[key]).strip().casefold() != v.strip().casefold()
                for v in values
            ):
                conflicts.append(
                    {
                        "field": key,
                        "user": original[key],
                        "footer": values,
                        "status": "unresolved_unconverted_units",
                    }
                )
    header_lines = []
    for line in (content or "").splitlines():
        fields = line.split()
        if not fields:
            continue
        try:
            float(fields[0])
        except ValueError:
            header_lines.append(line)
    return {
        "user_and_loader": original,
        "filename": filename,
        "footer": footer,
        "original_header_footer_lines": header_lines,
        "conflicts": conflicts,
        "unverified": [
            "acquisition comparability",
            "reference-electrode equivalence",
            "filename um token is not a verified slit measurement",
        ],
        "calibration_status": "observed_profile_uncalibrated",
        "instrument_width_inferred": False,
    }


def _snapshot(record: SpectralRecord, cancel_check: Any) -> dict[str, Any]:
    _check(cancel_check)
    if not record.filepath or not isinstance(record.filepath, str):
        raise ValueError("nonempty record filepath required")
    meta = strict_json(record.metadata)
    if not isinstance(meta, dict):
        raise ValueError("record metadata must be an object")
    json.dumps(meta, allow_nan=False)
    for forbidden in (
        "spot_combination",
        "synthetic_combination",
        "endpoint_matching",
        "background_subtracted",
        "normalized",
        "display_mean",
    ):
        if meta.get(forbidden):
            raise ValueError(f"processed/display input is not raw: {forbidden}")
    x, y = np.asarray(record.wavenumbers, float), np.asarray(record.intensities, float)
    if (
        x.ndim != 1
        or y.shape != x.shape
        or len(x) < 8
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
        or len(np.unique(x)) != len(x)
    ):
        raise ValueError(
            "finite unique native coordinates and matching raw counts required"
        )
    path = Path(record.filepath)
    raw_hash: str | None = None
    content: str | None = None
    if path.is_file():
        if path.is_symlink():
            raise ValueError(
                "source symlink must be resolved explicitly before admission"
            )
        original, content = load_spectral_record_source(str(path))
        binding = original.admission_binding
        if binding is None:
            raise ValueError("raw source producer admission binding is required")
        raw_hash = binding.raw_bytes_sha256
        if sha256(path.read_bytes()).hexdigest() != raw_hash:
            raise ValueError("raw file changed during admission")
        if record.admission_binding is not None and record.admission_binding != binding:
            raise ValueError("stale producer admission binding; reload the raw source")
        if (
            original.metadata.get("voltage_kind") == "ocv"
            and meta.get("voltage_kind") == "applied"
        ):
            raise ValueError("OCV cannot be remapped to an applied voltage")
        if (
            original.metadata.get("is_voltage_applied") is True
            and record.voltage != original.voltage
        ):
            if meta.get("user_overrides", {}).get("applied_voltage") != record.voltage:
                raise ValueError(
                    "voltage differs from raw filename without an audited user override"
                )
        order = np.argsort(x, kind="stable")
        source_order = np.argsort(original.wavenumbers, kind="stable")
        if not np.array_equal(
            x[order], original.wavenumbers[source_order]
        ) or not np.array_equal(y[order], original.intensities[source_order]):
            raise ValueError(
                "input arrays differ from original file (no processed fitting input)"
            )
        # Snapshot original acquisition order, even if a caller sorted its copy.
        x, y = original.wavenumbers.copy(), original.intensities.copy()
        indices = np.asarray(_raw_pixel_indices(content), dtype=int)
        if len(indices) != len(x):
            raise ValueError("native pixel mapping does not match parsed source")
        for key in ("raw_file_sha256", "source_sha256"):
            if meta.get(key) is not None and meta[key] != raw_hash:
                raise ValueError(f"stale {key} binding")
    else:
        if meta.get("source_kind") not in {"synthetic", "in_memory_raw"}:
            raise ValueError(
                "missing raw file; explicitly declare source_kind for in-memory raw arrays"
            )
        indices = np.asarray(meta.get("native_indices", np.arange(len(x))))
        if (
            indices.shape != x.shape
            or not np.issubdtype(indices.dtype, np.integer)
            or np.any(indices < 0)
            or np.any(np.diff(indices) <= 0)
        ):
            raise ValueError(
                "original native_indices must be increasing nonnegative integers"
            )
    parent = str(path.resolve(strict=False).parent)
    evidence = _metadata_evidence(record, content)
    metal = _known(meta.get("metal_group_path", meta.get("metal")))
    if _known(meta.get("metal")) not in {"unknown", metal}:
        raise ValueError("conflicting metal metadata")
    compound = _known(meta.get("sam_compound", meta.get("compound")))
    identity = {
        "metal": metal,
        "compound": compound,
        "cohort": _known(
            meta.get(
                "acquisition_cohort",
                meta.get("cohort", str(path.resolve(strict=False).parent.parent)),
            )
        ),
        "source_spot_id": parent,
        "spot_label": record.spot_folder,
        "electrode_id": _known(meta.get("electrode_id")),
        "batch_id": _known(meta.get("batch_id")),
        "sweep_id": _known(meta.get("sweep_id")),
    }
    physical_spot = _known(meta.get("physical_spot_id"))
    if physical_spot != "unknown":
        identity["physical_spot_id"] = physical_spot
        identity["physical_spot_id_provenance"] = (
            "declared_metadata_not_inferred_from_letter"
        )
    kind = meta.get("voltage_kind", "unknown")
    if not isinstance(kind, str):
        raise ValueError("voltage_kind must be an explicit string")
    applied = kind == "applied" and meta.get("is_voltage_applied") is True
    if applied and (
        isinstance(record.voltage, (bool, np.bool_))
        or not np.isfinite(record.voltage)
        or meta.get("voltage_type", "V") != "V"
    ):
        raise ValueError("finite applied voltage in V required")
    timestamp_input = (
        record.datetime.isoformat()
        if isinstance(record.datetime, datetime)
        else meta.get("timestamp")
    )
    timestamp = None
    if timestamp_input is not None:
        evidence["timestamp_input"] = timestamp_input
        try:
            if not isinstance(timestamp_input, str):
                raise ValueError("timestamp is not text")
            datetime.fromisoformat(timestamp_input.replace("Z", "+00:00"))
            timestamp = timestamp_input
        except ValueError:
            evidence["unverified"].append(
                "timestamp is unparseable; time diagnostics unavailable"
            )
    result = {
        "record_id": record.filepath,
        "source_id": str(path.resolve(strict=False)),
        "raw_file_sha256": raw_hash,
        "raw_hash_status": "verified" if raw_hash else "unavailable_in_memory",
        "x": x.tolist(),
        "y": y.tolist(),
        "native_indices": indices.tolist(),
        "array_sha256": content_hash({"x": x, "y": y, "native_indices": indices}),
        "voltage": float(record.voltage) if applied else None,
        "voltage_kind": kind,
        "ocv": kind.casefold() == "ocv",
        "timestamp": timestamp,
        "acquisition_order": meta.get("acquisition_order"),
        "identity": identity,
        "metadata": meta,
        "metadata_evidence": evidence,
    }
    json.dumps(result, allow_nan=False)
    return result


def review_records(
    records: Sequence[SpectralRecord], cancel_check: Any = None
) -> dict[str, Any]:
    """Snapshot all sources, retaining OCV/exclusions and exact duplicate evidence."""
    snapshots, exclusions = [], []
    seen_ids: set[str] = set()
    seen_sources: set[str] = set()
    seen_hashes: dict[str, str] = {}
    for record in records:
        _check(cancel_check)
        if record.filepath in seen_ids:
            raise PotentialResponseInputError(f"duplicate record ID: {record.filepath}")
        seen_ids.add(record.filepath)
        try:
            row = _snapshot(record, cancel_check)
        except CancelledError:
            raise
        except (ValueError, OSError, TypeError) as exc:
            path = Path(record.filepath)
            exclusions.append(
                {
                    "record_id": record.filepath,
                    "reason": str(exc),
                    "stage": "source_admission",
                    "raw_file_sha256": (
                        sha256(path.read_bytes()).hexdigest()
                        if path.is_file()
                        else None
                    ),
                }
            )
            continue
        if row["source_id"] in seen_sources:
            raise PotentialResponseInputError(f"duplicate source path: {record.filepath}")
        seen_sources.add(row["source_id"])
        snapshots.append(row)
        digest = row["raw_file_sha256"]
        if digest is not None and digest in seen_hashes:
            exclusions.append(
                {
                    "record_id": record.filepath,
                    "reason": "exact_duplicate_file_bytes",
                    "duplicate_of": seen_hashes[digest],
                    "stage": "source_admission",
                }
            )
        elif digest is not None:
            seen_hashes[digest] = record.filepath
        if row["voltage"] is None:
            exclusions.append(
                {
                    "record_id": record.filepath,
                    "reason": "OCV" if row["ocv"] else "applied_voltage_unconfirmed",
                    "stage": "potential_series",
                }
            )
    snapshots.sort(key=lambda r: r["record_id"])
    exclusions.sort(key=lambda r: (r["record_id"], r["reason"]))
    payload = {
        "records": snapshots,
        "exclusions": exclusions,
        "n_expected": len(records),
        "n_snapshotted": len(snapshots),
        "fitting_input": "individual_original_native_counts",
        "calibration_status": "observed_profile_uncalibrated",
    }
    payload["input_sha256"] = content_hash(payload)
    return payload


def _measures_requested_window(
    row: Mapping[str, Any], low: float, high: float
) -> bool:
    """Return whether one source snapshot covers the complete fitting window."""
    x = np.asarray(row["x"])
    return not (
        min(x) > low
        or max(x) < high
        or np.count_nonzero((x >= low) & (x <= high)) < 12
    )


def admit_records(
    records: Sequence[SpectralRecord], settings: Any, cancel_check: Any = None
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    audit = review_records(records, cancel_check)
    bound = getattr(settings, "review_input_sha256", None)
    if bound is not None and bound != audit["input_sha256"]:
        raise ValueError("source/metadata changed since role review; result is stale")
    low, high = settings.window_cm1
    excluded = {e["record_id"] for e in audit["exclusions"]}
    grouped: dict[str, dict[str, Any]] = {}
    for row in audit["records"]:
        _check(cancel_check)
        x, y = np.asarray(row["x"]), np.asarray(row["y"])
        identity = row["identity"]
        gid = content_hash(identity)
        group = grouped.setdefault(
            gid,
            {
                "group_id": gid,
                "identity": identity,
                "records": [],
                "expected_record_ids": [],
                "exclusions": [],
            },
        )
        if row["voltage"] is not None:
            group["expected_record_ids"].append(row["record_id"])
        if row["record_id"] in excluded:
            group["exclusions"].extend(
                e for e in audit["exclusions"] if e["record_id"] == row["record_id"]
            )
            continue
        if not _measures_requested_window(row, low, high):
            exclusion = {
                "record_id": row["record_id"],
                "reason": "requested_window_not_measured",
                "stage": "window_admission",
                "group_id": gid,
            }
            group["exclusions"].append(exclusion)
            audit["exclusions"].append(exclusion)
            continue
        selected = np.flatnonzero((x >= low) & (x <= high))
        selected = selected[np.argsort(x[selected], kind="stable")]
        arrays = {
            "x": x[selected].copy(),
            "y": y[selected].copy(),
            "native_indices": np.asarray(row["native_indices"], dtype=int)[
                selected
            ].copy(),
        }
        for array in arrays.values():
            array.setflags(write=False)
        group["records"].append({**row, **arrays})
    # OCV-only identities are not potential series. Keep failed applied
    # identities in the expected-group denominator and exclusion ledger.
    groups = sorted(
        (
            group
            for group in grouped.values()
            if group["records"] or group["expected_record_ids"]
        ),
        key=lambda g: g["group_id"],
    )
    for group in groups:
        group["records"].sort(key=lambda r: r["record_id"])
    audit["n_used"] = sum(len(g["records"]) for g in groups)
    audit["coverage_status"] = "partial" if audit["exclusions"] else "complete"
    if not audit["n_used"]:
        raise ValueError(
            "no admitted applied raw spectra cover the requested window; inspect source review"
        )
    return groups, audit


def load_potential_response_records(
    source: str,
    metadata_overrides: dict[str, Any] | None = None,
    cancel_check: Any = None,
) -> tuple[SpectralRecord, ...]:
    """Reuse ordinary ASC admission; metadata overrides are explicit, auditable."""
    path = Path(source)
    if path.is_file():
        records = (load_spectral_record(str(path)),)
    else:
        records = (
            load_spectral_data(str(path), cancel_check=cancel_check)
            .require_complete()
            .records
        )
    overrides = metadata_overrides or {}
    known_ids = {r.filepath for r in records}
    unknown = set(overrides) - known_ids - {"*"}
    if unknown:
        raise ValueError(
            f"metadata overrides reference unknown record IDs: {sorted(unknown)}"
        )
    output = []
    for record in records:
        extra = {**overrides.get("*", {}), **overrides.get(record.filepath, {})}
        conflicts = [
            {
                "field": k,
                "loader": record.metadata[k],
                "user": v,
                "status": "user_override_unverified",
            }
            for k, v in extra.items()
            if k in record.metadata and record.metadata[k] != v
        ]
        meta = {**record.metadata, **extra}
        if extra:
            meta["user_overrides"] = extra
            meta["metadata_conflicts"] = [
                *meta.get("metadata_conflicts", []),
                *conflicts,
            ]
        # A user voltage override cannot silently reinterpret OCV.
        voltage = record.voltage
        if "applied_voltage" in extra:
            if record.metadata.get("voltage_kind") == "ocv":
                raise ValueError("OCV cannot be remapped to an applied voltage")
            if isinstance(extra["applied_voltage"], (bool, np.bool_)):
                raise ValueError("applied_voltage cannot be a boolean")
            voltage = float(extra["applied_voltage"])
            meta.update(
                voltage_kind="applied", is_voltage_applied=True, voltage_type="V"
            )
        output.append(replace(record, voltage=voltage, metadata=meta))
    return tuple(output)


def discover_potential_response_candidates(
    records: Sequence[SpectralRecord],
    window_cm1: tuple[float, float] = (1700, 2400),
    cancel_check: Any = None,
) -> dict[str, Any]:
    """Use the existing candidate engine; role labels require separate review."""
    from .candidate_discovery import discover_peak_candidates
    from .config import built_in_acquisition_profile, derive_acquisition_profile

    audit = review_records(records, cancel_check)
    low, high = window_cm1
    excluded = {row["record_id"] for row in audit["exclusions"]}
    for row in audit["records"]:
        _check(cancel_check)
        if row["record_id"] in excluded:
            continue
        if not _measures_requested_window(row, low, high):
            audit["exclusions"].append(
                {
                    "record_id": row["record_id"],
                    "reason": "requested_window_not_measured",
                    "stage": "window_admission",
                    "group_id": content_hash(row["identity"]),
                }
            )
            excluded.add(row["record_id"])
    admitted = [record for record in records if record.filepath not in excluded]
    audit["n_used"] = len(admitted)
    audit["coverage_status"] = "partial" if audit["exclusions"] else "complete"
    if not admitted:
        raise PotentialResponseInputError(
            "no admitted applied raw spectra cover the requested window; "
            "inspect source review"
        )
    base = built_in_acquisition_profile()
    profile = derive_acquisition_profile(
        base,
        region_search=replace(
            base.region_search,
            search_range_cm1=window_cm1,
            candidate_filter_cm1=window_cm1,
        ),
    )
    candidates = discover_peak_candidates(admitted, profile, cancel_check=cancel_check)
    return {
        "schema_version": "sers-potential-response-review/v1",
        "input_sha256": audit["input_sha256"],
        "source_review": audit,
        "window_cm1": list(window_cm1),
        "candidate_set": strict_json(asdict(candidates)),
        "role_status": "unassigned_requires_explicit_confirmation",
        "roles_available": [
            "CN",
            "CC_low",
            "CC_mid",
            "CC_high",
            "band_2090",
            "band_2176",
            "auxiliary",
        ],
        "discovery_only": True,
        "fit_input_preprocessing": "none",
    }
