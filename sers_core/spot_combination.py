"""Raw, parent-scoped spot combination and its independent figure export."""
from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256
import csv
import json
import re
from pathlib import Path
from typing import Literal, assert_never
import unicodedata

from matplotlib import colormaps
from matplotlib.figure import Figure
import numpy as np

from .candidate_discovery import record_content_digests
from .types import SpectralRecord, canonical_sha256
from .visuals import PublicationStyle, publication_rc_context


@dataclass(frozen=True, slots=True, kw_only=True)
class SpotCombinationSpec:
    """JSON-replayable selection bound to the admitted source content."""
    schema_version: Literal[1] = 1
    mode: Literal["sum", "mean"] = "sum"
    spot_ids: tuple[str, ...]
    source_sha256: str

    def __post_init__(self) -> None:
        if type(self.schema_version) is not int or self.schema_version != 1:
            raise ValueError("Unsupported spot combination schema_version.")
        if self.mode not in ("sum", "mean"):
            raise ValueError("Invalid spot combination mode.")
        if not isinstance(self.spot_ids, (tuple, list)) or not self.spot_ids:
            raise ValueError("spot_ids must be a nonempty sequence.")
        if any(not isinstance(spot, str) or not spot.strip() for spot in self.spot_ids):
            raise ValueError("spot_ids must contain nonempty strings.")
        if len(set(self.spot_ids)) != len(self.spot_ids):
            raise ValueError("Duplicate spot_ids.")
        object.__setattr__(self, "spot_ids", tuple(sorted(self.spot_ids)))
        if not isinstance(self.source_sha256, str) or re.fullmatch(r"[0-9a-f]{64}", self.source_sha256) is None:
            raise ValueError("Invalid source_sha256.")

    def model_dump(self, *, mode: Literal["python", "json"] = "python") -> dict[str, object]:
        if mode not in ("python", "json"):
            raise ValueError("Unsupported serialization mode.")
        return {"schema_version": self.schema_version, "mode": self.mode,
                "spot_ids": list(self.spot_ids) if mode == "json" else self.spot_ids,
                "source_sha256": self.source_sha256}

    @classmethod
    def model_validate(cls, value: object) -> SpotCombinationSpec:
        if isinstance(value, cls):
            return cls(**value.model_dump())
        if not isinstance(value, Mapping):
            raise ValueError("Spot combination spec must be an object.")
        fields = {"schema_version", "mode", "spot_ids", "source_sha256"}
        if set(value) - fields or not {"spot_ids", "source_sha256"} <= set(value):
            raise ValueError("Missing or unknown spot combination fields.")
        return cls(**value)


def spot_record_id(record: SpectralRecord) -> str:
    """Qualify the matrix spot identity with its canonical parent."""
    parent = Path(record.filepath).resolve().parent.as_posix().casefold()
    name = next(str(v).strip() for v in (record.spot_letter, record.spot_folder, Path(parent).name) if v and str(v).strip())
    return parent + "::" + unicodedata.normalize("NFC", name)


def spot_cohort_id(record: SpectralRecord) -> str:
    """Group sibling SPOT folders without changing persisted spot identities.

    This is a navigation boundary; acquisition metadata and condition coverage
    are checked separately before any spectra can be combined.
    """
    parent = Path(record.filepath).resolve().parent
    if re.fullmatch(r"spot[\s_-]*[a-z0-9]+", parent.name, flags=re.IGNORECASE):
        parent = parent.parent
    return parent.as_posix().casefold()


def _condition(record: SpectralRecord) -> tuple[str, bool, float]:
    applied = record.metadata.get("is_voltage_applied", True)
    kind = record.metadata.get("voltage_kind", "applied" if applied else "none")
    if kind not in ("applied", "ocv", "none", "unknown") or not isinstance(applied, bool) or applied != (kind == "applied") or not np.isfinite(record.voltage):
        raise ValueError(f"Invalid condition: {record.filepath}")
    return kind, applied, float(record.voltage) or 0.0


def combine_spot_records(records: Sequence[SpectralRecord], spot_ids: Collection[str], *, mode: Literal["sum", "mean"] = "sum") -> tuple[SpectralRecord, ...]:
    """Combine exactly one raw contributor per selected spot and condition."""
    if mode not in ("sum", "mean"):
        raise ValueError(f"Invalid combination mode: {mode}")
    selected = tuple(sorted(set(spot_ids)))
    catalogue = {spot_record_id(r) for r in records}
    if not selected or len(selected) != len(spot_ids) or set(selected) - catalogue:
        raise ValueError(f"Empty, duplicate or unknown spot selection: {selected}")
    members = sorted((r for r in records if spot_record_id(r) in selected), key=lambda r: (spot_record_id(r), r.filepath))
    if len({spot_cohort_id(r) for r in members}) != 1:
        raise ValueError(f"Mixed canonical parents: {selected}")
    if len({Path(r.filepath).resolve().as_posix().casefold() for r in members}) != len(members):
        raise ValueError(f"Duplicate physical source paths: {selected}")
    shared = ("sam_compound", "compound", "wavelength", "excitation_wavelength_nm", "method", "geometry", "metal_group_path", "intensity_units", "instrument_ceiling")
    for key in shared:
        if len({canonical_sha256(r.metadata.get(key)) for r in members}) > 1:
            raise ValueError(f"Conflicting acquisition metadata: {key}")
    groups: dict[tuple[str, bool, float], dict[str, SpectralRecord]] = {}
    for record in members:
        if record.metadata.get("voltage_label") == "ambiguous":
            raise ValueError(f"Ambiguous potential: {record.filepath}")
        if "spot_combination" in record.metadata:
            raise ValueError(f"Nested synthetic input: {record.filepath}")
        group = groups.setdefault(_condition(record), {})
        spot = spot_record_id(record)
        if spot in group:
            raise ValueError(f"Duplicate contributor: {spot}, {_condition(record)}")
        group[spot] = record
    results = []
    name = mode.upper() + "[" + "+".join(s.rsplit("::", 1)[1] for s in selected) + "]"
    for condition, group in sorted(groups.items()):
        if set(group) != set(selected):
            raise ValueError(f"Incomplete coverage at {condition}: missing {set(selected) - set(group)}")
        sources = [group[s] for s in selected]
        arrays = []
        attestations = []
        for source in sources:
            x, y = np.asarray(source.wavenumbers, dtype=float), np.asarray(source.intensities, dtype=float)
            if x.ndim != 1 or y.ndim != 1 or x.size != y.size or x.size < 2 or not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
                raise ValueError(f"Invalid native arrays: {source.filepath}")
            order = np.argsort(x)
            x, y = x[order], y[order]
            if np.any(np.diff(x) <= 0):
                raise ValueError(f"Duplicate native coordinates: {source.filepath}")
            arrays.append((x, y))
            path = Path(source.filepath)
            byte_digest = source.metadata.get("sha256", source.metadata.get("source_sha256"))
            if path.is_file():
                with path.open("rb") as stream:
                    byte_digest = sha256(stream.read()).hexdigest()
            attestations.append({"filepath": source.filepath, "spot_id": spot_record_id(source), "sha256": byte_digest,
                                 "content_sha256": record_content_digests([source])[0].sha256,
                                 "metadata_sha256": canonical_sha256(source.metadata),
                                 "suffix": source.suffix, "datetime": source.datetime.isoformat() if source.datetime else None})
        grid = arrays[0][0].copy()
        equal = all(np.array_equal(grid, x) for x, _ in arrays)
        if not equal:
            low, high = max(x[0] for x, _ in arrays), min(x[-1] for x, _ in arrays)
            grid = np.unique(np.concatenate([x[(x >= low) & (x <= high)] for x, _ in arrays]))
            if low >= high or grid.size < 2:
                raise ValueError(f"No common overlap at {condition}")
        values = np.stack([y if equal else np.interp(grid, x, y) for x, y in arrays])
        match mode:
            case "sum":
                combined = values.sum(axis=0)
            case "mean":
                combined = values.mean(axis=0)
            case unreachable:
                assert_never(unreachable)
        provenance = {"schema": "spot-combination/v1", "mode": mode, "basis": "raw", "member_spot_ids": list(selected),
                      "members": attestations, "condition": list(condition), "contributor_count": len(sources),
                      "grid_rule": "equal_native" if equal else "union_native_common_overlap_linear",
                      "overlap": [float(grid[0]), float(grid[-1])],
                      "grid_sha256": sha256(grid.astype("<f8").tobytes()).hexdigest(),
                      "output_sha256": sha256(combined.astype("<f8").tobytes()).hexdigest()}
        metadata = {key: deepcopy(sources[0].metadata[key]) for key in shared if key in sources[0].metadata}
        voltage_label = f"{condition[2]:.2f}V" if condition[1] else ("OCV" if condition[0] == "ocv" else "unknown")
        metadata.update(
            voltage_kind=condition[0],
            voltage_label=voltage_label,
            voltage_type="V" if condition[1] else voltage_label,
            is_voltage_applied=condition[1],
            spot_combination=provenance,
        )
        path = Path(sources[0].filepath).resolve().parent / ("__combined_" + canonical_sha256(provenance) + ".asc")
        results.append(SpectralRecord(str(path), None, condition[2], 0, name, name, grid, combined, metadata))
    return tuple(results)


def build_spot_combination_spec(records: Sequence[SpectralRecord], spot_ids: Collection[str], *, mode: Literal["sum", "mean"] = "sum") -> SpotCombinationSpec:
    """Validate the selection and bind it to source attestations for replay."""
    combined = combine_spot_records(records, spot_ids, mode=mode)
    return SpotCombinationSpec(mode=mode, spot_ids=tuple(sorted(spot_ids)), source_sha256=canonical_sha256([r.metadata["spot_combination"] for r in combined]))


def build_total_spot_sum_figure(records: Sequence[SpectralRecord], *, mode: Literal["sum", "mean"] = "sum", include_sources: bool = False, style: PublicationStyle | None = None) -> Figure:
    """Draw every raw condition total without normalization or trace caps."""
    totals = combine_spot_records(records, sorted({spot_record_id(r) for r in records}), mode=mode)
    with publication_rc_context(style or PublicationStyle(column="double")):
        figure = Figure(layout="constrained")
        axes = figure.subplots()
        applied = [r.voltage for r in totals if _condition(r)[1]]
        low, high = (min(applied), max(applied)) if applied else (0., 0.)
        for total in totals:
            kind, is_applied, voltage = _condition(total)
            color = colormaps["viridis"]((voltage - low) / (high - low) if high > low else .5) if is_applied else ("gray" if kind == "ocv" else "black")
            label = f"{voltage:g} V" if is_applied else kind.upper()
            if include_sources:
                for source in records:
                    if _condition(source) == _condition(total):
                        order = np.argsort(source.wavenumbers)
                        axes.plot(source.wavenumbers[order], source.intensities[order], color=color, linewidth=.6, alpha=.3, gid="source:" + source.filepath)
            axes.plot(total.wavenumbers, total.intensities, color=color, linewidth=1.8, linestyle="-" if is_applied else "--", label=label, gid="total:" + total.filepath)
        axes.set_xlabel("Wavenumber (cm$^{-1}$)")
        units = totals[0].metadata.get("intensity_units")
        axes.set_ylabel(f"Raw intensity {mode}" + (f" ({units})" if units else " (units unknown)"))
        axes.legend(loc="upper left", bbox_to_anchor=(1., 1.))
        return figure


def export_total_spot_sum(records: Sequence[SpectralRecord], destination_dir: str | Path, *, mode: Literal["sum", "mean"] = "sum") -> Path:
    """Export native total arrays; absent cells on different grids remain blank."""
    totals = combine_spot_records(records, sorted({spot_record_id(r) for r in records}), mode=mode)
    figure = build_total_spot_sum_figure(records, mode=mode)
    destination = Path(destination_dir)
    destination.mkdir(parents=True, exist_ok=False)
    with publication_rc_context(PublicationStyle(column="double")):
        figure.savefig(destination / "raw.png", dpi=300)
        figure.savefig(destination / "raw.pdf")
    grid = np.unique(np.concatenate([r.wavenumbers for r in totals]))
    columns = [dict(zip(r.wavenumbers, r.intensities, strict=True)) for r in totals]
    with (destination / "raw.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["wavenumber_cm-1"] + [f"{_condition(r)[0]}:{r.voltage:g}V" for r in totals])
        writer.writerows([float(x)] + [column.get(x, "") for column in columns] for x in grid)
    with (destination / "provenance.json").open("w", encoding="utf-8") as stream:
        json.dump({"mode": mode, "conditions": [r.metadata["spot_combination"] for r in totals]}, stream, indent=2, allow_nan=False)
    return destination
