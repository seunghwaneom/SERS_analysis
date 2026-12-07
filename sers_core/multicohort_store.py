"""Hash-bound descriptive comparison storage. Replay never loads spectra or fits."""

from __future__ import annotations

import hashlib
import io
import json
from dataclasses import dataclass, field, replace
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Any, Mapping

import numpy as np

from .comparison_plot_evidence import decode_comparison_plot_result, validate_comparison_plot_binding
from .multicohort_types import CohortProjection, ComparisonRequest, ItemStatus, ReferenceRow
from .scenarios import archived_analysis_plan_from_dict
from .types import AnalysisResult, ResolvedAnalysisPlan, canonical_json_bytes

COMPARISON_WINDOW_POLICY = "molecule_selected_region_intersection"
COMPARISON_WINDOW_VERSION = 1


def comparison_item_sha256(
    projection: CohortProjection | None, references: tuple[ReferenceRow, ...],
) -> str:
    return _digest(canonical_json_bytes({
        "projection": projection.to_dict() if projection is not None else None,
        "references": [row.to_dict() for row in references],
    }))


def _immutable(value: Any) -> Any:
    if isinstance(value, dict):
        return MappingProxyType({key: _immutable(item) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(_immutable(item) for item in value)
    return value


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _item_dir(item_id: str) -> str:
    # Literal cohort labels may contain characters forbidden in Windows paths.
    return hashlib.sha256(item_id.encode("utf-8")).hexdigest()


def _arrays(projection: CohortProjection) -> dict[str, np.ndarray]:
    arrays = {}
    for i, region in enumerate(projection.regions):
        for j, spot in enumerate(region.spots):
            arrays[f"r{i}_s{j}_x"] = np.asarray(spot.shape_x_cm1, dtype=np.float64)
            arrays[f"r{i}_s{j}_y"] = np.asarray(spot.shape_y, dtype=np.float64)
    return arrays


def comparison_window_conflicts(
    cohorts: Mapping[str, CohortProjection],
) -> Mapping[str, tuple[str, ...]]:
    """Flag every affected cohort when one literal molecule has unequal windows.

    Region IDs are cohort-local. Compare the exact sorted window collections,
    not IDs or approximate endpoints. No common window or new descriptor is
    derived; consumers must withhold cross-cohort C/A comparisons for flagged
    items while retaining their actual bounds and independent results.
    """
    windows_by_molecule: dict[str, set[tuple[tuple[float, float], ...]]] = {}
    for cohort in cohorts.values():
        windows = tuple(sorted(region.window_cm1 for region in cohort.regions))
        windows_by_molecule.setdefault(cohort.molecule, set()).add(windows)
    return MappingProxyType({
        item_id: ("incompatible_region_windows",)
        for item_id, cohort in cohorts.items()
        if len(windows_by_molecule[cohort.molecule]) > 1
    })


@dataclass(frozen=True, slots=True)
class StoredComparison:
    request: ComparisonRequest
    statuses: tuple[ItemStatus, ...]
    cohorts: Mapping[str, CohortProjection]
    references: Mapping[str, tuple[ReferenceRow, ...]]
    comparison_windows: Mapping[str, Mapping[str, Any]] = field(default_factory=lambda: MappingProxyType({}))
    folder_results: Mapping[str, AnalysisResult] = field(default_factory=lambda: MappingProxyType({}))
    # Ephemeral combined replay: view id -> (original package path, original id).
    # Audits remain exactly as validated in those packages, including their hashes.
    source_items: Mapping[str, tuple[str, str]] = field(default_factory=lambda: MappingProxyType({}))

    @property
    def window_policy(self) -> str:
        if self.source_items and self.comparison_windows:
            return "saved_package_windows"
        return COMPARISON_WINDOW_POLICY if self.comparison_windows else "cohort_selected_region"

    @property
    def window_conflicts(self) -> Mapping[str, tuple[str, ...]]:
        """Cross-item C/A compatibility gate; not a change to fit/item status."""
        conflicts = dict(comparison_window_conflicts(self.cohorts))
        for item_id, audit in self.comparison_windows.items():
            if audit["unavailable_reason"] is not None:
                conflicts[item_id] = (audit["unavailable_reason"],)
        return MappingProxyType(conflicts)


class ComparisonStore:
    """Single-writer store, creating a new destination and publishing items last."""

    def __init__(self, root: str | Path, request: ComparisonRequest):
        self.root = Path(root)
        self.request = request
        # Fail before writing anything when a destination already exists.
        self.root.mkdir(parents=True, exist_ok=False)
        self._index: dict[str, Any] = {
            "schema_version": 1, "request": request.to_dict(),
            "request_sha256": request.content_sha256(), "items": [],
        }
        self._publish()

    def _publish(self) -> None:
        temporary = self.root / "comparison.json.tmp"
        with temporary.open("xb") as stream:
            stream.write(canonical_json_bytes(self._index))
        temporary.replace(self.root / "comparison.json")

    def _write_item(self, status: ItemStatus, assets: Mapping[str, bytes]) -> None:
        expected = (self.request.cohorts if status.kind == "cohort" else self.request.references)
        ids = {getattr(entry, "cohort_id" if status.kind == "cohort" else "reference_id") for entry in expected}
        if status.item_id not in ids:
            raise ValueError("An item must belong to the request.")
        if any(item["status"]["item_id"] == status.item_id for item in self._index["items"]):
            raise ValueError("An item is already published.")
        directory = Path("cohorts" if status.kind == "cohort" else "references") / _item_dir(status.item_id)
        target = self.root / directory
        target.mkdir(parents=True, exist_ok=False)
        hashes = {}
        for name, data in assets.items():
            with (target / name).open("xb") as stream:
                stream.write(data)
            hashes[(directory / name).as_posix()] = _digest(data)
        self._index["items"].append({"status": status.to_dict(), "assets": hashes})
        self._publish()

    def write_cohort(
        self, projection: CohortProjection, *, plan: Mapping[str, Any] | None = None,
        admission: Mapping[str, Any] | None = None,
        comparison_window: Mapping[str, Any] | None = None,
        references: tuple[ReferenceRow, ...] = (),
        source_bindings: tuple[tuple[str, str], ...] | None = None,
        gallery_evidence: bytes | None = None,
    ) -> None:
        buffer = io.BytesIO()
        np.savez_compressed(buffer, allow_pickle=False, **_arrays(projection))
        assets = {"analysis-summary.json": projection.canonical_json(), "display-arrays.npz": buffer.getvalue()}
        if gallery_evidence is not None:
            validate_comparison_plot_binding(decode_comparison_plot_result(gallery_evidence), projection, plan)
            assets["gallery-result.json"] = gallery_evidence
        if plan is not None:
            assets["analysis-plan.json"] = canonical_json_bytes(plan)
        if admission is not None:
            assets["admission.json"] = canonical_json_bytes(admission)
        if source_bindings is not None:
            assets["source-bindings.json"] = canonical_json_bytes([list(binding) for binding in source_bindings])
        if comparison_window is not None:
            assets["comparison-window.json"] = canonical_json_bytes(comparison_window)
            assets["reference-summary.json"] = canonical_json_bytes([row.to_dict() for row in references])
        self._write_item(ItemStatus(projection.cohort_id, "cohort", "resolved"), assets)

    def write_references(
        self, owner_id: str, rows: tuple[ReferenceRow, ...], *,
        comparison_window: Mapping[str, Any] | None = None,
        plan: Mapping[str, Any] | None = None,
        admission: Mapping[str, Any] | None = None,
        source_bindings: tuple[tuple[str, str], ...] | None = None,
    ) -> None:
        if any(row.owner_id != owner_id for row in rows):
            raise ValueError("Reference rows must belong to their stored item.")
        assets = {"summary.json": canonical_json_bytes([row.to_dict() for row in rows])}
        if comparison_window is not None:
            assets["comparison-window.json"] = canonical_json_bytes(comparison_window)
        if plan is not None:
            assets["analysis-plan.json"] = canonical_json_bytes(plan)
        if admission is not None:
            assets["admission.json"] = canonical_json_bytes(admission)
        if source_bindings is not None:
            assets["source-bindings.json"] = canonical_json_bytes([list(binding) for binding in source_bindings])
        self._write_item(ItemStatus(owner_id, "reference", "resolved"), assets)

    def write_status(self, status: ItemStatus, *, draft: Mapping[str, Any] | None = None) -> None:
        if status.state == "resolved":
            raise ValueError("Resolved items require a projection.")
        self._write_item(status, {"draft.json": canonical_json_bytes(draft)} if draft is not None else {})


def _asset(root: Path, relative: str, digest: str) -> bytes:
    parts = PurePosixPath(relative)
    if parts.is_absolute() or "\\" in relative or any(p in ("..", ".") for p in parts.parts):
        raise ValueError("Unsafe comparison asset path.")
    path = root
    for part in parts.parts:
        path = path / part
        if path.is_symlink() or path.is_junction():
            raise ValueError("Linked comparison assets are not permitted.")
    data = path.read_bytes()
    if _digest(data) != digest:
        raise ValueError(f"Comparison asset hash mismatch: {relative}")
    return data


def load_comparison(root: str | Path) -> StoredComparison:
    """Replay checked JSON/arrays only; raw files and fitting are never consulted."""
    root = Path(root)
    index = json.loads((root / "comparison.json").read_bytes())
    if index["schema_version"] != 1:
        raise ValueError("Unsupported comparison store schema.")
    request = ComparisonRequest.from_dict(index["request"])
    if request.content_sha256() != index["request_sha256"]:
        raise ValueError("Comparison request hash mismatch.")
    statuses = []
    cohorts = {}
    references = {}
    audits = {}
    item_projections = {}
    evidence = {}
    folder_results = {}
    for item in index["items"]:
        status = ItemStatus.from_dict(item["status"])
        if status.item_id in {s.item_id for s in statuses}:
            raise ValueError("Duplicate stored item.")
        expected = request.cohorts if status.kind == "cohort" else request.references
        if status.item_id not in {getattr(e, "cohort_id" if status.kind == "cohort" else "reference_id") for e in expected}:
            raise ValueError("Stored item is outside the request.")
        prefix = ("cohorts" if status.kind == "cohort" else "references") + "/" + _item_dir(status.item_id) + "/"
        if any(not name.startswith(prefix) for name in item["assets"]):
            raise ValueError("Comparison asset belongs to another item.")
        assets = {Path(name).name: _asset(root, name, digest) for name, digest in item["assets"].items()}
        evidence[status.item_id] = {
            name: json.loads(assets[name]) for name in (
                "analysis-plan.json", "admission.json", "source-bindings.json",
            ) if name in assets
        }
        projection = None
        rows = ()
        if status.state == "resolved" and status.kind == "cohort":
            projection = CohortProjection.from_json(assets["analysis-summary.json"])
            entry = next(e for e in request.cohorts if e.cohort_id == status.item_id)
            if (projection.cohort_id, projection.molecule, projection.metal_folder_label, projection.date) != (
                entry.cohort_id, entry.molecule, entry.metal_folder_label, entry.date,
            ) or set(projection.source_record_ids) != set(entry.member_paths):
                raise ValueError("Stored projection identity differs from the request.")
            with np.load(io.BytesIO(assets["display-arrays.npz"]), allow_pickle=False) as arrays:
                expected_arrays = _arrays(projection)
                if set(arrays.files) != set(expected_arrays) or any(
                    arrays[key].dtype != value.dtype or arrays[key].shape != value.shape
                    or arrays[key].tobytes() != value.tobytes() for key, value in expected_arrays.items()
                ):
                    raise ValueError("Display arrays differ from the bound projection.")
            cohorts[status.item_id] = projection
            if "gallery-result.json" in assets:
                result = decode_comparison_plot_result(assets["gallery-result.json"])
                validate_comparison_plot_binding(result, projection, evidence[status.item_id].get("analysis-plan.json"))
                folder_results[status.item_id] = result
            if "reference-summary.json" in assets:
                rows = tuple(ReferenceRow.from_dict(row) for row in json.loads(assets["reference-summary.json"]))
        elif status.state == "resolved":
            rows = tuple(ReferenceRow.from_dict(row) for row in json.loads(assets["summary.json"]))
            if any(row.owner_id != status.item_id for row in rows):
                raise ValueError("Reference owner differs from stored item.")
            references[status.item_id] = rows
        if "gallery-result.json" in assets and status.item_id not in folder_results:
            raise ValueError("Only resolved cohorts carry gallery evidence.")
        if "comparison-window.json" in assets:
            if status.state != "resolved":
                raise ValueError("Only resolved items carry a comparison window audit.")
            audit = json.loads(assets["comparison-window.json"])
            if audit["projection_sha256"] != comparison_item_sha256(projection, rows):
                raise ValueError("Comparison window projection identity mismatch.")
            audits[status.item_id] = audit
        item_projections[status.item_id] = (projection, rows)
        statuses.append(status)
    order = [e.cohort_id for e in request.cohorts] + [e.reference_id for e in request.references]
    statuses.sort(key=lambda s: order.index(s.item_id))
    _validate_window_audits(request, tuple(statuses), audits, item_projections, evidence)
    return StoredComparison(request, tuple(statuses), MappingProxyType(cohorts), MappingProxyType(references),
                            _immutable(audits), MappingProxyType(folder_results))


def _validate_window_audits(request, statuses, audits, projections, evidence) -> None:
    entries = {e.cohort_id: e for e in request.cohorts}
    entries.update({e.reference_id: e for e in request.references})
    states = {status.item_id: status.state for status in statuses}
    for entry in request.references:
        if (
            entry.in_cohort_id in audits and states.get(entry.reference_id) == "resolved"
            and entry.reference_id not in audits
        ):
            raise ValueError("Resolved in-cohort reference is missing its parent-bound window audit.")
    plans = {}
    sources = {}
    for item_id in audits:
        if getattr(entries[item_id], "in_cohort_id", None) is not None:
            continue
        saved = evidence[item_id]
        if "analysis-plan.json" not in saved or "source-bindings.json" not in saved:
            raise ValueError("Comparison window requires saved plan and source evidence.")
        plan = archived_analysis_plan_from_dict(saved["analysis-plan.json"])
        if not isinstance(plan, ResolvedAnalysisPlan):
            raise ValueError("Comparison window requires a resolved saved plan.")
        plans[item_id] = plan
        bindings = saved["source-bindings.json"]
        if not isinstance(bindings, list) or any(
            not isinstance(binding, list) or len(binding) != 2
            or not isinstance(binding[0], str) or not isinstance(binding[1], str)
            or len(binding[1]) != 64 or any(c not in "0123456789abcdef" for c in binding[1])
            for binding in bindings
        ):
            raise ValueError("Invalid comparison source evidence.")
        by_record = dict(bindings)
        if len(by_record) != len(bindings) or not by_record or not set(by_record) <= set(entries[item_id].member_paths):
            raise ValueError("Comparison source evidence differs from request membership.")
        sources[item_id] = bindings
        admitted = saved.get("admission.json", {}).get("admitted")
        if admitted is not None and (
            len(admitted) != len(by_record)
            or {row["record_id"]: row["raw_sha256"] for row in admitted} != by_record
        ):
            raise ValueError("Comparison source evidence differs from admitted records.")
        projection, rows = projections[item_id]
        region_ids = [region.region_id for region in plan.selected_regions]
        if projection is not None and (
            projection.plan_sha256 != plan.content_sha256
            or [region.region_id for region in projection.regions] != region_ids
            or list(zip(projection.source_record_ids, projection.source_raw_sha256, strict=True))
            != [tuple(binding) for binding in bindings]
        ):
            raise ValueError("Comparison projection source or plan identity mismatch.")
        if any(
            row.owner_id != item_id or by_record.get(row.record_id) != row.raw_sha256
            or row.region_id not in region_ids
            for row in rows
        ):
            raise ValueError("Comparison reference source identity mismatch.")
    for item_id, audit in audits.items():
        if (
            audit["policy"] != COMPARISON_WINDOW_POLICY
            or audit["schema_version"] != COMPARISON_WINDOW_VERSION
            or audit["item_id"] != item_id or audit["molecule"] != entries[item_id].molecule
        ):
            raise ValueError("Comparison window policy or item identity mismatch.")
        parent_id = getattr(entries[item_id], "in_cohort_id", None)
        if parent_id is not None:
            if states.get(parent_id) != "resolved" or parent_id not in plans:
                raise ValueError("In-cohort reference requires resolved, bound parent evidence.")
            expected_rows = tuple(
                replace(row, owner_id=item_id) for row in projections[parent_id][1]
                if row.record_id in entries[item_id].member_paths
            )
            if projections[item_id][1] != expected_rows:
                raise ValueError("In-cohort reference rows differ from the requested parent reference rows.")
        contributors = audit["contributors"]
        originals = audit["original_windows"]
        if len(set(contributors)) != len(contributors) or contributors != [o["item_id"] for o in originals]:
            raise ValueError("Comparison window contributors mismatch.")
        expected, excluded = [], []
        for owner, entry in entries.items():
            if entry.molecule != audit["molecule"] or getattr(entry, "in_cohort_id", None) is not None:
                continue
            state = states.get(owner)
            if state is None or state == "pending":
                raise ValueError("Comparison window requires terminal participant evidence.")
            if owner in audits:
                expected.append(owner)
                continue
            if state == "resolved":
                projection, rows = projections[owner]
                saved = evidence[owner]
                if (
                    projection is not None or rows or "analysis-plan.json" in saved
                    or saved.get("source-bindings.json")
                    or saved.get("admission.json", {}).get("admitted") != []
                ):
                    raise ValueError("Resolved comparison participant is missing its window audit.")
            excluded.append({
                "item_id": owner, "state": state,
                "reason": "no_selected_region" if state == "resolved" else state,
            })
        if contributors != expected:
            raise ValueError("Comparison window contributor set is incomplete.")
        if audit["excluded_items"] != excluded:
            raise ValueError("Comparison window excluded items contradict published membership or state.")
        all_bounds = []
        for original in originals:
            owner = original["item_id"]
            if (
                owner not in entries or states.get(owner) != "resolved"
                or entries[owner].molecule != audit["molecule"]
                or (hasattr(entries[owner], "in_cohort_id") and entries[owner].in_cohort_id is not None)
            ):
                raise ValueError("Invalid comparison window contributor.")
            for region in original["regions"]:
                bounds = region["bounds_cm1"]
                if len(bounds) != 2 or not all(np.isfinite(bounds)) or not bounds[0] < bounds[1]:
                    raise ValueError("Invalid original comparison bounds.")
                all_bounds.append(bounds)
            digest = original["input_sha256"]
            if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
                raise ValueError("Invalid descriptor input identity.")
            if (
                original["plan_sha256"] != plans[owner].content_sha256
                or original["source_bindings"] != [
                    {"record_id": path, "raw_sha256": raw} for path, raw in sources[owner]
                ]
            ):
                raise ValueError("Comparison window source or plan identity mismatch.")
            if original["regions"] != [
                {"region_id": region.region_id, "bounds_cm1": list(region.bounds_cm1)}
                for region in plans[owner].selected_regions
            ]:
                raise ValueError("Comparison window original regions differ from the saved resolved plan.")
        intersection = [max(b[0] for b in all_bounds), min(b[1] for b in all_bounds)] if all_bounds else None
        reason = (
            "no_selected_region" if not originals else
            "unmatched_multiple_regions" if any(len(o["regions"]) != 1 for o in originals) else
            "empty_intersection" if intersection is not None and intersection[0] >= intersection[1] else None
        )
        common = intersection if reason is None else None
        if (audit["intersection_bounds_cm1"], audit["common_bounds_cm1"], audit["unavailable_reason"]) != (
            intersection, common, reason,
        ):
            raise ValueError("Comparison window intersection mismatch.")
        input_owner = audit["input_owner_id"]
        if input_owner != (getattr(entries[item_id], "in_cohort_id", None) or item_id):
            raise ValueError("Comparison window input owner mismatch.")
        original = next((o for o in originals if o["item_id"] == input_owner), None)
        if original is None or original["input_sha256"] != audit["input_sha256"]:
            raise ValueError("Comparison window input identity mismatch.")
        if any(
            other["original_windows"] != originals or other["excluded_items"] != audit["excluded_items"]
            for other in audits.values() if other["molecule"] == audit["molecule"]
        ):
            raise ValueError("Comparison window molecule audit mismatch.")
        projection, rows = projections[item_id]
        if common is not None and projection is not None and any(
            tuple(common) != region.window_cm1 for region in projection.regions
        ):
            raise ValueError("Projection does not use the audited comparison bounds.")
        if reason is not None and (
            any(row.c_cm1 is not None or row.a is not None or row.a_rel is not None for row in rows)
            or (projection is not None and any(
                row.c_cm1 is not None or row.a is not None or row.a_rel is not None
                for region in projection.regions for spot in region.spots for row in spot.observables
            ))
        ):
            raise ValueError("Unavailable comparison window contains descriptors.")
