from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from hashlib import sha256
import json
from math import isfinite
import re
from types import MappingProxyType

import numpy as np


SCHEMA_VERSION = "sers-publication-provenance/v1"
_ROOTS = frozenset({
    "raw_spectrum", "experiment", "frozen_protocol", "analysis_code",
    "solver_settings", "environment", "figure_style", "external_evidence",
})
_ANALYSIS_INPUTS = {"frozen_protocol", "analysis_code", "solver_settings", "environment"}
_ESTIMATES = {"center_estimate", "slope_estimate", "delta_center", "aggregate_summary"}
_PARENTS = {
    **{kind: set() for kind in _ROOTS},
    "native_grid": {"raw_spectrum"},
    "validation_corpus": {"frozen_protocol", "native_grid"},
    "preprocessing_run": _ANALYSIS_INPUTS | {"raw_spectrum", "native_grid", "experiment"},
    "fit_run": _ANALYSIS_INPUTS | {"raw_spectrum", "native_grid", "experiment", "preprocessing_run"},
    "covariance": {"fit_run", "center_estimate"},
    "center_estimate": {"fit_run", "covariance", "experiment"},
    "slope_estimate": {"center_estimate", "covariance", "frozen_protocol", "experiment"},
    "delta_center": {"center_estimate", "covariance", "frozen_protocol", "experiment"},
    "aggregate_summary": {"slope_estimate", "covariance", "experiment", "uncertainty"},
    "uncertainty": _ESTIMATES | {"covariance", "frozen_protocol", "validation", "experiment"},
    "validation": _ANALYSIS_INPUTS | {"validation_corpus", "fit_run", "experiment"},
    "exact_table": _ESTIMATES | {"uncertainty", "validation", "raw_spectrum", "native_grid", "preprocessing_run", "fit_run"},
    "claim": {"exact_table", "validation", "experiment", "external_evidence"},
    "figure_panel": {"exact_table", "claim", "figure_style"},
}
_REQUIRED_PARENTS = {
    "native_grid": {"raw_spectrum"},
    "validation_corpus": {"frozen_protocol", "native_grid"},
    "preprocessing_run": _ANALYSIS_INPUTS | {"raw_spectrum", "native_grid", "experiment"},
    "fit_run": _ANALYSIS_INPUTS | {"raw_spectrum", "native_grid", "experiment"},
    "covariance": set(),
    "center_estimate": {"fit_run", "covariance"},
    "slope_estimate": {"center_estimate", "covariance", "frozen_protocol"},
    "delta_center": {"center_estimate", "covariance"},
    "aggregate_summary": {"slope_estimate"},
    "uncertainty": {"frozen_protocol"},
    "validation": _ANALYSIS_INPUTS | {"validation_corpus"},
    "exact_table": set(),
    "claim": {"exact_table"},
    "figure_panel": {"exact_table", "claim", "figure_style"},
}


def _plain(value: object) -> object:
    if isinstance(value, Mapping):
        if any(not isinstance(key, str) for key in value):
            raise ValueError("Provenance object keys must be strings.")
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float) and isfinite(value):
        return value
    raise ValueError("Provenance values must be finite JSON values.")


def canonical_json_bytes(value: object) -> bytes:
    return json.dumps(_plain(value), sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def _freeze(value: object) -> object:
    if isinstance(value, dict):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(_freeze(item) for item in value)
    return value


def _sha(value: object, name: str) -> None:
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ValueError(f"{name} must be a full lowercase SHA256 digest.")


def _ids(value: object, name: str, *, empty: bool = False) -> tuple[str, ...]:
    if not isinstance(value, (tuple, list)) or (not empty and not value):
        raise ValueError(f"{name} must be an ordered sequence.")
    if any(not isinstance(item, str) or not item.strip() for item in value):
        raise ValueError(f"{name} requires nonempty complete identifiers.")
    if len(set(value)) != len(value):
        raise ValueError(f"{name} contains duplicate identifiers.")
    return tuple(value)


def _center_axes(value: object) -> tuple[tuple[str, ...], ...]:
    if not isinstance(value, tuple) or not value:
        raise ValueError("Center covariance requires its full ordered axis identities.")
    for axis in value:
        if not isinstance(axis, tuple) or len(axis) != 6 or any(not isinstance(part, str) or not part.strip() for part in axis):
            raise ValueError("Center covariance requires complete six-part axis identities.")
        _sha(axis[0], "center axis matrix ID")
        try:
            voltage = float.fromhex(axis[2])
        except ValueError as exc:
            raise ValueError("Center axis voltage must be an exact finite float hex string.") from exc
        if not isfinite(voltage) or voltage.hex() != axis[2]:
            raise ValueError("Center axis voltage must be an exact finite float hex string.")
    if len(set(value)) != len(value):
        raise ValueError("Duplicate center covariance axes.")
    return value


def source_document_hashes(data: bytes) -> dict[str, object]:
    if not isinstance(data, bytes):
        raise ValueError("Source documents must be supplied as exact bytes.")
    text = data.decode("utf-8").replace("\r\n", "\n").replace("\r", "\n")
    return {"raw_sha256": sha256(data).hexdigest(), "byte_size": len(data),
            "normalized_text_sha256": sha256(text.encode("utf-8")).hexdigest()}


@dataclass(frozen=True, slots=True)
class ProvenanceNode:
    kind: str
    payload: Mapping[str, object]
    parent_ids: tuple[str, ...] = ()
    status: str = "available"
    reason_codes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.kind, str) or self.kind not in _PARENTS or not isinstance(self.payload, Mapping):
            raise ValueError("Unknown provenance node kind or non-object payload.")
        if not isinstance(self.status, str) or self.status not in {"available", "unavailable", "unsupported", "stale", "invalid"}:
            raise ValueError("Unknown provenance node status.")
        parents = _ids(self.parent_ids, "parent_ids", empty=True)
        for identity in parents:
            _sha(identity, "parent ID")
        reasons = _ids(self.reason_codes, "reason_codes", empty=True)
        if self.status != "available" and not reasons:
            raise ValueError("Unavailable, unsupported, stale, or invalid nodes need reason codes.")
        object.__setattr__(self, "parent_ids", parents)
        object.__setattr__(self, "reason_codes", reasons)
        object.__setattr__(self, "payload", _freeze(_plain(self.payload)))
        _validate_payload(self)

    @property
    def content_sha256(self) -> str:
        return sha256(canonical_json_bytes(self.payload)).hexdigest()

    @property
    def node_id(self) -> str:
        return sha256(canonical_json_bytes({
            "schema_version": SCHEMA_VERSION, "kind": self.kind,
            "content_sha256": self.content_sha256, "parent_ids": self.parent_ids,
        })).hexdigest()

    def to_dict(self) -> dict[str, object]:
        return {"node_id": self.node_id, "kind": self.kind, "schema_version": SCHEMA_VERSION,
                "content_sha256": self.content_sha256, "parent_ids": list(self.parent_ids),
                "status": self.status, "reason_codes": list(self.reason_codes),
                "payload": _plain(self.payload)}

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> ProvenanceNode:
        keys = {"node_id", "kind", "schema_version", "content_sha256", "parent_ids",
                "status", "reason_codes", "payload"}
        if not isinstance(value, Mapping) or set(value) != keys or value["schema_version"] != SCHEMA_VERSION:
            raise ValueError("Unsupported or malformed provenance node schema.")
        if not isinstance(value["parent_ids"], list) or not isinstance(value["reason_codes"], list):
            raise ValueError("Serialized node identifiers and reasons must be JSON arrays.")
        node = cls(value["kind"], value["payload"], value["parent_ids"],
                   value["status"], value["reason_codes"])
        if node.node_id != value["node_id"] or node.content_sha256 != value["content_sha256"]:
            raise ValueError("Provenance node hash mismatch.")
        return node


def byte_source(kind: str, data: bytes, *, attributes: Mapping[str, object] | None = None,
                parent_ids: Sequence[str] = (), text_document: bool = False) -> ProvenanceNode:
    if not isinstance(data, bytes):
        raise ValueError("Byte sources require exact bytes.")
    payload = dict(attributes or {})
    hashes = source_document_hashes(data) if text_document else {
        "raw_sha256": sha256(data).hexdigest(), "byte_size": len(data)}
    if set(payload) & set(hashes):
        raise ValueError("Source hash fields are computed from bytes, not supplied as attributes.")
    payload.update(hashes)
    return ProvenanceNode(kind, payload, tuple(parent_ids))


def analysis_node(kind: str, payload: Mapping[str, object],
                  parents: Sequence[ProvenanceNode], **state: object) -> ProvenanceNode:
    if kind not in {"fit_run", "validation", "preprocessing_run"}:
        raise ValueError("Analysis bindings require a fit, preprocessing, or validation producer.")
    by_kind = {node.kind: node for node in parents if node.kind in _ANALYSIS_INPUTS}
    if set(by_kind) != _ANALYSIS_INPUTS:
        raise ValueError("Analysis requires protocol, code, solver, and environment sources.")
    bindings = {"analysis_code_digest": by_kind["analysis_code"].payload["raw_sha256"],
                "solver_settings_id": by_kind["solver_settings"].node_id,
                "environment_id": by_kind["environment"].node_id,
                "protocol_node_id": by_kind["frozen_protocol"].node_id}
    if any(key in payload and payload[key] != value for key, value in bindings.items()):
        raise ValueError("Analysis binding conflicts with supplied parents.")
    return ProvenanceNode(kind, {**payload, **bindings}, tuple(node.node_id for node in parents), **state)


def _validate_preprocessing_payload(data: Mapping[str, object]) -> None:
    from .preprocess import (
        ENDPOINT_LEVELING_ALGORITHM, FULL_RANGE_PREPROCESSING_ORDER,
        FULL_RANGE_PREPROCESSING_SCHEMA,
    )

    _ids([data.get("run_id")], "preprocessing run_id")
    declarations = {
        "array_encoding": "float64 little endian; sorted full native grid",
        "verification": "exact deterministic full-batch replay against retained working arrays",
        "verification_scope": "internal_consistency",
        "baseline_context_scope": "retained fit arrays separately checked; baseline not re-estimated",
        "primary_source_attestation": "unchanged_by_preprocessing_replay",
    }
    if any(data.get(key) != value for key, value in declarations.items()):
        raise ValueError("Preprocessing requires its explicit replay and source-attestation scope.")
    settings = data.get("settings")
    if (not isinstance(settings, Mapping)
            or settings.get("schema") != FULL_RANGE_PREPROCESSING_SCHEMA
            or settings.get("normalization") not in {"none", "minmax", "background_match"}
            or settings.get("processing_order") != FULL_RANGE_PREPROCESSING_ORDER):
        raise ValueError("Preprocessing requires complete supported ordered settings.")
    despike, leveling = settings.get("despike"), settings.get("endpoint_leveling")
    if not isinstance(despike, Mapping) or not isinstance(leveling, Mapping):
        raise ValueError("Preprocessing requires both stage settings.")
    positive = lambda value: type(value) in {int, float} and value > 0
    if (type(despike.get("enabled")) is not bool
            or type(despike.get("max_passes")) is not int or despike["max_passes"] < 1
            or not positive(despike.get("threshold")) or not positive(despike.get("max_width_cm1"))
            or type(leveling.get("enabled")) is not bool
            or not positive(leveling.get("fraction")) or leveling["fraction"] > .25
            or leveling.get("algorithm") != ENDPOINT_LEVELING_ALGORITHM
            or leveling.get("anchor") != "full_range_midpoint" or leveling.get("intensity_units") != "native"):
        raise ValueError("Preprocessing stage settings are incomplete or invalid.")
    evidence = data.get("ordered_record_evidence")
    if (not isinstance(evidence, tuple) or len(evidence) != len(data["record_ids"])
            or any(not isinstance(item, Mapping) for item in evidence)
            or tuple(item.get("record_id") for item in evidence) != data["record_ids"]):
        raise ValueError("Preprocessing evidence must follow the complete ordered record identities.")
    for item in evidence:
        count = item.get("working_sample_count")
        if type(count) is not int or count < 2:
            raise ValueError("Preprocessing requires a valid working sample count.")
        for key in ("working_grid_sha256", "working_intensity_sha256"):
            _sha(item.get(key), key)
        audits = item.get("audits")
        if (not isinstance(audits, Mapping)
                or not {"despike", "endpoint_leveling", "normalization",
                        "background_match_method", "background_match_peak_intervals"} <= audits.keys()
                or not isinstance(audits["normalization"], str) or not audits["normalization"]):
            raise ValueError("Preprocessing requires complete retained stage audits.")
        spike_audit, level_audit = audits["despike"], audits["endpoint_leveling"]
        if not isinstance(spike_audit, Mapping) or not isinstance(level_audit, Mapping):
            raise ValueError("Preprocessing stage audits must be objects.")
        if (any(spike_audit.get(key) != despike[key] for key in ("enabled", "threshold", "max_passes", "max_width_cm1"))
                or any(level_audit.get(key) != leveling[key] for key in ("enabled", "fraction", "algorithm"))
                or type(spike_audit.get("enabled")) is not bool or type(level_audit.get("enabled")) is not bool
                or spike_audit.get("index_space") != "sorted_full_spectrum"
                or level_audit.get("schema") != "nir-endpoint-leveling-audit/v1"
                or level_audit.get("index_space") != "sorted_full_native_spectrum"
                or type(level_audit.get("source_sample_count")) is not int
                or level_audit["source_sample_count"] != count
                or level_audit.get("processing_order") != FULL_RANGE_PREPROCESSING_ORDER[:3]):
            raise ValueError("Preprocessing audit differs from its stage settings or working basis.")
        for audit in (spike_audit, level_audit):
            for key in ("input_sha256", "output_sha256"):
                _sha(audit.get(key), "preprocessing stage " + key)
            if audit["enabled"] is False and audit["input_sha256"] != audit["output_sha256"]:
                raise ValueError("Disabled preprocessing stages cannot change their source hash.")
        if spike_audit["output_sha256"] != level_audit["input_sha256"]:
            raise ValueError("Preprocessing stage hashes must form an ordered source chain.")
        for key in ("candidate_indices", "corrected_indices", "rejected_indices"):
            indices = spike_audit.get(key)
            if (not isinstance(indices, tuple) or any(type(index) is not int or not 0 <= index < count for index in indices)
                    or tuple(sorted(set(indices))) != indices):
                raise ValueError("Preprocessing spike audit indices must use its complete working basis.")
        for side in ("left_support", "right_support"):
            support = level_audit.get(side)
            indices = support.get("indices") if isinstance(support, Mapping) else None
            if (not isinstance(indices, tuple) or not indices
                    or any(type(index) is not int or not 0 <= index < count for index in indices)
                    or tuple(sorted(set(indices))) != indices
                    or type(support.get("count")) is not int or support["count"] != len(indices)):
                raise ValueError("Preprocessing endpoint support must match its working basis.")


def _validate_payload(node: ProvenanceNode) -> None:
    data, kind = node.payload, node.kind
    if kind in _ROOTS | {"native_grid", "validation_corpus"}:
        _sha(data.get("raw_sha256"), "raw_sha256")
        size = data.get("byte_size")
        if isinstance(size, bool) or not isinstance(size, int) or size < 0:
            raise ValueError("Byte sources require a nonnegative integer byte_size.")
        if "normalized_text_sha256" in data:
            if kind == "raw_spectrum":
                raise ValueError("Raw spectra must not use text normalization.")
            _sha(data["normalized_text_sha256"], "normalized_text_sha256")
    if kind in {"raw_spectrum", "native_grid"}:
        _ids([data.get("record_id")], "record_id")
    if kind == "native_grid":
        count = data.get("sample_count")
        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            raise ValueError("Native grids require a positive sample_count.")
    if kind == "validation_corpus" and data.get("split") not in {"development", "validation"}:
        raise ValueError("Validation corpus requires an explicit development or validation split.")
    if kind in {"preprocessing_run", "fit_run", "center_estimate", "slope_estimate", "delta_center", "exact_table", "figure_panel"}:
        _ids(data.get("record_ids"), "record_ids")
    if kind == "preprocessing_run":
        _validate_preprocessing_payload(data)
    if kind in _ESTIMATES | {"uncertainty"}:
        _sha(data.get("estimate_id"), "estimate_id")
    if kind == "aggregate_summary":
        from .publication_aggregation import AggregateProvenance
        AggregateProvenance.from_dict(_plain(data.get("aggregation")))
    if kind in {"center_estimate", "slope_estimate", "delta_center"}:
        _ids([data.get("component_id"), data.get("center_definition")], "component and center definition")
        if "row_identity" in data:
            row = data["row_identity"]
            if not isinstance(row, tuple) or len(row) != 6 or any(not isinstance(part, str) or not part.strip() for part in row):
                raise ValueError("Estimate slope row requires its full six-part identity.")
            _sha(row[1], "estimate slope row matrix ID")
            if row[4] != data["component_id"]:
                raise ValueError("Estimate slope row changes its component identity.")
    if kind in {"fit_run", "validation", "preprocessing_run"}:
        for key in ("analysis_code_digest", "solver_settings_id", "environment_id", "protocol_node_id"):
            _sha(data.get(key), key)
    if kind == "fit_run" and "center_axis_order" in data:
        _center_axes(data["center_axis_order"])
    if kind == "covariance":
        members = data.get("ordered_member_ids")
        if not isinstance(members, tuple) or not members:
            raise ValueError("Covariance requires its ordered member basis.")
        if data.get("basis_kind") == "record":
            _ids(members, "ordered_member_ids")
        elif data.get("basis_kind") == "center":
            _center_axes(members)
        elif data.get("basis_kind") == "slope":
            for member in members:
                if not isinstance(member, tuple) or len(member) != 6:
                    raise ValueError("Slope covariance requires full six-part row identities.")
                if any(not isinstance(part, str) or not part.strip() for part in member):
                    raise ValueError("Slope row identity parts must be nonempty strings.")
                _sha(member[1], "slope row matrix ID")
            if len(set(members)) != len(members):
                raise ValueError("Duplicate slope covariance members.")
        else:
            raise ValueError("Covariance basis_kind must be record, center, or slope.")
        values = data.get("values")
        if values is None:
            if node.status == "available" or not data.get("unavailable_reason"):
                raise ValueError("Missing covariance must be unavailable with a reason.")
        else:
            if not isinstance(values, tuple) or any(not isinstance(row, tuple) for row in values):
                raise ValueError("Covariance values must be a numerical matrix.")
            if any(isinstance(value, bool) or not isinstance(value, (int, float)) for row in values for value in row):
                raise ValueError("Covariance entries must be finite real numbers.")
            matrix = np.asarray(values, dtype=float)
            if matrix.shape != (len(members), len(members)) or not np.isfinite(matrix).all():
                raise ValueError("Covariance dimensions must match its complete ordered basis.")
            if not np.allclose(matrix, matrix.T, rtol=1e-12, atol=1e-14):
                raise ValueError("Covariance must be symmetric.")
            scale = max(float(np.max(np.abs(matrix))), np.finfo(float).tiny)
            if np.linalg.eigvalsh(matrix).min() < -1e-12 * scale:
                raise ValueError("Covariance must be positive semidefinite.")
    if kind in {"exact_table", "figure_panel"}:
        for identity in _ids(data.get("estimate_ids"), "estimate_ids", empty=True):
            _sha(identity, "table/panel estimate ID")
    if kind == "exact_table":
        _sha(data.get("table_sha256"), "table_sha256")
    if kind == "figure_panel":
        _ids([data.get("panel_id")], "panel_id")
    if kind == "claim" and data.get("claim_type") not in {"empirical", "experimental", "mechanistic"}:
        raise ValueError("Unknown claim type.")
    if kind == "uncertainty" and node.status == "available":
        interval, level = data.get("interval"), data.get("interval_level")
        if (not isinstance(interval, tuple) or len(interval) != 2
                or any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in interval)
                or interval[0] > interval[1]):
            raise ValueError("Available uncertainty requires a finite ordered interval.")
        if isinstance(level, bool) or not isinstance(level, (int, float)) or not 0 < level < 1:
            raise ValueError("Available uncertainty requires a confidence level between zero and one.")


@dataclass(frozen=True, slots=True)
class ProvenanceGraph:
    nodes: tuple[ProvenanceNode, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.nodes, (list, tuple)) or not self.nodes:
            raise ValueError("A provenance graph requires nodes.")
        if any(not isinstance(node, ProvenanceNode) for node in self.nodes):
            raise ValueError("Graph nodes must be ProvenanceNode instances.")
        object.__setattr__(self, "nodes", tuple(self.nodes))
        self.validate()

    @property
    def by_id(self) -> Mapping[str, ProvenanceNode]:
        return MappingProxyType({node.node_id: node for node in self.nodes})

    @property
    def graph_id(self) -> str:
        return sha256(canonical_json_bytes([node.to_dict() for node in self.nodes])).hexdigest()

    def to_dict(self) -> dict[str, object]:
        return {"schema_version": SCHEMA_VERSION, "graph_id": self.graph_id,
                "verification_scope": "internal_consistency",
                "nodes": [node.to_dict() for node in self.nodes]}

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> ProvenanceGraph:
        if not isinstance(value, Mapping) or set(value) != {"schema_version", "graph_id", "verification_scope", "nodes"}:
            raise ValueError("Malformed provenance graph schema.")
        if value["schema_version"] != SCHEMA_VERSION or value["verification_scope"] != "internal_consistency":
            raise ValueError("Unsupported provenance graph schema or verification scope.")
        if not isinstance(value["nodes"], list):
            raise ValueError("Serialized graph nodes must be a JSON array.")
        graph = cls(tuple(ProvenanceNode.from_dict(node) for node in value["nodes"]))
        if graph.graph_id != value["graph_id"]:
            raise ValueError("Provenance graph hash mismatch.")
        return graph

    def ancestors(self, node_id: str) -> tuple[ProvenanceNode, ...]:
        by_id = self.by_id
        if node_id not in by_id:
            raise ValueError("Unknown provenance node.")
        found, pending = set(), list(by_id[node_id].parent_ids)
        while pending:
            parent = pending.pop()
            if parent not in found:
                found.add(parent)
                pending.extend(by_id[parent].parent_ids)
        return tuple(node for node in self.nodes if node.node_id in found)

    def validate(self) -> None:
        by_id = self.by_id
        if len(by_id) != len(self.nodes):
            raise ValueError("Duplicate provenance node IDs.")
        for kinds, field in (({"raw_spectrum"}, "record_id"), (_ESTIMATES, "estimate_id"), ({"figure_panel"}, "panel_id")):
            identities = [node.payload[field] for node in self.nodes if node.kind in kinds]
            if len(set(identities)) != len(identities):
                raise ValueError(f"Duplicate semantic {field} in its graph scope.")
        done, active = set(), set()

        def visit(identity: str) -> None:
            if identity in active:
                raise ValueError("Provenance graph contains a cycle.")
            if identity in done:
                return
            active.add(identity)
            node = by_id[identity]
            for parent_id in node.parent_ids:
                if parent_id not in by_id:
                    raise ValueError("Orphan provenance node references an unknown parent.")
                visit(parent_id)
            active.remove(identity)
            done.add(identity)

        for node in self.nodes:
            visit(node.node_id)
        for node in self.nodes:
            parents = tuple(by_id[identity] for identity in node.parent_ids)
            kinds = {parent.kind for parent in parents}
            if not kinds <= _PARENTS[node.kind] or not _REQUIRED_PARENTS.get(node.kind, set()) <= kinds:
                raise ValueError(f"Illegal or missing parent kinds for {node.kind}.")
            if node.kind not in _ROOTS and not parents:
                raise ValueError("Derived provenance nodes must have parents.")
            if node.status == "available" and any(parent.status in {"stale", "invalid"} for parent in parents):
                raise ValueError("Available nodes cannot depend on stale or invalid parents.")
            self._validate_links(node, parents)
        for node in self.nodes:
            if node.kind == "claim" and node.status == "available":
                reasons = self.claim_support_reasons(node.node_id)
                if reasons:
                    raise ValueError("Unsupported claim must retain unsupported status: " + ", ".join(reasons))

    def _validate_links(self, node: ProvenanceNode, parents: tuple[ProvenanceNode, ...]) -> None:
        data, kind = node.payload, node.kind
        if kind in {"fit_run", "validation", "preprocessing_run"}:
            for input_kind in _ANALYSIS_INPUTS:
                if sum(parent.kind == input_kind for parent in parents) != 1:
                    raise ValueError("Each analysis requires exactly one code, solver, environment, and protocol node.")
            expected = analysis_node(kind, data, parents)
            if expected.node_id != node.node_id:
                raise ValueError("Analysis input binding mismatch.")
            if kind == "validation":
                bindings = ("analysis_code_digest", "solver_settings_id", "environment_id", "protocol_node_id")
                for fit in (parent for parent in parents if parent.kind == "fit_run"):
                    if any(data[key] != fit.payload[key] for key in bindings):
                        raise ValueError("Validation and its fit must bind the same numerical implementation and protocol.")
                if data.get("criteria_met") is True and any(
                    parent.payload["split"] != "validation" for parent in parents if parent.kind == "validation_corpus"
                ):
                    raise ValueError("Development corpus results cannot be promoted to held-out validation.")
        if kind == "native_grid":
            if len(parents) != 1 or data["record_id"] != parents[0].payload["record_id"]:
                raise ValueError("Native grid must bind exactly its source record.")
        if kind in {"fit_run", "preprocessing_run"}:
            for input_kind in ("raw_spectrum", "native_grid"):
                actual = tuple(parent.payload["record_id"] for parent in parents if parent.kind == input_kind)
                if actual != data["record_ids"]:
                    raise ValueError("Fit raw/grid parent order must match the exact record order.")
            if "center_axis_order" in data:
                axis_records = tuple(dict.fromkeys(axis[3] for axis in data["center_axis_order"]))
                if axis_records != data["record_ids"]:
                    raise ValueError("Fit center axis record order differs from its raw records.")
        if kind == "preprocessing_run":
            grids = tuple(parent for parent in parents if parent.kind == "native_grid")
            for item, grid in zip(data["ordered_record_evidence"], grids, strict=True):
                if (item["working_sample_count"] != grid.payload["sample_count"]
                        or grid.payload["byte_size"] != 8 * item["working_sample_count"]):
                    raise ValueError("Preprocessing working sample count differs from its native source grid.")
        if kind == "fit_run":
            preprocessing = tuple(parent for parent in parents if parent.kind == "preprocessing_run")
            if len(preprocessing) > 1:
                raise ValueError("A fit can bind at most one full-batch preprocessing producer.")
            for producer in preprocessing:
                if (any(data[key] != producer.payload[key] for key in
                        ("analysis_code_digest", "solver_settings_id", "environment_id", "protocol_node_id"))
                        or not set(data["record_ids"]) <= set(producer.payload["record_ids"])
                        or any(parent.node_id not in producer.parent_ids for parent in parents
                               if parent.kind in {"raw_spectrum", "native_grid"})):
                    raise ValueError("Fit preprocessing must bind the same analysis inputs and actual raw records.")
        if kind == "covariance":
            if data["basis_kind"] == "record":
                producers = [parent for parent in parents if parent.kind == "fit_run"]
                expected = tuple(record for parent in producers for record in parent.payload["record_ids"])
            elif data["basis_kind"] == "center":
                producers = [parent for parent in parents if parent.kind == "fit_run"]
                expected = tuple(axis for parent in producers for axis in parent.payload.get("center_axis_order", ()))
            else:
                producers = [parent for parent in parents if parent.kind == "center_estimate"]
                expected = tuple(parent.payload.get("row_identity") for parent in producers)
            if not producers or expected != data["ordered_member_ids"]:
                raise ValueError("Covariance ordered member basis differs from its producers.")
        if kind in {"center_estimate", "slope_estimate", "delta_center"}:
            producers = [parent for parent in parents if parent.kind in {"fit_run", "center_estimate"}]
            expected = tuple(record for parent in producers for record in parent.payload["record_ids"])
            center_covariances = [parent for parent in parents if parent.kind == "covariance" and parent.payload["basis_kind"] == "center"]
            if kind == "center_estimate" and center_covariances:
                if len(center_covariances) != 1:
                    raise ValueError("Center estimate requires exactly one full center covariance.")
                covariance = center_covariances[0]
                indices = data.get("member_axis_indices")
                axes = covariance.payload["ordered_member_ids"]
                if (not isinstance(indices, tuple) or not indices or any(type(index) is not int or index < 0 or index >= len(axes) for index in indices)
                        or tuple(sorted(set(indices))) != indices):
                    raise ValueError("Center estimate requires ordered unique member axis indices.")
                selected = tuple(axes[index] for index in indices)
                row = data.get("row_identity")
                if row is None or any((axis[0], axis[1], axis[4], axis[5]) != (row[1], row[5], row[3], row[4]) for axis in selected):
                    raise ValueError("Selected center axes differ from the exact slope row identity.")
                if indices != tuple(index for index, axis in enumerate(axes) if (axis[0], axis[1], axis[4], axis[5]) == (row[1], row[5], row[3], row[4])):
                    raise ValueError("Center estimate must retain every axis of its exact slope row.")
                expected = tuple(dict.fromkeys(axis[3] for axis in selected))
                if any(producer.node_id not in covariance.parent_ids for producer in producers):
                    raise ValueError("Center covariance must bind the estimate's actual fit producer.")
                if any(axis not in tuple(item for producer in producers for item in producer.payload.get("center_axis_order", ())) for axis in selected):
                    raise ValueError("Selected center axes differ from the actual fit producer.")
                values = data.get("values")
                if node.status == "available" and (not isinstance(values, tuple) or len(values) != len(indices)
                        or any(type(value) not in (int, float) for value in values)):
                    raise ValueError("Available center values must match selected full covariance axes.")
            if data["record_ids"] != expected:
                raise ValueError("Estimate record order differs from its producers.")
            if kind != "center_estimate" and any(
                data[key] != parent.payload[key] for parent in producers
                for key in ("component_id", "center_definition")
            ):
                raise ValueError("Estimate changes its component or center definition.")
            for covariance in (parent for parent in parents if parent.kind == "covariance"):
                if covariance.payload["basis_kind"] == "record" and covariance.payload["ordered_member_ids"] != data["record_ids"]:
                    raise ValueError("Estimate covariance basis differs from its record order.")
                if covariance.payload["basis_kind"] == "slope" and (
                    kind != "slope_estimate" or data.get("row_identity") not in covariance.payload["ordered_member_ids"]
                    or any(data.get("row_identity") != producer.payload.get("row_identity") for producer in producers)
                ):
                    raise ValueError("Estimate slope row differs from its covariance or center producer.")
                if covariance.payload["basis_kind"] == "center" and kind != "center_estimate":
                    if any(covariance.node_id not in producer.parent_ids for producer in producers):
                        raise ValueError("Derived estimate must bind its center producer's full covariance.")
                    if "member_axis_indices" in data and any(data["member_axis_indices"] != producer.payload.get("member_axis_indices") for producer in producers):
                        raise ValueError("Derived estimate center axis selection differs from its producer.")
        if kind == "uncertainty":
            estimates = [parent for parent in parents if parent.kind in _ESTIMATES]
            if len(estimates) != 1 or estimates[0].payload["estimate_id"] != data["estimate_id"]:
                raise ValueError("Uncertainty must refer to exactly one actual estimate.")
        if kind == "aggregate_summary":
            from .publication_aggregation import AggregateProvenance
            aggregation = AggregateProvenance.from_dict(_plain(data["aggregation"]))
            slopes = [parent for parent in parents if parent.kind == "slope_estimate"]
            if aggregation.ordered_estimate_ids != tuple(parent.payload["estimate_id"] for parent in slopes):
                raise ValueError("Aggregate ordered estimates differ from the actual slope parents.")
            if aggregation.ordered_member_ids != tuple(parent.payload.get("row_identity") for parent in slopes):
                raise ValueError("Aggregate ordered members differ from the actual slope row identities.")
            aggregation.validate_result(data.get("mean"), data.get("standard_error"),
                                        [parent.payload.get("value") for parent in slopes], data.get("method"))
            covariance = [parent for parent in parents if parent.kind == "covariance"]
            if aggregation.effective_covariance is not None and (
                len(covariance) != 1 or covariance[0].payload["ordered_member_ids"] != aggregation.ordered_member_ids
                or covariance[0].payload["values"] != aggregation.effective_covariance
            ):
                raise ValueError("Aggregate must bind its actual effective covariance and member order.")
        if kind in {"exact_table", "figure_panel"}:
            ancestors = self.ancestors(node.node_id)
            if kind == "exact_table":
                expected_ids = tuple(dict.fromkeys(parent.payload["estimate_id"] for parent in parents
                                                   if parent.kind in _ESTIMATES | {"uncertainty"}))
            else:
                expected_ids = tuple(dict.fromkeys(identity for parent in parents if parent.kind == "exact_table"
                                                   for identity in parent.payload["estimate_ids"]))
            if data["estimate_ids"] != expected_ids:
                raise ValueError("Table/panel estimate IDs must trace to actual estimate nodes.")
            available_records = {parent.payload["record_id"] for parent in ancestors if parent.kind == "raw_spectrum"}
            if not set(data["record_ids"]) <= available_records:
                raise ValueError("Table/panel records must trace to actual raw spectra.")

    def claim_support_reasons(self, node_id: str) -> tuple[str, ...]:
        node = self.by_id[node_id]
        if node.kind != "claim":
            raise ValueError("Claim support requires a claim node.")
        ancestors = self.ancestors(node_id)
        usable = [item for item in ancestors if item.status == "available"]
        kinds = {item.kind for item in usable}
        reasons = []
        if not {"exact_table", "frozen_protocol"} <= kinds or not ({"center_estimate", "slope_estimate"} & kinds):
            reasons.append("empirical_estimate_or_protocol_missing")
        required_evidence = {"frozen_protocol", "covariance", "center_estimate", "slope_estimate", "uncertainty", "validation", "exact_table"}
        if any(item.kind in required_evidence and item.status != "available" for item in ancestors):
            reasons.append("required_scientific_evidence_unavailable")
        if node.payload["claim_type"] in {"experimental", "mechanistic"}:
            raw_hashes = {item.payload["raw_sha256"] for item in usable if item.kind == "raw_spectrum"}
            if not any(_independent_unit_count(item, raw_hashes) is not None for item in usable if item.kind == "experiment"):
                reasons.append("independent_experimental_units_unconfirmed")
            validations = [item for item in usable if item.kind == "validation" and
                           item.payload.get("mode") == "validate" and item.payload.get("criteria_met") is True]
            if not validations or not any(
                item.kind == "uncertainty" and item.payload.get("uncertainty_kind") == "experimental_population"
                and item.payload.get("interval_validated") is True
                and any(validation.node_id in item.parent_ids for validation in validations)
                for item in usable
            ):
                reasons.append("validated_experimental_interval_missing")
            if not any(item.kind == "validation_corpus" and item.payload["split"] == "validation" for item in usable):
                reasons.append("held_out_validation_corpus_missing")
        if node.payload["claim_type"] == "mechanistic" and "external_evidence" not in kinds:
            reasons.append("independent_mechanistic_evidence_missing")
        return tuple(reasons)

    def invalidated(self, changed_node_ids: Sequence[str], *, reason: str = "upstream_content_changed") -> ProvenanceGraph:
        changed = set(_ids(changed_node_ids, "changed_node_ids", empty=True))
        if not changed <= self.by_id.keys():
            raise ValueError("Cannot invalidate unknown nodes.")
        affected = set(changed)
        while True:
            expanded = affected | {node.node_id for node in self.nodes if affected.intersection(node.parent_ids)}
            if expanded == affected:
                break
            affected = expanded
        return ProvenanceGraph(tuple(replace(node, status="stale", reason_codes=tuple(dict.fromkeys((*node.reason_codes, reason))))
                                     if node.node_id in affected else node for node in self.nodes))

    def verify_source_bytes(self, source_bytes: Mapping[str, bytes]) -> None:
        if not set(source_bytes) <= self.by_id.keys():
            raise ValueError("Source bytes refer to unknown nodes.")
        for identity, data in source_bytes.items():
            payload = self.by_id[identity].payload
            if not isinstance(data, bytes) or payload.get("raw_sha256") != sha256(data).hexdigest() or payload.get("byte_size") != len(data):
                raise ValueError("Source bytes differ from their recorded hash or size.")
            if "normalized_text_sha256" in payload and source_document_hashes(data)["normalized_text_sha256"] != payload["normalized_text_sha256"]:
                raise ValueError("Normalized document hash mismatch.")

    def reconcile_sources(self, current_sources: Mapping[str, ProvenanceNode]) -> ProvenanceGraph:
        changed = []
        for previous_id, current in current_sources.items():
            previous = self.by_id.get(previous_id)
            if previous is None or previous.kind not in _ROOTS | {"native_grid", "validation_corpus"}:
                raise ValueError("Reconciliation requires known source nodes.")
            if not isinstance(current, ProvenanceNode) or current.kind != previous.kind:
                raise ValueError("Replacement source kind differs.")
            if current.node_id != previous_id:
                changed.append(previous_id)
        return self.invalidated(changed)

    def to_mermaid(self) -> str:
        labels = {node.node_id: f"n{index}" for index, node in enumerate(self.nodes)}
        lines = ["flowchart LR"]
        lines.extend(f'  {labels[node.node_id]}["{node.kind}: {node.node_id[:12]} ({node.status})"]' for node in self.nodes)
        lines.extend(f"  {labels[parent]} --> {labels[node.node_id]}" for node in self.nodes for parent in node.parent_ids)
        return "\n".join(lines) + "\n"


def _independent_unit_count(node: ProvenanceNode, actual_raw_hashes: set[str]) -> int | None:
    from .publication_metadata import ExperimentalMetadata, validate_independent_electrodes

    data = node.payload
    try:
        rows = data["metadata_rows"]
        raw_hashes = data["raw_sha256s"]
        count = data["independent_unit_count"]
        if not isinstance(rows, tuple) or not isinstance(raw_hashes, tuple):
            return None
        if type(count) is not int or count < 1 or set(raw_hashes) != actual_raw_hashes or data.get("independence_status") != "confirmed":
            return None
        metadata = tuple(ExperimentalMetadata.from_dict(_plain(row)) for row in rows)
        return validate_independent_electrodes(metadata, raw_hashes, claimed_n=count)
    except (KeyError, TypeError, ValueError):
        return None


def report_provenance_attachment(graph: ProvenanceGraph, manifest: Mapping[str, object]) -> dict[str, object]:
    _validate_report_links(graph, manifest)
    content = {key: value for key, value in manifest.items() if key != "provenance"}
    return {"schema_version": SCHEMA_VERSION, "report_content_sha256": sha256(canonical_json_bytes(content)).hexdigest(),
            "graph": graph.to_dict()}


def validate_report_provenance(manifest: Mapping[str, object]) -> ProvenanceGraph:
    attachment = manifest.get("provenance")
    if not isinstance(attachment, Mapping) or set(attachment) != {"schema_version", "report_content_sha256", "graph"}:
        raise ValueError("Malformed report provenance attachment.")
    if attachment["schema_version"] != SCHEMA_VERSION:
        raise ValueError("Unsupported report provenance attachment schema.")
    graph = ProvenanceGraph.from_dict(attachment["graph"])
    expected = report_provenance_attachment(graph, manifest)
    if attachment["report_content_sha256"] != expected["report_content_sha256"]:
        raise ValueError("Report provenance content hash differs from the exact report.")
    return graph


def _validate_report_links(graph: ProvenanceGraph, manifest: Mapping[str, object]) -> None:
    records, regions, assets = (manifest.get(key) for key in ("records", "regions", "assets"))
    if any(not isinstance(items, (list, tuple)) for items in (records, regions, assets)):
        raise ValueError("Report provenance requires records, regions, and assets.")
    sources = {record["source_id"]: record["source_content"]["sha256"] for record in records}
    graph_sources = {node.payload.get("source_id", node.payload["record_id"]): node.payload["raw_sha256"]
                     for node in graph.nodes if node.kind == "raw_spectrum"}
    if len(sources) != len(records) or len(graph_sources) != sum(node.kind == "raw_spectrum" for node in graph.nodes) or graph_sources != sources:
        raise ValueError("Provenance raw identities/hashes differ from the complete report input.")
    region_hashes = {sha256(canonical_json_bytes(region)).hexdigest() for region in regions}
    graph_region_hashes = {node.payload.get("report_region_sha256") for node in graph.nodes if node.kind == "fit_run"}
    if region_hashes != graph_region_hashes:
        raise ValueError("Provenance fit runs do not bind the complete exact report regions.")
    asset_hashes = {asset["path"]: asset["sha256"] for asset in assets}
    represented = set()
    for node in graph.nodes:
        if node.kind == "exact_table":
            links = [{"path": node.payload.get("asset_path"), "sha256": node.payload["table_sha256"]}]
        elif node.kind == "figure_panel":
            links = node.payload.get("assets", ())
            if not links:
                raise ValueError("Exported figure panels require actual asset links and byte hashes.")
        else:
            continue
        for link in links:
            if not isinstance(link, Mapping) or set(link) != {"path", "sha256"}:
                raise ValueError("Provenance asset links require exact path and SHA256 fields.")
            path, digest = link["path"], link["sha256"]
            if path not in asset_hashes or digest != asset_hashes[path]:
                raise ValueError("Provenance table/panel asset hash differs from the report asset.")
            represented.add(path)
    required_assets = {asset["path"] for asset in assets if asset.get("kind") != "analysis_report"}
    if represented != required_assets:
        raise ValueError("Report assets must each bind to an exact table or figure panel.")
