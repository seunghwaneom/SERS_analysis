from dataclasses import replace
from hashlib import sha256
import json

import numpy as np
import pytest

from sers_core.publication_provenance import (
    ProvenanceGraph, ProvenanceNode, analysis_node, byte_source,
    canonical_json_bytes, source_document_hashes, report_provenance_attachment,
)


def _hash(value):
    return sha256(canonical_json_bytes(value)).hexdigest()


def _example_graph():
    nodes, source_bytes = [], {}

    def source(kind, data, attributes=None, parents=()):
        node = byte_source(kind, data, attributes=attributes, parent_ids=[item.node_id for item in parents])
        nodes.append(node)
        source_bytes[node.node_id] = data
        return node

    raws, grids = [], []
    for index in range(3):
        record = f"record-{index}"
        raw = source("raw_spectrum", f"100 2\n101 {index + 3}\n".encode(), {"record_id": record, "acquisition_id": f"acq-{index}"})
        grid = source("native_grid", np.array([100.0, 101.0], dtype="<f8").tobytes(),
                      {"record_id": record, "sample_count": 2, "encoding": "float64-le"}, (raw,))
        raws.append(raw)
        grids.append(grid)
    experiment = source("experiment", canonical_json_bytes({"electrode_id": None}), {"independent_unit_count": None})
    protocol = source("frozen_protocol", canonical_json_bytes({"selection": "user selected", "delta_min": None}))
    code = source("analysis_code", b"numerical implementation fixture")
    solver = source("solver_settings", canonical_json_bytes({"loss": "linear", "max_nfev": 1000}))
    environment = source("environment", canonical_json_bytes({"python": "fixture", "numpy": np.__version__}))
    corpus = source("validation_corpus", canonical_json_bytes({"seed": 1234, "split": "development"}),
                    {"split": "development", "seed": 1234}, (protocol, *grids))
    inputs = (experiment, protocol, code, solver, environment)
    record_ids = [raw.payload["record_id"] for raw in raws]
    fit = analysis_node("fit_run", {"record_ids": record_ids, "model": "gaussian", "mask": [True, True]}, (*raws, *grids, *inputs))
    covariance = ProvenanceNode("covariance", {"basis_kind": "record", "ordered_member_ids": record_ids,
                                "values": np.eye(3).tolist(), "source": "fixture"}, (fit.node_id,))
    center = ProvenanceNode("center_estimate", {"record_ids": record_ids, "component_id": "peak-1",
                            "estimate_id": _hash([fit.node_id, "centers"]), "center_definition": "component_model_maximum",
                            "values": [100.0, 100.1, 100.2]}, (fit.node_id, covariance.node_id))
    slope = ProvenanceNode("slope_estimate", {"record_ids": record_ids, "component_id": "peak-1",
                           "estimate_id": _hash([center.node_id, "slope"]), "center_definition": "component_model_maximum",
                           "value": 0.5, "units": "cm^-1 V^-1"}, (center.node_id, covariance.node_id, protocol.node_id))
    validation = analysis_node("validation", {"mode": "characterize", "criteria_met": None},
                               (protocol, code, solver, environment, corpus, fit))
    uncertainty = ProvenanceNode("uncertainty", {"estimate_id": slope.payload["estimate_id"],
                                 "uncertainty_kind": "conditional_fit_covariance", "interval_level": 0.95,
                                 "interval": [-0.1, 1.1]}, (slope.node_id, covariance.node_id, protocol.node_id))
    table_bytes = b"record_id,slope_cm1_v\nobserved,0.5\n"
    table = ProvenanceNode("exact_table", {"record_ids": record_ids, "estimate_ids": [slope.payload["estimate_id"]],
                            "table_sha256": sha256(table_bytes).hexdigest(), "asset_path": "slopes.csv"},
                           (slope.node_id, uncertainty.node_id, validation.node_id))
    claim = ProvenanceNode("claim", {"claim_type": "empirical", "text": "Observed conditional projection slope"},
                           (table.node_id, validation.node_id))
    experimental = ProvenanceNode("claim", {"claim_type": "experimental", "text": "Between-electrode population slope"},
                                  (table.node_id, validation.node_id, experiment.node_id), "unsupported",
                                  ("independent_experimental_units_unconfirmed", "validated_experimental_interval_missing"))
    style = source("figure_style", canonical_json_bytes({"width_mm": 85, "color": "blue"}))
    panel = ProvenanceNode("figure_panel", {"record_ids": record_ids, "estimate_ids": [slope.payload["estimate_id"]],
                            "panel_id": "M3", "asset_path": "M3.png"}, (table.node_id, claim.node_id, style.node_id))
    nodes.extend((fit, covariance, center, slope, validation, uncertainty, table, claim, experimental, panel))
    return ProvenanceGraph(tuple(nodes)), source_bytes, table_bytes


def _one(graph, kind):
    return next(node for node in graph.nodes if node.kind == kind)


def test_public_graph_round_trip_trace_and_exact_bytes():
    graph, sources, _ = _example_graph()
    loaded = ProvenanceGraph.from_dict(json.loads(json.dumps(graph.to_dict())))
    assert loaded == graph
    loaded.verify_source_bytes(sources)
    panel = _one(loaded, "figure_panel")
    kinds = {node.kind for node in loaded.ancestors(panel.node_id)}
    assert {"raw_spectrum", "native_grid", "fit_run", "covariance", "slope_estimate", "exact_table", "claim"} <= kinds
    assert "flowchart LR" in loaded.to_mermaid()
    assert loaded.to_dict()["verification_scope"] == "internal_consistency"
    with pytest.raises(TypeError):
        panel.payload["panel_id"] = "changed"


@pytest.mark.parametrize("kind", ["raw_spectrum", "native_grid", "frozen_protocol", "analysis_code", "solver_settings", "environment", "validation_corpus"])
def test_analysis_input_change_invalidates_dependent_estimates_validation_and_claim(kind):
    graph, _, _ = _example_graph()
    previous = _one(graph, kind)
    replacement = replace(previous, payload={**previous.payload, "raw_sha256": _hash("changed")})
    stale = graph.reconcile_sources({previous.node_id: replacement})
    assert stale.graph_id != graph.graph_id
    assert stale.by_id[previous.node_id].status == "stale"
    assert _one(stale, "validation").status == "stale"
    assert _one(stale, "figure_panel").status == "stale"
    if kind != "validation_corpus":
        assert _one(stale, "slope_estimate").status == "stale"
    else:
        assert _one(stale, "slope_estimate").status == "available"


def test_style_change_preserves_scientific_nodes_and_claims():
    graph, _, _ = _example_graph()
    style = _one(graph, "figure_style")
    changed = byte_source("figure_style", canonical_json_bytes({"width_mm": 180, "color": "red"}))
    stale = graph.reconcile_sources({style.node_id: changed})
    assert _one(stale, "figure_panel").status == "stale"
    for kind in ("slope_estimate", "exact_table", "claim", "validation"):
        assert _one(stale, kind).to_dict() == _one(graph, kind).to_dict()


@pytest.mark.parametrize("case", ["payload", "node_id", "graph_id", "node_field", "graph_field", "parent_cycle", "semantic_parent"])
def test_untrusted_graph_tamper_rejected(case):
    graph, _, _ = _example_graph()
    data = graph.to_dict()
    if case == "payload":
        data["nodes"][0]["payload"]["raw_sha256"] = _hash("wrong")
    elif case in {"node_id", "graph_id"}:
        (data["nodes"][0] if case == "node_id" else data)[case] = _hash("wrong")
    elif case == "node_field":
        data["nodes"][0]["verified"] = True
    elif case == "graph_field":
        data["scientifically_validated"] = True
    elif case == "parent_cycle":
        data["nodes"][0]["parent_ids"] = [data["nodes"][-1]["node_id"]]
    else:
        data["nodes"][-1]["parent_ids"][0] = "M3"
    with pytest.raises(ValueError):
        ProvenanceGraph.from_dict(data)


def test_rehashed_orphan_and_illegal_edges_rejected():
    graph, _, _ = _example_graph()
    panel = _one(graph, "figure_panel")
    orphan = replace(panel, parent_ids=(_hash("absent"),))
    with pytest.raises(ValueError, match="Orphan"):
        ProvenanceGraph(tuple(node if node != panel else orphan for node in graph.nodes))
    style = _one(graph, "figure_style")
    table = _one(graph, "exact_table")
    bad_table = replace(table, parent_ids=(*table.parent_ids, style.node_id))
    with pytest.raises(ValueError):
        ProvenanceGraph((*[node for node in graph.nodes if node not in (table, panel) and node.kind != "claim"], bad_table))


def test_covariance_wrong_row_order_rejected_even_with_new_hashes():
    graph, _, _ = _example_graph()
    covariance = _one(graph, "covariance")
    broken = replace(covariance, payload={**covariance.payload,
                     "ordered_member_ids": list(reversed(covariance.payload["ordered_member_ids"]))})
    ancestors = graph.ancestors(covariance.node_id)
    with pytest.raises(ValueError, match="ordered member basis"):
        ProvenanceGraph((*ancestors, broken))


def test_wrong_table_estimate_identity_is_rejected():
    graph, _, _ = _example_graph()
    table = _one(graph, "exact_table")
    broken = replace(table, payload={**table.payload, "estimate_ids": [_hash("same component, another estimate")]})
    with pytest.raises(ValueError, match="actual estimate"):
        ProvenanceGraph((*graph.ancestors(table.node_id), broken))


def test_claim_without_confirmed_experiments_stays_unsupported():
    graph, _, _ = _example_graph()
    claim = next(node for node in graph.nodes if node.kind == "claim" and node.payload["claim_type"] == "experimental")
    assert "independent_experimental_units_unconfirmed" in graph.claim_support_reasons(claim.node_id)
    promoted = replace(claim, status="available", reason_codes=())
    with pytest.raises(ValueError, match="Unsupported claim"):
        ProvenanceGraph(tuple(node if node != claim else promoted for node in graph.nodes))
    mechanism = replace(claim, payload={**claim.payload, "claim_type": "mechanistic"})
    other = ProvenanceGraph((*graph.nodes, mechanism))
    assert "independent_mechanistic_evidence_missing" in other.claim_support_reasons(mechanism.node_id)


def test_byte_hashes_do_not_imply_current_source_verification():
    graph, sources, _ = _example_graph()
    raw_id = _one(graph, "raw_spectrum").node_id
    with pytest.raises(ValueError, match="Source bytes differ"):
        graph.verify_source_bytes({raw_id: sources[raw_id] + b"changed"})
    graph.verify_source_bytes({})
    assert graph.to_dict()["verification_scope"] == "internal_consistency"


def test_document_normalization_is_only_newlines_and_never_raw_spectra():
    first = source_document_hashes(b"\xef\xbb\xbfA \r\nB\r")
    second = source_document_hashes(b"\xef\xbb\xbfA \nB\n")
    assert first["raw_sha256"] != second["raw_sha256"]
    assert first["normalized_text_sha256"] == second["normalized_text_sha256"]
    assert second["normalized_text_sha256"] != source_document_hashes(b"A \nB\n")["normalized_text_sha256"]
    assert second["normalized_text_sha256"] != source_document_hashes(b"\xef\xbb\xbfA\nB\n")["normalized_text_sha256"]
    assert source_document_hashes("é".encode())["normalized_text_sha256"] != source_document_hashes("e\u0301".encode())["normalized_text_sha256"]
    with pytest.raises(ValueError, match="Raw spectra"):
        byte_source("raw_spectrum", b"100 2\r\n", attributes={"record_id": "record-1"}, text_document=True)


@pytest.mark.parametrize("kind", ["covariance", "uncertainty", "exact_table", "frozen_protocol", "validation"])
def test_available_claim_cannot_promote_unavailable_covariance_evidence(kind):
    graph, _, _ = _example_graph()
    covariance = _one(graph, kind)
    unavailable = replace(covariance, status="unavailable", reason_codes=("rank_deficient",))
    with pytest.raises(ValueError, match="Unsupported claim"):
        ProvenanceGraph(tuple(unavailable if node == covariance else node for node in graph.nodes))


def test_experiment_membership_must_match_actual_raw_bytes_and_not_count_copies():
    from sers_core.publication_metadata import ExperimentalMetadata
    from sers_core.publication_provenance import _independent_unit_count

    actual = {_hash("raw one"), _hash("raw two")}
    rows = [ExperimentalMetadata(experiment_id="test", electrode_id=f"electrode-{index}").to_dict() for index in range(2)]
    base = {"metadata_rows": rows, "raw_sha256s": sorted(actual), "independent_unit_count": 2,
            "independence_status": "confirmed"}
    node = byte_source("experiment", canonical_json_bytes(base), attributes=base)
    assert _independent_unit_count(node, actual) == 2
    assert _independent_unit_count(node, {_hash("unrelated one"), _hash("unrelated two")}) is None
    copied = {**base, "raw_sha256s": [_hash("same bytes")] * 2}
    copied_node = byte_source("experiment", canonical_json_bytes(copied), attributes=copied)
    assert _independent_unit_count(copied_node, {_hash("same bytes")}) is None
    unknown = {**base, "independence_status": "unknown"}
    unknown_node = byte_source("experiment", canonical_json_bytes(unknown), attributes=unknown)
    assert _independent_unit_count(unknown_node, actual) is None


def test_public_claim_rejects_confirmed_metadata_for_unrelated_raw_records():
    from sers_core.publication_metadata import ExperimentalMetadata

    graph, _, _ = _example_graph()
    metadata = {"metadata_rows": [ExperimentalMetadata(experiment_id="other", electrode_id="other-electrode").to_dict()],
                "raw_sha256s": [_hash("unrelated raw")], "independent_unit_count": 1, "independence_status": "confirmed"}
    experiment = byte_source("experiment", canonical_json_bytes(metadata), attributes=metadata)
    claim = next(node for node in graph.nodes if node.kind == "claim" and node.payload["claim_type"] == "experimental")
    claim = replace(claim, parent_ids=(*claim.parent_ids, experiment.node_id))
    bound = ProvenanceGraph((*graph.ancestors(claim.parent_ids[0]), _one(graph, "exact_table"), experiment, claim))
    assert "independent_experimental_units_unconfirmed" in bound.claim_support_reasons(claim.node_id)


@pytest.mark.parametrize("invalid", [True, "1", None])
def test_covariance_numbers_reject_non_real_values(invalid):
    with pytest.raises(ValueError, match="finite real"):
        ProvenanceNode("covariance", {"basis_kind": "record", "ordered_member_ids": ["record-1"], "values": [[invalid]]}, (_hash("fit"),))


def _center_basis_graph():
    graph, _, _ = _example_graph()
    original_fit = _one(graph, "fit_run")
    matrix_id = _hash("joint center matrix")
    axes = tuple((matrix_id, "spot-1", float(index).hex(), record, "candidate-1", component)
                 for index, record in enumerate(original_fit.payload["record_ids"]) for component in ("peak-1", "peak-2"))
    fit = replace(original_fit, payload={**original_fit.payload, "center_axis_order": axes})
    matrix = np.full((6, 6), 0.2)
    np.fill_diagonal(matrix, 1.0)
    covariance = ProvenanceNode("covariance", {"basis_kind": "center", "ordered_member_ids": axes,
                                "values": matrix.tolist()}, (fit.node_id,))
    row = ("region-1", matrix_id, "choice-1", "candidate-1", "peak-1", "spot-1")
    center = ProvenanceNode("center_estimate", {"record_ids": fit.payload["record_ids"], "estimate_id": _hash("joint center row"),
                            "component_id": "peak-1", "center_definition": "component_model_maximum", "row_identity": row,
                            "member_axis_indices": [0, 2, 4], "values": [100.0, 100.1, 100.2]}, (fit.node_id, covariance.node_id))
    protocol = _one(graph, "frozen_protocol")
    slope = ProvenanceNode("slope_estimate", {"record_ids": center.payload["record_ids"], "estimate_id": _hash("joint slope row"),
                           "component_id": "peak-1", "center_definition": "component_model_maximum", "row_identity": row,
                           "member_axis_indices": [0, 2, 4], "value": 0.1}, (center.node_id, covariance.node_id, protocol.node_id))
    return ProvenanceGraph((*graph.ancestors(original_fit.node_id), fit, covariance, center, slope))


def test_joint_center_basis_preserves_repeated_records_and_cross_component_covariance():
    graph = _center_basis_graph()
    covariance = _one(graph, "covariance")
    assert covariance.payload["basis_kind"] == "center"
    assert len(covariance.payload["ordered_member_ids"]) == 6
    assert covariance.payload["ordered_member_ids"][0][3] == covariance.payload["ordered_member_ids"][1][3]
    assert covariance.payload["values"][0][1] == 0.2
    assert ProvenanceGraph.from_dict(json.loads(json.dumps(graph.to_dict()))) == graph


def test_aggregate_reuses_actual_ordered_slope_and_weight_contract():
    from sers_core.publication_aggregation import AggregateProvenance

    graph = _center_basis_graph()
    slope = _one(graph, "slope_estimate")
    contract = AggregateProvenance("single_observed", (slope.payload["row_identity"],), (1.0,),
                                   fallback_reason="covariance_unavailable", ordered_estimate_ids=(slope.payload["estimate_id"],))
    aggregate = ProvenanceNode("aggregate_summary", {"estimate_id": _hash("observed aggregate"), "aggregation": contract.to_dict(),
                               "mean": slope.payload["value"], "standard_error": None, "method": "single_spot"}, (slope.node_id,))
    ProvenanceGraph((*graph.nodes, aggregate))
    wrong = replace(aggregate, payload={**aggregate.payload, "mean": 99.0})
    with pytest.raises(ValueError, match="weighted member"):
        ProvenanceGraph((*graph.nodes, wrong))


@pytest.mark.parametrize("case", ["axis_order", "axis_identity", "wrong_component", "omitted_axis", "selection_order", "another_fit"])
def test_center_covariance_rejects_rehashed_wrong_axes_and_member_selection(case):
    graph = _center_basis_graph()
    covariance, center, fit = (_one(graph, kind) for kind in ("covariance", "center_estimate", "fit_run"))
    if case in {"axis_order", "axis_identity"}:
        axes = list(covariance.payload["ordered_member_ids"])
        if case == "axis_order":
            axes[0], axes[1] = axes[1], axes[0]
        else:
            axes[0] = (*axes[0][:4], "another-candidate", axes[0][5])
        changed = replace(covariance, payload={**covariance.payload, "ordered_member_ids": axes})
        with pytest.raises(ValueError, match="ordered member basis"):
            ProvenanceGraph((*graph.ancestors(covariance.node_id), changed))
        return
    changed_payload = dict(center.payload)
    if case == "wrong_component":
        changed_payload["member_axis_indices"] = [1, 3, 5]
    elif case == "omitted_axis":
        changed_payload["member_axis_indices"] = [0, 2]
    elif case == "selection_order":
        changed_payload["member_axis_indices"] = [2, 0, 4]
    if case == "another_fit":
        other_fit = replace(fit, payload={**fit.payload, "objective_changed": True})
        changed = replace(center, parent_ids=(other_fit.node_id, covariance.node_id))
        nodes = (*graph.ancestors(center.node_id), other_fit, changed)
    else:
        changed = replace(center, payload=changed_payload)
        nodes = (*graph.ancestors(center.node_id), changed)
    with pytest.raises(ValueError):
        ProvenanceGraph(nodes)


def test_slope_covariance_cannot_attach_to_another_row_with_same_component():
    graph, _, _ = _example_graph()
    center, slope = _one(graph, "center_estimate"), _one(graph, "slope_estimate")
    row = ("region-1", _hash("matrix"), "choice-1", "candidate-1", "peak-1", "spot-1")
    center = replace(center, payload={**center.payload, "row_identity": row})
    covariance = ProvenanceNode("covariance", {"basis_kind": "slope", "ordered_member_ids": [row], "values": [[1.0]]}, (center.node_id,))
    slope = replace(slope, payload={**slope.payload, "row_identity": (*row[:5], "spot-2")},
                    parent_ids=(center.node_id, covariance.node_id, _one(graph, "frozen_protocol").node_id))
    nodes = (*graph.ancestors(_one(graph, "center_estimate").node_id), center, covariance, slope)
    with pytest.raises(ValueError, match="slope row"):
        ProvenanceGraph(nodes)


def _report_graph(manifest, raw_bytes):
    nodes = []
    raw = byte_source("raw_spectrum", raw_bytes, attributes={"record_id": manifest["records"][0]["source_id"]})
    grid = byte_source("native_grid", np.array([2210., 2250.], dtype="<f8").tobytes(),
                       attributes={"record_id": raw.payload["record_id"], "sample_count": 2}, parent_ids=(raw.node_id,))
    experiment = byte_source("experiment", canonical_json_bytes(manifest["records"][0]["metadata"]))
    protocol = byte_source("frozen_protocol", canonical_json_bytes(manifest["plan"]))
    code = byte_source("analysis_code", canonical_json_bytes(manifest["diagnostics"]["runtime_provenance"]["source_sha256"]))
    solver = byte_source("solver_settings", canonical_json_bytes(manifest["plan"]["acquisition_profile"]))
    environment = byte_source("environment", canonical_json_bytes(manifest["diagnostics"]["runtime_provenance"]))
    nodes.extend((raw, grid, experiment, protocol, code, solver, environment))
    for region in manifest["regions"]:
        nodes.append(analysis_node("fit_run", {"record_ids": [raw.payload["record_id"]],
                                   "report_region_sha256": _hash(region)}, nodes[:7]))
    for asset in manifest["assets"]:
        if asset["kind"] == "analysis_report":
            continue
        nodes.append(ProvenanceNode("exact_table", {"record_ids": [raw.payload["record_id"]], "estimate_ids": [],
                                    "table_sha256": asset["sha256"], "asset_path": asset["path"]}, (raw.node_id,)))
    return ProvenanceGraph(tuple(nodes))


def test_public_report_export_load_and_graph_binding(tmp_path):
    from sers_core.reporting import load_report_manifest, write_report_manifest
    from tests.test_reporting import _staged_reporting_result

    raw_bytes = b"2210 1\n2250 2\n"
    source = tmp_path / "source.asc"
    source.write_bytes(raw_bytes)
    table = tmp_path / "raw.csv"
    table.write_bytes(b"raman_cm1,intensity\n2210,1\n2250,2\n")
    output = tmp_path / "report"
    manifest = write_report_manifest(_staged_reporting_result(str(source)), output,
                                     assets={"exact_table": [table]},
                                     provenance_graph=lambda payload: _report_graph(payload, raw_bytes))
    loaded = load_report_manifest(output / "summary_manifest.json")
    assert loaded.provenance_graph.graph_id == manifest["provenance"]["graph"]["graph_id"]
    assert source.read_bytes() == raw_bytes
    old = {key: value for key, value in manifest.items() if key != "provenance"}
    assert load_report_manifest(old).provenance_graph is None
    changed = json.loads(json.dumps(manifest))
    changed["generated_at"] = "2000-01-01T00:00:00Z"
    with pytest.raises(ValueError, match="exact report"):
        load_report_manifest(changed)
    changed = json.loads(json.dumps(manifest))
    changed["records"][0]["source_content"]["sha256"] = _hash("another source")
    with pytest.raises(ValueError, match="complete report input"):
        load_report_manifest(changed)
    (output / "assets" / "exact_table" / "raw.csv").write_bytes(b"changed")
    with pytest.raises(ValueError, match="byte_size|sha256"):
        load_report_manifest(output / "summary_manifest.json")


def test_report_attachment_rejects_unbound_region_and_table_bytes(tmp_path):
    from sers_core.reporting import write_report_manifest
    from tests.test_reporting import _staged_reporting_result

    source = tmp_path / "source.asc"
    raw_bytes = b"2210 1\n2250 2\n"
    source.write_bytes(raw_bytes)
    table = tmp_path / "raw.csv"
    table.write_bytes(raw_bytes)
    manifest = write_report_manifest(_staged_reporting_result(str(source)), tmp_path / "report", assets={"exact_table": [table]})
    graph = _report_graph(manifest, raw_bytes)
    table_node = _one(graph, "exact_table")
    changed_table = replace(table_node, payload={**table_node.payload, "table_sha256": _hash("wrong")})
    changed_graph = ProvenanceGraph(tuple(changed_table if node == table_node else node for node in graph.nodes))
    with pytest.raises(ValueError, match="asset hash"):
        report_provenance_attachment(changed_graph, manifest)
    fit = _one(graph, "fit_run")
    changed_fit = replace(fit, payload={**fit.payload, "report_region_sha256": _hash("wrong region")})
    changed_graph = ProvenanceGraph(tuple(changed_fit if node == fit else node for node in graph.nodes))
    with pytest.raises(ValueError, match="complete exact report regions"):
        report_provenance_attachment(changed_graph, manifest)


def test_report_graph_view_preserves_json_pair_arrays(tmp_path):
    from sers_core.reporting import load_report_manifest, write_report_manifest
    from tests.test_reporting import _staged_reporting_result

    raw_bytes = b"2210 1\n2250 2\n"
    source = tmp_path / "source.asc"
    source.write_bytes(raw_bytes)
    pairs = {"unknown_reasons": [["electrode_id", "unknown"], ["reference_electrode", "unknown"]],
             "repeated_potential_groups": [["record-one", "record-two"]]}
    evidence = byte_source("external_evidence", canonical_json_bytes(pairs), attributes=pairs)
    report = write_report_manifest(_staged_reporting_result(str(source)), tmp_path / "report",
                                  provenance_graph=lambda payload: ProvenanceGraph((*_report_graph(payload, raw_bytes).nodes, evidence)))
    loaded = load_report_manifest(tmp_path / "report" / "summary_manifest.json")
    for view in (load_report_manifest(report), loaded):
        graph = view.provenance_graph
        assert graph.by_id[evidence.node_id].to_dict()["payload"]["unknown_reasons"] == pairs["unknown_reasons"]
        assert graph.by_id[evidence.node_id].to_dict()["payload"]["repeated_potential_groups"] == pairs["repeated_potential_groups"]
