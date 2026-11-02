"""Numerical replay regression; synthetic covariance, not experimental evidence."""
from dataclasses import replace
from hashlib import sha256
import json

import numpy as np
import pytest

from sers_core.analysis import compute_correlated_slope_inference
from sers_core.publication_metadata import ExperimentalMetadata
from sers_core.stark_slope_binding import bind_slope_results
from tests.test_analysis import _correlated_slope_fixture


def _common_mode_fixture(**kwargs):
    fits, provenances, extra = _correlated_slope_fixture(
        spots=tuple("ABCDEFG"), voltages=tuple(np.linspace(-0.4, 0.4, 9)), **kwargs,
    )
    covariance = np.eye(len(fits)) + 1e6 * np.ones((len(fits), len(fits)))
    original = provenances[0]
    center_covariance = replace(original.center_covariance, values=covariance,
                                condition_number=float(np.linalg.cond(covariance)))
    return fits, (replace(original, center_covariance=center_covariance),), extra


def _inputs():
    fits, provenances, _ = _common_mode_fixture()
    fits = [replace(fit, components=(replace(fit.components[0],
            center_cm1=fit.components[0].center_cm1 + 2200),)) for fit in fits]
    bases = {}
    output = compute_correlated_slope_inference(
        "region-1", "pseudo_voigt_1", fits, provenances, basis_collector=bases,
    )
    raw = {fit.filepath: sha256(fit.filepath.encode()).hexdigest() for fit in fits}
    metadata = {fit.filepath: ExperimentalMetadata(observed_potential_v=fit.voltage)
                for fit in fits}
    return output, bases, raw, metadata


def _bind(rows, bases, raw, metadata):
    return bind_slope_results(rows, bases, run_id="common-mode-replay-regression",
                             raw_sha256_by_record=raw, metadata_by_record=metadata)


def test_common_mode_generated_basis_and_json_roundtrip_reproduce_se():
    output, bases, raw, metadata = _inputs()
    assert len(output[0]) == 7
    assert all(row.method == "correlated_gls" for row in output[0])
    batch = _bind(output[0], bases, raw, metadata)
    serialized = json.loads(json.dumps(batch.bindings, allow_nan=False))
    replay_bases = {tuple(binding["row_identity"]): binding["basis"] for binding in serialized}
    replay = _bind(batch.spot_slopes, replay_bases, raw, metadata)
    assert replay.spot_slopes == batch.spot_slopes
    assert list(replay.bindings) == serialized
    assert output[1] is not None
    np.testing.assert_allclose(np.diag(output[1].values),
                               [row.standard_error ** 2 for row in batch.spot_slopes],
                               rtol=1e-15, atol=0)
    # Independent closed form for I + 1e6 * 11.T at the retained realized map.
    for row in batch.spot_slopes:
        weights = bases[row.identity]["full_slope_map"]
        expected = float(weights @ weights + 1e6 * np.sum(weights) ** 2)
        assert row.standard_error ** 2 == pytest.approx(expected, rel=1e-9, abs=1e-12)


def test_common_mode_altered_reported_se_is_still_rejected():
    output, bases, raw, metadata = _inputs()
    rows = list(output[0])
    rows[0] = replace(rows[0], standard_error=rows[0].standard_error * 1.001)
    with pytest.raises(ValueError, match="reported slope and SE"):
        _bind(rows, bases, raw, metadata)


def test_common_mode_typed_package_roundtrip(tmp_path, monkeypatch):
    import tests.test_stark_publication_graph as graph_tests

    monkeypatch.setattr(graph_tests, "_correlated_slope_fixture", _common_mode_fixture)
    fixture = graph_tests._fixture(tmp_path)
    loaded = graph_tests._write(fixture, tmp_path / "report")
    graph = loaded.provenance_graph
    assert graph is not None
    assert type(graph).from_dict(graph.to_dict()).graph_id == graph.graph_id
    assert len(graph_tests._nodes(graph, "slope_estimate")) == 14
