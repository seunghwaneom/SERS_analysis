"""Synthetic contracts for common-record 4AB descriptor-vector replay."""

import csv
import hashlib
from io import StringIO
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from scripts import band_v2_joint_vectors as joint


def _records() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for index, potential in enumerate((-0.6, -0.4, -0.2, 0.0)):
        for window in ("W_full", "W_inner"):
            for background in ("B_none", "B_endpoint"):
                row: dict[str, Any] = {
                    "region_id": "CN", "spot_id": "A", "record_id": f"record-{index}",
                    "potential_v": potential, "window": window, "background": background,
                }
                for column, (name, selected_window, selected_background) in enumerate(
                    joint.DESCRIPTOR_ORDER,
                ):
                    if (window, background) == (selected_window, selected_background):
                        row[name] = 100.0 + (column + 1) * potential
                        row[f"{name}_reason"] = None
                        row[f"{name}_se"] = None
                if window == "W_full":
                    row["C_f_0_50"] = row["C_half"]
                rows.append(row)
    return rows


def test_stage2_order_and_alias_are_eighteen_unique_conditions():
    order = joint.DESCRIPTOR_ORDER
    assert len(order) == len(set(order)) == 18
    assert order == tuple(sorted(order, key=lambda condition: (condition[1], condition[2], condition[0])))
    assert sum(name == "C_half" for name, _, _ in order) == 2
    assert all(name != "C_f_0_50" for name, _, _ in order)
    assert all(window == "W_full" for name, window, _ in order if name.startswith("C_f"))
    assert all(name != "C_half" for name, window, _ in order if window == "W_inner")


def test_joint_vectors_preserve_record_order_and_ignore_missing_se():
    records = _records()
    records = records[8:12] + records[:8] + records[12:]
    values, record_ids, order, unavailable = joint.build_joint_descriptor_vectors(
        records, joint.DESCRIPTOR_ORDER,
    )
    assert record_ids == ("record-2", "record-0", "record-1", "record-3")
    assert order == joint.DESCRIPTOR_ORDER
    assert unavailable == {}
    np.testing.assert_allclose(
        values, 100.0 + np.asarray([-0.2, -0.6, -0.4, 0.0])[:, None] * np.arange(1, 19),
    )


def test_half_alias_is_replaced_once_and_requested_order_preserved():
    values, record_ids, order, unavailable = joint.build_joint_descriptor_vectors(
        _records(),
        (("C_f_0_50", "W_full", "B_none"), ("C", "W_full", "B_none"),
         ("C_half", "W_full", "B_none")),
    )
    assert order == (("C_half", "W_full", "B_none"), ("C", "W_full", "B_none"))
    assert record_ids == ("record-0", "record-1", "record-2", "record-3")
    assert values.shape == (4, 2)
    assert unavailable == {}


def test_common_intersection_and_all_eligible_ols_are_distinct():
    records = _records()
    last = next(row for row in records if (
        row["record_id"], row["window"], row["background"]
    ) == ("record-3", "W_full", "B_none"))
    last["P"], last["P_reason"] = None, "vertex_outside_neighbors"
    last["C"] += 10.0
    common, eligible, sets, diagnostics = joint.summarize_vectors(records)
    assert common[0]["n_common"] == 3
    assert eligible[0]["n_records"] == 4
    for column, descriptor in enumerate(joint.DESCRIPTOR_ORDER):
        label = joint.descriptor_label(descriptor)
        assert common[0][label] == pytest.approx(column + 1)
        if descriptor not in (("C", "W_full", "B_none"), ("P", "W_full", "B_none")):
            assert eligible[0][label] == pytest.approx(column + 1)
    c_label = "C(W_full,B_none)"
    assert eligible[0][c_label] != pytest.approx(common[0][c_label])
    excluded = [row for row in sets if not row["included"]]
    assert len(excluded) == 1
    assert excluded[0]["record_id"] == "record-3"
    assert excluded[0]["unavailable_reasons"] == {
        "P(W_full,B_none)": "vertex_outside_neighbors",
    }
    detail = next(row for row in diagnostics if row["descriptor"] == c_label)
    assert detail["common_ols"]["intercept"] == pytest.approx(100.0)
    assert detail["common_ols"]["record_ids"] == ["record-0", "record-1", "record-2"]
    np.testing.assert_allclose(detail["common_ols"]["residuals"], 0.0, atol=1e-12)
    assert detail["all_eligible_ols"]["n"] == 4


def test_every_unavailable_reason_is_preserved_without_filling():
    records = _records()
    records = [
        row for row in records if (
            row["record_id"], row["window"], row["background"]
        ) != ("record-0", "W_inner", "B_none")
    ]
    for row in records:
        if row["record_id"] == "record-1" and row["window"] == "W_full":
            row["C"] = float("inf")
            row["P"] = None
            row["P_reason"] = "non_concave"
        if row["record_id"] == "record-2":
            row["potential_v"] = None
    values, record_ids, order, unavailable = joint.build_joint_descriptor_vectors(
        records, joint.DESCRIPTOR_ORDER,
    )
    assert record_ids == ("record-3",)
    assert values.shape == (1, 18)
    assert unavailable["record-0"] == {
        f"{name}(W_inner,B_none)": "missing_descriptor_condition" for name in ("A", "C", "P")
    }
    assert unavailable["record-1"]["C(W_full,B_none)"] == "non_finite_observable"
    assert unavailable["record-1"]["P(W_full,B_endpoint)"] == "non_concave"
    assert len(unavailable["record-2"]) == len(order)
    assert set(unavailable["record-2"].values()) == {"non_finite_potential"}


def test_empty_common_matrix_and_unavailable_slopes_are_not_zero():
    records = _records()[:4]
    records[0]["C"], records[0]["C_reason"] = None, "masked_native_support"
    values, ids, _, reasons = joint.build_joint_descriptor_vectors(records, joint.DESCRIPTOR_ORDER)
    assert values.shape == (0, 18)
    assert ids == ()
    assert reasons["record-0"]["C(W_full,B_none)"] == "masked_native_support"
    common, _, _, details = joint.summarize_vectors(records)
    assert common[0]["n_common"] == 0
    assert all(common[0][joint.descriptor_label(condition)] is None
               for condition in joint.DESCRIPTOR_ORDER)
    assert all(row["common_ols"]["reason"] == "fewer_than_two_records" for row in details)


def test_two_record_slope_has_no_residual_se_and_no_span_is_explicit():
    records = _records()[:8]
    _, _, _, details = joint.summarize_vectors(records)
    assert all(row["common_ols"]["slope"] is not None for row in details)
    assert all(row["common_ols"]["se"] is None for row in details)
    assert all(row["common_ols"]["se_reason"] == "no_residual_degrees_of_freedom"
               for row in details)
    for row in records:
        row["potential_v"] = -0.6
    common, _, _, details = joint.summarize_vectors(records)
    assert common[0]["n_common"] == 2
    assert all(row["common_ols"]["reason"] == "no_potential_span" for row in details)
    assert all(row["common_ols"]["slope"] is None for row in details)


def test_duplicate_conditions_and_conflicting_metadata_are_rejected():
    records = _records()
    with pytest.raises(ValueError, match="Duplicate record condition"):
        joint.build_joint_descriptor_vectors([*records, records[0]], joint.DESCRIPTOR_ORDER)
    records[1]["potential_v"] = -0.5
    with pytest.raises(ValueError, match="Inconsistent record metadata"):
        joint.build_joint_descriptor_vectors(records, joint.DESCRIPTOR_ORDER)


def test_multiple_spots_do_not_pool_regressions():
    records = _records()
    records += [{**row, "spot_id": "B", "record_id": f"B-{row['record_id']}"} for row in records]
    for row in records:
        if row["spot_id"] == "B":
            row["C"] *= 2
    common, _, sets, details = joint.summarize_vectors(records)
    assert [row["spot_id"] for row in common] == ["A", "B"]
    label = "C(W_full,B_none)"
    assert common[1][label] == pytest.approx(2 * common[0][label])
    assert len(sets) == 8
    assert len(details) == 2 * 18


def test_artifacts_bind_input_and_preserve_column_order(tmp_path: Path):
    input_path = tmp_path / "band_observables.json"
    input_path.write_text(
        json.dumps({"protocol_version": "v2", "records": _records()}), encoding="utf-8",
    )
    original = input_path.read_bytes()
    artifacts = joint.output_artifacts(input_path)
    assert input_path.read_bytes() == original
    assert set(artifacts) == {
        "vectors_common_ols.csv", "vectors_all_eligible_ols.csv", "common_sets.csv",
        "README.md", "manifest.json",
    }
    manifest = json.loads(artifacts["manifest.json"])
    assert manifest["input_sha256"] == hashlib.sha256(original).hexdigest()
    assert manifest["common_set_sizes"] == {"A": 4}
    assert manifest["alias_rule"]["retained"] == "C_half"
    assert manifest["alias_rule"]["dropped"] == "C_f_0_50"
    labels = [joint.descriptor_label(condition) for condition in joint.DESCRIPTOR_ORDER]
    assert manifest["descriptor_order"] == labels
    for name in ("vectors_common_ols.csv", "vectors_all_eligible_ols.csv"):
        csv_rows = csv.DictReader(StringIO(artifacts[name]))
        assert csv_rows.fieldnames is not None
        assert csv_rows.fieldnames[2:] == labels
        assert len(list(csv_rows)) == 1
    for name, digest in manifest["outputs_sha256"].items():
        assert hashlib.sha256(artifacts[name].encode("utf-8")).hexdigest() == digest
    sets = list(csv.DictReader(StringIO(artifacts["common_sets.csv"])))
    assert len(sets) == 4
    assert all(json.loads(row["unavailable_reasons"]) == {} for row in sets)
