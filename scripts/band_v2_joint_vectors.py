#!/usr/bin/env python3
"""Read-only 4AB descriptor replay: common-record and all-eligible OLS vectors."""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import csv
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from sers_core.band_observables import _eligible_reason, linear_slope

Row = dict[str, Any]
Descriptor = tuple[str, str, str]  # observable, window, background
DESCRIPTOR_ORDER: tuple[Descriptor, ...] = tuple(
    (name, window, background)
    for window in ("W_full", "W_inner")
    for background in ("B_endpoint", "B_none")
    for name in (
        ("A", "C", "C_f_0_25", "C_f_0_75", "C_half", "P")
        if window == "W_full" else ("A", "C", "P")
    )
)
DEFAULT_INPUT = ROOT / ".omc/state/band-v2-20261013/lead/v2-4ab-final/band_observables.json"
DEFAULT_OUTPUT = ROOT / ".omc/state/band-v2-20261013/joint-vectors-4ab"


def descriptor_label(descriptor: Descriptor) -> str:
    name, window, background = descriptor
    return f"{name}({window},{background})"


def _canonical_order(descriptor_order: Sequence[Descriptor]) -> tuple[Descriptor, ...]:
    order = tuple(dict.fromkeys(
        ("C_half" if name == "C_f_0_50" else name, window, background)
        for name, window, background in descriptor_order
    ))
    if not order or any(condition not in DESCRIPTOR_ORDER for condition in order):
        raise ValueError("Choose a nonempty subset of the 18 Stage 2 descriptor conditions.")
    return order


def _index_records(
    records: Sequence[Mapping[str, Any]],
) -> dict[str, dict[tuple[str, str], Mapping[str, Any]]]:
    indexed: dict[str, dict[tuple[str, str], Mapping[str, Any]]] = {}
    metadata: dict[str, tuple[Any, ...]] = {}
    for row in records:
        record_id = row["record_id"]
        condition = (row["window"], row["background"])
        identity = (row.get("region_id"), row["spot_id"], row["potential_v"])
        if record_id in metadata and metadata[record_id] != identity:
            raise ValueError(f"Inconsistent record metadata: {record_id}")
        metadata[record_id] = identity
        members = indexed.setdefault(record_id, {})
        if condition in members:
            raise ValueError(f"Duplicate record condition: {record_id}, {condition}")
        members[condition] = row
    return indexed


def build_joint_descriptor_vectors(
    records: Sequence[Mapping[str, Any]], descriptor_order: Sequence[Descriptor],
) -> tuple[np.ndarray, tuple[str, ...], tuple[Descriptor, ...], dict[str, dict[str, str]]]:
    """Return complete record vectors and explicit reasons for every excluded record.

    Input rows are the wide per-record/window/background rows in band_observables.json.
    Matrix rows and record IDs preserve first appearance in the input; columns preserve
    the requested order after replacing C_f_0_50 by C_half and retaining that alias once.
    Eligibility is the existing v2 OLS rule: finite value and recorded finite potential,
    independently of SE availability. No unavailable value is filled or substituted.
    """
    order = _canonical_order(descriptor_order)
    indexed = _index_records(records)
    values: list[list[float]] = []
    included: list[str] = []
    unavailable: dict[str, dict[str, str]] = {}
    for record_id, members in indexed.items():
        vector: list[float] = []
        reasons: dict[str, str] = {}
        for descriptor in order:
            name, window, background = descriptor
            row = members.get((window, background))
            reason = "missing_descriptor_condition" if row is None else _eligible_reason(row, name)
            if reason is not None:
                reasons[descriptor_label(descriptor)] = reason
            else:
                assert row is not None
                vector.append(float(row[name]))
        if reasons:
            unavailable[record_id] = reasons
        else:
            included.append(record_id)
            values.append(vector)
    return (
        np.asarray(values, dtype=float).reshape(len(included), len(order)),
        tuple(included), order, unavailable,
    )


def _ols_details(potentials: np.ndarray, values: np.ndarray, record_ids: Sequence[str]) -> Row:
    result = linear_slope(potentials, values)
    intercept = (
        float(np.mean(values - result.value * potentials)) if result.value is not None else None
    )
    return {
        "n": len(record_ids), "record_ids": list(record_ids),
        "slope": result.value, "intercept": intercept, "se": result.se,
        "reason": result.reason, "se_reason": result.se_reason,
        "potential_min_v": float(potentials.min()) if potentials.size else None,
        "potential_max_v": float(potentials.max()) if potentials.size else None,
        "residuals": (
            (values - intercept - result.value * potentials).tolist()
            if intercept is not None and result.value is not None else None
        ),
    }


def summarize_vectors(
    records: Sequence[Mapping[str, Any]], descriptor_order: Sequence[Descriptor] = DESCRIPTOR_ORDER,
) -> tuple[list[Row], list[Row], list[Row], list[Row]]:
    """Per-SPOT common OLS, all-eligible OLS, inclusion ledger and regression details."""
    common_rows: list[Row] = []
    eligible_rows: list[Row] = []
    sets: list[Row] = []
    diagnostics: list[Row] = []
    for spot in sorted({row["spot_id"] for row in records}):
        members = [row for row in records if row["spot_id"] == spot]
        values, record_ids, order, unavailable = build_joint_descriptor_vectors(
            members, descriptor_order,
        )
        indexed = _index_records(members)
        potentials = np.asarray([
            next(iter(indexed[record_id].values()))["potential_v"] for record_id in record_ids
        ], dtype=float)
        common: Row = {"spot_id": spot, "n_common": len(record_ids)}
        eligible: Row = {"spot_id": spot, "n_records": len(indexed)}
        for column, descriptor in enumerate(order):
            name, window, background = descriptor
            label = descriptor_label(descriptor)
            common_detail = _ols_details(potentials, values[:, column], record_ids)
            all_members = [
                rows[(window, background)] for rows in indexed.values()
                if (window, background) in rows
                and _eligible_reason(rows[(window, background)], name) is None
            ]
            all_detail = _ols_details(
                np.asarray([row["potential_v"] for row in all_members], dtype=float),
                np.asarray([row[name] for row in all_members], dtype=float),
                [row["record_id"] for row in all_members],
            )
            common[label], eligible[label] = common_detail["slope"], all_detail["slope"]
            diagnostics.append({
                "spot_id": spot, "descriptor": label,
                "common_ols": common_detail, "all_eligible_ols": all_detail,
            })
        common_rows.append(common)
        eligible_rows.append(eligible)
        for record_id, rows in indexed.items():
            row = next(iter(rows.values()))
            sets.append({
                "spot_id": spot, "n_total": len(indexed), "n_common": len(record_ids),
                "record_id": record_id, "potential_v": row["potential_v"],
                "included": record_id not in unavailable,
                "unavailable_reasons": unavailable.get(record_id, {}),
            })
    return common_rows, eligible_rows, sets, diagnostics


def _csv_text(rows: Sequence[Row]) -> str:
    from io import StringIO

    stream = StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({
            key: json.dumps(value, sort_keys=True, allow_nan=False)
            if isinstance(value, dict) else value
            for key, value in row.items()
        })
    return stream.getvalue()


def output_artifacts(input_path: Path) -> dict[str, str]:
    """Produce the five requested artifacts without modifying the input or filesystem."""
    source_bytes = input_path.read_bytes()
    source = json.loads(source_bytes)
    if source["protocol_version"] != "v2":
        raise ValueError("The input must contain v2 serialized descriptor records.")
    common, eligible, sets, diagnostics = summarize_vectors(source["records"])
    common_sizes = {row["spot_id"]: row["n_common"] for row in common}
    exclusions = [row for row in sets if not row["included"]]
    labels = [descriptor_label(condition) for condition in DESCRIPTOR_ORDER]
    manifest: Row = {
        "schema": "band-v2-joint-vectors-4ab", "schema_version": 1,
        "input_path": str(input_path.resolve()),
        "input_sha256": hashlib.sha256(source_bytes).hexdigest(),
        "protocol_version": "v2", "scientific_status": "EXPLORATORY_DESCRIPTIVE_ONLY",
        "native_gui_status": "NOT_APPLICABLE_CLI_REPLAY",
        "method": "OLS with intercept", "descriptor_order": labels,
        "descriptor_conditions": [list(condition) for condition in DESCRIPTOR_ORDER],
        "alias_rule": {
            "dropped": "C_f_0_50", "retained": "C_half", "window": "W_full",
            "backgrounds": ["B_none", "B_endpoint"],
            "inner_C_half": "outside_the_18_condition_stage2_set",
        },
        "common_set_sizes": common_sizes,
        "n_records": len(sets), "n_excluded_records": len(exclusions),
        "regression_diagnostics": diagnostics,
    }
    lines = [
        "# Exploratory 4AB joint descriptor vectors",
        "",
        "Read-only replay of the existing real v2 band_observables.json; no spectra",
        "are loaded, no preprocessing or descriptors are recomputed, and the",
        "original all-eligible OLS/WLS results remain unchanged.",
        "",
        "## Descriptor order and exact alias",
        "",
        "The 18 distinct Stage 2 conditions are ordered by (window, background,",
        "descriptor), lexicographically. CSV labels are descriptor(window,background),",
        "matching the simulated joint_vectors.csv order and naming.",
        "C_f_0_50 is dropped in favour of C_half, once per full-window background.",
        "The extra inner-window C_half is outside this Stage 2 comparison set.",
        "",
        *[f"{index}. `{label}`" for index, label in enumerate(labels, 1)],
        "",
        "## Record sets and regressions",
        "",
        "vectors_common_ols.csv contains one SPOT row of 18 OLS slopes, with an",
        "intercept, using the intersection where every descriptor has a finite value",
        "and the recorded potential is finite. SE availability does not affect OLS.",
        "vectors_all_eligible_ols.csv separately uses each descriptor's own eligible",
        "records. Empty slope cells are unavailable, never zero.",
        "common_sets.csv has one row per original record, included/excluded status",
        "and all descriptor-specific exclusion reasons. Record order is preserved.",
        "manifest.json binds the input SHA-256 and includes IDs, intercepts, residuals,",
        "counts, actual potential ranges, OLS SEs and slope/SE-unavailability reasons.",
        "",
        "A slopes have native processed-intensity * cm-1 / V units; all other",
        "slopes have cm-1 / V units. No cross-unit RMSE or pooled SE is calculated.",
        "These correlated descriptor slopes do not identify vibrational-frequency",
        "shifts. No covariance, response inversion, correction, threshold, new",
        "scientific acceptance criterion or holdout access is introduced.",
        "",
        "## Per-SPOT common-set sizes",
        "",
        "| SPOT | Included | Excluded |",
        "| --- | ---: | ---: |",
        *[
            f"| {row['spot_id']} | {row['n_common']} | "
            f"{eligible[index]['n_records'] - row['n_common']} |"
            for index, row in enumerate(common)
        ],
        "",
        "## Handoff",
        "",
        "software_status: generated replay; verification receipts accompany delivery.",
        "scientific_status: EXPLORATORY_DESCRIPTIVE_ONLY, not validation or inference.",
        "native_gui_status: NOT_APPLICABLE; the real surface is this CLI/output bundle.",
        "Open user decisions: none within this scoped replay.",
        "Do not modify frozen Stage 1/2 outputs or reinterpret 4AB as confirmatory.",
        "Next-cycle candidates: none authorized by this deliverable.",
        "",
    ]
    artifacts = {
        "vectors_common_ols.csv": _csv_text(common),
        "vectors_all_eligible_ols.csv": _csv_text(eligible),
        "common_sets.csv": _csv_text(sets),
        "README.md": "\n".join(lines),
    }
    manifest["outputs_sha256"] = {
        name: hashlib.sha256(text.encode("utf-8")).hexdigest() for name, text in artifacts.items()
    }
    artifacts["manifest.json"] = json.dumps(
        manifest, indent=2, sort_keys=True, allow_nan=False,
    ) + "\n"
    return artifacts


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--emit-patch", action="store_true",
        help="Emit an apply_patch bundle without filesystem writes.",
    )
    args = parser.parse_args()
    if args.output_dir.exists() and not args.emit_patch:
        raise FileExistsError(f"Use a fresh output directory: {args.output_dir}")
    artifacts = output_artifacts(args.input)
    if args.emit_patch:
        sys.stdout.write("*** Begin Patch\n")
        for name, text in artifacts.items():
            sys.stdout.write(f"*** Add File: {(args.output_dir / name).as_posix()}\n")
            sys.stdout.write("".join(f"+{line}\n" for line in text.splitlines()))
        sys.stdout.write("*** End Patch\n")
    else:
        args.output_dir.mkdir(parents=True, exist_ok=False)
        for name, text in artifacts.items():
            with (args.output_dir / name).open("w", encoding="utf-8", newline="") as stream:
                stream.write(text)
        print(json.dumps({
            "output_dir": str(args.output_dir),
            "common_set_sizes": json.loads(artifacts["manifest.json"])["common_set_sizes"],
        }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
