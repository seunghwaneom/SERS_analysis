"""Source-free full-cohort CN checkpoint evidence validation."""
from __future__ import annotations

from collections.abc import Mapping
from hashlib import sha256
import math
import re
import unicodedata
import numpy as np
from ._cpa_evidence_schema import JsonValue, _fail
from ._cpa_checkpoint_unit_bands import UnitRecordBinding, _parent, _basename
from .candidate_discovery import record_content_digests
from .cpa_batch_evidence import CompletedCPAUnit, decode_cn_result
from .pipeline import _validate_staged_record_identity
from .scenarios import analysis_plan_to_dict
from .types import ResolvedAnalysisPlan, SpectralRecord, canonical_json_bytes, canonical_sha256


def _spot_ids(record: SpectralRecord) -> tuple[str, str]:
    parent = _parent(record.filepath).casefold()
    name = next(
        value.strip()
        for value in (
            record.spot_letter,
            record.spot_folder,
            _basename(parent),
        )
        if value and value.strip()
    )
    qualified = parent + "::" + unicodedata.normalize("NFC", name)
    cohort = parent
    if re.fullmatch(
        r"spot[\s_-]*[a-z0-9]+",
        _basename(parent),
        flags=re.IGNORECASE,
    ):
        cohort = _parent(parent)
    return qualified, cohort


def _record_acquisition(
    record: SpectralRecord,
    target_id: str,
) -> Mapping[str, JsonValue]:
    metadata = record.metadata
    applied = metadata.get("is_voltage_applied", True)
    kind = metadata.get("voltage_kind", "applied" if applied else "none")
    if (
        type(applied) is not bool
        or not isinstance(kind, str)
        or kind not in {"applied", "ocv", "none", "unknown"}
        or applied != (kind == "applied")
        or not math.isfinite(record.voltage)
    ):
        _fail("CN evidence.acquisition", "has an invalid retained condition")
    x = np.ascontiguousarray(np.asarray(record.wavenumbers, dtype="<f8"))
    y = np.ascontiguousarray(np.asarray(record.intensities, dtype="<f8"))
    if x.ndim != 1 or y.shape != x.shape or x.size < 2:
        _fail("CN evidence.native", "requires paired native arrays")
    xy = np.column_stack((x, y)).astype("<f8", copy=False)
    qualified, cohort = _spot_ids(record)
    return {
        "target_id": target_id,
        "source_path": record.filepath,
        "voltage": float(record.voltage) or 0.0,
        "voltage_kind": kind,
        "is_voltage_applied": applied,
        "condition_reason": None,
        "suffix": int(record.suffix),
        "spot_folder": record.spot_folder,
        "spot_letter": record.spot_letter,
        "qualified_spot_id": qualified,
        "cohort_id": cohort,
        "timestamp": (
            record.datetime.isoformat() if record.datetime is not None else None
        ),
        "metadata_sha256": canonical_sha256(metadata),
        "native_x_sha256": sha256(x.tobytes()).hexdigest(),
        "native_x_shape": list(x.shape),
        "native_y_sha256": sha256(y.tobytes()).hexdigest(),
        "native_y_shape": list(y.shape),
        "native_xy_sha256": sha256(xy.tobytes()).hexdigest(),
        "native_xy_shape": list(xy.shape),
    }


def validate_cn_unit(
    unit: CompletedCPAUnit,
    bindings: tuple[UnitRecordBinding, ...],
    resolved_plan: ResolvedAnalysisPlan,
) -> None:
    result = decode_cn_result(unit.evidence_json)
    if not isinstance(result.plan, ResolvedAnalysisPlan):
        _fail("CN evidence.plan", "must remain resolved")
    expected_plan = analysis_plan_to_dict(resolved_plan)
    if canonical_json_bytes(analysis_plan_to_dict(result.plan)) != canonical_json_bytes(
        expected_plan
    ):
        _fail("CN evidence.plan", "differs from the checkpoint resolved plan")
    raw_records = result.raw_records
    if len(raw_records) != len(bindings):
        _fail("CN evidence.raw_records", "does not cover the complete cohort")
    for index, (record, binding) in enumerate(
        zip(raw_records, bindings, strict=True)
    ):
        expected = _record_acquisition(record, binding.target_id)
        if canonical_json_bytes(expected) != canonical_json_bytes(
            binding.acquisition
        ):
            _fail(
                f"CN evidence.raw_records[{index}]",
                "differs from its dependency acquisition",
            )
    candidate_paths = set(result.plan.candidates.record_ids)
    raw_paths = {record.filepath for record in raw_records}
    if candidate_paths != raw_paths:
        _fail("CN evidence.raw_records", "differs from resolved-plan membership")
    _validate_staged_record_identity(list(raw_records), result.plan)
    if record_content_digests(list(raw_records)) != result.plan.candidates.record_digests:
        _fail("CN evidence.raw_records", "differs from staged content digests")
    fits = result.region_results[0].fits
    if len(fits) != len(bindings) or not all(fit.success for fit in fits):
        _fail("CN evidence.fits", "requires one successful fit for every member")
