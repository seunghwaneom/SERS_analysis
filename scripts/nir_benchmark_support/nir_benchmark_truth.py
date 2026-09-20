"""Construct scorer inputs only after truth-free evidence is sealed."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Sequence

import numpy as np

from .nir_candidate_inputs import CandidateDriverError
from sers_core.nir_publication_benchmark_types import BenchmarkIdentity
from sers_core.nir_publication_effect_types import CohortId, EffectValues, KnownEffectTruth
from sers_core.nir_publication_recovery_types import (
    ComponentId,
    RecordId,
    RecoveryTruthComponent,
    RecoveryTruthRecord,
)


def _ordinary_span(voltage: Sequence[float], values: Sequence[float]) -> float:
    x_mean = sum(voltage) / len(voltage)
    y_mean = sum(values) / len(values)
    slope = sum((x - x_mean) * (y - y_mean) for x, y in zip(voltage, values, strict=True)) / sum(
        (x - x_mean) ** 2 for x in voltage
    )
    return slope * (max(voltage) - min(voltage))


def load_recovery_truth(
    corpus_root: Path,
    identities: tuple[BenchmarkIdentity, ...],
) -> tuple[RecoveryTruthRecord, ...]:
    """Load independent arrays/design and retain every synthetic truth component."""
    design = json.loads((corpus_root / "design.json").read_text(encoding="utf-8"))
    factor_rows = design["selected_factor_design"]["factor_rows"]
    with np.load(corpus_root / "truth.npz", allow_pickle=False) as source:
        count = np.array(source["component_count"], dtype=np.int64, copy=True)
        center = np.array(source["center_cm1"], dtype=np.float64, copy=True)
        fwhm = np.array(source["fwhm_cm1"], dtype=np.float64, copy=True)
        height = np.array(source["height"], dtype=np.float64, copy=True)
        area = np.array(source["area"], dtype=np.float64, copy=True)
    records: list[RecoveryTruthRecord] = []
    for index, identity in enumerate(identities):
        if identity.kind != "synthetic_recovery_and_intervals":
            continue
        if identity.cell_index is None:
            raise CandidateDriverError("Synthetic record lacks cell index.")
        factor = factor_rows[identity.cell_index]
        components = tuple(
            RecoveryTruthComponent(
                ComponentId(f"truth-{component}"),
                float(center[index, component]),
                float(fwhm[index, component]),
                float(height[index, component]),
                float(area[index, component]),
                float(height[index, component]),
            )
            for component in range(int(count[index]))
        )
        records.append(RecoveryTruthRecord(
            RecordId(identity.record_id),
            str(factor["shape"]),
            str(factor["noise"]),
            str(factor["baseline"]),
            float(factor["sampling_step_cm1"]),
            components,
        ))
    return tuple(records)


def load_known_effect_truth(
    corpus_root: Path,
    identities: tuple[BenchmarkIdentity, ...],
) -> tuple[KnownEffectTruth, ...]:
    """Derive effect directions exclusively from independent quantity arrays."""
    with np.load(corpus_root / "truth.npz", allow_pickle=False) as source:
        arrays = {
            name: np.array(source[name], dtype=np.float64, copy=True)
            for name in ("center_cm1", "fwhm_cm1", "height", "area")
        }
    groups: dict[int, list[tuple[int, BenchmarkIdentity]]] = {}
    for index, identity in enumerate(identities):
        if identity.kind == "known_voltage_change_recovery":
            if identity.cohort_index is None:
                raise CandidateDriverError("Known-effect record lacks cohort index.")
            groups.setdefault(identity.cohort_index, []).append((index, identity))
    truths: list[KnownEffectTruth] = []
    for cohort_index, members in sorted(groups.items()):
        scans: dict[tuple[int, int], list[tuple[int, BenchmarkIdentity]]] = {}
        for member in members:
            identity = member[1]
            if identity.physical_spot_index is None or identity.scan_index is None:
                raise CandidateDriverError("Known-effect record lacks hierarchy.")
            scans.setdefault((identity.physical_spot_index, identity.scan_index), []).append(member)
        effects: dict[str, float] = {}
        for name, values in arrays.items():
            contrasts = []
            for rows in scans.values():
                ordered = sorted(rows, key=lambda item: float(item[1].voltage_v or 0.0))
                voltage = [float(item.voltage_v or 0.0) for _, item in ordered]
                raw = [float(values[index, 0]) for index, _ in ordered]
                zero = raw[voltage.index(0.0)]
                relative = [value - zero for value in raw] if name in {"center_cm1", "fwhm_cm1"} else [value / zero for value in raw]
                contrasts.append(_ordinary_span(voltage, relative))
            effect = sum(contrasts) / len(contrasts)
            effects[name] = 0.0 if math.isclose(effect, 0.0, abs_tol=1e-12) else effect
        truths.append(KnownEffectTruth(
            CohortId(f"known-changing-cohorts-v1-{cohort_index:04d}"),
            EffectValues(effects["center_cm1"], effects["fwhm_cm1"], effects["height"], effects["area"]),
        ))
    return tuple(truths)
