from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from threading import Event, Lock
from typing import Callable, Protocol

import numpy as np

from sers_core.cpa_band import CPABandResult, CPABandSettings, compare_cpa_band
from sers_core.cpa_preset import P0CPAPreset
from sers_core.explorer_redesign import build_staged_decision_cards
from sers_core.frozen_export import BandResultPayload, make_band_result_payload
from sers_core.io import load_spectral_record
from sers_core.models import pseudo_voigt
from sers_core.session_workflow import SessionWorkflow
from sers_core.types import AnalysisResult, CancelCheck, SpectralRecord


@dataclass(frozen=True, slots=True)
class ScalarHierarchyFixture:
    records: tuple[SpectralRecord, ...]
    band_results: tuple[tuple[str, str, BandResultPayload], ...]


@dataclass(frozen=True, slots=True)
class ActualCCFixture:
    records: tuple[SpectralRecord, ...]
    results: tuple[CPABandResult, ...]


class CCEngine(Protocol):
    def __call__(
        self,
        record: SpectralRecord,
        settings: CPABandSettings,
        *,
        cancel_check: CancelCheck | None = None,
    ) -> CPABandResult: ...


@dataclass(frozen=True, slots=True)
class RecoveryCCFixture:
    records: tuple[SpectralRecord, ...]
    settings: CPABandSettings
    second_entered: Event
    release_second: Event
    engine: CCEngine
    call_count: Callable[[], int]


def _write_asc(path: Path, x: np.ndarray, y: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = "\n".join(
        f"{wavenumber:.9f} {intensity:.9f}"
        for wavenumber, intensity in zip(x, y, strict=True)
    )
    path.write_text(
        "Date and Time: Mon Jan 06 12:00:00 2026\n"
        "Accumulations: 5\nExposure Time: 10\n"
        f"{rows}\n",
        encoding="utf-8",
    )


def scalar_hierarchy_fixture(root: Path) -> ScalarHierarchyFixture:
    """Build fixture S without invoking a numerical fitting engine."""
    source = root / "fixture-s" / "cpa" / "Au"
    x = np.linspace(1930.0, 2100.0, 121)
    specs = (
        ("SPOTA", "cpa_SPOTA_+0.2V.asc", 2000.0),
        ("SPOTA", "cpa_SPOTA_+0.2V1.asc", 2004.0),
        ("SPOTB", "cpa_SPOTB_+0.2V.asc", 2010.0),
    )
    records: list[SpectralRecord] = []
    payloads: list[tuple[str, str, BandResultPayload]] = []
    for index, (spot, filename, center) in enumerate(specs):
        y = 100.0 + np.exp(-0.5 * ((x - center) / 8.0) ** 2)
        path = source / spot / filename
        _write_asc(path, x, y)
        record = load_spectral_record(str(path.resolve()))
        records.append(record)
        fitted = 100.0 + np.exp(-0.5 * ((x - center) / 8.0) ** 2)
        component = fitted - 100.0
        payloads.append((
            f"scalar-target-{index}",
            "CC",
            make_band_result_payload(
                x=x,
                raw_y=y,
                fitted_y=fitted,
                components=(component,),
                residuals=y - fitted,
                scores={"pseudo_voigt/1": {"eligible": True}},
                model_evidence={
                    "fits": [{
                        "choice": {
                            "family": "pseudo_voigt",
                            "component_count": 1,
                            "key": "pseudo_voigt/1",
                        },
                        "run_kind": "primary",
                        "bounds_cm1": [1930.0, 2100.0],
                        "eligible": True,
                        "centers_cm1": [center],
                        "fwhm_cm1": [18.84],
                        "heights_counts": [1.0],
                        "component_areas": [float(np.trapezoid(component, x))],
                        "band_area": float(np.trapezoid(component, x)),
                        "band_centroid_cm1": center,
                    }],
                    "sensitivity_fits": [],
                },
                review_state={"status": "preferred"},
                metadata=record.metadata,
                provenance={"fixture": "scalar_only_no_fitting"},
            ),
        ))
    return ScalarHierarchyFixture(tuple(records), tuple(payloads))


def _actual_cc_records(source_root: Path) -> tuple[SpectralRecord, ...]:
    source = source_root / "cpa" / "Au"
    x = np.linspace(1700.0, 2420.0, 1200)
    x[1::2] += 0.003
    records: list[SpectralRecord] = []
    for spot, filename, shift in (
        ("SPOTA", "cpa_SPOTA_+0.2V.asc", 0.0),
        ("SPOTA", "cpa_SPOTA_+0.2V1.asc", 0.15),
        ("SPOTB", "cpa_SPOTB_+0.2V.asc", -0.1),
    ):
        background = 800.0 + 0.2 * (x - 1700.0)
        peak = 2000.0 / (1.0 + ((x - (1998.0 + shift)) / 10.0) ** 2)
        path = source / spot / filename
        _write_asc(path, x, background + peak)
        records.append(load_spectral_record(str(path.resolve())))
    return tuple(records)


def _fast_cc_settings() -> CPABandSettings:
    return CPABandSettings(
        starts=2,
        asymmetric_starts=2,
        max_optimization_rounds=1,
        check_sensitivity=False,
    )


def actual_cc_fixture(root: Path) -> ActualCCFixture:
    """Build fixture C through ASC parsing and the real CC engine."""
    records = _actual_cc_records(root / "fixture-c-cc")
    settings = _fast_cc_settings()
    return ActualCCFixture(
        records,
        tuple(compare_cpa_band(record, settings) for record in records),
    )


def recovery_cc_fixture(root: Path) -> RecoveryCCFixture:
    """Build fixture R with a pre-trigger second-unit barrier around the real engine."""
    records = _actual_cc_records(root / "fixture-r")
    settings = _fast_cc_settings()
    second_entered = Event()
    release_second = Event()
    lock = Lock()
    calls = 0

    def engine(
        record: SpectralRecord,
        actual_settings: CPABandSettings,
        *,
        cancel_check: CancelCheck | None = None,
    ) -> CPABandResult:
        nonlocal calls
        with lock:
            calls += 1
            current = calls
        if current == 2:
            second_entered.set()
            if not release_second.wait(timeout=30.0):
                raise TimeoutError("fixture R second-unit barrier was not released")
        return compare_cpa_band(record, actual_settings, cancel_check=cancel_check)

    def call_count() -> int:
        with lock:
            return calls

    return RecoveryCCFixture(
        records,
        settings,
        second_entered,
        release_second,
        engine,
        call_count,
    )


def actual_cn_result(root: Path) -> AnalysisResult:
    """Build fixture C through real parsing, review, decision, and coupled CN fitting."""
    source = root / "fixture-c-cn" / "cpa" / "Au" / "SPOTA"
    x = np.linspace(2160.0, 2320.0, 321)
    rng = np.random.default_rng(47)
    for voltage in (-0.4, -0.2, 0.0, 0.2):
        y = 80.0 + 0.025 * (x - 2240.0)
        y += pseudo_voigt(x, 160.0, 2240.0 + 2.0 * voltage, 4.0, 0.45)
        y += rng.normal(0.0, 0.08, x.size)
        _write_asc(source / f"cpa_{voltage:+.1f}V.asc", x, y)

    workflow = SessionWorkflow()
    try:
        workflow.configure(
            str((root / "fixture-c-cn" / "cpa").resolve()),
            2190.0,
            2260.0,
            baseline="endpoint",
        )
        workflow.discover()
        candidate = min(
            workflow.draft.candidates.candidates,
            key=lambda item: abs(item.center_cm1 - 2240.0),
        )
        workflow.select_candidates((candidate.candidate_id,))
        workflow.assess()
        card, = build_staged_decision_cards(workflow.draft)
        workflow.decide(
            card.region_id,
            card.recommendation or card.eligible_choices[0],
        )
        default = P0CPAPreset()
        fast = P0CPAPreset(
            cc_fit_range_cm1=default.cc_fit_range_cm1,
            cn_search_range_cm1=default.cn_search_range_cm1,
            display_range_cm1=default.display_range_cm1,
            settings=replace(
                default.cc_settings,
                starts=2,
                asymmetric_starts=2,
                max_optimization_rounds=1,
                check_sensitivity=False,
            ),
        )
        workflow.freeze_cpa_batch(
            selected_bands=("CN",),
            permit_unconfirmed_analysis=True,
            approvals={
                "source": True,
                "candidate_model": True,
                "review": True,
                "roles": True,
            },
            preset=fast,
        )
        workflow.run_cpa_batch()
        result = workflow.result
        assert result is not None
        return result
    finally:
        workflow.close()
