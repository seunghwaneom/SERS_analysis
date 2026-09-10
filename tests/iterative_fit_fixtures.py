from __future__ import annotations

from hashlib import sha256
from pathlib import Path

import numpy as np

from sers_core.fitters import RegionModelInput, build_voltage_matrices
from sers_core.models import composite_pseudo_voigt
from sers_core.types import (
    PeakCandidate,
    SelectedRegion,
    SpectralRecord,
    freeze_json_mapping,
)


DEEP_MATRIX_ID = "b4f803b38271f5d021214ad208dbba82ab8ef35f9d61075a109063f3c3e493f6"
DEEP_MATRIX_INPUT_SHA256 = "c805f76165f0e3f2e2e3c94188fa5075396106d1527f0850eae5ede7d2f55701"
DEEP_COHORT_FILE_SHA256 = (
    "93c82a75b0fdfe728c004e0e2917303a1b7f1abb941f7476746d5e4f001a23d7",
    "9ea18dc4f5cabded32a5261d369c746c67aeaf639345786a2039d932ecb3f882",
    "1b9c5fa7a507dfc3efaea4204fb6c909de10f5184b4d137d92047435e4fc67e9",
)


def deep_underconvergence_fixture(
    *, candidate_flags: tuple[str, ...] = (),
) -> tuple[SelectedRegion, RegionModelInput, dict[str, SpectralRecord]]:
    """Return the byte-frozen real-solver case that needs rounds four to six."""
    centers = np.asarray((12.0, 24.0, 36.0), dtype=np.float64)
    region = SelectedRegion(
        "pilot-deep",
        (0.0, 48.0),
        tuple(f"candidate-{index}" for index in range(3)),
        "cli_plan",
        "Frozen post-round-three recovery pilot.",
    )
    paths: list[str] = []
    x_values: list[np.ndarray] = []
    y_values: list[np.ndarray] = []
    records: dict[str, SpectralRecord] = {}
    for row, voltage in enumerate((-0.5, 0.0, 0.5)):
        x = np.linspace(0.0, 48.0, 121, dtype=np.float64)
        parameters: list[float] = []
        for component, center in enumerate(centers):
            parameters.extend(
                (
                    10.0 + component + voltage,
                    center + voltage * (component + 1) * 0.2,
                    1.8 + 0.1 * component,
                    0.3 + 0.07 * component,
                )
            )
        y = composite_pseudo_voigt(
            x,
            np.asarray(parameters),
            family="pseudo_voigt",
            component_count=3,
        ) + 0.0002 * np.sin(x * 1.7 + row)
        path = f"C:/synthetic/numerical-pilot/deep-{row}-{voltage:+.2f}V.asc"
        paths.append(path)
        x_values.append(x)
        y_values.append(y)
        records[path] = SpectralRecord(
            path,
            None,
            voltage,
            row,
            "numerical-pilot",
            None,
            x.copy(),
            y.copy(),
            {"is_voltage_applied": True, "voltage_label": f"{voltage} V"},
        )
    candidates = tuple(
        PeakCandidate(
            f"candidate-{index}",
            float(center),
            10.0 + index,
            4.2,
            3,
            3,
            1.0,
            (),
            candidate_flags,
        )
        for index, center in enumerate(centers)
    )
    inputs = RegionModelInput(
        tuple(paths),
        tuple(paths),
        tuple(x_values),
        tuple(y_values),
        tuple(np.ones(x.size, dtype=bool) for x in x_values),
        tuple(np.full(x.size, 0.08) for x in x_values),
        tuple(np.zeros(x.size) for x in x_values),
        candidates,
        freeze_json_mapping({"method": "synthetic"}),
    )
    matrix = build_voltage_matrices(region, inputs, records)[0]
    assert matrix.matrix_id == DEEP_MATRIX_ID
    assert matrix.matrix_input_sha256 == DEEP_MATRIX_INPUT_SHA256
    return region, inputs, records


def saturated_one_peak_fixture() -> tuple[
    SelectedRegion, RegionModelInput, dict[str, SpectralRecord]
]:
    """Return a convergent fit carrying an immutable saturation rejection."""
    region = SelectedRegion(
        "pilot-one-peak",
        (2200.0, 2230.0),
        ("peak-0",),
        "manual",
        "Frozen saturated numerical control.",
    )
    x = np.linspace(2200.0, 2230.0, 301, dtype=np.float64)
    paths: list[str] = []
    values: list[np.ndarray] = []
    records: dict[str, SpectralRecord] = {}
    for voltage in (-0.4, 0.0, 0.4):
        parameters = np.asarray(
            (25.0 + voltage, 2210.0 + voltage, 1.7, 0.4),
            dtype=np.float64,
        )
        y = composite_pseudo_voigt(
            x,
            parameters,
            family="pseudo_voigt",
            component_count=1,
        ) + 0.002 * np.sin(x / 3.0 + voltage)
        path = f"C:/synthetic/numerical-pilot/sample-{voltage:+.1f}V.asc"
        paths.append(path)
        values.append(y)
        records[path] = SpectralRecord(
            path,
            None,
            voltage,
            0,
            "numerical-pilot",
            None,
            x.copy(),
            y.copy(),
            {"is_voltage_applied": True, "voltage_label": f"{voltage:+.1f} V"},
        )
    candidate = PeakCandidate(
        "peak-0", 2210.0, 25.0, 4.5, 3, 3, 1.0, (), ("possible_saturation",)
    )
    inputs = RegionModelInput(
        tuple(paths),
        tuple(paths),
        tuple(x.copy() for _ in paths),
        tuple(values),
        tuple(np.ones(x.size, dtype=bool) for _ in paths),
        tuple(np.full(x.size, 0.08) for _ in paths),
        tuple(np.zeros(x.size) for _ in paths),
        (candidate,),
        freeze_json_mapping({"provider": "synthetic"}),
    )
    return region, inputs, records


def write_deep_cohort(tmp_path: Path) -> tuple[Path, tuple[str, ...]]:
    """Materialize the deterministic three-file workflow cohort before fitting."""
    source = tmp_path / "iterative-fit-cohort"
    source.mkdir()
    x = np.linspace(2200.0, 2248.0, 121, dtype=np.float64)
    rng = np.random.default_rng(7)
    paths: list[Path] = []
    for row, voltage in enumerate((-0.5, 0.0, 0.5)):
        parameters: list[float] = []
        for component, center in enumerate((2212.0, 2224.0, 2236.0)):
            parameters.extend(
                (
                    10.0 + component + voltage,
                    center,
                    1.8 + 0.1 * component,
                    0.3 + 0.07 * component,
                )
            )
        y = (
            composite_pseudo_voigt(
                x,
                np.asarray(parameters),
                family="pseudo_voigt",
                component_count=3,
            )
            + 0.0002 * np.sin((x - 2200.0) * 1.7 + row)
            + rng.normal(0.0, 0.08, x.size)
            + 5.0
        )
        path = source / f"sample_{voltage:+.1f}V.asc"
        np.savetxt(path, np.column_stack((x, y)))
        paths.append(path)
    hashes = tuple(sha256(path.read_bytes()).hexdigest() for path in paths)
    assert hashes == DEEP_COHORT_FILE_SHA256
    return source, hashes
