"""P0 AC-11: real-data smoke run over the external CPA folder.

Skipped in CI when the external data folder is absent.  Run with::

    pytest tests/test_p0_real_data_smoke.py -v -rA -m real_data_smoke

Verification categories reported:
- real_data_smoke: this module (35 ASC / 35 SIF / 5×7 / 1650 pairs)
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest

from sers_core.io import load_spectral_data

pytestmark = pytest.mark.real_data_smoke

_DEFAULT_CPA_ROOT = "D:/Google/KAIST/_CCM/SERS/NIR/20260826/Ag/CPA"
_ENV_VAR = "SERS_P0_CPA_SMOKE_ROOT"

_EXPECTED_SPOTS = frozenset({"A", "B", "C", "D", "E"})
_EXPECTED_VOLTAGES = frozenset({-0.6, -0.5, -0.4, -0.3, -0.2, -0.1, 0.0})
_EXPECTED_PAIRS = 1650
_EXPECTED_ASC_COUNT = 35
_EXPECTED_SIF_COUNT = 35
_FIRST_X_LITERAL = 1651.5835


def _cpa_root() -> Path:
    raw = os.environ.get(_ENV_VAR, _DEFAULT_CPA_ROOT)
    return Path(raw)


@pytest.fixture(scope="module")
def cpa_root() -> Path:
    root = _cpa_root()
    if not root.exists():
        pytest.skip(
            f"Real CPA data folder not found; set {_ENV_VAR} or place data at "
            f"{_DEFAULT_CPA_ROOT!r}."
        )
    return root


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_real_data_smoke_35_targets(cpa_root: Path, tmp_path: Path) -> None:
    """Full smoke assertion: 35 ASC + 35 SIF, 5×7 matrix, 1650 pairs, originals unchanged."""
    # ── Snapshot originals (both .asc and .sif) before any load ──────────────
    all_asc = sorted(cpa_root.rglob("*.asc"))
    all_sif = sorted(cpa_root.rglob("*.sif"))
    before_hashes = {
        str(p): _sha256_file(p) for p in (*all_asc, *all_sif)
    }

    # ── Run admission ─────────────────────────────────────────────────────────
    result = load_spectral_data(str(cpa_root))

    # ── 35 ASC targets admitted ───────────────────────────────────────────────
    assert len(result.discovered) == _EXPECTED_ASC_COUNT, (
        f"Expected {_EXPECTED_ASC_COUNT} discovered ASC files; got {len(result.discovered)}"
    )
    assert len(result.loaded) == _EXPECTED_ASC_COUNT, (
        f"Expected {_EXPECTED_ASC_COUNT} loaded targets; got {len(result.loaded)}"
    )
    assert not result.skipped, (
        f"Expected no skipped files; got {[e.filepath for e in result.skipped]}"
    )

    records = result.records
    assert len(records) == _EXPECTED_ASC_COUNT

    # ── 35 corresponding SIF assets (same-directory, same-stem) ──────────────
    missing_sif: list[str] = []
    for entry in result.loaded:
        asc_path = Path(entry.filepath)
        sif_path = asc_path.with_suffix(".sif")
        if not sif_path.exists():
            missing_sif.append(asc_path.name)
    assert not missing_sif, (
        f"Missing same-stem SIF files for: {missing_sif}"
    )
    # Total SIF count under root must equal 35
    sif_count = sum(1 for _ in cpa_root.rglob("*.sif"))
    assert sif_count == _EXPECTED_SIF_COUNT, (
        f"Expected {_EXPECTED_SIF_COUNT} SIF files under root; found {sif_count}"
    )

    # ── 5 SPOT × 7 potential matrix ───────────────────────────────────────────
    spot_letters = {r.spot_letter for r in records}
    voltages = {r.voltage for r in records}
    cells = {(r.spot_letter, r.voltage) for r in records}
    assert spot_letters == _EXPECTED_SPOTS, (
        f"Expected spots {_EXPECTED_SPOTS}; got {spot_letters}"
    )
    assert voltages == _EXPECTED_VOLTAGES, (
        f"Expected voltages {_EXPECTED_VOLTAGES}; got {voltages}"
    )
    assert len(cells) == _EXPECTED_ASC_COUNT, (
        f"Expected {_EXPECTED_ASC_COUNT} unique (spot, voltage) cells; got {len(cells)}"
    )

    # ── Exactly 1650 native x/count pairs per ASC ─────────────────────────────
    for entry in result.loaded:
        rec = entry.record
        assert rec is not None
        pair_count = len(rec.wavenumbers)
        assert pair_count == _EXPECTED_PAIRS, (
            f"{Path(entry.filepath).name}: expected {_EXPECTED_PAIRS} pairs; got {pair_count}"
        )
        assert len(rec.intensities) == _EXPECTED_PAIRS

        # asc_parse metadata must confirm no data loss
        parse_meta = rec.metadata.get("asc_parse", {})
        assert parse_meta.get("valid_points") == _EXPECTED_PAIRS, (
            f"{Path(entry.filepath).name}: valid_points={parse_meta.get('valid_points')!r}"
        )
        assert parse_meta.get("data_rows") == _EXPECTED_PAIRS, (
            f"{Path(entry.filepath).name}: data_rows={parse_meta.get('data_rows')!r}"
        )
        assert parse_meta.get("malformed_rows") == 0
        assert parse_meta.get("non_finite_rows") == 0

        # Axis must be non-uniform (no resampling)
        diffs = np.diff(rec.wavenumbers)
        assert not np.allclose(diffs, diffs[0], atol=1e-6), (
            f"{Path(entry.filepath).name}: wavenumber axis looks uniform — resampling suspected"
        )

        # Intensities must be integer-valued (raw counts, no rescaling)
        assert np.allclose(rec.intensities, np.round(rec.intensities), atol=1e-9), (
            f"{Path(entry.filepath).name}: intensities are not integer-valued — rescaling suspected"
        )

    # ── First x matches the literal from the first line of the first file ─────
    first_rec = sorted(records, key=lambda r: r.filepath)[0]
    assert abs(first_rec.wavenumbers[0] - _FIRST_X_LITERAL) < 1e-4, (
        f"First x {first_rec.wavenumbers[0]} does not match expected {_FIRST_X_LITERAL}"
    )

    # ── Originals unchanged (byte-for-byte) ───────────────────────────────────
    after_hashes = {
        str(p): _sha256_file(p) for p in (*all_asc, *all_sif)
    }
    assert before_hashes == after_hashes, "Load modified one or more source files"

    # ── Emit summary for separately-reported evidence ─────────────────────────
    summary = {
        "root": str(cpa_root),
        "asc_admitted": len(result.loaded),
        "sif_assets": sif_count,
        "spot_count": len(spot_letters),
        "voltage_count": len(voltages),
        "unique_cells": len(cells),
        "pairs_per_asc": _EXPECTED_PAIRS,
        "originals_unchanged": before_hashes == after_hashes,
    }
    print("\nP0 real-data smoke summary:", json.dumps(summary, indent=2))

    # Write a non-executable smoke receipt to tmp_path (never to the repo tree)
    receipt = tmp_path / "smoke_receipt.json"
    receipt.write_text(json.dumps(summary, indent=2), encoding="utf-8")
