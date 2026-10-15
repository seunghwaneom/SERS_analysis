from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from sers_core import fitters, pipeline
from sers_core.config import (
    AnalysisConfig,
    acquisition_profile_sha256,
    built_in_acquisition_profile,
)
from sers_core.io import load_spectral_data


def test_snapshot_hits_equal_uncached_paths_and_parents(tmp_path):
    path = str(tmp_path / "SPOTA1" / ".." / "spectrum.asc")
    canonical = fitters._canonical_voltage_path(path)
    parent = str(Path(canonical).parent)
    canonical_parent = fitters._canonical_voltage_path(parent)
    with fitters._voltage_path_snapshot([path]):
        with patch.object(fitters, "_resolve_voltage_path", wraps=fitters._resolve_voltage_path) as resolve:
            for value in (path, Path(path), canonical):
                assert fitters._canonical_voltage_path(value) == canonical
            assert fitters._canonical_voltage_path(parent) == canonical_parent
            resolve.assert_not_called()
            unknown = str(tmp_path / "other.asc")
            assert fitters._canonical_voltage_path(unknown) == fitters._resolve_voltage_path(unknown)
            assert resolve.call_count == 2
    assert fitters._VOLTAGE_PATH_SNAPSHOT.get() is None


def test_nested_snapshot_is_fresh_and_restores_outer_on_error(tmp_path):
    path = str(tmp_path / "spectrum.asc")
    with fitters._voltage_path_snapshot([path]):
        outer = fitters._VOLTAGE_PATH_SNAPSHOT.get()
        with pytest.raises(RuntimeError, match="cancelled"):
            with patch.object(fitters, "_resolve_voltage_path", return_value="new-identity"):
                with fitters._voltage_path_snapshot([path]):
                    assert fitters._canonical_voltage_path(path) == "new-identity"
                    raise RuntimeError("cancelled")
        assert fitters._VOLTAGE_PATH_SNAPSHOT.get() is outer
    assert fitters._VOLTAGE_PATH_SNAPSHOT.get() is None


def test_snapshot_is_not_shared_with_other_threads(tmp_path):
    with ThreadPoolExecutor(max_workers=1) as executor:
        with fitters._voltage_path_snapshot([str(tmp_path / "spectrum.asc")]):
            assert executor.submit(fitters._VOLTAGE_PATH_SNAPSHOT.get).result(timeout=10) is None


def _source_and_config(tmp_path):
    path = tmp_path / "sample_0V.asc"
    x = np.linspace(2175.0, 2305.0, 521)
    y = 10.0 + 0.03 * np.sin(x) + 2.0 * np.exp(-0.5 * ((x - 2240.0) / 3.0) ** 2)
    np.savetxt(path, np.column_stack((x, y)))
    profile = built_in_acquisition_profile()
    config = AnalysisConfig(
        base_dir=str(tmp_path),
        acquisition_profile=profile,
        acquisition_profile_sha256=acquisition_profile_sha256(profile),
        profile_source_kind="built_in",
        profile_base_id=profile.profile_id,
        spectrum_normalization="none",
        verbose=False,
    )
    return path, config


def test_pipeline_snapshot_is_scoped_to_each_run(tmp_path, monkeypatch):
    _, config = _source_and_config(tmp_path)
    snapshots = []
    original = pipeline._run_analysis_on_records

    def observe(records, *args, **kwargs):
        snapshot = fitters._VOLTAGE_PATH_SNAPSHOT.get()
        assert snapshot is not None
        assert all(record.filepath in snapshot for record in records)
        snapshots.append(snapshot)
        return original(records, *args, **kwargs)

    monkeypatch.setattr(pipeline, "_run_analysis_on_records", observe)
    for _ in range(2):
        result = pipeline.run_analysis(config)
        assert result.draft is not None
        assert fitters._VOLTAGE_PATH_SNAPSHOT.get() is None
    assert snapshots[0] is not snapshots[1]


def test_replaced_source_between_runs_rejects_old_plan(tmp_path):
    path, config = _source_and_config(tmp_path)
    first = pipeline.run_analysis(config)
    assert first.draft is not None
    assert first.draft.candidates is not None
    old_binding = first.raw_records[0].admission_binding
    replacement = tmp_path / "replacement"
    replacement.write_bytes(path.read_bytes().replace(b"e+01", b"e+02"))
    replacement.replace(path)
    admission = load_spectral_data(str(tmp_path))
    assert admission.records[0].admission_binding != old_binding
    with pytest.raises(ValueError, match="does not match.*candidate evidence"):
        pipeline.run_analysis(config, first.draft)
    assert fitters._VOLTAGE_PATH_SNAPSHOT.get() is None


def test_pipeline_cancellation_clears_snapshot(tmp_path, monkeypatch):
    _, config = _source_and_config(tmp_path)

    def cancelled(*args, **kwargs):
        assert fitters._VOLTAGE_PATH_SNAPSHOT.get() is not None
        raise RuntimeError("cancelled")

    monkeypatch.setattr(pipeline, "_run_analysis_on_records", cancelled)
    with pytest.raises(RuntimeError, match="cancelled"):
        pipeline.run_analysis(config)
    assert fitters._VOLTAGE_PATH_SNAPSHOT.get() is None
