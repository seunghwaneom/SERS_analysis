from __future__ import annotations

from concurrent.futures import CancelledError
import importlib.util
from pathlib import Path
import sys

import numpy as np
import pytest

from sers_core.explorer_redesign import iter_explorer_uvvis_paths
from sers_core.uvvis import (
    iter_uvvis_filepaths,
    load_uvvis_data,
    load_uvvis_record,
    parse_uvvis_text,
    summarize_uvvis_record,
)


def load_local_runner_module():
    module_path = Path(__file__).resolve().parents[1] / "SERS data analysis local.py"
    spec = importlib.util.spec_from_file_location("sers_data_analysis_local", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load local runner module: {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_parse_uvvis_text_skips_headers_and_nonfinite_values() -> None:
    wavelengths, absorbance = parse_uvvis_text(
        "Wavelength,Absorbance\n300,0.10\n325,nan\n350,inf\n375,0.35\n"
    )
    np.testing.assert_allclose(wavelengths, [300.0, 375.0])
    np.testing.assert_allclose(absorbance, [0.10, 0.35])


def test_load_and_summarize_uvvis_record(tmp_path: Path) -> None:
    path = tmp_path / "Au_sample.csv"
    path.write_text("nm,A\n300,0.1\n350,0.5\n400,0.2\n", encoding="utf-8")
    record = load_uvvis_record(path)
    summary = summarize_uvvis_record(record)
    assert record.metadata["sample_name"] == "Au_sample"
    assert summary.point_count == 3
    assert summary.peak_wavelength == 350.0
    assert summary.peak_absorbance == 0.5
    with pytest.raises(ValueError):
        summarize_uvvis_record(record, wavelength_range=(800.0, 900.0))


def test_supported_file_discovery_includes_mixed_case_extensions(tmp_path: Path) -> None:
    nested = tmp_path / "nested"
    nested.mkdir()
    for parent, suffix in ((tmp_path, ".ASC"), (tmp_path, ".Csv"), (nested, ".TSV"), (nested, ".tXt")):
        (parent / f"sample{suffix}").write_text("300 0.1\n350 0.2\n", encoding="utf-8")
    explorer_paths = iter_explorer_uvvis_paths(str(tmp_path))
    assert {Path(path).suffix.lower() for path in explorer_paths} == {".asc", ".csv", ".tsv", ".txt"}
    assert len(list(iter_uvvis_filepaths(tmp_path))) == 4
    assert len(load_uvvis_data(tmp_path)) == 4


def test_local_uvvis_loader_propagates_cancellation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    module = load_local_runner_module()
    for index in range(3):
        (tmp_path / f"sample{index}.csv").write_text("300,0.1\n350,0.2\n", encoding="utf-8")
    loaded: list[str] = []

    def load_one(path: str):
        loaded.append(path)
        return object()

    def cancel_after_first() -> None:
        if loaded:
            raise CancelledError()

    monkeypatch.setattr("sers_core.uvvis.load_uvvis_record", load_one)
    with pytest.raises(CancelledError):
        module.load_uvvis_records_from_paths([tmp_path], cancel_check=cancel_after_first)
    assert len(loaded) == 1


def test_final_runner_supports_uvvis_and_returns_outcome(tmp_path: Path) -> None:
    module = load_local_runner_module()
    (tmp_path / "sample.asc").write_text("nm intensity\n300 10\n350 50\n400 20\n", encoding="utf-8")
    args = module.build_parser().parse_args([
        "--analysis-type", "uvvis", "--base-dir", str(tmp_path), "--uvvis-normalize", "--plot-scope", "none",
    ])
    outcome = module.run_from_args(args, run_plots=False)
    assert outcome.exit_code == 0
    assert outcome.config.analysis_type == "uvvis"
    assert outcome.config.normalize is True
    assert outcome.result.summaries[0].peak_wavelength == 350.0


def test_parser_help_and_uvvis_execution_do_not_import_pybaselines(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    module = load_local_runner_module()
    (tmp_path / "sample.csv").write_text("300,0.1\n350,0.5\n", encoding="utf-8")
    original_import = __import__

    def reject(name, *args, **kwargs):
        if name == "pybaselines" or name.startswith("pybaselines."):
            raise ModuleNotFoundError("pybaselines deliberately unavailable")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr("builtins.__import__", reject)
    with pytest.raises(SystemExit) as help_exit:
        module.build_parser().parse_args(["--help"])
    assert help_exit.value.code == 0
    exit_code = module.main([
        "--analysis-type", "uvvis", "--base-dir", str(tmp_path), "--plot-scope", "none",
    ])
    assert exit_code == 0
