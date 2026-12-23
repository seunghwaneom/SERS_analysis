from __future__ import annotations

from collections import Counter
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest


def _load_runner_module():
    module_path = Path(__file__).resolve().parents[1] / "SERS data analysis local.py"
    spec = importlib.util.spec_from_file_location(
        "sers_data_analysis_local_source_scope",
        module_path,
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load local runner module: {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _write_asc(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = "\n".join(
        f"{2200.0 + index * 0.5:.3f} {100.0 + index:.3f}"
        for index in range(80)
    )
    path.write_text(rows + "\n", encoding="utf-8")


def _fake_result() -> SimpleNamespace:
    return SimpleNamespace(
        draft=None,
        plan=object(),
        region_results=[],
        diagnostics={},
    )


def test_nested_data_root_requires_explicit_base_dir_before_pipeline(
    tmp_path,
    capsys,
) -> None:
    runner = _load_runner_module()
    data_root = tmp_path / "data"
    _write_asc(data_root / "SPOTA1" / "sample_0.00V.asc")
    _write_asc(data_root / "SPOTB1" / "sample_0.50V.asc")

    with (
        patch.object(runner, "_require_staged_profile_provider"),
        patch("sers_core.pipeline.run_analysis_on_records") as pipeline,
    ):
        exit_code = runner.main(
            [
                "--data-root",
                str(data_root),
                "--baseline-method",
                "endpoint",
                "--plot-scope",
                "none",
            ]
        )

    captured = capsys.readouterr()
    assert exit_code == 2
    pipeline.assert_not_called()
    assert "Traceback" not in captured.err
    assert "SPOTA1 (1 .asc)" in captured.err
    assert "SPOTB1 (1 .asc)" in captured.err
    assert "--base-dir <folder>" in captured.err
    assert "--base-dir <data_root> to analyze the whole tree recursively" in captured.err


def test_single_nested_asc_folder_is_implicitly_selected(tmp_path) -> None:
    runner = _load_runner_module()
    data_root = tmp_path / "data"
    nested = data_root / "SPOTA1"
    _write_asc(nested / "sample_0.00V.asc")
    _write_asc(nested / "sample_0.50V.asc")

    resolved = runner.resolve_analysis_dirs(
        SimpleNamespace(base_dirs=[], base_dir=None),
        data_root,
    )

    assert resolved == [nested.resolve()]


def test_mixed_root_and_nested_spectra_require_explicit_scope(tmp_path, capsys) -> None:
    runner = _load_runner_module()
    root = tmp_path / "data"
    _write_asc(root / "sample_0.00V.asc")
    _write_asc(root / "SPOTB1" / "sample_0.50V.asc")
    options = ["--baseline-method", "endpoint", "--plot-scope", "none"]
    result = _fake_result()

    with (
        patch.object(runner, "_require_staged_profile_provider"),
        patch("sers_core.pipeline.run_analysis_on_records", return_value=result) as pipeline,
        patch.object(
            runner, "_complete_staged_outcome",
            return_value=runner.CLIOutcome(0, result, object(), None, result.plan),
        ),
    ):
        assert runner.main(["--data-root", str(root), *options]) == 2
        pipeline.assert_not_called()
        error = capsys.readouterr().err
        assert ". (1 .asc)" in error
        assert "SPOTB1 (1 .asc)" in error
        assert "--base-dir" in error

        assert runner.main(["--base-dir", str(root), *options]) == 0
        pipeline.assert_called_once()
        assert {Path(record.filepath).parent for record in pipeline.call_args.args[0]} == {
            root, root / "SPOTB1",
        }


def test_implicit_scope_ignores_marked_output_subtrees(tmp_path) -> None:
    from sers_core.io import P0_OUTPUT_MARKER

    runner = _load_runner_module()
    _write_asc(tmp_path / "SPOTA1" / "sample_0.00V.asc")
    _write_asc(tmp_path / "previous" / "export" / "sample_0.50V.asc")
    (tmp_path / "previous" / P0_OUTPUT_MARKER).touch()

    assert runner.resolve_analysis_dirs(SimpleNamespace(base_dir=None), tmp_path) == [
        (tmp_path / "SPOTA1").resolve()
    ]
    with pytest.raises(runner.CLIUsageError, match="prior run output"):
        runner.resolve_base_dir(None, tmp_path / "previous")


def test_implicit_scope_requires_a_complete_scan(tmp_path) -> None:
    runner = _load_runner_module()
    _write_asc(tmp_path / "sample_0.00V.asc")
    assert runner.find_asc_parent_counts(tmp_path, 1, require_complete=True) == {tmp_path: 1}
    _write_asc(tmp_path / "SPOTB1" / "sample_0.50V.asc")
    with pytest.raises(runner.CLIUsageError, match="--base-dir"):
        runner.find_asc_parent_counts(tmp_path, 1, require_complete=True)
    with patch.object(runner.os, "scandir", side_effect=PermissionError):
        with pytest.raises(runner.CLIUsageError, match="--base-dir"):
            runner.resolve_base_dir(None, tmp_path)
        assert runner.resolve_base_dir(str(tmp_path), tmp_path) == tmp_path.resolve()


def test_bounded_scan_keeps_breadth_first_order_and_counts_non_spectra(tmp_path):
    runner = _load_runner_module()
    deep, shallow = tmp_path / "a" / "deeper", tmp_path / "B"
    _write_asc(deep / "first.asc")
    _write_asc(shallow / "second.ASC")
    (tmp_path / "notes.txt").touch()

    assert runner.find_first_asc_parent(tmp_path, 1) is None
    assert runner.find_first_asc_parent(tmp_path, 2) == shallow
    assert runner.find_asc_parent_counts(tmp_path, 2) == {shallow: 1}
    assert list(runner.find_asc_parent_counts(tmp_path, 3, require_complete=True)) == [
        shallow, deep,
    ]


def test_potential_response_does_not_infer_a_mixed_source(tmp_path, capsys) -> None:
    runner = _load_runner_module()
    _write_asc(tmp_path / "sample_0.00V.asc")
    _write_asc(tmp_path / "SPOTB1" / "sample_0.50V.asc")
    with patch("sers_core.potential_response_inputs.load_potential_response_records") as load:
        assert runner.main(["--task", "potential_response", "--data-root", str(tmp_path)]) == 2
        load.assert_not_called()
    assert "--base-dir" in capsys.readouterr().err


def test_direct_asc_data_root_proceeds_and_prints_record_scope(
    tmp_path,
    capsys,
) -> None:
    runner = _load_runner_module()
    data_root = tmp_path / "data"
    for voltage in ("0.00", "0.50", "1.00"):
        _write_asc(data_root / f"sample_{voltage}V.asc")
    result = _fake_result()

    with (
        patch.object(runner, "_require_staged_profile_provider"),
        patch(
            "sers_core.pipeline.run_analysis_on_records",
            return_value=result,
        ) as pipeline,
        patch.object(
            runner,
            "_complete_staged_outcome",
            return_value=runner.CLIOutcome(0, result, object(), None, result.plan),
        ),
    ):
        exit_code = runner.main(
            [
                "--data-root",
                str(data_root),
                "--baseline-method",
                "endpoint",
                "--plot-scope",
                "none",
            ]
        )

    assert exit_code == 0
    assert pipeline.call_count == 1
    records = pipeline.call_args.args[0]
    expected_spot_counts = Counter(record.spot_folder for record in records)
    expected_voltage_counts = Counter(
        str(record.metadata.get("voltage_label") or record.voltage)
        for record in records
    )
    scope_line = next(
        line
        for line in capsys.readouterr().out.splitlines()
        if line.startswith("STAGED_NIR_SCOPE: ")
    )
    scope_json = scope_line.removeprefix("STAGED_NIR_SCOPE: ")
    scope = json.loads(scope_json)

    assert scope_json == json.dumps(scope, separators=(",", ":"), sort_keys=True)
    assert set(scope) == {
        "discovered_asc",
        "selected_records",
        "excluded_asc",
        "spot_count",
        "spot_counts",
        "voltage_counts",
        "source_paths",
    }
    assert scope["discovered_asc"] == 3
    assert scope["selected_records"] == 3
    assert scope["excluded_asc"] == 0
    assert scope["spot_count"] == 1
    assert scope["spot_counts"] == dict(sorted(expected_spot_counts.items()))
    assert scope["voltage_counts"] == dict(sorted(expected_voltage_counts.items()))
    assert scope["source_paths"] == [str(data_root.resolve())]
