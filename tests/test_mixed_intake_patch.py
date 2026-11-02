"""Mixed ASC/SIF intake must expose unconverted observations before analysis."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from sers_core.io import InputAdmissionError, P0_OUTPUT_MARKER, load_spectral_data
from sers_core.session_workflow import SessionWorkflow
from sers_core.sif_to_asc import Options
from sers_panel.sections.source import SourceSection
from sers_panel.state import SessionState


def _mixed_tree(root: Path) -> tuple[Path, Path, Path]:
    spot = root / "SPOT A1"
    spot.mkdir(parents=True)
    asc = spot / "sample 0_00V.ASC"
    asc.write_text("2200 10\n2240 20\n2280 11\n", encoding="utf-8")
    (spot / "sample 0_00V.sif").write_bytes(b"paired source must not be parsed")
    (spot / "sample 0_10V.asc").write_text("2200 11\n2240 21\n2280 12\n", encoding="utf-8")
    pending = spot / "sample 0_20V.SIF"
    pending.write_bytes(b"unlabelled raw source must not be parsed")
    old_output = root / "old_output"
    old_output.mkdir()
    (old_output / P0_OUTPUT_MARKER).touch()
    (old_output / "ignore.sif").write_bytes(b"not an input")
    return asc, pending, old_output


def _hashes(root: Path) -> dict[str, str]:
    return {
        str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in root.rglob("*") if path.is_file()
    }


@pytest.mark.parametrize("max_workers", [1, 2])
def test_mixed_intake_accounts_for_unpaired_sif_without_writes_or_duplicates(
    tmp_path, monkeypatch, max_workers,
):
    asc, pending, _ = _mixed_tree(tmp_path)
    before = _hashes(tmp_path)
    monkeypatch.setattr(
        "sers_core.sif_auto.convert_missing_asc",
        lambda *args, **kwargs: pytest.fail("mixed intake must not convert raw sources"),
    )
    result = load_spectral_data(str(tmp_path), max_workers=max_workers)

    assert len(result.discovered) == 3
    assert len(result.loaded) == 2
    assert len(result.skipped) == 1
    assert result.skipped[0].filepath == str(pending)
    assert result.skipped[0].reason.startswith("sif_missing_asc:")
    assert str(asc) in result.discovered
    assert all(Path(entry.filepath).suffix.lower() == ".asc" for entry in result.loaded)
    assert _hashes(tmp_path) == before
    with pytest.raises(InputAdmissionError):
        result.require_complete()
    assert result.require_complete(acknowledged=True) is result


def test_panel_exposes_pending_sif_and_requires_exclusion_acknowledgement(tmp_path):
    _mixed_tree(tmp_path)
    workflow = SessionWorkflow()
    state = SessionState(workflow)
    try:
        workflow.configure(str(tmp_path), 2200.0, 2280.0)
        workflow.load_native_records()
        section = SourceSection(state)
        section.render()

        assert 'data-pending-sif="1"' in section.intake_evidence.object
        assert section.exclusion_acknowledgement.visible
        assert not section.exclusion_acknowledgement.value
        assert section.cohort_select.value
        assert section.cohort_blocked_reason() is not None
        assert len(section.ledger.value) == 3
        assert "sif_missing_asc:" in section.ledger_details.object
        section.exclusion_acknowledgement.value = True
        assert section.cohort_blocked_reason() is None
    finally:
        workflow.close()


def test_unpaired_sif_outside_root_link_is_never_read(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "valid.asc").write_text("2200 10\n2201 11\n", encoding="utf-8")
    external = tmp_path / "external.sif"
    external.write_bytes(b"outside root")
    link = source / "link.sif"
    try:
        link.symlink_to(external)
    except OSError as exc:
        pytest.skip(f"symlink creation unavailable: {exc}")

    result = load_spectral_data(str(source))

    assert len(result.discovered) == 2
    assert len(result.loaded) == 1
    assert len(result.skipped) == 1
    assert result.skipped[0].filepath == str(link)
    assert result.skipped[0].reason.startswith("out_of_root_link:")


def _convert_multiframe(root, monkeypatch, *, mode="separate"):
    root.mkdir()
    source = root / "sample 0_00V.sif"
    source.write_bytes(b"two frame raw SIF fixture")
    monkeypatch.setitem(sys.modules, "sif_parser", SimpleNamespace(
        np_open=lambda _: (
            np.array([[[10., 20., 11.]], [[12., 24., 13.]]]),
            {"CalibrationUnits": "cm-1"},
        ),
        utils=SimpleNamespace(extract_calibration=lambda _: np.array([2200., 2240., 2280.])),
    ))
    first = load_spectral_data(str(root), sif_options=Options(frames=mode))
    assert not first.has_skipped
    return source, first


@pytest.mark.parametrize("mode,count", [("separate", 2), ("first", 1), ("mean", 1), ("sum", 1)])
def test_multiframe_conversion_remains_complete_on_second_load(tmp_path, monkeypatch, mode, count):
    root = tmp_path / "source"
    _, first = _convert_multiframe(root, monkeypatch, mode=mode)
    before = _hashes(root)
    monkeypatch.setattr(
        sys.modules["sif_parser"], "np_open",
        lambda _: pytest.fail("reload must use verified ASC evidence, not reparse raw SIF"),
    )

    second = load_spectral_data(str(root))

    assert len(first.loaded) == len(second.loaded) == count
    assert second.discovered == first.discovered
    assert not second.has_skipped
    assert _hashes(root) == before


@pytest.mark.parametrize("damage", [
    "missing_manifest", "legacy_no_output_hash", "changed_source", "changed_output",
    "missing_output", "traversal", "incomplete_frame_set",
])
def test_unverified_frame_manifest_never_hides_pending_sif(tmp_path, monkeypatch, damage):
    root = tmp_path / "source"
    source, _ = _convert_multiframe(root, monkeypatch)
    manifest_path = root / "sif_to_asc_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entry = manifest["files"][0]
    output = root / entry["outputs"][0]["relative_output"]
    if damage == "missing_manifest":
        manifest_path.unlink()
    elif damage == "changed_source":
        source.write_bytes(b"different acquisition")
    elif damage == "changed_output":
        output.write_text("2200 99\n2240 100\n2280 98\n", encoding="utf-8")
    elif damage == "missing_output":
        output.unlink()
    else:
        if damage == "legacy_no_output_hash":
            del entry["outputs"][0]["output_sha256"]
        elif damage == "traversal":
            entry["outputs"][0]["relative_output"] = "../outside.asc"
        elif damage == "incomplete_frame_set":
            entry["outputs"].pop()
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    before = _hashes(root)

    result = load_spectral_data(str(root))

    assert len(result.skipped) == 1
    assert result.skipped[0].filepath == str(source)
    assert result.skipped[0].reason.startswith("sif_missing_asc:")
    with pytest.raises(InputAdmissionError):
        result.require_complete()
    assert _hashes(root) == before
