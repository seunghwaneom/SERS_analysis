from __future__ import annotations

from pathlib import Path

import pytest

from sers_core.nir_publication_inventory import inventory_archive, inventory_projection


@pytest.mark.parametrize("filename", ("band_sig.asc", "band_SIG.ASC"))
def test_signal_only_export_is_an_analysis_source(tmp_path: Path, filename: str) -> None:
    # Given: a signal export is the only readable ASC representation.
    signal = tmp_path / filename
    signal.write_bytes(b"2200 1\n2201 2\n")
    native = tmp_path / "band.sif"
    native.write_bytes(b"native acquisition")

    # When: the directory is inventoried.
    inventory = inventory_archive(tmp_path)

    # Then: the signal is admitted exactly once and linked to its native source.
    assert [item.path for item in inventory.analysis_sources] == [signal]
    rows = {item.relative_path: item for item in inventory.files}
    assert rows[filename].linked_paths == ("band.sif",)
    assert rows["band.sif"].linked_paths == (filename,)


def test_primary_export_keeps_signal_and_background_as_linked_evidence(tmp_path: Path) -> None:
    # Given: three representations exist for one acquisition.
    sources = {
        "band.asc": b"2200 3\n2201 5\n",
        "band_sig.asc": b"2200 2\n2201 4\n",
        "band_bgd.asc": b"2200 1\n2201 1\n",
        "band.sif": b"native acquisition",
    }
    for name, content in sources.items():
        (tmp_path / name).write_bytes(content)

    # When: the directory is inventoried.
    inventory = inventory_archive(tmp_path)

    # Then: only the primary signal is analyzed, without losing other evidence.
    assert [item.relative_path for item in inventory.analysis_sources] == ["band.asc"]
    rows = {item.relative_path: item for item in inventory.files}
    assert set(rows["band.asc"].linked_paths) == set(sources) - {"band.asc"}
    assert rows["band_bgd.asc"].classification == "auxiliary_bgd_asc"
    assert rows["band_sig.asc"].classification == "auxiliary_sig_asc"
    assert sources == {path.name: path.read_bytes() for path in tmp_path.iterdir()}


def test_native_source_without_signal_export_has_an_explicit_reason(tmp_path: Path) -> None:
    # Given: the native acquisition has no supported signal export.
    (tmp_path / "band.sif").write_bytes(b"native acquisition")
    (tmp_path / "band_bgd.asc").write_bytes(b"2200 1\n2201 1\n")

    # When: the directory is inventoried.
    inventory = inventory_archive(tmp_path)
    rows = {item["path"]: item for item in inventory_projection(inventory)["files"]}

    # Then: it is retained as unsupported rather than disguised as a paired source.
    assert inventory.analysis_sources == ()
    assert rows["band.sif"]["classification"] == "unsupported_native_sif"
    assert rows["band.sif"]["reason"] == "native_sif_without_asc"


def test_file_read_failure_does_not_abort_or_create_false_copy_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: one file is unreadable at the actual filesystem read boundary.
    blocked = tmp_path / "blocked_sig.asc"
    blocked.write_bytes(b"2200 1\n2201 2\n")
    readable = tmp_path / "readable.asc"
    readable.write_bytes(b"2200 2\n2201 3\n")
    original_read = Path.read_bytes

    def read_with_denial(path: Path) -> bytes:
        if path == blocked:
            raise PermissionError(13, "Access denied", str(path))
        return original_read(path)

    monkeypatch.setattr(Path, "read_bytes", read_with_denial)

    # When: the full directory is inventoried.
    inventory = inventory_archive(tmp_path)
    payload = inventory_projection(inventory)
    rows = {item["path"]: item for item in payload["files"]}

    # Then: every source remains accounted for with honest missing-hash evidence.
    assert len(inventory.files) == 2
    assert {item.path for item in inventory.analysis_sources} == {blocked, readable}
    assert rows["blocked_sig.asc"]["sha256"] is None
    assert rows["blocked_sig.asc"]["read_failure"]["kind"] == "PermissionError"
    assert rows["readable.asc"]["sha256"] is not None
    assert payload["content_copy_groups"] == []
