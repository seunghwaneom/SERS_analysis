from hashlib import sha256
import os
from pathlib import Path
import time
from types import SimpleNamespace

import pytest

from sers_core import reporting
from tests.test_reporting import _staged_reporting_result


def _denied(winerror):
    error = PermissionError("injected report promotion denial")
    if winerror is not None:
        error.winerror = winerror
    return error


def _fixture(tmp_path, existing=False):
    source = tmp_path / "source.asc"
    source.write_bytes(b"100 2\n101 3\n")
    asset = tmp_path / "table.csv"
    asset.write_bytes(b"record,value\nfixture,1\n")
    output = tmp_path / "report"
    if existing:
        output.mkdir()
        (output / "prior.bin").write_bytes(b"exact prior output")
    return _staged_reporting_result(str(source)), source, asset, output


def _publish(fixture, **kwargs):
    result, _, asset, output = fixture
    return reporting.write_report_manifest(result, output, assets={"exact_table": [asset]}, **kwargs)


@pytest.mark.parametrize("winerror", [5, 32, 33])
@pytest.mark.parametrize("existing", [False, True])
def test_windows_promotion_retries_then_publishes_exact_assets(tmp_path, monkeypatch, winerror, existing):
    fixture = _fixture(tmp_path, existing)
    real_replace, attempts, delays = os.replace, [], []

    def transient(source, destination):
        if ".staging-" in Path(source).name:
            attempts.append((source, destination))
            assert not Path(destination).exists()
            if len(attempts) < 3:
                raise _denied(winerror)
        return real_replace(source, destination)

    monkeypatch.setattr(reporting.os, "replace", transient)
    monkeypatch.setattr(time, "sleep", delays.append)
    manifest = _publish(fixture)
    assert len(attempts) == 3
    assert delays == [0.05, 0.1]
    assert reporting.load_report_manifest(fixture[3] / "summary_manifest.json").publishable
    for asset in manifest["assets"]:
        assert sha256((fixture[3] / asset["path"]).read_bytes()).hexdigest() == asset["sha256"]
    assert fixture[1].read_bytes() == b"100 2\n101 3\n"
    assert not list(tmp_path.glob(".report.*"))


@pytest.mark.parametrize("winerror", [5, 32, 33])
@pytest.mark.parametrize("existing", [False, True])
def test_windows_promotion_exhaustion_is_bounded_and_restores_prior(tmp_path, monkeypatch, winerror, existing):
    fixture = _fixture(tmp_path, existing)
    real_replace, attempts, delays = os.replace, [], []

    def denied(source, destination):
        if ".staging-" in Path(source).name:
            attempts.append(source)
            raise _denied(winerror)
        return real_replace(source, destination)

    monkeypatch.setattr(reporting.os, "replace", denied)
    monkeypatch.setattr(time, "sleep", delays.append)
    with pytest.raises(reporting.ReportPublicationError, match="promotion"):
        _publish(fixture)
    assert len(attempts) == 6
    assert delays == [0.05, 0.1, 0.2, 0.4, 0.8]
    if existing:
        assert (fixture[3] / "prior.bin").read_bytes() == b"exact prior output"
    else:
        assert not fixture[3].exists()
    assert not list(tmp_path.glob(".report.*"))


@pytest.mark.parametrize("winerror", [None, 2, 87])
def test_unrelated_promotion_errors_are_not_retried(tmp_path, monkeypatch, winerror):
    fixture = _fixture(tmp_path)
    attempts, delays = [], []

    def denied(source, destination):
        attempts.append(source)
        raise _denied(winerror)

    monkeypatch.setattr(reporting.os, "replace", denied)
    monkeypatch.setattr(time, "sleep", delays.append)
    with pytest.raises(reporting.ReportPublicationError, match="promotion"):
        _publish(fixture)
    assert len(attempts) == 1
    assert not delays
    assert not fixture[3].exists()
    assert not list(tmp_path.glob(".report.*"))


@pytest.mark.parametrize("existing", [False, True])
@pytest.mark.parametrize("cancel_during_delay", [False, True])
def test_promotion_retry_honors_cancellation_and_restores_prior(tmp_path, monkeypatch, existing, cancel_during_delay):
    fixture = _fixture(tmp_path, existing)
    real_replace, attempts, delays = os.replace, [], []
    cancelled = False

    def denied(source, destination):
        nonlocal cancelled
        if ".staging-" in Path(source).name:
            attempts.append(source)
            cancelled = not cancel_during_delay
            raise _denied(32)
        return real_replace(source, destination)

    def wait(delay):
        nonlocal cancelled
        delays.append(delay)
        cancelled = True

    monkeypatch.setattr(reporting.os, "replace", denied)
    monkeypatch.setattr(time, "sleep", wait)
    with pytest.raises(RuntimeError, match="cancelled"):
        _publish(fixture, cancel_check=lambda: cancelled)
    assert len(attempts) == 1
    assert delays == ([0.05] if cancel_during_delay else [])
    if existing:
        assert (fixture[3] / "prior.bin").read_bytes() == b"exact prior output"
    else:
        assert not fixture[3].exists()
    assert not list(tmp_path.glob(".report.*"))


@pytest.mark.parametrize("existing", [False, True])
@pytest.mark.parametrize("empty", [False, True])
def test_new_output_during_retry_is_preserved_with_recoverable_prior(tmp_path, monkeypatch, existing, empty):
    fixture = _fixture(tmp_path, existing)
    real_replace, attempts, delays = os.replace, [], []

    def competing_output(source, destination):
        if ".staging-" in Path(source).name:
            attempts.append(source)
            Path(destination).mkdir()
            if not empty:
                (Path(destination) / "other.bin").write_bytes(b"other writer output")
            raise _denied(5)
        return real_replace(source, destination)

    monkeypatch.setattr(reporting.os, "replace", competing_output)
    monkeypatch.setattr(time, "sleep", delays.append)
    with pytest.raises(reporting.ReportPublicationError) as raised:
        _publish(fixture)
    assert len(attempts) == 1
    if empty:
        assert list(fixture[3].iterdir()) == []
    else:
        assert (fixture[3] / "other.bin").read_bytes() == b"other writer output"
    if existing:
        assert (raised.value.recovery_backup / "prior.bin").read_bytes() == b"exact prior output"
    else:
        assert raised.value.recovery_backup is None
        assert not list(tmp_path.glob(".report.recovery-backup-*"))
    assert not list(tmp_path.glob(".report.staging-*"))


def test_prior_backup_rename_failure_is_not_retried(tmp_path, monkeypatch):
    fixture = _fixture(tmp_path, existing=True)
    attempts, delays = [], []

    def denied(source, destination):
        attempts.append(source)
        raise _denied(32)

    monkeypatch.setattr(reporting.os, "replace", denied)
    monkeypatch.setattr(time, "sleep", delays.append)
    with pytest.raises(reporting.ReportPublicationError, match="prior output was moved"):
        _publish(fixture)
    assert len(attempts) == 1
    assert not delays
    assert (fixture[3] / "prior.bin").read_bytes() == b"exact prior output"
    assert not list(tmp_path.glob(".report.*"))


def test_non_windows_promotion_never_retries_even_with_winerror(tmp_path, monkeypatch):
    stage, output = tmp_path / "stage", tmp_path / "output"
    stage.mkdir()
    attempts, delays = [], []

    def denied(source, destination):
        attempts.append(source)
        raise _denied(32)

    monkeypatch.setattr(reporting, "os", SimpleNamespace(name="posix", path=os.path, replace=denied))
    monkeypatch.setattr(time, "sleep", delays.append)
    with pytest.raises(PermissionError):
        reporting._promote_staged_report(stage, output)
    assert len(attempts) == 1
    assert not delays
    assert stage.is_dir()
    assert not output.exists()
