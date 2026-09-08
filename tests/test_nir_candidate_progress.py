from __future__ import annotations

import importlib
import json
import os
from pathlib import Path

import pytest


def test_progress_appends_without_replacing_live_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Given: an existing progress journal and a filesystem denying replacement.
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / ".omc" / "execution"))
    inputs = importlib.import_module("nir_candidate_inputs")
    path = tmp_path / "progress.jsonl"
    path.write_text('{"completed":0}\n', encoding="utf-8")

    def deny_replace(source: str | Path, target: str | Path) -> None:
        raise PermissionError(5, "File replacement denied", str(target))

    monkeypatch.setattr(os, "replace", deny_replace)
    # When: the next complete progress event is recorded.
    inputs.append_progress(path, {"completed": 1})
    # Then: prior events survive and no replace operation is needed.
    assert [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] == [
        {"completed": 0}, {"completed": 1},
    ]
