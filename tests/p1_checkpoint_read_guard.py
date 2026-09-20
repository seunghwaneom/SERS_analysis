"""A source-I/O guard shared by checkpoint format and integrity contracts."""
from __future__ import annotations

import builtins
import io
import os
from pathlib import Path

import pytest


def block_source_reads(monkeypatch: pytest.MonkeyPatch, source_root: Path) -> None:
    source = source_root.absolute()

    def guarded(opener):
        def invoke(file, *args, **kwargs):
            if not isinstance(file, int):
                path = Path(os.fsdecode(file)).absolute()
                assert not path.is_relative_to(source), "Reader opened original source bytes."
            return opener(file, *args, **kwargs)
        return invoke

    monkeypatch.setattr(builtins, "open", guarded(builtins.open))
    monkeypatch.setattr(io, "open", guarded(io.open))
    monkeypatch.setattr(os, "open", guarded(os.open))
