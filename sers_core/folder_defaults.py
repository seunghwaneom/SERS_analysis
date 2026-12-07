"""Shared starting directory for local analysis interfaces."""

from __future__ import annotations

import os
from pathlib import Path


DEFAULT_DATA_ROOT = Path("G:/내 드라이브/KAIST/_CCM/SERS/NIR")


def default_data_root() -> Path:
    """Use an explicit environment override, otherwise the NIR data folder."""
    return Path(os.environ.get("SERS_DATA_ROOT", str(DEFAULT_DATA_ROOT))).expanduser()
