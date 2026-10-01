"""Human-facing display helpers for the browser surface.

These shorten what a table shows; they never replace an identity.  Every row
that uses them keeps its full source path in its own details cell.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

#: A shared prefix shorter than this is not worth hiding.
_MIN_HIDDEN_PREFIX = 8


def short_record_names(filepaths: Iterable[str]) -> dict[str, str]:
    """Map each path to its file name with the prefix every name shares removed.

    Acquisition files usually differ only in their last words (the potential),
    so a long shared instrument prefix is replaced by ``…``.  The cut is made at
    a space, so a token such as ``-0_10V`` is never split.  Distinct names stay
    distinct, and a single name or a short shared prefix is shown in full.
    """
    paths = list(dict.fromkeys(str(path) for path in filepaths))
    names = {path: Path(path).name for path in paths}
    distinct = sorted(set(names.values()))
    if len(distinct) < 2:
        return names
    prefix = distinct[0]
    for name in distinct[1:]:
        while not name.startswith(prefix):
            prefix = prefix[:-1]
    cut = prefix.rfind(" ") + 1
    if cut < _MIN_HIDDEN_PREFIX or any(not name[cut:] for name in distinct):
        return names
    return {path: "…" + name[cut:] for path, name in names.items()}
