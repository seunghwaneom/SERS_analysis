"""Filesystem primitives for immutable directory publication."""

from __future__ import annotations

import ctypes
import errno
import os
import sys
from pathlib import Path


def _atomic_rename_noreplace(stage: Path, output: Path) -> None:
    """Atomically rename a directory while refusing an existing destination."""
    stage_name = os.fsencode(os.fspath(stage))
    output_name = os.fsencode(os.fspath(output))
    if os.name == "nt":
        # Windows os.rename refuses to replace an existing destination.
        os.rename(stage, output)
        return
    if sys.platform.startswith("linux"):
        try:
            libc = ctypes.CDLL(None, use_errno=True)
            renameat2 = getattr(libc, "renameat2", None)
        except OSError as error:
            raise OSError(
                errno.ENOTSUP,
                "atomic no-replace directory publication is unavailable",
                os.fspath(stage),
                os.fspath(output),
            ) from error
        if renameat2 is None:
            raise OSError(
                errno.ENOTSUP,
                "atomic no-replace directory publication is unavailable",
                os.fspath(stage),
                os.fspath(output),
            )
        renameat2.argtypes = [
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_uint,
        ]
        renameat2.restype = ctypes.c_int
        result = renameat2(-100, stage_name, -100, output_name, 1)
    elif sys.platform == "darwin":
        try:
            libc = ctypes.CDLL(None, use_errno=True)
            renamex_np = getattr(libc, "renamex_np", None)
        except OSError as error:
            raise OSError(
                errno.ENOTSUP,
                "atomic no-replace directory publication is unavailable",
                os.fspath(stage),
                os.fspath(output),
            ) from error
        if renamex_np is None:
            raise OSError(
                errno.ENOTSUP,
                "atomic no-replace directory publication is unavailable",
                os.fspath(stage),
                os.fspath(output),
            )
        renamex_np.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint]
        renamex_np.restype = ctypes.c_int
        result = renamex_np(stage_name, output_name, 4)
    else:
        raise OSError(
            errno.ENOTSUP,
            "atomic no-replace directory publication is unavailable",
            os.fspath(stage),
            os.fspath(output),
        )
    if result != 0:
        error_number = ctypes.get_errno() or errno.EIO
        raise OSError(
            error_number,
            os.strerror(error_number),
            os.fspath(stage),
            os.fspath(output),
        )
