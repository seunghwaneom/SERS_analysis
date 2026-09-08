"""Thread-scoped ``stdout``/``stderr`` capture for GUI worker threads.

``contextlib.redirect_stdout`` swaps the process-global stream, so a worker's
log pane absorbs whatever any other thread happens to print while the worker
runs. The router below installs a proxy once, then dispatches each write to the
sink registered for the *calling* thread and falls back to the original stream
for every other thread.
"""

from __future__ import annotations

import sys
import threading
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from typing import Any

_STDOUT_SINK = "stdout_sink"
_STDERR_SINK = "stderr_sink"

_local = threading.local()
_install_lock = threading.Lock()
_install_depth = 0
_originals: tuple[Any, Any] | None = None
_proxies: tuple[Any, Any] | None = None


class _ThreadRoutedStream:
    """Stream proxy routing writes to the calling thread's registered sink."""

    def __init__(self, original: Any, sink_name: str) -> None:
        self._original = original
        self._sink_name = sink_name

    def _target(self) -> Any:
        sink = getattr(_local, self._sink_name, None)
        return self._original if sink is None else sink

    def write(self, text: str) -> Any:
        return self._target().write(text)

    def writelines(self, lines: Iterable[str]) -> None:
        target = self._target()
        for line in lines:
            target.write(line)

    def flush(self) -> None:
        flush = getattr(self._target(), "flush", None)
        if flush is not None:
            flush()

    def __getattr__(self, name: str) -> Any:
        try:
            original = object.__getattribute__(self, "_original")
        except AttributeError:  # pragma: no cover - only during __init__
            raise AttributeError(name) from None
        return getattr(original, name)


def _install() -> None:
    global _install_depth, _originals, _proxies

    with _install_lock:
        if _install_depth == 0:
            _originals = (sys.stdout, sys.stderr)
            _proxies = (
                _ThreadRoutedStream(_originals[0], _STDOUT_SINK),
                _ThreadRoutedStream(_originals[1], _STDERR_SINK),
            )
            sys.stdout, sys.stderr = _proxies
        _install_depth += 1


def _uninstall() -> None:
    global _install_depth, _originals, _proxies

    with _install_lock:
        _install_depth = max(0, _install_depth - 1)
        if _install_depth or _originals is None or _proxies is None:
            return
        if sys.stdout is _proxies[0]:
            sys.stdout = _originals[0]
        if sys.stderr is _proxies[1]:
            sys.stderr = _originals[1]
        _originals = None
        _proxies = None


@contextmanager
def capture_worker_output(sink: Any) -> Iterator[Any]:
    """Route this thread's ``stdout``/``stderr`` writes into ``sink``.

    Other threads keep writing to the real streams for the whole duration.
    """
    previous = (
        getattr(_local, _STDOUT_SINK, None),
        getattr(_local, _STDERR_SINK, None),
    )
    _install()
    setattr(_local, _STDOUT_SINK, sink)
    setattr(_local, _STDERR_SINK, sink)
    try:
        yield sink
    finally:
        setattr(_local, _STDOUT_SINK, previous[0])
        setattr(_local, _STDERR_SINK, previous[1])
        _uninstall()
