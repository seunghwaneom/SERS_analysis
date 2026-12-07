"""Small, session-local LRU for rendered plots; never caches numerical work."""

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from typing import Any


class PlotCache:
    """Bound both retained PNG bytes and entry count. Oversized plots still render."""

    def __init__(self, max_bytes: int = 32 * 1024 * 1024, max_entries: int = 32):
        self.max_bytes = max_bytes
        self.max_entries = max_entries
        self._items: OrderedDict[Any, tuple[Any, int]] = OrderedDict()
        self._bytes = 0

    def get(self, key: Any) -> Any:
        item = self._items.get(key)
        if item is None:
            return None
        self._items.move_to_end(key)
        return item[0]

    def put(self, key: Any, value: Any, size: int) -> None:
        old = self._items.pop(key, None)
        if old is not None:
            self._bytes -= old[1]
        if size > self.max_bytes:
            return
        self._items[key] = (value, size)
        self._bytes += size
        while self._bytes > self.max_bytes or len(self._items) > self.max_entries:
            _, (_, removed_size) = self._items.popitem(last=False)
            self._bytes -= removed_size

    def clear(self) -> None:
        self._items.clear()
        self._bytes = 0


class LatestPlot:
    """Render off-thread; publish only the latest selection on the document thread.

    There is at most one running render and one replacement request. Idle queues
    retain no executor threads, including views retired by presentation refresh.
    Builders must capture their inputs and never access widgets or plot caches.
    """

    def __init__(self, document, is_active):
        self._document = document
        self._is_active = is_active
        self._executor = None
        self._future = None
        self._pending = None
        self._wanted = None
        self._closed = False
        document.on_session_destroyed(lambda session_context: self.close())

    def request(self, key, build, publish, failed):
        if self._closed:
            return
        self._pending = (key, build, publish, failed)
        # A repeated selection can carry new input after invalidation. Compare
        # requests by identity, not merely by their display/cache key.
        self._wanted = self._pending
        if self._future is None:
            self._start()

    def invalidate(self):
        self._wanted = None
        self._pending = None

    def _start(self):
        job, self._pending = self._pending, None
        if self._executor is None:
            self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sers-plot")
        self._future = self._executor.submit(job[1])
        self._future.add_done_callback(partial(self._schedule, job))

    def _schedule(self, job, future):
        # This is the only document API called by the worker thread.
        if not self._closed:
            try:
                self._document.add_next_tick_callback(partial(self._complete, job, future))
            except RuntimeError:
                self.close()

    def _complete(self, job, future):
        self._future = None
        if self._closed or not self._is_active():
            self.close()
            return
        try:
            if job is self._wanted:
                self._wanted = self._pending = None
                try:
                    job[2](future.result())
                except Exception as exc:
                    job[3](exc)
        finally:
            # Publication can trigger watchers that already started another
            # request. Do not also enqueue its replacement on the executor.
            if self._future is None:
                if self._pending is not None and not self._closed:
                    self._start()
                elif self._executor is not None:
                    self._executor.shutdown(wait=False)
                    self._executor = None

    def close(self):
        self._closed = True
        self.invalidate()
        if self._executor is not None:
            self._executor.shutdown(wait=False, cancel_futures=True)
            self._executor = None
