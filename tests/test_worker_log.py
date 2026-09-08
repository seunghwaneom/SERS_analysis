"""Thread-scoped worker log capture contracts.

Worker threads must collect their own ``print``/``stderr`` output without
redirecting the process-global streams for every other thread.
"""

from __future__ import annotations

import io
import sys
import threading
import unittest
from pathlib import Path

from sers_local_gui.worker_log import capture_worker_output


class _Sink:
    """Minimal file-like sink mirroring :class:`sers_local_gui.app.GuiLog`."""

    def __init__(self) -> None:
        self.chunks: list[str] = []

    def write(self, text: str) -> None:
        self.chunks.append(text)

    def flush(self) -> None:
        return None

    @property
    def text(self) -> str:
        return "".join(self.chunks)


class _StreamSwap:
    """Replace ``sys.stdout``/``sys.stderr`` with buffers for the test body."""

    def __enter__(self) -> tuple[io.StringIO, io.StringIO]:
        self._saved = (sys.stdout, sys.stderr)
        self.out = io.StringIO()
        self.err = io.StringIO()
        sys.stdout, sys.stderr = self.out, self.err
        return self.out, self.err

    def __exit__(self, *_exc: object) -> None:
        sys.stdout, sys.stderr = self._saved


class WorkerLogSourceTests(unittest.TestCase):
    def test_app_module_does_not_use_global_stream_redirection(self) -> None:
        source = Path(__file__).resolve().parents[1].joinpath("sers_local_gui", "app.py").read_text(encoding="utf-8")
        self.assertNotIn("redirect_stdout", source)
        self.assertNotIn("redirect_stderr", source)


class WorkerLogRoutingTests(unittest.TestCase):
    def test_capture_routes_only_the_capturing_thread(self) -> None:
        sink = _Sink()
        entered = threading.Event()
        release = threading.Event()
        failures: list[BaseException] = []

        def worker() -> None:
            try:
                with capture_worker_output(sink):
                    print("worker-line")
                    entered.set()
                    release.wait(5.0)
            except BaseException as exc:  # pragma: no cover - surfaced via assertion
                failures.append(exc)
                entered.set()

        def unrelated() -> None:
            print("unrelated-line")

        with _StreamSwap() as (out, _err):
            worker_thread = threading.Thread(target=worker)
            worker_thread.start()
            self.assertTrue(entered.wait(5.0), "worker never entered capture")

            other_thread = threading.Thread(target=unrelated)
            other_thread.start()
            other_thread.join(5.0)

            release.set()
            worker_thread.join(5.0)

            self.assertEqual(failures, [])
            self.assertIn("worker-line", sink.text)
            self.assertNotIn("unrelated-line", sink.text)
            self.assertIn("unrelated-line", out.getvalue())
            self.assertNotIn("worker-line", out.getvalue())
            self.assertIs(sys.stdout, out, "streams must be restored once capture ends")

    def test_capture_routes_stderr_for_the_capturing_thread(self) -> None:
        sink = _Sink()
        with _StreamSwap() as (_out, err):
            with capture_worker_output(sink):
                print("err-line", file=sys.stderr)
            print("after-line", file=sys.stderr)

            self.assertIn("err-line", sink.text)
            self.assertNotIn("err-line", err.getvalue())
            self.assertIn("after-line", err.getvalue())
            self.assertIs(sys.stderr, err)

    def test_concurrent_captures_do_not_cross_contaminate(self) -> None:
        sinks = [_Sink(), _Sink()]
        ready = threading.Barrier(3, timeout=5.0)
        release = threading.Event()

        def worker(index: int) -> None:
            with capture_worker_output(sinks[index]):
                print(f"line-{index}")
                ready.wait()
                release.wait(5.0)

        with _StreamSwap() as (out, _err):
            threads = [threading.Thread(target=worker, args=(index,)) for index in range(2)]
            for thread in threads:
                thread.start()
            ready.wait()
            release.set()
            for thread in threads:
                thread.join(5.0)

            self.assertIn("line-0", sinks[0].text)
            self.assertNotIn("line-1", sinks[0].text)
            self.assertIn("line-1", sinks[1].text)
            self.assertNotIn("line-0", sinks[1].text)
            self.assertEqual(out.getvalue(), "")
            self.assertIs(sys.stdout, out)

    def test_capture_restores_streams_when_the_body_raises(self) -> None:
        sink = _Sink()
        with _StreamSwap() as (out, err):
            with self.assertRaises(RuntimeError):
                with capture_worker_output(sink):
                    raise RuntimeError("boom")
            self.assertIs(sys.stdout, out)
            self.assertIs(sys.stderr, err)

    def test_proxy_exposes_underlying_stream_attributes(self) -> None:
        class _Original:
            encoding = "utf-8"

            def write(self, text: str) -> None:
                return None

            def flush(self) -> None:
                return None

            def isatty(self) -> bool:
                return False

        sink = _Sink()
        saved = sys.stdout
        sys.stdout = _Original()  # type: ignore[assignment]
        try:
            with capture_worker_output(sink):
                self.assertEqual(getattr(sys.stdout, "encoding", None), "utf-8")
                self.assertFalse(sys.stdout.isatty())
                sys.stdout.writelines(["a", "b"])
                sys.stdout.flush()
            self.assertEqual(sink.text, "ab")
        finally:
            sys.stdout = saved


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
