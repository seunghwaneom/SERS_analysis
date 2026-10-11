"""Command-line launcher behind ``sers-panel`` and the root panel script.

sers-panel                      # serves on 127.0.0.1:5006 and opens it
sers-panel --no-show --port 5010
"""

from __future__ import annotations

import sys

DEFAULT_PORT = 5006


def main(argv: list[str] | None = None) -> int:
    import panel as pn

    from sers_panel import app

    argv = list(sys.argv[1:] if argv is None else argv)
    port = int(argv[argv.index("--port") + 1]) if "--port" in argv else DEFAULT_PORT

    # The workflow owns its worker thread and the shared matplotlib lock is not
    # safe across concurrent renders, so the server stays single-threaded.
    pn.config.nthreads = None
    pn.extension(design=app.DESIGN)
    pn.serve(
        app.build_app,
        port=port,
        address="127.0.0.1",
        websocket_origin=[f"127.0.0.1:{port}", f"localhost:{port}"],
        show="--no-show" not in argv,
        title="SERS Lab Console",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
