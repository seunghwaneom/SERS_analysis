"""Root entry point for the Panel browser surface.

    python "SERS data analysis panel.py"            # serves on 127.0.0.1:5006
    python "SERS data analysis panel.py" --no-show --port 5010

Run this file rather than passing it to ``panel serve``: Bokeh derives its
route from the file name, and this project's root entries contain spaces, which
produces a route the browser cannot reach.  Serving the app object here keeps
the established file naming and puts the console at ``/``.  To use
``panel serve`` anyway, point it at the package module instead:

    panel serve sers_panel/app.py

The scientific core is untouched by this surface; every analysis call goes
through sers_core.session_workflow.SessionWorkflow.
"""

from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from sers_panel.app import DESIGN, build_app  # noqa: E402

DEFAULT_PORT = 5006


def main(argv: list[str] | None = None) -> int:
    import panel as pn

    argv = list(sys.argv[1:] if argv is None else argv)
    port = int(argv[argv.index("--port") + 1]) if "--port" in argv else DEFAULT_PORT

    # The workflow owns its worker thread and the shared matplotlib lock is not
    # safe across concurrent renders, so the server stays single-threaded.
    pn.config.nthreads = None
    pn.extension(design=DESIGN)
    pn.serve(
        build_app,
        port=port,
        address="127.0.0.1",
        websocket_origin=[f"127.0.0.1:{port}", f"localhost:{port}"],
        show="--no-show" not in argv,
        title="SERS Lab Console",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
