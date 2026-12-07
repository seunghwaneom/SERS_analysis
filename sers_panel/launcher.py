"""Command-line launcher behind ``sers-panel`` and the root panel script.

sers-panel                      # serves on 127.0.0.1:5006 and opens it
sers-panel --no-show --port 5010
sers-panel --lang ko            # Korean interface; English is the default

``SERS_UI_LANGUAGE=ko`` selects Korean as well; ``--lang`` wins over it.
"""

from __future__ import annotations

import sys

DEFAULT_PORT = 5006


def _option(argv: list[str], name: str) -> str | None:
    """The value of ``--name value`` or ``--name=value``, if given."""
    for index, item in enumerate(argv):
        if item == name and index + 1 < len(argv):
            return argv[index + 1]
        if item.startswith(name + "="):
            return item.split("=", 1)[1]
    return None


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "-h" in argv or "--help" in argv:
        # Print usage instead of starting a server for an unknown request.
        print((__doc__ or "").strip())
        return 0

    from sers_core.ui_text import set_language

    language = _option(argv, "--lang")
    if language is not None:
        try:
            set_language(language)
        except ValueError as error:
            print(error, file=sys.stderr)
            return 2

    import panel as pn

    from sers_panel import app

    port = int(_option(argv, "--port") or DEFAULT_PORT)

    # Callbacks stay on the document owner thread. Each browser session gets
    # its own workflow worker, so independent analyses can run concurrently.
    pn.config.nthreads = None
    pn.config.reuse_sessions = False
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
