"""Command-line launcher behind ``sers-panel`` and the root panel script.

sers-panel                      # serves on 127.0.0.1:5006 and opens it
sers-panel --no-show --port 5010
sers-panel --lang ko            # Korean interface; English is the default

``SERS_UI_LANGUAGE=ko`` selects Korean as well; ``--lang`` wins over it.
"""

from __future__ import annotations

import argparse
import sys

DEFAULT_PORT = 5006


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sers-panel",
        description=(__doc__ or "").strip(),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--port",
        type=int,
        default=DEFAULT_PORT,
        help=f"Loopback TCP port to bind (1-65535; default: {DEFAULT_PORT}).",
    )
    parser.add_argument(
        "--lang",
        default=None,
        help="Interface language (en or ko; overrides SERS_UI_LANGUAGE).",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Serve without opening a browser tab automatically.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = _build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        if isinstance(exc.code, int):
            return exc.code
        return 0 if exc.code is None else 2

    if not (1 <= args.port <= 65535):
        print(
            f"Invalid --port {args.port}: choose an integer between 1 and 65535.",
            file=sys.stderr,
        )
        return 2

    from sers_core.ui_text import set_language

    if args.lang is not None:
        try:
            set_language(args.lang)
        except ValueError as error:
            print(error, file=sys.stderr)
            return 2

    from typing import Any, cast

    import panel as pn

    from sers_panel import app

    port = int(args.port)

    # Callbacks stay on the document owner thread. Each browser session gets
    # its own workflow worker, so independent analyses can run concurrently.
    cast(Any, pn.config).nthreads = None
    pn.config.reuse_sessions = False
    pn.extension(design=app.DESIGN)
    try:
        pn.serve(
            app.build_app,
            port=port,
            address="127.0.0.1",
            websocket_origin=[f"127.0.0.1:{port}", f"localhost:{port}"],
            show=not args.no_show,
            title="SERS Lab Console",
        )
    except OSError as error:
        print(
            f"Cannot start SERS Lab Console on 127.0.0.1:{port}: {error}. "
            "Pass --port <PORT> to choose an unused port.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
