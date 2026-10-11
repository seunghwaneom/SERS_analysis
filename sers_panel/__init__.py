"""Browser surface for the staged SERS workflow.

This package owns presentation only.  Every analysis call goes through
:class:`sers_core.session_workflow.SessionWorkflow`, which owns the worker
thread, cancellation and the publish-only-from-poll contract.
"""

from pathlib import Path


def workspace_root() -> Path:
    """The checkout root, or the working directory for an installed package."""
    checkout = Path(__file__).resolve().parents[1]
    return Path.cwd() if checkout.name == "site-packages" else checkout
