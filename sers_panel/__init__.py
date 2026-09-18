"""Browser surface for the staged SERS workflow.

This package owns presentation only.  Every analysis call goes through
:class:`sers_core.session_workflow.SessionWorkflow`, which owns the worker
thread, cancellation and the publish-only-from-poll contract.
"""
