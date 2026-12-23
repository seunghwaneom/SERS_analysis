"""Retain submitted settings and widget state during a presentation refresh."""
from __future__ import annotations

import copy
from typing import Any

import panel as pn
from param.parameterized import discard_events

from .state import SessionState, SubmitForm


def _controls(view: Any) -> dict[tuple, Any]:
    """Stable attribute/dictionary paths, never table row positions."""
    controls: dict[tuple, Any] = {}
    seen: set[int] = set()

    def visit(value: Any, path: tuple) -> None:
        if id(value) in seen:
            return
        seen.add(id(value))
        if isinstance(value, SubmitForm):
            controls[path] = value
            for name, widget in value.widgets.items():
                visit(widget, (*path, "widgets", name))
        elif isinstance(value, pn.viewable.Viewable) and "value" in value.param:
            if not isinstance(value, (pn.widgets.Tabulator, pn.widgets.FileSelector)):
                controls[path] = value
        elif isinstance(value, (pn.Card, pn.Tabs)):
            controls[path] = value
        elif isinstance(value, dict):
            for name, item in value.items():
                visit(item, (*path, name))
        elif (type(value).__module__.startswith(("sers_panel.", "_sers_view_"))
              and not isinstance(value, SessionState)):
            for name, item in vars(value).items():
                if not name.startswith("_") and name not in {"state", "comparison_intake", "workflow"}:
                    visit(item, (*path, name))

    visit(view.sections, ("sections",))
    visit(view.comparison, ("comparison",))
    visit(view.advanced, ("advanced",))
    visit(view.review_tabs, ("review_tabs",))
    return controls


def _restore_controls(old: Any, new: Any) -> None:
    controls = _controls(new)
    for path, source in _controls(old).items():
        target = controls.get(path)
        if target is None:
            continue  # A removed presentation control cannot change evidence.
        if isinstance(source, SubmitForm) and isinstance(target, SubmitForm):
            target._value = copy.copy(source.value)
            continue
        field = "collapsed" if isinstance(source, pn.Card) else "active" if isinstance(source, pn.Tabs) else "value"
        value = getattr(source, field)
        # Output tables, downloads and file payloads are rebuilt from evidence.
        if not isinstance(value, (str, bool, int, float, list, tuple, type(None))):
            continue
        with discard_events(target):
            try:
                setattr(target, field, copy.copy(value))
            except (ValueError, TypeError):
                # A changed set of plot options may retire a display choice.
                # Submitted scientific settings must never silently fall back.
                if "widgets" in path:
                    raise ValueError(f"Cannot preserve input setting: {path}") from None
    # Carry an older two-way display toggle into the per-dataset position controls.
    positions = getattr(new.comparison, "dataset_positions", {})
    old_reverse = getattr(old.comparison, "reverse_datasets", None)
    if not hasattr(old.comparison, "dataset_positions") and getattr(old_reverse, "value", False):
        for position, target in enumerate(reversed(list(positions.values())), 1):
            with discard_events(target):
                target.value = position
    # Comparison freshness refers to the existing run, not this view's lifetime.
    for name in ("_run_output", "_run_digests"):
        if hasattr(old.comparison, name):
            setattr(new.comparison, name, getattr(old.comparison, name))
    new.navigator.selector.value = old.navigator.current
