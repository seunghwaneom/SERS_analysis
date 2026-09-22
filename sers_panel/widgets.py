"""Shared Panel widgets for the SERS console."""

from __future__ import annotations

from typing import Any

import panel as pn
from bokeh.models import CheckboxGroup as _BkCheckboxGroup


class AccessibleCheckbox(pn.widgets.Checkbox):
    """Boolean Panel checkbox rendered with Bokeh's native labelled input.

    Panel's own Checkbox renders an input without an accessible name, so
    assistive technology and label-based automation cannot find it.
    """

    _widget_type = _BkCheckboxGroup
    _rename = {**pn.widgets.Checkbox._rename, "label": "labels"}

    def _process_param_change(self, params: dict[str, Any]) -> dict[str, Any]:
        properties = super()._process_param_change(params)
        if "labels" in properties:
            properties["labels"] = [properties["labels"]]
        if "active" in properties:
            properties["active"] = [0] if properties["active"] else []
        return properties

    def _process_property_change(self, properties: dict[str, Any]) -> dict[str, Any]:
        if "active" in properties:
            properties = {**properties, "active": bool(properties["active"])}
        return super()._process_property_change(properties)
