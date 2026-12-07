"""Explicit SPOT membership controls over admitted native records."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from html import escape
from math import isfinite
from pathlib import Path

import panel as pn

from sers_core import workspace_ux as ux
from sers_core.spot_combination import spot_record_id
from sers_core.types import SpectralRecord
from sers_core.ui_text import tr

from . import theme
from .widgets import AccessibleCheckbox


class SpotSelection:
    """Stage checkbox edits until the enclosing cohort action is submitted."""

    def __init__(self) -> None:
        self.checks: dict[str, AccessibleCheckbox] = {}
        self._members: dict[str, tuple[str, ...]] = {}
        self._record_ids: tuple[int, ...] = ()
        self._callbacks: list[Callable[[], None]] = []
        self._disabled = False
        self.layout = pn.Column(
            sizing_mode="stretch_width", visible=False,
            stylesheets=[theme.component_css()],
        )

    @property
    def value(self) -> tuple[str, ...]:
        return tuple(
            path for key, box in self.checks.items() if box.value
            for path in self._members[key]
        )

    @property
    def disabled(self) -> bool:
        return self._disabled

    @disabled.setter
    def disabled(self, value: bool) -> None:
        self._disabled = value
        for box in self.checks.values():
            box.disabled = value

    def subscribe(self, callback: Callable[[], None]) -> None:
        self._callbacks.append(callback)

    def _changed(self) -> None:
        for callback in tuple(self._callbacks):
            callback()

    def set_records(self, records: Sequence[SpectralRecord]) -> None:
        """Retain pending checks across refreshes of the same admission."""
        identity = tuple(id(record) for record in records)
        if identity == self._record_ids:
            return
        self._record_ids = identity
        grouped: dict[str, list[SpectralRecord]] = {}
        for record in records:
            grouped.setdefault(spot_record_id(record), []).append(record)
        self.checks.clear()
        self._members.clear()
        for key, members in sorted(grouped.items()):
            ledger = ux.voltage_ledger(members)
            applied_ids = set(ledger["applied_record_ids"])
            voltages = sorted({
                record.voltage for record in members
                if record.filepath in applied_ids and isfinite(record.voltage)
            })
            voltage_range = tr("no applied voltage", "인가 전압 없음")
            if voltages:
                voltage_range = (
                    f"{voltages[0]:g} V" if len(voltages) == 1
                    else f"{voltages[0]:g} to {voltages[-1]:g} V"
                )
            parts = [Path(members[0].filepath).parent.name, voltage_range]
            for category, label in (
                ("ocv", "OCV"), ("non_applied", tr("not applied", "미인가")),
                ("unknown", tr("unknown", "미상")),
            ):
                count = ledger[f"{category}_records"]
                if count:
                    parts.append(f"{label}: {count}")
            parts.append(tr(f"{len(members)} records", f"기록 {len(members)}개"))
            box = AccessibleCheckbox(
                label=" · ".join(parts), value=True, disabled=self.disabled,
                sizing_mode="stretch_width", stylesheets=[theme.component_css()],
            )
            box.param.watch(lambda _event: self._changed(), "value")
            self.checks[key] = box
            self._members[key] = tuple(record.filepath for record in members)
        self.layout[:] = [
            pn.pane.HTML(
                '<p class="sers-muted-note">' + escape(tr(
                    "Select SPOTs to analyze, then apply the cohort selection.",
                    "분석할 SPOT을 선택한 뒤 코호트 선택을 적용하세요.",
                )) + "</p>", stylesheets=[theme.component_css()],
            ),
            *self.checks.values(),
        ] if grouped else []
        self.layout.visible = bool(grouped)
