"""Stable dataset positions, explicit local peak selections and reference controls."""

from __future__ import annotations

from html import escape
from math import isfinite
from pathlib import Path
from typing import TYPE_CHECKING, Any

import panel as pn

from sers_core.comparison_plotting import canonical_comparison_peak, comparison_peak_aliases
from sers_core.display_formatting import format_wavenumber
from sers_core.ui_text import tr

from .comparison_tables import _display_names

if TYPE_CHECKING:
    from .comparison import ComparisonSection


def dataset_labels(self: ComparisonSection) -> dict[str, str]:
    plot_labels = {
        entry.cohort_id: f"{Path(entry.source_dir).name} · {entry.molecule} · "
        f"{entry.metal_folder_label or tr('unknown', '알 수 없음')} · {entry.date}"
        for entry in (self.state.request.cohorts if self.state.request else ())
    }
    duplicates = list(plot_labels.values())
    return {
        key: f"{label} [{key}]" if duplicates.count(label) > 1 else label
        for key, label in plot_labels.items()
    }


def dataset_order(self: ComparisonSection) -> tuple[str, ...]:
    """Display positions belong to stable cohort IDs, including hidden datasets."""
    stored = self.state.stored
    if stored is None:
        return ()
    default = {entry.cohort_id: index for index, entry in enumerate(stored.request.cohorts, 1)}
    return tuple(sorted(default, key=lambda key: (
        self.dataset_positions[key].value if key in self.dataset_positions else default[key],
        default[key],
    )))


def dataset_position_changed(self: ComparisonSection, cohort_id: str, event: Any) -> None:
    if self._rendering:
        return
    # Reconstruct the order before this edit, then insert the selected dataset.
    order = sorted(self.dataset_positions, key=lambda key: (
        event.old if key == cohort_id else self.dataset_positions[key].value))
    order.remove(cohort_id)
    order.insert(event.new - 1, cohort_id)
    self._rendering = True
    try:
        for position, key in enumerate(order, 1):
            self.dataset_positions[key].value = position
    finally:
        self._rendering = False
    self._render_overview()


def sync_extra_peak_choices(self: ComparisonSection) -> None:
    """Additional choices retain explicit local keys across all stored Regions."""
    from .comparison import comparison_peak_options

    if self.state.stored is None:
        return
    options = comparison_peak_options(self.state.stored, self.state.folder_results)
    for cohort_id, checks in self.extra_peak_checks.items():
        primary = self.peak_selects[cohort_id].value
        choices: dict[str, Any] = {
            label: key for key, label in options.get(cohort_id, ())
            if primary is not None and key != primary
        }
        retained = dict.fromkeys(canonical_comparison_peak(self.state.folder_results.get(cohort_id), key)
                                 for key in checks.value)
        kept = [key for key in retained
                if key is not None and primary is not None and key != primary]
        for key in kept:
            if key not in choices.values():
                choices[tr("Unavailable stored selection", "사용할 수 없는 저장된 선택")
                        + f" ({len(choices) + 1})"] = key
        checks.label = tr("Additional peaks · all Regions", "함께 볼 추가 피크 · 모든 Region")
        checks.options = choices
        checks.value = kept
        checks.visible = bool(choices)


def selected_overview_peaks(self: ComparisonSection) -> dict[str, Any]:
    selected = {}
    for cohort_id, control in self.peak_selects.items():
        primary = control.value
        if primary is None:
            continue
        checks = self.extra_peak_checks.get(cohort_id)
        extras = tuple(key for key in checks.options.values()
                       if key in checks.value and key != primary) if checks else ()
        selected[cohort_id] = (primary, *extras) if extras else primary
    return selected


def sync_overview_controls(self: ComparisonSection, labels: dict[str, str]) -> None:
    """Offer every requested dataset and reference; keep choices unless the comparison changed."""
    from .comparison import comparison_peak_options

    stored = self.state.stored
    if stored is None:
        self.overview_controls.visible = False
        return
    identity = (id(stored), stored.request.comparison_id, str(self.state.root))
    fresh = identity != self._overview_identity
    self._overview_identity = identity
    self.overview_controls.visible = True
    names = {**_display_names(stored.request), **labels}
    self._overview_labels = names
    if fresh:
        self.dataset_positions = {}
    for index, entry in enumerate(stored.request.cohorts, 1):
        cohort_id = entry.cohort_id
        label = tr("Display position", "표시 순번") + f" · D{index} · {names.get(cohort_id, cohort_id)}"
        select = self.dataset_positions.get(cohort_id)
        if select is None:
            select = pn.widgets.Select(
                label=label, options=list(range(1, len(stored.request.cohorts) + 1)), value=index,
                disabled=len(stored.request.cohorts) < 2, sizing_mode="stretch_width",
                stylesheets=self._css, css_classes=["sers-dataset-position"],
            )
            select.param.watch(
                lambda event, key=cohort_id: self._dataset_position_changed(key, event), "value")
            self.dataset_positions[cohort_id] = select
        else:
            select.label = label
    self.dataset_order_controls.objects = list(self.dataset_positions.values())

    def unique(pairs: list[tuple[str, str]]) -> dict[str, str]:
        texts = [text for text, _item in pairs]
        return {f"{text} [{item}]" if texts.count(text) > 1 else text: item for text, item in pairs}

    cohorts = unique([(names.get(e.cohort_id, e.cohort_id), e.cohort_id) for e in stored.request.cohorts])
    references = unique([(names.get(e.reference_id, e.reference_id), e.reference_id)
                         for e in stored.request.references])
    for checks, options in ((self.dataset_checks, cohorts), (self.reference_checks, references)):
        if options != checks.options:
            checks.options = options
        wanted = list(options.values()) if fresh else [v for v in checks.value if v in options.values()]
        if wanted != list(checks.value):
            checks.value = wanted
    self.reference_checks.visible = bool(references)
    self.reference_note.object = (
        '<p class="sers-muted-note" data-overview-references="' + str(len(references)) + '"><b>'
        + escape(tr("References shown", "표시할 참조")) + "</b> · " + escape(
            tr("drawn on separate native Region facets, each independently min-max scaled and no "
               "applied potential.",
               "별도 원래 Region 패싯에 그리며 참조마다 독립 최소-최대 변환을 적용합니다. 인가 전위는 없습니다.")
            if references else
            tr("this comparison has no reference items; the spectrum panel shows datasets only.",
               "이 비교에는 참조 항목이 없습니다. 스펙트럼 패널에는 자료만 표시됩니다.")
        ) + "</p>"
    )
    results = self.state.folder_results
    options = comparison_peak_options(stored, results)
    signature = (identity, tuple(sorted(names.items())), tuple(
        (cohort_id, keys) for cohort_id, keys in options.items()),
        tuple((key, id(result)) for key, result in results.items()),
        self.folder_gallery.voltage_domain, tr("en", "ko"),
        tuple((key, select.value) for key, select in self.peak_selects.items()),
        tuple((key, tuple(checks.value)) for key, checks in self.extra_peak_checks.items()),
        self.baseline_select.value)
    if signature == self._peak_signature:
        return
    self._peak_signature = signature
    # Rebuilt only when the comparison, its stored keys or the labels change; a
    # still-valid choice carries over, so an ordinary refresh keeps every widget.
    existing = {} if fresh else self.peak_selects
    existing_extras = {} if fresh else self.extra_peak_checks
    previous = {cohort_id: select.value for cohort_id, select in existing.items()}
    self.peak_selects = {}
    self.extra_peak_checks = {}
    rows: list[Any] = []
    baseline_options: dict[str, Any] = {
        tr("Select an Au cohort / Region / peak", "Au 코호트 / Region / 피크 선택"): None}
    for index, entry in enumerate(stored.request.cohorts):
        cohort_id = entry.cohort_id
        label = names.get(cohort_id, cohort_id)
        choices = options.get(cohort_id, ())
        readable = {}
        for key, text in choices:
            # A range of saved record centres is a label, not a new baseline
            # estimator. The renderer alone validates/aggregates the baseline.
            centers = [
                component.center_cm1
                for region in results[cohort_id].region_results
                if region.region.region_id == key[0]
                for component_keys in (comparison_peak_aliases(region, key),)
                for fit in region.fits
                if fit.success and fit.is_voltage_applied and fit.voltage == 0.0
                and fit.model_family == region.final_decision.choice.family
                and (fit.fit_strategy == "global_voltage_set" or not region.voltage_matrices)
                for component in fit.components
                if (component.candidate_id, component.component_id) in component_keys
                and isfinite(component.center_cm1)
            ]
            zero = (format_wavenumber(min(centers)) + "–" + format_wavenumber(max(centers))
                    + " cm⁻¹" if centers else tr("unavailable", "사용 불가"))
            label_text = text + " · " + tr(
                f"0 mV centres: {zero}", f"0 mV 중심: {zero}")
            readable[label_text] = key
            if entry.metal_group == "Au":
                baseline_options[f"D{index + 1} · {text} · 0 mV: {zero} · "
                                 + label] = (cohort_id, key)
        if not choices and previous.get(cohort_id) is None:
            rows.append(pn.pane.HTML(
                '<p class="sers-muted-note" data-peak-control="unavailable" data-cohort-id="'
                + escape(cohort_id, quote=True) + '"><b>' + escape(label) + "</b> · " + escape(tr(
                    "no stored fitted centres, so position and shift are withheld for this dataset; "
                    "loading never refits.",
                    "저장된 피팅 중심이 없어 이 자료의 위치·이동은 보류됩니다. 불러오기는 다시 피팅하지 "
                    "않습니다.",
                )) + "</p>", stylesheets=self._css, sizing_mode="stretch_width"))
            continue
        select_options: dict[str, Any] = {tr("Unpaired · select Region / peak", "미대응 · Region / 피크 선택"): None,
                                          **readable}
        value = canonical_comparison_peak(results.get(cohort_id), previous.get(cohort_id))
        if value is not None and value not in select_options.values():
            select_options[tr("Unavailable stored selection", "사용할 수 없는 저장된 선택")] = value
        select = existing.get(cohort_id)
        if select is None:
            select = pn.widgets.Select(
                label=label, options=select_options, value=value,
                sizing_mode="stretch_width", stylesheets=self._css,
                css_classes=["sers-overview-peak-select", f"sers-overview-peak-{index}"],
            )
            select.param.watch(self._overview_selection_changed, "value")
        else:
            select.label = label
            select.options = select_options
            select.value = value
        self.peak_selects[cohort_id] = select
        checks = existing_extras.get(cohort_id)
        if checks is None:
            checks = pn.widgets.CheckBoxGroup(
                options={}, value=[], sizing_mode="stretch_width", stylesheets=self._css,
                css_classes=["sers-overview-extra-peaks", f"sers-overview-extra-peaks-{index}"],
            )
            checks.param.watch(self._overview_selection_changed, "value")
        self.extra_peak_checks[cohort_id] = checks
        rows.extend((select, checks))
    self._sync_extra_peak_choices()
    self.peak_controls.objects = rows
    baseline = None if fresh else self.baseline_select.value
    if baseline is not None and baseline not in baseline_options.values():
        baseline_options[tr("Unavailable stored baseline", "사용할 수 없는 저장된 기준")] = baseline
    self.baseline_select.label = tr(
        "Shared Au 0 mV spectral baseline", "공통 Au 0 mV 스펙트럼 기준")
    self.baseline_select.options = baseline_options
    self.baseline_select.value = baseline
