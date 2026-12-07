"""Per-folder selector for the full single-analysis plots inside a comparison.

Each folder keeps its own result and gallery registry, so the figures are exactly
the single-folder ones, drawn for one folder at a time. Nothing is pooled across folders
and nothing is refitted. Older comparisons without gallery evidence say so.
"""

from __future__ import annotations

import base64
import re
from html import escape
from typing import Any, Mapping

import panel as pn

from sers_core.ui_text import tr
from sers_core.display_formatting import format_millivolt, voltage_domain

from .. import theme
from ..plot_cache import PlotCache
from ..widgets import AccessibleCheckbox
from .results import RESULT_TAB_FIGURES, result_tab_labels


class FolderPlotGallery:
    """Folder, region, figure group, figure, SPOT and potential choices over one result."""

    def __init__(self, stylesheets: list[str] | None = None) -> None:
        css = stylesheets if stylesheets is not None else [theme.component_css()]
        self._css = css
        self._results: Mapping[str, Any] = {}
        self.voltage_domain: tuple[float, float] | None = None
        self._registries: dict[str, tuple[int, Any]] = {}
        self._result_ids: tuple[tuple[str, int], ...] = ()
        self._shared_y_scales = None
        self._preview_cache = PlotCache(max_bytes=16 * 1024 * 1024, max_entries=12)
        self._updating = False
        self._status_rows: list[dict[str, Any]] = []
        self.empty = pn.pane.HTML(stylesheets=css, sizing_mode="stretch_width")
        self.folder_select = pn.widgets.Select(
            label=tr("Folder", "폴더"), options={}, sizing_mode="stretch_width", stylesheets=css)
        self.region_select = pn.widgets.Select(
            label=tr("Region", "영역"), options={}, sizing_mode="stretch_width", stylesheets=css)
        self.category_select = pn.widgets.Select(
            label=tr("Figure group", "그림 묶음"), options={}, sizing_mode="stretch_width", stylesheets=css)
        self.figure_select = pn.widgets.Select(
            label=tr("Figure", "그림"), options={}, sizing_mode="stretch_width", stylesheets=css)
        self.spot_select = pn.widgets.Select(
            label=tr("Spot", "Spot"), options={}, sizing_mode="stretch_width", stylesheets=css)
        self.voltage_select = pn.widgets.Select(
            label=tr("Potential", "전위"), options={}, sizing_mode="stretch_width", stylesheets=css)
        self.exclude_low_r2 = AccessibleCheckbox(
            label=tr("Highlight low-R² SPOTs", "R²가 낮은 SPOT 강조"), visible=False, stylesheets=css)
        self.spot_checks = pn.widgets.CheckBoxGroup(options=[], visible=False, stylesheets=css)
        self.preview = pn.pane.HTML(stylesheets=css, sizing_mode="stretch_width")
        self._controls = pn.Column(
            self.folder_select, self.region_select, self.category_select, self.figure_select,
            self.spot_select, self.voltage_select, self.exclude_low_r2, self.spot_checks,
            self.preview, sizing_mode="stretch_width", stylesheets=css, visible=False,
        )
        self._layout = pn.Column(self.empty, self._controls, sizing_mode="stretch_width", stylesheets=css)
        self.folder_select.param.watch(self._folder_changed, "value")
        self.region_select.param.watch(self._region_changed, "value")
        self.category_select.param.watch(self._category_changed, "value")
        self.spot_select.param.watch(self._spot_changed, "value")
        for widget in (self.figure_select, self.voltage_select, self.exclude_low_r2, self.spot_checks):
            widget.param.watch(self._preview_changed, "value")

    def layout(self) -> pn.Column:
        return self._layout

    # -- data ---------------------------------------------------------------------------

    def update(self, results: Mapping[str, Any], labels: Mapping[str, str], *, saved: bool,
               busy: bool = False, finished: bool = False, defer_preview: bool = False) -> None:
        """Offer the folders that have a live result; explain why there are none otherwise."""
        self._results = results
        # Before any folder/visibility selection: equal voltages share a colour
        # with the comparison overview and every other compared folder.
        try:
            self.voltage_domain = voltage_domain(
                fit.voltage for result in results.values()
                for region in result.region_results for fit in region.fits
                if fit.is_voltage_applied)
        except ValueError:
            self.voltage_domain = None  # No finite applied potential is available.
        result_ids = tuple(sorted((key, id(result)) for key, result in results.items()))
        if result_ids != self._result_ids:
            from sers_core.gallery_scales import SharedGalleryYScales

            self._shared_y_scales = SharedGalleryYScales(results.values())
            self._result_ids = result_ids
            self._registries.clear()
            self._preview_cache.clear()
            self.preview.object = ""
        self._updating = True
        try:
            self._controls.visible = bool(results)
            if results:
                self.empty.object = ""
            else:
                self.empty.object = '<p class="sers-muted-note" data-folder-plots="unavailable">' + escape(
                    tr("Running; folder plots appear when the run finishes.", "실행 중입니다. 실행이 끝나면 폴더별 그림이 나타납니다.")
                    if busy else
                    tr("This older comparison has no stored single-folder plot evidence. Loading "
                       "does not refit the source data.",
                       "이 기존 비교 저장본에는 폴더별 플롯 증거가 없습니다. 불러오기 과정에서 "
                       "원본 자료를 다시 피팅하지 않습니다.")
                    if saved else
                    tr("This run kept no live single-folder results (parallel workers fit in separate "
                       "processes). Nothing is refitted to draw them; run with one worker to browse them.",
                       "이 실행은 폴더별 단일 분석 결과를 보존하지 않았습니다(병렬 작업자는 별도 프로세스에서 "
                       "피팅). 그림을 그리려고 다시 피팅하지 않습니다. 작업자 1개로 실행하면 볼 수 있습니다.")
                    if finished else
                    tr("Single-folder plots appear after a comparison run finishes.",
                       "비교 실행이 끝나면 폴더별 단일 분석 그림이 나타납니다.")
                ) + "</p>"
            options = {labels.get(key, key): key for key in results}
            if options != self.folder_select.options:
                self.folder_select.options = options
            if self.folder_select.value not in options.values():
                self.folder_select.value = next(iter(options.values()), None)
        finally:
            self._updating = False
        if not defer_preview or not results:
            self._sync_regions()

    def registry(self, folder: str | None = None) -> Any:
        """The gallery registry of one folder's own result, built once per result."""
        from sers_core.gallery_rendering import AnalysisGalleryRegistry

        key = folder if folder is not None else self.folder_select.value
        result = self._results.get(key) if key is not None else None
        if result is None:
            return None
        cached = self._registries.get(key)
        if cached is None or cached[0] != id(result):
            cached = (id(result), AnalysisGalleryRegistry(result, shared_y_scales=self._shared_y_scales))
            self._registries[key] = cached
        return cached[1]

    # -- option sync --------------------------------------------------------------------

    def _folder_changed(self, _event: Any) -> None:
        if not self._updating:
            self._sync_regions()

    def _sync_regions(self) -> None:
        from sers_core.plotting import final_status_rows

        registry = self.registry()
        self._updating = True
        try:
            if registry is None:
                for widget in (self.region_select, self.category_select, self.figure_select,
                               self.spot_select, self.voltage_select):
                    widget.options = {}
                    widget.value = None
                self._status_rows = []
            else:
                result = registry.result
                self._status_rows = final_status_rows(result)
                bounds = {item.region.region_id: item.region.bounds_cm1 for item in result.region_results}
                regions = {
                    (tr("All regions", "모든 영역") if key == "all-regions" else
                     tr(f"Region {index} · ", f"영역 {index} · ") + "–".join(f"{b:g}" for b in bounds[key])
                     + " cm⁻¹"): key
                    for index, key in enumerate(registry.selectable_region_ids, start=1)
                }
                if regions != self.region_select.options:
                    self.region_select.options = regions
                if self.region_select.value not in regions.values():
                    self.region_select.value = next(iter(regions.values()), None)
        finally:
            self._updating = False
        self._sync_categories()

    def _region_changed(self, _event: Any) -> None:
        if not self._updating:
            self._sync_categories()

    def _tab_figures(self, registry: Any, region: str) -> dict[str, list[tuple[str, str]]]:
        available = {(category, name) for category in ("quality", "voltage", "evidence", "publication")
                     for name, _label in registry.choices(category, region)}
        status = next((row for row in self._status_rows if row["region_id"] == region), None)
        tabs: dict[str, list[tuple[str, str]]] = {}
        for key, pairs in RESULT_TAB_FIGURES.items():
            chosen = [pair for pair in pairs if pair in available]
            if key == "evidence" and status is not None and status["qc_fully_normal"]:
                chosen = [pair for pair in chosen if pair[1] != "voltage-matrix-qc"]
            if key == "report":
                chosen += [("publication", name) for name, _label in registry.choices("publication", region)]
            if chosen:
                tabs[key] = chosen
        return tabs

    def _sync_categories(self) -> None:
        registry, region = self.registry(), self.region_select.value
        self._updating = True
        try:
            tabs = self._tab_figures(registry, region) if registry is not None and region else {}
            labels = result_tab_labels()
            categories = {labels[key]: key for key in RESULT_TAB_FIGURES if key in tabs}
            if categories != self.category_select.options:
                self.category_select.options = categories
            if self.category_select.value not in categories.values():
                self.category_select.value = next(iter(categories.values()), None)
        finally:
            self._updating = False
        self._sync_figures()

    def _category_changed(self, _event: Any) -> None:
        if not self._updating:
            self._sync_figures()

    def _sync_figures(self) -> None:
        registry, region = self.registry(), self.region_select.value
        self._updating = True
        try:
            figures: dict[str, str] = {}
            if registry is not None and region:
                labels = {(category, name): label for category in ("quality", "voltage", "evidence", "publication")
                          for name, label in registry.choices(category, region)}
                tabs = self._tab_figures(registry, region)
                for category, name in tabs.get(self.category_select.value, []):
                    label = labels.get((category, name), name)
                    if category == "publication":
                        label = (tr("M4 · diagnostics not run (status)", "M4 · 진단 미실행 (상태)")
                                 if registry.diagnostics_not_run(region, name)
                                 else tr(f"Publication · {label}", f"출판 · {label}"))
                    figures[label] = f"{category}|{name}"
            if figures != self.figure_select.options:
                self.figure_select.options = figures
            if self.figure_select.value not in figures.values():
                self.figure_select.value = next(iter(figures.values()), None)
            spots = list(registry.spots(region)) if registry is not None and region else []
            self.spot_select.options = {tr("All spots", "전체 spot"): None, **{spot: spot for spot in spots}}
            if self.spot_select.value not in self.spot_select.options.values():
                self.spot_select.value = None
            checkable = spots if region != "all-regions" else []
            if checkable != self.spot_checks.options:
                kept = [spot for spot in self.spot_checks.value if spot in checkable]
                self.spot_checks.options = checkable
                self.spot_checks.value = kept or list(checkable)
        finally:
            self._updating = False
        self._sync_voltages()

    def _spot_changed(self, _event: Any) -> None:
        if not self._updating:
            self._sync_voltages()

    def _sync_voltages(self) -> None:
        registry, region = self.registry(), self.region_select.value
        self._updating = True
        try:
            voltages = registry.voltages(region, self.spot_select.value) if registry is not None and region else ()
            options = {tr("All potentials", "전체 전위"): None,
                       **{format_millivolt(value): value for value in voltages}}
            self.voltage_select.options = options
            if self.voltage_select.value not in options.values():
                self.voltage_select.value = None
        finally:
            self._updating = False
        self.render_preview()

    def _preview_changed(self, _event: Any) -> None:
        if not self._updating:
            self.render_preview()

    # -- drawing ------------------------------------------------------------------------

    def selected_figure(self) -> tuple[str | None, str | None]:
        value = self.figure_select.value
        if not value or "|" not in str(value):
            return None, None
        category, name = str(value).split("|", 1)
        return category, name

    def render_preview(self) -> None:
        from sers_core.gallery_rendering import GallerySelection
        from sers_core.preview_views import gallery_preview

        registry, region = self.registry(), self.region_select.value
        category, name = self.selected_figure()
        self.exclude_low_r2.visible = name == "spot-mean-slope"
        self.spot_checks.visible = name == "spot-mean-selection"
        if registry is None or not region or category is None or not name:
            self.preview.object = ""
            return
        if (category == "publication" and registry.publication_unavailable_reason is None
                and registry.diagnostics_not_run(region, name)):
            self.preview.object = (
                '<div class="sers-gate-note" data-status-card="m4" role="status">' + escape(tr(
                    "M4 · diagnostics not run. This is not a zero sensitivity: the diagnostics were "
                    "never computed for this folder.",
                    "M4 · 진단 미실행. 민감도가 0이라는 뜻이 아닙니다. 이 폴더의 진단은 계산되지 않았습니다.",
                )) + "</div>")
            return
        spot_ids = tuple(sorted(self.spot_checks.value or ())) if name == "spot-mean-selection" else None
        selection = GallerySelection(
            region, category, name, self.spot_select.value, self.voltage_select.value,
            highlight_low_r2_spots=bool(self.exclude_low_r2.value), spot_ids=spot_ids,
            voltage_domain=self.voltage_domain,
        )
        key = (id(registry), selection, tr("en", "ko"),
               tuple((item.region.region_id, item.final_decision.peak_names)
                     for item in registry.result.region_results))
        try:
            cached = self._preview_cache.get(key)
            if cached is None:
                cached = gallery_preview(registry, selection)
                self._preview_cache.put(key, cached, len(cached[0]))
            png, caption = cached
        except (ValueError, RuntimeError) as error:
            self.preview.object = (
                '<div class="sers-error" role="alert">' + escape(tr(
                    "The figure could not be prepared. See Details below for the cause.",
                    "그림을 준비하지 못했습니다. 아래 상세에서 원인을 확인하세요.")) + "</div>"
                "<details><summary>" + escape(tr("Details", "상세")) + "</summary><pre>"
                + escape(str(error)) + "</pre></details>")
            return
        folder = re.sub(r"[^A-Za-z0-9._-]+", "_", str(self.folder_select.value))[:60]
        encoded = base64.b64encode(png).decode("ascii")
        alt = escape(tr("Single-folder analysis figure", "폴더별 단일 분석 그림"))
        scroll_attributes = ""
        minimum_width = ""
        if name == "global-model-evidence":
            scroll_label = escape(tr(
                "Model comparison and score details; scroll horizontally to read all columns",
                "모델 비교와 점수 상세; 모든 열을 읽으려면 가로로 스크롤하세요",
            ))
            scroll_attributes = f' role="region" tabindex="0" aria-label="{scroll_label}"'
            minimum_width = "min-width:1100px;"
        self.preview.object = (
            f'<div class="sers-figure-scroll"{scroll_attributes} style="overflow-x:auto;max-width:100%;">'
            f'<img src="data:image/png;base64,{encoded}" alt="{alt}" data-folder-figure="1" '
            f'data-folder-id="{escape(folder, quote=True)}" '
            f'style="display:block;width:100%;{minimum_width}height:auto;"></div>'
            '<p class="sers-muted-note">' + escape(tr(
                "This folder only; nothing is pooled with other folders.",
                "이 폴더만의 그림입니다. 다른 폴더와 합치지 않습니다.")) + "</p>"
            + ("<details><summary>" + escape(tr("Details · figure record", "상세 · 그림 기록"))
               + "</summary><pre>" + escape(caption) + "</pre></details>" if caption else ""))
