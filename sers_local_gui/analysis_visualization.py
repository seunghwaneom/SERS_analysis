"""Tk ownership wrapper for the stage-aware analysis figure."""

from __future__ import annotations

import tkinter as tk
from io import BytesIO
from typing import Callable
from collections.abc import Collection, Sequence
from dataclasses import replace
from tkinter import ttk

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from sers_core.types import AnalysisPlanDraft, AnalysisResult
from sers_core.gallery_rendering import (
    GALLERY_CATEGORIES,
    MATPLOTLIB_LOCK,
    AnalysisGalleryRegistry,
    GalleryRenderWorker,
    GallerySelection,
)

from .analysis_assessment import build_global_presentation_payload, render_assessment
from .analysis_rendering import (
    AnalysisView,
    EvidenceBasis,
    render_empty,
    render_final,
    render_spectra,
    render_voltage_independent,
)
from .frames import COLORS

EMBEDDED_ANALYSIS_CANVAS_HEIGHT = 320


class _SerializedTkCanvas(FigureCanvasTkAgg):
    def draw(self) -> None:
        if not MATPLOTLIB_LOCK.acquire(blocking=False):
            if not getattr(self, "_draw_retry", None):
                self._draw_retry = self.get_tk_widget().after(25, self._retry_draw)
            return
        try:
            super().draw()
        finally:
            MATPLOTLIB_LOCK.release()

    def _retry_draw(self) -> None:
        self._draw_retry = None
        self.draw_idle()

    def resize(self, event: tk.Event[tk.Misc]) -> None:
        if not MATPLOTLIB_LOCK.acquire(blocking=False):
            self._pending_resize = event
            if not getattr(self, "_resize_retry", None):
                self._resize_retry = self.get_tk_widget().after(25, self._retry_resize)
            return
        try:
            after_id = getattr(self, "_resize_retry", None)
            if after_id is not None:
                self.get_tk_widget().after_cancel(after_id)
                self._resize_retry = None
            super().resize(event)
        finally:
            MATPLOTLIB_LOCK.release()

    def _retry_resize(self) -> None:
        self._resize_retry = None
        self.resize(self._pending_resize)

    def cancel_pending(self) -> None:
        for attribute in ("_draw_retry", "_resize_retry", "_idle_draw_id"):
            after_id = getattr(self, attribute, None)
            if after_id is not None:
                self.get_tk_widget().after_cancel(after_id)
                setattr(self, attribute, None)


class AnalysisVisualization:
    """Own the embedded figure and redraw it from published workflow state."""

    def __init__(
        self, parent: tk.Misc, *,
        copy_image: Callable[[bytes], str] | None = None,
        show_image: Callable[[str, bytes], None] | None = None,
    ) -> None:
        self.frame = ttk.LabelFrame(
            parent,
            text="  ANALYSIS CANVAS  ",
            style="Card.TLabelframe",
        )
        self.frame.columnconfigure(0, weight=1)
        self.frame.rowconfigure(3, weight=1, minsize=EMBEDDED_ANALYSIS_CANVAS_HEIGHT)
        self.title_var = tk.StringVar(parent, "Analysis canvas")
        self.summary_var = tk.StringVar(
            parent,
            "Choose a spectra folder, then discover candidate regions.",
        )
        self.evidence_basis_var = tk.StringVar(parent, "working")
        heading = ttk.Frame(self.frame, style="Card.TFrame")
        heading.grid(row=0, column=0, sticky="ew")
        heading.columnconfigure(0, weight=1)
        ttk.Label(heading, textvariable=self.title_var, style="Title.TLabel").grid(
            row=0, column=0, sticky="w"
        )
        self.summary_toggle = ttk.Button(
            heading, text="Details", style="Quiet.TButton", command=self._toggle_summary,
        )
        self.summary_toggle.grid(row=0, column=1, sticky="e")
        self.summary_label = ttk.Label(
            self.frame,
            textvariable=self.summary_var,
            style="Muted.TLabel",
            wraplength=680,
            justify="left",
        )
        self.summary_label.grid(row=1, column=0, sticky="ew", pady=(1, 2))
        self.summary_label.grid_remove()
        self._summary_expanded = False
        self.evidence_controls = ttk.Frame(self.frame, style="Card.TFrame")
        ttk.Label(
            self.evidence_controls,
            text="Evidence:",
            style="Label.TLabel",
        ).pack(side="left", padx=(0, 5))
        for text, value in (("Working", "working"), ("Raw", "raw")):
            ttk.Radiobutton(
                self.evidence_controls,
                text=text,
                variable=self.evidence_basis_var,
                value=value,
                command=self._on_evidence_basis_changed,
                style="Choice.TRadiobutton",
            ).pack(side="left", padx=(0, 8))
        self.evidence_controls.grid(row=2, column=0, sticky="w", pady=(0, 2))
        self.figure = Figure(
            figsize=(7.0, EMBEDDED_ANALYSIS_CANVAS_HEIGHT / 100),
            dpi=100,
            facecolor=COLORS["surface"],
        )
        self.canvas = _SerializedTkCanvas(self.figure, master=self.frame)
        canvas_widget = self.canvas.get_tk_widget()
        canvas_widget.configure(width=1, height=EMBEDDED_ANALYSIS_CANVAS_HEIGHT)
        canvas_widget.grid(row=3, column=0, sticky="nsew")
        self.frame.bind("<Configure>", self._on_resize, add="+")
        self._closed = False
        self._copy_image = copy_image
        self._show_image = show_image
        self._gallery_worker: GalleryRenderWorker | None = None
        self._gallery_registry: AnalysisGalleryRegistry | None = None
        self._gallery_result: AnalysisResult | None = None
        self._gallery_generation = 0
        self._gallery_after_id: str | None = None
        self._gallery_render_pending = False
        self._gallery_invalidated = False
        self._render_after_id: str | None = None
        self._last_view: AnalysisView | None = None
        self._create_gallery_controls()
        self.independent_controls = ttk.Frame(self.frame, style="Card.TFrame")
        self.independent_controls.columnconfigure(1, weight=1)
        self.independent_controls.columnconfigure(3, weight=1)
        self.independent_region_var = tk.StringVar(parent)
        self.independent_record_var = tk.StringVar(parent)
        self.independent_model_var = tk.StringVar(parent)
        self.independent_metric_var = tk.StringVar(parent, "Fit")
        self._independent_combos = []
        for index, (label, variable) in enumerate((
            ("Region", self.independent_region_var),
            ("Spectrum / voltage", self.independent_record_var),
            ("Model", self.independent_model_var),
            ("View", self.independent_metric_var),
        )):
            row, column = divmod(index, 2)
            ttk.Label(self.independent_controls, text=label).grid(row=row, column=2 * column, sticky="w")
            combo = ttk.Combobox(self.independent_controls, textvariable=variable, state="readonly", width=12)
            combo.grid(row=row, column=2 * column + 1, sticky="ew", padx=3, pady=2)
            combo.bind("<<ComboboxSelected>>", lambda _event: self.render(*self._last_render_args))
            self._independent_combos.append(combo)

    def _independent_selection(self, result: AnalysisResult) -> tuple[str, int, str, str]:
        regions = {item.region.region_id: item for item in result.voltage_independent_results}
        region_id = self.independent_region_var.get()
        if region_id not in regions:
            region_id = next(iter(regions))
        region = regions[region_id]
        records = {
            f"{index + 1}: {item.spot} / {item.voltage_label or f'{item.voltage:g} V'}": index
            for index, item in enumerate(region.records)
        }
        record_label = self.independent_record_var.get()
        if record_label not in records:
            record_label = next(iter(records), "")
        index = records.get(record_label, 0)
        models = tuple(item.key for item in region.records[index].fits) if region.records else ()
        model = self.independent_model_var.get()
        if model not in models:
            model = (region.records[index].preferred_model or models[0]) if models else ""
        for combo, variable, values, value in zip(
            self._independent_combos,
            (self.independent_region_var, self.independent_record_var, self.independent_model_var, self.independent_metric_var),
            (tuple(regions), tuple(records), models, ("Fit", "Center", "Area", "FWHM")),
            (region_id, record_label, model, self.independent_metric_var.get()),
        ):
            combo.configure(values=values)
            variable.set(value)
        self.independent_controls.grid(row=2, column=0, sticky="ew")
        return region_id, index, model, self.independent_metric_var.get()

    def _toggle_summary(self) -> None:
        self._summary_expanded = not self._summary_expanded
        if self._summary_expanded:
            self.summary_label.grid()
            self.summary_toggle.configure(text="Hide details")
        else:
            self.summary_label.grid_remove()
            self.summary_toggle.configure(text="Details")

    def _create_gallery_controls(self) -> None:
        self.gallery_controls = ttk.Frame(self.frame, style="Card.TFrame")
        self.gallery_controls.columnconfigure(1, weight=1)
        self.gallery_controls.columnconfigure(3, weight=1)
        self.gallery_region_var = tk.StringVar(self.frame)
        self.gallery_spot_var = tk.StringVar(self.frame, "All spots")
        self.gallery_voltage_var = tk.StringVar(self.frame, "All voltages")
        self.gallery_choice_var = tk.StringVar(self.frame)
        self.gallery_representative_var = tk.StringVar(self.frame, "Representative")
        self.gallery_status_var = tk.StringVar(self.frame, "")
        controls = (
            ("Region", self.gallery_region_var),
            ("Spot", self.gallery_spot_var),
            ("Voltage", self.gallery_voltage_var),
            ("View", self.gallery_choice_var),
        )
        combos = []
        for index, (label, variable) in enumerate(controls):
            row, column = divmod(index, 2)
            ttk.Label(self.gallery_controls, text=label, style="Label.TLabel").grid(
                row=row, column=column * 2, sticky="w", padx=(0, 4), pady=2,
            )
            combo = ttk.Combobox(
                self.gallery_controls, textvariable=variable,
                state="readonly", width=12,
            )
            combo.grid(row=row, column=column * 2 + 1, sticky="ew", padx=(0, 6), pady=2)
            combo.bind("<<ComboboxSelected>>", self._gallery_selection_changed)
            combos.append(combo)
        (self.gallery_region_combo, self.gallery_spot_combo,
         self.gallery_voltage_combo, self.gallery_choice_combo) = combos
        self.gallery_representative_combo = ttk.Combobox(
            self.gallery_controls, textvariable=self.gallery_representative_var,
            state="readonly", values=("Representative", "Worst residual"), width=15,
        )
        self.gallery_representative_combo.grid(row=2, column=0, columnspan=2, sticky="w", pady=2)
        self.gallery_representative_combo.bind("<<ComboboxSelected>>", self._gallery_selection_changed)
        self.gallery_copy_button = ttk.Button(
            self.gallery_controls, text="Copy plot", command=self._copy_gallery_image,
            style="Quiet.TButton", state="disabled",
        )
        self.gallery_copy_button.grid(row=2, column=2, sticky="e", padx=(0, 4))
        self.gallery_open_button = ttk.Button(
            self.gallery_controls, text="Open plot", command=self._open_gallery_image,
            style="Quiet.TButton", state="disabled",
        )
        self.gallery_open_button.grid(row=2, column=3, sticky="e")
        self.gallery_notebook = ttk.Notebook(self.frame, style="Evidence.TNotebook", height=360)
        self.gallery_notebook.enable_traversal()
        self._gallery_canvases: dict[str, tk.Canvas] = {}
        self._gallery_photos: dict[str, object] = {}
        self._gallery_pngs: dict[str, bytes] = {}
        self._gallery_titles: dict[str, str] = {}
        self._gallery_resize_after: dict[str, str] = {}
        for category, label in GALLERY_CATEGORIES:
            page = ttk.Frame(self.gallery_notebook, style="Card.TFrame")
            page.columnconfigure(0, weight=1)
            page.rowconfigure(1, weight=1, minsize=EMBEDDED_ANALYSIS_CANVAS_HEIGHT)
            status = ttk.Label(
                page, textvariable=self.gallery_status_var, style="Muted.TLabel", wraplength=500,
            )
            status.grid(
                row=0, column=0, columnspan=2, sticky="ew", padx=4, pady=2,
            )
            status.bind("<Configure>", lambda event, label=status: label.configure(wraplength=max(150, event.width)))
            canvas = tk.Canvas(
                page, background=COLORS["surface"], highlightthickness=0,
                width=1, height=EMBEDDED_ANALYSIS_CANVAS_HEIGHT,
            )
            canvas.grid(row=1, column=0, sticky="nsew")
            scrollbar = ttk.Scrollbar(page, command=canvas.yview)
            scrollbar.grid(row=1, column=1, sticky="ns")
            canvas.configure(yscrollcommand=scrollbar.set)
            canvas.bind("<Configure>", lambda _event, key=category: self._schedule_gallery_resize(key))
            canvas.bind("<MouseWheel>", lambda event, target=canvas: self._scroll_gallery(event, target))
            self._gallery_canvases[category] = canvas
            self.gallery_notebook.add(page, text=label)
        self.gallery_notebook.bind("<<NotebookTabChanged>>", self._gallery_selection_changed)
        self._gallery_choices: dict[str, str] = {}

    def present_gallery(self, result: AnalysisResult, *, publication_context=None) -> None:
        if result is self._gallery_result and publication_context is None:
            return
        self._discard_gallery()
        self._gallery_result = result
        self._gallery_registry = (
            AnalysisGalleryRegistry(result)
            if publication_context is None
            else AnalysisGalleryRegistry(result, publication_context=publication_context)
        )
        self._gallery_worker = GalleryRenderWorker(self._gallery_registry)
        self._gallery_region_ids = {
            self._gallery_registry.region_labels[region_id]: region_id
            for region_id in self._gallery_registry.selectable_region_ids
        }
        for control in self._gallery_selection_controls:
            control.configure(state="readonly")
        self.gallery_region_combo.configure(values=tuple(self._gallery_region_ids))
        self.gallery_region_var.set(next(iter(self._gallery_region_ids), ""))
        self.gallery_spot_var.set("All spots")
        self.gallery_voltage_var.set("All voltages")
        self.gallery_representative_var.set("Representative")
        self.gallery_choice_var.set("")
        self.gallery_notebook.select(0)
        self.canvas.get_tk_widget().grid_remove()
        self.evidence_controls.grid_remove()
        self.gallery_controls.grid(row=2, column=0, sticky="ew", pady=(2, 4))
        self.gallery_notebook.grid(row=3, column=0, sticky="nsew")
        self.title_var.set("Fit quality")
        self.summary_var.set(
            "Select a region, spot and voltage to inspect the observed spectrum, fit and residual. "
            "Heights and centers are fitted per voltage; peak shapes are shared. "
            "Each figure states its uncertainty method and availability. "
            "Asymmetric shapes are empirical; peak height is distinct from peak area."
        )
        self._gallery_selection_changed()

    def _gallery_category(self) -> str:
        return GALLERY_CATEGORIES[self.gallery_notebook.index("current")][0]

    @property
    def focus_controls(self) -> tuple[tk.Misc, ...]:
        return (
            self.summary_toggle, self.gallery_notebook,
            self.gallery_region_combo, self.gallery_spot_combo,
            self.gallery_voltage_combo, self.gallery_choice_combo,
            self.gallery_representative_combo,
            self.gallery_copy_button, self.gallery_open_button,
        )

    def invalidate_gallery(self) -> None:
        if self._gallery_worker is not None:
            self._gallery_worker.invalidate()
            self._gallery_generation += 1
            self._gallery_invalidated = True
            self.gallery_status_var.set("Previous analysis · waiting for the current operation")
            for control in self._gallery_selection_controls:
                control.configure(state="disabled")
        self._gallery_render_pending = False
        self.gallery_copy_button.configure(state="disabled")
        self.gallery_open_button.configure(state="disabled")

    @property
    def _gallery_selection_controls(self) -> tuple[ttk.Combobox, ...]:
        return (
            self.gallery_region_combo, self.gallery_spot_combo,
            self.gallery_voltage_combo, self.gallery_choice_combo,
            self.gallery_representative_combo,
        )

    def resume_gallery(self) -> None:
        if self._closed or not self._gallery_invalidated:
            return
        self._gallery_invalidated = False
        for control in self._gallery_selection_controls:
            control.configure(state="readonly")
        self._gallery_selection_changed()

    def _gallery_selection_changed(self, event: tk.Event[tk.Misc] | None = None) -> None:
        registry = self._gallery_registry
        worker = self._gallery_worker
        if self._closed or self._gallery_invalidated or registry is None or worker is None:
            return
        region_id = self._gallery_region_ids.get(self.gallery_region_var.get())
        if not region_id:
            self.gallery_status_var.set("No regions are available.")
            return
        if event is not None and event.widget is self.gallery_region_combo:
            self.gallery_spot_var.set("All spots")
            self.gallery_voltage_var.set("All voltages")
        if event is not None and event.widget is self.gallery_spot_combo:
            self.gallery_voltage_var.set("All voltages")
        spots = registry.spots(region_id)
        self.gallery_spot_combo.configure(values=("All spots", *spots))
        spot = self.gallery_spot_var.get()
        if spot not in spots:
            spot = "All spots"
            self.gallery_spot_var.set(spot)
        spot_id = None if spot == "All spots" else spot
        self._voltage_values = {f"{value:g} V": value for value in registry.voltages(region_id, spot_id)}
        self.gallery_voltage_combo.configure(values=("All voltages", *self._voltage_values))
        if self.gallery_voltage_var.get() not in self._voltage_values:
            self.gallery_voltage_var.set("All voltages")
        category = self._gallery_category()
        if category == "publication" or (region_id == "all-regions" and category != "quality"):
            self.gallery_voltage_var.set("All voltages")
        self.gallery_voltage_combo.configure(state="readonly" if category == "quality" else "disabled")
        self.title_var.set(dict(GALLERY_CATEGORIES)[category])
        choices = registry.choices(category, region_id)
        self._gallery_choices = {label: name for name, label in choices}
        self.gallery_choice_combo.configure(values=tuple(self._gallery_choices))
        if self.gallery_choice_var.get() not in self._gallery_choices:
            self.gallery_choice_var.set(next(iter(self._gallery_choices), ""))
        figure_name = self._gallery_choices.get(self.gallery_choice_var.get())
        spot_supported = category in {"quality", "voltage"} and figure_name != "aggregate-slope-forest"
        self.gallery_spot_combo.configure(state="readonly" if spot_supported else "disabled")
        if not spot_supported:
            self.gallery_spot_var.set("All spots")
            spot_id = None
        representative_supported = category == "quality" and region_id != "all-regions"
        self.gallery_representative_combo.configure(state="readonly" if representative_supported else "disabled")
        if region_id == "all-regions":
            self.gallery_representative_var.set("Representative")
        if not choices:
            worker.invalidate()
            self._gallery_generation += 1
            self._gallery_render_pending = False
            if self._gallery_after_id is not None:
                self.frame.after_cancel(self._gallery_after_id)
                self._gallery_after_id = None
            self.gallery_choice_combo.configure(state="disabled")
            self.gallery_status_var.set("Plot unavailable for this region and category.")
            self.gallery_copy_button.configure(state="disabled")
            self.gallery_open_button.configure(state="disabled")
            self._gallery_canvases[category].delete("all")
            self._gallery_pngs.pop(category, None)
            self._gallery_photos.pop(category, None)
            self._gallery_titles.pop(category, None)
            return
        self.gallery_choice_combo.configure(state="readonly")
        selection = GallerySelection(
            region_id=region_id, category=category,
            figure_name=figure_name,
            spot_id=spot_id, voltage=self._voltage_values.get(self.gallery_voltage_var.get()),
            representative="worst_residual" if self.gallery_representative_var.get() == "Worst residual" else "default",
        )
        self._gallery_generation = worker.request(selection)
        self._gallery_render_pending = True
        self.gallery_status_var.set("Rendering selected plot…")
        self.gallery_copy_button.configure(state="disabled")
        self.gallery_open_button.configure(state="disabled")
        self._gallery_canvases[category].delete("all")
        self._gallery_pngs.pop(category, None)
        self._gallery_photos.pop(category, None)
        self._schedule_gallery_poll()

    def _schedule_gallery_poll(self) -> None:
        if self._gallery_after_id is None and not self._closed:
            self._gallery_after_id = self.frame.after(25, self._poll_gallery)

    def _poll_gallery(self) -> None:
        self._gallery_after_id = None
        worker = self._gallery_worker
        if self._closed or worker is None:
            return
        for rendered in worker.poll():
            if rendered.generation != self._gallery_generation:
                continue
            self._gallery_render_pending = False
            if rendered.state == "error":
                self.gallery_status_var.set(f"Plot unavailable: {rendered.error}")
                continue
            category = rendered.selection.category
            self._gallery_pngs[category] = rendered.png_bytes
            self._gallery_titles[category] = self.gallery_choice_var.get()
            self._display_gallery_image(category)
            self.gallery_status_var.set(
                rendered.caption or "Ready · uncertainty is ±1 standard error where available")
            self.gallery_copy_button.configure(state="normal" if self._copy_image else "disabled")
            self.gallery_open_button.configure(state="normal" if self._show_image else "disabled")
        if self._gallery_render_pending:
            self._schedule_gallery_poll()

    def _schedule_gallery_resize(self, category: str) -> None:
        after_id = self._gallery_resize_after.get(category)
        if after_id is not None:
            self.frame.after_cancel(after_id)
        self._gallery_resize_after[category] = self.frame.after(100, self._display_gallery_image, category)

    def _display_gallery_image(self, category: str) -> None:
        self._gallery_resize_after.pop(category, None)
        png_bytes = self._gallery_pngs.get(category)
        if self._closed or png_bytes is None:
            return
        from PIL import Image, ImageTk

        canvas = self._gallery_canvases[category]
        with Image.open(BytesIO(png_bytes)) as source:
            width = max(1, canvas.winfo_width() - 4)
            height = max(1, round(source.height * min(1.0, width / source.width)))
            source.thumbnail((width, height), Image.Resampling.LANCZOS)
            photo = ImageTk.PhotoImage(source, master=canvas)
        self._gallery_photos[category] = photo
        canvas.delete("all")
        canvas.create_image(2, 0, anchor="nw", image=photo)
        canvas.configure(scrollregion=(0, 0, photo.width() + 4, photo.height()))

    @staticmethod
    def _scroll_gallery(event: tk.Event[tk.Misc], canvas: tk.Canvas) -> str:
        canvas.yview_scroll(-int(event.delta / 120), "units")
        return "break"

    def _copy_gallery_image(self) -> None:
        png_bytes = self._gallery_pngs.get(self._gallery_category())
        if png_bytes is not None and self._copy_image is not None:
            kind = self._copy_image(png_bytes)
            self.gallery_status_var.set("Copied plot image" if kind == "image" else "Copied plot PNG path")

    def _open_gallery_image(self) -> None:
        category = self._gallery_category()
        png_bytes = self._gallery_pngs.get(category)
        if png_bytes is not None and self._show_image is not None:
            self._show_image(self._gallery_titles.get(category, "Analysis plot"), png_bytes)

    def _discard_gallery(self) -> None:
        if self._gallery_worker is not None:
            self._gallery_worker.close()
        self._gallery_worker = None
        self._gallery_registry = None
        self._gallery_result = None
        self._gallery_render_pending = False
        self._gallery_invalidated = False
        if self._gallery_after_id is not None:
            self.frame.after_cancel(self._gallery_after_id)
            self._gallery_after_id = None
        for after_id in self._gallery_resize_after.values():
            self.frame.after_cancel(after_id)
        self._gallery_resize_after.clear()
        for canvas in self._gallery_canvases.values():
            canvas.delete("all")
        self._gallery_pngs.clear()
        self._gallery_photos.clear()
        self._gallery_titles.clear()
        self.gallery_controls.grid_remove()
        self.gallery_notebook.grid_remove()

    def render(
        self, result: AnalysisResult | None, draft: AnalysisPlanDraft,
        selected_candidate_ids: Collection[str],
        merged_candidate_groups: Sequence[Sequence[str]],
        active_region_id: str | None = None, generation: int = 0,
    ) -> AnalysisView:
        if self._closed:
            raise RuntimeError("The analysis visualization is closed.")
        args = (result, draft, selected_candidate_ids, merged_candidate_groups, active_region_id, generation)
        self._last_render_args = args
        if hasattr(self, "gallery_notebook") and result is not None and result.plan is not None:
            self.present_gallery(result)
            self._last_view = AnalysisView("final", self.title_var.get(), self.summary_var.get())
            return self._last_view
        if hasattr(self, "gallery_notebook"):
            self._discard_gallery()
            self.canvas.get_tk_widget().grid()
        if not MATPLOTLIB_LOCK.acquire(blocking=False):
            if getattr(self, "_render_after_id", None) is None:
                self._render_after_id = self.frame.after(25, self._retry_render)
            return self._last_view or AnalysisView("empty", "Updating analysis", "Waiting for plot renderer")
        try:
            self._last_view = self._render_locked(*args)
            return self._last_view
        finally:
            MATPLOTLIB_LOCK.release()

    def _retry_render(self) -> None:
        self._render_after_id = None
        if not self._closed:
            self.render(*self._last_render_args)

    def _render_locked(
        self,
        result: AnalysisResult | None,
        draft: AnalysisPlanDraft,
        selected_candidate_ids: Collection[str],
        merged_candidate_groups: Sequence[Sequence[str]],
        active_region_id: str | None = None,
        generation: int = 0,
    ) -> AnalysisView:
        """Render the latest complete published state on the Tk main thread."""
        if self._closed:
            raise RuntimeError("The analysis visualization is closed.")
        self._last_render_args = (
            result,
            draft,
            selected_candidate_ids,
            merged_candidate_groups,
            active_region_id,
            generation,
        )
        self.figure.clear()
        if hasattr(self, "independent_controls"):
            self.independent_controls.grid_remove()
        committed_candidate_ids = {
            candidate_id
            for region in draft.selected_regions
            for candidate_id in region.candidate_ids
        }
        included_candidate_ids = frozenset(
            {*selected_candidate_ids, *committed_candidate_ids}
        )
        presentation = (
            build_global_presentation_payload(
                result if result.plan is not None else replace(result, draft=draft),
                generation=generation,
            )
            if result is not None
            and not result.voltage_independent_results
            and (result.plan is not None or draft.lifecycle in {"assessed", "awaiting_decisions"})
            else None
        )
        match result:
            case None:
                view = render_empty(self.figure)
            case AnalysisResult() if result.voltage_independent_results:
                selection = self._independent_selection(result)
                view = render_voltage_independent(self.figure, replace(result, draft=draft), *selection)
            case AnalysisResult(plan=plan) if plan is not None:
                view = render_final(self.figure, result, presentation)
            case AnalysisResult() if draft.lifecycle in {
                "assessed",
                "awaiting_decisions",
            }:
                if presentation is None:
                    raise RuntimeError("Assessment rendering requires a presentation payload.")
                view = render_assessment(
                    self.figure, presentation, active_region_id
                )
            case AnalysisResult():
                view = render_spectra(
                    self.figure,
                    result,
                    draft,
                    included_candidate_ids,
                    merged_candidate_groups,
                    self._evidence_basis(),
                )
        self.title_var.set(view.title)
        self.summary_var.set(view.summary)
        self._show_evidence_controls(view)
        self.canvas.draw_idle()
        return view

    def set_evidence_basis(self, basis: EvidenceBasis) -> None:
        """Switch the discovery trace source without rerunning candidate discovery."""
        if basis not in {"working", "raw"}:
            raise ValueError(f"Unknown evidence basis: {basis!r}")
        self._selected_evidence_basis = basis
        if hasattr(self, "evidence_basis_var"):
            self.evidence_basis_var.set(basis)
        self._on_evidence_basis_changed()

    def _evidence_basis(self) -> EvidenceBasis:
        if not hasattr(self, "evidence_basis_var"):
            return getattr(self, "_selected_evidence_basis", "working")
        return "raw" if self.evidence_basis_var.get() == "raw" else "working"

    def _on_evidence_basis_changed(self) -> None:
        args = getattr(self, "_last_render_args", None)
        if args is not None:
            self.render(*args)

    def _show_evidence_controls(self, view: AnalysisView) -> None:
        controls = getattr(self, "evidence_controls", None)
        if controls is None:
            return
        if view.evidence_basis is None:
            controls.grid_remove()
        else:
            controls.grid()

    def _on_resize(self, event: tk.Event[tk.Misc]) -> None:
        label = getattr(self, "summary_label", None)
        if label is not None:
            label.configure(wraplength=max(event.width - 32, 200))

    def _on_canvas_resize(self, event: tk.Event[tk.Misc]) -> None:
        if self._closed:
            return
        self.canvas.resize(event)

    def clear(self, draft: AnalysisPlanDraft) -> AnalysisView:
        return self.render(None, draft, frozenset(), ())

    def close(self) -> None:
        """Release the embedded Tk widget and Matplotlib contents once."""
        if self._closed:
            return
        self._closed = True
        if hasattr(self, "gallery_notebook"):
            self._discard_gallery()
        after_id = getattr(self, "_render_after_id", None)
        if after_id is not None:
            self.frame.after_cancel(after_id)
        if isinstance(self.canvas, _SerializedTkCanvas):
            self.canvas.cancel_pending()
        if MATPLOTLIB_LOCK.acquire(blocking=False):
            try:
                self.figure.clear()
            finally:
                MATPLOTLIB_LOCK.release()
        try:
            self.canvas.get_tk_widget().destroy()
        except tk.TclError:
            return
