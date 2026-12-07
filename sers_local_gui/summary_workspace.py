"""Native Tk workspace for descriptive SPOT summaries and padded fit review.

Summary selections and display processing stay separate from the staged fitting
inputs.  A generated summary is owned by one workflow generation and cannot be
exported after any source or analysis-context change.
"""
from __future__ import annotations

from pathlib import Path
import tkinter as tk
from tkinter import filedialog, ttk
from typing import TYPE_CHECKING

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from sers_core.config import build_analysis_plan_draft
from sers_core.folder_defaults import default_data_root
from sers_core.fit_window_review import FitWindowAudit, padded_peak_region
from sers_core.spot_combination import spot_record_id
from sers_core.spot_summary import (
    SpotSummary, build_spot_mean_figure, export_spot_summary,
    summarize_spots, summary_cohort_id,
)
from sers_core.types import SpectralRecord

if TYPE_CHECKING:
    from .app import SersGuiApp
    from .spot_review import SpotReview


def apply_padded_selection(app: SersGuiApp, padding_cm1: float = 200.0) -> FitWindowAudit:
    """Replace the current selection with one auditable padded native region."""
    if app._is_busy():
        raise ValueError("Finish or cancel the active analysis first.")
    workflow = app.state.workflow
    if workflow.spot_combination is not None:
        raise ValueError(
            "Clear the raw SPOT combination before fitting native spectra."
        )
    draft = workflow.draft
    if (
        draft.lifecycle not in {"discovered", "regions_selected"}
        or draft.candidates is None
    ):
        raise ValueError(
            "Discover candidates and select peaks before preparing a padded region."
        )

    selected_ids = set(workflow.selected_candidate_ids)
    selected_ids.update(
        candidate_id
        for group in workflow.merged_candidate_groups
        for candidate_id in group
    )
    if not selected_ids:
        selected_ids.update(
            candidate_id
            for region in draft.selected_regions
            for candidate_id in region.candidate_ids
        )
    if not selected_ids:
        raise ValueError("Select at least one discovered peak to pad.")

    region, audit = padded_peak_region(
        draft.candidates,
        tuple(selected_ids),
        padding_cm1=padding_cm1,
    )
    provenance = dict(draft.preprocessing_provenance)
    provenance["fit_window_review"] = dict(audit)
    replacement = build_analysis_plan_draft(
        lifecycle="regions_selected",
        acquisition_profile=draft.acquisition_profile,
        candidates=draft.candidates,
        suggested_regions=draft.suggested_regions,
        selected_regions=(region,),
        preprocessing_provenance=provenance,
    )

    app._close_spot_reviews()
    workflow.draft = replacement
    workflow.last_valid_draft = replacement
    workflow.resolved_plan = None
    workflow.resolved_generation = None
    workflow.resolved_draft_sha256 = None
    workflow.last_result = None
    workflow.generation += 1
    workflow.manual_bounds_var.set("")
    workflow.manual_bounds_generation = workflow.generation
    workflow.selected_candidate_ids.clear()
    workflow.merged_candidate_groups.clear()
    workflow.decision_regions_var.set(())
    workflow.decision_region_var.set("")
    workflow.decision_choices_var.set(())
    workflow.decision_choice_var.set("")
    workflow.draft_status_var.set("Draft: padded region selected; assess models next")
    app.controller._clear_app_outputs()
    app.controller.sync_decision_controls()
    app._refresh_workflow_controls()
    app._update_buttons()
    return audit


class SpotSummaryWindow:
    """One generation-owned Tk surface for descriptive SPOT summaries."""

    def __init__(
        self, app: SersGuiApp, owners: list[SpotReview | SpotSummaryWindow] | None = None,
    ) -> None:
        if app._is_busy() or not app.state.workflow.spot_records:
            raise ValueError(
                "Load spots first, then open the summary workspace while analysis is idle."
            )
        self.app = app
        self.owners = owners
        self.generation = app.state.workflow.generation
        self.records = tuple(app.state.workflow.spot_records)
        self.summary: SpotSummary | None = None
        self.figure: Figure | None = None
        self.canvas: FigureCanvasTkAgg | None = None
        self.window: tk.Toplevel | None = tk.Toplevel(app.root)
        self.window.title("SPOT mean and between-SPOT SD | descriptive only")
        self.window.geometry("1100x780")
        self.window.minsize(720, 520)
        self.window.columnconfigure(1, weight=1)
        self.window.rowconfigure(0, weight=1)

        controls = ttk.Frame(self.window, padding=10)
        controls.grid(row=0, column=0, sticky="ns")
        self.output = ttk.Frame(self.window, padding=10)
        self.output.grid(row=0, column=1, sticky="nsew")
        self.output.columnconfigure(0, weight=1)
        self.output.rowconfigure(0, weight=1)

        cohorts = sorted({summary_cohort_id(record) for record in self.records})
        self.cohort = tk.StringVar(
            self.window,
            cohorts[0] if len(cohorts) == 1 else "",
        )
        ttk.Label(controls, text="Acquisition cohort").pack(anchor="w")
        self.cohort_combo = ttk.Combobox(
            controls,
            textvariable=self.cohort,
            values=cohorts,
            width=38,
            state="readonly",
        )
        self.cohort_combo.pack(fill="x")
        self.cohort_combo.bind("<<ComboboxSelected>>", self.populate)

        ttk.Label(
            controls,
            text="SPOTs in mean (all checked by default)",
        ).pack(anchor="w", pady=(8, 0))
        chooser = ttk.Frame(controls)
        chooser.pack(fill="both", expand=True)
        viewport = tk.Canvas(
            chooser,
            width=290,
            height=190,
            highlightthickness=0,
        )
        scrollbar = ttk.Scrollbar(
            chooser,
            orient="vertical",
            command=viewport.yview,
        )
        viewport.configure(yscrollcommand=scrollbar.set)
        viewport.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        self.checks = ttk.Frame(viewport)
        viewport.create_window((0, 0), window=self.checks, anchor="nw")
        self.checks.bind(
            "<Configure>",
            lambda _event: viewport.configure(scrollregion=viewport.bbox("all")),
        )

        self.mode = tk.StringVar(self.window, "raw")
        ttk.Label(controls, text="Display processing").pack(
            anchor="w", pady=(8, 0)
        )
        for label, value in (
            ("Raw intensity", "raw"),
            ("Baseline-correct each spectrum, then mean", "baseline"),
            ("Endpoint-matched intensity (display only)", "endpoint"),
        ):
            ttk.Radiobutton(
                controls,
                text=label,
                variable=self.mode,
                value=value,
                command=self.invalidate_result,
            ).pack(anchor="w")

        self.low_target = tk.StringVar(self.window, "300")
        self.high_target = tk.StringVar(self.window, "150")
        self.edge = tk.StringVar(self.window, "5")
        for label, variable in (
            ("Low-wavenumber endpoint target", self.low_target),
            ("High-wavenumber endpoint target", self.high_target),
            ("Endpoint window (cm⁻¹; 0 = one point)", self.edge),
        ):
            ttk.Label(controls, text=label).pack(anchor="w")
            ttk.Entry(controls, textvariable=variable).pack(fill="x")
            variable.trace_add("write", self.invalidate_result)

        self.draw_button = ttk.Button(
            controls,
            text="Build selected-SPOT mean",
            command=self.draw,
        )
        self.draw_button.pack(fill="x", pady=(8, 2))
        self.all_button = ttk.Button(
            controls,
            text="Select all and build mean",
            command=self.draw_all,
        )
        self.all_button.pack(fill="x", pady=2)
        self.save_button = ttk.Button(
            controls,
            text="Export PNG / PDF / SVG / CSV / JSON...",
            command=self.save,
        )
        self.save_button.pack(fill="x", pady=2)
        ttk.Label(
            controls,
            wraplength=290,
            justify="left",
            text=(
                "The band is between-SPOT SD, not SEM or a 95% CI.\n"
                "Replicates are averaged within each SPOT first; SPOTs then have equal weight.\n"
                "Checkboxes and display processing never alter fit inputs.\n"
                "Raman-shift values are not recalibrated. Check acquisition comparability "
                "and endpoint windows."
            ),
        ).pack(anchor="w", pady=8)

        self.status = tk.StringVar(
            self.window,
            "Choose one cohort; all of its SPOTs are selected by default.",
        )
        ttk.Label(
            self.window,
            textvariable=self.status,
            wraplength=1000,
            justify="left",
        ).grid(
            row=1,
            column=0,
            columnspan=2,
            sticky="ew",
            padx=10,
            pady=(0, 8),
        )
        self.selections: dict[str, tk.BooleanVar] = {}
        self.members: tuple[SpectralRecord, ...] = ()
        self.populate()
        self.window.protocol("WM_DELETE_WINDOW", self.close)

    def _guard(self) -> None:
        if self.app._is_busy():
            self.invalidate_result()
            raise ValueError("Finish or cancel the active analysis first.")
        if self.app.state.workflow.generation != self.generation:
            self.invalidate_result()
            raise ValueError(
                "Analysis/source context changed. Close this window and reopen it."
            )

    def clear_plot(self) -> None:
        canvas = self.canvas
        figure = self.figure
        self.summary = None
        self.canvas = None
        self.figure = None
        if canvas is not None:
            canvas.get_tk_widget().destroy()
        if figure is not None:
            figure.clear()

    def invalidate_result(self, *_args: str) -> None:
        """Immediately remove a plot/export whenever any summary input changes."""
        self.clear_plot()
        self.status.set("Generate a new summary before export.")

    def populate(self, _event: tk.Event | None = None) -> None:
        self.invalidate_result()
        for widget in self.checks.winfo_children():
            widget.destroy()
        cohort = self.cohort.get()
        self.members = tuple(
            record
            for record in self.records
            if cohort and summary_cohort_id(record) == cohort
        )
        self.selections = {}
        for key in sorted({spot_record_id(record) for record in self.members}):
            variable = tk.BooleanVar(self.window, True)
            self.selections[key] = variable
            ttk.Checkbutton(
                self.checks,
                text=key.rsplit("::", 1)[-1],
                variable=variable,
                command=self.invalidate_result,
            ).pack(anchor="w")
        if not cohort:
            self.status.set("Choose one acquisition cohort; unrelated cohorts are not pooled.")

    def build_summary(self) -> SpotSummary:
        self._guard()
        mode = self.mode.get()
        baseline = (
            self.app.state.workflow.draft.acquisition_profile.discovery.baseline
            if mode == "baseline"
            else None
        )
        targets = (
            (float(self.low_target.get()), float(self.high_target.get()))
            if mode == "endpoint"
            else None
        )
        return summarize_spots(
            self.members,
            tuple(key for key, variable in self.selections.items() if variable.get()),
            baseline=baseline,
            endpoint_targets=targets,
            endpoint_window_cm1=float(self.edge.get()),
        )

    def draw_all(self) -> None:
        for variable in self.selections.values():
            variable.set(True)
        self.draw()

    def draw(self) -> None:
        self.clear_plot()
        try:
            summary = self.build_summary()
            figure = build_spot_mean_figure(summary)
            self._guard()
            canvas = FigureCanvasTkAgg(figure, master=self.output)
            canvas.get_tk_widget().grid(row=0, column=0, sticky="nsew")
            canvas.draw()
            self.summary = summary
            self.figure = figure
            self.canvas = canvas
            missing = summary.provenance.get("unverified_metadata", ())
            self.status.set(
                "Unverified acquisition metadata: "
                + (", ".join(missing) if missing else "none")
            )
        except (ValueError, RuntimeError, OSError, ImportError) as exc:
            self.clear_plot()
            self.status.set(str(exc))

    def export_to(self, destination: str | Path) -> Path:
        self._guard()
        if self.summary is None:
            raise ValueError("Generate a valid summary before export.")
        return export_spot_summary(self.summary, destination)

    def save(self) -> None:
        try:
            self._guard()
            if self.summary is None:
                raise ValueError("Generate a valid summary before export.")
            destination = filedialog.asksaveasfilename(
                parent=self.window,
                title="Choose a new SPOT-summary output folder",
                initialdir=str(default_data_root()),
                initialfile="spot-mean-review",
            )
            if not destination:
                return
            saved = self.export_to(destination)
            self.status.set(f"Exported PNG/PDF/SVG/CSV/JSON: {saved}")
        except (ValueError, RuntimeError, OSError, ImportError) as exc:
            self.status.set(str(exc))

    def close(self) -> None:
        if self.window is None:
            return
        self.clear_plot()
        window = self.window
        self.window = None
        window.destroy()
        if self.owners is not None and self in self.owners:
            self.owners.remove(self)


def install_summary_controls(app: SersGuiApp) -> tuple[tk.Misc, ...]:
    """Add summary and padded-window actions to the existing raw-SPOT card."""
    parent = app.options.spot_listbox.master
    summary_button = ttk.Button(
        parent,
        text="Open descriptive SPOT summary...",
        command=app.open_spot_summary,
    )
    summary_button.grid(row=12, column=0, sticky="ew", pady=(6, 2))

    padded = ttk.Frame(parent)
    padded.grid(row=13, column=0, sticky="ew", pady=(2, 0))
    padded.columnconfigure(1, weight=1)
    ttk.Label(padded, text="Fit padding (cm⁻¹)").grid(row=0, column=0, sticky="w")
    app.fit_padding_var = tk.StringVar(parent, "200")
    padding_entry = ttk.Entry(
        padded,
        width=8,
        textvariable=app.fit_padding_var,
        justify="right",
    )
    padding_entry.grid(row=0, column=1, sticky="e", padx=(6, 0))
    padded_button = ttk.Button(
        parent,
        text="Prepare selected peaks + padding",
        command=app.prepare_padded_selection,
    )
    padded_button.grid(row=14, column=0, sticky="ew", pady=2)
    ttk.Label(
        parent,
        text="Padded selection resets assessment; compare window/baseline sensitivity.",
        wraplength=320,
    ).grid(row=15, column=0, sticky="ew", pady=(0, 4))
    return summary_button, padding_entry, padded_button
