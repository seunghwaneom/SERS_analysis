"""Warm-paper Tk widgets for publication result review."""

from __future__ import annotations

from io import BytesIO
import tkinter as tk
from tkinter import ttk
from typing import Protocol

from PIL import Image, ImageTk

from sers_core.nir_publication_result import (
    PublicationQuantificationResult,
    PublicationRecordFailure,
)

from .frames import COLORS
from .publication_review_evidence import PublicationEvidencePane
from .publication_review_model import FIGURE_GROUPS, PublicationReviewEntry, review_entries


class PublicationReviewActions(Protocol):
    def selection_changed(self) -> None: ...

    def choose_export(self) -> None: ...

    def choose_batch_export(self) -> None: ...

    def cancel(self) -> None: ...

    def close(self) -> None: ...


class PublicationReviewView:
    """Compose the review window without owning background operations."""

    def __init__(
        self,
        root: tk.Misc,
        result: PublicationQuantificationResult,
        actions: PublicationReviewActions,
        *,
        complete_batch_available: bool = False,
    ) -> None:
        self.window = tk.Toplevel(root)
        self.window.title("Publication review / export")
        self.window.geometry("1180x820")
        self.window.minsize(1040, 700)
        self.window.configure(background=COLORS["canvas"])
        self.window.columnconfigure(0, weight=1)
        self.window.rowconfigure(1, weight=1)
        self.status_var = tk.StringVar(self.window, "Select retained evidence to render.")
        self.fit_previews_var = tk.BooleanVar(self.window, True)
        self.photos: dict[str, ImageTk.PhotoImage] = {}
        self.preview_sources: dict[str, Image.Image] = {}
        self._complete_batch_available = complete_batch_available
        self._build_header(result.diagnostic_sha256)
        self._build_workspace(review_entries(result), actions)
        self._build_footer(actions)
        self.window.protocol("WM_DELETE_WINDOW", actions.close)

    def _build_header(self, diagnostic_sha256: str) -> None:
        header = tk.Frame(self.window, background=COLORS["header"], height=64)
        header.grid(row=0, column=0, sticky="ew")
        header.grid_propagate(False)
        header.columnconfigure(0, weight=1)
        tk.Label(
            header, text="Publication review", background=COLORS["header"],
            foreground=COLORS["white"], font=("Georgia", 16, "bold"), anchor="w",
        ).grid(row=0, column=0, sticky="ew", padx=16, pady=(9, 0))
        tk.Label(
            header, text=f"DIAGNOSTIC {diagnostic_sha256[:12]}",
            background=COLORS["header"], foreground=COLORS["header_accent"],
            font=("Cascadia Mono", 8, "bold"), anchor="w",
        ).grid(row=1, column=0, sticky="ew", padx=16, pady=(0, 8))

    def _build_workspace(
        self,
        entries: tuple[PublicationReviewEntry, ...],
        actions: PublicationReviewActions,
    ) -> None:
        workspace = ttk.Frame(self.window, padding=12, style="Canvas.TFrame")
        workspace.grid(row=1, column=0, sticky="nsew")
        workspace.columnconfigure(0, weight=1)
        workspace.rowconfigure(0, weight=1)
        self.splitter = tk.PanedWindow(
            workspace, orient="horizontal", background=COLORS["canvas"],
            borderwidth=0, sashwidth=8, sashrelief="flat", opaqueresize=True,
        )
        self.splitter.grid(row=0, column=0, sticky="nsew")
        self.evidence = PublicationEvidencePane(
            self.splitter, entries, actions.selection_changed,
        )
        self.tree = self.evidence.tree

        gallery = ttk.LabelFrame(
            self.splitter, text="  EXACT FIGURE GROUPS  ", style="Card.TLabelframe",
        )
        gallery.columnconfigure(0, weight=1)
        gallery.rowconfigure(1, weight=1)
        self.splitter.add(self.evidence, minsize=280, width=320, stretch="never")
        self.splitter.add(gallery, minsize=480, stretch="always")
        self.fit_toggle = ttk.Checkbutton(
            gallery, text="Fit preview width", variable=self.fit_previews_var,
            command=self._refresh_previews,
        )
        self.fit_toggle.grid(row=0, column=0, sticky="w", padx=8, pady=(4, 4))
        self.notebook = ttk.Notebook(gallery, style="Evidence.TNotebook")
        self.notebook.grid(row=1, column=0, sticky="nsew")
        self.canvases: dict[str, tk.Canvas] = {}
        for group_id, label in FIGURE_GROUPS:
            page = ttk.Frame(self.notebook, style="Card.TFrame")
            page.columnconfigure(0, weight=1)
            page.rowconfigure(0, weight=1)
            canvas = tk.Canvas(
                page, background=COLORS["surface"], highlightthickness=0,
                xscrollincrement=16, yscrollincrement=16,
            )
            canvas.grid(row=0, column=0, sticky="nsew")
            y_scroll = ttk.Scrollbar(page, command=canvas.yview)
            y_scroll.grid(row=0, column=1, sticky="ns")
            x_scroll = ttk.Scrollbar(page, orient="horizontal", command=canvas.xview)
            x_scroll.grid(row=1, column=0, sticky="ew")
            canvas.configure(yscrollcommand=y_scroll.set, xscrollcommand=x_scroll.set)
            canvas.bind(
                "<Configure>",
                lambda event, current_group=group_id: self._render_preview(
                    current_group, event.width,
                ),
                add="+",
            )
            self.notebook.add(page, text=label)
            self.canvases[group_id] = canvas

    def _build_footer(self, actions: PublicationReviewActions) -> None:
        footer = tk.Frame(self.window, background=COLORS["header"])
        footer.grid(row=2, column=0, sticky="ew")
        footer.columnconfigure(0, weight=1)
        tk.Label(
            footer, textvariable=self.status_var, background=COLORS["header"],
            foreground=COLORS["header_muted"], font=("Bahnschrift", 9), anchor="w",
        ).grid(row=0, column=0, sticky="ew", padx=12, pady=8)
        self.cancel_button = ttk.Button(
            footer, text="Cancel", style="Danger.TButton", command=actions.cancel,
            state="disabled",
        )
        self.cancel_button.grid(row=0, column=1, padx=4, pady=5)
        self.export_button = ttk.Button(
            footer, text="Export selected scope...", style="Quiet.TButton",
            command=actions.choose_export, state="disabled",
        )
        self.export_button.grid(row=0, column=2, padx=4, pady=5)
        self.batch_export_button = ttk.Button(
            footer, text="Export complete batch...", style="Primary.TButton",
            command=actions.choose_batch_export,
            state="normal" if self._complete_batch_available else "disabled",
        )
        self.batch_export_button.grid(row=0, column=3, padx=(4, 12), pady=5)

    def select_entry(self, entry_id: str) -> None:
        self.tree.selection_set(entry_id)
        self.tree.focus(entry_id)
        self.tree.see(entry_id)

    def set_busy(
        self,
        busy: bool,
        *,
        has_assets: bool,
        cancellable: bool = False,
    ) -> None:
        self.tree.configure(selectmode="none" if busy else "browse")
        self.cancel_button.configure(state="normal" if cancellable else "disabled")
        self.export_button.configure(
            state="disabled" if busy or not has_assets else "normal"
        )
        self.batch_export_button.configure(
            state=(
                "normal"
                if self._complete_batch_available and not busy
                else "disabled"
            )
        )

    def clear_previews(self) -> None:
        self.photos = {}
        for source in self.preview_sources.values():
            source.close()
        self.preview_sources = {}
        for canvas in self.canvases.values():
            canvas.delete("all")
            canvas.configure(scrollregion=())

    def _refresh_previews(self) -> None:
        for group_id, canvas in self.canvases.items():
            self._render_preview(group_id, canvas.winfo_width())

    def _render_preview(self, group_id: str, canvas_width: int) -> None:
        source = self.preview_sources.get(group_id)
        if source is None or canvas_width < 32:
            return
        canvas = self.canvases[group_id]
        available_width = canvas_width - 16
        if self.fit_previews_var.get() and source.width > available_width:
            height = max(1, round(source.height * available_width / source.width))
            with source.resize(
                (available_width, height), Image.Resampling.LANCZOS,
            ) as rendered:
                photo = ImageTk.PhotoImage(rendered, master=canvas)
        else:
            photo = ImageTk.PhotoImage(source, master=canvas)
        self.photos[group_id] = photo
        canvas.delete("preview")
        canvas.create_image(
            max(8, (canvas_width - photo.width()) // 2), 8,
            anchor="nw", image=photo, tags=("preview",),
        )
        canvas.configure(scrollregion=(
            0, 0, max(canvas_width, photo.width() + 16), photo.height() + 16,
        ))
        canvas.xview_moveto(0)

    def show_failure(self, failure: PublicationRecordFailure) -> None:
        self.clear_previews()
        group_id, _label = FIGURE_GROUPS[0]
        canvas = self.canvases[group_id]
        canvas.create_text(
            24,
            24,
            anchor="nw",
            text=(
                f"Source failure\n\nRecord: {failure.record_id}\n"
                f"Archive path: {failure.archive_relative_path}\n"
                f"Diagnostic state: {failure.diagnostic_state}\n"
                f"Reasons: {', '.join(failure.reasons)}"
            ),
            fill=COLORS["danger"],
            font=("Cascadia Mono", 9),
        )
        self.notebook.select(0)

    def show_previews(self, previews: tuple[tuple[str, bytes], ...]) -> None:
        self.clear_previews()
        available = dict(previews)
        for group_id, label in FIGURE_GROUPS:
            canvas = self.canvases[group_id]
            payload = available.get(group_id)
            if payload is None:
                canvas.create_text(
                    24, 24, anchor="nw", text=f"{label} unavailable for this scope",
                    fill=COLORS["muted"], font=("Bahnschrift", 10),
                )
                continue
            with Image.open(BytesIO(payload)) as source:
                self.preview_sources[group_id] = source.copy()
            self._render_preview(group_id, canvas.winfo_width())
