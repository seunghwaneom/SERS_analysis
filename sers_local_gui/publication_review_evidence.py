"""Compact evidence navigation with complete selected-item details."""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk
from typing import Callable

from sers_core.nir_publication_result import PublicationQuantificationResult

from .frames import COLORS
from .publication_review_model import PublicationReviewEntry


class PublicationEvidencePane(ttk.LabelFrame):
    """Own the mutable selection list and its read-only detail presentation."""

    def __init__(
        self,
        parent: tk.Misc,
        entries: tuple[PublicationReviewEntry, ...],
        on_select: Callable[[], None],
    ) -> None:
        super().__init__(
            parent, text="  RETAINED EVIDENCE  ", style="Card.TLabelframe",
        )
        self._entries = {entry.entry_id: entry for entry in entries}
        owner = getattr(on_select, "__self__", None)
        result = getattr(owner, "result", None)
        self._fit_provenance = self._fit_provenance_by_entry(result)
        self.columnconfigure(0, weight=1)
        self.rowconfigure(0, weight=1)
        self.tree = ttk.Treeview(
            self, columns=("kind", "status", "reasons"),
            displaycolumns=("status",), show="tree headings",
            selectmode="browse", height=22,
        )
        self.tree.heading("#0", text="Identity")
        self.tree.heading("status", text="Publication")
        self.tree.column("#0", width=176, minwidth=80, stretch=True)
        self.tree.column("status", width=96, minwidth=96, stretch=False)
        self.tree.tag_configure("supported", foreground=COLORS["accent_dark"])
        self.tree.tag_configure("withheld", foreground=COLORS["signal"])
        self.tree.tag_configure("failed", foreground=COLORS["danger"])
        for entry in entries:
            self.tree.insert(
                entry.parent_id, "end", iid=entry.entry_id, text=entry.label,
                values=(entry.kind, entry.status, ", ".join(entry.reasons)),
                tags=(entry.status,), open=True,
            )
        self.tree.grid(row=0, column=0, sticky="nsew")
        tree_scroll = ttk.Scrollbar(self, command=self.tree.yview)
        tree_scroll.grid(row=0, column=1, sticky="ns")
        self.tree.configure(yscrollcommand=tree_scroll.set)
        self.tree.bind("<<TreeviewSelect>>", lambda _event: on_select())
        self.details = tk.Text(
            self, height=6, width=1, wrap="word", state="disabled",
            background=COLORS["surface_alt"], foreground=COLORS["ink"],
            font=("Cascadia Mono", 9), relief="flat", borderwidth=0,
            padx=8, pady=8, cursor="arrow",
        )
        self.details.grid(row=1, column=0, sticky="ew", pady=(8, 0))
        detail_scroll = ttk.Scrollbar(self, command=self.details.yview)
        detail_scroll.grid(row=1, column=1, sticky="ns", pady=(8, 0))
        self.details.configure(yscrollcommand=detail_scroll.set)

    @staticmethod
    def _fit_provenance_by_entry(
        result: object,
    ) -> dict[str, tuple[str, ...]]:
        """Project actual fit scope for variant rows without changing result schemas."""
        if not isinstance(result, PublicationQuantificationResult):
            return {}
        provenance: dict[str, tuple[str, ...]] = {}
        for record_index, record in enumerate(result.records):
            for variant_index, variant in enumerate(record.variants):
                fit = variant.fit
                if fit is None:
                    continue
                lines = [f"Fit strategy: {fit.fit_strategy}"]
                if fit.fit_strategy == "global_voltage_set":
                    shared = dict(fit.global_shared_parameters)
                    shared_text = ", ".join(
                        f"{key}={value:g}" if isinstance(value, (int, float))
                        else f"{key}={value}"
                        for key, value in shared.items()
                    ) or "none recorded"
                    lines.extend((
                        f"Shared-shape fit: {fit.global_fit_id or 'identity unavailable'}",
                        f"Shared parameters: {shared_text}",
                        "Qualifier: Global shared FWHM is not a per-potential width estimate.",
                    ))
                else:
                    lines.append("Shape scope: fitted independently for this record.")
                provenance[f"variant:{record_index}:{variant_index}"] = tuple(lines)
        return provenance

    def show_selection(self) -> None:
        """Show original values and actual fit scope without truncation."""
        selected = self.tree.selection()
        text = ""
        if selected:
            entry_id = selected[0]
            entry = self._entries[entry_id]
            lines = (
                f"Identity: {entry.label}",
                f"Level: {entry.kind}",
                f"Publication: {entry.status}",
                f"Reasons: {', '.join(entry.reasons) or 'None'}",
                *self._fit_provenance.get(entry_id, ()),
            )
            text = "\n".join(lines)
        self.details.configure(state="normal")
        self.details.delete("1.0", "end")
        self.details.insert("1.0", text)
        self.details.configure(state="disabled")
