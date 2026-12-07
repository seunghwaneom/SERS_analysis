"""Tk review and exact-export controller for publication quantification results."""

from __future__ import annotations

from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox
from typing import Callable, assert_never

from sers_core.folder_defaults import default_data_root

from sers_core.general_sers_export import complete_publication_coverage
from sers_core.general_sers_publication_types import (
    GeneralSersPublicationEvidence,
    PublicationBatchExportRequest,
    PublicationBatchExportResult,
)
from sers_core.nir_publication_plot_types import PublicationFigureAsset
from sers_core.nir_publication_result import (
    PublicationQuantificationResult,
    PublicationRecordFailure,
)

from .publication_review_model import (
    PublicationReviewScope,
    release_assets,
    review_entries,
)
from .publication_review_widgets import PublicationReviewView
from .publication_review_worker import (
    PublicationBatchExportReady,
    PublicationExportReady,
    PublicationRenderReady,
    PublicationReviewFailure,
    PublicationReviewWorker,
)


class PublicationReviewWindow:
    """Own a scoped figure gallery and its exact export lifecycle."""

    def __init__(
        self,
        root: tk.Misc,
        result: PublicationQuantificationResult,
        *,
        evidence: GeneralSersPublicationEvidence | None = None,
        on_close: Callable[[], None] | None = None,
    ) -> None:
        self.result = result
        self.evidence = evidence
        self._on_close = on_close
        self._closed = False
        self._after_id: str | None = None
        self._generation = 0
        self._scope: PublicationReviewScope | None = None
        self._selected_failure: PublicationRecordFailure | None = None
        self._assets: tuple[PublicationFigureAsset, ...] = ()
        self._export_manifest: Path | None = None
        self._batch_export_result: PublicationBatchExportResult | None = None
        self._worker = PublicationReviewWorker()
        self._entries = review_entries(result)
        self._scope_by_entry = {
            entry.entry_id: entry.scope
            for entry in self._entries
            if entry.scope is not None
        }
        self._failure_by_entry = {
            entry.entry_id: entry.failure
            for entry in self._entries
            if entry.failure is not None
        }
        self.view = PublicationReviewView(
            root,
            result,
            self,
            complete_batch_available=evidence is not None,
        )
        self.window = self.view.window
        self.tree = self.view.tree
        self.notebook = self.view.notebook
        self.status_var = self.view.status_var
        if self._entries:
            initial = next(
                (entry for entry in self._entries if entry.kind == "record"),
                self._entries[0],
            )
            self.view.select_entry(initial.entry_id)
            self.selection_changed()

    @property
    def is_open(self) -> bool:
        return not self._closed

    @property
    def assets(self) -> tuple[PublicationFigureAsset, ...]:
        return self._assets

    @property
    def selected_failure(self) -> PublicationRecordFailure | None:
        return self._selected_failure

    @property
    def export_manifest(self) -> Path | None:
        return self._export_manifest

    @property
    def batch_export_result(self) -> PublicationBatchExportResult | None:
        return self._batch_export_result

    def selection_changed(self) -> None:
        self.view.evidence.show_selection()
        selection = self.tree.selection()
        entry_id = selection[0] if selection else None
        failure = self._failure_by_entry.get(entry_id) if entry_id is not None else None
        if failure is not None:
            if self._worker.busy:
                return
            previous, self._assets = self._assets, ()
            self._scope = None
            self._selected_failure = failure
            self.view.show_failure(failure)
            release_assets(previous)
            self.view.set_busy(False, has_assets=False)
            return
        scope = self._scope_by_entry.get(entry_id) if entry_id is not None else None
        if scope is None or scope == self._scope or self._worker.busy:
            return
        self._scope = scope
        self._selected_failure = None
        self._generation = self._worker.request_render(self.result, scope)
        self.status_var.set("Rendering selected compatible scope...")
        self.view.set_busy(True, has_assets=bool(self._assets), cancellable=True)
        self._schedule_poll()

    def _schedule_poll(self) -> None:
        if self._after_id is None and not self._closed:
            self._after_id = self.window.after(25, self._drain)

    def _drain(self) -> None:
        self._after_id = None
        if self._closed:
            return
        for event in self._worker.poll():
            if event.generation != self._generation:
                match event:
                    case PublicationRenderReady(assets=assets):
                        release_assets(assets)
                    case (
                        PublicationExportReady()
                        | PublicationBatchExportReady()
                        | PublicationReviewFailure()
                    ):
                        pass
                    case unreachable:
                        assert_never(unreachable)
                continue
            match event:
                case PublicationRenderReady(assets=assets, png_by_group=previews):
                    previous = self._assets
                    self._assets = assets
                    self.view.show_previews(previews)
                    release_assets(previous)
                    self.status_var.set(f"Ready - {len(assets)} exact figure groups")
                case PublicationExportReady(manifest_path=manifest):
                    self._export_manifest = manifest
                    self.status_var.set(f"Selected-scope export complete: {manifest}")
                case PublicationBatchExportReady(result=result):
                    self._batch_export_result = result
                    self._export_manifest = result.manifest_path
                    self.status_var.set(
                        "Complete batch exported: "
                        f"{result.exported_scope_count} scopes; "
                        f"{result.supported_group_count} supported and "
                        f"{result.unsupported_group_count} unsupported groups"
                    )
                case PublicationReviewFailure(operation=operation, detail=detail):
                    operation_label = operation.replace("_", " ")
                    self.status_var.set(
                        f"{operation_label.capitalize()} failed: {detail}"
                    )
                    messagebox.showerror(
                        f"Publication {operation_label} failed",
                        detail,
                        parent=self.window,
                    )
                case unreachable:
                    assert_never(unreachable)
        if self._worker.busy:
            self._schedule_poll()
        else:
            self.view.set_busy(False, has_assets=bool(self._assets))

    def choose_export(self) -> None:
        scope = self._scope
        if scope is None:
            return
        destination = filedialog.asksaveasfilename(
            parent=self.window,
            title="Choose a new publication export folder",
            initialdir=str(default_data_root()),
            initialfile=f"publication-{scope.cohort_id}-{scope.region_id}",
        )
        if destination:
            self.export_to(Path(destination))

    def export_to(self, destination: Path) -> None:
        if not self._assets or self._worker.busy:
            return
        self._export_manifest = None
        self._generation = self._worker.request_export(self._assets, destination)
        self.status_var.set("Exporting exact PDF / SVG / PNG / CSV assets...")
        self.view.set_busy(True, has_assets=True, cancellable=False)
        self._schedule_poll()

    def choose_batch_export(self) -> None:
        if self.evidence is None:
            return
        destination = filedialog.asksaveasfilename(
            parent=self.window,
            title="Choose a new complete publication batch folder",
            initialdir=str(default_data_root()),
            initialfile="general-sers-publication-batch",
        )
        if destination:
            self.batch_export_to(Path(destination))

    def batch_export_to(self, destination: Path) -> None:
        if self.evidence is None or self._worker.busy:
            return
        self._export_manifest = None
        self._batch_export_result = None
        request = PublicationBatchExportRequest(
            evidence=self.evidence,
            coverage=complete_publication_coverage(self.evidence.quantification),
            output_dir=destination,
        )
        self._generation = self._worker.request_batch_export(request)
        self.status_var.set(
            "Exporting complete verified publication batch; this cannot be cancelled..."
        )
        self.view.set_busy(
            True,
            has_assets=bool(self._assets),
            cancellable=False,
        )
        self._schedule_poll()

    def cancel(self) -> None:
        if not self._worker.cancellable:
            return
        self._worker.cancel()
        self.status_var.set("Cancelling; late worker output will be discarded.")
        self.view.set_busy(True, has_assets=bool(self._assets), cancellable=False)
        self._schedule_poll()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._after_id is not None:
            self.window.after_cancel(self._after_id)
            self._after_id = None
        assets, self._assets = self._assets, ()
        self._worker.close(assets)
        self.view.clear_previews()
        self.window.destroy()
        if self._on_close is not None:
            self._on_close()
