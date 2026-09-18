"""Task-local contracts and Tk result view for observed potential response.

This module deliberately contains no fitting code.  Workers receive immutable
review/run snapshots from :mod:`sers_core`; the owning Tk thread alone renders
figures and attaches results or export paths.
"""

from __future__ import annotations

from concurrent.futures import CancelledError
from dataclasses import dataclass
import copy
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


def _detach_record(record: Any) -> Any:
    """Copy a raw record and make numeric arrays immutable for worker use."""
    try:
        from sers_core.types import SpectralRecord
    except ImportError:
        SpectralRecord = None  # type: ignore[assignment,misc]
    if SpectralRecord is not None and isinstance(record, SpectralRecord):
        x = np.array(record.wavenumbers, dtype=float, copy=True)
        y = np.array(record.intensities, dtype=float, copy=True)
        x.setflags(write=False)
        y.setflags(write=False)
        return SpectralRecord(
            filepath=str(record.filepath),
            datetime=copy.deepcopy(record.datetime),
            voltage=float(record.voltage),
            suffix=int(record.suffix),
            spot_folder=str(record.spot_folder),
            spot_letter=copy.deepcopy(record.spot_letter),
            wavenumbers=x,
            intensities=y,
            metadata=copy.deepcopy(dict(record.metadata)),
        )
    detached = copy.deepcopy(record)
    for name in ("wavenumbers", "intensities"):
        value = getattr(detached, name, None)
        if value is not None:
            array = np.array(value, copy=True)
            array.setflags(write=False)
            try:
                setattr(detached, name, array)
            except (AttributeError, TypeError):
                pass
    metadata = getattr(detached, "metadata", None)
    if isinstance(metadata, Mapping):
        try:
            setattr(detached, "metadata", copy.deepcopy(dict(metadata)))
        except (AttributeError, TypeError):
            pass
    return detached


def _hash_file(path: str | Path) -> str:
    source = Path(path)
    try:
        data = source.read_bytes()
    except OSError as error:
        raise ValueError(
            f"Potential-response source is missing or unreadable: {source}"
        ) from error
    return hashlib.sha256(data).hexdigest()


def capture_raw_file_hashes(review: Mapping[str, Any]) -> tuple[tuple[str, str], ...]:
    """Capture reviewed raw and ancillary file bytes without reparsing spectra."""
    pairs: list[tuple[str, str]] = []
    source_review = review.get("source_review", {}) if isinstance(review, Mapping) else {}
    rows = source_review.get("records", ()) if isinstance(source_review, Mapping) else ()
    if not rows and isinstance(review, Mapping):
        rows = review.get("records", ())
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        source = str(row.get("source_id") or row.get("record_id") or "")
        if not source:
            continue
        digest = row.get("raw_file_sha256")
        if digest is None and Path(source).is_file():
            digest = _hash_file(source)
        if digest:
            pairs.append((source, str(digest)))
    ancillary = review.get("ancillary_bindings", ()) if isinstance(review, Mapping) else ()
    if isinstance(ancillary, (tuple, list)):
        for binding in ancillary:
            if not isinstance(binding, Mapping):
                continue
            source = str(binding.get("path") or "")
            digest = binding.get("sha256")
            if source and digest:
                pairs.append((source, str(digest)))
    return tuple(sorted(set(pairs)))


def verify_raw_file_hashes(raw_file_hashes: Sequence[tuple[str, str]]) -> None:
    """Reject missing or changed reviewed files using direct byte hashes only."""
    for source, expected in raw_file_hashes:
        path = Path(source)
        if not path.is_file():
            raise ValueError(
                f"Potential-response source is stale: reviewed file is missing: {path}"
            )
        actual = _hash_file(path)
        if actual != expected:
            raise ValueError(
                f"Potential-response source is stale: raw bytes changed for {path} "
                f"(reviewed {expected[:12]}, current {actual[:12]})."
            )


def _review_copy(review: Mapping[str, Any]) -> dict[str, Any]:
    return copy.deepcopy(dict(review))


@dataclass(frozen=True, slots=True)
class PotentialReviewOutcome:
    """Completed raw-source review and candidate discovery snapshot."""

    generation: int
    input_revision: int
    source_label: str
    records: tuple[Any, ...]
    review: Mapping[str, Any]
    discovery: Mapping[str, Any]
    raw_file_hashes: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True, slots=True)
class PotentialRunRequest:
    """Frozen request handed to the worker; no Tk object is retained."""

    generation: int
    input_revision: int
    source_label: str
    records: tuple[Any, ...]
    review: Mapping[str, Any]
    settings: Any
    raw_file_hashes: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "records", tuple(_detach_record(record) for record in self.records)
        )
        object.__setattr__(self, "review", _review_copy(self.review))
        hashes = self.raw_file_hashes or capture_raw_file_hashes(self.review)
        object.__setattr__(self, "raw_file_hashes", tuple(sorted(set(hashes))))

    @property
    def input_sha256(self) -> str | None:
        value = self.review.get("input_sha256") if isinstance(self.review, Mapping) else None
        return str(value) if value else None

    @property
    def settings_sha256(self) -> str | None:
        value = getattr(self.settings, "settings_hash", None)
        if value:
            return str(value)
        if isinstance(self.settings, Mapping):
            value = self.settings.get("settings_sha256")
            return str(value) if value else None
        return None


@dataclass(frozen=True, slots=True)
class PotentialRunOutcome:
    request: PotentialRunRequest
    result: Any
    payload: Mapping[str, Any]


@dataclass(frozen=True, slots=True)
class PotentialValidationOutcome:
    request: PotentialRunRequest
    result: Any
    payload: Mapping[str, Any]


@dataclass(frozen=True, slots=True)
class PotentialExportOutcome:
    input_revision: int
    input_sha256: str | None
    settings_sha256: str | None
    report_path: Path
    raw_file_hashes: tuple[tuple[str, str], ...] = ()


@dataclass(slots=True)
class PotentialResponseState:
    """Small non-Tk state seam used by the UI and behavioral tests."""

    input_revision: int = 0
    input_ready: bool = False
    running: bool = False
    operation: str = ""
    result: Any | None = None
    payload: Mapping[str, Any] | None = None
    report_path: Path | None = None
    result_input_sha256: str | None = None
    result_settings_sha256: str | None = None

    def invalidate(self) -> int:
        self.input_revision += 1
        self.input_ready = False
        self.result = None
        self.payload = None
        self.report_path = None
        self.result_input_sha256 = None
        self.result_settings_sha256 = None
        return self.input_revision

    def present(self, outcome: PotentialRunOutcome | PotentialValidationOutcome) -> bool:
        self.running = False
        self.operation = ""
        if outcome.request.input_revision != self.input_revision:
            return False
        self.result = outcome.result
        self.payload = dict(outcome.payload)
        self.result_input_sha256 = outcome.request.input_sha256
        self.result_settings_sha256 = outcome.request.settings_sha256
        return True

    def present_export(self, outcome: PotentialExportOutcome) -> bool:
        self.running = False
        self.operation = ""
        if (
            outcome.input_revision != self.input_revision
            or self.result is None
            or outcome.input_sha256 != self.result_input_sha256
            or outcome.settings_sha256 != self.result_settings_sha256
        ):
            return False
        self.report_path = Path(outcome.report_path)
        return True


class PotentialResponseView:
    """Embedded evidence view with strict revision-bound result publication."""

    def __init__(self, parent: Any) -> None:
        import tkinter as tk
        from tkinter import ttk

        self._tk = tk
        self._ttk = ttk
        self.state = PotentialResponseState()
        self.frame = ttk.LabelFrame(
            parent, text="  OBSERVED POTENTIAL RESPONSE  ", style="Card.TLabelframe"
        )
        self.frame.columnconfigure(0, weight=1)
        self.frame.rowconfigure(2, weight=1)
        self.status_var = tk.StringVar(parent, "Review original raw records before fitting.")
        self.result_status_var = tk.StringVar(parent, "No potential-response result has been run.")
        self._figures: list[Any] = []
        self._figure_canvases: list[Any] = []
        self._build()

    @property
    def input_revision(self) -> int:
        return self.state.input_revision

    @property
    def input_ready(self) -> bool:
        return self.state.input_ready

    @property
    def running(self) -> bool:
        return self.state.running

    @property
    def operation(self) -> str:
        return self.state.operation

    @property
    def result(self) -> Any | None:
        return self.state.result

    @property
    def payload(self) -> Mapping[str, Any] | None:
        return self.state.payload

    @property
    def has_current_result(self) -> bool:
        return self.state.result is not None and not self.state.running

    @property
    def can_run(self) -> bool:
        return self.input_ready and not self.state.running

    @property
    def focus_controls(self) -> tuple[Any, ...]:
        return self.notebook, self.summary_text

    def _build(self) -> None:
        ttk = self._ttk
        tk = self._tk
        heading = ttk.Frame(self.frame, style="Card.TFrame")
        heading.grid(row=0, column=0, sticky="ew")
        heading.columnconfigure(0, weight=1)
        ttk.Label(
            heading,
            text="Native observed profile · uncalibrated unless explicitly declared",
            style="Title.TLabel",
        ).grid(row=0, column=0, sticky="w")
        ttk.Label(
            heading,
            textvariable=self.status_var,
            style="Muted.TLabel",
            wraplength=760,
            justify="left",
        ).grid(row=1, column=0, sticky="ew", pady=(2, 5))
        self.notebook = ttk.Notebook(self.frame, style="Evidence.TNotebook")
        self.notebook.grid(row=2, column=0, sticky="nsew")
        self.notebook.enable_traversal()
        self.summary_tab = ttk.Frame(self.notebook, padding=8, style="Card.TFrame")
        self.notebook.add(self.summary_tab, text="Evidence & diagnostics")
        self.summary_tab.columnconfigure(0, weight=1)
        self.summary_tab.rowconfigure(1, weight=1)
        ttk.Label(
            self.summary_tab,
            textvariable=self.result_status_var,
            style="Label.TLabel",
            wraplength=760,
            justify="left",
        ).grid(row=0, column=0, sticky="ew", pady=(0, 6))
        holder = ttk.Frame(self.summary_tab, style="Card.TFrame")
        holder.grid(row=1, column=0, sticky="nsew")
        holder.columnconfigure(0, weight=1)
        holder.rowconfigure(0, weight=1)
        self.summary_text = tk.Text(
            holder,
            height=18,
            wrap="word",
            state="disabled",
            background="#FFFFFF",
            foreground="#173034",
            borderwidth=0,
            highlightthickness=1,
            highlightbackground="#C8D0C8",
        )
        self.summary_text.grid(row=0, column=0, sticky="nsew")
        scroll = ttk.Scrollbar(holder, orient="vertical", command=self.summary_text.yview)
        scroll.grid(row=0, column=1, sticky="ns")
        self.summary_text.configure(yscrollcommand=scroll.set)
        self.figure_shell = ttk.Frame(self.notebook, style="Card.TFrame")
        self.figure_shell.columnconfigure(0, weight=1)
        self.figure_shell.rowconfigure(0, weight=1)
        figure_scroll = tk.Canvas(self.figure_shell, width=640, height=480, highlightthickness=0)
        figure_scroll.grid(row=0, column=0, sticky="nsew")
        vertical = ttk.Scrollbar(self.figure_shell, orient="vertical", command=figure_scroll.yview)
        vertical.grid(row=0, column=1, sticky="ns")
        horizontal = ttk.Scrollbar(self.figure_shell, orient="horizontal", command=figure_scroll.xview)
        horizontal.grid(row=1, column=0, sticky="ew")
        figure_scroll.configure(yscrollcommand=vertical.set, xscrollcommand=horizontal.set)
        self.figure_host = ttk.Frame(figure_scroll, padding=6, style="Card.TFrame")
        figure_window = figure_scroll.create_window((0, 0), window=self.figure_host, anchor="nw", width=760)
        self.figure_host.bind(
            "<Configure>", lambda _event: figure_scroll.configure(scrollregion=figure_scroll.bbox("all"))
        )
        figure_scroll.bind(
            "<Configure>",
            lambda event: figure_scroll.itemconfigure(figure_window, width=max(760, event.width)),
        )
        self.figure_host.columnconfigure(0, weight=1)
        self.figure_host.rowconfigure(0, weight=1)

    def show(self) -> None:
        self.frame.grid(row=0, column=0, sticky="nsew")

    def hide(self) -> None:
        self.frame.grid_remove()

    def close(self) -> None:
        self._clear_figures()
        self.state.running = False
        self.state.operation = ""

    def set_input_state(
        self,
        key: object,
        *,
        ready: bool,
        message: str,
        revision: int | None = None,
    ) -> None:
        if revision is None:
            if key != getattr(self, "_input_key", None):
                self.state.invalidate()
        else:
            self.state.input_revision = int(revision)
            if revision != getattr(self, "_input_revision_seen", None):
                self.state.result = None
                self.state.payload = None
                self.state.report_path = None
        self._input_key = key
        self._input_revision_seen = self.state.input_revision
        self.state.input_ready = bool(ready)
        self.status_var.set(message)
        if self.state.result is None and not self.state.running:
            self.result_status_var.set("No current potential-response result.")

    def invalidate(self, message: str, *, revision: int | None = None) -> None:
        if revision is None:
            self.state.invalidate()
        else:
            self.state.input_revision = int(revision)
            self.state.result = None
            self.state.payload = None
            self.state.report_path = None
        self.state.input_ready = False
        self.status_var.set(message)
        self.result_status_var.set("Prior result removed because review inputs changed.")
        self._clear_figures()

    def begin_run(self, request: PotentialRunRequest) -> None:
        if request.input_revision != self.state.input_revision or not self.can_run:
            raise ValueError("Potential-response review or settings changed before the run could start.")
        self.state.running = True
        self.state.operation = "run"
        self.state.result = None
        self.state.payload = None
        self.state.report_path = None
        self._clear_figures()
        self.status_var.set("Running observed potential response; cancellation remains available.")
        self.result_status_var.set("No partial result is published while fitting.")

    def begin_validation(self, request: PotentialRunRequest) -> None:
        if request.input_revision != self.state.input_revision or not self.has_current_result:
            raise ValueError("Potential-response result or settings changed before validation could start.")
        self.state.running = True
        self.state.operation = "validation"
        self.status_var.set("Running explicit optional current-result validation; no fit is repeated.")
        self.result_status_var.set("Validation is running; the current fit remains available if validation is cancelled.")

    def begin_export(self) -> int:
        if not self.has_current_result or self.state.running:
            raise ValueError("Run a current potential-response result before exporting.")
        self.state.running = True
        self.state.operation = "export"
        self.status_var.set("Exporting the displayed immutable potential-response result…")
        return self.state.input_revision

    def present_result(self, outcome: PotentialRunOutcome | PotentialValidationOutcome) -> bool:
        if not self.state.present(outcome):
            self._clear_figures()
            self.status_var.set("Potential-response result discarded because inputs changed.")
            return False
        self._show_payload(outcome.payload)
        self.status_var.set(
            "Observed potential-response validation complete; review bootstrap diagnostics and scope."
            if isinstance(outcome, PotentialValidationOutcome)
            else "Observed potential-response fit complete; review diagnostics and scope."
        )
        self.result_status_var.set(_result_status_text(outcome.payload))
        self.notebook.select(self.summary_tab)
        return True

    def present_export(self, outcome: PotentialExportOutcome) -> bool:
        if not self.state.present_export(outcome):
            self.status_var.set("Export completed for stale potential-response evidence and was not attached.")
            return False
        self.status_var.set(f"Auditable potential-response report exported: {outcome.report_path}")
        return True

    def finish_operation(self, error: BaseException) -> None:
        operation = self.state.operation
        self.state.running = False
        self.state.operation = ""
        if isinstance(error, CancelledError):
            if operation == "run":
                self.state.result = None
                self.state.payload = None
                self._clear_figures()
                self.result_status_var.set("Potential-response fit cancelled; no partial result was published.")
            elif operation == "validation":
                self.status_var.set("Potential-response validation cancelled; displayed fit result unchanged.")
            else:
                self.status_var.set("Potential-response export cancelled; displayed result unchanged.")
            return
        if operation == "run":
            self.state.result = None
            self.state.payload = None
            self._clear_figures()
            self.result_status_var.set(f"Potential-response fit failed: {error}")
            return
        if operation == "validation":
            if isinstance(error, ValueError) and (
                "stale" not in str(error).casefold()
                and "source review" not in str(error).casefold()
            ):
                self.status_var.set(f"Potential-response validation failed; displayed fit result unchanged: {error}")
                return
            if isinstance(error, ValueError) and (
                "stale" in str(error).casefold() or "source review" in str(error).casefold()
            ):
                self.state.result = None
                self.state.payload = None
                self.state.report_path = None
                self._clear_figures()
                self.result_status_var.set("Potential-response result cleared because reviewed source bytes or settings are stale.")
                return
            self.status_var.set(f"Potential-response validation failed; displayed fit result unchanged: {error}")
            return
        self.status_var.set(f"Potential-response export failed: {error}")

    def discard_pending(self, reason: str) -> None:
        if self.state.running:
            operation = self.state.operation
            self.state.running = False
            self.state.operation = ""
            if operation == "run":
                self.state.result = None
                self.state.payload = None
                self._clear_figures()
            self.status_var.set(reason)

    def _clear_figures(self) -> None:
        had_tk_canvases = bool(self._figure_canvases)
        self._detach_figures()
        if had_tk_canvases:
            import gc
            gc.collect()

    def _detach_figures(self) -> None:
        for figure in self._figures:
            figure.clear()
            figure.set_canvas(None)
        for canvas in self._figure_canvases:
            try:
                if getattr(canvas, "_idle_draw_id", None) is not None:
                    canvas.get_tk_widget().after_cancel(canvas._idle_draw_id)
                    canvas._idle_draw_id = None
                canvas.get_tk_widget().destroy()
            except self._tk.TclError:
                continue
        self._figure_canvases.clear()
        self._figures.clear()
        if hasattr(self, "figure_host"):
            for child in tuple(self.figure_host.winfo_children()):
                try:
                    child.destroy()
                except self._tk.TclError:
                    continue
            try:
                self.notebook.forget(self.figure_shell)
            except self._tk.TclError:
                return

    def _show_payload(self, payload: Mapping[str, Any]) -> None:
        self._clear_figures()
        _set_text(self.summary_text, _payload_evidence_text(payload))
        from sers_core.potential_response_plotting import build_potential_response_figures
        try:
            figures_by_name = build_potential_response_figures(dict(payload))
            if not figures_by_name:
                return
            self.notebook.add(self.figure_shell, text="Numerical preview")
            try:
                from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
            except ImportError:
                return
            row = 0
            for name, raw_figures in figures_by_name.items():
                figures = (raw_figures,) if hasattr(raw_figures, "savefig") else tuple(raw_figures)
                for index, figure in enumerate(figures):
                    label = f"{name} {index + 1}" if len(figures) > 1 else str(name)
                    panel = self._ttk.LabelFrame(self.figure_host, text=label, style="Card.TLabelframe")
                    panel.grid(row=row, column=0, sticky="nsew", pady=(0, 6))
                    panel.columnconfigure(0, weight=1)
                    canvas = FigureCanvasTkAgg(figure, master=panel)
                    canvas.draw_idle()
                    canvas.get_tk_widget().grid(row=0, column=0, sticky="nsew")
                    toolbar = NavigationToolbar2Tk(canvas, panel, pack_toolbar=False)
                    toolbar.update()
                    toolbar.grid(row=1, column=0, sticky="ew")
                    self._figures.append(figure)
                    self._figure_canvases.append(canvas)
                    row += 1
            self.figure_host.rowconfigure(row, weight=1)
        except (OSError, TypeError, ValueError, RuntimeError) as error:
            _set_text(self.summary_text, _payload_evidence_text(payload) + f"\n\nFigure rendering unavailable: {error}")
        except ImportError:
            return


def _set_text(widget: Any, text: str) -> None:
    widget.configure(state="normal")
    widget.delete("1.0", "end")
    widget.insert("1.0", text)
    widget.configure(state="disabled")


def _result_status_text(payload: Mapping[str, Any]) -> str:
    status = payload.get("status", "not reported")
    execution = payload.get("execution_status", "not reported")
    groups = payload.get("groups", ())
    failures = payload.get("failures", ())
    group_count = len(groups) if isinstance(groups, Sequence) and not isinstance(groups, (str, bytes, Mapping)) else "not reported"
    failure_count = len(failures) if isinstance(failures, Sequence) and not isinstance(failures, (str, bytes, Mapping)) else "not reported"
    return (
        f"Status: {status} · execution: {execution} · groups: {group_count} · failures: {failure_count}. "
        "Group/model status, optimizer, noise, uncertainty and diagnostic flags are shown as returned; no scientific winner is inferred."
    )


def _payload_evidence_text(payload: Mapping[str, Any]) -> str:
    calibration = payload.get("calibration_status")
    if calibration is None and "uncalibrated_observed_profile" in payload.get("flags", ()):
        calibration = "observed_profile_uncalibrated"
    validation = payload.get("validation")
    ledger = validation.get("bootstrap_ledger") if isinstance(validation, Mapping) else None
    uncertainty = payload.get("uncertainty", "Not requested; local covariance is reported per model")
    if isinstance(ledger, Mapping):
        uncertainty = {key: ledger[key] for key in ("status", "model_id", "n_requested", "n_successful", "n_failed_or_qualified", "scientific_status") if key in ledger}
    lines = [
        "Observed potential-response evidence",
        "===================================",
        f"STATUS: {json.dumps(payload.get('status', 'not reported'), ensure_ascii=False)}",
        f"EXECUTION: {json.dumps(payload.get('execution_status', 'not reported'), ensure_ascii=False)}",
        f"CURRENTNESS: {json.dumps(payload.get('currentness', 'not reported'), ensure_ascii=False)}",
        f"CALIBRATION: {json.dumps(calibration or 'not reported', ensure_ascii=False)}",
        f"INPUT SHA-256: {json.dumps(payload.get('input_sha256', 'not reported'), ensure_ascii=False)}",
        f"SETTINGS SHA-256: {json.dumps(payload.get('settings_sha256', 'not reported'), ensure_ascii=False)}",
        "OPTIMIZER: " + json.dumps(payload.get("optimizer", "See group/model optimizer states below"), ensure_ascii=False, sort_keys=True, default=str),
        "NOISE: " + json.dumps(payload.get("noise", "See group/model noise states below"), ensure_ascii=False, sort_keys=True, default=str),
        "DETECTION: " + json.dumps(payload.get("detection", "No detection inferred; see recorded observable states"), ensure_ascii=False, sort_keys=True, default=str),
        "IDENTITY: " + json.dumps(payload.get("identity", "See group/model identity_status; no chemical assignment"), ensure_ascii=False, sort_keys=True, default=str),
        "UNCERTAINTY: " + json.dumps(uncertainty, ensure_ascii=False, sort_keys=True, default=str),
        "SCOPE: " + json.dumps(payload.get("scope", payload.get("interpretation_scope", "not reported")), ensure_ascii=False, sort_keys=True, default=str),
        "",
        "GROUP / MODEL STATES:",
    ]
    groups = payload.get("groups", ())
    if isinstance(groups, Sequence) and not isinstance(groups, (str, bytes, Mapping)):
        for group in groups:
            if not isinstance(group, Mapping):
                lines.append("  group: " + json.dumps(group, default=str))
                continue
            group_id = group.get("group_id", "not reported")
            lines.append(
                f"  group {group_id}: status={group.get('status', 'not reported')} n_used={group.get('n_used', 'not reported')} n_expected={group.get('n_expected', 'not reported')}"
            )
            models = group.get("models", {})
            if not isinstance(models, Mapping):
                lines.append("    models: not reported")
                continue
            for model_id, model in models.items():
                if not isinstance(model, Mapping):
                    lines.append(f"    model {model_id}: " + json.dumps(model, default=str))
                    continue
                lines.append(
                    f"    model {model_id}: status={model.get('status', 'not reported')} execution={model.get('execution_status', 'not reported')} identity={model.get('identity_status', 'not reported')} flags={json.dumps(model.get('flags', 'not reported'), default=str)}"
                )
                lines.append("      optimizer=" + json.dumps(model.get("optimizer", "not reported"), ensure_ascii=False, sort_keys=True, default=str))
                lines.append("      noise=" + json.dumps(model.get("noise", "not reported"), ensure_ascii=False, sort_keys=True, default=str))
                lines.append("      uncertainty=" + json.dumps(model.get("uncertainty", model.get("covariance_diagnostics", "not reported")), ensure_ascii=False, sort_keys=True, default=str))
                lines.append("      observables=" + json.dumps(model.get("observables", "not reported"), ensure_ascii=False, sort_keys=True, default=str))
    lines.extend(("", "TOP-LEVEL FAILURES:", json.dumps(payload.get("failures", "not reported"), indent=2, ensure_ascii=False, default=str), "TOP-LEVEL EXCLUSIONS:", json.dumps(payload.get("exclusions", "not reported"), indent=2, ensure_ascii=False, default=str), "DIAGNOSTICS:", json.dumps(payload.get("diagnostics", "not reported"), indent=2, ensure_ascii=False, default=str), "FLAGS:", json.dumps(payload.get("flags", "not reported"), indent=2, ensure_ascii=False, default=str), "", "Full immutable result payload:", json.dumps(payload, indent=2, ensure_ascii=False, default=str)))
    return "\n".join(lines)


__all__ = [
    "PotentialExportOutcome",
    "PotentialResponseState",
    "PotentialResponseView",
    "PotentialReviewOutcome",
    "PotentialRunOutcome",
    "PotentialRunRequest",
    "PotentialValidationOutcome",
    "capture_raw_file_hashes",
    "verify_raw_file_hashes",
]
