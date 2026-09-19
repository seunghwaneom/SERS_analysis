"""Tk widgets and visual system for the staged SERS desktop workflow."""

from __future__ import annotations

import tkinter as tk
from dataclasses import dataclass
from tkinter import ttk
from typing import Any, Callable

from .state import (
    NOT_RECORDED_TEXT,
    SOURCE_CONDITION_FIELDS,
    GuiState,
)


COLORS = {
    "canvas": "#F2F0E9",
    "surface": "#FBFAF6",
    "surface_alt": "#E9EEE9",
    "ink": "#173034",
    "muted": "#647477",
    "border": "#C8D0C8",
    "header": "#123638",
    "header_muted": "#B9CECB",
    "accent": "#087F78",
    "accent_dark": "#075F5B",
    "accent_soft": "#D6EAE6",
    "signal": "#E4A13A",
    "danger": "#A9473F",
    "danger_soft": "#F4DEDA",
    "danger_hover": "#E9C7C1",
    "white": "#FFFFFF",
    "disabled": "#A6AFAC",
    "header_accent": "#7ED7CF",
    "trace_grid": "#2B5556",
    "trace_grid_dark": "#20494A",
    "trace_line": "#65D7CE",
    "trace_muted": "#8BB2AF",
}


def _is_compact_width(width: int) -> bool:
    return width < 820


def reveal_focused_widget(widget: tk.Misc, viewport: tk.Canvas, content: tk.Misc) -> None:
    if widget.focus_get() is not widget:
        return
    ancestor = widget
    while ancestor is not None and ancestor is not content:
        ancestor = getattr(ancestor, "master", None)
    if ancestor is None:
        return
    top = widget.winfo_rooty() - viewport.winfo_rooty()
    bottom = top + widget.winfo_height()
    height = viewport.winfo_height()
    if top >= 0 and bottom <= height:
        return
    content_height = max(content.winfo_height(), 1)
    delta = top if top < 0 else bottom - height
    viewport.yview_moveto((viewport.canvasy(0) + delta) / content_height)


def _listbox_control_key(event: tk.Event[tk.Listbox], direction: int = 0) -> str | None:
    if event.state & 0x0001:
        return None
    listbox = event.widget
    if str(listbox.cget("state")) == "disabled" or not listbox.size():
        return "break"
    active = listbox.index(tk.ACTIVE)
    if direction:
        active = min(max(active + direction, 0), listbox.size() - 1)
        listbox.activate(active)
        listbox.see(active)
    else:
        listbox.tk.call("tk::ListboxBeginToggle", listbox._w, active)
    return "break"


def _listbox_toggle_click(event: tk.Event[tk.Listbox]) -> str | None:
    if event.state & 0x0001:
        return None
    listbox = event.widget
    if str(listbox.cget("state")) == "disabled" or not listbox.size():
        return "break"
    index = listbox.nearest(event.y)
    bounds = listbox.bbox(index)
    if bounds is not None and bounds[1] <= event.y < bounds[1] + bounds[3]:
        listbox.tk.call("tk::ListboxBeginToggle", listbox._w, index)
        listbox.activate(index)
        listbox.focus_set()
    return "break"


@dataclass(slots=True)
class HeaderWidgets:
    frame: tk.Frame
    status_label: tk.Label


@dataclass(slots=True)
class StageWidgets:
    frame: tk.Frame
    number_label: tk.Label
    title_label: tk.Label
    state_label: tk.Label


@dataclass(slots=True)
class WorkflowWidgets:
    frame: tk.Frame
    stages: tuple[StageWidgets, ...]
    hint_label: tk.Label
    current_label: tk.Label


@dataclass(slots=True)
class PathWidgets:
    frame: ttk.LabelFrame
    source_entry: ttk.Entry
    browse_button: ttk.Button


@dataclass(slots=True)
class ControlsWidgets:
    frame: ttk.Frame
    candidate_frame: ttk.LabelFrame
    candidate_buttons: ttk.Frame
    candidate_listbox: tk.Listbox
    candidate_hint_label: ttk.Label
    merged_label: ttk.Label
    merged_listbox: tk.Listbox
    cc_roles_frame: ttk.LabelFrame
    cc_role_combos: dict[str, ttk.Combobox]
    cc_role_summary_label: ttk.Label
    cc_return_button: ttk.Button
    actions_frame: ttk.LabelFrame
    action_hint_label: ttk.Label
    select_candidate_button: ttk.Button
    deselect_candidate_button: ttk.Button
    merge_candidate_button: ttk.Button
    clear_merge_button: ttk.Button
    discover_button: ttk.Button
    select_button: ttk.Button
    assess_button: ttk.Button
    refit_button: ttk.Button
    widen_button: ttk.Button
    decide_button: ttk.Button
    run_button: ttk.Button
    export_button: ttk.Button
    cancel_button: ttk.Button
    advanced_frame: ttk.Frame
    advanced_apply_button: ttk.Button
    advanced_focus_controls: tuple[tk.Misc, ...] = ()


@dataclass(slots=True)
class OptionsWidgets:
    frame: ttk.Frame
    analysis_host: ttk.Frame
    fitting_frame: ttk.LabelFrame
    fit_effort_combo: ttk.Combobox
    controls_host: ttk.Frame
    setup_canvas: tk.Canvas
    setup_scrollbar: ttk.Scrollbar
    setup_frame: ttk.LabelFrame
    spots_frame: ttk.LabelFrame
    spot_body: ttk.Frame
    spot_status_label: ttk.Label
    spot_toggle_button: ttk.Button
    potential_body: ttk.Frame
    potential_widgets: "PotentialResponseWidgets"
    workspace_notebook: ttk.Notebook
    analysis_type_buttons: tuple[ttk.Radiobutton, ttk.Radiobutton]
    analysis_mode_buttons: tuple[ttk.Radiobutton, ...]
    mode_buttons: tuple[ttk.Radiobutton, ttk.Radiobutton]
    cc_settings_frame: ttk.LabelFrame
    cc_instrument_sigma_entry: ttk.Entry
    cc_noise_sigma_entry: ttk.Entry
    cc_advanced_settings_entry: ttk.Entry
    cc_input_summary_label: ttk.Label
    cc_task_bar: ttk.Frame
    cc_normal_body: ttk.Frame
    cc_peak_editor: ttk.Frame
    cc_raw_frame: ttk.LabelFrame
    cc_raw_summary_label: ttk.Label
    cc_load_spots_button: ttk.Button
    cc_cohort_combo: ttk.Combobox
    cc_spot_combo: ttk.Combobox
    cc_confirmed_frame: ttk.Frame
    cc_confirmed_label: ttk.Label
    cc_edit_peaks_button: ttk.Button
    cc_return_button: ttk.Button
    cc_policy_toggle_button: ttk.Button
    cc_policy_frame: ttk.Frame
    cc_raw_error_label: ttk.Label
    cc_role_error_label: ttk.Label
    cc_role_combos: dict[str, ttk.Combobox]
    cc_role_summary_label: ttk.Label
    cc_peak_listbox: tk.Listbox
    cc_settings_error_label: ttk.Label
    cc_action_strip: ttk.LabelFrame
    decision_region_combo: ttk.Combobox
    decision_choice_check_frame: ttk.Frame
    intake_frame: ttk.Frame
    profile_import_button: ttk.Button
    plan_import_button: ttk.Button
    loaded_plan_chip: ttk.Label
    source_qc_host: ttk.Frame
    source_admission_listbox: tk.Listbox
    source_admission_xscroll: ttk.Scrollbar
    source_condition_labels: dict[str, ttk.Label]
    source_conflict_label: ttk.Label
    source_missing_label: ttk.Label
    spot_cohort_combo: ttk.Combobox
    spot_listbox: tk.Listbox
    spot_controls: tuple[tk.Misc, ...]
    setup_focus_controls: tuple[tk.Misc, ...] = ()


@dataclass(slots=True)
class PotentialResponseWidgets:
    """Task-local controls for the observed potential-response review."""

    frame: ttk.Frame
    source_entry: ttk.Entry
    choose_source_button: ttk.Button
    metadata_json_entry: ttk.Entry
    metadata_file_entry: ttk.Entry
    choose_metadata_file_button: ttk.Button
    use_loaded_button: ttk.Button
    review_button: ttk.Button
    candidate_listbox: tk.Listbox
    role_combos: dict[str, ttk.Combobox]
    bounds_entries: dict[str, tuple[ttk.Entry, ttk.Entry]]
    confirmed_entries: dict[str, ttk.Entry]
    confirm_checks: dict[str, ttk.Checkbutton]
    settings_entries: dict[str, ttk.Entry]
    models_entry: ttk.Entry
    background_combo: ttk.Combobox
    noise_model_combo: ttk.Combobox
    advanced_json_entry: ttk.Entry
    import_settings_button: ttk.Button
    bootstrap_replicates_entry: ttk.Entry
    bootstrap_block_size_entry: ttk.Entry
    bootstrap_shared_check: ttk.Checkbutton
    bootstrap_model_combo: ttk.Combobox
    validate_button: ttk.Button
    summary_label: ttk.Label
    status_label: ttk.Label
    error_label: ttk.Label
    focus_controls: tuple[tk.Misc, ...] = ()


@dataclass(slots=True)
class FooterWidgets:
    frame: ttk.Frame
    status_dot: ttk.Label
    error_label: ttk.Label


def configure_app_style(root: tk.Misc) -> ttk.Style:
    """Apply the local scientific-console visual system."""
    style = ttk.Style(root)
    try:
        style.theme_use("clam")
    except tk.TclError:
        pass

    root.configure(background=COLORS["canvas"])
    root.option_add("*Font", ("Bahnschrift", 10))
    root.option_add("*TCombobox*Listbox.font", ("Bahnschrift", 10))

    style.configure(".", font=("Bahnschrift", 10))
    style.configure("Canvas.TFrame", background=COLORS["canvas"])
    style.configure("Card.TFrame", background=COLORS["surface"])
    style.configure(
        "Card.TLabelframe",
        background=COLORS["surface"],
        bordercolor=COLORS["border"],
        borderwidth=1,
        relief="solid",
        padding=(10, 8),
    )
    style.configure(
        "Card.TLabelframe.Label",
        background=COLORS["surface"],
        foreground=COLORS["accent_dark"],
        font=("Bahnschrift SemiCondensed", 9, "bold"),
    )
    style.configure(
        "Title.TLabel",
        background=COLORS["surface"],
        foreground=COLORS["ink"],
        font=("Georgia", 14, "bold"),
    )
    style.configure(
        "Label.TLabel",
        background=COLORS["surface"],
        foreground=COLORS["ink"],
        font=("Bahnschrift", 9, "bold"),
    )
    style.configure(
        "Body.TLabel",
        background=COLORS["surface"],
        foreground=COLORS["ink"],
    )
    style.configure(
        "Muted.TLabel",
        background=COLORS["surface"],
        foreground=COLORS["muted"],
        font=("Bahnschrift", 9),
    )
    style.configure(
        "CanvasMuted.TLabel",
        background=COLORS["canvas"],
        foreground=COLORS["muted"],
        font=("Bahnschrift", 9),
    )
    style.configure(
        "Chip.TLabel",
        background=COLORS["accent_soft"],
        foreground=COLORS["accent_dark"],
        font=("Cascadia Mono", 8, "bold"),
        padding=(8, 4),
    )
    style.configure(
        "Evidence.TLabel",
        background=COLORS["surface_alt"],
        foreground=COLORS["ink"],
        font=("Cascadia Mono", 8),
        padding=(12, 10),
    )
    style.configure(
        "Evidence.TNotebook",
        background=COLORS["canvas"],
        borderwidth=0,
        tabmargins=(0, 0, 0, 0),
    )
    style.configure(
        "Evidence.TNotebook.Tab",
        background=COLORS["surface_alt"],
        foreground=COLORS["muted"],
        font=("Bahnschrift", 9, "bold"),
        padding=(14, 7),
    )
    style.map(
        "Evidence.TNotebook.Tab",
        background=[
            ("selected", COLORS["surface"]),
            ("active", COLORS["accent_soft"]),
        ],
        foreground=[
            ("selected", COLORS["accent_dark"]),
            ("active", COLORS["ink"]),
        ],
    )
    style.configure(
        "Footer.TFrame",
        background=COLORS["header"],
    )
    style.configure(
        "Footer.TLabel",
        background=COLORS["header"],
        foreground=COLORS["white"],
        font=("Bahnschrift", 9, "bold"),
    )
    style.configure(
        "FooterMuted.TLabel",
        background=COLORS["header"],
        foreground=COLORS["header_muted"],
        font=("Bahnschrift", 8),
    )
    style.configure(
        "TEntry",
        fieldbackground=COLORS["white"],
        foreground=COLORS["ink"],
        bordercolor=COLORS["border"],
        lightcolor=COLORS["border"],
        darkcolor=COLORS["border"],
        padding=(9, 7),
    )
    style.map(
        "TEntry",
        bordercolor=[("focus", COLORS["accent"])],
        lightcolor=[("focus", COLORS["accent"])],
        darkcolor=[("focus", COLORS["accent"])],
    )
    style.configure(
        "TCombobox",
        fieldbackground=COLORS["white"],
        background=COLORS["white"],
        foreground=COLORS["ink"],
        arrowcolor=COLORS["accent_dark"],
        bordercolor=COLORS["border"],
        padding=(8, 6),
    )
    style.map(
        "TCombobox",
        bordercolor=[("focus", COLORS["accent"])],
        fieldbackground=[("readonly", COLORS["white"]), ("disabled", COLORS["surface_alt"])],
        foreground=[("disabled", COLORS["disabled"])],
    )
    style.configure(
        "Choice.TRadiobutton",
        background=COLORS["surface"],
        foreground=COLORS["ink"],
        padding=(0, 4),
    )
    style.map(
        "Choice.TRadiobutton",
        foreground=[("selected", COLORS["accent_dark"]), ("focus", COLORS["accent_dark"])],
        indicatorcolor=[("selected", COLORS["accent"]), ("!selected", COLORS["white"])],
        background=[("active", COLORS["surface"])],
    )

    button_base = {
        "font": ("Bahnschrift", 9, "bold"),
        "borderwidth": 1,
        "focuscolor": COLORS["signal"],
    }
    style.configure(
        "Secondary.TButton",
        **button_base,
        background=COLORS["surface"],
        foreground=COLORS["ink"],
        bordercolor=COLORS["border"],
        padding=(9, 5),
    )
    style.map(
        "Secondary.TButton",
        background=[("active", COLORS["surface_alt"]), ("disabled", COLORS["surface_alt"])],
        foreground=[("disabled", COLORS["disabled"])],
    )
    style.configure(
        "Quiet.TButton",
        **button_base,
        background=COLORS["surface_alt"],
        foreground=COLORS["ink"],
        bordercolor=COLORS["surface_alt"],
        padding=(9, 6),
    )
    style.map(
        "Quiet.TButton",
        background=[("active", COLORS["accent_soft"]), ("disabled", COLORS["surface_alt"])],
        foreground=[("disabled", COLORS["disabled"])],
    )
    style.configure(
        "Primary.TButton",
        **button_base,
        background=COLORS["accent"],
        foreground=COLORS["white"],
        bordercolor=COLORS["accent"],
        padding=(10, 6),
    )
    style.map(
        "Primary.TButton",
        background=[("active", COLORS["accent_dark"]), ("disabled", COLORS["surface_alt"])],
        foreground=[("disabled", COLORS["disabled"])],
        bordercolor=[("focus", COLORS["signal"]), ("disabled", COLORS["border"])],
    )
    style.configure(
        "Danger.TButton",
        **button_base,
        background=COLORS["danger_soft"],
        foreground=COLORS["danger"],
        bordercolor=COLORS["danger_soft"],
        padding=(9, 5),
    )
    style.map(
        "Danger.TButton",
        background=[
            ("active", COLORS["danger_hover"]),
            ("disabled", COLORS["surface_alt"]),
        ],
        foreground=[("disabled", COLORS["disabled"])],
    )
    return style


def build_header(parent: ttk.Frame, state: GuiState) -> HeaderWidgets:
    frame = tk.Frame(parent, background=COLORS["header"], height=48)
    frame.grid(row=0, column=0, sticky="ew", pady=(0, 5))
    frame.grid_propagate(False)
    frame.columnconfigure(0, weight=1)
    frame.rowconfigure(0, weight=1)
    title = tk.Label(
        frame, text="SERS Lab Console", background=COLORS["header"],
        foreground=COLORS["white"], font=("Georgia", 17, "bold"), anchor="w",
    )
    title.grid(row=0, column=0, sticky="ew", padx=12, pady=7)
    status_label = tk.Label(
        frame, textvariable=state.status_var, background=COLORS["accent"],
        foreground=COLORS["white"], font=("Bahnschrift", 9, "bold"),
        padx=8, pady=4, wraplength=460,
    )
    status_label.grid(row=0, column=1, sticky="e", padx=(4, 12))
    frame.bind(
        "<Configure>",
        lambda event: status_label.configure(wraplength=max(130, event.width // 2)),
        add="+",
    )
    return HeaderWidgets(frame=frame, status_label=status_label)


def build_workflow_frame(parent: ttk.Frame) -> WorkflowWidgets:
    frame = tk.Frame(
        parent,
        background=COLORS["surface"],
        highlightbackground=COLORS["border"],
        highlightthickness=1,
    )
    frame.grid(row=1, column=0, sticky="ew", pady=(0, 5))
    frame.columnconfigure(0, weight=1)

    rail = tk.Frame(frame, background=COLORS["surface"])
    rail.grid(row=0, column=0, sticky="ew", padx=8, pady=(5, 4))
    stage_specs = (
        ("01", "DISCOVER"),
        ("02", "SELECT"),
        ("03", "ASSESS"),
        ("04", "DECIDE"),
        ("05", "RUN"),
    )
    stages: list[StageWidgets] = []
    stage_text_frames: list[tk.Frame] = []
    for column, (number, title) in enumerate(stage_specs):
        rail.columnconfigure(column, weight=1)
        stage = tk.Frame(rail, background=COLORS["surface"])
        stage.grid(row=0, column=column, sticky="ew", padx=5)
        number_label = tk.Label(
            stage,
            text=number,
            width=4,
            background=COLORS["surface_alt"],
            foreground=COLORS["muted"],
            font=("Cascadia Mono", 8, "bold"),
            padx=3,
            pady=4,
            relief="solid",
            borderwidth=1,
        )
        number_label.pack(side="left")
        text = tk.Frame(stage, background=COLORS["surface"])
        text.pack(side="left", padx=(8, 0))
        title_label = tk.Label(
            text,
            text=title,
            background=COLORS["surface"],
            foreground=COLORS["muted"],
            font=("Bahnschrift SemiCondensed", 9, "bold"),
        )
        title_label.pack(anchor="w")
        state_label = tk.Label(
            text,
            text="LOCKED",
            background=COLORS["surface"],
            foreground=COLORS["disabled"],
            font=("Cascadia Mono", 7, "bold"),
        )
        state_label.pack(anchor="w")
        stages.append(StageWidgets(stage, number_label, title_label, state_label))
        stage_text_frames.append(text)

    current_label = tk.Label(
        frame,
        text="01 / Discover spectra",
        background=COLORS["surface_alt"],
        foreground=COLORS["accent_dark"],
        font=("Bahnschrift", 12, "bold"),
        anchor="w", padx=18, pady=3,
    )
    current_label.grid(row=1, column=0, sticky="ew")
    hint_label = tk.Label(
        frame,
        text="Choose a spectra folder to begin.",
        background=COLORS["surface_alt"],
        foreground=COLORS["ink"],
        font=("Bahnschrift", 9),
        anchor="w",
        padx=18,
        pady=3,
    )
    hint_label.grid(row=2, column=0, sticky="ew")

    responsive_workflow = {"compact": False}

    def layout_workflow(event: tk.Event[tk.Frame]) -> None:
        compact = _is_compact_width(event.width)
        hint_label.configure(wraplength=max(220, event.width - 36))
        current_label.configure(wraplength=max(220, event.width - 36))
        if responsive_workflow["compact"] == compact:
            return
        responsive_workflow["compact"] = compact
        rail.grid_configure(
            padx=4 if compact else 8,
            pady=(4, 3),
        )
        for stage, text in zip(stages, stage_text_frames, strict=True):
            stage.frame.grid_configure(padx=1 if compact else 5)
            stage.number_label.pack_forget()
            text.pack_forget()
            if compact:
                stage.number_label.configure(width=3, padx=1, pady=2)
                stage.number_label.pack(side="left")
                text.pack(side="left", padx=(3, 0))
                stage.title_label.configure(font=("Bahnschrift SemiCondensed", 7, "bold"))
                stage.state_label.configure(font=("Cascadia Mono", 6, "bold"))
            else:
                stage.number_label.configure(width=4, padx=3, pady=4)
                stage.number_label.pack(side="left")
                text.pack(side="left", padx=(8, 0))
                stage.title_label.configure(font=("Bahnschrift SemiCondensed", 9, "bold"))
                stage.state_label.configure(font=("Cascadia Mono", 7, "bold"))

    frame.bind("<Configure>", layout_workflow, add="+")
    return WorkflowWidgets(
        frame=frame, stages=tuple(stages), hint_label=hint_label,
        current_label=current_label,
    )


def build_paths_frame(parent: ttk.Frame, state: GuiState, handlers: Any) -> PathWidgets:
    frame = ttk.LabelFrame(parent, text="  SOURCE DATA  ", style="Card.TLabelframe")
    frame.grid(row=2, column=0, sticky="ew", pady=(0, 8))
    frame.columnconfigure(1, weight=1)
    folder_label = ttk.Label(frame, text="Spectra folder", style="Label.TLabel")
    folder_label.grid(
        row=0, column=0, sticky="w", padx=(0, 12)
    )
    source_entry = ttk.Entry(frame, textvariable=state.base_dir_var)
    source_entry.grid(row=0, column=1, sticky="ew", padx=(0, 8))
    browse_button = ttk.Button(
        frame,
        text="Choose folder…",
        command=handlers.browse_source,
        style="Secondary.TButton",
    )
    browse_button.grid(row=0, column=2, sticky="e")
    source_hint = ttk.Label(
        frame,
        text="Use one folder per analysis session. Changing it invalidates unpublished results safely.",
        style="Muted.TLabel",
    )
    source_hint.grid_remove()

    responsive_paths = {"compact": False}

    def layout_paths(event: tk.Event[ttk.LabelFrame]) -> None:
        compact = _is_compact_width(event.width)
        source_hint.configure(wraplength=max(220, event.width - 28))
        if responsive_paths["compact"] == compact:
            return
        responsive_paths["compact"] = compact
        folder_label.grid_forget()
        source_entry.grid_forget()
        browse_button.grid_forget()
        source_hint.grid_forget()
        if compact:
            frame.columnconfigure(0, weight=1)
            frame.columnconfigure(1, weight=0)
            frame.columnconfigure(2, weight=0)
            folder_label.grid(row=0, column=0, columnspan=2, sticky="w")
            source_entry.grid(row=1, column=0, sticky="ew", padx=(0, 6), pady=(3, 0))
            browse_button.grid(row=1, column=1, sticky="e", pady=(3, 0))
            source_hint.grid_remove()
        else:
            frame.columnconfigure(0, weight=0)
            frame.columnconfigure(1, weight=1)
            folder_label.grid(row=0, column=0, sticky="w", padx=(0, 12))
            source_entry.grid(row=0, column=1, sticky="ew", padx=(0, 8))
            browse_button.grid(row=0, column=2, sticky="e")
            source_hint.grid_remove()

    frame.bind("<Configure>", layout_paths, add="+")
    return PathWidgets(
        frame=frame,
        source_entry=source_entry,
        browse_button=browse_button,
    )


def build_options_frame(
    parent: ttk.Frame,
    state: GuiState,
    handlers: Any,
) -> OptionsWidgets:
    frame = ttk.Frame(parent, style="Canvas.TFrame")
    frame.grid(row=3, column=0, sticky="nsew", pady=(0, 8))
    frame.columnconfigure(0, weight=0, minsize=460)
    frame.columnconfigure(1, weight=1)
    frame.rowconfigure(0, minsize=40)
    frame.rowconfigure(1, weight=1)

    cc_task_bar = ttk.Frame(frame, style="Card.TFrame", padding=(8, 3))
    cc_task_bar.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 5))
    cc_task_bar.columnconfigure(2, weight=1)
    ttk.Label(cc_task_bar, text="Analysis path:", style="Label.TLabel").grid(row=0, column=0, sticky="w")
    nir_button = ttk.Radiobutton(cc_task_bar, text="NIR / Raman", variable=state.analysis_type_var, value="nir", style="Choice.TRadiobutton")
    nir_button.grid(row=0, column=1, sticky="w", padx=(4, 10))
    uvvis_button = ttk.Radiobutton(cc_task_bar, text="UV-Vis review", variable=state.analysis_type_var, value="uvvis", style="Choice.TRadiobutton")
    uvvis_button.grid(row=0, column=2, sticky="w")
    peak_mode_button = ttk.Radiobutton(cc_task_bar, text="Return to peak analysis", variable=handlers.analysis_mode_var, value="peak", style="Choice.TRadiobutton")
    peak_mode_button.grid(row=0, column=5, sticky="e", padx=(10, 4))
    cc_mode_button = ttk.Radiobutton(cc_task_bar, text="CC comparison", variable=handlers.analysis_mode_var, value="cc", style="Choice.TRadiobutton")
    cc_mode_button.grid(row=0, column=6, sticky="e")
    potential_mode_button = ttk.Radiobutton(
        cc_task_bar, text="Potential response", variable=handlers.analysis_mode_var,
        value="potential_response", style="Choice.TRadiobutton",
    )
    potential_mode_button.grid(row=0, column=7, sticky="e", padx=(10, 0))

    setup_shell = ttk.Frame(frame, style="Card.TFrame")
    setup_shell.grid(row=1, column=0, sticky="nsew", padx=(0, 5))
    setup_shell.columnconfigure(0, weight=1)
    setup_shell.rowconfigure(0, weight=1)
    setup_canvas = tk.Canvas(
        setup_shell, background=COLORS["surface"], highlightthickness=0,
        width=1, height=280, takefocus=False,
    )
    setup_canvas.grid(row=0, column=0, sticky="nsew")

    cc_normal_body = ttk.Frame(setup_shell, style="Card.TFrame", padding=(8, 0))
    cc_normal_body.columnconfigure(0, weight=1)

    potential_shell = ttk.Frame(setup_shell, style="Card.TFrame")
    potential_shell.columnconfigure(0, weight=1)
    potential_shell.rowconfigure(0, weight=1)
    potential_canvas = tk.Canvas(potential_shell, width=1, height=280, highlightthickness=0, background=COLORS["surface"])
    potential_canvas.grid(row=0, column=0, sticky="nsew")
    potential_y_scroll = ttk.Scrollbar(potential_shell, command=potential_canvas.yview)
    potential_y_scroll.grid(row=0, column=1, sticky="ns")
    potential_x_scroll = ttk.Scrollbar(potential_shell, orient="horizontal", command=potential_canvas.xview)
    potential_x_scroll.grid(row=1, column=0, sticky="ew")
    potential_canvas.configure(yscrollcommand=potential_y_scroll.set, xscrollcommand=potential_x_scroll.set)
    potential_body = ttk.Frame(potential_canvas, style="Card.TFrame", padding=(8, 4))
    potential_window = potential_canvas.create_window((0, 0), window=potential_body, anchor="nw", width=600)
    potential_body.bind("<Configure>", lambda event: potential_canvas.configure(scrollregion=potential_canvas.bbox("all")), add="+")
    potential_canvas.bind("<Configure>", lambda event: potential_canvas.itemconfigure(potential_window, width=max(600, event.width)), add="+")

    def inside_potential(widget):
        while widget is not None:
            if widget is potential_shell:
                return True
            widget = getattr(widget, "master", None)
        return False

    def scroll_potential(event):
        if not inside_potential(event.widget):
            return None
        amount = -int(event.delta / 120) if getattr(event, "delta", 0) else -1 if getattr(event, "num", 0) == 4 else 1
        if event.state & 1:
            potential_canvas.xview_scroll(amount, "units")
        else:
            potential_canvas.yview_scroll(amount, "units")
        return "break"

    def focus_potential(event):
        if not inside_potential(event.widget):
            return
        reveal_focused_widget(event.widget, potential_canvas, potential_body)
        left = event.widget.winfo_rootx() - potential_canvas.winfo_rootx()
        right = left + event.widget.winfo_width()
        offset = left if left < 0 else right-potential_canvas.winfo_width() if right>potential_canvas.winfo_width() else 0
        if offset:
            potential_canvas.xview_moveto(potential_canvas.xview()[0]+offset/max(1,potential_body.winfo_width()))

    for event_name in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
        potential_shell.winfo_toplevel().bind(event_name, scroll_potential, add="+")
    potential_shell.winfo_toplevel().bind("<FocusIn>", focus_potential, add="+")
    potential_body.columnconfigure(1, weight=1)
    potential_body.columnconfigure(3, weight=1)
    potential_body.rowconfigure(8, weight=1)
    _pvar = lambda name, default="": getattr(handlers, name, tk.StringVar(potential_body, default))
    _pmap = lambda name: getattr(handlers, name, {})
    potential_source_var = _pvar("potential_source_var")
    ttk.Label(potential_body, text="Observed raw source", style="Title.TLabel").grid(
        row=0, column=0, columnspan=4, sticky="w", pady=(0, 4)
    )
    ttk.Label(
        potential_body,
        text="Original native counts only · calibration is not inferred or supplied automatically.",
        style="Muted.TLabel", wraplength=430, justify="left",
    ).grid(row=1, column=0, columnspan=4, sticky="w", pady=(0, 6))
    ttk.Label(potential_body, text="Source", style="Label.TLabel").grid(
        row=2, column=0, sticky="w", padx=(0, 5)
    )
    potential_source_entry = ttk.Entry(potential_body, textvariable=potential_source_var)
    potential_source_entry.grid(row=2, column=1, columnspan=2, sticky="ew", padx=(0, 5))
    potential_choose_source_button = ttk.Button(
        potential_body, text="Choose source…",
        command=getattr(handlers, "choose_potential_source", lambda: None),
        style="Quiet.TButton",
    )
    potential_choose_source_button.grid(row=2, column=3, sticky="e")
    potential_use_loaded_button = ttk.Button(
        potential_body, text="Use loaded raw records",
        command=getattr(handlers, "review_loaded_potential_records", lambda: None),
        style="Quiet.TButton",
    )
    potential_use_loaded_button.grid(row=3, column=0, sticky="ew", padx=(0, 5), pady=(4, 0))
    potential_review_button = ttk.Button(
        potential_body, text="Review source & discover candidates",
        command=getattr(handlers, "review_potential_source", lambda: None),
        style="Secondary.TButton",
    )
    potential_review_button.grid(row=3, column=1, columnspan=3, sticky="ew", pady=(4, 0))
    ttk.Label(potential_body, text="Metadata JSON override", style="Muted.TLabel").grid(
        row=4, column=0, sticky="w", padx=(0, 5), pady=(4, 0)
    )
    potential_metadata_json_entry = ttk.Entry(
        potential_body, textvariable=_pvar("potential_metadata_json_var", "{}")
    )
    potential_metadata_json_entry.grid(row=4, column=1, columnspan=2, sticky="ew", padx=(0, 5), pady=(4, 0))
    potential_choose_metadata_file_button = ttk.Button(
        potential_body, text="Use metadata file…",
        command=getattr(handlers, "choose_potential_metadata_file", lambda: None),
        style="Quiet.TButton",
    )
    potential_choose_metadata_file_button.grid(row=4, column=3, sticky="e", pady=(4, 0))
    ttk.Label(potential_body, text="Metadata file", style="Muted.TLabel").grid(
        row=5, column=0, sticky="w", padx=(0, 5), pady=(3, 0)
    )
    potential_metadata_file_entry = ttk.Entry(
        potential_body, textvariable=_pvar("potential_metadata_file_var", "")
    )
    potential_metadata_file_entry.grid(row=5, column=1, columnspan=3, sticky="ew", pady=(3, 0))
    potential_summary_var = _pvar("potential_summary_var")
    potential_status_var = _pvar("potential_status_var")
    potential_error_var = _pvar("potential_error_var")
    potential_summary_label = ttk.Label(
        potential_body, textvariable=potential_summary_var, style="Muted.TLabel",
        wraplength=470, justify="left",
    )
    potential_summary_label.grid(row=6, column=0, columnspan=4, sticky="ew", pady=(5, 0))
    ttk.Label(potential_body, text="Discovered candidates (review only)", style="Label.TLabel").grid(
        row=7, column=0, columnspan=4, sticky="w", pady=(7, 2)
    )
    potential_candidate_listbox = tk.Listbox(
        potential_body, selectmode=tk.SINGLE, exportselection=False, height=4,
        background=COLORS["white"], foreground=COLORS["ink"],
        selectbackground=COLORS["accent"], selectforeground=COLORS["white"],
        font=("Cascadia Mono", 8), borderwidth=0, highlightthickness=0,
    )
    potential_candidate_listbox.grid(row=8, column=0, columnspan=4, sticky="nsew")

    ttk.Label(potential_body, text="Explicit band roles · each non-empty row needs bounds and reviewer confirmation",
              style="Label.TLabel").grid(row=9, column=0, columnspan=4, sticky="w", pady=(7, 2))
    role_header = ("Role", "Candidate ID (or manual ID)", "Bounds cm⁻¹", "Confirmed by")
    for column, text in enumerate(role_header):
        ttk.Label(potential_body, text=text, style="Muted.TLabel").grid(
            row=10, column=column, sticky="w", padx=(0 if column == 0 else 4, 3)
        )
    potential_role_combos: dict[str, ttk.Combobox] = {}
    potential_bounds_entries: dict[str, tuple[ttk.Entry, ttk.Entry]] = {}
    potential_confirmed_entries: dict[str, ttk.Entry] = {}
    potential_confirm_checks: dict[str, ttk.Checkbutton] = {}
    role_labels = (("CN", "CN"), ("CC_low", "CC low"), ("CC_mid", "CC mid"),
                   ("CC_high", "CC high"), ("band_2090", "Band 2090"),
                   ("band_2176", "Band 2176"), ("auxiliary", "Auxiliary"))
    role_vars = _pmap("potential_role_vars")
    low_vars = _pmap("potential_bounds_low_vars")
    high_vars = _pmap("potential_bounds_high_vars")
    by_vars = _pmap("potential_confirmed_by_vars")
    check_vars = _pmap("potential_confirm_vars")
    for role_row, (role, label) in enumerate(role_labels, start=11):
        ttk.Label(potential_body, text=label, style="Body.TLabel").grid(
            row=role_row, column=0, sticky="w", padx=(0, 3), pady=1
        )
        combo = ttk.Combobox(
            potential_body, textvariable=role_vars.get(role), state="normal", width=16
        )
        combo.grid(row=role_row, column=1, sticky="ew", padx=(0, 4), pady=1)
        potential_role_combos[role] = combo
        bounds_frame = ttk.Frame(potential_body, style="Card.TFrame")
        bounds_frame.grid(row=role_row, column=2, sticky="ew", padx=(0, 4), pady=1)
        bounds_frame.columnconfigure(0, weight=1)
        bounds_frame.columnconfigure(2, weight=1)
        low_entry = ttk.Entry(bounds_frame, textvariable=low_vars.get(role), width=8)
        high_entry = ttk.Entry(bounds_frame, textvariable=high_vars.get(role), width=8)
        low_entry.grid(row=0, column=0, sticky="ew")
        ttk.Label(bounds_frame, text="–", style="Muted.TLabel").grid(row=0, column=1, padx=2)
        high_entry.grid(row=0, column=2, sticky="ew")
        potential_bounds_entries[role] = (low_entry, high_entry)
        confirm_frame = ttk.Frame(potential_body, style="Card.TFrame")
        confirm_frame.grid(row=role_row, column=3, sticky="ew", pady=1)
        confirm_frame.columnconfigure(1, weight=1)
        check = ttk.Checkbutton(confirm_frame, variable=check_vars.get(role), text="OK")
        check.grid(row=0, column=0, sticky="w", padx=(0, 3))
        potential_confirm_checks[role] = check
        by_entry = ttk.Entry(confirm_frame, textvariable=by_vars.get(role), width=15)
        by_entry.grid(row=0, column=1, sticky="ew")
        potential_confirmed_entries[role] = by_entry

    ttk.Label(potential_body, text="Basic fit settings", style="Label.TLabel").grid(
        row=18, column=0, columnspan=4, sticky="w", pady=(8, 2)
    )
    setting_vars = _pmap("potential_settings_vars")
    potential_settings_entries: dict[str, ttk.Entry] = {}
    setting_specs = (("window_low", "Window low"), ("window_high", "Window high"),
                     ("cc_window_low", "CC window low"), ("cc_window_high", "CC window high"),
                     ("starts", "Starts"), ("max_nfev", "Max evaluations"),
                     ("knot_spacing_cm1", "Knot spacing"), ("baseline_penalty", "Baseline penalty"),
                     ("seed", "Seed"))
    for index, (key, label) in enumerate(setting_specs):
        row, column = 19 + index // 3, (index % 3) * 2
        ttk.Label(potential_body, text=label, style="Muted.TLabel").grid(
            row=row, column=column, sticky="w", padx=(0, 3), pady=1
        )
        entry = ttk.Entry(potential_body, textvariable=setting_vars.get(key), width=10)
        entry.grid(row=row, column=column + 1, sticky="ew", padx=(0, 8), pady=1)
        potential_settings_entries[key] = entry
    ttk.Label(potential_body, text="Background", style="Muted.TLabel").grid(row=22, column=0, sticky="w", padx=(0, 3), pady=1)
    potential_background_combo = ttk.Combobox(
        potential_body, textvariable=_pvar("potential_background_var", "spline"),
        values=("spline", "polynomial", "polynomial_cubic"), state="readonly", width=15,
    )
    potential_background_combo.grid(row=22, column=1, sticky="ew", padx=(0, 8), pady=1)
    ttk.Label(potential_body, text="Noise model", style="Muted.TLabel").grid(row=22, column=2, sticky="w", padx=(0, 3), pady=1)
    potential_noise_model_combo = ttk.Combobox(
        potential_body, textvariable=_pvar("potential_noise_model_var", "ar1"),
        values=("white", "ar1"), state="readonly", width=12,
    )
    potential_noise_model_combo.grid(row=22, column=3, sticky="ew", pady=1)
    models_var = _pvar("potential_models_var", "R,S,RS,R_W,RS_W,E3")
    ttk.Label(potential_body, text="Models", style="Muted.TLabel").grid(row=23, column=0, sticky="w", padx=(0, 3), pady=1)
    potential_models_entry = ttk.Entry(potential_body, textvariable=models_var)
    potential_models_entry.grid(row=23, column=1, columnspan=3, sticky="ew", pady=1)
    ttk.Label(
        potential_body,
        text="Advanced JSON (optional role_policies: {role: {center_mode, width_mode}})",
        style="Muted.TLabel", wraplength=420,
    ).grid(
        row=24, column=0, sticky="w", padx=(0, 3), pady=(4, 0)
    )
    potential_advanced_json_entry = ttk.Entry(
        potential_body, textvariable=_pvar("potential_settings_json_var", "{}")
    )
    potential_advanced_json_entry.grid(row=24, column=1, columnspan=3, sticky="ew", pady=(4, 0))
    potential_import_settings_button = ttk.Button(
        potential_body, text="Import settings JSON",
        command=getattr(handlers, "import_potential_settings", lambda: None), style="Quiet.TButton",
    )
    potential_import_settings_button.grid(row=25, column=0, sticky="ew", pady=(4, 0))
    potential_status_label = ttk.Label(
        potential_body, textvariable=potential_status_var, style="Muted.TLabel", wraplength=470, justify="left"
    )
    potential_status_label.grid(row=25, column=1, columnspan=3, sticky="ew", pady=(4, 0))
    potential_error_label = ttk.Label(
        potential_body, textvariable=potential_error_var, style="Muted.TLabel", wraplength=470, justify="left"
    )
    potential_error_label.grid(row=26, column=0, columnspan=4, sticky="ew", pady=(2, 0))
    ttk.Label(
        potential_body,
        text="Optional current-result validation (never automatic)",
        style="Label.TLabel",
    ).grid(row=27, column=0, columnspan=4, sticky="w", pady=(8, 2))
    ttk.Label(potential_body, text="Resamples", style="Muted.TLabel").grid(
        row=28, column=0, sticky="w", padx=(0, 3), pady=1
    )
    potential_bootstrap_replicates_entry = ttk.Entry(
        potential_body, textvariable=_pvar("potential_bootstrap_replicates_var", "0"), width=10
    )
    potential_bootstrap_replicates_entry.grid(row=28, column=1, sticky="ew", padx=(0, 8), pady=1)
    ttk.Label(potential_body, text="Block size", style="Muted.TLabel").grid(
        row=28, column=2, sticky="w", padx=(0, 3), pady=1
    )
    potential_bootstrap_block_size_entry = ttk.Entry(
        potential_body, textvariable=_pvar("potential_bootstrap_block_size_var", "8"), width=10
    )
    potential_bootstrap_block_size_entry.grid(row=28, column=3, sticky="ew", pady=1)
    potential_bootstrap_shared_check = ttk.Checkbutton(
        potential_body,
        text="Shared resampling across voltages (explicit)",
        variable=_pvar("potential_bootstrap_shared_var", False),
    )
    potential_bootstrap_shared_check.grid(row=29, column=0, columnspan=3, sticky="w", pady=(2, 0))
    potential_validate_button = ttk.Button(
        potential_body, text="Validate current result",
        command=getattr(handlers, "validate_potential_result", lambda: None),
        style="Quiet.TButton",
    )
    potential_validate_button.grid(row=29, column=3, sticky="e", pady=(2, 0))
    ttk.Label(potential_body, text="Bootstrap model", style="Muted.TLabel").grid(row=30, column=0, sticky="w", pady=3)
    potential_bootstrap_model_combo = ttk.Combobox(
        potential_body, textvariable=_pvar("potential_bootstrap_model_var"), state="readonly"
    )
    potential_bootstrap_model_combo.grid(row=30, column=1, columnspan=3, sticky="ew", pady=3)

    cc_peak_editor = ttk.Frame(setup_shell, style="Card.TFrame")
    cc_peak_editor.columnconfigure(0, weight=1)
    cc_peak_editor.rowconfigure(1, weight=1)
    cc_return_button = ttk.Button(cc_peak_editor, text="Return to CC setup", command=handlers.show_cc_setup, style="Quiet.TButton")
    cc_return_button.grid(row=0, column=0, sticky="ew", pady=(0, 6))

    cc_raw_frame = ttk.LabelFrame(
        cc_normal_body, text="  ORIGINAL RAW SPOT  ",
        style="Card.TLabelframe", padding=(8, 4),
    )
    cc_raw_frame.grid(row=0, column=0, sticky="ew", pady=(0, 5))
    cc_raw_frame.columnconfigure(1, weight=1)
    cc_load_spots_button = ttk.Button(
        cc_raw_frame, text="Load source records", command=handlers.load_spots,
        style="Quiet.TButton",
    )
    cc_load_spots_button.grid(row=0, column=0, sticky="w", padx=(0, 5))
    cc_cohort_combo = ttk.Combobox(cc_raw_frame, textvariable=state.workflow.spot_cohort_var, state="readonly")
    cc_cohort_combo.grid(row=0, column=1, sticky="ew")
    cc_cohort_combo.bind("<<ComboboxSelected>>", handlers._refresh_spot_list)
    ttk.Label(cc_raw_frame, text="Original spot", style="Label.TLabel").grid(row=1, column=0, sticky="w", padx=(0, 5), pady=(4, 0))
    cc_spot_combo = ttk.Combobox(cc_raw_frame, textvariable=handlers.cc_spot_display_var, state="readonly")
    cc_spot_combo.grid(row=1, column=1, sticky="ew", pady=(4, 0))
    cc_spot_combo.bind("<<ComboboxSelected>>", handlers._on_cc_spot_selection)
    cc_raw_summary_label = ttk.Label(
        cc_raw_frame, textvariable=handlers.cc_raw_summary_var,
        style="Muted.TLabel", wraplength=400, justify="left",
    )
    cc_raw_summary_label.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(3, 0))
    cc_raw_error_label = ttk.Label(cc_raw_frame, textvariable=handlers.cc_raw_error_var, style="Muted.TLabel", wraplength=330, justify="left")
    cc_raw_error_label.grid(row=3, column=0, columnspan=2, sticky="ew", pady=(2, 0))

    cc_confirmed_frame = ttk.Frame(cc_normal_body, style="Card.TFrame")
    cc_confirmed_frame.grid(row=1, column=0, sticky="ew", pady=(0, 5))
    cc_confirmed_frame.columnconfigure(0, weight=1)
    cc_confirmed_label = ttk.Label(cc_confirmed_frame, textvariable=handlers.cc_confirmed_peaks_var, style="Label.TLabel")
    cc_confirmed_label.grid(row=0, column=0, sticky="w")
    cc_edit_peaks_button = ttk.Button(cc_confirmed_frame, text="Edit peaks", command=handlers.show_cc_peak_editor, style="Quiet.TButton")
    cc_edit_peaks_button.grid(row=0, column=1, sticky="e")
    ttk.Button(
        cc_confirmed_frame, text="Support details", name="support_details",
        command=handlers.show_candidate_support, style="Quiet.TButton",
    ).grid(row=0, column=2, sticky="e", padx=(4, 0))

    cc_roles_frame = ttk.LabelFrame(
        cc_normal_body, text="  CONFIRMED PEAK ROLES  ",
        style="Card.TLabelframe", padding=(8, 4),
    )
    cc_roles_frame.grid(row=2, column=0, sticky="ew", pady=(0, 5))
    cc_roles_frame.columnconfigure(2, weight=1)
    ttk.Label(cc_roles_frame, text="Click CC peaks to include them; all are fitted. Choose a pair for model comparison.", style="Muted.TLabel", wraplength=400).grid(row=0, column=0, columnspan=3, sticky="w")
    cc_peak_listbox = tk.Listbox(cc_roles_frame, selectmode=tk.EXTENDED, exportselection=False, height=3, width=19)
    cc_peak_listbox.grid(row=1, column=0, rowspan=3, sticky="nsew", padx=(0, 6), pady=(2, 0))
    cc_peak_listbox.bind("<Button-1>", _listbox_toggle_click)
    cc_peak_listbox.bind("<<ListboxSelect>>", handlers._on_cc_peak_selection)
    cc_peak_listbox.bind("<Control-Up>", lambda event: _listbox_control_key(event, -1))
    cc_peak_listbox.bind("<Control-Down>", lambda event: _listbox_control_key(event, 1))
    cc_peak_listbox.bind("<Control-space>", _listbox_control_key)
    cc_role_combos: dict[str, ttk.Combobox] = {}
    for role_row, (key, label) in enumerate((("lower_cc", "Pair: lower"), ("upper_cc", "Pair: upper"), ("cn_nuisance", "CN (opt.)")), start=1):
        ttk.Label(cc_roles_frame, text=label, style="Label.TLabel").grid(row=role_row, column=1, sticky="w", padx=(0, 4), pady=1)
        combo = ttk.Combobox(cc_roles_frame, textvariable=handlers.cc_role_display_vars[key], state="disabled", width=16)
        combo.grid(row=role_row, column=2, sticky="ew", pady=1)
        combo.bind("<<ComboboxSelected>>", lambda _event, role=key: handlers._on_cc_role_display_changed(role))
        cc_role_combos[key] = combo
    cc_role_summary_label = ttk.Label(cc_roles_frame, textvariable=handlers.cc_role_summary_var, style="Muted.TLabel", wraplength=330, justify="left")
    cc_role_summary_label.grid_remove()
    cc_role_error_label = ttk.Label(cc_roles_frame, textvariable=handlers.cc_role_error_var, style="Muted.TLabel", wraplength=330, justify="left")
    cc_role_error_label.grid(row=4, column=0, columnspan=3, sticky="ew", pady=(2, 0))

    cc_action_strip = ttk.LabelFrame(frame, text="  CURRENT TASK  ", style="Card.TLabelframe")
    cc_action_strip.grid(row=3, column=0, columnspan=2, sticky="ew", pady=(5, 0))
    for action_column in range(6):
        cc_action_strip.columnconfigure(action_column, weight=1 if action_column == 2 else 0)

    setup_scrollbar = ttk.Scrollbar(setup_shell, command=setup_canvas.yview)
    setup_scrollbar.grid(row=0, column=1, sticky="ns")
    setup_canvas.configure(yscrollcommand=setup_scrollbar.set)
    setup_content = ttk.Frame(setup_canvas, style="Card.TFrame")
    setup_content.columnconfigure(0, weight=1)
    setup_window = setup_canvas.create_window((0, 0), window=setup_content, anchor="nw")
    setup = ttk.LabelFrame(setup_content, text="  ANALYSIS SETUP  ", style="Card.TLabelframe")
    setup.grid(row=0, column=0, sticky="ew")
    setup.columnconfigure(0, weight=1)
    setup.columnconfigure(1, weight=1)
    controls_host = ttk.Frame(setup_content, style="Card.TFrame")
    controls_host.grid(row=1, column=0, sticky="ew", pady=(6, 0))
    controls_host.columnconfigure(0, weight=1)
    setup_content.bind(
        "<Configure>",
        lambda _event: setup_canvas.configure(scrollregion=setup_canvas.bbox("all")),
        add="+",
    )
    setup_canvas.bind(
        "<Configure>",
        lambda event: setup_canvas.itemconfigure(setup_window, width=max(1, event.width)),
        add="+",
    )

    def in_setup(widget: tk.Misc) -> bool:
        while widget is not None:
            if widget is setup_content:
                return True
            widget = getattr(widget, "master", None)
        return False

    def scroll_setup(event: tk.Event[tk.Misc]) -> str | None:
        if not in_setup(event.widget):
            return None
        setup_canvas.yview_scroll(-int(event.delta / 120), "units")
        return "break"

    def reveal_setup_focus(event: tk.Event[tk.Misc]) -> None:
        reveal_focused_widget(event.widget, setup_canvas, setup_content)

    frame.winfo_toplevel().bind("<MouseWheel>", scroll_setup, add="+")
    frame.winfo_toplevel().bind("<FocusIn>", reveal_setup_focus, add="+")

    guided_button = ttk.Radiobutton(
        cc_task_bar,
        text="Guided",
        variable=state.ui_mode_var,
        value="basic",
        style="Choice.TRadiobutton",
    )
    guided_button.grid(row=0, column=3, sticky="e", padx=(8, 4))
    advanced_button = ttk.Radiobutton(
        cc_task_bar,
        text="Advanced",
        variable=state.ui_mode_var,
        value="advanced",
        style="Choice.TRadiobutton",
    )
    advanced_button.grid(row=0, column=4, sticky="e")

    chips = ttk.Frame(setup, style="Card.TFrame")
    chips.grid(row=7, column=0, columnspan=2, sticky="ew", pady=(2, 10))
    profile_chip = ttk.Label(
        chips,
        textvariable=state.workflow.profile_display_var,
        style="Chip.TLabel",
    )
    profile_chip.pack(side="left", padx=(0, 6))
    draft_chip = ttk.Label(
        chips,
        textvariable=state.workflow.draft_status_var,
        style="Chip.TLabel",
    )
    draft_chip.pack(side="left")

    intake_frame = ttk.Frame(setup, style="Card.TFrame")
    intake_frame.grid(row=8, column=0, columnspan=2, sticky="ew", pady=(0, 8))
    intake_frame.columnconfigure(0, weight=1)
    intake_frame.columnconfigure(1, weight=1)
    profile_import_button = ttk.Button(
        intake_frame,
        text="Load profile…",
        command=handlers.load_acquisition_profile,
        style="Quiet.TButton",
    )
    profile_import_button.grid(row=0, column=0, sticky="ew", padx=(0, 4))
    plan_import_button = ttk.Button(
        intake_frame,
        text="Load plan…",
        command=handlers.load_analysis_plan,
        style="Quiet.TButton",
    )
    plan_import_button.grid(row=0, column=1, sticky="ew", padx=(4, 0))
    loaded_plan_chip = ttk.Label(
        intake_frame,
        textvariable=state.workflow.loaded_plan_var,
        style="Chip.TLabel",
        anchor="w",
    )
    loaded_plan_chip.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(6, 0))

    manual_bounds_label = ttk.Label(
        setup,
        text="Manual region override (cm⁻¹) · optional · e.g. 2210, 2250",
        style="Label.TLabel",
        justify="left",
    )
    manual_bounds_label.grid(row=9, column=0, columnspan=2, sticky="w")
    manual_bounds_entry = ttk.Entry(setup, textvariable=state.workflow.manual_bounds_var)
    manual_bounds_entry.grid(
        row=10, column=0, columnspan=2, sticky="ew", pady=(3, 3)
    )

    cc_settings_frame = ttk.LabelFrame(
        cc_normal_body,
        text="  CALIBRATION  ",
        style="Card.TLabelframe",
        padding=(8, 4),
    )
    cc_settings_frame.grid(row=3, column=0, sticky="ew")
    cc_settings_frame.columnconfigure(1, weight=1)
    cc_settings_frame.columnconfigure(3, weight=1)
    ttk.Label(
        cc_settings_frame,
        text="Gaussian σ (cm⁻¹)",
        style="Label.TLabel",
    ).grid(row=0, column=0, sticky="w", padx=(0, 8), pady=2)
    cc_instrument_sigma_entry = ttk.Entry(
        cc_settings_frame,
        textvariable=handlers.cc_instrument_sigma_var,
        width=6,
    )
    cc_instrument_sigma_entry.grid(row=0, column=1, sticky="ew", pady=2)
    ttk.Label(
        cc_settings_frame,
        text="Noise σ (counts)",
        style="Label.TLabel",
    ).grid(row=0, column=2, sticky="w", padx=(8, 8), pady=2)
    cc_noise_sigma_entry = ttk.Entry(
        cc_settings_frame,
        textvariable=handlers.cc_noise_sigma_var,
        width=6,
    )
    cc_noise_sigma_entry.grid(row=0, column=3, sticky="ew", pady=2)
    ttk.Label(
        cc_settings_frame, textvariable=handlers.cc_noise_estimate_var,
        style="Muted.TLabel", wraplength=330, justify="left",
    ).grid(row=6, column=0, columnspan=4, sticky="ew", pady=(2, 0))
    cc_policy_toggle_button = ttk.Button(
        cc_settings_frame, text="Show numerical policy", command=handlers.toggle_cc_policy,
        style="Quiet.TButton",
    )
    cc_policy_toggle_button.grid(row=2, column=0, sticky="ew", padx=(0, 8), pady=(3, 0))
    cc_policy_frame = ttk.Frame(cc_settings_frame, style="Card.TFrame")
    cc_policy_frame.columnconfigure(0, weight=1)
    cc_advanced_settings_entry = ttk.Entry(cc_policy_frame, textvariable=handlers.cc_advanced_settings_var)
    cc_advanced_settings_entry.grid(row=0, column=0, sticky="ew")
    cc_settings_error_label = ttk.Label(cc_settings_frame, textvariable=handlers.cc_settings_error_var, style="Muted.TLabel", wraplength=330, justify="left")
    cc_settings_error_label.grid(row=4, column=0, columnspan=4, sticky="ew", pady=(3, 0))
    cc_input_summary_label = ttk.Label(cc_settings_frame, textvariable=handlers.cc_readiness_var, style="Muted.TLabel", wraplength=330, justify="left")
    cc_input_summary_label.grid(row=5, column=0, columnspan=4, sticky="ew", pady=(2, 0))
    cc_policy_toggle_button.grid_remove()
    cc_policy_frame.grid_remove()

    responsive_setup = {"stacked": False}

    def layout_setup_details(event: tk.Event[ttk.LabelFrame]) -> None:
        available = max(180, event.width - 24)
        manual_bounds_label.configure(wraplength=available)
        stacked = event.width < 360
        if responsive_setup["stacked"] == stacked:
            return
        responsive_setup["stacked"] = stacked
        profile_chip.pack_forget()
        draft_chip.pack_forget()
        if stacked:
            profile_chip.pack(anchor="w", padx=(0, 6), pady=(0, 3))
            draft_chip.pack(anchor="w")
        else:
            profile_chip.pack(side="left", padx=(0, 6))
            draft_chip.pack(side="left")

    setup.bind("<Configure>", layout_setup_details, add="+")

    workspace_notebook = ttk.Notebook(frame, style="Evidence.TNotebook")
    workspace_notebook.grid(row=1, column=1, sticky="nsew", padx=(5, 0))
    analysis_host = ttk.Frame(workspace_notebook, style="Card.TFrame")
    analysis_host.columnconfigure(0, weight=1)
    analysis_host.rowconfigure(1, weight=1)
    fitting_frame = ttk.LabelFrame(
        analysis_host, text="  FITTING  ", padding=(9, 5), style="Card.TLabelframe",
    )
    fitting_frame.grid(row=0, column=0, sticky="ew", pady=(0, 5))
    fitting_frame.columnconfigure(1, weight=1)
    ttk.Label(fitting_frame, text="Final-fit effort", style="Label.TLabel").grid(
        row=0, column=0, sticky="w", padx=(0, 8),
    )
    if state.fit_effort_var is None:
        state.fit_effort_var = tk.StringVar(fitting_frame, "accurate")
    if state.fit_summary_var is None:
        state.fit_summary_var = tk.StringVar(fitting_frame, "")
    fit_effort_combo = ttk.Combobox(
        fitting_frame, textvariable=state.fit_effort_var,
        values=tuple(getattr(handlers.core, "NIR_SPEED_PROFILES", {})),
        state="readonly", width=13,
    )
    fit_effort_combo.grid(row=0, column=1, sticky="w")
    fit_effort_combo.bind("<<ComboboxSelected>>", handlers._on_fit_effort_changed)
    fit_summary_label = ttk.Label(
        fitting_frame, textvariable=state.fit_summary_var,
        style="Muted.TLabel", justify="left", wraplength=540,
    )
    fit_summary_label.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(4, 0))
    fitting_frame.bind(
        "<Configure>",
        lambda event: fit_summary_label.configure(wraplength=max(180, event.width - 22)),
        add="+",
    )
    decision_host = ttk.Frame(workspace_notebook, style="Card.TFrame")
    decision_host.columnconfigure(0, weight=1)
    decision_host.rowconfigure(0, weight=1)
    source_qc_host = ttk.Frame(workspace_notebook, style="Card.TFrame")
    source_qc_host.columnconfigure(0, weight=1)
    source_qc_host.rowconfigure(0, weight=1)
    workspace_notebook.add(analysis_host, text="Analysis evidence")
    workspace_notebook.add(decision_host, text="Decision record")
    workspace_notebook.add(source_qc_host, text="Source & QC")

    source_qc = ttk.LabelFrame(
        source_qc_host,
        text="  05 / SOURCE & QC  ",
        style="Card.TLabelframe",
    )
    source_qc.grid(row=0, column=0, sticky="nsew")
    source_qc.columnconfigure(0, weight=1)
    source_qc.columnconfigure(1, weight=2)
    source_qc.rowconfigure(2, weight=1)
    ttk.Label(
        source_qc,
        textvariable=state.workflow.source_qc_summary_var,
        style="Muted.TLabel",
        wraplength=620,
        justify="left",
    ).grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 8))
    ttk.Label(source_qc, text="ADMITTED SOURCES", style="Label.TLabel").grid(
        row=1, column=0, columnspan=2, sticky="w"
    )
    admission_frame = tk.Frame(
        source_qc,
        background=COLORS["border"],
        padx=1,
        pady=1,
    )
    admission_frame.grid(row=2, column=0, columnspan=2, sticky="nsew", pady=(3, 8))
    admission_frame.columnconfigure(0, weight=1)
    admission_frame.rowconfigure(0, weight=1)
    source_admission_listbox = tk.Listbox(
        admission_frame,
        selectmode=tk.SINGLE,
        exportselection=False,
        height=5,
        background=COLORS["white"],
        foreground=COLORS["ink"],
        selectbackground=COLORS["accent"],
        selectforeground=COLORS["white"],
        disabledforeground=COLORS["disabled"],
        font=("Cascadia Mono", 8),
        borderwidth=0,
        highlightthickness=0,
        activestyle="dotbox",
        takefocus=True,
    )
    source_admission_listbox.grid(row=0, column=0, sticky="nsew")
    admission_scrollbar = ttk.Scrollbar(
        admission_frame,
        orient="vertical",
        command=source_admission_listbox.yview,
    )
    admission_scrollbar.grid(row=0, column=1, sticky="ns")
    admission_xscrollbar = ttk.Scrollbar(
        admission_frame,
        orient="horizontal",
        command=source_admission_listbox.xview,
    )
    admission_xscrollbar.grid(row=1, column=0, sticky="ew")
    source_admission_listbox.configure(
        yscrollcommand=admission_scrollbar.set,
        xscrollcommand=admission_xscrollbar.set,
    )

    ttk.Label(source_qc, text="ACQUISITION CONDITIONS", style="Label.TLabel").grid(
        row=3, column=0, columnspan=2, sticky="w", pady=(0, 3)
    )
    source_condition_labels: dict[str, ttk.Label] = {}
    for index, (field, label_text) in enumerate(SOURCE_CONDITION_FIELDS):
        ttk.Label(source_qc, text=label_text, style="Body.TLabel").grid(
            row=4 + index, column=0, sticky="w", pady=1
        )
        value_label = ttk.Label(
            source_qc,
            text=NOT_RECORDED_TEXT,
            style="Evidence.TLabel",
            anchor="w",
            padding=(8, 2),
        )
        value_label.grid(row=4 + index, column=1, sticky="ew", pady=1)
        source_condition_labels[field] = value_label
    conditions_end = 4 + len(SOURCE_CONDITION_FIELDS)
    source_conflict_label = ttk.Label(
        source_qc,
        text="",
        style="Muted.TLabel",
        wraplength=620,
        justify="left",
    )
    source_conflict_label.grid(
        row=conditions_end, column=0, columnspan=2, sticky="w", pady=(8, 0)
    )
    source_missing_label = ttk.Label(
        source_qc,
        text="",
        style="Muted.TLabel",
        wraplength=620,
        justify="left",
    )
    source_missing_label.grid(
        row=conditions_end + 1, column=0, columnspan=2, sticky="w", pady=(2, 0)
    )
    source_qc.bind(
        "<Configure>",
        lambda event: [
            widget.configure(wraplength=max(200, event.width - 28))
            for widget in (source_conflict_label, source_missing_label)
        ],
        add="+",
    )

    spots = ttk.LabelFrame(setup_content, text="  RAW SPOT COMBINATION  ", style="Card.TLabelframe")
    spots.grid(row=2, column=0, sticky="ew", pady=(6, 0))
    spots.columnconfigure(0, weight=1)
    # Raw spot combination is a separate task from peak curation, and expanded it
    # asks for more height than the whole control column has.  It opens on demand
    # so the candidate list keeps the room the staged workflow actually needs.
    spot_body = ttk.Frame(spots)
    spot_body.grid(row=1, column=0, sticky="ew")
    spot_body.columnconfigure(0, weight=1)
    spot_toggle_button = ttk.Button(spots, text="Raw spot combination", style="Quiet.TButton")
    spot_toggle_button.grid(row=0, column=0, sticky="ew")

    def _toggle_spot_body() -> None:
        if spot_body.winfo_manager():
            spot_body.grid_remove()
            spot_toggle_button.configure(text="Raw spot combination")
        else:
            spot_body.grid()
            spot_toggle_button.configure(text="Hide raw spot combination")

    spot_toggle_button.configure(command=_toggle_spot_body)
    load_spots_button = ttk.Button(spot_body, text="Load spots", command=handlers.load_spots)
    load_spots_button.grid(row=0, column=0, sticky="ew")
    ttk.Label(spot_body, text="Cohort / parent folder (one experiment)", style="Muted.TLabel").grid(row=1, column=0, sticky="w")
    spot_cohort_combo = ttk.Combobox(spot_body, textvariable=state.workflow.spot_cohort_var, state="readonly")
    spot_cohort_combo.grid(row=2, column=0, sticky="ew")
    spot_cohort_combo.bind("<<ComboboxSelected>>", handlers._refresh_spot_list)
    spot_listbox = tk.Listbox(spot_body, selectmode=tk.EXTENDED, exportselection=False, height=5)
    spot_listbox.grid(row=3, column=0, sticky="ew")
    spot_listbox.bind("<<ListboxSelect>>", handlers._on_spot_selection)
    spot_listbox.bind("<Button-1>", _listbox_toggle_click)
    spot_listbox.bind("<Control-Up>", lambda event: _listbox_control_key(event, -1))
    spot_listbox.bind("<Control-Down>", lambda event: _listbox_control_key(event, 1))
    spot_listbox.bind("<Control-space>", _listbox_control_key)
    spot_xscroll = ttk.Scrollbar(spot_body, orient="horizontal", command=spot_listbox.xview)
    spot_xscroll.grid(row=4, column=0, sticky="ew")
    spot_listbox.configure(xscrollcommand=spot_xscroll.set)
    spot_modes = ttk.Frame(spot_body)
    spot_modes.grid(row=5, column=0, sticky="ew")
    spot_controls = [load_spots_button, spot_listbox]
    for mode in ("sum", "mean"):
        radio = ttk.Radiobutton(spot_modes, text=mode.title(), variable=state.workflow.spot_mode_var, value=mode)
        radio.pack(side="left")
        spot_controls.append(radio)
    for index, (label, callback) in enumerate((
        ("Combine", handlers.combine_selected_spots),
        ("Clear", handlers.clear_spot_combination),
        ("Preview selected combination", handlers.preview_spot_combination),
        ("Preview raw full-total sum", handlers.preview_total_spot_sum),
        ("Export raw full-total sum...", handlers.save_total_spot_sum),
    )):
        button = ttk.Button(spot_body, text=label, command=callback)
        button.grid(row=6 + index, column=0, sticky="ew", pady=2)
        spot_controls.append(button)
    # A committed combination is an analysis input, so its state stays on the card
    # even while the editor is closed rather than disappearing with the controls.
    spot_status_label = ttk.Label(spots, textvariable=state.workflow.spot_status_var, wraplength=320, style="Muted.TLabel")
    spot_status_label.grid(row=2, column=0, sticky="ew")
    spot_body.grid_remove()

    decision = ttk.LabelFrame(
        decision_host,
        text="  04 / DECISION RECORD  ",
        style="Card.TLabelframe",
    )
    decision.grid(row=0, column=0, sticky="nsew")
    decision.columnconfigure(0, weight=2)
    decision.columnconfigure(1, weight=3)

    ttk.Label(decision, text="Region", style="Label.TLabel").grid(
        row=0, column=0, sticky="w", padx=(0, 8)
    )
    ttk.Label(decision, text="Selected model", style="Label.TLabel").grid(
        row=0, column=1, sticky="w"
    )
    decision_region_combo = ttk.Combobox(
        decision,
        textvariable=state.workflow.decision_region_var,
        state="readonly",
        width=20,
    )
    decision_region_combo.grid(row=1, column=0, sticky="ew", padx=(0, 8), pady=(3, 8))
    ttk.Label(
        decision,
        textvariable=state.workflow.decision_choice_var,
        style="Chip.TLabel",
        anchor="w",
    ).grid(row=1, column=1, sticky="ew", pady=(3, 8))
    ttk.Label(
        decision,
        text="Fitting model",
        style="Label.TLabel",
    ).grid(
        row=2, column=0, columnspan=2, sticky="w"
    )
    decision_choice_check_frame = ttk.Frame(decision, style="Surface.TFrame")
    decision_choice_check_frame.grid(
        row=3, column=0, columnspan=2, sticky="ew", pady=(3, 8)
    )
    ttk.Label(decision, text="MODEL EVIDENCE", style="Label.TLabel").grid(
        row=4, column=0, columnspan=2, sticky="w"
    )
    ttk.Label(
        decision,
        textvariable=state.workflow.decision_evidence_var,
        style="Body.TLabel",
        padding=(8, 4),
        wraplength=650,
        justify="left",
        anchor="nw",
    ).grid(row=5, column=0, columnspan=2, sticky="nsew", pady=(4, 0))
    decision.rowconfigure(5, weight=1)

    responsive_options = {"compact": False}

    def layout_options(event: tk.Event[ttk.Frame]) -> None:
        compact = _is_compact_width(event.width)
        if responsive_options["compact"] == compact:
            return
        responsive_options["compact"] = compact
        setup_shell.grid_forget()
        workspace_notebook.grid_forget()
        if compact:
            frame.columnconfigure(0, weight=1, minsize=0, uniform="")
            frame.columnconfigure(1, weight=0, uniform="")
            frame.rowconfigure(0, weight=0)
            frame.rowconfigure(1, weight=0)
            frame.rowconfigure(2, weight=1)
            setup_shell.grid(row=1, column=0, sticky="ew", pady=(0, 5))
            workspace_notebook.grid(row=2, column=0, sticky="nsew")
        else:
            frame.columnconfigure(0, weight=0, minsize=460, uniform="")
            frame.columnconfigure(1, weight=1, uniform="")
            frame.rowconfigure(0, weight=0)
            frame.rowconfigure(1, weight=1)
            frame.rowconfigure(2, weight=0)
            setup_shell.grid(row=1, column=0, sticky="nsew", padx=(0, 5))
            workspace_notebook.grid(row=1, column=1, sticky="nsew", padx=(5, 0))

    frame.bind("<Configure>", layout_options, add="+")
    return OptionsWidgets(
        frame=frame,
        analysis_host=analysis_host,
        fitting_frame=fitting_frame,
        fit_effort_combo=fit_effort_combo,
        controls_host=controls_host,
        setup_canvas=setup_canvas,
        setup_scrollbar=setup_scrollbar,
        setup_frame=setup,
        spots_frame=spots,
        potential_body=potential_shell,
        potential_widgets=PotentialResponseWidgets(
            frame=potential_shell,
            source_entry=potential_source_entry,
            choose_source_button=potential_choose_source_button,
            metadata_json_entry=potential_metadata_json_entry,
            metadata_file_entry=potential_metadata_file_entry,
            choose_metadata_file_button=potential_choose_metadata_file_button,
            use_loaded_button=potential_use_loaded_button,
            review_button=potential_review_button,
            candidate_listbox=potential_candidate_listbox,
            role_combos=potential_role_combos,
            bounds_entries=potential_bounds_entries,
            confirmed_entries=potential_confirmed_entries,
            confirm_checks=potential_confirm_checks,
            settings_entries=potential_settings_entries,
            models_entry=potential_models_entry,
            advanced_json_entry=potential_advanced_json_entry,
            background_combo=potential_background_combo,
            noise_model_combo=potential_noise_model_combo,
            import_settings_button=potential_import_settings_button,
            bootstrap_replicates_entry=potential_bootstrap_replicates_entry,
            bootstrap_block_size_entry=potential_bootstrap_block_size_entry,
            bootstrap_shared_check=potential_bootstrap_shared_check,
            bootstrap_model_combo=potential_bootstrap_model_combo,
            validate_button=potential_validate_button,
            summary_label=potential_summary_label,
            status_label=potential_status_label,
            error_label=potential_error_label,
            focus_controls=(
                potential_source_entry, potential_choose_source_button,
                potential_metadata_json_entry, potential_metadata_file_entry,
                potential_choose_metadata_file_button, potential_use_loaded_button, potential_review_button,
                potential_candidate_listbox, *potential_role_combos.values(),
                *potential_confirmed_entries.values(), *potential_settings_entries.values(),
                potential_models_entry, potential_background_combo, potential_noise_model_combo,
                potential_advanced_json_entry, potential_import_settings_button,
                potential_bootstrap_replicates_entry, potential_bootstrap_block_size_entry,
                potential_bootstrap_shared_check, potential_validate_button,
            ),
        ),
        workspace_notebook=workspace_notebook,
        analysis_type_buttons=(nir_button, uvvis_button),
        analysis_mode_buttons=(peak_mode_button, cc_mode_button, potential_mode_button),
        mode_buttons=(guided_button, advanced_button),
        cc_settings_frame=cc_settings_frame,
        cc_instrument_sigma_entry=cc_instrument_sigma_entry,
        cc_noise_sigma_entry=cc_noise_sigma_entry,
        cc_advanced_settings_entry=cc_advanced_settings_entry,
        cc_input_summary_label=cc_input_summary_label,
        cc_task_bar=cc_task_bar,
        cc_normal_body=cc_normal_body,
        cc_peak_editor=cc_peak_editor,
        cc_raw_frame=cc_raw_frame,
        cc_raw_summary_label=cc_raw_summary_label,
        cc_load_spots_button=cc_load_spots_button,
        cc_cohort_combo=cc_cohort_combo,
        cc_spot_combo=cc_spot_combo,
        cc_confirmed_frame=cc_confirmed_frame,
        cc_confirmed_label=cc_confirmed_label,
        cc_edit_peaks_button=cc_edit_peaks_button,
        cc_return_button=cc_return_button,
        cc_policy_toggle_button=cc_policy_toggle_button,
        cc_policy_frame=cc_policy_frame,
        cc_raw_error_label=cc_raw_error_label,
        cc_role_error_label=cc_role_error_label,
        cc_role_combos=cc_role_combos,
        cc_role_summary_label=cc_role_summary_label,
        cc_peak_listbox=cc_peak_listbox,
        cc_settings_error_label=cc_settings_error_label,
        cc_action_strip=cc_action_strip,
        decision_region_combo=decision_region_combo,
        decision_choice_check_frame=decision_choice_check_frame,
        intake_frame=intake_frame,
        profile_import_button=profile_import_button,
        plan_import_button=plan_import_button,
        loaded_plan_chip=loaded_plan_chip,
        source_qc_host=source_qc_host,
        source_admission_listbox=source_admission_listbox,
        source_admission_xscroll=admission_xscrollbar,
        source_condition_labels=source_condition_labels,
        source_conflict_label=source_conflict_label,
        source_missing_label=source_missing_label,
        spot_body=spot_body,
        spot_status_label=spot_status_label,
        spot_toggle_button=spot_toggle_button,
        spot_cohort_combo=spot_cohort_combo,
        spot_listbox=spot_listbox,
        spot_controls=tuple(spot_controls),
        setup_focus_controls=(
            profile_import_button,
            plan_import_button,
            manual_bounds_entry,
            cc_load_spots_button,
            cc_cohort_combo,
            cc_spot_combo,
            cc_edit_peaks_button,
            cc_peak_listbox,
            *cc_role_combos.values(),
            cc_instrument_sigma_entry,
            cc_noise_sigma_entry,
            cc_policy_toggle_button,
            cc_advanced_settings_entry,
            spot_cohort_combo,
            *spot_controls,
            potential_source_entry, potential_choose_source_button,
            potential_metadata_json_entry, potential_metadata_file_entry,
            potential_choose_metadata_file_button, potential_use_loaded_button, potential_review_button,
            potential_candidate_listbox, *potential_role_combos.values(),
            *potential_confirmed_entries.values(), *potential_settings_entries.values(),
            potential_models_entry, potential_background_combo, potential_noise_model_combo,
            potential_advanced_json_entry, potential_import_settings_button,
            potential_bootstrap_replicates_entry, potential_bootstrap_block_size_entry,
            potential_bootstrap_shared_check, potential_validate_button,
        ),
    )


def build_controls_frame(parent: ttk.Frame, state: GuiState, handlers: Any) -> ControlsWidgets:
    frame = ttk.Frame(parent, style="Canvas.TFrame")
    frame.grid(row=4, column=0, sticky="nsew", pady=(0, 8))
    frame.columnconfigure(0, weight=4, uniform="actions")
    frame.columnconfigure(1, weight=6, uniform="actions")

    advanced_frame = ttk.LabelFrame(
        frame,
        text="  ADVANCED PROFILE OVERRIDES  ",
        style="Card.TLabelframe",
    )
    advanced_frame.grid(
        row=0,
        column=0,
        columnspan=2,
        sticky="ew",
        pady=(0, 8),
    )
    advanced_frame.columnconfigure(0, weight=1)
    advanced_entry = ttk.Entry(
        advanced_frame,
        textvariable=state.workflow.advanced_overrides_var,
    )
    advanced_entry.grid(row=0, column=0, sticky="ew", padx=(0, 8))
    advanced_apply_button = ttk.Button(
        advanced_frame,
        text="Apply JSON profile",
        command=handlers.apply_advanced_overrides,
        style="Secondary.TButton",
    )
    advanced_apply_button.grid(row=0, column=1, sticky="e")
    ttk.Label(
        advanced_frame,
        text="Only acquisition-profile fields are accepted. Applying changes invalidates the current draft.",
        style="Muted.TLabel",
    ).grid(row=1, column=0, columnspan=2, sticky="w", pady=(6, 0))

    candidates = ttk.LabelFrame(
        frame,
        text="  02 / CANDIDATE REGIONS  ",
        style="Card.TLabelframe",
    )
    candidates.grid(row=1, column=0, sticky="nsew", padx=(0, 5))
    candidates.columnconfigure(0, weight=1)
    candidates.rowconfigure(1, weight=1)
    ttk.Label(
        candidates,
        text="Review before including",
        style="Title.TLabel",
    ).grid(row=0, column=0, sticky="w", pady=(0, 7))
    ttk.Button(
        candidates,
        name="support_details",
        text="Support details",
        command=handlers.show_candidate_support,
        style="Quiet.TButton",
    ).grid(row=0, column=1, sticky="e", pady=(0, 7))

    list_frame = tk.Frame(
        candidates,
        background=COLORS["border"],
        padx=1,
        pady=1,
    )
    list_frame.grid(row=1, column=0, columnspan=2, sticky="nsew")
    list_frame.columnconfigure(0, weight=1)
    list_frame.rowconfigure(0, weight=1)
    candidate_listbox = tk.Listbox(
        list_frame,
        selectmode=tk.EXTENDED,
        exportselection=False,
        height=3,
        background=COLORS["white"],
        foreground=COLORS["ink"],
        selectbackground=COLORS["accent"],
        selectforeground=COLORS["white"],
        disabledforeground=COLORS["disabled"],
        font=("Cascadia Mono", 9),
        borderwidth=0,
        highlightthickness=0,
        activestyle="dotbox",
    )
    candidate_listbox.grid(row=0, column=0, sticky="nsew")
    candidate_listbox.bind("<Control-Up>", lambda event: _listbox_control_key(event, -1))
    candidate_listbox.bind("<Control-Down>", lambda event: _listbox_control_key(event, 1))
    candidate_listbox.bind("<Control-space>", _listbox_control_key)
    scrollbar = ttk.Scrollbar(
        list_frame,
        orient="vertical",
        command=candidate_listbox.yview,
    )
    scrollbar.grid(row=0, column=1, sticky="ns")
    candidate_listbox.configure(yscrollcommand=scrollbar.set)
    x_scrollbar = ttk.Scrollbar(
        list_frame, orient="horizontal", command=candidate_listbox.xview,
    )
    x_scrollbar.grid(row=1, column=0, sticky="ew")
    candidate_listbox.configure(xscrollcommand=x_scrollbar.set)

    candidate_hint_label = ttk.Label(
        candidates,
        text="No candidates yet — use Discover spectra.",
        style="Muted.TLabel",
        wraplength=380,
    )
    candidate_hint_label.grid(
        row=2,
        column=0,
        columnspan=2,
        sticky="w",
        pady=(6, 5),
    )
    candidates.bind(
        "<Configure>",
        lambda event: candidate_hint_label.configure(
            wraplength=max(160, event.width - 28)
        ),
        add="+",
    )
    merged_label = ttk.Label(
        candidates,
        text="MULTI-PEAK GROUPS · select one to undo",
        style="Label.TLabel",
    )
    merged_label.grid(row=3, column=0, columnspan=2, sticky="w", pady=(1, 3))
    merged_listbox = tk.Listbox(
        candidates,
        selectmode=tk.SINGLE,
        exportselection=False,
        height=2,
        background=COLORS["accent_soft"],
        foreground=COLORS["ink"],
        selectbackground=COLORS["accent_dark"],
        selectforeground=COLORS["white"],
        font=("Cascadia Mono", 8),
        borderwidth=0,
        highlightthickness=1,
        highlightbackground=COLORS["border"],
        activestyle="none",
    )
    merged_listbox.grid(
        row=4,
        column=0,
        columnspan=2,
        sticky="ew",
        pady=(0, 5),
    )
    candidate_buttons = ttk.Frame(candidates, style="Card.TFrame")
    candidate_buttons.grid(row=5, column=0, columnspan=2, sticky="ew")
    for column in range(4):
        candidate_buttons.columnconfigure(column, weight=1)
    select_candidate_button = ttk.Button(
        candidate_buttons,
        text="Include",
        command=lambda: handlers.select_candidates(candidate_listbox),
        style="Quiet.TButton",
    )
    select_candidate_button.grid(row=0, column=0, sticky="ew", padx=(0, 2))
    deselect_candidate_button = ttk.Button(
        candidate_buttons,
        text="Exclude",
        command=lambda: handlers.deselect_candidates(candidate_listbox),
        style="Quiet.TButton",
    )
    deselect_candidate_button.grid(row=0, column=1, sticky="ew", padx=2)
    merge_candidate_button = ttk.Button(
        candidate_buttons,
        text="Group peaks",
        command=lambda: handlers.merge_selected_candidates(candidate_listbox),
        style="Quiet.TButton",
    )
    merge_candidate_button.grid(row=0, column=2, sticky="ew", padx=2)
    clear_merge_button = ttk.Button(
        candidate_buttons,
        text="Unmerge",
        command=lambda: handlers.unmerge_candidates(merged_listbox),
        style="Quiet.TButton",
    )
    clear_merge_button.grid(row=0, column=3, sticky="ew", padx=(2, 0))

    cc_roles_frame = handlers.options.cc_role_combos["lower_cc"].master
    cc_role_combos = handlers.options.cc_role_combos
    cc_role_summary_label = handlers.options.cc_role_summary_label
    cc_return_button = ttk.Button(
        candidates, text="Return to CC setup", command=handlers.show_cc_setup,
        style="Quiet.TButton",
    )
    cc_return_button.grid(row=6, column=0, columnspan=2, sticky="ew", pady=(7, 0))

    responsive_candidate_buttons = {"compact": False}

    def layout_candidate_buttons(event: tk.Event[ttk.Frame]) -> None:
        compact = event.width < 480
        if responsive_candidate_buttons["compact"] == compact:
            return
        responsive_candidate_buttons["compact"] = compact
        candidate_controls = (
            select_candidate_button,
            deselect_candidate_button,
            merge_candidate_button,
            clear_merge_button,
        )
        for button in candidate_controls:
            button.grid_forget()
        for index, button in enumerate(candidate_controls):
            column = index % (2 if compact else 4)
            button.grid(
                row=index // (2 if compact else 4),
                column=column,
                sticky="ew",
                padx=(0 if column == 0 else 3, 0),
                pady=(0, 3) if compact else 0,
            )

    candidate_buttons.bind("<Configure>", layout_candidate_buttons, add="+")

    actions = handlers.options.cc_action_strip
    for column in range(3):
        actions.columnconfigure(column, weight=1)
    action_hint_label = ttk.Label(
        actions,
        text="Discover candidate regions from the selected spectra folder.",
        style="Muted.TLabel",
        wraplength=620,
    )
    action_hint_label.grid(row=1, column=0, columnspan=3, sticky="w", pady=(2, 9))

    action_specs: tuple[tuple[str, Callable[[], Any]], ...] = (
        ("1  Discover spectra", handlers.discover),
        ("2  Confirm regions", handlers.select_regions),
        ("3  Assess global models", handlers.assess),
        ("Iterative refit (same range)", handlers.refit_and_reassess),
        ("Widen range & reassess", handlers.widen_and_reassess),
        ("4  Save decision", handlers.save_decision),
        ("5  Run final analysis", handlers.run_final),
        ("Save resolved result…", handlers.save_export),
    )
    buttons: list[ttk.Button] = []
    for index, (label, callback) in enumerate(action_specs):
        button = ttk.Button(
            actions,
            text=label,
            command=callback,
            style="Secondary.TButton",
        )
        button.grid(
            row=2 + index // 3,
            column=index % 3,
            sticky="ew",
            padx=(0 if index % 3 == 0 else 4, 0),
            pady=(0, 6),
        )
        buttons.append(button)
    cancel_button = ttk.Button(
        actions,
        text="Cancel operation",
        command=handlers.cancel,
        style="Danger.TButton",
    )

    action_buttons = (*buttons, cancel_button)
    def layout_action_buttons(column_count: int) -> None:
        for button in action_buttons:
            button.grid_forget()
        if column_count in {1, 2}:
            if column_count == 1:
                positions = tuple((2 + index, 0, 1) for index in range(9))
            else:
                positions = (
                    (2, 0, 1),
                    (2, 1, 1),
                    (3, 0, 2),
                    (4, 0, 1),
                    (4, 1, 1),
                    (5, 0, 1),
                    (5, 1, 1),
                    (6, 0, 2),
                    (7, 0, 2),
                )
            for button, (row, column, columnspan) in zip(
                action_buttons, positions, strict=True
            ):
                button.grid(
                    row=row,
                    column=column,
                    columnspan=columnspan,
                    sticky="ew",
                    padx=(0 if column == 0 else 4, 0),
                    pady=(0, 5),
                )
            return
        for index, button in enumerate(action_buttons):
            column = index % column_count
            button.grid(
                row=2 + index // column_count,
                column=column,
                columnspan=1,
                sticky="ew",
                padx=(0 if column == 0 else 4, 0),
                pady=(0, 6),
            )

    layout_action_buttons(3)
    layout_signature: tuple[bool, bool, int | str] | None = None
    def layout_actions(event: tk.Event[ttk.LabelFrame]) -> None:
        nonlocal layout_signature
        cc_mode = bool(handlers._is_cc_mode())
        potential_mode = bool(getattr(handlers, "_is_potential_response_mode", lambda: False)())
        column_count = 1 if event.width < 285 else 2 if event.width < 760 else 3
        layout_kind: int | str = "direct" if cc_mode or potential_mode else column_count
        signature = (cc_mode, potential_mode, layout_kind)
        if signature == layout_signature:
            return
        layout_signature = signature
        if cc_mode or potential_mode:
            for button in action_buttons:
                button.grid_forget()
            direct_buttons = (
                (buttons[0], buttons[6], buttons[7], cancel_button)
                if potential_mode
                else (buttons[0], buttons[1], buttons[6], buttons[7], cancel_button)
            )
            for column, button in enumerate(direct_buttons):
                button.grid(row=1, column=column, sticky="ew", padx=(0 if column == 0 else 4, 0))
            if potential_mode:
                buttons[0].configure(text="Review source & discover candidates")
                buttons[6].configure(text="Run potential response")
                buttons[7].configure(text="Export potential report…")
            else:
                buttons[0].configure(text="Discover spectra")
                buttons[6].configure(text="Run CC comparison")
                buttons[7].configure(text="Export CC report…")
        else:
            buttons[0].configure(text="1  Discover spectra")
            buttons[6].configure(text="5  Run final analysis")
            buttons[7].configure(text="Save resolved result…")
            action_hint_label.grid(row=1, column=0, columnspan=3, sticky="ew", pady=(2, 9))
            layout_action_buttons(column_count)
        action_hint_label.configure(wraplength=max(200, event.width - 28))

    actions.bind("<Configure>", layout_actions, add="+")

    responsive_controls = {"compact": False}

    def layout_controls(event: tk.Event[ttk.Frame]) -> None:
        compact = _is_compact_width(event.width)
        if responsive_controls["compact"] == compact:
            return
        responsive_controls["compact"] = compact
        candidates.grid_forget()
        if compact:
            frame.columnconfigure(0, weight=1, uniform="")
            frame.columnconfigure(1, weight=0, uniform="")
            candidates.grid(row=1, column=0, sticky="nsew", pady=(0, 5))
            candidate_listbox.configure(height=4)
        else:
            frame.columnconfigure(0, weight=4, uniform="actions")
            frame.columnconfigure(1, weight=6, uniform="actions")
            candidates.grid(row=1, column=0, sticky="nsew")
            candidate_listbox.configure(height=4)

    frame.bind("<Configure>", layout_controls, add="+")

    return ControlsWidgets(
        frame=frame,
        candidate_frame=candidates,
        candidate_buttons=candidate_buttons,
        candidate_listbox=candidate_listbox,
        merged_label=merged_label,
        merged_listbox=merged_listbox,
        candidate_hint_label=candidate_hint_label,
        cc_roles_frame=cc_roles_frame,
        cc_role_combos=cc_role_combos,
        cc_role_summary_label=cc_role_summary_label,
        cc_return_button=cc_return_button,
        actions_frame=actions,
        action_hint_label=action_hint_label,
        select_candidate_button=select_candidate_button,
        deselect_candidate_button=deselect_candidate_button,
        merge_candidate_button=merge_candidate_button,
        clear_merge_button=clear_merge_button,
        discover_button=buttons[0],
        select_button=buttons[1],
        assess_button=buttons[2],
        refit_button=buttons[3],
        widen_button=buttons[4],
        decide_button=buttons[5],
        run_button=buttons[6],
        export_button=buttons[7],
        cancel_button=cancel_button,
        advanced_frame=advanced_frame,
        advanced_apply_button=advanced_apply_button,
        advanced_focus_controls=(
            advanced_entry,
            advanced_apply_button,
            cc_return_button,
        ),
    )


def build_footer(parent: ttk.Frame, state: GuiState) -> FooterWidgets:
    frame = ttk.Frame(parent, style="Footer.TFrame", padding=(14, 4))
    frame.grid(row=5, column=0, sticky="ew")
    frame.columnconfigure(2, weight=1)
    status_dot = ttk.Label(frame, text="●", style="Footer.TLabel")
    status_dot.grid(row=0, column=0, sticky="w", padx=(0, 6))
    ttk.Label(frame, textvariable=state.status_var, style="Footer.TLabel").grid(
        row=0, column=1, sticky="w"
    )
    error_label = ttk.Label(
        frame,
        textvariable=state.last_error_var,
        style="FooterMuted.TLabel",
    )
    error_label.grid(row=0, column=2, sticky="e", padx=(14, 0))
    footer_tagline = ttk.Label(
        frame,
        text="STAGED  /  REPRODUCIBLE  /  REVIEWABLE",
        style="FooterMuted.TLabel",
    )
    footer_tagline.grid(row=0, column=3, sticky="e", padx=(14, 0))

    responsive_footer = {"compact": False}

    def layout_footer(event: tk.Event[ttk.Frame]) -> None:
        compact = _is_compact_width(event.width)
        if responsive_footer["compact"] == compact:
            return
        responsive_footer["compact"] = compact
        if compact:
            footer_tagline.grid_remove()
            error_label.grid_remove()
        else:
            error_label.grid(row=0, column=2, sticky="e", padx=(14, 0))
            footer_tagline.grid(row=0, column=3, sticky="e", padx=(14, 0))

    frame.bind("<Configure>", layout_footer, add="+")
    return FooterWidgets(frame=frame, status_dot=status_dot, error_label=error_label)
