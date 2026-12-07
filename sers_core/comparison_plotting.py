"""Descriptive figures from checked comparison projections, without raw data or fits."""

from __future__ import annotations

import ast
import json
import re
import textwrap
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from math import gcd
from pathlib import Path
from typing import Any, Literal

import matplotlib as mpl
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.layout_engine import ConstrainedLayoutEngine
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator, MultipleLocator
from matplotlib.transforms import offset_copy

from .multicohort_store import StoredComparison
from .display_formatting import (
    format_millivolt, format_wavenumber, voltage_axis_limits, voltage_colour_position,
    voltage_domain as comparison_voltage_domain,
)
from .multicohort_types import (
    CohortEntry,
    ItemStatus,
    ReferenceEntry,
    ReferenceRow,
    RegionProjection,
    SpotQuantities,
    metal_group,
)
from .chart_theme import METAL_SERIES_PALETTES, SERIES_CYCLE
from .plotting import CM_INV, MATPLOTLIB_LOCK, SPOT_MARKERS, voltage_colour
from .types import AnalysisResult, FitResult, RegionAnalysisResult
from .visuals import installed_cjk_fallback_fonts as _installed_fallback_fonts

Series = dict[str, Any]
PeakKey = tuple[str, str, str]
PeakSelection = PeakKey | tuple[PeakKey, ...]
Quantity = Literal["Q1", "Q2", "Q3", "Q4"]
PALETTE = SERIES_CYCLE
# Dataset colours follow literal metal labels; darker gold/silver tones stay visible on white.
METAL_PALETTES = dict(METAL_SERIES_PALETTES)
# Overview dataset shapes by full-request position (D1 circle ... D8 left triangle), then cycled.
OVERVIEW_MARKERS = ("o", "s", "^", "D", "v", "P", "X", "<", ">", "h", "p", "8")
# References are thin neutral curves; the dash pattern follows the stable Ref n position.
REFERENCE_COLOUR = "#666666"
REFERENCE_DASHES = ((0, (4, 2)), (0, (6, 2, 1, 2)), (0, (1, 1.5)), (0, (8, 2, 2, 2, 2, 2)))
OVERVIEW_CAPTIONS = {
    "position": "Individual stored fitted centres. Component labels are local to each dataset and region. "
                "Applied potentials only; OCV is not applied 0 V.",
    "shift": "Each selected component minus its own dataset/peak applied-0 mV mean: repeats "
             "averaged within SPOT, then SPOTs equally. Bars: descriptive between-SPOT sample SD "
             "conditional on that fixed baseline; baseline uncertainty is not propagated. "
             "No cross-dataset SPOT pairing; OCV is not applied zero.",
    "area": "Thick line: median of per-SPOT replicate means, only at potentials with at least 3 SPOTs. "
            "In SPOT detail, thin lines are per-SPOT replicate means; bars are stored record-level "
            "conditional SE, conditional on the stored SPOT mean denominator.",
    "spectrum": "Native-grid voltage means: observed solid, fitted dashed. One min-max scale covers "
                "all observed/fitted potentials per dataset and Region. Observed SPOT sample SD uses the same scale; "
                "SD bounds are retained in evidence without shading. No offset or resampling.",
}
SPOT_DETAIL_HIDDEN = ("SPOT detail hidden; axes include the full eligible SPOT range. "
                      "Show per-SPOT detail to inspect individual evidence.")
SPOT_DETAIL_SHOWN = "SPOT detail shown; summary statistics and axis ranges are unchanged."
OVERVIEW_NOTICE = (
    "Descriptive only: independent datasets, each with its own electrode reference. No pooling, shared "
    "electrode reference, response calibration, slope estimate, or chemical assignment is implied. OCV and "
    "non-electrochemical references are not applied 0 V. Peak labels identify components only within their "
    "dataset and region."
)
OVERVIEW_PANELS = ("position", "shift", "spectrum")
OVERVIEW_TITLES = {
    "position": ("Stored peak position", f"Centre ({CM_INV})"),
    "shift": ("Relative peak position · each dataset/peak at 0 mV = 0", f"Centre change ({CM_INV})"),
    "area": ("Relative region-window A", "Region-window A / stored SPOT mean A (1)"),
    "spectrum": ("Native spectrum shape", ""),
}
# Per-panel browser figures: standalone on-screen sizes (pt) for a ~7 in wide panel. A card drawn
# for a known CSS width asks for its tick size through ``tick_pt``; the other sizes scale with it.
PANEL_TITLE_PT = 13
PANEL_LABEL_PT = 11
PANEL_TICK_PT = 10
PANEL_CAPTION_PT = 9
# "full" keeps the grey method caption in the image; "brief" leaves only the quantity title, for a
# browser card whose page states the definitions beside it.
Caption = Literal["full", "brief"]


@dataclass(frozen=True, slots=True)
class PanelTypography:
    """Point sizes of one on-screen panel's text, in the hierarchy the ``PANEL_*_PT`` defaults fix."""

    title_pt: float = PANEL_TITLE_PT
    label_pt: float = PANEL_LABEL_PT
    tick_pt: float = PANEL_TICK_PT
    caption_pt: float = PANEL_CAPTION_PT

    @classmethod
    def for_ticks(cls, tick_pt: float) -> PanelTypography:
        """Every default scaled by ``tick_pt / PANEL_TICK_PT``, so the hierarchy keeps its ratios."""
        scale = tick_pt / PANEL_TICK_PT
        return cls(PANEL_TITLE_PT * scale, PANEL_LABEL_PT * scale, tick_pt, PANEL_CAPTION_PT * scale)


PANEL_FONTS = PanelTypography()
# A per-panel figure grows taller only when its text would leave less data height (in) than this.
PANEL_MIN_DATA_IN = 1.8
# Upper bound of one DejaVu text line at the default 1.2 line spacing, in font sizes.
_LINE_PITCH_EM = 1.4
# Shift facets take two columns only on a figure at least this wide (in); narrower is one column.
SHIFT_FACET_TWO_COLUMN_MIN_IN = 6.0
# No stored request or result field records an electrode reference, and none is ever inferred.
ELECTRODE_REFERENCE_NOT_RECORDED = "Electrode reference not recorded"
UNCONFIRMED_METAL_FOOTNOTE = "\u2020 Metal is an unconfirmed folder label."
STATE_TEXT = {
    "pending": "pending", "needs_analyst_decision": "needs analyst decision",
    "membership_mismatch": "source files changed", "failed": "analysis failed", "cancelled": "cancelled",
}
# A drive letter, UNC share, POSIX root or quoted list starts a path: a note keeps the text before it.
_PATH_START = re.compile(r"[A-Za-z]:[\\/]|\\\\|(?<![\w.])/(?=\w)|\['")


@contextmanager
def _figure_context() -> Iterator[None]:
    """The shared Matplotlib lock, with glyph fallback fonts while texts are made."""
    with MATPLOTLIB_LOCK:
        families = list(mpl.rcParams["font.family"])
        fallback = [name for name in _installed_fallback_fonts() if name not in families]
        with mpl.rc_context({"font.family": families + fallback}):
            yield


def _series(
    rows: list[Series], entry: Any, role: str, kind: str,
    x: Any = (), y: Any = (), *, spot: str | None = None, **extra: Any,
) -> None:
    rows.append({
        "axes_role": role, "kind": kind, "cohort": entry.cohort_id,
        "molecule": entry.molecule, "metal": metal_group(entry.metal_folder_label),
        "SPOT": spot, "x": list(x), "y": list(y), **extra,
    })


def _entries(comparison: StoredComparison, metal: str) -> list[CohortEntry]:
    return [e for e in comparison.request.cohorts if e.metal_group == metal]


def _status(comparison: StoredComparison, item_id: str) -> ItemStatus | None:
    return next((s for s in comparison.statuses if s.item_id == item_id), None)


def _reason(comparison: StoredComparison, entry: CohortEntry) -> str:
    status = _status(comparison, entry.cohort_id)
    return "; ".join(status.reasons) if status and status.reasons else (status.state if status else "pending")


def _membership_counts(reason: str) -> str | None:
    """``missing=[...]; unexpected=[...]`` as file counts; the paths stay in the table and ledger."""
    match = re.fullmatch(r"missing=(\[.*\]); unexpected=(\[.*\])", reason, flags=re.DOTALL)
    if match is None:
        return None
    try:
        counts = [len(ast.literal_eval(group)) for group in match.groups()]
    except (ValueError, SyntaxError, TypeError):
        return None
    return ", ".join(f"{count} {name} file{'' if count == 1 else 's'}"
                     for count, name in zip(counts, ("missing", "unexpected")) if count)


def _display_reason(reason: str, width: int = 38, lines: int = 2) -> str:
    """A short n/a note: codes as words, no file paths, at most ``lines`` lines."""
    parts = []
    raw = [p.strip() for p in reason.split(";")]
    # A region's undecided status says more than the plan stage it stopped at.
    regional = any(re.fullmatch(r"region-\d+:\w+", part) for part in raw)
    for part in raw:
        if not part or (regional and part.startswith("lifecycle=")):
            continue
        if part.startswith("lifecycle="):
            part = "plan " + part.removeprefix("lifecycle=")
        if match := re.fullmatch(r"region-(\d+):(\w+)", part):
            part = f"region {match.group(1)} {match.group(2)}"
        if part == "incompatible_region_windows":
            part = "no common C/A window (see table)"
        elif match := re.fullmatch(r"cohort_(\w+):.*", part, flags=re.DOTALL):
            part = "cohort " + STATE_TEXT.get(match.group(1), match.group(1).replace("_", " "))
        elif match := _PATH_START.search(part):
            part = part[:match.start()].rstrip(" :=([{'\"") + " (paths in table)"
        else:
            part = part.replace("_", " ")
        parts.append(part)
    return textwrap.fill("; ".join(dict.fromkeys(parts)) or "unavailable", width=width, max_lines=lines,
                         placeholder=" ...", break_long_words=False, break_on_hyphens=False)


def _wrap_label(label: str, width: int) -> str:
    """Break a long label at its `` | `` fields, so it stays inside its margin or cell."""
    lines: list[str] = []
    for part in label.split(" | "):
        if lines and len(lines[-1]) + 3 + len(part) <= width:
            lines[-1] += " | " + part
        else:
            lines.extend(textwrap.wrap(part, width, break_on_hyphens=False) or [part])
    return "\n".join(lines)


def _legend_rows(count: int) -> int:
    """Rows of the SPOT legend above a forest, at most seven entries per row."""
    return -(-count // 7)


def _status_note(comparison: StoredComparison, item_id: str, width: int, lines: int = 2) -> str:
    """Why an item has no values: its state first, then a path-free reason."""
    status = _status(comparison, item_id)
    if status is None or status.state == "resolved":
        return _display_reason("pending" if status is None else "no selected region", width, lines)
    details = [_membership_counts(reason) or reason for reason in status.reasons]
    state = STATE_TEXT.get(status.state, status.state)
    detail = _display_reason("; ".join(details), 10**6, 1) if details else ""
    # An in-cohort reference repeats its cohort's state ("cohort source files changed").
    text = (state if detail in ("", state, status.state.replace("_", " "))
            else detail if detail.endswith(state) else f"{state}: {detail}")
    return textwrap.fill(text, width=width, max_lines=lines, placeholder=" ...",
                         break_long_words=False, break_on_hyphens=False)


def _regions(comparison: StoredComparison, entry: CohortEntry) -> tuple[RegionProjection, ...]:
    projection = comparison.cohorts.get(entry.cohort_id)
    return () if projection is None else projection.regions


def _references(comparison: StoredComparison, metal: str, molecule: str) -> list[tuple[Any, ReferenceRow]]:
    rows = []
    for entry in comparison.request.references:
        if metal_group(entry.metal_folder_label) == metal and entry.molecule == molecule:
            for row in comparison.references.get(entry.reference_id, ()):
                # Associate an in-cohort reference with its experiment, not with a fake potential.
                owner = next((c for c in comparison.request.cohorts if c.cohort_id == entry.in_cohort_id), None)
                if owner is None:
                    owner = entry
                rows.append((owner, row))
    return rows


def _reference_note(comparison: StoredComparison, metal: str, molecule: str, rows: list[Series]) -> str:
    """Why a reference strip is empty: none requested, or each requested set's state."""
    notes = []
    for entry in comparison.request.references:
        if metal_group(entry.metal_folder_label) != metal or entry.molecule != molecule:
            continue
        status = _status(comparison, entry.reference_id)
        note = ("no reference rows" if status is not None and status.state == "resolved"
                else _status_note(comparison, entry.reference_id, 22, 3))
        notes.append(f"{entry.date}: n/a\n{note}")
        rows.append({
            "axes_role": "reference", "kind": "unavailable", "cohort": entry.reference_id,
            "molecule": entry.molecule, "metal": metal, "SPOT": None, "x": [], "y": [],
            "reason": "; ".join(status.reasons) if status and status.reasons else (status.state if status else "pending"),
        })
    if len(notes) > 1:
        # A narrow strip holds one note; several sets are counted, their states are in the table.
        return f"{len(notes)} reference sets n/a\n(see table)"
    return notes[0] if notes else "no references"


def _reference_series(rows: list[Series], owner: Any, row: ReferenceRow, role: str, x: Any, y: Any) -> None:
    rows.append({
        "axes_role": role, "kind": "reference", "cohort": row.owner_id,
        "molecule": owner.molecule, "metal": metal_group(owner.metal_folder_label),
        "SPOT": row.spot_id, "x": list(x), "y": list(y), "record": row.record_id,
        "reference_kind": row.kind, "label": row.label, "potential_v": None,
    })


def _finish(fig: Figure, comparison: StoredComparison, entries: list[CohortEntry], title: str) -> None:
    spots = sum(len(r.spots) for e in entries for r in _regions(comparison, e))
    records = sum(len(e.member_paths) for e in entries)
    resolved = sum(1 for e in entries if (status := _status(comparison, e.cohort_id)) and status.state == "resolved")
    # A fixed inch from the top: a fraction would drift into the header of a tall figure.
    fig.suptitle(title, fontsize=13, y=1 - 0.1 / fig.get_figheight())
    raw_lines = (
        f"{len(entries)} cohort{'' if len(entries) == 1 else 's'}"
        f"{'' if resolved == len(entries) else f' ({resolved} resolved)'} / "
        f"{spots} region-SPOT{'' if spots == 1 else 's'} / "
        f"{records} source record{'' if records == 1 else 's'} | "
        "descriptive, no pooling | metal from folder name",
        "C/A: region-window; incompatible stored windows withheld. Shape: native selected-region grids.",
    )
    usable_pt = fig.get_figwidth() * 72.0 * 0.96
    fontsize = 8.0
    budget = max(48, int(usable_pt / (0.60 * fontsize)))
    wrapped_lines = [
        wrapped
        for line in raw_lines
        for wrapped in (textwrap.wrap(line, budget, break_long_words=False, break_on_hyphens=False) or [line])
    ]
    if len(wrapped_lines) > 2:
        fontsize = 6.8
        budget = max(48, int(usable_pt / (0.60 * fontsize)))
        wrapped_lines = [
            wrapped
            for line in raw_lines
            for wrapped in (textwrap.wrap(line, budget, break_long_words=False, break_on_hyphens=False) or [line])
        ]
    fig.text(
        0.01,
        0.004 if len(wrapped_lines) > 2 else 0.012,
        "\n".join(wrapped_lines),
        fontsize=fontsize,
        va="bottom",
    )


def _spot_label(spot_id: str) -> str:
    return spot_id if spot_id.casefold().startswith("spot") else f"SPOT {spot_id}"


def _open_marker_handles(rows: list[Series]) -> list[Line2D]:
    """Explain the hollow forest markers: a slope drawn without a standard error."""
    if any(r["axes_role"] == "slope" and r["kind"] == "spot" and r.get("se") is None for r in rows):
        return [Line2D([], [], ls="none", color="#444444", marker="o", mfc="none", ms=5, label="open: no SE")]
    return []


def _spot_handles(comparison: StoredComparison, entries: list[CohortEntry]) -> list[Line2D]:
    """Legend proxies for the SPOT markers, which follow SPOT order within a cohort."""
    names: dict[int, set[str]] = {}
    for entry in entries:
        for region in _regions(comparison, entry):
            for index, spot in enumerate(region.spots):
                names.setdefault(index, set()).add(spot.spot_id)
    return [Line2D([], [], ls="none", color="#444444", marker=SPOT_MARKERS[index % len(SPOT_MARKERS)],
                   ms=5, label=_spot_label(next(iter(ids))) if len(ids) == 1 else f"SPOT #{index + 1}")
            for index, ids in sorted(names.items())]


def _forest(
    ax: Axes, comparison: StoredComparison, entries: list[CohortEntry],
    quantity: Literal["Q1", "Q2"], rows: list[Series], colours: dict[str, str],
    *, compact: bool = False,
) -> None:
    labels = []
    position = 0
    for entry in entries:
        regions = _regions(comparison, entry)
        conflict = quantity == "Q1" and entry.cohort_id in comparison.window_conflicts
        _series(rows, entry, "slope", "cohort", state="resolved" if regions else _reason(comparison, entry))
        if not regions:
            labels.append(entry.date if compact else _wrap_label(f"{entry.molecule} | {entry.date}", 52))
            ax.text(0.02, position, "n/a: " + _status_note(comparison, entry.cohort_id, 25 if compact else 45),
                    transform=ax.get_yaxis_transform(), fontsize=7, va="center")
            _series(rows, entry, "slope", "unavailable", reason=_reason(comparison, entry))
            position += 1
        for region_index, region in enumerate(regions):
            ranks = [None] if quantity == "Q1" else list(range(1, region.component_count + 1))
            for rank in ranks:
                # A compact column holds one cohort, dated in its title, so a row
                # names only its region and stays inside the label margin.
                if compact:
                    label = f"region {region_index + 1}" if len(regions) > 1 else entry.date
                else:
                    label = f"{entry.molecule} | {entry.date}"
                    if len(regions) > 1:
                        label += f" | region {region_index + 1}"
                if rank is not None:
                    centres = [c.median_center_cm1 for s in region.spots for c in s.centre_slopes
                               if c.rank == rank and c.median_center_cm1 is not None]
                    label = ((f"R{region_index + 1} K{rank}" if len(regions) > 1 else f"K{rank}")
                             if compact else label + f" | component {rank}")
                    if centres:
                        label += f"\n~{np.median(centres):.1f} {CM_INV}" if compact else f" (~{np.median(centres):.1f} {CM_INV})"
                labels.append(label if compact else _wrap_label(label, 52))
                values = []
                reasons = []
                for index, spot in enumerate(region.spots):
                    if quantity == "Q1":
                        value, se, reason = spot.c_slope_ols, spot.c_slope_ols_se, spot.c_slope_reason
                        if conflict:
                            value, se, reason = None, None, "incompatible_region_windows"
                    else:
                        component = next((c for c in spot.centre_slopes if c.rank == rank), None)
                        value = component.slope_cm1_per_v if component else None
                        se = component.standard_error if component else None
                        reason = component.reason if component else "no_slope_result"
                    offset = (index - (len(region.spots) - 1) / 2) * 0.055
                    if value is None:
                        reasons.append(reason or "unavailable")
                        _series(rows, entry, "slope", "unavailable", spot=spot.spot_id,
                                region=region.region_id, component_rank=rank, reason=reason)
                        continue
                    values.append(value)
                    ax.errorbar(
                        value, position + offset, xerr=se, fmt=SPOT_MARKERS[index % len(SPOT_MARKERS)],
                        color=colours[entry.cohort_id], mfc="none" if se is None else colours[entry.cohort_id],
                        ms=5, lw=0.7, capsize=2,
                    )
                    _series(rows, entry, "slope", "spot", [value], [position + offset],
                            spot=spot.spot_id, se=se, region=region.region_id, component_rank=rank, reason=reason)
                if values:
                    median = float(np.median(values))
                    if len(values) > 1:
                        ax.plot([min(values), max(values)], [position, position], color="black", lw=0.8)
                        ax.plot(median, position, "kD", ms=4)
                    _series(rows, entry, "slope", "median_range", [median], [position],
                            minimum=min(values), maximum=max(values), component_rank=rank, region=region.region_id)
                else:
                    ax.text(0.02, position, "n/a: " + _display_reason(
                        "; ".join(dict.fromkeys(reasons or ["no SPOTs"])), 25 if compact else 45),
                        transform=ax.get_yaxis_transform(), fontsize=7, va="center")
                ax.text(1.01, position, f"n={len(values)}/{len(region.spots)}",
                        transform=ax.get_yaxis_transform(), fontsize=8, va="center")
                position += 1
    ax.set_yticks(range(len(labels)), labels, fontsize=8)
    ax.set_ylim(max(position - 0.5, 0.5), -0.5)
    if ax.lines or ax.collections:
        ax.axvline(0, color="#777777", lw=0.6)
        ax.grid(axis="x", alpha=0.2)
    else:
        # No slope at all: no dummy 0-1 scale, zero line or grid beside the n/a notes.
        ax.set_xticks([])
    ax.set_xlabel(f"Slope ({CM_INV} V⁻¹)")
    title = "Q1 region-window C: OLS +/-1 SE" if quantity == "Q1" else "Q2 model centre: GLS +/-1 SE"
    if compact:
        ax.set_title(title)
    elif handles := _spot_handles(comparison, entries) + _open_marker_handles(rows):
        # Title lifted above every legend row, so a wide legend never runs into it.
        ax.set_title(title, loc="left", pad=6 + 14 * _legend_rows(len(handles)))
        ax.legend(handles=handles, loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=min(len(handles), 7),
                  fontsize=7, frameon=False, handletextpad=0.2, columnspacing=0.8)
    else:
        ax.set_title(title)


def build_slope_figure(
    comparison: StoredComparison, metal: str, quantity: Literal["Q1", "Q2"] = "Q1",
) -> tuple[Figure, list[Series]]:
    """One metal's forest, retaining unresolved cohorts and unavailable SPOTs."""
    with _figure_context():
        entries = _entries(comparison, metal)
        molecules = list(dict.fromkeys(e.molecule for e in entries))
        molecules += [r.molecule for r in comparison.request.references
                      if metal_group(r.metal_folder_label) == metal and r.molecule not in molecules]
        molecules = list(dict.fromkeys(molecules))
        nrows = sum(sum(r.component_count if quantity == "Q2" else 1 for r in _regions(comparison, e)) or 1
                    for e in entries)
        # Header and footer bands in inches, not fractions: a short figure keeps room for the
        # title and legend, and a tall one gets no empty band above the footer.
        height = max(4.5, 2.2 + 0.45 * nrows)
        # One extra entry for a possible "open: no SE" handle; no SPOTs draw no legend.
        spot_count = len(_spot_handles(comparison, entries))
        legend_rows = _legend_rows(spot_count + 1) if spot_count else 0
        fig = Figure(figsize=(13, height + 0.2 * max(legend_rows - 1, 0)))
        grid = fig.add_gridspec(max(1, len(molecules)), 2, width_ratios=(4, 1.3),
                               left=0.36, right=0.97 if quantity == "Q1" else 0.92,
                               top=1 - (0.65 + 0.2 * legend_rows) / fig.get_figheight(),
                               bottom=1.05 / fig.get_figheight(), hspace=1.5, wspace=0.6)
        rows: list[Series] = []
        colours = _cohort_colours(comparison)
        # One forest axis keeps cohort/component row order stable; ref strips have their own C scale.
        _forest(fig.add_subplot(grid[:, 0] if quantity == "Q1" else grid[:, :]),
                comparison, entries, quantity, rows, colours)
        if quantity == "Q1":
            for index, molecule in enumerate(molecules):
                ax = fig.add_subplot(grid[index, 1])
                refs = _references(comparison, metal, molecule)
                ax.set_title(_wrap_label(f"{molecule}: ref", 22), fontsize=9)
                labels = []
                for i, (owner, row) in enumerate(refs):
                    labels.append(f"{'OCV' if row.kind == 'ocv' else 'non-EC'} {i + 1}")
                    if row.c_cm1 is not None:
                        ax.plot(row.c_cm1, i, "x", color="#666666", ms=5)
                    else:
                        ax.text(0.05, i, "n/a", transform=ax.get_yaxis_transform(), fontsize=8)
                    _reference_series(rows, owner, row, "reference", [] if row.c_cm1 is None else [row.c_cm1], [i])
                ax.set_yticks(range(len(labels)), labels, fontsize=7)
                ax.set_xlabel(f"Absolute C ({CM_INV})", fontsize=8)
                ax.tick_params(axis="x", labelsize=7)
                ax.xaxis.set_major_locator(MaxNLocator(nbins=2))
                ax.ticklabel_format(axis="x", style="plain", useOffset=False)
                ax.margins(x=0.2, y=0.25)
                ax.invert_yaxis()  # Reference 1 on top, as the forest reads.
                if not ax.lines:
                    # No absolute C at all: no dummy scale under the n/a notes.
                    ax.set_xticks([])
                if not refs:
                    ax.text(0.5, 0.5, _reference_note(comparison, metal, molecule, rows), transform=ax.transAxes,
                            ha="center", va="center", fontsize=7, linespacing=1.3)
        _finish(fig, comparison, entries, f"{metal} | {quantity} | different quantities; SPOT markers within cohort")
        return fig, rows


def _relative_a(
    ax: Axes, comparison: StoredComparison, entry: CohortEntry, region: RegionProjection,
    rows: list[Series], colour: str, *, show_spots: bool = True,
) -> Line2D | None:
    """Per-SPOT replicate means with SE bars, and the >=3-SPOT median line it returns.

    Hidden SPOT detail is not drawn but still bounds the axes exactly as the drawn layer would.
    """
    if entry.cohort_id in comparison.window_conflicts:
        _series(rows, entry, "potential", "unavailable", reason="incompatible_region_windows", region=region.region_id)
        return None
    per_potential: dict[float, list[float]] = {}
    for index, spot in enumerate(region.spots):
        valid = [o for o in spot.observables if o.a_rel is not None]
        if not valid:
            _series(rows, entry, "potential", "unavailable", spot=spot.spot_id,
                    reason=spot.rel_a_reason or "no_relative_a", region=region.region_id)
            continue
        # Join per-potential replicate means; record-level conditional SE bars stay separate.
        potentials = sorted({o.potential_v for o in valid})
        means = [float(np.mean([o.a_rel for o in valid if o.potential_v == v and o.a_rel is not None]))
                 for v in potentials]
        if show_spots:
            ax.plot(potentials, means, color=colour, lw=0.7, alpha=0.5,
                    marker=SPOT_MARKERS[index % len(SPOT_MARKERS)], ms=3,
                    label=entry.date if index == 0 else "_nolegend_")
        else:
            ax.update_datalim(np.column_stack([potentials, means]))
        _series(rows, entry, "potential", "spot", potentials, means, spot=spot.spot_id, region=region.region_id)
        for o in valid:
            if o.a_rel is None:
                continue
            if show_spots:
                ax.errorbar(o.potential_v, o.a_rel, yerr=o.a_rel_se, color=colour, fmt="none", alpha=0.5, lw=0.5)
            elif o.a_rel_se is not None and np.isfinite(o.a_rel_se):
                # A bar without SE draws nothing and bounds nothing; one with SE bounds a +/- SE.
                ax.update_datalim([(o.potential_v, o.a_rel - o.a_rel_se), (o.potential_v, o.a_rel + o.a_rel_se)])
        _series(rows, entry, "potential", "conditional_se", [o.potential_v for o in valid],
                [o.a_rel for o in valid], spot=spot.spot_id, se=[o.a_rel_se for o in valid], region=region.region_id)
        for v, value in zip(potentials, means):
            per_potential.setdefault(v, []).append(value)
    eligible = sorted(v for v, values in per_potential.items() if len(values) >= 3)
    if eligible:
        medians = [float(np.median(per_potential[v])) for v in eligible]
        (median,) = ax.plot(eligible, medians, color=colour, lw=2, label=entry.date)
        _series(rows, entry, "potential", "median", eligible, medians, region=region.region_id)
        return median
    return None


def _shape(
    ax: Axes, entry: CohortEntry, region: RegionProjection, rows: list[Series], colour: str,
    *, show_spots: bool = True,
) -> Line2D | None:
    """Per-SPOT native shapes and the mean line it returns; hidden SPOT curves still bound the axes."""
    valid: list[SpotQuantities] = [s for s in region.spots if s.shape_x_cm1 and s.shape_reason is None]
    if not valid:
        ax.text(0.02, 0.8, f"{entry.date}: n/a - no supported shape", transform=ax.transAxes, fontsize=8)
        _series(rows, entry, "wavenumber", "unavailable", reason="no_supported_shape", region=region.region_id)
        return None
    if any(s.shape_x_cm1 != valid[0].shape_x_cm1 for s in valid):
        ax.text(0.02, 0.8, f"{entry.date}: n/a - native_grid_mismatch", transform=ax.transAxes, fontsize=8)
        _series(rows, entry, "wavenumber", "unavailable", reason="native_grid_mismatch", region=region.region_id)
        return None
    x = valid[0].shape_x_cm1
    for spot in valid:
        if show_spots:
            ax.plot(x, spot.shape_y, color=colour, alpha=0.4, lw=0.6)
        else:
            ax.update_datalim(np.column_stack([x, spot.shape_y]))
        _series(rows, entry, "wavenumber", "spot", x, spot.shape_y, spot=spot.spot_id, region=region.region_id)
    curves = np.asarray([s.shape_y for s in valid])
    mean = np.mean(curves, axis=0)
    (line,) = ax.plot(x, mean, color=colour, lw=2, label=entry.date)
    _series(rows, entry, "wavenumber", "mean", x, mean.tolist(), region=region.region_id)
    if len(valid) >= 3:
        sd = np.std(curves, axis=0, ddof=1)
        ax.fill_between(x, mean - sd, mean + sd, color=colour, alpha=0.12)
        _series(rows, entry, "wavenumber", "spread_not_se", x, mean.tolist(), sd=sd.tolist(), region=region.region_id)
    return line


def _curves(
    comparison: StoredComparison, metal: str, quantity: Literal["Q3", "Q4"],
    *, molecule: str | None = None, side_by_side: bool = False,
) -> tuple[Figure, list[Series]]:
    entries = [e for e in _entries(comparison, metal) if molecule is None or e.molecule == molecule]
    molecules = list(dict.fromkeys(e.molecule for e in entries))
    molecules += [r.molecule for r in comparison.request.references
                  if metal_group(r.metal_folder_label) == metal and r.molecule not in molecules
                  and (molecule is None or r.molecule == molecule)]
    molecules = list(dict.fromkeys(molecules))
    cells = [[e] for e in entries] if side_by_side else [[e for e in entries if e.molecule == m] for m in molecules]
    cell_molecules = [e.molecule for e in entries] if side_by_side else molecules
    spans = []
    for cell in cells:
        windows = [r.window_cm1 for e in cell for r in _regions(comparison, e)]
        windows += [(row.native_x_cm1[0], row.native_x_cm1[-1])
                    for _, row in _references(comparison, metal, cell_molecules[len(spans)])
                    if len(row.native_x_cm1) > 1]
        spans.append(max(w[1] for w in windows) - min(w[0] for w in windows) if windows else 50)
    fig = Figure(figsize=(max(6, 4.2 * len(cells)), 5.2))
    grid = fig.add_gridspec(1, max(1, len(cells)), width_ratios=(spans if quantity == "Q4" else None),
                           left=0.08, right=0.97, top=0.79, bottom=0.24, wspace=0.35)
    rows: list[Series] = []
    for index, (cell, mol) in enumerate(zip(cells, cell_molecules)):
        ax = fig.add_subplot(grid[0, index])
        _curve_cell(ax, comparison, metal, mol, cell, quantity, rows)
    drawn = any(axis.lines or axis.collections for axis in fig.axes)
    if quantity == "Q3" and drawn and (handles := _spot_handles(comparison, entries)):
        fig.legend(handles=handles, loc="center", bbox_to_anchor=(0.5, 0.115),
                   ncol=min(len(handles), 8), fontsize=8, frameon=False)
    _finish(fig, comparison, entries, f"{metal} | {quantity} | "
            + ("relative region-window A (SE conditional on SPOT mean)" if quantity == "Q3"
               else "native shape; shading = SPOT spread, not SE"))
    return fig, rows


def _curve_cell(
    ax: Axes, comparison: StoredComparison, metal: str, molecule: str, entries: list[CohortEntry],
    quantity: Literal["Q3", "Q4"], rows: list[Series],
) -> None:
    if quantity == "Q4":
        for owner, row in _references(comparison, metal, molecule):
            ax.plot(row.native_x_cm1, row.normalised_y, "--", color="#777777", lw=1, alpha=0.6,
                    label=row.label, zorder=0)
            _reference_series(rows, owner, row, "wavenumber", row.native_x_cm1, row.normalised_y)
    unavailable = []
    colours = _cohort_colours(comparison)
    for entry in entries:
        colour = colours[entry.cohort_id]
        regions = _regions(comparison, entry)
        if not regions:
            unavailable.append(f"{entry.date}: n/a\n{_status_note(comparison, entry.cohort_id, 30)}")
            _series(rows, entry, "potential" if quantity == "Q3" else "wavenumber",
                    "unavailable", reason=_reason(comparison, entry))
        for region in regions:
            if quantity == "Q3":
                if entry.cohort_id in comparison.window_conflicts:
                    unavailable.append(f"{entry.date}: n/a\n{_display_reason('incompatible_region_windows', 30)}")
                _relative_a(ax, comparison, entry, region, rows, colour)
            else:
                _shape(ax, entry, region, rows, colour)
    drawn = bool(ax.lines or ax.collections)
    unavailable = list(dict.fromkeys(unavailable))  # one note per cohort, not one per region
    if len(unavailable) > 4:
        # Each note is at most three lines; more than four would leave the axes.
        unavailable[3:] = [f"+{len(unavailable) - 3} more n/a (see table)"]
    if unavailable:
        ax.text(0.03, 0.96, "\n\n".join(unavailable), transform=ax.transAxes, fontsize=7,
                va="top", bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none"})
    # Distinct SPOTs, not SPOT-region pairs: five SPOTs over three regions are five.
    spots = {(e.cohort_id, s.spot_id) for e in entries for r in _regions(comparison, e) for s in r.spots}
    nregions = max((len(_regions(comparison, e)) for e in entries), default=0)
    # An unresolved cohort has no SPOT count, not zero SPOTs.
    count = (f"{len(spots)} SPOT{'' if len(spots) == 1 else 's'}" + (f" x {nregions} regions" if nregions > 1 else "")
             if spots else "no applied cohort" if not entries else "no resolved SPOT")
    ax.set_title(_wrap_label(f"{molecule} | {count}", 34), fontsize=10)
    if not drawn:
        # Nothing plotted: no dummy 0-1 scale beside the n/a note.
        ax.set_xticks([])
        ax.set_yticks([])
    elif quantity == "Q3":
        ax.axhline(1, color="#777777", lw=0.6)
        ax.set_xlabel("Applied potential (V)")
        ax.set_ylabel("A / SPOT mean (1)")
    else:
        ax.set_xlabel(f"Wavenumber ({CM_INV})")
        ax.set_ylabel("Observed / SPOT scale (1)")
        windows = [r.window_cm1 for e in entries for r in _regions(comparison, e)]
        windows += [(r.native_x_cm1[0], r.native_x_cm1[-1])
                    for _, r in _references(comparison, metal, molecule) if len(r.native_x_cm1) > 1]
        if windows:
            ax.set_xlim(min(w[0] for w in windows), max(w[1] for w in windows))
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        unique = dict(zip(labels, handles))
        ax.legend(unique.values(), unique.keys(), fontsize=7)
    ax.grid(alpha=0.15)


def build_relative_a_figure(comparison: StoredComparison, metal: str) -> tuple[Figure, list[Series]]:
    with _figure_context():
        return _curves(comparison, metal, "Q3")


def build_shape_figure(comparison: StoredComparison, metal: str) -> tuple[Figure, list[Series]]:
    with _figure_context():
        return _curves(comparison, metal, "Q4")


def build_side_by_side_figure(
    comparison: StoredComparison, molecule: str, metal: str,
) -> tuple[Figure, list[Series]]:
    """One molecule and literal metal; experiments are columns, quantities are rows."""
    with _figure_context():
        entries = [e for e in _entries(comparison, metal) if e.molecule == molecule]
        fig = Figure(figsize=(max(6, 4.6 * len(entries)), 13))
        grid = fig.add_gridspec(4, max(1, len(entries)), left=0.16, right=0.91, top=0.91,
                               bottom=0.1, hspace=0.8, wspace=0.6)
        rows: list[Series] = []
        axes_by_quantity: list[list[Axes]] = [[], [], [], []]
        colours = _cohort_colours(comparison)
        for col, entry in enumerate(entries):
            for index, q in enumerate(("Q1", "Q2")):
                ax = fig.add_subplot(grid[index, col])
                axes_by_quantity[index].append(ax)
                _forest(ax, comparison, [entry], q, rows, colours, compact=True)
                if index == 0:
                    ax.set_title(f"{entry.date}\n{ax.get_title()}", fontsize=9)
            for index, q in enumerate(("Q3", "Q4"), start=2):
                ax = fig.add_subplot(grid[index, col])
                axes_by_quantity[index].append(ax)
                _curve_cell(ax, comparison, metal, molecule, [entry], q, rows)
        # Autoscale first so all observations and error bars contribute, then
        # compare each quantity on the same numeric range across experiments.
        # Forest y positions are categories; unavailable cells stay tick-free.
        for index, axes in enumerate(axes_by_quantity):
            populated = [ax for ax in axes if ax.has_data()]
            if not populated:
                continue
            x_limits = (
                min(ax.get_xlim()[0] for ax in populated),
                max(ax.get_xlim()[1] for ax in populated),
            )
            for ax in populated:
                ax.set_xlim(x_limits)
            if index >= 2:
                y_limits = (
                    min(ax.get_ylim()[0] for ax in populated),
                    max(ax.get_ylim()[1] for ax in populated),
                )
                for ax in populated:
                    ax.set_ylim(y_limits)
        if handles := _spot_handles(comparison, entries) + _open_marker_handles(rows):
            fig.legend(handles=handles, loc="center", bbox_to_anchor=(0.5, 0.047),
                       ncol=min(len(handles), 8), fontsize=8, frameon=False)
        _finish(fig, comparison, entries, f"{molecule} | {metal} | experiments side by side")
        return fig, rows


def _overview_fits(region: RegionAnalysisResult) -> tuple[FitResult, ...]:
    """The same final-family applied/matrix eligibility as the stored shift view."""
    return tuple(
        fit for fit in region.fits
        if fit.success and fit.is_voltage_applied and np.isfinite(fit.voltage)
        and fit.model_family == region.final_decision.choice.family
        and (fit.fit_strategy == "global_voltage_set" or not region.voltage_matrices)
    )


def _overview_peak_keys(fits: tuple[FitResult, ...]) -> tuple[tuple[str, str], ...]:
    identities = sorted({
        (c.candidate_id, c.component_id) for fit in fits for c in fit.components
        if c.candidate_id and c.component_id
    })
    return tuple(
        key for key in identities
        if all(
            len(matches := [c for c in fit.components
                            if (c.candidate_id, c.component_id) == key]) <= 1
            and all(np.isfinite(c.center_cm1) for c in matches)
            for fit in fits
        )
    )


def _single_component_keys(region: RegionAnalysisResult) -> tuple[tuple[str, str], ...]:
    """Candidate associations may differ across SPOTs in the same one-component model."""
    fits = _overview_fits(region)
    if region.final_decision.choice.component_count != 1 or not fits or any(
        len(fit.components) != 1 or not fit.components[0].candidate_id
        or not fit.components[0].component_id or not np.isfinite(fit.components[0].center_cm1)
        for fit in fits
    ):
        return ()
    return tuple(sorted({(fit.components[0].candidate_id, fit.components[0].component_id)
                         for fit in fits}))


def comparison_peak_aliases(region: RegionAnalysisResult, peak: PeakKey) -> tuple[tuple[str, str], ...]:
    """Stored keys for a descriptive selection; never match an unknown key or multiple components."""
    aliases = _single_component_keys(region)
    if peak[0] == region.region.region_id and peak[1:] in aliases:
        return aliases
    return (peak[1:],)


def canonical_comparison_peak(result: AnalysisResult | None, peak: PeakKey | None) -> PeakKey | None:
    """Keep retained selections usable when sole-component candidate labels vary by SPOT."""
    if result is None or peak is None:
        return peak
    regions = [region for region in result.region_results if region.region.region_id == peak[0]]
    if len(regions) != 1:
        return peak
    aliases = comparison_peak_aliases(regions[0], peak)
    return (peak[0], *aliases[0])


def _region_peak_keys(region: RegionAnalysisResult) -> tuple[tuple[str, str], ...]:
    keys = _overview_peak_keys(_overview_fits(region))
    aliases = _single_component_keys(region)
    return aliases[:1] if aliases else keys


def comparison_peak_options(
    comparison: StoredComparison, folder_results: Mapping[str, AnalysisResult],
) -> dict[str, tuple[tuple[PeakKey, str], ...]]:
    """Readable local names backed by stored keys, grouping sole-component candidate aliases."""
    options: dict[str, tuple[tuple[PeakKey, str], ...]] = {}
    for entry in comparison.request.cohorts:
        result = folder_results.get(entry.cohort_id)
        options[entry.cohort_id] = tuple(
            ((region.region.region_id, candidate, component),
             f"Region {region_index} · Peak {peak_index}"
             + (f" · {name}" if (name := region.final_decision.peak_name(component)) else ""))
            for region_index, region in enumerate(
                result.region_results if result is not None else (), start=1)
            for peak_index, (candidate, component) in enumerate(
                _region_peak_keys(region), start=1)
        )
    return options


def _cohort_colours(comparison: StoredComparison) -> dict[str, str]:
    """Metal-family shades assigned over the full request, before visibility filtering."""
    colours: dict[str, str] = {}
    counts: dict[str, int] = {}
    for index, entry in enumerate(comparison.request.cohorts):
        metal = entry.metal_group
        palette = METAL_PALETTES.get(metal, PALETTE)
        shade = counts.get(metal, 0) if metal in METAL_PALETTES else index
        colours[entry.cohort_id] = palette[shade % len(palette)]
        counts[metal] = counts.get(metal, 0) + 1
    return colours


def overview_styles(comparison: StoredComparison) -> dict[str, dict[str, Any]]:
    """Metal colours and full-request marker identities stay stable with visibility."""
    colours = _cohort_colours(comparison)
    return {
        e.cohort_id: {"color": colours[e.cohort_id],
                      "marker": OVERVIEW_MARKERS[i % len(OVERVIEW_MARKERS)],
                      "markersize": 5 + 2 * (i % len(OVERVIEW_MARKERS)),
                      "linestyle": ("-", "--", ":", "-.")[(i // len(PALETTE)) % 4],
                      "style_index": i}
        for i, e in enumerate(comparison.request.cohorts)
    }


def _peak_label(ctx: _OverviewContext, cohort_id: str, key: PeakKey | None) -> str:
    """Use the same display name in controls and figures; keep IDs in the ledger."""
    if key is None:
        return "unpaired"
    return next((label for stored_key, label in ctx.options.get(cohort_id, ())
                 if stored_key == key), "Unavailable peak")


def _overview_peaks(
    axes: Mapping[str, Axes], rows: list[Series], entry: CohortEntry,
    result: AnalysisResult | None, selected: PeakKey | None, style: dict[str, Any], label: str,
    *, show_spots: bool = True,
    baseline: Mapping[str, Any], domain: tuple[float, float] | None,
) -> None:
    """Stored selected centres, with independent SPOT summaries about one fixed scalar."""
    from .plotting import _fit_spot_identity

    panels = [panel for panel in ("position", "shift") if panel in axes]
    region, fits, reason = _selected_fits(result, selected)
    identity = dict(region=selected[0] if selected else None,
                    candidate_id=selected[1] if selected else None,
                    component_id=selected[2] if selected else None, label=label)
    if reason:
        for panel in panels:
            _series(rows, entry, panel, "unavailable", panel=panel, reason=reason, **identity)
        return
    warnings = _selected_fit_warnings(region, fits)
    if warnings:
        for panel in panels:
            _series(rows, entry, panel, "warning", panel=panel,
                    reason="; ".join(warnings), warning_codes=warnings, **identity)
    component_keys = comparison_peak_aliases(region, selected)
    groups: dict[tuple[str, float], list[float]] = {}
    for fit in fits:
        matches = [c for c in fit.components if (c.candidate_id, c.component_id) in component_keys]
        if len(matches) != 1 or not np.isfinite(matches[0].center_cm1):
            for panel in panels:
                _series(rows, entry, panel, "unavailable", panel=panel,
                        reason="ambiguous_or_missing_component_in_record", record=fit.filepath, **identity)
            continue
        v, center = float(fit.voltage), float(matches[0].center_cm1)
        spot = _fit_spot_identity(fit)
        groups.setdefault((spot, v), []).append(center)
        colour = _voltage_colour(v, domain)
        if "position" in axes:
            axes["position"].plot([v], [center], marker=style["marker"], color=colour,
                                  linestyle="none", ms=style["markersize"],
                                  markerfacecolor="none", markeredgewidth=1, label=label)
            _series(rows, entry, "position", "record", [v], [center], panel="position",
                    spot=spot, record=fit.filepath, **identity, **{**style, "color": colour},
                    **(dict(stored_candidate_id=matches[0].candidate_id,
                            stored_component_id=matches[0].component_id,
                            component_match="single_component_model") if len(component_keys) > 1 else {}))
    if "shift" in axes:
        if baseline["reason"]:
            _series(rows, entry, "shift", "unavailable", panel="shift",
                    reason=baseline["reason"], baseline=dict(baseline), **identity)
        else:
            # Potential is already encoded on x; keep shift points and SD bars neutral.
            colour = "#333333"
            by_voltage: dict[float, list[float]] = {}
            for (spot, v), repeats in sorted(groups.items()):
                value = float(np.mean(repeats)) - baseline["value_cm1"]
                if show_spots:
                    axes["shift"].plot([v], [value], marker=style["marker"], color=colour,
                                       linestyle="none", ms=3, alpha=0.3)
                else:
                    axes["shift"].update_datalim([[v, value]])
                _series(rows, entry, "shift", "spot", [v], [value], panel="shift",
                        spot=spot, repeat_count=len(repeats), baseline=dict(baseline), **identity,
                        **{**style, "color": colour})
                by_voltage.setdefault(v, []).append(value)
            for v, values in sorted(by_voltage.items()):
                mean = 0.0 if v == 0.0 else float(np.mean(values))
                sd = float(np.std(values, ddof=1)) if len(values) > 1 else None
                axes["shift"].errorbar([v], [mean], yerr=None if sd is None else [sd],
                                       marker=style["marker"], color=colour, linestyle="none",
                                       ms=5, capsize=2, label=label)
                _series(rows, entry, "shift", "mean", [v], [mean], panel="shift",
                        sd=[sd], spot_count=len(values), baseline=dict(baseline),
                        uncertainty="between-SPOT sample SD conditional on fixed dataset/peak baseline",
                        **identity, **{**style, "color": colour})


def _selected_fits(
    result: AnalysisResult | None, selected: PeakKey | None,
) -> tuple[RegionAnalysisResult | None, tuple[FitResult, ...], str | None]:
    from .fit_status import descriptive_final_fit_status

    if selected is None:
        return None, (), "unpaired: select an explicit Region/candidate/component"
    if not all(selected):
        return None, (), "selected_peak_unavailable"
    if result is None:
        return None, (), "missing_gallery_evidence"
    regions = [r for r in result.region_results if r.region.region_id == selected[0]]
    if len(regions) != 1:
        return None, (), "selected_region_missing_or_ambiguous"
    region = regions[0]
    fits = _overview_fits(region)
    assessment = next((a for a in region.recommendation.assessments
                       if a.choice == region.final_decision.choice), None)
    status = descriptive_final_fit_status(fits, assessment, region.recommendation.recommendation)
    # Display successful stored values even when their scientific correspondence
    # is uncertain. Local keys (or sole-component aliases) are checked by the caller;
    # this does not change reviewed quantification or the stored fit status.
    blockers = tuple(code for code in status.reasons if code != "component_identity_ambiguous")
    if blockers:
        return region, (), "centres_withheld: " + "; ".join(blockers)
    if not fits:
        return region, (), "no_eligible_applied_fits"
    if not any(any((c.candidate_id, c.component_id) == selected[1:] for c in f.components) for f in fits):
        return region, (), "selected_peak_unavailable"
    return region, fits, None


def _selected_fit_warnings(
    region: RegionAnalysisResult | None, fits: tuple[FitResult, ...],
) -> tuple[str, ...]:
    """Keep the selected assessment and final-fit warnings alongside displayed values."""
    if region is None:
        return ()
    assessment = next((a for a in region.recommendation.assessments
                       if a.choice == region.final_decision.choice), None)
    return tuple(dict.fromkeys((
        *(assessment.warning_codes if assessment else ()),
        *(assessment.rejection_reasons if assessment else ()),
        *(code for fit in fits for code in fit.warnings),
    )))


def _dataset_zero_baseline(
    comparison: StoredComparison, results: Mapping[str, AnalysisResult],
    cohort_id: str | None, peak: PeakKey | None,
) -> dict[str, Any]:
    """Own measured exact-zero repeat means, then equal SPOT mean for this peak."""
    from .plotting import _fit_spot_identity

    evidence: dict[str, Any] = dict(cohort_id=cohort_id, peak=peak, value_cm1=None,
                                    spot_means={}, repeat_counts={}, reason=None,
                                    reference_kind="spectral", electrode_reference="not_recorded",
                                    scope="dataset_peak")
    entry = next((e for e in comparison.request.cohorts if e.cohort_id == cohort_id), None)
    if entry is None:
        evidence["reason"] = "baseline_cohort_unavailable"
        return evidence
    status = _status(comparison, cohort_id)
    if status is not None and status.state != "resolved":
        evidence["reason"] = "baseline_cohort_unresolved"
        return evidence
    region, fits, reason = _selected_fits(results.get(cohort_id), peak)
    if reason:
        evidence["reason"] = "baseline_" + reason
        return evidence
    zero = [fit for fit in fits if float(fit.voltage) == 0.0]
    if not zero:
        evidence["reason"] = "baseline_missing_measured_exact_zero"
        return evidence
    component_keys = comparison_peak_aliases(region, peak)
    if len(component_keys) > 1:
        evidence["component_match"] = "single_component_model"
        evidence["stored_component_keys"] = component_keys
    groups: dict[str, list[float]] = {}
    for fit in zero:
        matches = [c for c in fit.components if (c.candidate_id, c.component_id) in component_keys]
        if len(matches) != 1 or not np.isfinite(matches[0].center_cm1):
            evidence["reason"] = "baseline_ambiguous_or_nonfinite_component"
            return evidence
        spot = _fit_spot_identity(fit)
        if not spot:
            evidence["reason"] = "baseline_missing_SPOT_identity"
            return evidence
        groups.setdefault(spot, []).append(float(matches[0].center_cm1))
    evidence["spot_means"] = {spot: float(np.mean(values)) for spot, values in groups.items()}
    evidence["repeat_counts"] = {spot: len(values) for spot, values in groups.items()}
    evidence["value_cm1"] = float(np.mean(list(evidence["spot_means"].values())))
    return evidence


def _voltage_colour(volts: float, domain: tuple[float, float] | None) -> Any:
    return voltage_colour(volts, domain)


# Estimated width (in) outside one panel's data rectangle, used only to wrap text before layout.
_PANEL_MARGIN_IN = 1.1


@dataclass(slots=True)
class _OverviewContext:
    """One overview request: visible items, full-request identities and the shared ledger."""

    comparison: StoredComparison
    folder_results: Mapping[str, AnalysisResult]
    entries: list[CohortEntry]
    references: list[ReferenceEntry]
    styles: dict[str, dict[str, Any]]
    prefixes: dict[str, str]
    options: Mapping[str, Any]
    selected_peaks: Mapping[str, PeakKey | None]
    peak_selections: Mapping[str, tuple[PeakKey, ...]]
    show_spots: bool
    baselines: dict[tuple[str, PeakKey | None], dict[str, Any]]
    voltage_domain: tuple[float, float] | None
    voltage_levels: tuple[float, ...]
    rows: list[Series] = field(default_factory=list)


def _overview_context(
    comparison: StoredComparison, folder_results: Mapping[str, AnalysisResult],
    visible_cohort_ids: tuple[str, ...] | None, selected_peaks: Mapping[str, PeakSelection | None] | None,
    visible_reference_ids: tuple[str, ...] | None, show_spots: bool,
    baseline_cohort_id: str | None = None, baseline_peak: PeakKey | None = None,
    voltage_domain: tuple[float, float] | None = None,
    reverse_datasets: bool = False,
    cohort_order: tuple[str, ...] | None = None,
) -> _OverviewContext:
    """None means all request items; () means none. Styles and D-codes follow the full request."""
    entries = comparison.request.cohorts
    if cohort_order is not None:
        by_id = {entry.cohort_id: entry for entry in entries}
        if len(cohort_order) != len(entries) or set(cohort_order) != set(by_id):
            raise ValueError("Dataset order must contain every requested cohort exactly once")
        entries = tuple(by_id[cohort_id] for cohort_id in cohort_order)
    elif reverse_datasets:  # Compatibility with the earlier display-only toggle.
        entries = tuple(reversed(entries))
    potentials = [float(fit.voltage) for entry in comparison.request.cohorts
                  for region in getattr(folder_results.get(entry.cohort_id), "region_results", ())
                  for fit in region.fits if fit.is_voltage_applied and np.isfinite(fit.voltage)]
    domain = (comparison_voltage_domain(potentials) if potentials else None) if voltage_domain is None else voltage_domain
    if domain is not None:
        # Validate supplied limits and coverage before any visibility filtering.
        voltage_colour_position(domain[0], domain)
        for potential in potentials:
            voltage_colour_position(potential, domain)
    selections = {key: tuple(dict.fromkeys(
        canonical_comparison_peak(folder_results.get(key), peak) for peak in _selection_keys(value)
    )) for key, value in (selected_peaks or {}).items()}
    return _OverviewContext(
        comparison, folder_results,
        [e for e in entries
         if visible_cohort_ids is None or e.cohort_id in visible_cohort_ids],
        [e for e in comparison.request.references
         if visible_reference_ids is None or e.reference_id in visible_reference_ids],
        overview_styles(comparison),
        {e.cohort_id: f"D{i + 1}" for i, e in enumerate(comparison.request.cohorts)},
        comparison_peak_options(comparison, folder_results),
        {key: values[0] if values else None for key, values in selections.items()},
        selections,
        show_spots,
        # Legacy shared-baseline arguments remain accepted for retained UI sessions.
        # Relative displays always use the explicitly selected dataset/peak itself.
        {(entry.cohort_id, peak): _dataset_zero_baseline(
            comparison, folder_results, entry.cohort_id, peak)
         for entry in comparison.request.cohorts
         if visible_cohort_ids is None or entry.cohort_id in visible_cohort_ids
         for peak in selections.get(entry.cohort_id, ()) or (None,)},
        domain,
        tuple(sorted(set(potentials))),
    )


def _selection_keys(selection: PeakSelection | None) -> tuple[PeakKey, ...]:
    """Accept the single-peak API and explicit, distinct keys across Regions."""
    if selection is None:
        return ()
    keys = (selection,) if len(selection) == 3 and all(isinstance(v, str) for v in selection) else selection
    if any(not isinstance(key, tuple) or len(key) != 3 or
           not all(isinstance(part, str) for part in key) for key in keys):
        raise ValueError("Each selected peak needs an exact Region/candidate/component key")
    return tuple(dict.fromkeys(keys))


def _selected_peak_series(ctx: _OverviewContext) -> list[tuple[CohortEntry, PeakKey | None]]:
    return [(entry, key) for entry in ctx.entries
            for key in ctx.peak_selections.get(entry.cohort_id, ()) or (None,)]


def _selected_region_series(ctx: _OverviewContext) -> list[tuple[CohortEntry, PeakKey | None]]:
    """One native Shape facet per dataset/Region, in explicit selection order."""
    series = []
    for entry in ctx.entries:
        regions = {}
        for key in ctx.peak_selections.get(entry.cohort_id, ()):
            regions.setdefault(key[0], key)
        series.extend((entry, key) for key in regions.values() or (None,))
    return series


def _peak_style(ctx: _OverviewContext, cohort_id: str, selected: PeakKey | None) -> dict[str, Any]:
    """Dataset colour and peak-specific marks stay stable when other peaks are hidden."""
    style = dict(ctx.styles[cohort_id])
    peers = [key for key, _ in ctx.options.get(cohort_id, ())]
    index = peers.index(selected) if selected in peers else 0
    if index:
        stride = max(1, len(ctx.styles) % len(OVERVIEW_MARKERS))
        # Visit every marker before cycling, even with 6 or 12 datasets.
        while gcd(stride, len(OVERVIEW_MARKERS)) != 1:
            stride += 1
        style["marker"] = OVERVIEW_MARKERS[(style["style_index"] + index * stride) % len(OVERVIEW_MARKERS)]
        style["linestyle"] = ("-", "--", ":", "-.")[index % 4]
    return style


def _overview_key(
    ctx: _OverviewContext, *, separator: str = ": ", references: bool = True,
) -> tuple[list[tuple[Any, str]], list[str]]:
    """Key and source lines: visible datasets, then (optionally) visible references.

    The composed legend keeps ``D1: ...``; a standalone image key uses ``D1 · ...``.
    """
    handles: list[tuple[Any, str]] = []
    sources: list[str] = []
    for entry, selected in _selected_peak_series(ctx):
        style = _peak_style(ctx, entry.cohort_id, selected)
        prefix = ctx.prefixes[entry.cohort_id]
        label = (f"{prefix}{separator}{entry.molecule} · {_metal_text(entry)} · "
                 + _peak_label(ctx, entry.cohort_id, selected))
        handles.append((Line2D([], [], **{k: style[k] for k in ("marker", "linestyle")},
                               color="#475569",
                               lw=1.5, markersize=style["markersize"], markerfacecolor="none"), label))
        source = f"{prefix} {Path(entry.source_dir).name} ({entry.date})"
        if source not in sources:
            sources.append(source)
    for index, reference in enumerate(ctx.comparison.request.references):
        if not references or reference not in ctx.references:
            continue
        dashes = REFERENCE_DASHES[index % len(REFERENCE_DASHES)]
        label = f"Ref {index + 1}: {reference.molecule} · {_metal_text(reference)}"
        handles.append((Line2D([], [], color=REFERENCE_COLOUR, ls=dashes, lw=1), label))
        sources.append(f"Ref {index + 1} {reference.reference_id}, owner "
                       f"{reference.in_cohort_id or reference.reference_id} ({reference.date})")
    return handles, sources


def _draw_overview(
    axes: Mapping[str, Axes], ctx: _OverviewContext, entries: list[CohortEntry],
    *, fitted_only: bool = False,
) -> list[tuple[Any, str]]:
    """One source of artists and evidence for cards, facets, and composed downloads."""
    handles = []
    for entry in entries:
        cohort_id = entry.cohort_id
        result = ctx.folder_results.get(cohort_id)
        selected = ctx.selected_peaks.get(cohort_id)
        status = _status(ctx.comparison, cohort_id)
        if status is not None and status.state != "resolved":
            for panel in axes:
                _series(ctx.rows, entry, panel, "unavailable", panel=panel,
                        reason=_reason(ctx.comparison, entry), label=ctx.prefixes[cohort_id])
            continue
        if any(panel in axes for panel in ("position", "shift")):
            peaks = ctx.peak_selections.get(cohort_id, ()) or (None,)
            for peak in peaks:
                style = _peak_style(ctx, cohort_id, peak)
                _overview_peaks(axes, ctx.rows, entry, result, peak, style,
                                f"{ctx.prefixes[cohort_id]} / {_peak_label(ctx, cohort_id, peak)}",
                                show_spots=ctx.show_spots,
                                baseline=ctx.baselines[cohort_id, peak], domain=ctx.voltage_domain)
                if len(peaks) > 1 and "shift" in axes:
                    handles.append((Line2D([], [], color="#333333", marker=style["marker"],
                                           ls=style["linestyle"], markersize=style["markersize"]),
                                    _peak_label(ctx, cohort_id, peak)))
        if "spectrum" in axes:
            _draw_shape(axes["spectrum"], ctx, entry, result, selected, fitted_only=fitted_only)
    return handles


def _shape_bounds(view: Mapping[str, Any]) -> tuple[float, float]:
    """All valid observed/fitted potentials define the original display scale."""
    bounds = []
    for source in view["rows"]:
        if source["reason"] is not None:
            continue
        x = np.asarray(source["x"], dtype=float)
        for key in ("mean_observed", "mean_fitted"):
            y = np.asarray(source[key], dtype=float)
            if len(y) and y.shape == x.shape and np.all(np.isfinite(x)) and np.all(np.isfinite(y)):
                bounds.append((float(y.min()), float(y.max())))
    return (min((bound[0] for bound in bounds), default=0.0),
            max((bound[1] for bound in bounds), default=0.0))


def _au_shape_targets(ctx: _OverviewContext, entry: CohortEntry) -> dict[str, Any]:
    """Use one visible Au's explicitly selected Region, at exact measured voltages."""
    from .plotting import spot_mean_voltage_view

    references = [peer for peer in ctx.entries
                  if peer.metal_group == "Au" and peer.molecule == entry.molecule]
    if len(references) != 1:
        return dict(reason="missing_Au_dataset" if not references else "ambiguous_Au_datasets")
    reference = references[0]
    # A multi-Region display does not establish which Au/Ag Regions correspond.
    for peer in (reference, entry):
        if len({key[0] for key in ctx.peak_selections.get(peer.cohort_id, ())}) > 1:
            return dict(reason="ambiguous_selected_regions", reference_cohort=reference.cohort_id)
    selected = ctx.selected_peaks.get(reference.cohort_id)
    identity = dict(reference_cohort=reference.cohort_id, reference_peak=selected)
    status = _status(ctx.comparison, reference.cohort_id)
    if status is not None and status.state != "resolved":
        return dict(reason="unresolved_Au_dataset", **identity)
    result = ctx.folder_results.get(reference.cohort_id)
    if selected is None or selected not in {key for key, _ in ctx.options[reference.cohort_id]}:
        return dict(reason="unselected_Au_region", **identity)
    regions = [region for region in getattr(result, "region_results", ())
               if region.region.region_id == selected[0]]
    if len(regions) != 1:
        return dict(reason="missing_or_ambiguous_Au_region", **identity)
    view = spot_mean_voltage_view(result, selected[0])
    if not any(source["reason"] is None for source in view["rows"]):
        return dict(reason="unavailable_Au_shape", **identity)
    low, high = _shape_bounds(view)
    if high <= low:
        return dict(reason="constant_Au_shape", **identity)
    peaks = {}
    for source in view["rows"]:
        if source["reason"] is not None:
            continue
        x, y = np.asarray(source["x"]), np.asarray(source["mean_fitted"])
        if (len(y) and y.shape == x.shape
                and np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
            peak = float((y.max() - low) / (high - low))
            if peak > 0:
                peaks[float(source["voltage"])] = peak
    return dict(reason=None, peaks=peaks, reference_minimum=low, reference_maximum=high, **identity)


def _draw_shape(
    ax: Axes, ctx: _OverviewContext, entry: CohortEntry,
    result: AnalysisResult | None, selected: PeakKey | None,
    *, fitted_only: bool = False,
) -> None:
    from .plotting import spot_mean_voltage_view

    label = ctx.prefixes[entry.cohort_id]
    if selected is not None and result is not None and selected not in {
        key for key, _label in ctx.options[entry.cohort_id]
    }:
        _series(ctx.rows, entry, "wavenumber", "unavailable", panel="spectrum", label=label,
                reason="selected_peak_unavailable")
        return
    regions = [r for r in getattr(result, "region_results", ())
               if selected is not None and r.region.region_id == selected[0]]
    if len(regions) != 1:
        _series(ctx.rows, entry, "wavenumber", "unavailable", panel="spectrum", label=label,
                reason="unpaired: select an explicit Region/candidate/component" if selected is None
                else "selected_region_missing_or_ambiguous")
        return
    region_id = selected[0]
    view = spot_mean_voltage_view(result, region_id)
    # Keep relative intensities across potentials and observed/fitted residuals.
    # Invalid curves cannot influence the shared bounds; references stay separate.
    low, high = _shape_bounds(view)
    au_targets = _au_shape_targets(ctx, entry) if fitted_only and entry.metal_group == "Ag" else None
    for source in view["rows"]:
        voltage = float(source["voltage"])
        base = dict(panel="spectrum", region=region_id, potential_v=voltage,
                    voltage_domain=ctx.voltage_domain,
                    label=f"{label} / {_peak_label(ctx, entry.cohort_id, selected)}",
                    averaging_unit=view["averaging_unit"],
                    normalization_scope="dataset_region_all_potentials_observed_and_fitted")
        if source["reason"] is not None:
            _series(ctx.rows, entry, "wavenumber", "unavailable", reason=source["reason"], **base)
            continue
        x = np.array(source["x"], dtype=float, copy=True)
        curves = (("fitted", "mean_fitted", "-"),) if fitted_only else (
            ("observed", "mean_observed", "-"), ("fitted", "mean_fitted", "--"))
        for kind, key, dash in curves:
            y = np.array(source[key], dtype=float, copy=True)
            if not len(y) or y.shape != x.shape or not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
                _series(ctx.rows, entry, "wavenumber", "unavailable", curve=kind,
                        reason="empty_or_nonfinite_shape", **base)
                continue
            if high == low:
                _series(ctx.rows, entry, "wavenumber", "unavailable", curve=kind,
                        reason="constant_shape", **base)
                continue
            scale = 1.0 / (high - low)
            if au_targets is not None:
                original_peak = float((y.max() - low) * scale)
                target_peak = au_targets.get("peaks", {}).get(voltage)
                reason = au_targets["reason"]
                if reason is None and target_peak is None:
                    reason = "missing_Au_fitted_potential"
                if reason is None and original_peak <= 0:
                    reason = "nonpositive_Ag_fitted_peak"
                factor = target_peak / original_peak if reason is None else 1.0
                if not np.isfinite(factor) or not np.isfinite(scale * factor):
                    reason, factor = "nonfinite_height_scale", 1.0
                scale *= factor
                base["au_height_match"] = dict(
                    **{key: value for key, value in au_targets.items() if key not in ("peaks", "reason")},
                    status="matched" if reason is None else "unchanged", reason=reason,
                    factor=factor, original_peak=original_peak, target_peak=target_peak,
                    potential_v=voltage,
                )
                if reason is None:
                    base["normalization_scope"] = "Ag_fitted_peak_matched_to_Au_at_same_potential"
            normalized = (y - low) * scale
            colour = _voltage_colour(voltage, ctx.voltage_domain)
            ax.plot(x, normalized, color=colour, ls=dash,
                    marker=ctx.styles[entry.cohort_id]["marker"] if kind == "observed" else None,
                    markevery=max(1, len(x) // 8), ms=3,
                    label=f"{format_millivolt(voltage)} / {kind}")
            _series(ctx.rows, entry, "wavenumber", kind, x, normalized, **base,
                    color=colour, linestyle=dash, minimum=low, maximum=high, scale=scale,
                    spot_count=source["spot_count"], record_count=source["record_count"])
            if kind == "observed" and source["spot_sd"] is not None:
                sd = np.array(source["spot_sd"], dtype=float, copy=True) * scale
                if not np.all(np.isfinite(sd)):
                    _series(ctx.rows, entry, "wavenumber", "unavailable", **base,
                            reason="nonfinite_shape_SD")
                    continue
                lower, upper = normalized - sd, normalized + sd
                clipped = bool(np.any(lower < 0) or np.any(upper > 1))
                _series(ctx.rows, entry, "wavenumber", "spread_not_se", x, normalized, **base,
                        sd=sd.tolist(), lower=lower.tolist(), upper=upper.tolist(),
                        clipped=clipped, displayed=False, minimum=low, maximum=high, scale=scale,
                        uncertainty="between-SPOT sample SD, affine display transform")
    if not view["rows"]:
        _series(ctx.rows, entry, "wavenumber", "unavailable", panel="spectrum", region=region_id,
                label=label, reason="no_native_voltage_curves")
    if fitted_only:
        return
    for reference in ctx.references:
        if reference.in_cohort_id != entry.cohort_id:
            continue
        matches = [r for r in ctx.comparison.references.get(reference.reference_id, ())
                   if r.region_id == region_id]
        if not matches:
            _series(ctx.rows, entry, "wavenumber", "unavailable", panel="spectrum", label=label,
                    reference_id=reference.reference_id, reason="missing_reference_region")
        for source in matches:
            x, y = np.array(source.native_x_cm1, copy=True), np.array(source.normalised_y, copy=True)
            if not len(y) or y.shape != x.shape or not np.isfinite(y).all() or not np.isfinite(x).all() or np.ptp(y) == 0:
                _series(ctx.rows, entry, "wavenumber", "unavailable", panel="spectrum", label=label,
                        reference_id=reference.reference_id, reason="reference_shape_unavailable")
                continue
            low, high = float(y.min()), float(y.max())
            y = (y - low) / (high - low)
            ax.plot(x, y, color=REFERENCE_COLOUR, ls=":", label=f"Reference / {source.label}")
            _series(ctx.rows, entry, "wavenumber", "reference", x, y, panel="spectrum", label=label,
                    region=region_id, reference_id=reference.reference_id, minimum=low,
                    maximum=high, scale=1.0 / (high - low), potential_v=None)


def _voltage_key(
    fig: Figure, axes: list[Axes], ctx: _OverviewContext, fonts: PanelTypography, *,
    location: Literal["top", "right"] | None = None,
    cax: Axes | None = None,
) -> None:
    if ctx.voltage_domain is None or not ctx.voltage_levels:
        return
    levels = np.asarray(ctx.voltage_levels)
    # Mixed 50/100 mV acquisitions use one regular 50 mV colour key. Added key
    # levels describe the fixed palette only; no observations are interpolated.
    steps = levels / 0.05
    if (np.any(np.isclose(np.diff(levels), 0.05, rtol=0, atol=1e-9))
            and np.max(np.abs(steps)) <= 20 + 1e-9
            and np.all(np.isclose(steps, np.rint(steps), rtol=0, atol=1e-9))):
        levels = np.arange(round(steps[0]), round(steps[-1]) + 1) / 20
    if len(levels) == 1:
        boundaries = np.array([levels[0] - 0.0005, levels[0] + 0.0005])
    else:
        middle = (levels[:-1] + levels[1:]) / 2
        boundaries = np.r_[levels[0] - (middle[0] - levels[0]), middle,
                           levels[-1] + (levels[-1] - middle[-1])]
    colourmap = mpl.colors.ListedColormap(
        [_voltage_colour(v, None) for v in levels], name="comparison_voltage",
    )
    norm = mpl.colors.BoundaryNorm(boundaries, colourmap.N)
    # A dense key also goes above a wide plot, where all 41 palette labels fit.
    horizontal = (location == "top" if location is not None else
                  (fig.get_figwidth() < SHIFT_FACET_TWO_COLUMN_MIN_IN
                   or len(levels) * 1.2 * fonts.tick_pt > fig.get_figheight() * 72 * 0.7))
    bar = fig.colorbar(
        mpl.cm.ScalarMappable(norm=norm, cmap=colourmap), ax=axes, cax=cax,
        location="top" if horizontal else "right",
        spacing="uniform", drawedges=True,
        aspect=max(60, 3 * len(levels)) if horizontal else 20,
        pad=0.10 if horizontal else 0.02, fraction=0.035 if horizontal else 0.03,
    )
    bar.set_label("Applied potential (mV)", fontsize=fonts.label_pt)
    bar.set_ticks(levels)
    colour_axis = bar.ax.xaxis if horizontal else bar.ax.yaxis
    colour_axis.set_major_formatter(FuncFormatter(lambda v, _p: format_millivolt(v, unit=False)))
    bar.ax.tick_params(labelsize=fonts.tick_pt, labelrotation=90 if horizontal else 0)
    if horizontal:
        # Stagger dense labels on small cards rather than omit voltage steps.
        per_row = max(1, int(max(fig.get_figwidth() - _PANEL_MARGIN_IN, 1) * 72
                             / (1.2 * fonts.tick_pt)))
        rows = -(-len(levels) // per_row)
        for index, tick in enumerate(colour_axis.get_major_ticks()):
            tick.set_pad(3.5 + (index % rows) * 4 * fonts.tick_pt)
    bar.ax.set_label("voltage_colorbar")


def _separate_references(ctx: _OverviewContext) -> list[tuple[ReferenceEntry, str | None]]:
    """Reference facets remain visible when their owner is hidden or has no selected Region."""
    owners = {entry.cohort_id: {key[0] for key in ctx.peak_selections.get(entry.cohort_id, ())}
              for entry in ctx.entries}
    facets = []
    for reference in ctx.references:
        selected = owners.get(reference.in_cohort_id, set())
        regions = list(dict.fromkeys(row.region_id for row in
                                    ctx.comparison.references.get(reference.reference_id, ())))
        facets.extend((reference, region) for region in (regions or [None])
                      if region not in selected)
    return facets


def _reference_facet(
    ax: Axes, ctx: _OverviewContext, reference: ReferenceEntry, region_id: str | None,
    fonts: PanelTypography, width_pt: float,
) -> None:
    """Independent reference native grid; never treated as an applied voltage."""
    start = len(ctx.rows)
    sources = [row for row in ctx.comparison.references.get(reference.reference_id, ())
               if row.region_id == region_id]
    reason = "missing_reference_rows" if not sources else None
    for source in sources:
        x = np.array(source.native_x_cm1, dtype=float, copy=True)
        y = np.array(source.normalised_y, dtype=float, copy=True)
        if not len(y) or y.shape != x.shape or not np.isfinite(x).all() or not np.isfinite(y).all() or np.ptp(y) == 0:
            reason = source.reason or "reference_shape_unavailable"
            continue
        low, high = float(y.min()), float(y.max())
        y = (y - low) / (high - low)
        ax.plot(x, y, color=REFERENCE_COLOUR, ls=":", label=source.label)
        _reference_series(ctx.rows, reference, source, "wavenumber", x, y)
        ctx.rows[-1].update(panel="spectrum", region=region_id, reference_id=reference.reference_id,
                            owner=source.owner_id, minimum=low, maximum=high, scale=1 / (high - low))
    if reason:
        ctx.rows.append(dict(axes_role="wavenumber", panel="spectrum", kind="unavailable",
                             cohort=reference.reference_id, reference_id=reference.reference_id,
                             molecule=reference.molecule, metal=metal_group(reference.metal_folder_label),
                             SPOT=None, x=[], y=[], potential_v=None, region=region_id,
                             label=reference.reference_id, reason=reason))
    ax.set_label("spectrum")
    ax.set_gid(reference.reference_id)
    _overview_frame(ax, "spectrum", ctx, label_pt=fonts.label_pt, tick_pt=fonts.tick_pt)
    ax.xaxis.set_major_locator(MaxNLocator(max(2, min(5, int(width_pt / 75)))))
    ax.set_title(textwrap.fill(f"Reference / {reference.molecule} / {region_id or 'unavailable'}",
                              max(12, int(width_pt / (0.56 * fonts.label_pt)))),
                 loc="left", fontsize=fonts.label_pt)
    _overview_status(ax, "spectrum", ctx, ctx.rows[start:], width_pt,
                     strip_pt=fonts.caption_pt, offset=_panel_strip_offset(fonts))



def _overview_caption_text(panel: str, show_spots: bool) -> str:
    caption = OVERVIEW_CAPTIONS[panel]
    # Both toggle states say what is shown; position draws no separate SPOT layer.
    if panel != "position":
        caption += " " + (SPOT_DETAIL_SHOWN if show_spots else SPOT_DETAIL_HIDDEN)
    return caption


def _overview_caption(
    ax: Axes, panel: str, show_spots: bool, panel_pt: float, *,
    title_pt: float = 11, caption_pt: float = 8, line_spacing: float = 1.2, caption: Caption = "full",
) -> int:
    """Title with a grey caption between it and the data rectangle; returns the caption lines.

    ``caption="brief"`` draws the title alone (zero lines): the card's page states the method.
    """
    if caption == "brief":
        ax.set_title(OVERVIEW_TITLES[panel][0], loc="left", fontsize=title_pt, pad=7)
        return 0
    # Text widths in characters for the panel width (DejaVu Sans averages ~0.56 em).
    caption = textwrap.fill(_overview_caption_text(panel, show_spots), int(panel_pt / (0.56 * caption_pt)),
                            break_on_hyphens=False)
    lines = caption.count("\n") + 1
    # The caption never enters the axes.
    ax.annotate(caption, (0, 1), xycoords="axes fraction", xytext=(0, 3), textcoords="offset points",
                ha="left", va="bottom", fontsize=caption_pt, color="#555555")
    ax.set_title(OVERVIEW_TITLES[panel][0], loc="left", fontsize=title_pt, pad=7 + line_spacing * caption_pt * lines)
    return lines


def _overview_frame(
    ax: Axes, panel: str, ctx: _OverviewContext, *,
    label_pt: float | None = None, tick_pt: float | None = None,
) -> None:
    """Axis labels; then the zero line and grid when the panel holds evidence, else a centred note."""
    size: dict[str, Any] = {} if label_pt is None else {"fontsize": label_pt}
    ax.set_ylabel(OVERVIEW_TITLES[panel][1], **size)
    ax.set_xlabel(f"Wavenumber ({CM_INV})" if panel == "spectrum" else "Applied potential (mV)", **size)
    if panel == "spectrum":
        ax.set_ylim(0.0, 1.0)
        lo, hi = ax.get_xlim()
        ax.xaxis.set_major_locator(MultipleLocator(0.1) if hi - lo < 0.5 else MaxNLocator(5))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _p: format_wavenumber(x)))
    else:
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: format_millivolt(v, unit=False)))
        if ax.get_ylim()[1] - ax.get_ylim()[0] < 0.5:
            ax.yaxis.set_major_locator(MultipleLocator(0.1))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _p: format_wavenumber(x)))
    if tick_pt is not None:
        ax.tick_params(labelsize=tick_pt)
    # Hidden SPOT detail bounds the axes without artists; that is still evidence.
    if ax.has_data() or bool(np.isfinite(ax.dataLim.get_points()).all()):
        if not ax.has_data():
            ax.autoscale_view()
        if panel == "shift":
            ax.axhline(0, color="#999999", lw=0.6, zorder=0.5)
        ax.grid(alpha=0.15)
    else:
        ax.set_xticks([])
        ax.set_yticks([])
        ax.text(0.5, 0.5, "No datasets or references selected" if not ctx.entries and not ctx.references
                else "No eligible stored evidence", transform=ax.transAxes,
                ha="center", va="center")
    if panel != "spectrum" and ctx.voltage_domain is not None:
        ax.set_xlim(voltage_axis_limits(ctx.voltage_domain))


def _overview_status(
    ax: Axes, panel: str, ctx: _OverviewContext, rows: list[Series], panel_pt: float, *,
    strip_pt: float = 7, offset: float = 34, extra: list[str] | None = None,
) -> int:
    """Status strip below the x label, outside the data rectangle; returns its line count.

    ``extra`` lines lead the strip. Every entry is listed and wrapped to the panel
    width; none is capped or shortened away, so no affected identity is hidden.
    """
    unavailable = [r for r in rows if r["panel"] == panel and r["kind"] == "unavailable"]
    notes = list(dict.fromkeys(
        f"{r.get('label', r['cohort'])}"
        f"{' / ' + _spot_label(r['SPOT']) if r['SPOT'] else ''}: "
        f"{_display_reason(r['reason'], 62, 1)}"
        for r in unavailable
    ))
    warnings = list(dict.fromkeys(
        f"WARN · {ctx.prefixes[r['cohort']]}: {r['reason'].replace('_', ' ')}"
        for r in rows if r["panel"] == panel and r["kind"] == "warning"
    ))
    if warnings:
        notes.extend(["WARN: stored values shown with fit warnings; component correspondence is not confirmed.",
                      *warnings])
    if panel == "position" and any(r["kind"] == "record" for r in rows):
        notes.insert(0, "Open marker sizes distinguish coincident datasets; positions are not jittered.")
    if panel == "shift":
        baselines = {(row["cohort"], row["baseline"]["peak"]): row["baseline"]
                     for row in rows if row["kind"] == "mean" and row.get("panel") == "shift"}
        notes[:0] = [
            "Own 0 mV: " + ctx.prefixes[cohort_id] + " / "
            + _peak_label(ctx, cohort_id, peak) + " = "
            + format_wavenumber(baseline["value_cm1"]) + f" {CM_INV}."
            for (cohort_id, peak), baseline in baselines.items()]
    if not notes and not extra:
        return 0
    # Characters per line from the panel width (pt) at the strip size (DejaVu ~0.56 em).
    width = int(panel_pt / (0.56 * strip_pt))
    shown = [line for note in [*(extra or []), *notes]
             for line in textwrap.wrap(note, width, subsequent_indent="  ", break_on_hyphens=False)]
    ax.annotate("\n".join(shown), (0, 0), xycoords="axes fraction", xytext=(0, -offset),
                textcoords="offset points", ha="left", va="top", fontsize=strip_pt, color="#333333")
    return len(shown)


def _panel_strip_offset(fonts: PanelTypography = PANEL_FONTS) -> float:
    """Points from the axes bottom to clear tick labels and the x label at the panel font sizes."""
    return 13 + 1.2 * (fonts.tick_pt + fonts.label_pt)


def build_dataset_comparison_figure(
    comparison: StoredComparison, folder_results: Mapping[str, AnalysisResult], *,
    visible_cohort_ids: tuple[str, ...] | None = None,
    selected_peaks: Mapping[str, PeakSelection | None] | None = None,
    visible_reference_ids: tuple[str, ...] | None = None,
    show_spots: bool = True, baseline_cohort_id: str | None = None,
    baseline_peak: PeakKey | None = None,
    voltage_domain: tuple[float, float] | None = None,
    reverse_datasets: bool = False,
    cohort_order: tuple[str, ...] | None = None,
) -> tuple[Figure, list[Series]]:
    """Position, own-zero shift, and one native Shape facet per selected dataset/Region.

    Selections are full local keys, never inferred correspondences. Each selected peak
    uses its own dataset's exact applied-zero mean, independent of other selections.
    Returned evidence retains volts, native grids, and full-precision stored centres.
    ``cohort_order`` changes display order only and must include every requested cohort.
    """
    with _figure_context():
        ctx = _overview_context(comparison, folder_results, visible_cohort_ids, selected_peaks,
                                visible_reference_ids, show_spots, baseline_cohort_id,
                                baseline_peak, voltage_domain, reverse_datasets, cohort_order)
        references = _separate_references(ctx)
        region_series = _selected_region_series(ctx)
        nrows = 1 + max(1, -(-(len(region_series) + len(references)) // 2))
        fig = Figure(figsize=(16, 5.5 * nrows + 1.5), layout="constrained")
        grid = fig.add_gridspec(nrows, 2)
        axes = {panel: fig.add_subplot(grid[0, i]) for i, panel in enumerate(("position", "shift"))}
        _draw_overview(axes, ctx, ctx.entries)
        for panel, ax in axes.items():
            ax.set_label(panel)
            _overview_frame(ax, panel, ctx)
            _overview_caption(ax, panel, show_spots, 450)
            _overview_status(ax, panel, ctx, ctx.rows, 450)
        shape_axes = []
        for i, (entry, selected) in enumerate(region_series):
            ax = fig.add_subplot(grid[1 + i // 2, i % 2])
            _shape_facet(ax, ctx, entry, selected, PANEL_FONTS, caption="full", width_pt=440)
            shape_axes.append(ax)
        _share_named_shape_xlim(ctx, shape_axes, width_pt=440)
        for i, (reference, region_id) in enumerate(references, start=len(region_series)):
            ax = fig.add_subplot(grid[1 + i // 2, i % 2])
            _reference_facet(ax, ctx, reference, region_id, PANEL_FONTS, 440)
            shape_axes.append(ax)
        if not shape_axes:
            ax = fig.add_subplot(grid[1, :])
            _overview_frame(ax, "spectrum", ctx)
            ax.set_label("spectrum")
            shape_axes.append(ax)
        _voltage_key(fig, [*axes.values(), *shape_axes], ctx, PANEL_FONTS)
        handles, sources = _overview_key(ctx, references=False)
        if handles:
            fig.legend(handles=[h for h, _ in handles], labels=[s for _, s in handles],
                       loc="outside upper center", ncol=min(3, len(handles)), frameon=False)
        footer = OVERVIEW_NOTICE + " Each dataset/peak uses its own applied-zero spectral baseline."
        if any(map(_dagger, ctx.entries)):
            footer += " " + UNCONFIRMED_METAL_FOOTNOTE
        if sources:
            footer += " Sources: " + "; ".join(sources)
        fig.supxlabel(textwrap.fill(footer, 170, break_on_hyphens=False), fontsize=8, ha="center")
        return fig, ctx.rows



def build_dataset_comparison_panel(
    comparison: StoredComparison, folder_results: Mapping[str, AnalysisResult], panel: str, *,
    width_in: float, height_in: float, show_spots: bool = True,
    visible_cohort_ids: tuple[str, ...] | None = None,
    selected_peaks: Mapping[str, PeakSelection | None] | None = None,
    visible_reference_ids: tuple[str, ...] | None = None,
    caption: Caption = "full", tick_pt: float = PANEL_TICK_PT,
    baseline_cohort_id: str | None = None, baseline_peak: PeakKey | None = None,
    voltage_domain: tuple[float, float] | None = None,
    fitted_only: bool = False,
    reverse_datasets: bool = False,
    cohort_order: tuple[str, ...] | None = None,
) -> tuple[Figure, list[Series]]:
    """One overview panel on its own figure, sized for an on-screen card.

    Drawn through the same code as :func:`build_dataset_comparison_figure`, so its
    artists and returned rows equal that figure's for ``panel``. Fonts follow the
    ``PANEL_*_PT`` constants; there is no figure-level legend. A position, area or
    spectrum image carries a compact key of its visible datasets (references on the
    spectrum panel, the one that draws them) below its status strip. For ``"shift"``
    each visible dataset gets its own facet (axes label ``"shift"``, gid = cohort id)
    on identical x/y limits, headed by its key; ``height_in`` is then the height of
    one facet row and a header band holds the title and caption. Status strips list
    every entry, so the figure (or a facet row) grows taller than requested only
    when its text would leave less than ``PANEL_MIN_DATA_IN`` of data height.

    ``caption="brief"`` drops the grey method caption (the shift header keeps only the
    dagger footnote) for a browser card whose page states the definitions; the title,
    axis labels, key, status strips and rows are unchanged. ``tick_pt`` is the tick
    label size; the other ``PANEL_*_PT`` sizes scale with it, so a card displayed at a
    known CSS width can hold its ticks at a readable size. Both default to today's image.
    ``fitted_only`` draws stored fitted Shape curves. Ag maxima match the unique
    visible same-molecule Au at exact shared voltages after the original common
    observed/fitted normalization; unmatched curves retain their own scale.
    """
    if panel not in OVERVIEW_PANELS:
        raise ValueError(f"Unknown overview panel: {panel!r}")
    if not all(np.isfinite(value) and value > 0 for value in (width_in, height_in)):
        raise ValueError("Panel width and height must be positive, finite inches.")
    if not (np.isfinite(tick_pt) and tick_pt > 0):
        raise ValueError("Tick size must be positive, finite points.")
    if caption not in ("full", "brief"):
        raise ValueError(f"Unknown caption mode: {caption!r}")
    fonts = PanelTypography.for_ticks(tick_pt)
    with _figure_context():
        ctx = _overview_context(comparison, folder_results, visible_cohort_ids, selected_peaks,
                                () if fitted_only else visible_reference_ids, show_spots, baseline_cohort_id,
                                baseline_peak, voltage_domain, reverse_datasets, cohort_order)
        if panel == "shift" and ctx.entries:
            fig = _shift_facets(ctx, width_in, height_in, caption=caption, fonts=fonts)
        elif panel == "spectrum" and (ctx.entries or ctx.references):
            references = _separate_references(ctx)
            region_series = _selected_region_series(ctx)
            count = len(region_series) + len(references)
            ncols = 2 if count > 1 and width_in >= SHIFT_FACET_TWO_COLUMN_MIN_IN else 1
            nrows = -(-count // ncols)
            fig = Figure(figsize=(width_in, height_in * nrows), layout="constrained")
            grid = fig.add_gridspec(nrows, ncols)
            shape_axes = []
            for i, (entry, selected) in enumerate(region_series):
                ax = fig.add_subplot(grid[i // ncols, i % ncols])
                _shape_facet(ax, ctx, entry, selected, fonts, caption=caption,
                             width_pt=max(width_in / ncols - _PANEL_MARGIN_IN, 1) * 72,
                             fitted_only=fitted_only)
                shape_axes.append(ax)
            _share_named_shape_xlim(
                ctx, shape_axes, width_pt=max(width_in / ncols - _PANEL_MARGIN_IN, 1) * 72,
            )
            for i, (reference, region_id) in enumerate(references, start=len(region_series)):
                ax = fig.add_subplot(grid[i // ncols, i % ncols])
                _reference_facet(ax, ctx, reference, region_id, fonts,
                                 max(width_in / ncols - _PANEL_MARGIN_IN, 1) * 72)
                shape_axes.append(ax)
            _voltage_key(fig, shape_axes, ctx, fonts)
            fig.set_size_inches(width_in, _fit_rows(
                fig, [shape_axes[i:i + ncols] for i in range(0, len(shape_axes), ncols)],
                0.1, height_in * nrows,
            ))
        else:
            fig = Figure(figsize=(width_in, height_in), layout="constrained")
            ax = fig.add_subplot()
            component_handles = _draw_overview({panel: ax}, ctx, ctx.entries, fitted_only=fitted_only)
            ax.set_label(panel)
            _overview_frame(ax, panel, ctx, label_pt=fonts.label_pt, tick_pt=fonts.tick_pt)
            panel_pt = _axes_width_pt(fig, ax)
            # DejaVu lines run ~1.4 em at card sizes; the composed figure keeps its tuned 1.2.
            _overview_caption(ax, panel, show_spots, panel_pt, title_pt=fonts.title_pt,
                              caption_pt=fonts.caption_pt, line_spacing=1.45, caption=caption)
            offset = _panel_strip_offset(fonts)
            lines = _overview_status(ax, panel, ctx, ctx.rows, panel_pt, strip_pt=fonts.caption_pt,
                                     offset=offset)
            _panel_key(fig, ax, ctx, panel, component_handles, fonts, width_pt=panel_pt,
                       below_pt=offset + _LINE_PITCH_EM * fonts.caption_pt * lines + 4)
            if panel != "shift":
                _voltage_key(fig, [ax], ctx, fonts)
            fig.set_size_inches(width_in, _fit_rows(fig, [[ax]], 0.1, height_in))
            if (caption != "full" or tick_pt != PANEL_TICK_PT) and _fit_card_text(fig, ax):
                fig.set_size_inches(width_in, _fit_rows(fig, [[ax]], 0.1, height_in))
        return fig, [row for row in ctx.rows if row["panel"] == panel]


def _share_named_shape_xlim(ctx: _OverviewContext, axes: list[Axes], *, width_pt: float) -> None:
    """Align visible native Shape facets linked by explicitly selected peak names.

    Names are display annotations, not inferred chemical identities. A Region with
    multiple selected names has one spectrum axis, so linked groups share its range.
    References, hidden datasets and unavailable selections never contribute bounds.
    """
    groups: list[tuple[set[str], list[Axes]]] = []
    for (entry, selected), ax in zip(_selected_region_series(ctx), axes, strict=True):
        if not ax.has_data():
            continue
        result = ctx.folder_results.get(entry.cohort_id)
        valid_keys = {key for key, _label in ctx.options.get(entry.cohort_id, ())}
        names = {
            name
            for key in ctx.peak_selections.get(entry.cohort_id, ())
            if key in valid_keys and selected is not None and key[0] == selected[0]
            for region in getattr(result, "region_results", ()) if region.region.region_id == key[0]
            if (name := region.final_decision.peak_name(key[2]))
        }
        if not names:
            continue
        members = [ax]
        separate = []
        for known_names, known_axes in groups:
            if names & known_names:
                names |= known_names
                members.extend(known_axes)
            else:
                separate.append((known_names, known_axes))
        groups = [*separate, (names, members)]
    for _names, members in groups:
        if len(members) < 2:
            continue
        low = min(ax.get_xlim()[0] for ax in members)
        high = max(ax.get_xlim()[1] for ax in members)
        for ax in members:
            ax.set_xlim(low, high)
            ax.xaxis.set_major_locator(
                MultipleLocator(0.1) if high - low < 0.5
                else MaxNLocator(max(2, min(5, int(width_pt / 75)))),
            )


def _shape_facet(
    ax: Axes, ctx: _OverviewContext, entry: CohortEntry, selected: PeakKey | None,
    fonts: PanelTypography, *,
    caption: Caption, width_pt: float, fitted_only: bool = False,
) -> None:
    start = len(ctx.rows)
    status = _status(ctx.comparison, entry.cohort_id)
    if status is not None and status.state != "resolved":
        _series(ctx.rows, entry, "spectrum", "unavailable", panel="spectrum",
                reason=_reason(ctx.comparison, entry), label=ctx.prefixes[entry.cohort_id])
    else:
        _draw_shape(ax, ctx, entry, ctx.folder_results.get(entry.cohort_id), selected,
                    fitted_only=fitted_only)
    rows = ctx.rows[start:]
    ax.set_label("spectrum")
    ax.set_gid(entry.cohort_id)
    _overview_frame(ax, "spectrum", ctx, label_pt=fonts.label_pt, tick_pt=fonts.tick_pt)
    if ax.get_xlim()[1] - ax.get_xlim()[0] >= 0.5:
        ax.xaxis.set_major_locator(MaxNLocator(max(2, min(5, int(width_pt / 75)))))
    heading = f"{ctx.prefixes[entry.cohort_id]} / {entry.molecule} / {_metal_text(entry)} / "
    heading += _peak_label(ctx, entry.cohort_id, selected)
    ax.set_title(textwrap.fill(heading, max(12, int(width_pt / (0.56 * fonts.label_pt)))),
                 loc="left", fontsize=fonts.label_pt)
    if caption == "full":
        ax.set_title(
            ax.get_title(loc="left") + "\n" + textwrap.fill(
                ("Fitted curves only. " if fitted_only else "Observed solid; fitted dashed. ")
                + ("Ag heights match the same-voltage Au; unmatched curves keep their own scale."
                   if fitted_only else "One observed/fitted min-max scale over all potentials per dataset/Region."),
                max(12, int(width_pt / (0.56 * fonts.caption_pt)))),
            loc="left", fontsize=fonts.label_pt,
        )
    _overview_status(ax, "spectrum", ctx, rows, width_pt, strip_pt=fonts.caption_pt,
                     offset=_panel_strip_offset(fonts))
    line_key = (("-", "Fitted"),) if fitted_only else (("-", "Observed"), ("--", "Fitted"))
    handles = [Line2D([], [], color="#444444", ls=dash, label=label) for dash, label in line_key]
    matches = [row["au_height_match"] for row in rows if "au_height_match" in row]
    if matches:
        matched = sum(item["status"] == "matched" for item in matches)
        label = f"Au height matched: {matched}/{len(matches)}"
        if matched < len(matches):
            label += "\nOthers: own scale"
        handles.append(Line2D([], [], color="none", label=label))
    ax.legend(handles=handles, loc="upper right", fontsize=fonts.caption_pt, frameon=False)


def _axes_width_pt(fig: Figure, ax: Axes) -> float:
    """Laid-out data-rectangle width in points, so wrapped text fits the drawn panel."""
    fig.draw_without_rendering()
    return max(ax.get_position().width * fig.get_figwidth(), 1.0) * 72


def _reach_in(fig: Figure, ax: Axes) -> tuple[float, float]:
    """Inches the axes' titles, labels, strips and keys reach above and below its data rectangle."""
    tight = ax.get_tightbbox()
    if tight is None:
        return 0.0, 0.0
    box = ax.get_window_extent()
    return max(tight.y1 - box.y1, 0.0) / fig.dpi, max(box.y0 - tight.y0, 0.0) / fig.dpi


def _fit_rows(fig: Figure, rows: list[list[Axes]], fixed_in: float, requested_in: float) -> float:
    """Figure height: as requested, unless some row's text leaves under ``PANEL_MIN_DATA_IN`` of data.

    Text sizes are in points, so a row's reach does not change when the figure grows.
    """
    need = fixed_in
    for row in rows:
        reach = [_reach_in(fig, ax) for ax in row]
        need += max(up for up, _down in reach) + max(down for _up, down in reach) + PANEL_MIN_DATA_IN + 0.15
    return max(requested_in, need)


def _wrap_lines(text: str, budget: int) -> str:
    """Each existing line wrapped to ``budget`` characters; words and deliberate breaks are kept."""
    return "\n".join(
        wrapped for line in text.split("\n")
        for wrapped in (textwrap.wrap(line, budget, break_long_words=False, break_on_hyphens=False) or [line])
    )


def _fit_card_text(fig: Figure, ax: Axes) -> bool:
    """Re-wrap card text that would leave the canvas in the laid-out figure; returns whether any did.

    A narrow card with a tall key leaves a data rectangle shorter than the Area label, whose
    centred text would run past the figure top, and wide tick labels can push the key footnote or
    a status line past the right edge. Keys can also exceed the width left by a multiline y label.
    Character budgets come from the measured text extents, so only the line breaks change. Text
    inside the canvas is untouched.
    """
    fig.draw_without_rendering()
    changed = False
    label = ax.yaxis.label
    box = label.get_window_extent()
    if label.get_text() and not (box.y0 >= 0 and box.y1 <= fig.bbox.height):
        text = label.get_text()
        budget = max(1, int(len(text) * ax.get_window_extent().height / box.height))
        label.set_text(_wrap_lines(text, budget))
        changed = True
        # Wrapping the rotated label changes the left margin and moves the key. Measure
        # annotations only after constrained layout has placed them against that margin.
        fig.draw_without_rendering()
    legend = ax.get_legend()
    if legend is not None:
        box = legend.get_window_extent()
        if box.x1 > fig.bbox.width + 1:
            labels = legend.get_texts()
            widest = max(text.get_window_extent().width for text in labels)
            available = fig.bbox.width - box.x0 - (box.width - widest) - 4
            for text in labels:
                width = text.get_window_extent().width
                if width > available:
                    longest = max(len(line) for line in text.get_text().split("\n"))
                    text.set_text(_wrap_lines(text.get_text(), max(1, int(longest * available / width))))
            changed = True
            # The footnote is anchored to the legend's bottom, so its extent follows this layout.
            fig.draw_without_rendering()
    for text in ax.texts:
        longest = max((len(line) for line in text.get_text().split("\n")), default=0)
        box = text.get_window_extent()
        if not longest or box.x1 <= fig.bbox.width + 1:
            continue
        budget = max(1, int(longest * (fig.bbox.width - box.x0) / box.width))
        text.set_text(_wrap_lines(text.get_text(), budget))
        changed = True
    return changed


def _panel_key(
    fig: Figure, ax: Axes, ctx: _OverviewContext, panel: str, component_handles: list[tuple[Any, str]],
    fonts: PanelTypography = PANEL_FONTS, *, width_pt: float, below_pt: float,
) -> None:
    """Compact image key below the status strip, outside the data rectangle.

    Visible datasets in request order (``D1 · molecule · metal``), visible references
    on the spectrum panel only (no other panel draws them), then any dataset-local
    component key; the dagger footnote follows whenever a keyed metal carries one.
    """
    references = panel == "spectrum"
    handles, _sources = _overview_key(ctx, separator=" · ", references=references)
    handles += component_handles
    if not handles:
        return
    label_width = max(12, int((width_pt - 4 * fonts.tick_pt) / (0.56 * fonts.tick_pt)))
    handles = [(handle, _wrap_lines(text, label_width)) for handle, text in handles]
    # Column width in points: the widest label (DejaVu ~0.56 em) plus handle and spacing (~4 em).
    column_pt = (0.56 * max(len(line) for _handle, text in handles
                           for line in text.splitlines()) + 4) * fonts.tick_pt
    legend = ax.legend(handles=[handle for handle, _text in handles], labels=[text for _handle, text in handles],
                       loc="upper left", bbox_to_anchor=(0, 0),
                       bbox_transform=offset_copy(ax.transAxes, fig=fig, y=-below_pt, units="points"),
                       ncol=max(1, min(len(handles), int(width_pt // column_pt))), frameon=False,
                       fontsize=fonts.tick_pt, borderaxespad=0, borderpad=0)
    if any(map(_dagger, [*ctx.entries, *(ctx.references if references else [])])):
        ax.annotate(UNCONFIRMED_METAL_FOOTNOTE, (0, 0), xycoords=legend, xytext=(0, -3),
                    textcoords="offset points", ha="left", va="top", fontsize=fonts.caption_pt,
                    color="#555555")


def _shift_facets(
    ctx: _OverviewContext, width_in: float, row_in: float, *,
    caption: Caption = "full", fonts: PanelTypography = PANEL_FONTS,
) -> Figure:
    """One facet per visible dataset in request order, sharing x/y limits and ticks."""
    entries = ctx.entries
    ncols = 2 if len(entries) >= 2 and width_in >= SHIFT_FACET_TWO_COLUMN_MIN_IN else 1
    nrows = -(-len(entries) // ncols)
    heading_pt = max(width_in / ncols - _PANEL_MARGIN_IN, 1.0) * 72
    # A brief header carries no method caption; the dagger footnote stays whenever a metal needs it.
    header = [] if caption == "brief" else textwrap.wrap(
        _overview_caption_text("shift", ctx.show_spots),
        int(max(width_in - 0.3, 1.0) * 72 / (0.56 * fonts.caption_pt)), break_on_hyphens=False)
    if any(_dagger(entry) for entry in entries):
        header.append(UNCONFIRMED_METAL_FOOTNOTE)
    # Header band in points: margin, title, gap, caption lines, margin.
    title = textwrap.fill(OVERVIEW_TITLES["shift"][0],
                          max(12, int((width_in - 0.3) * 72 / (0.56 * fonts.title_pt))))
    title_pt = 6 + 1.3 * fonts.title_pt * (title.count("\n") + 1)
    header_in = (title_pt + 4 + 1.25 * fonts.caption_pt * len(header) + 8) / 72
    requested = header_in + nrows * row_in
    fig = Figure(figsize=(width_in, requested))
    engine = ConstrainedLayoutEngine(rect=(0, 0, 1, 1 - header_in / requested))
    fig.set_layout_engine(engine)
    grid = fig.add_gridspec(nrows, ncols)
    facets: list[tuple[Axes, CohortEntry, list[Series], list[tuple[Any, str]], bool]] = []
    for index, entry in enumerate(entries):
        lead = facets[0][0] if facets else None
        ax = fig.add_subplot(grid[index // ncols, index % ncols], sharex=lead, sharey=lead)
        start = len(ctx.rows)
        handles = _draw_overview({"shift": ax}, ctx, [entry])
        # Hidden SPOT detail bounds the axes without artists; that is still evidence.
        evidence = ax.has_data() or bool(np.isfinite(ax.dataLim.get_points()).all())
        facets.append((ax, entry, ctx.rows[start:], handles, evidence))
    shared = any(facet[4] for facet in facets)
    for ax, entry, _rows, _handles, evidence in facets:
        ax.set_label("shift")
        ax.set_gid(entry.cohort_id)
        ax.set_title(_facet_heading(ctx, entry, heading_pt, fonts.label_pt), loc="left", fontsize=fonts.label_pt)
        ax.set_xlabel("Applied potential (mV)", fontsize=fonts.label_pt)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: format_millivolt(v, unit=False)))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _p: format_wavenumber(x)))
        ax.set_ylabel(OVERVIEW_TITLES["shift"][1], fontsize=fonts.label_pt)
        # Every facet must read on its own, so no shared tick labels are hidden.
        ax.tick_params(labelsize=fonts.tick_pt, labelbottom=True, labelleft=True)
        if shared:
            ax.axhline(0, color="#999999", lw=0.6, zorder=0.5)
            ax.grid(alpha=0.15)
        if not evidence:
            ax.text(0.5, 0.5, "No eligible stored evidence", transform=ax.transAxes,
                    ha="center", va="center", fontsize=fonts.caption_pt)
    # Status strips wrap to the laid-out facet width and list every entry.
    facet_pt = _axes_width_pt(fig, facets[0][0])
    offset = _panel_strip_offset(fonts)
    for ax, _entry, rows, handles, _evidence in facets:
        lines = _overview_status(ax, "shift", ctx, rows, facet_pt, strip_pt=fonts.caption_pt, offset=offset,
                                 extra=_paired_spot_counts(rows))
        if handles:
            # Dataset-local component key below the status strip, outside the data rectangle.
            below = offset + _LINE_PITCH_EM * fonts.caption_pt * lines + 3
            ax.legend(handles=[handle for handle, _text in handles], labels=[text for _handle, text in handles],
                      loc="upper left", bbox_to_anchor=(0, 0),
                      bbox_transform=offset_copy(ax.transAxes, fig=fig, y=-below, units="points"),
                      frameon=False, fontsize=fonts.caption_pt, borderaxespad=0, borderpad=0)
    lead = facets[0][0]
    if shared:
        # Shared axes autoscale over every facet's data limits (hidden SPOT detail and zero
        # included); freezing them keeps one range whether or not SPOT detail is drawn.
        lead.autoscale_view()
        lead.set_xlim(voltage_axis_limits(ctx.voltage_domain)
                      if ctx.voltage_domain is not None else lead.get_xlim())
        lead.set_ylim(lead.get_ylim())
        if lead.get_ylim()[1] - lead.get_ylim()[0] < 0.5:
            lead.yaxis.set_major_locator(MultipleLocator(0.1))
    else:
        lead.set_xticks([])
        lead.set_yticks([])
    # A facet row grows only when its text would leave too little data height.
    height = _fit_rows(fig, [[facet[0] for facet in facets[r * ncols:(r + 1) * ncols]] for r in range(nrows)],
                       header_in, requested)
    fig.set_size_inches(width_in, height)
    engine.set(rect=(0, 0, 1, 1 - header_in / height))
    fig.text(0.12 / width_in, 1 - 6 / 72 / height, title, fontsize=fonts.title_pt,
             ha="left", va="top")
    if header:
        fig.text(0.12 / width_in, 1 - (title_pt + 4) / 72 / height, "\n".join(header),
                 fontsize=fonts.caption_pt, color="#555555", ha="left", va="top")
    return fig


def _dagger(item: CohortEntry | ReferenceEntry) -> bool:
    """A recorded metal folder label that is not confirmed; a missing folder has nothing to mark."""
    return item.metal_folder_label is not None and not item.metal_confirmed


def _metal_text(item: CohortEntry | ReferenceEntry) -> str:
    return f"{metal_group(item.metal_folder_label)}{'†' if _dagger(item) else ''}"


def _facet_heading(
    ctx: _OverviewContext, entry: CohortEntry, width_pt: float, label_pt: float = PANEL_LABEL_PT,
) -> str:
    """Short key, then the electrode reference; neither metal nor reference is inferred."""
    key = (f"{ctx.prefixes[entry.cohort_id]} · {entry.molecule} · {_metal_text(entry)} · "
           + ", ".join(_peak_label(ctx, entry.cohort_id, peak)
                       for peak in ctx.peak_selections.get(entry.cohort_id, ()) or (None,)))
    width = int(width_pt / (0.56 * label_pt))
    return "\n".join([*textwrap.wrap(key, width, break_on_hyphens=False), ELECTRODE_REFERENCE_NOT_RECORDED])


def _paired_spot_counts(rows: list[Series]) -> list[str]:
    """Paired-SPOT count behind each plotted shift mean, counted from the stored ledger rows."""
    spots = [r for r in rows if r["panel"] == "shift" and r["kind"] == "spot"]
    counts = {sum(voltage in spot["x"] for spot in spots if spot["label"] == mean["label"])
              for mean in rows if mean["panel"] == "shift" and mean["kind"] == "mean" for voltage in mean["x"]}
    if not counts:
        return []
    if len(counts) == 1:
        return [f"n={counts.pop()} independent SPOTs; no cross-dataset pairing"]
    return ["n varies; see counts by potential"]


def render_multicohort_figures(comparison: StoredComparison, output: str | Path) -> dict[str, Any]:
    """Write PNGs plus a finite JSON ledger of all data series; never replace output."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    ledger: dict[str, Any] = {"schema_version": 1, "figures": [], "series": []}
    groups = list(dict.fromkeys([e.metal_group for e in comparison.request.cohorts]
                               + [metal_group(e.metal_folder_label) for e in comparison.request.references]))
    with MATPLOTLIB_LOCK:
        for group_index, metal in enumerate(groups):
            builders = [
                ("Q1", lambda: build_slope_figure(comparison, metal, "Q1")),
                ("Q2", lambda: build_slope_figure(comparison, metal, "Q2")),
                ("Q3", lambda: build_relative_a_figure(comparison, metal)),
                ("Q4", lambda: build_shape_figure(comparison, metal)),
            ]
            molecules = list(dict.fromkeys(e.molecule for e in _entries(comparison, metal)))
            builders += [(f"side-{i + 1}", lambda m=m: build_side_by_side_figure(comparison, m, metal))
                         for i, m in enumerate(molecules)]
            for quantity, builder in builders:
                fig, rows = builder()
                name = f"metal-{group_index + 1}-{quantity}.png"
                fig.savefig(output / name, dpi=130)
                fig.clear()
                ledger["figures"].append({"figure": name, "quantity": quantity, "metal": metal})
                ledger["series"].extend({"figure": name, **row} for row in rows)
    with (output / "figures.json").open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(ledger, stream, ensure_ascii=False, allow_nan=False, indent=2)
    return ledger
