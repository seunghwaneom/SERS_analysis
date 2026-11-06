"""Descriptive figures from checked comparison projections, without raw data or fits."""

from __future__ import annotations

import ast
import json
import re
import textwrap
from collections.abc import Iterator
from contextlib import contextmanager
from functools import cache
from pathlib import Path
from typing import Any, Literal

import matplotlib as mpl
import numpy as np
from matplotlib import font_manager
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from .multicohort_store import StoredComparison
from .multicohort_types import (
    CohortEntry,
    ItemStatus,
    ReferenceRow,
    RegionProjection,
    SpotQuantities,
    metal_group,
)
from .plotting import CM_INV, MATPLOTLIB_LOCK, SPOT_MARKERS

Series = dict[str, Any]
Quantity = Literal["Q1", "Q2", "Q3", "Q4"]
PALETTE = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#6F4E7C")
# Hangul in folder or compound labels otherwise draws as empty boxes. Only
# installed fonts are added, after the configured ones, as glyph fallbacks.
CJK_FALLBACK_FONTS = (
    "Malgun Gothic", "NanumGothic", "Noto Sans CJK KR", "Noto Sans KR",
    "Apple SD Gothic Neo", "AppleGothic", "WenQuanYi Zen Hei",
)
STATE_TEXT = {
    "pending": "pending", "needs_analyst_decision": "needs analyst decision",
    "membership_mismatch": "source files changed", "failed": "analysis failed", "cancelled": "cancelled",
}
# A drive letter, UNC share, POSIX root or quoted list starts a path: a note keeps the text before it.
_PATH_START = re.compile(r"[A-Za-z]:[\\/]|\\\\|(?<![\w.])/(?=\w)|\['")


@cache
def _installed_fallback_fonts() -> tuple[str, ...]:
    installed = {font.name for font in font_manager.fontManager.ttflist}
    return tuple(name for name in CJK_FALLBACK_FONTS if name in installed)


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
    fig.text(
        0.01, 0.012,
        f"{len(entries)} cohort{'' if len(entries) == 1 else 's'}"
        f"{'' if resolved == len(entries) else f' ({resolved} resolved)'} / "
        f"{spots} region-SPOT{'' if spots == 1 else 's'} / "
        f"{records} source record{'' if records == 1 else 's'} | "
        "descriptive, no pooling | metal from folder name\n"
        "C/A: region-window; incompatible stored windows withheld. Shape: native selected-region grids.",
        fontsize=8,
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
        colours = {e.cohort_id: PALETTE[i % len(PALETTE)] for i, e in enumerate(comparison.request.cohorts)}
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
    rows: list[Series], colour: str,
) -> None:
    if entry.cohort_id in comparison.window_conflicts:
        _series(rows, entry, "potential", "unavailable", reason="incompatible_region_windows", region=region.region_id)
        return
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
        ax.plot(potentials, means, color=colour, lw=0.7, alpha=0.5,
                marker=SPOT_MARKERS[index % len(SPOT_MARKERS)], ms=3,
                label=entry.date if index == 0 else "_nolegend_")
        _series(rows, entry, "potential", "spot", potentials, means, spot=spot.spot_id, region=region.region_id)
        for o in valid:
            if o.a_rel is not None:
                ax.errorbar(o.potential_v, o.a_rel, yerr=o.a_rel_se, color=colour, fmt="none", alpha=0.5, lw=0.5)
        _series(rows, entry, "potential", "conditional_se", [o.potential_v for o in valid],
                [o.a_rel for o in valid], spot=spot.spot_id, se=[o.a_rel_se for o in valid], region=region.region_id)
        for v, value in zip(potentials, means):
            per_potential.setdefault(v, []).append(value)
    eligible = sorted(v for v, values in per_potential.items() if len(values) >= 3)
    if eligible:
        medians = [float(np.median(per_potential[v])) for v in eligible]
        ax.plot(eligible, medians, color=colour, lw=2, label=entry.date)
        _series(rows, entry, "potential", "median", eligible, medians, region=region.region_id)


def _shape(
    ax: Axes, entry: CohortEntry, region: RegionProjection, rows: list[Series], colour: str,
) -> None:
    valid: list[SpotQuantities] = [s for s in region.spots if s.shape_x_cm1 and s.shape_reason is None]
    if not valid:
        ax.text(0.02, 0.8, f"{entry.date}: n/a - no supported shape", transform=ax.transAxes, fontsize=8)
        _series(rows, entry, "wavenumber", "unavailable", reason="no_supported_shape", region=region.region_id)
        return
    if any(s.shape_x_cm1 != valid[0].shape_x_cm1 for s in valid):
        ax.text(0.02, 0.8, f"{entry.date}: n/a - native_grid_mismatch", transform=ax.transAxes, fontsize=8)
        _series(rows, entry, "wavenumber", "unavailable", reason="native_grid_mismatch", region=region.region_id)
        return
    x = valid[0].shape_x_cm1
    for spot in valid:
        ax.plot(x, spot.shape_y, color=colour, alpha=0.4, lw=0.6)
        _series(rows, entry, "wavenumber", "spot", x, spot.shape_y, spot=spot.spot_id, region=region.region_id)
    curves = np.asarray([s.shape_y for s in valid])
    mean = np.mean(curves, axis=0)
    ax.plot(x, mean, color=colour, lw=2, label=entry.date)
    _series(rows, entry, "wavenumber", "mean", x, mean.tolist(), region=region.region_id)
    if len(valid) >= 3:
        sd = np.std(curves, axis=0, ddof=1)
        ax.fill_between(x, mean - sd, mean + sd, color=colour, alpha=0.12)
        _series(rows, entry, "wavenumber", "spread_not_se", x, mean.tolist(), sd=sd.tolist(), region=region.region_id)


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
    for entry in entries:
        colour = PALETTE[list(comparison.request.cohorts).index(entry) % len(PALETTE)]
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
        colours = {e.cohort_id: PALETTE[i % len(PALETTE)] for i, e in enumerate(comparison.request.cohorts)}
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
