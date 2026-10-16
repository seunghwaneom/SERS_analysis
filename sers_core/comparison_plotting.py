"""Descriptive figures from checked comparison projections, without raw data or fits."""

from __future__ import annotations

import json
import textwrap
from pathlib import Path
from typing import Any, Literal

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from .multicohort_store import StoredComparison
from .multicohort_types import (
    CohortEntry,
    ReferenceRow,
    RegionProjection,
    SpotQuantities,
    metal_group,
)
from .plotting import MATPLOTLIB_LOCK, SPOT_MARKERS

Series = dict[str, Any]
Quantity = Literal["Q1", "Q2", "Q3", "Q4"]
PALETTE = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#6F4E7C")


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


def _reason(comparison: StoredComparison, entry: CohortEntry) -> str:
    status = next((s for s in comparison.statuses if s.item_id == entry.cohort_id), None)
    return "; ".join(status.reasons) if status and status.reasons else (status.state if status else "pending")


def _display_reason(reason: str, width: int = 38) -> str:
    parts = [p.strip().removeprefix("lifecycle=") for p in reason.split(";") if not p.strip().startswith("region-")]
    parts = ["no common C/A window (see table)" if p == "incompatible_region_windows" else p.replace("_", " ") for p in parts]
    return textwrap.fill("; ".join(parts), width=width, break_long_words=False, break_on_hyphens=False)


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
    fig.suptitle(title, fontsize=13)
    fig.text(
        0.01, 0.012,
        f"{len(entries)} cohort{'' if len(entries) == 1 else 's'} / "
        f"{spots} region-SPOT{'' if spots == 1 else 's'} / "
        f"{records} source record{'' if records == 1 else 's'} | "
        "descriptive, no pooling | metal from folder name\n"
        "C/A: region-window; incompatible stored windows withheld. Shape: native selected-region grids.",
        fontsize=8,
    )


def _spot_handles(comparison: StoredComparison, entries: list[CohortEntry]) -> list[Line2D]:
    """Legend proxies for the SPOT markers, which follow SPOT order within a cohort."""
    names: dict[int, set[str]] = {}
    for entry in entries:
        for region in _regions(comparison, entry):
            for index, spot in enumerate(region.spots):
                names.setdefault(index, set()).add(spot.spot_id)
    return [Line2D([], [], ls="none", color="#444444", marker=SPOT_MARKERS[index % len(SPOT_MARKERS)],
                   ms=5, label=f"SPOT {next(iter(ids))}" if len(ids) == 1 else f"SPOT #{index + 1}")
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
            labels.append(entry.date if compact else f"{entry.molecule} | {entry.date}")
            ax.text(0.02, position, "n/a: " + _display_reason(_reason(comparison, entry), 25 if compact else 45),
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
                        label += f"\n~{np.median(centres):.1f} cm-1" if compact else f" (~{np.median(centres):.1f} cm-1)"
                labels.append(label)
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
    if not (ax.lines or ax.collections):
        # No slope at all: no dummy 0-1 scale beside the n/a notes.
        ax.set_xticks([])
    ax.axvline(0, color="#777777", lw=0.6)
    ax.grid(axis="x", alpha=0.2)
    ax.set_xlabel("Slope (cm-1/V)")
    title = "Q1 region-window C: OLS +/-1 SE" if quantity == "Q1" else "Q2 model centre: GLS +/-1 SE"
    if compact:
        ax.set_title(title)
    elif handles := _spot_handles(comparison, entries):
        # Title lifted above the legend row so a narrow forest never overlaps them.
        ax.set_title(title, loc="left", pad=16)
        ax.legend(handles=handles, loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=min(len(handles), 6),
                  fontsize=7, frameon=False, handletextpad=0.2, columnspacing=0.8)
    else:
        ax.set_title(title)


def build_slope_figure(
    comparison: StoredComparison, metal: str, quantity: Literal["Q1", "Q2"] = "Q1",
) -> tuple[Figure, list[Series]]:
    """One metal's forest, retaining unresolved cohorts and unavailable SPOTs."""
    with MATPLOTLIB_LOCK:
        entries = _entries(comparison, metal)
        molecules = list(dict.fromkeys(e.molecule for e in entries))
        molecules += [r.molecule for r in comparison.request.references
                      if metal_group(r.metal_folder_label) == metal and r.molecule not in molecules]
        molecules = list(dict.fromkeys(molecules))
        nrows = sum(sum(r.component_count if quantity == "Q2" else 1 for r in _regions(comparison, e)) or 1
                    for e in entries)
        fig = Figure(figsize=(13, max(4.5, 2.2 + 0.45 * nrows)))
        grid = fig.add_gridspec(max(1, len(molecules)), 2, width_ratios=(4, 1.3),
                               left=0.36, right=0.97 if quantity == "Q1" else 0.92,
                               top=0.83, bottom=0.23, hspace=1.5, wspace=0.6)
        rows: list[Series] = []
        colours = {e.cohort_id: PALETTE[i % len(PALETTE)] for i, e in enumerate(comparison.request.cohorts)}
        # One forest axis keeps cohort/component row order stable; ref strips have their own C scale.
        _forest(fig.add_subplot(grid[:, 0] if quantity == "Q1" else grid[:, :]),
                comparison, entries, quantity, rows, colours)
        if quantity == "Q1":
            for index, molecule in enumerate(molecules):
                ax = fig.add_subplot(grid[index, 1])
                refs = _references(comparison, metal, molecule)
                ax.set_title(f"{molecule}: ref", fontsize=9)
                labels = []
                for i, (owner, row) in enumerate(refs):
                    labels.append(f"{'OCV' if row.kind == 'ocv' else 'non-EC'} {i + 1}")
                    if row.c_cm1 is not None:
                        ax.plot(row.c_cm1, i, "x", color="#666666", ms=5)
                    else:
                        ax.text(0.05, i, "n/a", transform=ax.get_yaxis_transform(), fontsize=8)
                    _reference_series(rows, owner, row, "reference", [] if row.c_cm1 is None else [row.c_cm1], [i])
                ax.set_yticks(range(len(labels)), labels, fontsize=7)
                ax.set_xlabel("Absolute C (cm-1)", fontsize=8)
                ax.tick_params(axis="x", labelsize=7)
                ax.xaxis.set_major_locator(MaxNLocator(nbins=2))
                ax.ticklabel_format(axis="x", style="plain", useOffset=False)
                ax.margins(x=0.2, y=0.25)
                if not refs:
                    ax.text(0.5, 0.5, "no references", transform=ax.transAxes, ha="center", fontsize=8)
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
            unavailable.append(f"{entry.date}: n/a\n{_display_reason(_reason(comparison, entry), 30)}")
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
    if unavailable:
        ax.text(0.03, 0.96, "\n\n".join(unavailable), transform=ax.transAxes, fontsize=7,
                va="top", bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none"})
    # Distinct SPOTs, not SPOT-region pairs: five SPOTs over three regions are five.
    spots = {(e.cohort_id, s.spot_id) for e in entries for r in _regions(comparison, e) for s in r.spots}
    nregions = max((len(_regions(comparison, e)) for e in entries), default=0)
    ax.set_title(f"{molecule} | {len(spots)} SPOT{'' if len(spots) == 1 else 's'}"
                 + (f" x {nregions} regions" if nregions > 1 else ""), fontsize=10)
    if not drawn:
        # Nothing plotted: no dummy 0-1 scale beside the n/a note.
        ax.set_xticks([])
        ax.set_yticks([])
    elif quantity == "Q3":
        ax.axhline(1, color="#777777", lw=0.6)
        ax.set_xlabel("Applied potential (V)")
        ax.set_ylabel("region-window A / SPOT mean")
    else:
        ax.set_xlabel("Wavenumber (cm-1)")
        ax.set_ylabel("Observed / within-SPOT scale")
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
    with MATPLOTLIB_LOCK:
        return _curves(comparison, metal, "Q3")


def build_shape_figure(comparison: StoredComparison, metal: str) -> tuple[Figure, list[Series]]:
    with MATPLOTLIB_LOCK:
        return _curves(comparison, metal, "Q4")


def build_side_by_side_figure(
    comparison: StoredComparison, molecule: str, metal: str,
) -> tuple[Figure, list[Series]]:
    """One molecule and literal metal; experiments are columns, quantities are rows."""
    with MATPLOTLIB_LOCK:
        entries = [e for e in _entries(comparison, metal) if e.molecule == molecule]
        fig = Figure(figsize=(max(6, 4.6 * len(entries)), 13))
        grid = fig.add_gridspec(4, max(1, len(entries)), left=0.16, right=0.91, top=0.91,
                               bottom=0.09, hspace=0.8, wspace=0.6)
        rows: list[Series] = []
        colours = {e.cohort_id: PALETTE[i % len(PALETTE)] for i, e in enumerate(comparison.request.cohorts)}
        for col, entry in enumerate(entries):
            for index, q in enumerate(("Q1", "Q2")):
                ax = fig.add_subplot(grid[index, col])
                _forest(ax, comparison, [entry], q, rows, colours, compact=True)
                if index == 0:
                    ax.set_title(f"{entry.date}\n{ax.get_title()}", fontsize=9)
            for index, q in enumerate(("Q3", "Q4"), start=2):
                _curve_cell(fig.add_subplot(grid[index, col]), comparison, metal, molecule, [entry], q, rows)
        if handles := _spot_handles(comparison, entries):
            fig.legend(handles=handles, loc="center", bbox_to_anchor=(0.5, 0.052),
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
