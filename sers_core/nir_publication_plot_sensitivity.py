"""Four-quantity model/baseline sensitivity with separate failures."""
from __future__ import annotations

from textwrap import fill
from typing import Final, assert_never

from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from .nir_publication_plot_common import (
    RecordGroup,
    compact_record_label,
    configure_figure,
)
from .nir_publication_plot_types import PublicationFigureAsset, PublicationPlotRow
from .nir_publication_result import PublicationQuantificationResult
from .visuals import VisualStyle


QUANTITIES: Final = ("center", "fwhm", "height", "area")


def build_sensitivity(
    result: PublicationQuantificationResult,
    group: RecordGroup,
    style: VisualStyle,
) -> PublicationFigureAsset:
    group_id = "model-baseline-sensitivity"
    figure = Figure(figsize=(11.0, 9.0))
    axes = figure.subplots(3, 2)
    quantity_axes = dict(zip(QUANTITIES, axes.flat[:4], strict=True))
    failure_axis = axes[2, 0]
    status_axis = axes[2, 1]
    rows: list[PublicationPlotRow] = []
    positions = {quantity: 0 for quantity in QUANTITIES}
    failure_labels: list[str] = []
    units = str(group.records[0].record.metadata.get("intensity_units", "unknown"))
    quantity_units = {
        "center": "cm^-1",
        "fwhm": "cm^-1",
        "height": units,
        "area": f"{units} cm^-1",
    }
    for record in group.records:
        for variant in record.variants:
            match variant.operational_validity.status:
                case "fit_succeeded":
                    if variant.quantities is None:
                        continue
                    for component in variant.components:
                        quantity = variant.quantities.components[component.quantity_index]
                        values = (
                            quantity.center_cm1,
                            quantity.fwhm_cm1,
                            quantity.height,
                            quantity.area,
                        )
                        errors = quantity.standard_errors
                        for quantity_index, (name, value) in enumerate(
                            zip(QUANTITIES, values, strict=True)
                        ):
                            position = positions[name]
                            positions[name] += 1
                            error = None if errors is None else errors[quantity_index]
                            gid = (
                                f"{group_id}:{group.scope_id}:{record.record_id}:"
                                f"{variant.variant_id}:{component.component_id}:{name}"
                            )
                            axis = quantity_axes[name]
                            color = (
                                style.success
                                if component.validity.status == "supported"
                                else style.warning
                            )
                            axis.plot(
                                [position], [value], marker="o",
                                linestyle="none", color=color, gid=gid,
                            )
                            if error is not None:
                                axis.errorbar(
                                    [position], [value], yerr=[error],
                                    fmt="none", ecolor=color, capsize=3,
                                )
                            rows.append(
                                PublicationPlotRow(
                                    group_id, group.scope_id, record.cohort_id,
                                    group.region_id, record.record_id,
                                    variant.variant_id, component.component_id,
                                    component.quantity_index,
                                    record.identity.physical_spot,
                                    record.identity.repeated_scan,
                                    record.identity.potential_value_v,
                                    f"sensitivity_{name}", name,
                                    float(position), value, value, error,
                                    quantity_units[name],
                                    variant.quantities.uncertainty_kind,
                                    component.validity.status,
                                    variant.operational_validity.status,
                                    variant.role, variant.baseline_method,
                                    None, None, None, None, None,
                                    component.validity.reasons, gid,
                                    uncertainty_unavailable_reason=(
                                        variant.quantities.uncertainty_unavailable_reason),
                                )
                            )
                case "fit_failed" | "not_attempted":
                    position = len(failure_labels)
                    label = (
                        f"{compact_record_label(record)} / {variant.variant_id}"
                        f" / {', '.join(variant.operational_validity.reasons)}"
                    )
                    failure_labels.append(fill(label, width=42))
                    gid = (
                        f"{group_id}:{group.scope_id}:{record.record_id}:"
                        f"{variant.variant_id}:failure"
                    )
                    failure_axis.scatter(
                        [0.0], [position], marker="x", color=style.error, gid=gid,
                    )
                    rows.append(
                        PublicationPlotRow(
                            group_id, group.scope_id, record.cohort_id,
                            group.region_id, record.record_id,
                            variant.variant_id, None, None,
                            record.identity.physical_spot,
                            record.identity.repeated_scan,
                            record.identity.potential_value_v,
                            "fit_failure", None, 0.0, float(position),
                            None, None, "1", None, None,
                            variant.operational_validity.status,
                            variant.role, variant.baseline_method,
                            None, None, None, None, None,
                            variant.operational_validity.reasons, gid,
                        )
                    )
                case unreachable:
                    assert_never(unreachable)
    for name, axis in quantity_axes.items():
        axis.set(
            xlabel="Retained record/variant index (1)",
            ylabel=f"{name} ({quantity_units[name]})",
            title=name.upper() if name == "fwhm" else name.capitalize(),
        )
        axis.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
    failure_axis.set(
        xlabel="Failed or unattempted status (1)",
        ylabel="Retained case (1)",
        yticks=range(len(failure_labels)),
        yticklabels=failure_labels,
        title="Operational failures",
    )
    status_axis.set_axis_off()
    status_axis.text(
        0.0, 0.95,
        f"Green: publication supported\nAmber: withheld\n"
        f"Indices identify matching CSV rows\n\n"
        f"Retained rows: {len(rows)}\nOperational failures: {len(failure_labels)}",
        va="top",
        color=style.text,
    )
    figure.suptitle(
        "Model and baseline sensitivity\nConditional local +/- 1 SE where available",
        color=style.text,
        fontsize=style.title_size,
    )
    configure_figure(figure, style, f"{group_id}:{group.scope_id}")
    figure.tight_layout()
    return PublicationFigureAsset(
        group_id, group.scope_id, (group.cohort_id,), (group.region_id,),
        figure, tuple(rows), len(rows) - len(failure_labels), len(failure_labels),
        result.diagnostic_sha256, result.protocol_sha256,
        result.corpus_manifest_sha256, result.source_tree_sha256,
    )


def build_failure_asset(
    result: PublicationQuantificationResult,
    style: VisualStyle,
) -> PublicationFigureAsset | None:
    if not result.failures:
        return None
    group_id = "model-baseline-sensitivity"
    scope_id = "archive-failures"
    figure = Figure(figsize=(8.0, 3.8))
    axis = figure.subplots()
    rows: list[PublicationPlotRow] = []
    labels: list[str] = []
    for index, failure in enumerate(result.failures):
        gid = f"{group_id}:{scope_id}:{failure.record_id}"
        labels.append(
            f"{failure.record_id} / {failure.diagnostic_state}"
            f" / {', '.join(failure.reasons)}"
        )
        axis.scatter([0.0], [index], marker="x", color=style.error, gid=gid)
        rows.append(
            PublicationPlotRow(
                group_id, scope_id, None, None, failure.record_id,
                None, None, None, None, None, None,
                "source_failure", None, 0.0, float(index),
                None, None, "1", None, None, None, None, None,
                None, None, None, None, None, failure.reasons, gid,
            )
        )
    axis.set(
        xlabel="Source status (1)",
        ylabel="Retained failure (1)",
        yticks=range(len(labels)),
        yticklabels=labels,
        title="Unsupported archive inputs",
    )
    configure_figure(figure, style, f"{group_id}:{scope_id}")
    figure.tight_layout()
    return PublicationFigureAsset(
        group_id, scope_id, (), (), figure, tuple(rows),
        0, len(rows), result.diagnostic_sha256, result.protocol_sha256,
        result.corpus_manifest_sha256, result.source_tree_sha256,
    )
