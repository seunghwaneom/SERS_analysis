"""Label diagnostic gallery figures with the live residual permission policy."""

from matplotlib.figure import Figure

from .center_permissions import CenterTrendPermission


def annotate_center_permissions(
    figure: Figure, permissions: tuple[CenterTrendPermission, ...],
) -> None:
    """Keep stored curves visible without presenting blocked trends as approved."""
    if not permissions or figure._suptitle is None:
        return
    counts = {
        state: sum(item.trend_quantification == state for item in permissions)
        for state in ("allowed", "withheld", "not_assessed")
    }
    note = (
        f"Trend use: {counts['allowed']} allowed / {counts['withheld']} withheld / "
        f"{counts['not_assessed']} not assessed (component/sweep)"
    )
    if counts["withheld"] or counts["not_assessed"]:
        note += "\nBlocked or unassessed trends: displayed values are diagnostic only."
    title = figure._suptitle
    title.set_text(title.get_text() + "\n" + note)
    title.set_gid("center-trend-permission-status")
    figure.set_size_inches(figure.get_figwidth(), figure.get_figheight() + 0.45)
    status = next((text for text in figure.texts
                   if text.get_gid() == "center-quantification-status"), None)
    if status is not None:
        # The permission note expands the title after the summary laid out its
        # status line. Measure the final header before reserving the plot area.
        height = figure.get_figheight()
        figure.suptitle(title.get_text(), y=1 - 0.10 / height)
        figure.draw_without_rendering()
        title_box = title.get_window_extent().transformed(figure.transFigure.inverted())
        status.set_position((0.5, title_box.y0 - 0.08 / height))
        figure.draw_without_rendering()
        status_box = status.get_window_extent().transformed(figure.transFigure.inverted())
        engine = figure.get_layout_engine()
        left, bottom, width, _height = engine.get()["rect"]
        engine.set(rect=(left, bottom, width, status_box.y0 - 0.10 / height - bottom))
