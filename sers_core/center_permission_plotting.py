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
