"""Tabulate the response ledger with its stored coverage, omissions and warnings."""

from __future__ import annotations

from html import escape
from typing import TYPE_CHECKING, Any

from sers_core.display_formatting import format_measurement, format_millivolt, format_wavenumber
from sers_core.ui_text import tr

if TYPE_CHECKING:
    from .comparison import ComparisonSection


def response_table(self: ComparisonSection, panel: str, ledger: list[dict[str, Any]]) -> str:
    table_rows = []
    for row in ledger:
        if row.get("kind") == "interval":
            table_rows.append("<tr>" + "".join(f"<td>{escape(str(value))}</td>" for value in (
                self._response_series_label(row),
                f'{format_millivolt(row["low_v"], unit=False)} → {format_millivolt(row["high_v"], unit=False)}',
                row["count"], format_wavenumber(row["mean"]), format_wavenumber(row["sd"]),
                format_wavenumber(row["spread"]),
            )) + "</tr>")
    th_dataset = escape(tr("Dataset", "자료"))
    th_dataset_peak = escape(tr("Dataset / peak", "자료 / 피크"))
    th_interval = escape(tr("Interval (mV)", "전압 간격 (mV)"))
    th_spot_n = escape(tr("SPOT n", "SPOT 수"))
    th_potential = escape(tr("Potential (mV)", "전위 (mV)"))
    th_sd_basis = escape(tr("SD basis", "SD 기준"))
    th_sd_n = escape(tr("SD n", "SD 표본 수"))
    th_full_range = escape(tr("Full range (mV)", "전체 범위 (mV)"))
    th_measured_k = escape(tr("Measured K", "측정 전위 수 K"))
    to_sep = tr("to", "~")
    repeat_label = tr("repeat", "반복")

    summary = ("<details><summary>" + escape(tr("Interval values", "전압 간격별 값"))
               + f'</summary><div style="overflow-x:auto"><table><thead><tr><th>{th_dataset}</th>'
               f'<th>{th_interval}</th><th>{th_spot_n}</th>'
               f'<th>{escape(tr("Mean (cm⁻¹)", "평균 (cm⁻¹)"))}</th>'
               f'<th>{escape(tr("SD (cm⁻¹)", "표준편차 (cm⁻¹)"))}</th>'
               f'<th>{escape(tr("Max − min (cm⁻¹)", "최대 − 최소 (cm⁻¹)"))}</th>'
               "</tr></thead><tbody>" + "".join(table_rows) + "</tbody></table></div></details>" if table_rows else "")
    if panel == "relative_force_constant":
        force_rows = []
        for row in ledger:
            if row.get("kind") != "relative_force_constant":
                continue
            values = (self._response_series_label(row), format_millivolt(row["potential_v"], unit=False),
                      row["spot_count"], format_wavenumber(row["position_cm1"]),
                      format_wavenumber(row["baseline_cm1"]), f'{row["kappa"]:.6f}',
                      format_measurement(row["kappa"], row["kappa_sd"])[1],
                      repeat_label if row["sd_basis"] == "repeat_sweep" else "SPOT", row["sample_count"])
            force_rows.append("<tr>" + "".join(f"<td>{escape(str(value))}</td>" for value in values) + "</tr>")
        if force_rows:
            summary = ('<details><summary>' + escape(tr("Relative force constant values", "상대 힘상수 값"))
                       + '</summary><div style="overflow-x:auto"><table data-force-constant-summary><thead><tr>'
                       f'<th>{th_dataset_peak}</th><th>{th_potential}</th><th>{th_spot_n}</th>'
                       '<th>ν (cm⁻¹)</th><th>ν(0) (cm⁻¹)</th><th>κ (1)</th>'
                       f'<th>{escape(tr("κ SD (fixed ν₀)", "κ SD (고정 ν₀)"))}</th>'
                       f'<th>{th_sd_basis}</th><th>{th_sd_n}</th>'
                       '</tr></thead><tbody>' + "".join(force_rows) + '</tbody></table></div></details>')
    if panel == "relative_force_constant_rate":
        rate_rows = []
        for row in ledger:
            if row.get("kind") != "relative_force_constant_rate":
                continue
            potentials = row["potentials_v"]
            rate, sd = format_measurement(row["rate_per_v"], row["rate_sd_per_v"])
            values = (self._response_series_label(row),
                      f'{format_millivolt(potentials[0], unit=False)} {to_sep} {format_millivolt(potentials[-1], unit=False)}',
                      len(potentials), format_wavenumber(row["baseline_cm1"]),
                      f'{row["mean_fit"]["slope_cm1_per_v"]:.6g}', rate, sd,
                      f'{row["rate_percent_per_v"]:.4g}',
                      repeat_label if row["sd_basis"] == "repeat_sweep" else "SPOT", row["sample_count"])
            rate_rows.append("<tr>" + "".join(f"<td>{escape(str(value))}</td>" for value in values) + "</tr>")
        if rate_rows:
            summary = ('<details><summary>' + escape(tr("Relative force constant rate values", "상대 힘상수 변화율 값"))
                       + '</summary><div style="overflow-x:auto"><table data-force-rate-summary><thead><tr>'
                       f'<th>{th_dataset_peak}</th><th>{th_full_range}</th><th>{th_measured_k}</th><th>ν(0) (cm⁻¹)</th>'
                       '<th>m (cm⁻¹ V⁻¹)</th><th>dκ/dV (V⁻¹)</th><th>SD (V⁻¹)</th><th>100 × dκ/dV (%/V)</th>'
                       f'<th>{th_sd_basis}</th><th>{th_sd_n}</th></tr></thead><tbody>' + "".join(rate_rows)
                       + '</tbody></table></div></details>')
    if panel == "slope_position_sd":
        metric_rows, coverage_rows = [], []
        for row in ledger:
            if row.get("kind") != "reproducibility":
                continue
            label = self._response_series_label(row)
            stats = row["slope_summary"]
            potentials = row["potentials_v"]
            potential_range = (f'{format_millivolt(potentials[0], unit=False)} {to_sep} '
                               f'{format_millivolt(potentials[-1], unit=False)}')
            values = (label, format_wavenumber(stats["mean"]), format_wavenumber(stats["sd"]),
                      format_wavenumber(row["position_sd_mean_cm1"]), stats["count"],
                      row["total_spot_count"], potential_range, row["potential_count"],
                      row["position_valid_potential_count"],
                      repeat_label if row["sd_basis"] == "repeat_sweep" else "SPOT")
            metric_rows.append("<tr>" + "".join(f"<td>{escape(str(value))}</td>" for value in values) + "</tr>")
            for position in row["position_rows"]:
                values = (label, format_millivolt(position["potential_v"], unit=False),
                          position["count"], format_wavenumber(position["sd"]), position["sd_count"],
                          repeat_label if position["sd_basis"] == "repeat_measurement" else "SPOT")
                coverage_rows.append("<tr>" + "".join(f"<td>{escape(str(value))}</td>" for value in values) + "</tr>")
        if metric_rows:
            summary = ('<div style="overflow-x:auto"><table data-reproducibility-summary><thead><tr>'
                       f'<th>{th_dataset}</th>'
                       f'<th>{escape(tr("Mean slope (cm⁻¹ V⁻¹)", "평균 기울기 (cm⁻¹ V⁻¹)"))}</th>'
                       f'<th>{escape(tr("Slope SD (cm⁻¹ V⁻¹)", "기울기 SD (cm⁻¹ V⁻¹)"))}</th>'
                       f'<th>{escape(tr("Mean Position SD (cm⁻¹)", "평균 위치 SD (cm⁻¹)"))}</th>'
                       f'<th>{escape(tr("Slope sample n", "기울기 표본 수"))}</th>'
                       f'<th>{escape(tr("Total SPOT n", "전체 SPOT 수"))}</th>'
                       f'<th>{th_full_range}</th><th>{th_measured_k}</th>'
                       f'<th>{escape(tr("Position SD valid K", "위치 SD 유효 K"))}</th>'
                       f'<th>{th_sd_basis}</th></tr></thead><tbody>'
                       + "".join(metric_rows) + '</tbody></table></div><details><summary>'
                       + escape(tr("SPOT counts and SD at each measured potential", "전체 측정 전압별 SPOT 수와 SD"))
                       + f'</summary><div style="overflow-x:auto"><table><thead><tr><th>{th_dataset}</th>'
                       f'<th>{th_potential}</th><th>{th_spot_n}</th>'
                       f'<th>{escape(tr("Position SD (cm⁻¹)", "위치 SD (cm⁻¹)"))}</th>'
                       f'<th>{escape(tr("SD sample n", "SD 표본 수"))}</th><th>{th_sd_basis}</th>'
                       '</tr></thead><tbody>' + "".join(coverage_rows) + '</tbody></table></div></details>')
    unavailable = list(dict.fromkeys((row.get("cohort", ""), row.get("reason", "unavailable"))
                                    for row in ledger if row.get("kind") == "unavailable"))
    reasons = "".join("<p>" + escape(f"{cohort}: {reason}") + "</p>" for cohort, reason in unavailable)
    warnings = list(dict.fromkeys((row.get("cohort", ""), row["reason"])
                                 for row in ledger if row.get("kind") == "warning"))
    reasons += "".join('<p data-response-warning="1">' + escape(
        f"WARN · {cohort}: {reason} · " + tr("Stored values shown.", "저장값을 표시합니다."))
        + "</p>" for cohort, reason in warnings)
    return summary + reasons
