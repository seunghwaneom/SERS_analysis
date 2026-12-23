"""Bilingual method notes for the selected comparison plot and voltage range."""

from __future__ import annotations

from typing import Any

from sers_core.comparison_response_plotting import RESPONSE_OVERLAYS
from sers_core.display_formatting import format_millivolt
from sers_core.ui_text import tr


def response_notes(panel: str, ledger: list[dict[str, Any]]) -> str:
    notes = tr(
        "Dots show means; error bars show sample SD across SPOTs. Repeats are averaged within "
        "each SPOT and potential. Differences pair the same SPOT at measured endpoints. "
        "Common endpoints are shared by every displayed dataset; no interpolation. "
        "Slopes are descriptive OLS of stored centres, not calibrated Stark coefficients. "
        "Shape uses one min-max scale across all observed/fitted potentials per dataset and Region. "
        "The shape map uses continuous intensity colours and adjacent potential cells within each dataset's "
        "measured range on a shared axis spanning all compared measurements. Ticks are spaced at "
        "50 mV when measurements include 50 mV steps, otherwise at 100 mV. "
        "Voltage colours are fixed from −1000 to +1000 mV in 50 mV steps "
        "(nearest step for colour only; outside this range: grey).",
        "평균은 점, 오차막대는 SPOT 간 표본 SD입니다. 반복 측정은 SPOT·전압별로 먼저 평균내고, "
        "같은 SPOT의 실측 전압끼리 차분을 계산합니다. 공통 간격은 표시한 모든 자료가 공유하는 "
        "실측 전압 기준이며 보간하지 않습니다. 기울기는 저장된 중심값의 기술적 OLS이며 보정된 "
        "Stark 계수가 아닙니다. Shape는 자료·Region별 전체 전압의 관측·피팅값에 공통 최소-최대 "
        "정규화를 적용합니다. Shape 맵은 연속형 세기 색상과 빈틈없이 맞닿는 전위 셀을 사용하며, "
        "모든 비교 자료의 측정 범위를 합친 공통 전압축을 사용합니다. 50 mV 간격 측정이 있으면 "
        "눈금도 50 mV 간격으로, 그 외에는 100 mV 간격으로 표시합니다. "
        "전압 색상은 −1000~+1000 mV에서 50 mV 간격으로 고정합니다 "
        "(색상만 가장 가까운 단계 적용, 범위 밖은 회색).",
    )
    if panel in ("shape_full", "shape_full_mean"):
        notes = tr(
            "Each dataset has its own full-range spectrum panel, independent of the selected Regions/peaks. "
            "Each stored spectrum has its full-range background removed using that dataset's saved "
            "background settings before averaging. This correction is for display only. Repeats are averaged within "
            "SPOT/potential, then available SPOTs are weighted equally at each potential; the overall mean "
            "weights all measured potentials equally. One 0–1 min-max scale across potential means is used "
            "for both views of each dataset, so its overall mean need not reach 1. OCV is excluded. "
            "Datasets are not pooled; differing native grids are reported as unavailable. "
            "Native observed coordinates are retained; only baseline estimation may use an interpolated grid. "
            "Nonconverged corrections are included with a warning. Original data and peak fits are unchanged.",
            "선택한 Region·피크와 무관하게 전체 파수 범위의 개형을 자료별 별도 패널에 표시합니다. "
            "각 스펙트럼의 전체 범위에 자료별로 저장된 배경 보정 설정을 적용한 뒤 평균냅니다. "
            "이 보정은 그래프 표시용입니다. 반복 측정을 SPOT·전압별로 먼저 평균낸 뒤 "
            "각 전압에서 측정된 SPOT을 동일 가중치로 평균합니다. 전체 평균은 모든 실측 전압을 동일 가중치로 "
            "평균한 값입니다. 두 보기 모두 자료별 전압 평균 전체에 공통 0–1 최소-최대 정규화를 적용하므로 "
            "전체 평균의 최댓값은 1보다 작을 수 있습니다. OCV는 제외하며 자료를 서로 합산하지 않습니다. "
            "원래 파수 좌표가 다른 경우 미산출 사유를 표시합니다. 관측 좌표는 유지하며 필요한 경우 "
            "배경 추정에만 보간을 사용합니다. 미수렴 보정은 경고와 함께 포함하며 원본과 피팅 결과는 유지합니다.",
        )
    elif panel == "shape_fitted":
        notes = tr(
            "Stored fitted curves only, shown as solid lines without shading. "
            "Au keeps its observed/fitted min-max scale across all potentials. At each exact shared voltage, "
            "the Ag selected-Region curve is multiplied to match the normalized maximum of the one visible "
            "Au dataset of the same molecule. Voltages without a valid Au match keep their own Shape scale; "
            "selecting multiple Regions also keeps each Region's own scale. "
            "the Ag legend reports the matched count. This display scaling removes Ag/Au amplitude differences. "
            "Voltage colours progress smoothly in fixed 50 mV steps; the same potential has the same colour "
            "across datasets. No refitting or interpolation.",
            "저장된 피팅 곡선만 음영 없이 실선으로 표시합니다. Au는 전체 전압의 관측·피팅값 기준 "
            "최소-최대 정규화를 유지합니다. 같은 분자의 표시된 Au가 하나이면, 정확히 같은 실측 전압에서 "
            "Ag의 선택 Region 곡선 최대 높이를 Au의 정규화된 최대 높이에 맞춰 배율 조정합니다. "
            "유효한 Au 대응값이 없는 전압은 기존 Shape 정규화를 유지하며, Ag 범례에 적용 개수를 표시합니다. "
            "여러 Region을 선택한 경우에도 Region별 자체 정규화를 유지합니다. "
            "이 표시 배율은 Ag/Au의 세기 차이를 제거합니다. 전압 색은 고정 50 mV "
            "단계로 부드럽게 이어지며, 같은 전압은 자료에 관계없이 같은 색입니다. 재피팅이나 보간은 하지 않습니다.",
        )
    elif panel in ("response_precision", "response_precision_common_range"):
        notes = tr(
            "Dots show equal-SPOT means; error bars show sample SD of all individual measurements across SPOTs. "
            "A1/A2/B1/B2/B3 contribute five samples from two physical SPOTs. "
            "Slope SD uses every source-identified repeat sweep covering the full measured range. "
            "With one acquisition per SPOT, each slope uses that SPOT's measured range. "
            "SD requires at least two samples; repeat and SPOT counts are distinguished. "
            "Lines are free-intercept descriptive OLS (at least three potentials). Each dataset/peak uses its own "
            "measured 0 V mean; fixed-baseline uncertainty is not propagated.",
            "점은 SPOT 동일 가중치 평균이며, 오차막대는 모든 SPOT의 개별 반복 측정값을 합친 표본 SD입니다. "
            "A1·A2·B1·B2·B3는 반복 n=5, 실제 SPOT n=2로 계산합니다. "
            "기울기 SD는 전체 측정 전위를 포함하는 반복 경로별 기울기를 모두 사용합니다. "
            "SPOT별 측정 경로가 하나씩이면 각 SPOT의 실측 전압 범위를 사용합니다. "
            "SD에는 표본이 최소 2개 필요하며 반복 수와 SPOT 수를 구분해 표시합니다. "
            "직선은 자유절편 OLS입니다(전위 최소 3개). 자료·피크별 실측 0 V 평균을 기준으로 하며 기준 불확도는 전파하지 않습니다.",
        )
        if panel == "response_precision_common_range":
            domain = next((row["range_v"] for row in ledger if row["kind"] == "common_voltage_range"), None)
            range_label = (f"{format_millivolt(domain[0], unit=False)} to {format_millivolt(domain[1])}"
                           if domain is not None else tr("unavailable", "사용 불가"))
            notes = tr(
                f"Common potential range: {range_label}. All displayed dataset/peak measured ranges must overlap. "
                "Each series keeps every measured point inside that interval, even when voltage steps differ. "
                "The OLS and slope SD below use only this range; complete repeat sweeps are checked within it. "
                "No interpolation. ",
                f"공통 전압 범위: {range_label}. 표시된 모든 자료·피크의 측정 범위가 겹치는 구간입니다. "
                "측정 간격이 달라도 구간 안의 실제 측정점을 모두 유지합니다. "
                "아래 OLS와 기울기 SD는 이 구간만 사용하며 반복 경로의 완전성도 구간 안에서 확인합니다. "
                "보간하지 않습니다. ",
            ) + notes.replace("full measured range", "displayed common range").replace(
                "전체 측정 전위", "공통 범위 안의 측정 전위")
    elif panel == "shape_stacking":
        notes = tr(
            "Observed and fitted shapes share one 0–1 min-max scale across all potentials per dataset "
            "and Region, then are stacked using compact offsets proportional to voltage differences. "
            "Within each dataset, Regions with overlapping ranges or gaps up to 10 cm⁻¹ share a panel. "
            "Each Region keeps its own scale and native curve; gaps are not joined. "
            "At each voltage, the observed curve's minimum is shifted to the shared baseline, with its fit "
            "and SD shifted by the same amount (fitted minimum when observations are unavailable). "
            "Peak-to-floor amplitudes and fit residuals are preserved; missing curves leave their slot empty. "
            "Every 100 mV interval has the same spacing; 50 mV has half that spacing. "
            "Solid lines: observed; dashed lines: fitted. Observed SPOT SD is retained in evidence without "
            "shading. The Observed / Fitted legend sits above the plots. "
            "Applied potential is a reference in the right-hand colour key only, including "
            "every 50 mV step when measured.",
            "자료·Region별 전체 전압의 관측·피팅 Shape에 공통 0–1 최소-최대 정규화를 적용해 "
            "표시합니다. 같은 자료에서 표시 범위가 겹치거나 간격이 10 cm⁻¹ 이하인 Region은 한 패널에 묶으며, "
            "각 Region의 정규화와 원래 곡선을 유지하고 빈 구간은 연결하지 않습니다. "
            "실제 전압 차이에 비례하는 좁은 간격으로 쌓습니다. 각 전압에서 관측 곡선의 최솟값을 공통 기준 높이에 "
            "맞추고 피팅값과 SD도 함께 이동합니다(관측값이 없으면 피팅 곡선의 최솟값 기준). "
            "바닥 대비 피크 크기와 관측·피팅 차이는 유지하며, 해당 전압의 곡선이 없는 자료는 그 자리를 비워 둡니다. "
            "100 mV 간격은 항상 일정하며, "
            "50 mV 간격은 그 절반입니다. "
            "실선은 관측값, 점선은 피팅값입니다. 관측 SPOT SD는 근거 데이터에 보존하며 음영은 표시하지 않습니다. "
            "Observed / Fitted 범례는 플롯 위쪽에, 전압은 오른쪽 참고용 색상 범례에만 표시하며, "
            "50 mV 간격 측정이 있으면 "
            "50 mV 간격 라벨을 모두 표시합니다.",
        )
    elif panel == "relative_force_constant":
        notes = tr(
            "κ(V) = [ν(V)/ν(0)]². Each dataset/peak uses its own exact measured applied 0 V; OCV is not 0 V. "
            "Repeats are averaged within SPOT/potential, then SPOTs receive equal weight before squaring "
            "the mean-wavenumber ratio. κ(0) = 1; above 1 means stiffening, below 1 means softening. "
            "This assumes constant effective mode mass and describes normal-mode effective stiffness, "
            "not a local CN bond force constant. Mixed or resonance bands require separate interpretation. "
            "All measured potentials are shown without interpolation or regression. Error bars: sample SD "
            "of squared ratios across SPOTs, or A1/A2/A3 repeat sweeps for a single physical SPOT (n ≥ 2). "
            "All samples use the same fixed dataset/peak ν₀, so spread can remain at 0 V although κ(0) = 1. "
            "Baseline uncertainty is not propagated. Open markers show SPOT means with that same baseline.",
            "κ(V) = [ν(V)/ν(0)]²입니다. 자료·피크별 실제 인가 0 V를 기준으로 하며 OCV는 0 V로 취급하지 않습니다. "
            "반복 측정을 SPOT·전위별로 평균낸 뒤 SPOT을 동일 가중치로 평균한 파수의 비를 제곱합니다. "
            "κ(0) = 1이며, 1보다 크면 경화, 작으면 연화입니다. 유효질량이 일정하다고 가정한 "
            "정상모드의 상대 유효 힘상수이며 CN 결합의 국소 힘상수는 아닙니다. 혼합·공명 밴드는 별도 해석이 필요합니다. "
            "전체 실측 전위를 보간·회귀 없이 표시합니다. 오차막대는 제곱비의 SPOT 간 표본 SD이며, "
            "물리적 SPOT이 하나면 A1/A2/A3 반복 간 SD를 사용합니다(n ≥ 2). 모든 표본에 자료·피크의 "
            "같은 ν₀를 적용하므로 κ(0) = 1이어도 0 V의 산포가 남을 수 있습니다. 기준 불확도는 전파하지 않습니다. "
            "SPOT 상세의 빈 마커도 같은 기준 파수를 사용합니다.",
        )
    elif panel == "relative_force_constant_rate":
        notes = tr(
            "At 0 V, dκ/dV = 2m/ν₀ under a linear wavenumber-response model. Each dataset/peak uses "
            "the free-intercept OLS slope of equal-SPOT mean wavenumbers over its full measured potential "
            "range (at least two potentials), and its own exact measured applied 0 V mean. OCV is excluded. "
            "Au/Ag colours and molecule labels identify separate datasets; they are not pooled. "
            "Error bars are sample SD of 2mᵢ/ν₀ᵢ across SPOTs, or A1/A2/A3 repeat sweeps for one physical SPOT. "
            "Each sample uses its own measured 0 V and full measured range; coverage can differ. "
            "n < 2 means SD unavailable. This is descriptive spread, not SE or CI. Effective mode mass "
            "is assumed constant; the result is not a local CN bond force constant. A potential-independent "
            "multiplicative wavenumber correction cancels from both κ and 2m/ν₀.",
            "파수의 선형 전위 응답을 가정하면 0 V에서 dκ/dV = 2m/ν₀입니다. 각 자료·피크의 전체 측정 "
            "전위 범위에서 SPOT 동일 가중 평균 파수의 자유절편 OLS 기울기 m을 구하고(전위 최소 2개), "
            "자체 실측 인가 0 V 평균 ν₀로 정규화합니다. OCV는 제외합니다. Au/Ag 색상과 분자 라벨로 "
            "자료를 구분하며 합산하지 않습니다. 오차막대는 SPOT별 2mᵢ/ν₀ᵢ의 표본 SD이고, 물리적 SPOT이 "
            "하나면 A1/A2/A3 반복 간 SD입니다. 각 표본의 자체 실측 0 V와 전체 측정 범위를 사용하므로 "
            "측정 범위가 다를 수 있습니다. n < 2이면 SD는 미제공이며, SE나 신뢰구간이 아닙니다. "
            "유효질량이 일정하다는 가정의 정상모드 지표이며 CN 국소 힘상수는 아닙니다. 전위에 무관한 "
            "상수배 파수 보정은 κ와 2m/ν₀의 분자·분모에서 상쇄됩니다.",
        )
    elif panel in RESPONSE_OVERLAYS:
        common_only, relative = RESPONSE_OVERLAYS[panel]
        scope = tr(
            "Au and Ag share one plot at exact measured potentials present in every displayed dataset. "
            if common_only else
            "Au and Ag share one plot using every measured potential of each displayed dataset. ",
            "표시한 모든 Au/Ag 자료에 실제 측정값이 있는 공통 전압만 한 그래프에 겹칩니다. "
            if common_only else
            "각 Au/Ag 자료의 전체 측정 전압을 한 그래프에 겹칩니다. ",
        )
        notes = scope + tr(
            "Points show equal-SPOT means after averaging repeats within each SPOT/potential. "
            "Error bars show sample SD of all individual measurements across SPOTs (n ≥ 2), "
            "so A1/A2/B1/B2/B3 contribute five samples. "
            "Points are not connected. Lines show free-intercept OLS of the displayed means "
            "(at least three distinct potentials), with slope in cm⁻¹ V⁻¹ and R². No interpolation.",
            "점은 반복 측정을 SPOT·전압별로 평균낸 뒤 SPOT을 동일 가중치로 평균한 값입니다. "
            "오차막대는 모든 SPOT의 개별 반복 측정값을 합친 표본 SD입니다(n ≥ 2). "
            "A1·A2·B1·B2·B3는 다섯 표본으로 계산합니다. "
            "점끼리 연결하지 않고 표시된 평균값의 자유절편 OLS 선을 "
            "표시합니다(서로 다른 전압 최소 3개). 기울기는 cm⁻¹ V⁻¹ 단위이며 R²를 함께 표시합니다. 보간하지 않습니다.",
        )
        notes += " " + (tr(
            "Relative values subtract each dataset/peak's own measured 0 V mean. "
            "Baseline uncertainty is not propagated.",
            "상대값은 각 자료·피크의 실측 0V 평균을 빼서 0으로 맞춥니다. 기준 불확도는 전파하지 않습니다.",
        ) if relative else tr(
            "Absolute values show the original fitted wavenumbers without baseline subtraction.",
            "절댓값은 기준값을 빼지 않은 원래 피팅 파수를 표시합니다.",
        ))
    elif panel == "slope_position_sd":
        notes = tr(
            "Each point is one dataset/peak: x = sample SD of individual acquisition OLS slopes (cm⁻¹ V⁻¹), "
            "y = Mean Position SD, the arithmetic mean of per-potential sample SDs of all individual absolute wavenumbers (cm⁻¹), with equal weight per potential. "
            "The metrics remain separate; smaller values indicate less spread, with no combined score or pass threshold. "
            "Each dataset/peak uses its full measured potential range. All repeats across SPOTs contribute separately; "
            "repeated acquisitions need complete sweeps. With one acquisition per SPOT, each free-intercept OLS "
            "uses that SPOT's measured range (at least two potentials). The table reports the mean of individual slopes ± their SD. "
            "Potential ranges and SPOT coverage may differ; counts and missing values are shown below. Mean Position SD requires "
            "at least two distinct measurements at every measured potential; slope SD requires two estimable slopes. "
            "Missing SDs are not zero or omitted from the mean. "
            "No baseline subtraction or interpolation. These are descriptive spreads, not SE or CI.",
            "각 점은 자료·피크 하나입니다. x축은 개별 측정 경로별 OLS 기울기의 표본 SD(cm⁻¹ V⁻¹), "
            "y축은 전압별 모든 개별 측정값의 표본 SD를 동일 가중치로 산술평균한 Mean Position SD(cm⁻¹)입니다. "
            "작을수록 산포가 작으며, 두 지표를 점수로 합치거나 합격 기준을 두지 않습니다. "
            "각 자료·피크의 전체 측정 전압 범위를 사용합니다. 여러 SPOT의 반복 경로를 각각 반영하며, "
            "반복 경로는 전체 측정 전위를 갖춰야 합니다. SPOT별 측정 경로가 하나씩이면 해당 SPOT의 모든 실측 전압(최소 2개)을 사용합니다. "
            "표에는 개별 기울기의 평균 ± SD를 표시합니다. "
            "자료별 전압 범위와 SPOT별 측정 범위, 전압별 SPOT 수가 다를 수 있어 유효 개수와 미산출 값을 함께 표시합니다. "
            "Mean Position SD는 모든 측정 전압에 개별 측정값이 최소 2개 있어야 계산합니다. "
            "기울기 SD에는 계산 가능한 기울기가 최소 2개 필요합니다. 미산출 SD를 0으로 넣거나 "
            "평균에서 제외하지 않습니다. 기준 파수 차감이나 보간은 하지 않습니다. 회귀 표준오차나 신뢰구간이 아닌 기술적 산포입니다.",
        )
    elif panel == "slope_spot_sd":
        notes = tr(
            "Points show the free-intercept OLS slope of the equal-SPOT mean; error bars show the sample "
            "SD of individual acquisition slopes across all SPOTs, not regression SE or CI. "
            "Each dataset uses its full measured potential range; repeated acquisitions need complete sweeps. "
            "With one acquisition per SPOT, each slope uses its measured range (at least two potentials). "
            "n counts estimable slopes; physical SPOT counts are separate. No interpolation or 0 mV baseline is required. "
            "Slopes and SD use one decimal place. "
            "SD requires at least two SPOT slopes or repeat slopes; SPOTs are not independent electrodes.",
            "점은 SPOT을 동일 가중치로 평균한 중심값의 OLS 기울기이며 절편은 자유롭게 추정합니다. "
            "오차막대는 모든 SPOT의 개별 측정 경로별 기울기의 표본 SD로, 회귀 표준오차나 신뢰구간이 아닙니다. "
            "각 자료의 전체 측정 전압 범위를 사용하며, 반복 경로는 전체 측정 전위를 갖춰야 합니다. "
            "SPOT별 측정 경로가 하나씩이면 해당 SPOT의 모든 실측 전압(최소 2개)으로 계산합니다. "
            "n은 기울기를 계산할 수 있는 경로 수이며 실제 SPOT 수와 구분합니다. "
            "보간이나 0 mV 기준값이 필요하지 않습니다. 기울기와 SD는 소수점 첫째 자리까지 "
            "표시합니다. A1·A2·B1·B2·B3가 모두 유효하면 기울기 표본은 5개입니다. "
            "SD에는 SPOT 또는 반복 기울기가 최소 2개 필요하며, SPOT은 독립 전극이 아닙니다.",
        )
    return notes
