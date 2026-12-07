"""Explicit peak-role controls and downloads for CN local-wavenumber plots."""
from __future__ import annotations

import base64
import io
import json
import zipfile
from html import escape

import panel as pn

from sers_core.cn_local_wavenumber import (
    METHODS, PROTOCOL, CNLocalSelection, build_cn_local_figure, cn_local_csv,
    cn_peak_options, compute_cn_local_correction,
)
from sers_core.plotting import MATPLOTLIB_LOCK
from sers_core.ui_text import tr

from . import theme
from .plot_cache import LatestPlot


def _build_exports(results, selections, labels, unavailable, styles):
    """Build from a submitted snapshot; never read or mutate Panel objects."""
    evidence = compute_cn_local_correction(results, selections, labels=labels, unavailable=unavailable)
    with MATPLOTLIB_LOCK:
        fig = build_cn_local_figure(evidence, styles=styles)
        try:
            images = {}
            for fmt in ("png", "pdf", "svg"):
                buffer = io.BytesIO()
                fig.savefig(buffer, format=fmt, dpi=180, bbox_inches="tight")
                images[fmt] = buffer.getvalue()
        finally:
            fig.clear()
    files = {f"CN_local_correction.{fmt}": payload for fmt, payload in images.items()}
    files.update({"CN_local_spots.csv": cn_local_csv(evidence),
                  "CN_local_repeats.csv": cn_local_csv(evidence, repeats=True),
                  "CN_local_summary.csv": cn_local_csv(evidence, summary=True),
                  "CN_local_evidence.json": json.dumps(evidence, ensure_ascii=False, indent=2,
                                                       allow_nan=False).encode("utf-8")})
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, payload in files.items():
            zf.writestr(name, payload)
    return evidence, files, archive.getvalue()


class CNLocalCorrectionView:
    def __init__(self, *, is_active=None):
        css = [theme.component_css()]
        self._css = css
        self._results = {}
        self._labels = {}
        self._styles = {}
        self._unavailable = {}
        self._visible = ()
        self._signature = None
        self._syncing = False
        self._evidence = None
        self._plot_job = None
        self._is_active = is_active or (lambda: True)
        self.choices = {}
        # The existing presentation refresh restores widget values by stable path.
        self.applied_settings = pn.widgets.TextInput(value="", visible=False)
        self.controls = pn.Column(sizing_mode="stretch_width")
        self.notice = pn.pane.HTML(sizing_mode="stretch_width")
        self.figure = pn.pane.HTML(sizing_mode="stretch_width")
        self.downloads = pn.FlexBox(sizing_mode="stretch_width")
        self.details = pn.pane.HTML(sizing_mode="stretch_width")
        self.apply_button = pn.widgets.Button(
            label=tr("Apply CN correction and plot", "CN 보정 적용 · 플롯 그리기"),
            color="primary", stylesheets=css)
        self.apply_button.on_click(self._apply)
        self.card = pn.Card(
            theme.wrapping_prose(tr(
                "Choose the molecule and stored peak for each dataset. PhCCCN: "
                "(2227.8192620 / 2399.6078217) × highest-wavenumber in-phase (≈ 0.92841 × in-phase); "
                "PhCN: 0.95831 × CN; CCPhCN: 0.95824 × CN. "
                "DFT-derived estimates, not observed peaks. Coefficients are assumed constant across "
                "metal and potential. Multiple SPOTs: equal-SPOT mean ± spatial SD after averaging repeats. "
                "One SPOT: mean ± A1/A2/A3 repeat SD. Relative shifts use each SPOT's own measured 0 V "
                "(each repeat's own 0 V for one SPOT); unpaired repeats are excluded from relative results. "
                "The relative 0 V bar shows the corrected reference measurement SD; paired shift SD at 0 V is zero. "
                "SD needs at least two observations and excludes coefficient/model uncertainty. "
                "Lines and slopes use equal-weight, free-intercept OLS of potential means across each series' "
                "full measured range (at least three potentials). Slope labels show ± sample SD across "
                "SPOT slopes (repeat slopes for one SPOT), each fitted over its own full measured range. "
                "At least two estimable slopes are required; this is not regression SE. "
                "Slope and SD are displayed to one decimal. All panels share the potential scale.",
                "자료별 분자와 저장된 피크를 지정하세요. PhCCCN: "
                "(2227.8192620 / 2399.6078217) × 최고파수 in-phase (약 0.92841 × in-phase); "
                "PhCN: 0.95831 × CN; CCPhCN: 0.95824 × CN. 새로 관측된 피크가 아닌 DFT 기반 "
                "추정값이며, 금속·전위에 대해 보정계수가 일정하다고 가정합니다. 여러 SPOT은 반복 평균 후 "
                "동일 가중치의 SPOT 평균±공간 SD, 단일 SPOT은 A1/A2/A3 반복 평균±SD를 표시합니다. "
                "상대값은 각 SPOT의 실제 0 V 기준이며, 단일 SPOT에서는 각 반복 측정의 자체 0 V를 뺍니다. "
                "상대 플롯의 0 V 막대는 보정된 기준 측정값의 SD이며, 자체 차감한 이동량 SD는 0입니다. "
                "자체 0 V가 없는 반복은 상대값에서 제외합니다. SD는 2개 이상일 때만 제공하며 "
                "보정계수·모형 오차는 포함하지 않습니다. 각 계열의 전체 측정 범위에서 전위별 평균에 "
                "동일 가중치·자유 절편 OLS를 적용한 선과 기울기를 표시합니다(전위 3개 이상). "
                "기울기에는 각 SPOT의 전체 측정 범위에서 구한 기울기의 표본 SD를 ±로 표시하며, "
                "단일 SPOT은 반복별 기울기의 SD를 사용합니다. 계산 가능한 기울기가 2개 이상 필요하며 "
                "회귀 표준오차(SE)와는 다릅니다. 기울기와 SD는 소수점 첫째 자리까지 표시합니다. "
                "모든 패널의 전위 축 범위와 눈금을 공유합니다.",
            ), sizing_mode="stretch_width", stylesheets=css),
            self.controls, self.apply_button, self.notice, self.figure, self.downloads,
            pn.Card(self.details, title=tr("Correction evidence and exclusions", "보정 근거 · 제외 사유"),
                    collapsed=True, sizing_mode="stretch_width", stylesheets=css),
            title=tr("DFT-derived CN local wavenumber", "DFT 기반 CN 로컬파수 보정"),
            collapsed=False, visible=False, sizing_mode="stretch_width", stylesheets=css,
        )

    def update(self, results, *, labels=None, styles=None, visible=None, unavailable=None, busy=False):
        labels, styles, unavailable = labels or {}, styles or {}, unavailable or {}
        visible = tuple(results) if visible is None else tuple(visible)
        signature = (tuple((key, id(value)) for key, value in results.items()),
                     tuple(labels.items()), visible, tuple(unavailable.items()), busy)
        self.card.visible = bool(results)
        self.apply_button.disabled = busy or not visible
        if signature == self._signature:
            self._sync_roles()
            if (self._evidence is None and self.applied_settings.value
                    and self.applied_settings.value == self._selection_key()):
                self._apply()
            return
        self._signature = signature
        self._results, self._labels, self._styles = dict(results), dict(labels), dict(styles)
        self._visible, self._unavailable = visible, dict(unavailable)
        self._syncing = True
        try:
            rows = []
            for dataset in visible:
                if dataset not in self.choices:
                    self.choices[dataset] = {
                        "molecule": pn.widgets.Select(
                            label=tr("Molecule / correction", "분자 / 보정식"),
                            options={tr("Do not include", "포함하지 않음"): None, **{m: m for m in METHODS}},
                            value=None, sizing_mode="stretch_width", stylesheets=self._css),
                        "primary": pn.widgets.Select(label="CN", options={"—": None}, value=None,
                                                     sizing_mode="stretch_width", stylesheets=self._css),
                        "in_phase": pn.widgets.Select(label="In-phase", options={"—": None}, value=None,
                                                      sizing_mode="stretch_width", stylesheets=self._css),
                    }
                    for widget in self.choices[dataset].values():
                        widget.param.watch(self._changed, "value")
                controls = self.choices[dataset]
                options = {tr("Select stored peak", "저장된 피크 선택"): None,
                           **{label: key for key, label in cn_peak_options(results.get(dataset))}}
                for role in ("primary", "in_phase"):
                    old = controls[role].value
                    controls[role].options = options
                    controls[role].value = old if old in options.values() else None
                rows.append(pn.Column(
                    pn.pane.HTML("<b>" + escape(labels.get(dataset, dataset)) + "</b>"),
                    theme.responsive_row(*controls.values(), stylesheets=self._css),
                    sizing_mode="stretch_width"))
            self.controls.objects = rows
        finally:
            self._syncing = False
        self._changed()

    def _sync_roles(self):
        for controls in self.choices.values():
            molecule = controls["molecule"].value
            controls["primary"].label = "CN"
            controls["primary"].visible = molecule is not None and molecule != "PhCCCN"
            controls["in_phase"].label = tr("In-phase (highest wavenumber)", "In-phase (최고파수)")
            controls["in_phase"].visible = molecule == "PhCCCN"

    def _selection_key(self):
        return json.dumps({"protocol": PROTOCOL, "selections": {
            key: {role: widget.value for role, widget in self.choices[key].items()}
            for key in self._visible}}, sort_keys=True)

    def _changed(self, _event=None):
        if self._syncing:
            return
        if self._plot_job is not None:
            self._plot_job.invalidate()
        self.apply_button.loading = False
        self._sync_roles()
        self.applied_settings.value = ""
        self._evidence = None
        self.figure.object = ""
        self.downloads.objects = []
        self.details.object = ""
        self.notice.object = "<p role='status'>" + escape(tr(
            "Choose peak roles, then apply to draw the correction.",
            "피크 역할을 지정한 뒤 보정을 적용하면 플롯이 표시됩니다.")) + "</p>"

    def _apply(self, _event=None):
        if self.apply_button.disabled:
            return
        selections = {dataset: CNLocalSelection(c["molecule"].value,
                      c["in_phase" if c["molecule"].value == "PhCCCN" else "primary"].value)
                      for dataset in self._visible
                      if (c := self.choices[dataset])["molecule"].value is not None}
        self._changed()
        if not selections:
            self.notice.object = "<p role='status'>" + escape(tr(
                "Select at least one molecule / correction.", "분자 / 보정식을 하나 이상 선택하세요.")) + "</p>"
            return
        self.apply_button.loading = True
        self.notice.object = "<p role='status'>" + escape(tr(
            "Preparing correction figures and downloads…", "보정 그림과 다운로드를 준비하고 있습니다…")) + "</p>"
        # Capture all inputs on the document thread before starting work.
        key = self._selection_key()
        results, labels = dict(self._results), dict(self._labels)
        unavailable, styles = dict(self._unavailable), dict(self._styles)

        def build():
            return _build_exports(results, selections, labels, unavailable, styles)

        def publish(payload):
            self._publish(payload, key)

        document = pn.state.curdoc
        if document is not None and document.session_context is not None:
            if self._plot_job is None:
                self._plot_job = LatestPlot(document, self._is_active)
            self._plot_job.request(key, build, publish, self._failed)
            return
        try:
            publish(build())
        except Exception as exc:
            self._failed(exc)

    def _failed(self, exc):
        self._changed()
        self.notice.object = "<p role='alert'>" + escape(tr(
            "CN correction unavailable: ", "CN 보정을 표시할 수 없습니다: ") + str(exc)) + "</p>"

    def _publish(self, payload, key):
        evidence, files, archive = payload
        try:
            self._evidence = evidence
            self.figure.object = (
                '<img alt="DFT-derived CN local wavenumber: absolute and own 0 V relative with SPOT or repeat SD; 0 V bar shows reference measurement SD" '
                'style="display:block;width:100%;max-width:1260px;height:auto" src="data:image/png;base64,'
                + base64.b64encode(files["CN_local_correction.png"]).decode("ascii") + '">')
            def download(name, payload, label):
                return pn.widgets.FileDownload(file=io.BytesIO(payload), filename=name, label=label,
                                               embed=True, stylesheets=self._css)
            self.downloads.objects = [
                download("CN_local_correction.png", files["CN_local_correction.png"], "PNG"),
                download("CN_local_spots.csv", files["CN_local_spots.csv"], "SPOT CSV"),
                download("CN_local_repeats.csv", files["CN_local_repeats.csv"], tr("Repeat CSV", "반복 측정 CSV")),
                download("CN_local_summary.csv", files["CN_local_summary.csv"], tr("Mean / SD CSV", "평균 / SD CSV")),
                download("CN_local_correction.zip", archive, tr("Figures + data + evidence ZIP", "그림 + 데이터 + 근거 ZIP")),
            ]
            spots = [row for item in evidence["series"] for row in item["spots"]]
            exclusions = sum(len(item["excluded"]) for item in evidence["series"])
            missing_zero = sum(row["shift_cm1"] is None for row in spots)
            repeat_series = [item for item in evidence["series"] if item.get("sd_basis") == "repeat_sweep"]
            missing_repeat_zero = sum(r["shift_cm1"] is None for item in repeat_series for r in item["repeats"])
            warning_codes = sorted({w for item in evidence["series"] for w in item["warnings"]})
            message = tr(
                f"{len(spots)} SPOT/potential estimates · {exclusions} exclusions · {missing_zero} missing own 0 V.",
                f"SPOT·전위 보정값 {len(spots)}개 · 제외 {exclusions}건 · 자체 0 V 없음 {missing_zero}개.")
            if repeat_series:
                message += tr(
                    f" Single-SPOT datasets: repeat SD ({len(repeat_series)}). "
                    f"Repeat/potential observations without paired 0 V: {missing_repeat_zero}.",
                    f" 단일 SPOT 자료 {len(repeat_series)}개는 반복 SD를 표시합니다. "
                    f"자체 0 V와 짝을 이루지 못한 반복·전위 관측값: {missing_repeat_zero}개.")
            if warning_codes:
                message += " WARN: " + "; ".join(warning_codes)
            self.notice.object = "<p role='status'>" + escape(message) + "</p>"
            self.details.object = "<pre style='white-space:pre-wrap;overflow-wrap:anywhere'>" + escape(
                json.dumps({**{k: v for k, v in evidence.items() if k != "series"},
                            "series": [{k: v for k, v in item.items() if k not in ("spots", "repeats", "summary")}
                                       for item in evidence["series"]]}, ensure_ascii=False, indent=2)) + "</pre>"
            self.applied_settings.value = key
        finally:
            self.apply_button.loading = False
