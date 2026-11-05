"""Manual randomized retry controls for the published final result."""
from html import escape
import io
import json

import panel as pn

from sers_core.ui_text import tr
from . import theme
from .state import SessionState


class RandomRefitControls:
    def __init__(self, state: SessionState) -> None:
        self.state = state
        css = [theme.component_css()]
        self.button = pn.widgets.Button(
            label=tr("Retry random starts", "랜덤 초기값 재피팅"),
            disabled=True, stylesheets=css,
        )
        self.button.on_click(self._retry)
        self.note = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
        self.receipt = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
        self.discard_notice = state.register_discard_notice(
            pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css))
        self.download = pn.widgets.FileDownload(
            label=tr("Download retry record", "재피팅 기록 다운로드"),
            filename="sers-random-refit.json", callback=self.receipt_bytes,
            disabled=True, visible=False, stylesheets=css,
        )
        self.layout = pn.Column(
            self.button, self.note, self.discard_notice, self.receipt, self.download,
            sizing_mode="stretch_width", stylesheets=css,
        )

    def _retry(self, _event) -> None:
        status = self.state.workflow.random_refit_status
        if self.state.busy or not status["eligible"]:
            self.render()
            return
        if not self.state.confirm_discard(("random_refit", status["seed"]), self.discard_notice):
            self.discard_notice.object = (
                '<div class="sers-error" role="alert">' + escape(tr(
                    "A lower-loss result will replace the active result and require a new review. "
                    "The prior result is retained. Press again to run this retry.",
                    "더 낮은 손실의 해가 나오면 현재 결과를 교체하고 다시 검토해야 합니다. "
                    "이전 결과는 보존됩니다. 재피팅하려면 버튼을 한 번 더 누르세요.",
                )) + "</div>"
            )
            return
        self.state.execute(self.state.workflow.retry_withheld,
                           tr("Random-start refit", "랜덤 초기값 재피팅"))

    def receipt_bytes(self) -> io.BytesIO:
        receipt = self.state.workflow.random_refit_receipt
        return io.BytesIO(json.dumps(
            None if receipt is None else dict(receipt),
            ensure_ascii=False, allow_nan=False, indent=2,
        ).encode("utf-8"))

    def render(self) -> None:
        workflow = self.state.workflow
        status = workflow.random_refit_status
        self.button.disabled = self.state.busy or not status["eligible"]
        reasons = {
            "no_final_result": tr("Available after a final analysis.", "최종 분석 후 사용할 수 있습니다."),
            "busy": tr("Wait for the running operation.", "진행 중인 작업이 끝나면 사용할 수 있습니다."),
            "no_withheld_targets": tr(
                "No withheld global matrix is available to retry.",
                "재피팅할 보류 상태의 글로벌 행렬이 없습니다."),
            "unsupported_result": tr(
                "This result lacks the current final-fit audit needed for a comparable retry.",
                "같은 조건으로 재시도하는 데 필요한 최신 최종 피팅 기록이 없습니다."),
            "input_integrity_error": tr(
                "Restore input integrity before retrying.", "입력 무결성 문제를 먼저 해결하세요."),
            "source_binding_error": tr(
                "Source bindings no longer match; reload and review the inputs.",
                "원본 연결이 일치하지 않습니다. 입력을 다시 불러와 검토하세요."),
        }
        reason = "busy" if self.state.busy else str(status["reason"])
        text = reasons.get(reason, reason)
        if reason == "eligible":
            text = tr(
                f"Retry {status['target_count']} complete matrices, "
                f"{status['fit_attempts']} starts each, seed {status['seed']}.",
                f"행렬 {status['target_count']}개 전체를 각각 초기값 "
                f"{status['fit_attempts']}개로 재시도합니다. 시드 {status['seed']}.",
            )
        policy = tr(
            "Keep the lowest native weighted loss, including the original. "
            "Permissions are checked afterwards and can improve or worsen. "
            "An adopted result needs a new review; the prior result is retained.",
            "기존 결과를 포함해 원시 관측의 가중 손실이 가장 낮은 해를 유지합니다. "
            "판정은 이후 다시 계산하므로 허용·보류가 바뀔 수 있습니다. "
            "새 결과 채택 시 다시 검토해야 하며 이전 결과는 보존됩니다.",
        )
        self.note.object = (
            f'<div data-retry-reason="{escape(reason)}" role="status">'
            f'<p class="sers-gate-note">{escape(text)}</p>'
            f'<p class="sers-muted-note">{escape(policy)}</p></div>'
        )
        receipt = workflow.random_refit_receipt
        self.download.disabled = receipt is None
        self.download.visible = receipt is not None
        self.receipt.object = ""
        if receipt is None:
            return
        heading = (
            tr("Lower loss adopted", "더 낮은 손실의 해 채택")
            if receipt["adopted"] else
            tr("Original retained: no lower loss", "더 낮은 손실이 없어 기존 결과 유지")
        )
        parts = [
            '<div data-random-refit-receipt="v1" style="overflow-wrap:anywhere">',
            f'<p><strong>{escape(heading)}</strong> · '
            f'{escape(tr("Seed", "시드"))} {receipt["seed"]} · '
            f'{escape(tr("Starts", "초기값 수"))} {receipt["attempts"]}</p>',
        ]
        labels = {
            "allowed": tr("allowed", "허용"),
            "withheld": tr("withheld", "보류"),
            "not_assessed": tr("not assessed", "미평가"),
        }
        for row in receipt["rows"]:
            prior = row["prior_loss"]
            retry = row["retry_loss"]
            prior_text = tr("unavailable", "없음") if prior is None else f"{prior:.6g}"
            retry_text = tr("unavailable", "없음") if retry is None else f"{retry:.6g}"
            delta = "" if prior is None or retry is None else f" · Δ {retry - prior:+.3g}"
            selected = tr("new fit", "새 해") if row["selected"] == "retry" else tr("original", "기존 해")
            parts.append(
                f'<details data-selected="{row["selected"]}" '
                f'data-prior-loss="{prior}" data-retry-loss="{retry}">'
                f'<summary>{escape(str(row["region_id"]))} · '
                f'{escape(str(row["matrix_id"]))}: {prior_text} → {retry_text} '
                f'({escape(selected)}{delta})</summary><ul>'
            )
            before = {
                (item["sweep_id"], item["component_id"]): item
                for item in row["before_permissions"]
            }
            for after in row["after_permissions"]:
                old = before.get((after["sweep_id"], after["component_id"]))
                old_trend = old["trend_quantification"] if old else "not_assessed"
                old_center = old["center_quantification"] if old else "not_assessed"
                new_trend, new_center = after["trend_quantification"], after["center_quantification"]
                unit = str(after["sweep_id"]).replace("\\", "/").rsplit("/", 1)[-1]
                component = str(after["component_id"]).split("-peak-")[0]
                parts.append(
                    f'<li data-before-trend="{old_trend}" data-after-trend="{new_trend}">'
                    f'{escape(unit)} · {escape(component)}: '
                    f'{escape(tr("centers", "중심"))} {labels[old_center]} → {labels[new_center]} · '
                    f'{escape(tr("trend", "추세"))} {labels[old_trend]} → {labels[new_trend]}'
                    f'<br/>{escape(", ".join(after["reasons"]))}</li>'
                )
            parts.append("</ul></details>")
        parts.append("</div>")
        self.receipt.object = "".join(parts)
