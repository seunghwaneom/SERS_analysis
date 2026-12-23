"""Bootstrap eligibility, controls and submission of the reviewed values."""
from __future__ import annotations

from functools import partial
from html import escape
from typing import TYPE_CHECKING, Any, cast

import panel as pn

from sers_core.ui_text import tr

from ..widgets import AccessibleCheckbox

if TYPE_CHECKING:
    from .potential import PotentialResponseSection


_MODEL_OPTIONS = {model: model for model in ("R", "S", "RS", "R_W", "RS_W", "E3")}
BOOTSTRAP_MODELS = {"Choose a fitted model": None, **_MODEL_OPTIONS}


def bootstrap_model_options() -> dict[str, str | None]:
    return {
        tr("Choose a fitted model", "적합된 모형 선택"): None,
        **_MODEL_OPTIONS,
    }


def valid_bootstrap_models(result: Any, settings: Any) -> tuple[str, ...]:
    """Models fitted in *every* group, narrowed to those configured.

    A model missing from one group cannot be bootstrapped across the set, so
    the intersection is the honest offer rather than the union.
    """
    payload = result.to_payload() if result is not None else {}
    groups = payload.get("groups", ()) if isinstance(payload, dict) else ()
    model_sets = [
        {str(model_id) for model_id in group.get("models", {})}
        for group in (groups if isinstance(groups, (tuple, list)) else ())
        if isinstance(group, dict) and isinstance(group.get("models", {}), dict)
    ]
    if not model_sets:
        return ()
    valid = set.intersection(*model_sets)
    configured = getattr(settings, "models", ())
    if configured:
        valid.intersection_update(str(model_id) for model_id in configured)
    return tuple(sorted(valid))


def _bootstrap_integer(value: Any, minimum: int) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return value >= minimum and (isinstance(value, int) or value.is_integer())


def build_bootstrap(self: PotentialResponseSection, css: list[str]) -> None:
    self.replicates = pn.widgets.IntInput(
        label=tr("moving-block bootstrap replicates (0=disabled)",
                 "moving-block bootstrap 반복 수 (0=비활성)"),
        value=0, start=0, step=1, stylesheets=css)
    self.block_size = pn.widgets.IntInput(
        label=tr("bootstrap block size", "bootstrap 블록 크기"), value=8, start=1, step=1, stylesheets=css)
    self.seed = pn.widgets.IntInput(
        label=tr("bootstrap seed", "bootstrap 난수 시드"), value=1337, start=0, step=1, stylesheets=css)
    self.model = pn.widgets.Select(
        label=tr("bootstrap model (select a fitted model)", "bootstrap 모형 (적합된 모형 선택)"),
        options=bootstrap_model_options(), value=None, stylesheets=css)
    self.shared = AccessibleCheckbox(
        label=tr("compatible native grids: share blocks across voltages",
                 "호환 원 격자: 전위 간 블록 공유"),
        value=False, stylesheets=css)
    for widget in (self.replicates, self.model, self.block_size, self.seed):
        widget.param.watch(lambda _e: self._sync_validation(), "value")
    self.model_hint = pn.pane.HTML(sizing_mode="stretch_width", stylesheets=css)
    self.validate_button = pn.widgets.Button(
        label=tr("Optional · run bootstrap validation", "선택 · bootstrap 검증 실행"),
        disabled=True, stylesheets=css,
        description=tr("Needs a positive replicate count and a model fitted in the "
                       "current result.",
                       "양의 replicate 수와 현재 결과에 적합된 모델이 필요합니다."))
    self.validate_button.on_click(self._on_validate)


def _validation_ready(self: PotentialResponseSection) -> bool:
    workflow = self.state.workflow
    valid = valid_bootstrap_models(workflow.potential_result,
                                   workflow.potential_settings)
    return (
        not workflow.busy
        and not workflow.potential_form_blocked
        and workflow.potential_result is not None
        and _bootstrap_integer(self.replicates.value, 1)
        and _bootstrap_integer(self.block_size.value, 1)
        and _bootstrap_integer(self.seed.value, 0)
        and self.model.value in valid
    )


def _on_validate(self: PotentialResponseSection, _event: Any) -> None:
    if not self._validation_ready():
        self.state.notice = tr(
            "Choose a positive replicate count and block size, a nonnegative seed, "
            "and a fitted model from the current result.",
            "반복 수와 블록 크기는 양의 정수, 시드는 0 이상의 정수로 입력하고 "
            "현재 결과에서 적합된 모형을 선택하세요.",
        )
        self.state.refresh(force=True)
        return
    self.state.execute(
        partial(
            self.state.workflow.validate_potential_response,
            n_replicates=int(cast(int, self.replicates.value)),
            block_size=int(cast(int, self.block_size.value)),
            seed=int(cast(int, self.seed.value)),
            shared_across_voltages=bool(self.shared.value),
            model_id=str(self.model.value),
        ),
        tr("Potential-response bootstrap validation", "Potential-response bootstrap 검증"),
    )


def _sync_validation(self: PotentialResponseSection) -> None:
    workflow = self.state.workflow
    valid = valid_bootstrap_models(workflow.potential_result,
                                   workflow.potential_settings)
    self.model_hint.object = (
        f'<p class="sers-evidence">{escape(tr("Valid fitted models:", "유효한 적합 모형:"))} '
        f'{", ".join(valid)}</p>' if valid else
        '<p class="sers-muted-note">'
        + escape(tr(
            "Run potential-response first; no fitted model is available.",
            "Potential-response를 먼저 실행하세요. 사용 가능한 적합 모형이 없습니다.",
        ))
        + "</p>"
    )
    self.validate_button.disabled = not self._validation_ready()
