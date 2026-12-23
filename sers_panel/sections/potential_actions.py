"""Submitted source, experiment, joint fit and result approval actions."""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from sers_core import workspace_ux as ux
from sers_core.ui_text import tr

if TYPE_CHECKING:
    from .potential import PotentialResponseSection


def _on_form_submitted(self: PotentialResponseSection, values: dict[str, Any]) -> None:
    """A submit while busy retires that generation instead of reconfiguring."""
    workflow = self.state.workflow
    if workflow.busy:
        self.state.execute(
            workflow.block_form_submission_while_busy,
            tr("Potential-response settings changed while busy", "계산 중 Potential-response 설정 변경"),
            background=False,
        )
        return

    def apply_form() -> None:
        guided = ux.metadata_override_payload({
            key[5:]: value for key, value in values.items() if key.startswith("meta_")
        })
        path = str(values["metadata_path"]).strip()
        if guided and path:
            raise ValueError(tr(
                "Use either the guided metadata inputs or a JSON file, not both.",
                "메타데이터는 안내 입력과 JSON 파일 중 하나만 사용하세요. 둘 다 유지할 수 없습니다."))
        source = str(values["source"]).strip()
        if not source:
            raise ValueError(tr("Enter the potential-response source path.",
                                "Potential-response source 경로를 입력하세요."))
        workflow.configure_potential_response(
            source,
            settings=str(values["settings_path"]).strip() or None,
            metadata_overrides=path or (guided or None),
            window_cm1=(values["window_low"], values["window_high"]),
        )

    self.state.execute(
        apply_form,
        tr("Potential-response settings applied", "Potential-response 설정 적용"),
        background=False,
    )


def _on_experiment(self: PotentialResponseSection, _event: Any) -> None:
    experiment = self.experiment_select.value
    if not experiment:
        return
    self.state.execute(
        lambda: self.state.workflow.select_potential_response_experiment(experiment),
        tr("Choose potential-response experiment", "Potential-response 실험 선택"),
        background=False)


def _review_hash(self: PotentialResponseSection) -> str | None:
    review = self.state.workflow.potential_review
    return review.get("input_sha256") if review else None


def _apply_settings(self: PotentialResponseSection, settings: Any, *, imported_from: str = "") -> None:
    workflow = self.state.workflow
    current = workflow.potential_settings
    submitted = settings.to_dict()
    if current is not None and current.to_dict() == submitted:
        self.state.clear_discard()
    elif not self.state.confirm_discard(
        ("joint_fit", "settings", imported_from, submitted),
        self.import_discard_notice if imported_from else self.apply_discard_notice,
    ):
        return
    workflow.apply_reviewed_potential_response_settings(settings)
    if imported_from:
        self._hydrate()


def _on_apply_roles(self: PotentialResponseSection, _event: Any) -> None:
    if self.apply_blocked_reason() is not None:
        return

    def action() -> None:
        self._apply_settings(self._build_settings())

    self.state.execute(action, tr("Apply roles · settings", "역할·설정 적용"),
                       background=False)


def _on_apply_json(self: PotentialResponseSection, _event: Any) -> None:
    if self.apply_blocked_reason() is not None:
        return

    def action() -> None:
        path = str(self.settings_import_path.value).strip()
        if not path:
            raise ValueError(tr("Enter the path of the settings file to import.",
                                "가져올 설정 파일 경로를 입력하세요."))
        text = Path(path).read_bytes().decode("utf-8")
        settings = ux.parse_settings_import(text, review_input_sha256=self._review_hash())
        self._apply_settings(settings, imported_from=path)

    self.state.execute(action, tr("Apply settings JSON", "설정 JSON 적용"),
                       background=False)


def _on_joint(self: PotentialResponseSection, _event: Any) -> None:
    workflow = self.state.workflow
    if workflow.busy or not self._resolved_a():
        self.state.notice = tr("Confirm the A model and run the final analysis first.",
                               "먼저 A 모델을 확정하고 최종 결과를 실행하세요.")
        self.state.refresh(force=True)
        return
    self.state.execute(workflow.initialize_joint_from_confirmed_a,
                       tr("Review C raw data with the confirmed A regions",
                          "A 확정 영역으로 C 원자료 검토"))


def _on_run(self: PotentialResponseSection, _event: Any) -> None:
    reason = self.run_blocked_reason()
    if reason is not None:
        self.state.notice = reason
        self.state.refresh(force=True)
        return
    if not self.state.confirm_discard(("joint_fit", "run"), self.run_discard_notice):
        return
    self.state.execute(self.state.workflow.run_approved_potential_response,
                       tr("Potential-response observed profile fit",
                          "Potential-response 관측 profile 피팅"))


def _on_prepare_result_review(self: PotentialResponseSection, _event: Any) -> None:
    reason = self.prepare_result_review_blocked_reason()
    if reason is not None:
        self.state.notice = reason
        self.state.refresh(force=True)
        return
    self.state.execute(
        self.state.workflow.prepare_potential_result_review,
        tr("Prepare potential-response result review reference",
           "Potential-response 결과 검토 reference 준비"),
    )


def _on_approve_result_review(self: PotentialResponseSection, _event: Any) -> None:
    reason = self.approve_result_review_blocked_reason()
    if reason is not None:
        self.state.notice = reason
        self.state.refresh(force=True)
        return
    self.state.execute(
        self.state.workflow.approve_potential_result_review,
        tr("Approve potential-response result review", "Potential-response 결과 검토 승인"),
        background=False,
        defer=True,
    )
