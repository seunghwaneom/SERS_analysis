"""Joint role cards and per-role validation feedback."""
from __future__ import annotations

from html import escape
from typing import TYPE_CHECKING, Any

import panel as pn

from sers_core import workspace_ux as ux
from sers_core.ui_text import tr

from .. import theme
from .potential_roles import RoleRow

if TYPE_CHECKING:
    from .potential import PotentialResponseSection


def _role_issues(self: PotentialResponseSection) -> tuple[list[str], str | None, Any]:
    """Per-role problems, the settings-level refusal, and the built settings."""
    issues = []
    used = [(role, row) for role, row in self.joint_roles.items() if row.use.value]
    for role, row in used:
        name = self._joint_role_names.get(role, role)
        # The two fields a reviewer always types are named together; any
        # other refusal is the core's own, from the same payload builder.
        missing = []
        if not str(row.confirmed_by.value).strip():
            missing.append(tr("enter the reviewer", "검토자를 입력하세요"))
        if (str(row.origin.value).strip().casefold() == "manual"
                and not str(row.rationale.value).strip()):
            missing.append(tr("enter a rationale (manual role)",
                              "근거를 입력하세요 (수동 역할)"))
        if missing:
            issue = tr("; ", ", ").join(missing) + "."
        else:
            try:
                row.payload(self._candidate_bounds)
                issue = None
            except (TypeError, ValueError) as error:
                text = str(error)
                issue = text[len(role) + 2:] if text.startswith(f"{role}: ") else text
        if issue:
            issues.append(f"{name} — {issue}")
    if issues or not used or self.state.workflow.potential_review is None:
        return issues, None, None
    try:
        built = self._build_settings()
    except (TypeError, ValueError, KeyError) as error:
        return issues, str(error), None
    return issues, None, built


def _render_role_check(self: PotentialResponseSection) -> None:
    if not self.state.workflow.joint_role_proposals:
        self.role_check.object = ""
        self._role_issue_count = 0
        self._render_joint_progress()
        return
    used = sum(1 for row in self.joint_roles.values() if row.use.value)
    issues, settings_issue, built = self._role_issues()
    self._role_issue_count = len(issues)
    applied = self.state.workflow.potential_settings
    if not used:
        ready, lead, items = False, tr("Include at least one role in the joint fit.",
                                       "결합 피팅에 포함할 역할을 하나 이상 고르세요."), []
    elif issues:
        ready = False
        lead = tr(f"Roles complete: {used - len(issues)} of {used}. Before applying:",
                  f"완료한 역할 {used - len(issues)}/{used}. 적용 전에:")
        items = issues
    elif settings_issue:
        ready, lead, items = False, tr("All roles are complete. One setting stops the apply:",
                                       "역할은 모두 완료했습니다. 적용을 막는 설정:"), [settings_issue]
    # The same comparison the workflow makes before replacing settings.
    elif applied is not None and built.to_dict() == applied.to_dict():
        ready, items = True, []
        lead = tr(f"Applied: these {used} roles and the settings are the current ones.",
                  f"적용됨: 이 역할 {used}개와 설정이 현재 값입니다.")
    elif applied is not None:
        ready, items = False, []
        lead = tr("Changed since the last apply. Apply again to use these values; "
                  "that clears the input approval and any joint result.",
                  "마지막 적용 이후 바뀌었습니다. 이 값을 쓰려면 다시 적용하세요. "
                  "입력 승인과 결합 결과는 해제됩니다.")
    else:
        ready = True
        lead = tr(f"All {used} roles are complete. Apply them together with the settings.",
                  f"역할 {used}개를 모두 완료했습니다. 설정과 함께 적용하세요.")
        items = []
    self.role_check.object = (
        f'<div class="sers-checklist" role="status" data-ready="{str(ready).lower()}">'
        f'<p>{escape(lead)}</p>'
        + ("<ul>" + "".join(f"<li>{escape(item)}</li>" for item in items) + "</ul>"
           if items else "")
        + "</div>"
    )
    self._render_joint_progress()


def _render_joint_roles(self: PotentialResponseSection) -> None:
    proposals = self.state.workflow.joint_role_proposals
    if proposals == self._joint_proposals_key:
        return
    self._joint_proposals_key = proposals
    self.joint_roles = {}
    self._joint_role_names = {}
    css = [theme.component_css()]
    groups = []
    labels = ux.candidate_choice_labels(self._candidate_rows)
    names = self._region_names(())
    for group in proposals:
        region = names.get(group.region_id, group.region_label)
        cards = []
        for proposal in group.rows:
            row = RoleRow(proposal.role, group.region_label, css)
            row.set_candidates(labels)
            row.hydrate({
                "use": True,
                "candidate": proposal.candidate_id if proposal.origin == "automatic" else None,
                "use_candidate_bounds": False,
                "low": proposal.bounds_cm1[0], "high": proposal.bounds_cm1[1],
                "confirmed_by": proposal.confirmed_by,
                "origin": proposal.origin,
                "manual_candidate": proposal.candidate_id if proposal.origin == "manual" else "",
                "rationale": proposal.rationale,
                "center_mode": proposal.center_mode, "width_mode": proposal.width_mode,
            })
            self.joint_roles[proposal.role] = row
            title = tr(f"{region} · Component {proposal.component_index + 1}",
                       f"{region} · 성분 {proposal.component_index + 1}")
            self._joint_role_names[proposal.role] = title
            cards.append(row.joint_layout(css, title))
            for widget in row.fields():
                widget.param.watch(lambda _event: self._render_role_check(), "value")
        low, high = group.bounds_cm1
        count = len(group.rows)
        groups.append(pn.Column(
            pn.pane.HTML(
                f'<h5 class="sers-heading">{escape(region)} · {low:g}–{high:g} cm⁻¹ · '
                + escape(tr(f"{count} component{'' if count == 1 else 's'}",
                            f"성분 {count}개"))
                + '</h5>', stylesheets=css),
            *cards, stylesheets=css, sizing_mode="stretch_width"))
    # The joint roles are the step's own decision, so they sit in the lane;
    # only how centre and width follow potential stays under Advanced.
    self.joint_groups.objects = groups
    factory = getattr(self, "advanced_row_factory", None)
    if factory:
        self.advanced_role_rows.objects = [] if proposals else [
            row.basic_layout(css, getattr(self, "advanced_control_factory", None))
            for row in self.shown_guided_roles().values()
        ]
    self.advanced_role_modes.objects = [
        factory(row) if factory else row.advanced_layout(css)
        for row in (self.joint_roles.values() if proposals
                    else self.shown_guided_roles().values())
    ]
    self._render_role_check()


def _render_roles(self: PotentialResponseSection) -> None:
    review = self.state.workflow.potential_review
    window = review.get("window_cm1") if review else None
    self.window_evidence.object = (
        '<p class="sers-muted-note">'
        + tr("Observed window: ", "관측 창: ")
        + (f"{window[0]:g}–{window[1]:g} cm⁻¹" if window else tr("no review", "review 없음"))
        + '</p><details><summary>' + escape(tr("Details · review identity",
                                               "상세 · 검토 식별값"))
        + f'</summary><pre class="sers-evidence">review_input_sha256: '
        f'{escape(str(self._review_hash()))}</pre></details>'
    )
