"""Potential response entries controls."""

from __future__ import annotations

from sers_core.session_workflow import SessionWorkflow


def test_potential_controls_survive_a_refresh_as_the_same_instances():
    """A poll must never replace a control the analyst is part-way through.

    The surface this replaces had to keep widget-producing cells out of the
    poll path to achieve this. Here the controls are built once, so the
    contract becomes: refreshing does not swap them, and an entered value
    survives.
    """
    from sers_panel.sections.potential import PotentialResponseSection
    from sers_panel.state import SessionState
    from sers_core.session_workflow import SessionWorkflow

    state = SessionState(SessionWorkflow())
    try:
        section = PotentialResponseSection(state)
        before = (
            section.form.widgets["source"],
            section.replicates,
            section.export_path,
        )
        section.export_path.value = "/tmp/keep-me"
        section.replicates.value = 7

        for _ in range(3):
            state.refresh(force=True)

        after = (
            section.form.widgets["source"],
            section.replicates,
            section.export_path,
        )
        assert all(a is b for a, b in zip(before, after))
        assert section.export_path.value == "/tmp/keep-me"
        assert section.replicates.value == 7
    finally:
        state.workflow.close()


def test_potential_controls_are_reachable_by_public_names():
    """Controls are attributes of the section, not private locals."""
    from sers_panel.sections.potential import PotentialResponseSection
    from sers_panel.state import SessionState
    from sers_core.session_workflow import SessionWorkflow

    state = SessionState(SessionWorkflow())
    try:
        section = PotentialResponseSection(state)
        for name in ("form", "replicates", "block_size", "seed", "model",
                     "shared", "export_path", "review_button", "run_button",
                     "validate_button", "export_button"):
            assert hasattr(section, name), name
            assert not name.startswith("_")
    finally:
        state.workflow.close()


def test_session_bootstrap_validation_passes_explicit_model_to_shared_helper(
    monkeypatch,
):
    workflow = SessionWorkflow()
    calls = []

    class _Result:
        def to_payload(self):
            return {"groups": [{"models": {"RS": {}}}]}

    settings = object()
    workflow._state.potential_result = _Result()  # type: ignore[assignment]
    workflow._state.potential_settings = settings  # type: ignore[assignment]

    def _validate(result, configured, **kwargs):
        calls.append((result, configured, kwargs))
        return result

    monkeypatch.setattr(
        "sers_core.session_workflow.validate_potential_response_result", _validate
    )
    workflow.validate_potential_response(
        n_replicates=2,
        block_size=4,
        seed=12,
        shared_across_voltages=True,
        model_id="RS",
    )
    assert calls
    assert calls[0][2]["n_replicates"] == 2
    assert calls[0][2]["block_size"] == 4
    assert calls[0][2]["seed"] == 12
    assert calls[0][2]["shared_across_voltages"] is True
    assert calls[0][2]["model_id"] == "RS"
    assert callable(calls[0][2]["cancel_check"])
