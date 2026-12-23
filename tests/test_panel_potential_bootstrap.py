"""Panel potential bootstrap."""

from __future__ import annotations

from types import SimpleNamespace
import pytest
from sers_panel.sections.potential import valid_bootstrap_models
from panel_potential_fixtures import session, section


class _Result:
    def __init__(self, groups):
        self._groups = groups

    def to_payload(self):
        return {"groups": self._groups}


class _Settings:
    def __init__(self, models=()):
        self.models = models


def test_only_models_fitted_in_every_group_are_offered():
    result = _Result([
        {"models": {"R": {}, "S": {}, "RS": {}}},
        {"models": {"R": {}, "S": {}}},
    ])
    assert valid_bootstrap_models(result, _Settings()) == ("R", "S")


def test_configured_models_narrow_the_offer_further():
    result = _Result([
        {"models": {"R": {}, "S": {}}},
        {"models": {"R": {}, "S": {}}},
    ])
    assert valid_bootstrap_models(result, _Settings(models=("S",))) == ("S",)


def test_no_result_offers_no_model():
    assert valid_bootstrap_models(None, _Settings()) == ()
    assert valid_bootstrap_models(_Result([]), _Settings()) == ()


def test_validation_needs_a_positive_replicate_count_and_a_fitted_model(session, section):
    section.replicates.value = 0
    assert section._validation_ready() is False
    section._on_validate(None)
    assert "positive replicate" in session.notice


@pytest.mark.parametrize("field, invalid", [
    ("replicates", 0), ("block_size", 0), ("seed", -1), ("seed", True),
    ("seed", None), ("replicates", 1.25), ("block_size", float("inf")),
    ("seed", float("nan")),
])
def test_bootstrap_rejects_invalid_input_before_dispatch(session, section, field, invalid):
    session.workflow._state.potential_result = _Result([{"models": {"R": {}}}])
    session.workflow._state.potential_settings = _Settings(("R",))
    section.model.value = "R"
    section.replicates.value = 1
    section.block_size.value = 1
    section.seed.value = 0
    assert section._validation_ready()
    # Simulate a submitted value before the browser widget can coerce it.
    setattr(section, field, SimpleNamespace(value=invalid))
    assert not section._validation_ready()


def test_bootstrap_worker_uses_the_values_at_submission(session, section, monkeypatch):
    session.workflow._state.potential_result = _Result([{"models": {"R": {}, "S": {}}}])
    session.workflow._state.potential_settings = _Settings(("R", "S"))
    pending, calls = [], []
    monkeypatch.setattr(session, "execute", lambda action, label: pending.append(action))
    monkeypatch.setattr(session.workflow, "validate_potential_response",
                        lambda **kwargs: calls.append(kwargs))
    section.model.value = "R"
    section.replicates.value = 25
    section.block_size.value = 4
    section.seed.value = 0
    section.shared.value = True
    assert not section.validate_button.disabled
    section.validate_button.clicks += 1
    assert len(pending) == 1 and not calls
    section.model.value = "S"
    section.replicates.value = 50
    section.block_size.value = 8
    section.seed.value = 9
    section.shared.value = False
    pending[0]()
    assert calls == [dict(n_replicates=25, block_size=4, seed=0,
                          shared_across_voltages=True, model_id="R")]
