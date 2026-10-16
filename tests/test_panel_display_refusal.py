import pytest

from sers_panel import display
from sers_panel.display import format_refusal_text

CORE_REFUSALS = (
    "Draft lifecycle is not eligible for promotion.",
    "Promotion requires selected regions.",
    "Promotion requires exactly one final decision per selected region.",
)


@pytest.mark.parametrize("message", CORE_REFUSALS)
def test_english_refusal_text_hides_engine_terms(message):
    formatted = format_refusal_text(message)

    assert formatted != message
    assert "lifecycle" not in formatted.lower()
    assert "promotion" not in formatted.lower()


def test_unknown_refusal_text_passes_through():
    message = "A new core refusal."

    assert format_refusal_text(message) == message


@pytest.mark.parametrize("message", CORE_REFUSALS)
def test_korean_refusal_uses_the_korean_table(korean_interface, message):
    assert format_refusal_text(message) == display._REFUSAL_KO[message]
