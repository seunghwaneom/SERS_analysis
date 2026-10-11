"""The analyst-facing language of the interactive surfaces.

English is the default.  Korean is selected with ``SERS_UI_LANGUAGE=ko`` or
the Panel launcher's ``--lang ko``.  Only display text follows this setting:
identities, machine codes, numerical results and the contents of exported
files never depend on it, so two runs in different languages stay
byte-comparable.

Call sites keep both wordings side by side, which keeps a translation next to
the text it translates and makes a missing one impossible::

    tr("Apply settings", "설정 적용")
    tr(f"{count} files loaded.", f"파일 {count}개를 불러왔습니다.")

The language is process-wide and read at call time, so text built after
:func:`set_language` follows the new setting.
"""

from __future__ import annotations

import os

#: Supported interface languages, the default first.
LANGUAGES: tuple[str, ...] = ("en", "ko")

#: Environment variable that selects the interface language.
LANGUAGE_ENV = "SERS_UI_LANGUAGE"


def _normalize(code: str | None) -> str:
    text = str(code or "").strip().lower().replace("_", "-")
    primary = text.split("-", 1)[0]
    if primary not in LANGUAGES:
        raise ValueError(
            f"Unsupported interface language {code!r}; choose one of "
            f"{', '.join(LANGUAGES)}."
        )
    return primary


def _initial_language() -> str:
    try:
        return _normalize(os.environ.get(LANGUAGE_ENV) or LANGUAGES[0])
    except ValueError:
        # An unusable setting must not stop the surface from starting.
        return LANGUAGES[0]


_language = _initial_language()


def language() -> str:
    """The active interface language code."""
    return _language


def set_language(code: str) -> str:
    """Select the interface language and return the normalized code."""
    global _language
    _language = _normalize(code)
    return _language


def is_korean() -> bool:
    return _language == "ko"


def tr(en: str, ko: str) -> str:
    """The wording for the active language."""
    return ko if _language == "ko" else en


def count_noun(count: int, singular: str, plural: str | None = None) -> str:
    """``"1 record"`` / ``"3 records"``: an English count with its noun."""
    noun = singular if count == 1 else (plural or singular + "s")
    return f"{count} {noun}"
