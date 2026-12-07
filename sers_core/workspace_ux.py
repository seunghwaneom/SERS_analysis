"""Presentation helpers for the three analyst workspaces.

This module is deliberately free of any UI framework, workflow state and
numerical validation.  It only reshapes existing evidence (admission ledgers,
reviews, summaries) into rows a surface can render, and it reads presentation
defaults from the installed dataclasses so the UI can never invent its own
scientific defaults.  The sole settings/band validator remains
``PotentialResponseSettings.from_dict``/``BandRole.from_dict``.

Display text follows the active interface language of :mod:`sers_core.ui_text`
and is resolved at call time.  Functions whose names end in ``_ko`` keep those
names for compatibility but return text in the active language.  Uppercase
catalogue constants (``MODEL_CATALOG``, ``ROLE_CATALOG``, ``SOURCE_MODES``)
keep their original Korean wording; surfaces call :func:`model_catalog`,
:func:`role_catalog` and :func:`source_modes` instead.  Dict keys, machine
codes and data values (such as :data:`UNKNOWN_INTENSITY_UNIT`) never depend on
the language.
"""

from __future__ import annotations

import dataclasses
import json
import math
import os
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from .potential_response_types import BandRole, PotentialResponseSettings
from .potential_response_form import (
    parse_potential_response_form,
    potential_response_form_from_settings,
)
from .rejection_catalog import describe_rejection
from .spot_summary import summary_cohort_id
from .ui_text import tr

# ---------------------------------------------------------------------------
# Design tokens (DESIGN.md section 2 and 4; no component may invent a colour)
# ---------------------------------------------------------------------------

UX_TOKENS: dict[str, str] = {
    "canvas": "#F2F0E9",
    "surface": "#FBFAF6",
    "surface_alt": "#E9EEE9",
    "ink": "#173034",
    "muted": "#647477",
    "border": "#C8D0C8",
    "header": "#123638",
    "header_muted": "#B9CECB",
    "accent": "#087F78",
    "accent_dark": "#075F5B",
    "accent_soft": "#D6EAE6",
    "signal": "#E4A13A",
    "danger": "#A9473F",
    "danger_soft": "#F4DEDA",
    "danger_hover": "#E9C7C1",
    "white": "#FFFFFF",
    "disabled": "#A6AFAC",
    "header_accent": "#7ED7CF",
    "trace_grid": "#2B5556",
    "trace_grid_dark": "#20494A",
    "trace_line": "#65D7CE",
    "trace_muted": "#8BB2AF",
}

UX_SPACE: dict[str, str] = {
    "space-1": "4px",
    "space-2": "8px",
    "space-3": "12px",
    "space-4": "16px",
    "space-5": "20px",
    "space-6": "24px",
}

UX_FONTS: dict[str, str] = {
    "display": "Georgia, serif",
    "ui": "Bahnschrift, 'Segoe UI', sans-serif",
    "data": "'Cascadia Mono', Consolas, monospace",
}


def token(name: str) -> str:
    """Return one design-system colour; unknown names fail loudly."""
    return UX_TOKENS[name]


def design_tokens_css() -> str:
    """Emit the DESIGN.md palette/spacing as CSS custom properties."""
    lines = [f"  --sers-{name.replace('_', '-')}: {value};"
             for name, value in UX_TOKENS.items()]
    lines += [f"  --sers-{name}: {value};" for name, value in UX_SPACE.items()]
    lines += [f"  --sers-font-{name}: {value};" for name, value in UX_FONTS.items()]
    body = "\n".join(lines)
    return (
        "<style>\n:root {\n" + body + "\n}\n"
        ".sers-card { border: 1px solid var(--sers-border);"
        " border-radius: var(--sers-space-1);"
        " padding: var(--sers-space-4);"
        " margin-bottom: var(--sers-space-3);"
        " background: var(--sers-surface); }\n"
        ".sers-overline { font-family: var(--sers-font-data);"
        " font-size: 0.75rem; letter-spacing: 0.08em; text-transform: uppercase;"
        " color: var(--sers-muted); }\n"
        ".sers-evidence { font-family: var(--sers-font-data);"
        " font-size: 0.82rem; color: var(--sers-ink);"
        " background: var(--sers-surface-alt);"
        " border-left: var(--sers-space-1) solid var(--sers-accent);"
        " padding: var(--sers-space-2); overflow-wrap: anywhere; }\n"
        ".sers-blocked { font-family: var(--sers-font-ui);"
        " color: var(--sers-danger); }\n"
        "</style>"
    )


# ---------------------------------------------------------------------------
# Installed dataclass defaults (never hand-copied into the notebook)
# ---------------------------------------------------------------------------


def _json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_safe(item) for item in value]
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return value
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        return float(value)
    raise TypeError(f"Unsupported presentation default: {type(value).__name__}")


def settings_field_defaults() -> dict[str, Any]:
    """Return every non-band ``PotentialResponseSettings`` default, JSON-safe.

    A future field without a default fails here instead of silently vanishing
    from the guided form.
    """
    defaults: dict[str, Any] = {}
    for field in dataclasses.fields(PotentialResponseSettings):
        if field.name == "bands":
            continue
        if field.default is not dataclasses.MISSING:
            value = field.default
        elif field.default_factory is not dataclasses.MISSING:
            value = field.default_factory()
        else:
            raise ValueError(
                f"PotentialResponseSettings.{field.name} has no default; the guided "
                "form cannot represent it without dropping data"
            )
        defaults[field.name] = _json_safe(value)
    return defaults


MODEL_CATALOG: dict[str, str] = {
    "R": "CC 중심 기울기 0 · 재분배 자유 · 로그폭 기울기 0",
    "S": "CC 중심 기울기 내부 쌍 mA / high mB · 재분배 0 · 로그폭 기울기 0",
    "RS": "CC 중심 기울기 내부 쌍 mA / high mB · 재분배 자유 · 로그폭 기울기 0",
    "R_W": "CC 중심 기울기 0 · 재분배 자유 · 성분별 자유 로그폭",
    "RS_W": "CC 중심 기울기 내부 쌍 mA / high mB · 재분배 자유 · 성분별 자유 로그폭",
    "E3": "세 성분별 독립 중심 · record별 자유 면적 · 상수폭 대조",
}

_MODEL_CATALOG_EN: dict[str, str] = {
    "R": "CC center slope 0 · free redistribution · log-width slope 0",
    "S": "CC center slopes inner pair mA / high mB · redistribution 0 · log-width slope 0",
    "RS": "CC center slopes inner pair mA / high mB · free redistribution · log-width slope 0",
    "R_W": "CC center slope 0 · free redistribution · free log-width per component",
    "RS_W": (
        "CC center slopes inner pair mA / high mB · free redistribution · "
        "free log-width per component"
    ),
    "E3": (
        "independent center for each of three components · free area per record · "
        "constant-width control"
    ),
}


def model_catalog() -> dict[str, str]:
    """``MODEL_CATALOG`` described in the active interface language."""
    return {
        model: tr(_MODEL_CATALOG_EN[model], meaning)
        for model, meaning in MODEL_CATALOG.items()
    }


CC_ROLES: tuple[str, ...] = ("CC_low", "CC_mid", "CC_high")

ROLE_CATALOG: tuple[tuple[str, str], ...] = (
    ("CN", "선택 · CN 영역 밴드 (검색/보고용 이름이며 화학종 배정이 아님)"),
    ("CC_low", "CC 삼중항 · 낮은 성분 (셋 모두 필요)"),
    ("CC_mid", "CC 삼중항 · 가운데 성분 (셋 모두 필요)"),
    ("CC_high", "CC 삼중항 · 높은 성분 (셋 모두 필요)"),
    ("band_2090", "선택 · 2090 부근 nuisance 밴드"),
    ("band_2176", "선택 · 2176 부근 밴드 (정체성은 확정되지 않음)"),
    ("auxiliary", "선택 · 그 외 보조 nuisance 밴드"),
)

_ROLE_CATALOG_EN: dict[str, str] = {
    "CN": "Optional · CN-region band (a search/report name, not a species assignment)",
    "CC_low": "CC triplet · low component (all three required)",
    "CC_mid": "CC triplet · middle component (all three required)",
    "CC_high": "CC triplet · high component (all three required)",
    "band_2090": "Optional · nuisance band near 2090",
    "band_2176": "Optional · band near 2176 (identity not confirmed)",
    "auxiliary": "Optional · other auxiliary nuisance band",
}


def role_catalog() -> tuple[tuple[str, str], ...]:
    """``ROLE_CATALOG`` with each role described in the active interface language."""
    return tuple(
        (role, tr(_ROLE_CATALOG_EN[role], meaning)) for role, meaning in ROLE_CATALOG
    )


OPTIONAL_ROLES: tuple[str, ...] = tuple(
    role for role, _ in ROLE_CATALOG if role not in CC_ROLES
)

# The ordinary (non-advanced) role row must be able to name a band the candidate
# engine did not discover — the synthetic C fixture finds ~1950/2040/2170/2175/
# 2235 cm-1 but no ~1998 cm-1 CC_mid.  Manual identity therefore lives in the
# basic row: candidate ID, bounds, reviewer, origin and rationale, no JSON.
BASIC_ROLE_FIELDS: tuple[str, ...] = (
    "use", "candidate", "use_candidate_bounds", "low", "high", "confirmed_by",
    "origin", "manual_candidate", "rationale",
)
ADVANCED_ROLE_FIELDS: tuple[str, ...] = ("center_mode", "width_mode")
ROLE_CONTROL_FIELDS: tuple[str, ...] = (*BASIC_ROLE_FIELDS, *ADVANCED_ROLE_FIELDS)

CENTER_MODES: tuple[str, ...] = ("linear", "quadratic", "free")
WIDTH_MODES: tuple[str, ...] = (
    "constant", "loglinear", "split_constant", "split_loglinear",
)
ORIGINS: tuple[str, ...] = ("automatic", "manual")

BACKGROUND_MODES: tuple[str, ...] = ("spline", "polynomial", "polynomial_cubic")
NOISE_MODELS: tuple[str, ...] = ("white", "ar1")


# ---------------------------------------------------------------------------
# Lossless band rows
# ---------------------------------------------------------------------------


def band_row_payload(
    *,
    role: str,
    candidate_id: str,
    bounds_cm1: Sequence[float],
    confirmed_by: str,
    center_mode: str = "linear",
    width_mode: str = "constant",
    origin: str = "automatic",
    rationale: str = "",
) -> dict[str, Any]:
    """Build one complete ``BandRole`` payload; no field is ever omitted."""
    low, high = (float(value) for value in bounds_cm1)
    return {
        "role": str(role).strip(),
        "candidate_id": str(candidate_id).strip(),
        "bounds_cm1": [low, high],
        "confirmed_by": str(confirmed_by).strip(),
        "center_mode": str(center_mode),
        "width_mode": str(width_mode),
        "origin": str(origin).strip(),
        "rationale": str(rationale),
    }


def guided_band_row(
    *,
    role: str,
    candidate_value: Any,
    manual_candidate: str,
    origin: str,
    rationale: str,
    use_candidate_bounds: bool,
    candidate_bounds: Mapping[str, Any],
    low: Any,
    high: Any,
    confirmed_by: str,
    center_mode: str,
    width_mode: str,
) -> dict[str, Any]:
    """Build one guided row from the ordinary controls.

    A manual identity keeps its own ID, bounds and rationale; nothing is ever
    borrowed from, or silently substituted by, a nearby discovered candidate.
    ``BandRole.from_dict`` remains the only validator.
    """
    manual = str(origin).strip().casefold() == "manual"
    typed = str(manual_candidate or "").strip()
    candidate_id = typed if manual and typed else (candidate_value or "")
    if not candidate_id:
        raise ValueError(tr(
            f"{role}: select a reviewed candidate, or enter origin=manual and a manual "
            "candidate_id. A nearby candidate is never assigned in its place.",
            f"{role}: 검토된 후보를 선택하거나 origin=manual과 manual candidate_id를 입력하세요. "
            "가까운 후보를 대신 배정하지 않습니다.",
        ))
    reviewed = candidate_bounds.get(str(candidate_id))
    if use_candidate_bounds:
        if not reviewed:
            raise ValueError(tr(
                f"{role}: candidate {candidate_id} has no reviewed bounds. Bounds are "
                "never borrowed from another candidate, so enter the lower and upper "
                "bounds (cm⁻¹) directly.",
                f"{role}: 검토된 bounds가 없는 후보입니다({candidate_id}). "
                "다른 후보의 bounds를 빌려 쓰지 않으므로 하한·상한(cm⁻¹)을 직접 입력하세요.",
            ))
        bounds = reviewed
    else:
        if low is None or high is None:
            raise ValueError(tr(
                f"{role}: enter the lower and upper bounds (cm⁻¹) directly.",
                f"{role}: 하한과 상한(cm⁻¹)을 직접 입력하세요.",
            ))
        bounds = (low, high)
    payload = band_row_payload(
        role=role, candidate_id=str(candidate_id), bounds_cm1=bounds,
        confirmed_by=confirmed_by, center_mode=center_mode, width_mode=width_mode,
        origin=origin, rationale=rationale,
    )
    BandRole.from_dict(payload)
    return payload


def parse_extra_band_rows(text: str) -> tuple[dict[str, Any], ...]:
    """Parse the advanced custom-role editor, rejecting anything unusable.

    Custom role labels and manual origin/rationale survive here instead of
    being dropped by the guided rows.
    """
    if text is None:
        return ()
    body = str(text).strip()
    if not body:
        return ()
    try:
        payload = json.loads(body)
    except json.JSONDecodeError as error:
        raise ValueError(tr(
            f"Cannot read the extra role rows JSON: {error}",
            f"추가 역할 행 JSON을 읽을 수 없습니다: {error}",
        )) from error
    if not isinstance(payload, list):
        raise ValueError(tr(
            "Extra role rows must be a JSON array.",
            "추가 역할 행은 JSON 배열이어야 합니다.",
        ))
    rows: list[dict[str, Any]] = []
    for index, item in enumerate(payload):
        if not isinstance(item, Mapping):
            raise ValueError(tr(
                f"Extra role row {index + 1} must be an object.",
                f"추가 역할 행 {index + 1}은 객체여야 합니다.",
            ))
        row = {str(key): value for key, value in item.items()}
        # The core loader is the only validator; it rejects unknown or missing
        # fields, so nothing can be silently dropped here.
        BandRole.from_dict(row)
        rows.append(row)
    return tuple(rows)


def json_payload(text: str) -> dict[str, Any]:
    """Parse one imported guided-form payload; anything else is rejected."""
    try:
        payload = json.loads(str(text))
    except json.JSONDecodeError as error:
        raise ValueError(tr(
            f"Cannot read the settings JSON: {error}",
            f"설정 JSON을 읽을 수 없습니다: {error}",
        )) from error
    if not isinstance(payload, Mapping):
        raise ValueError(tr(
            "The settings JSON must be a top-level object.",
            "설정 JSON은 최상위 객체여야 합니다.",
        ))
    return {str(key): value for key, value in payload.items()}


def parse_settings_import(
    text: str, *, review_input_sha256: str | None = None,
) -> PotentialResponseSettings:
    """Accept existing core settings JSON or the lossless UI form wrapper."""
    payload = json_payload(text)
    if "schema_version" not in payload:
        payload = potential_response_form_from_settings(
            PotentialResponseSettings.from_dict(payload)
        )
    return parse_potential_response_form(
        payload, review_input_sha256=review_input_sha256
    )


def band_rows_to_form(
    settings_payload: Mapping[str, Any], rows: Sequence[Mapping[str, Any]],
    *, schema: str,
) -> dict[str, Any]:
    """Assemble the versioned guided-form payload without touching validation."""
    return {
        "schema_version": schema,
        "settings": dict(settings_payload),
        "bands": [dict(row) for row in rows],
    }


# ---------------------------------------------------------------------------
# Guided form hydration: applied settings -> control values -> full payload
# ---------------------------------------------------------------------------

BLANK_ROLE_VALUES: dict[str, Any] = {
    "use": False,
    "candidate": None,
    "use_candidate_bounds": False,
    "low": None,
    "high": None,
    "confirmed_by": "",
    "origin": "automatic",
    "manual_candidate": "",
    "rationale": "",
    "center_mode": "linear",
    "width_mode": "constant",
}

WIDGET_OWNED_SETTINGS: tuple[str, ...] = (
    "models", "background", "knot_spacing_cm1", "baseline_penalty", "noise_model",
    "starts", "max_nfev", "seed", "noise_max_iterations", "noise_tolerance",
    "minimum_points", "eta", "fit_eta", "asymmetry", "fit_asymmetry",
)


def potential_input_key(workflow: Any) -> tuple[Any, ...]:
    """Identity of the reviewed C input and the task-local intake choice.

    The guided role creator is keyed by this value alone. Applying settings or
    approving deliberately leaves it unchanged, so entered role input is never
    rebuilt under the analyst; a new source, window, review digest, experiment
    list or experiment choice does rebuild it.
    """
    review = workflow.potential_review or {}
    return (
        workflow.potential_source,
        tuple(workflow.potential_window_cm1),
        review.get("input_sha256"),
        tuple(workflow.potential_experiments),
        workflow.potential_experiment_id,
        tuple(id(record) for record in workflow.potential_records),
    )


SOURCE_MODES: dict[str, str] = {
    "직접 입력 경로": "text",
    "파일 브라우저 선택 (서버 로컬)": "browser",
}

_SOURCE_MODE_EN: dict[str, str] = {
    "text": "Typed path",
    "browser": "File browser selection (server-local)",
}


def source_modes() -> dict[str, str]:
    """``SOURCE_MODES`` labelled in the active interface language (same codes)."""
    return {
        tr(_SOURCE_MODE_EN[mode], label): mode for label, mode in SOURCE_MODES.items()
    }


def browsed_path(values: Mapping[str, Any], key: str = "browse") -> str:
    """Return a server-local path chosen with the file browser, if any.

    The file browser lists the analysis server's own disk; it is not a browser
    upload, so only its path is used.
    """
    for item in values.get(key) or ():
        path = getattr(item, "path", None)
        if path is None and isinstance(item, Mapping):
            path = item.get("path")
        if path:
            return str(path)
    return ""


def same_source(submitted: str, loaded: str) -> bool:
    """Whether two source strings name the same path.

    The intake form keeps whatever the analyst typed (often forward slashes)
    while the workflow stores the resolved path, so the pending/loaded state
    must compare normalized resolved paths rather than raw text.
    """
    if not str(submitted).strip() or not str(loaded).strip():
        return False
    try:
        left = Path(str(submitted).strip()).expanduser().resolve(strict=False)
        right = Path(str(loaded).strip()).expanduser().resolve(strict=False)
    except (OSError, ValueError):
        return False
    return os.path.normcase(str(left)) == os.path.normcase(str(right))


def source_selection(values: Mapping[str, Any]) -> dict[str, Any]:
    """Resolve the submitted source from the explicitly chosen input mode.

    The mode decides: a previous file-browser selection can never override a
    newly typed path, and an empty choice fails with its own reason instead of
    silently falling back to the other control.
    """
    mode = str(values.get("source_mode") or "text")
    typed = str(values.get("source") or "").strip()
    browsed = browsed_path(values)
    if mode == "browser":
        browser_origin = tr(
            "File browser selection (server-local path · not an upload)",
            "파일 브라우저 선택 (서버 로컬 경로 · 업로드 아님)",
        )
        if len(values.get("browse") or ()) > 1:
            return {
                "path": "",
                "mode": "browser",
                "origin": browser_origin,
                "error": tr(
                    "Select only one ASC file or folder. Multiple paths are never "
                    "combined automatically.",
                    "ASC 파일 또는 폴더 하나만 선택하세요. 여러 경로를 자동으로 합치지 않습니다.",
                ),
            }
        return {
            "path": browsed,
            "mode": "browser",
            "origin": browser_origin,
            "error": None if browsed else tr(
                "File browser mode is selected. Select a server-local file or folder, "
                "or switch to typed-path mode.",
                "파일 브라우저 모드입니다. 서버 로컬 파일/폴더를 선택하거나 직접 입력 모드로 바꾸세요.",
            ),
        }
    return {
        "path": typed,
        "mode": "text",
        "origin": tr("Typed path", "직접 입력 경로"),
        "error": None if typed else tr(
            "Typed-path mode is selected. Enter a path or switch to file browser mode.",
            "직접 입력 모드입니다. 경로를 입력하거나 파일 브라우저 모드로 바꾸세요.",
        ),
    }


def warning_digest(warnings: Sequence[str], *, limit: int = 120) -> dict[str, Any]:
    """Keep every warning visible; fold only each one's verbose tail."""
    headlines: list[str] = []
    abbreviated = False
    for warning in warnings:
        text = str(warning)
        headline = text.split(":{", 1)[0] if ":{" in text else text
        if len(headline) > limit:
            headline = headline[:limit].rstrip() + "…"
        if headline != text:
            abbreviated = True
        headlines.append(headline)
    return {
        "headlines": tuple(headlines),
        "abbreviated": abbreviated,
        "count": len(headlines),
    }


@dataclasses.dataclass(frozen=True, slots=True)
class WarningRender:
    """Active-language presentation of a raw warning retained for a details fold.

    The ``headline_ko``/``detail_ko`` field names are historical; they hold text
    in the active interface language.
    """

    headline_ko: str
    detail_ko: str
    severity: str
    raw: str


@dataclasses.dataclass(frozen=True, slots=True)
class RejectionRender:
    """Active-language presentation of a registered assessment rejection code.

    The ``headline_ko``/``detail_ko`` field names are historical; they hold text
    in the active interface language.
    """

    headline_ko: str
    detail_ko: str
    severity: str
    raw: str


_NUMBER_KINDS = frozenset({
    "area", "chi2", "cm1", "cm1_per_v", "counts", "delta_ic", "ic",
    "percent", "uncertainty", "voltage",
})


def _finite_number(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return numeric if math.isfinite(numeric) else None


#: The stable data value :func:`result_intensity_unit` returns when no single
#: intensity unit is proven.  Other modules compare against it and figures use
#: it, so it never follows the interface language; surfaces show it through
#: :func:`display_intensity_unit`.
UNKNOWN_INTENSITY_UNIT = "단위 미상"


def result_intensity_unit(records: Sequence[Any], row_filepaths: Iterable[str]) -> str:
    """Use the shared published-record unit only when it covers every displayed A row."""
    unit_values = [record.metadata.get("intensity_units") for record in records]
    record_paths = {record.filepath for record in records}
    known_unit = unit_values[0].strip() if unit_values and isinstance(unit_values[0], str) else ""
    return (
        known_unit if known_unit and known_unit.casefold() not in (
            "unknown", "none", "units unknown", UNKNOWN_INTENSITY_UNIT
        )
        and all(isinstance(value, str) and value.strip() == known_unit for value in unit_values)
        and all(filepath in record_paths for filepath in row_filepaths)
        else UNKNOWN_INTENSITY_UNIT
    )


def display_intensity_unit(units: str) -> str:
    """Show an intensity unit; the unknown sentinel reads in the active language."""
    if str(units).strip().casefold() in (
        UNKNOWN_INTENSITY_UNIT, "unknown", "units unknown",
    ):
        return tr("units unknown", UNKNOWN_INTENSITY_UNIT)
    return units


def format_measurement_ko(
    value: Any, uncertainty: Any, unit: str,
) -> tuple[str, str]:
    """Pair display precision and append units only to available numbers."""
    from .display_formatting import format_measurement

    numeric = _finite_number(value)
    estimate, error = format_measurement(numeric, _finite_number(uncertainty))
    if numeric is not None and error in {"unavailable", "0"} and unit == "cm⁻¹":
        # Retain the established centre display resolution when no positive SE
        # exists; three significant digits would merge 2240 and 2241 cm^-1.
        estimate = f"{numeric:z.2f}" if numeric == 0 or abs(numeric) >= 0.005 else f"{numeric:z.3g}"
    suffix = f" {unit}" if unit else ""
    return (
        tr("not computable", "계산 불가") if estimate == "unavailable" else estimate + suffix,
        tr("no uncertainty", "불확도 없음") if error == "unavailable" else error + suffix,
    )


def format_number_ko(value: Any, kind: str, *, intensity_unit: str = "counts") -> str:
    """Format a finite stored number for display in the active language.

    The ``_ko`` name is kept for compatibility.  Numeric formatting and units do
    not depend on the language; only the wording for missing values does.

    ``percent`` receives a fraction (for example, ``0.8``) and presents it as
    ``80.0%``.  ``uncertainty`` has no unit of its own because it is used beside
    measurements with different units; an unavailable value is never rendered
    as a zero uncertainty.
    """
    display_kind = str(kind)
    if display_kind not in _NUMBER_KINDS:
        raise ValueError(f"Unsupported number format kind: {display_kind!r}")
    numeric = _finite_number(value)
    if numeric is None:
        return (
            tr("no uncertainty", "불확도 없음") if display_kind == "uncertainty"
            else tr("not computable", "계산 불가")
        )
    if display_kind == "cm1":
        return f"{numeric:,.2f} cm⁻¹"
    if display_kind == "cm1_per_v":
        return f"{numeric:,.3f} cm⁻¹/V"
    if display_kind == "voltage":
        return f"{numeric:,.3f} V"
    if display_kind == "counts":
        return f"{numeric:,.0f} {intensity_unit}"
    if display_kind == "area":
        return f"{numeric:,.1f} {intensity_unit}·cm⁻¹"
    if display_kind == "chi2":
        return f"{numeric:.3g}"
    if display_kind == "ic":
        return f"{numeric:.1f}"
    if display_kind == "delta_ic":
        return f"{numeric:.2f}"
    if display_kind == "percent":
        return f"{numeric * 100.0:.1f}%"
    return f"{numeric:.3g}"


# Each label keeps (English, Korean) side by side and is resolved at call time.
_FIT_FAILED_EN = "No finite fit solution was found. Select the region again."
_FIT_FAILED_KO = "유한한 피팅 해가 없습니다. 영역을 다시 지정하세요."

_STATUS_LABELS: dict[str, dict[str, tuple[str, str]]] = {
    "shell": {
        "busy": ("Busy", "계산 중"),
        "ready": ("Ready", "준비됨"),
        "failed": ("Error", "오류"),
    },
    "admission": {
        "admitted": ("Loaded", "불러옴"),
        "excluded": ("Excluded", "제외됨"),
        "unavailable": ("No information", "정보 없음"),
    },
    "recommendation": {
        "recommended": ("Recommended by AICc", "AICc 기준 권장"),
        "review_required_no_finite_aicc": (
            "Review required: no finite AICc", "유한한 AICc가 없어 검토 필요",
        ),
        "fit_failed": (_FIT_FAILED_EN, _FIT_FAILED_KO),
        "ambiguous": (
            "Review required: models differ only slightly", "모델 차이가 작아 검토 필요",
        ),
        "no_eligible_model": (_FIT_FAILED_EN, _FIT_FAILED_KO),
        "fit_success": ("Fit complete", "피팅 완료"),
        "fitted": ("Fit complete", "피팅 완료"),
    },
    "batch": {
        "not_run": ("Not started", "시작 전"),
        "running": ("Running", "실행 중"),
        "completed_eligible": ("Complete", "완료"),
        "completed_review_required": ("Review required", "검토 필요"),
        "failed": ("Failed", "실패"),
        "cancelled": ("Cancelled", "취소됨"),
    },
    "fit": {
        "fit_success": ("Fit complete", "피팅 완료"),
        "fit_failed": ("Fit failed", "피팅 실패"),
    },
    "c_model": {
        "complete": ("Complete", "완료"),
        "partial": ("Only some results complete", "일부 결과만 완료"),
        "fit_failed": ("Fit failed", "피팅 실패"),
        "fit_success": ("Fit complete", "피팅 완료"),
        "converged": ("Converged", "수렴"),
        "qualified": ("Result with warnings", "경고가 있는 결과"),
        "failed": ("Fit failed", "피팅 실패"),
        "not_attempted": ("Not attempted", "시도하지 않음"),
        "not_converged": ("Not converged", "수렴하지 않음"),
        "not_estimated": ("Not estimated", "추정하지 않음"),
        "not_requested": ("Validation not requested", "검증을 요청하지 않음"),
        "available": ("Available", "사용 가능"),
        "unavailable": ("Not computable", "계산 불가"),
        "observed_profile_uncalibrated": (
            "Uncalibrated observed profile", "보정되지 않은 관측 프로파일",
        ),
        "no_finite_solution": (
            "No finite fit solution was found.", "유한한 피팅 해를 찾지 못했습니다.",
        ),
        "noise_failure": (
            "An error occurred while estimating the noise.", "잡음 추정 중 오류가 났습니다.",
        ),
        "failed_starts": ("Some starts failed.", "일부 시작점이 실패했습니다."),
        "failed_final_noise_starts": (
            "Some starts failed at the final noise state.",
            "최종 잡음 상태의 일부 시작점이 실패했습니다.",
        ),
        "optimizer_not_converged": (
            "The optimizer did not converge.", "최적화가 수렴하지 않았습니다.",
        ),
        "noise_not_converged": (
            "The noise estimate did not converge.", "잡음 추정이 수렴하지 않았습니다.",
        ),
        "multistart_basin_unverified": (
            "Agreement between starts could not be confirmed.",
            "다중 시작 일치성을 확인하지 못했습니다.",
        ),
        "noise_rho_boundary": (
            "The noise correlation coefficient is near its bound.",
            "잡음 상관계수가 경계에 가깝습니다.",
        ),
        "component_correspondence_unstable": (
            "Component correspondence changes with the starting point.",
            "성분 대응이 시작점에 따라 달라집니다.",
        ),
        "covariance_unavailable": ("No uncertainty", "불확도 없음"),
        "active_observed_constraint": (
            "An observed constraint is active.", "관측 제약이 활성화되었습니다.",
        ),
        "model_exception": (
            "An error occurred while running the model.", "모델 실행 중 오류가 발생했습니다.",
        ),
        "group_admission_failed": (
            "The group did not meet the data conditions.",
            "그룹 자료 조건을 충족하지 못했습니다.",
        ),
        "not recorded": ("Not recorded", "기록되지 않음"),
        "none recorded": ("Nothing recorded", "기록된 항목 없음"),
    },
}

_STATUS_DOMAIN_ALIASES = {
    "assessment": "recommendation",
    "c": "c_model",
    "cmodel": "c_model",
    "model": "recommendation",
    "potential": "c_model",
    "potential_model": "c_model",
    "result": "fit",
}


def format_status_ko(domain: str, code: str) -> str:
    """Render a published status code in the active language.

    The ``_ko`` name is kept for compatibility.  Unknown values stay visible.
    """
    raw_code = str(code)
    normalized_domain = str(domain).strip().casefold()
    canonical_domain = _STATUS_DOMAIN_ALIASES.get(
        normalized_domain, normalized_domain
    )
    normalized_code = raw_code.strip().casefold()
    label = _STATUS_LABELS.get(canonical_domain, {}).get(normalized_code)
    if label is not None:
        return tr(*label)
    if canonical_domain == "c_model" and normalized_code.startswith("active_bound:"):
        parameter = raw_code.split(":", 1)[1].strip()
        return tr(
            f"Parameter {parameter} is at its bound.",
            f"매개변수 {parameter}이 경계에 있습니다.",
        )
    return tr(f"Unknown status ({raw_code})", f"알 수 없는 상태 ({raw_code})")


_CANDIDATE_FLAG_LABELS: dict[str, tuple[str, str]] = {
    "edge": (
        "Touches the edge of the measured range; the center or width may be unstable.",
        "측정 구간 경계에 닿아 중심이나 폭이 불안정할 수 있습니다.",
    ),
    "plateau": ("The peak top is flat.", "피크 정상부가 평평합니다."),
    "broad_unresolved": (
        "Detected within a broad band; its component count is unresolved.",
        "넓은 신호에서 검출된 후보입니다. 내부 성분 개수는 아직 확정되지 않았습니다.",
    ),
    "suspected_overlap": (
        "May overlap a nearby peak.", "가까운 피크와 겹쳤을 가능성이 있습니다.",
    ),
    "possible_saturation": (
        "Detector saturation is suspected.", "검출기 포화가 의심됩니다.",
    ),
    "baseline_sensitive": (
        "The candidate position or width changes with the baseline correction method.",
        "배경 보정 방법에 따라 후보 위치 또는 폭이 달라집니다.",
    ),
    "width_unavailable": ("FWHM could not be computed.", "FWHM을 계산하지 못했습니다."),
    "irregular_grid": (
        "The wavenumber spacing is uneven; treat the width estimate with care.",
        "파수 간격이 일정하지 않아 폭 추정에 주의가 필요합니다.",
    ),
}


def format_candidate_flag_ko(flag: str) -> str:
    """Render one candidate-discovery flag in the active language.

    The ``_ko`` name is kept for compatibility.  Unknown flags stay visible.
    """
    raw_flag = str(flag)
    label = _CANDIDATE_FLAG_LABELS.get(raw_flag)
    if label is not None:
        return tr(*label)
    return tr(f"Unknown candidate warning ({raw_flag})", f"알 수 없는 후보 경고 ({raw_flag})")


def _short_path_name(value: Any) -> str:
    text = str(value or "").strip().replace("\\", "/")
    parts = tuple(part for part in text.split("/") if part and part != ".")
    return parts[-1] if parts else tr("record", "기록")


def _record_name(record_id: str, record_name_by_id: Mapping[str, Any] | None) -> str:
    value: Any = record_id
    if record_name_by_id is not None:
        value = record_name_by_id.get(record_id, record_id)
    if isinstance(value, Mapping):
        value = value.get("filepath", value.get("path", record_id))
    elif hasattr(value, "filepath"):
        value = getattr(value, "filepath")
    return _short_path_name(value)


def _warning_fields(raw: str, prefix: str) -> dict[str, str]:
    fields: dict[str, str] = {}
    for item in raw[len(prefix):].split(":"):
        key, separator, value = item.partition("=")
        if separator:
            fields[key] = value
    return fields


def _baseline_method_ko(method: str) -> str:
    return {
        "arpls": "arPLS",
        "endpoint": tr("endpoint", "끝점"),
        "iarpls": "IARPLS",
        "rolling_ball": tr("rolling ball", "롤링 볼"),
        "snip": "SNIP",
    }.get(method.casefold(), method)


def _render_baseline_execution_warning(
    raw: str, record_name_by_id: Mapping[str, Any] | None,
) -> WarningRender | None:
    prefix = "baseline_execution:v1:"
    if not raw.startswith(prefix):
        return None
    try:
        payload = json.loads(raw[len(prefix):])
    except (TypeError, ValueError):
        return None
    if not isinstance(payload, Mapping):
        return None
    record_id = str(payload.get("record_id") or "")
    record_name = _record_name(record_id, record_name_by_id)
    method = _baseline_method_ko(
        str(payload.get("method") or tr("method not recorded", "배경"))
    )
    convergence = payload.get("convergence")
    state = str(payload.get("state") or "")
    reason = payload.get("reason")
    headline = tr(
        f"Baseline correction record for {record_name}",
        f"{record_name}의 배경 보정 실행 기록",
    )
    if state == "not_run":
        return WarningRender(
            headline,
            tr(
                f"Baseline correction ({method}) could not run. "
                "Check the candidate search range.",
                f"{method} 배경 보정을 실행하지 못했습니다. 후보 탐색 범위를 확인하세요.",
            ),
            "warning",
            raw,
        )
    if convergence is False:
        termination = payload.get("termination")
        suffix_en = f" (termination: {termination})" if termination else ""
        suffix_ko = f" (종료: {termination})" if termination else ""
        return WarningRender(
            headline,
            tr(
                f"Baseline correction ({method}) did not converge{suffix_en}.",
                f"{method} 배경 보정이 수렴하지 않았습니다{suffix_ko}.",
            ),
            "warning",
            raw,
        )
    if reason:
        return WarningRender(
            headline,
            tr(
                f"Check the execution state of baseline correction ({method}).",
                f"{method} 배경 보정 실행 상태를 확인하세요.",
            ),
            "warning",
            raw,
        )
    return WarningRender(
        headline,
        tr(
            f"Baseline correction ({method}) was recorded as run.",
            f"{method} 배경 보정 실행이 기록되었습니다.",
        ),
        "info",
        raw,
    )


def format_warning_ko(
    raw_warning: str,
    *,
    record_name_by_id: Mapping[str, Any] | None = None,
) -> WarningRender:
    """Render candidate-discovery warning shapes in the active language.

    The ``_ko`` name is kept for compatibility; ``raw`` is always retained.
    """
    raw = str(raw_warning)
    execution = _render_baseline_execution_warning(raw, record_name_by_id)
    if execution is not None:
        return execution

    baseline_prefix = "baseline:"
    if raw.startswith(baseline_prefix) and ":nonconverged:" in raw:
        before, termination = raw.rsplit(":nonconverged:", 1)
        baseline_parts = before.split(":", 2)
        if len(baseline_parts) == 3 and baseline_parts[1] and baseline_parts[2]:
            _, method, record_id = baseline_parts
            record_name = _record_name(record_id, record_name_by_id)
            method_label = _baseline_method_ko(method)
            return WarningRender(
                tr(
                    f"{record_name}: baseline correction warning ({method_label})",
                    f"{record_name}: {method_label} 배경 보정 경고",
                ),
                tr(
                    f"Baseline correction did not converge (termination: {termination}).",
                    f"배경 보정이 수렴하지 않았습니다 (종료: {termination}).",
                ),
                "warning",
                raw,
            )

    record_prefix = "record:"
    if raw.startswith(record_prefix):
        record_id, separator, reason = raw[len(record_prefix):].rpartition(":")
        if separator and record_id and reason:
            detail = {
                "invalid_instrument_ceiling": (
                    "The instrument saturation ceiling is invalid, so it was not used "
                    "to judge saturation.",
                    "기기 포화 한계 값이 유효하지 않아 포화 판정에 사용하지 않았습니다.",
                ),
                "insufficient_context_points": (
                    "Too few observed points around the baseline correction window; "
                    "excluded from the candidate search.",
                    "배경 보정 주변 구간의 관측점이 부족해 후보 탐색에서 제외했습니다.",
                ),
                "insufficient_search_points": (
                    "Too few observed points in the search range; excluded from the "
                    "candidate search.",
                    "탐색 구간의 관측점이 부족해 후보 탐색에서 제외했습니다.",
                ),
                "quarantined_insufficient_shared_coverage": (
                    "Too little shared observed range with the other files; excluded "
                    "from the candidate search.",
                    "다른 파일과 공통 관측 범위가 부족해 후보 탐색에서 제외했습니다.",
                ),
            }.get(reason, (
                "The record is in a state that cannot be used for the candidate search.",
                "후보 탐색에 사용할 수 없는 기록 상태가 있습니다.",
            ))
            record_name = _record_name(record_id, record_name_by_id)
            return WarningRender(
                tr(
                    f"{record_name}: candidate search warning",
                    f"{record_name}: 후보 탐색 경고",
                ),
                tr(*detail),
                "warning",
                raw,
            )

    range_prefix = "full_shared_spectral_range:"
    if raw.startswith(range_prefix):
        fields = _warning_fields(raw, range_prefix)
        lower = _finite_number(fields.get("lower"))
        upper = _finite_number(fields.get("upper"))
        if lower is not None and upper is not None:
            return WarningRender(
                tr("Shared observed range for candidate search", "후보 탐색 공통 관측 범위"),
                tr(
                    "The shared observed range used for the candidate search is "
                    f"{lower:,.2f}–{upper:,.2f} cm⁻¹.",
                    "후보 탐색에 사용한 공통 관측 범위는 "
                    f"{lower:,.2f}–{upper:,.2f} cm⁻¹입니다.",
                ),
                "info",
                raw,
            )

    relative_prefix = "relative_prominence_filter_applied:"
    if raw.startswith(relative_prefix):
        return WarningRender(
            tr("Relative prominence candidate filter applied", "상대 두드러짐 후보 필터 적용"),
            tr(
                "Candidates below the relative prominence threshold were excluded. "
                "See Details for the threshold.",
                "상대 두드러짐 기준보다 낮은 후보를 제외했습니다. 기준은 상세에서 확인하세요.",
            ),
            "info",
            raw,
        )

    limit_prefix = "candidate_limit_applied:"
    if raw.startswith(limit_prefix):
        fields = _warning_fields(raw, limit_prefix)
        eligible = fields.get("eligible")
        retained = fields.get("retained")
        if eligible is not None and retained is not None:
            detail = tr(
                f"Showing only the {retained} highest-priority of {eligible} candidates.",
                f"후보 {eligible}개 중 우선순위가 높은 {retained}개만 표시했습니다.",
            )
        else:
            detail = tr(
                "The number of candidates shown was limited. See Details for the criteria.",
                "후보 표시 수를 제한했습니다. 자세한 기준은 상세에서 확인하세요.",
            )
        return WarningRender(
            tr("Candidate display limit", "후보 표시 수 제한"), detail, "warning", raw
        )

    challenge_prefix = "challenge:"
    if raw.startswith(challenge_prefix):
        parts = raw.split(":", 3)
        method = (
            _baseline_method_ko(parts[1]) if len(parts) > 1
            else tr("method not recorded", "대체")
        )
        rest = parts[2:] if len(parts) > 2 else ()
        if rest and rest[0] == "count_mismatch":
            detail = tr(
                "The alternative baseline method found a different number of "
                "candidates, so a baseline-sensitivity warning is shown.",
                "대체 배경 방법에서 후보 수가 달라 배경 민감도 경고를 표시했습니다.",
            )
        elif any("center_drift=" in item for item in rest):
            detail = tr(
                "With the alternative baseline method, a candidate center moved more "
                "than the threshold.",
                "대체 배경 방법에서 후보 중심이 기준보다 크게 달라졌습니다.",
            )
        elif any("width_unavailable=" in item for item in rest):
            detail = tr(
                "The alternative baseline method could not compute a candidate width.",
                "대체 배경 방법에서 후보 폭을 계산하지 못했습니다.",
            )
        elif any("width_relative_drift=" in item for item in rest):
            detail = tr(
                "With the alternative baseline method, a candidate width changed more "
                "than the threshold.",
                "대체 배경 방법에서 후보 폭이 기준보다 크게 달라졌습니다.",
            )
        else:
            detail = tr(
                "Check how the candidates differ under the alternative baseline method.",
                "대체 배경 방법과의 후보 차이를 확인하세요.",
            )
        return WarningRender(
            tr(
                f"Alternative baseline method warning ({method})",
                f"{method} 대체 배경 방법 경고",
            ),
            detail, "warning", raw,
        )

    filter_prefix = "candidate_filter_applied:"
    if raw.startswith(filter_prefix):
        retained = _warning_fields(raw, filter_prefix).get("retained")
        detail = tr(
            "The specified candidate filter was applied.",
            "지정한 후보 필터를 적용했습니다.",
        )
        if retained is not None:
            detail = tr(
                f"The specified candidate filter was applied. {retained} candidates remain.",
                f"지정한 후보 필터를 적용했습니다. 남은 후보 수는 {retained}개입니다.",
            )
        return WarningRender(
            tr("Candidate filter applied", "후보 필터 적용"), detail, "info", raw
        )

    if raw == "candidate_filter_empty:review_filter_or_select_manual_region":
        return WarningRender(
            tr("No candidates in the filter", "후보 필터 결과 없음"),
            tr(
                "No candidates fall inside the filter. Review the filter or set a "
                "manual region.",
                "필터 안에 후보가 없습니다. 필터를 검토하거나 수동 영역을 지정하세요.",
            ),
            "warning",
            raw,
        )

    if raw == "no_candidates_found:manual_or_fallback_region_review_required":
        return WarningRender(
            tr("No automatic candidates", "자동 후보 없음"),
            tr(
                "No automatic candidates were found. Check the spectra, then set a "
                "manual region.",
                "자동 후보를 찾지 못했습니다. 스펙트럼을 확인한 뒤 수동 영역을 지정하세요.",
            ),
            "warning",
            raw,
        )

    return WarningRender(
        tr("Candidate search warning", "후보 탐색 경고"),
        tr("See Details for the raw warning code.", "원본 경고 코드는 상세에서 확인하세요."),
        "warning",
        raw,
    )


def format_rejection_ko(code: str) -> RejectionRender:
    """Render registered rejection vocabulary in the active language.

    The ``_ko`` name is kept for compatibility.  Unknown raw codes stay visible
    in the headline.
    """
    raw = str(code)
    info = describe_rejection(raw)
    if info.category == "unknown":
        return RejectionRender(
            tr(f"Unclassified fit warning ({raw})", f"미분류 피팅 경고 ({raw})"),
            tr(
                "This fit warning is not registered. See Details for the raw code.",
                "등록되지 않은 피팅 경고입니다. 원본 코드는 상세에서 확인하세요.",
            ),
            "warning",
            raw,
        )
    return RejectionRender(
        info.label,
        f"{info.explanation} {info.suggested_action}",
        "warning",
        raw,
    )


def _display_path_parts(value: Any) -> tuple[str, ...]:
    parts: list[str] = []
    for part in str(value or "").strip().replace("\\", "/").split("/"):
        if not part or part == ".":
            continue
        if part == ".." and parts and parts[-1] != "..":
            parts.pop()
        else:
            parts.append(part)
    return tuple(parts)


def format_path_breadcrumb_ko(path: Any, root: Any) -> str:
    """Return a short path breadcrumb without exposing an absolute server path.

    The ``_ko`` name is kept for compatibility; text is in the active language.
    """
    path_parts = _display_path_parts(path)
    if not path_parts:
        return tr("No path", "경로 없음")
    root_parts = _display_path_parts(root)
    root_matches = (
        bool(root_parts)
        and len(path_parts) >= len(root_parts)
        and tuple(part.casefold() for part in path_parts[:len(root_parts)])
        == tuple(part.casefold() for part in root_parts)
    )
    if root_matches:
        visible = path_parts[len(root_parts):] or (root_parts[-1],)
        return " > ".join(visible)
    visible = path_parts[-2:]
    prefix = "… > " if len(path_parts) > len(visible) else ""
    return prefix + " > ".join(visible)


def format_path_notice_ko(path: Any) -> str:
    """Render a save-path notice with only its final folder or file name.

    The ``_ko`` name is kept for compatibility; text is in the active language.
    """
    parts = _display_path_parts(path)
    if not parts:
        return tr("No save location", "저장 위치 없음")
    return tr(f"Saved: {parts[-1]}", f"저장됨: {parts[-1]}")


def format_review_binding_ko(binding_mapping: Mapping[str, Any] | None) -> dict[str, Any]:
    """Separate the display conclusion from hash values reserved for Details.

    The ``_ko`` name and the ``conclusion_ko`` key are kept for compatibility;
    the conclusion is in the active language.
    """
    binding = binding_mapping if isinstance(binding_mapping, Mapping) else {}
    hashes = {
        str(key): value
        for key, value in binding.items()
        if str(key).casefold().endswith("sha256")
    }
    has_result_and_evidence = bool(
        hashes.get("result_sha256") and hashes.get("evidence_sha256")
    )
    conclusion = (
        tr(
            "The current result and evidence match what was reviewed.",
            "현재 결과와 근거가 검토 대상과 일치합니다.",
        )
        if has_result_and_evidence
        else tr("Check the review binding information.", "검토 연결 정보를 확인하세요.")
    )
    return {
        "conclusion_ko": conclusion,
        "details": dict(hashes),
        "hashes": dict(hashes),
    }


def model_choice_labels(model_ids: Sequence[str]) -> dict[str, str]:
    """Option map built from the installed IDs, described by the catalogue."""
    catalog = model_catalog()
    missing = tr("no description registered", "설명 미등록")
    return {
        f"{model} · {catalog.get(model, missing)}": str(model)
        for model in model_ids
    }


def _settings_payload(settings: Any) -> dict[str, Any] | None:
    if settings is None:
        return None
    payload = settings.to_dict() if hasattr(settings, "to_dict") else dict(settings)
    return dict(payload)


def settings_form_values(settings: Any) -> dict[str, Any]:
    """Initial values for the advanced controls, hydrated from applied settings."""
    payload = _settings_payload(settings) or settings_field_defaults()
    values = {key: payload[key] for key in WIDGET_OWNED_SETTINGS}
    values["models"] = list(payload["models"])
    values["cc_window_low"] = float(payload["cc_window_cm1"][0])
    values["cc_window_high"] = float(payload["cc_window_cm1"][1])
    u0 = payload.get("u0")
    values["u0"] = "" if u0 is None else f"{float(u0):g}"
    reference = payload.get("reference_record_id")
    values["reference_record_id"] = "" if reference is None else str(reference)
    return values


def settings_payload_from_values(
    values: Mapping[str, Any],
    *,
    retained: Any,
    window_cm1: Sequence[float],
) -> dict[str, Any]:
    """Merge control values onto the retained payload; nothing else is reset.

    Fields no widget owns (all bound pairs, eta/asymmetry bounds, hidden or
    future settings) survive a guided re-apply exactly as imported.
    """
    payload = _settings_payload(retained) or settings_field_defaults()
    payload.pop("bands", None)
    for key in WIDGET_OWNED_SETTINGS:
        if key not in values:
            raise ValueError(tr(
                f"Missing settings control value: {key}",
                f"설정 컨트롤 값이 없습니다: {key}",
            ))
        payload[key] = values[key]
    payload["models"] = [str(model) for model in values["models"]]
    payload["cc_window_cm1"] = [float(values["cc_window_low"]),
                                float(values["cc_window_high"])]
    for key in ("knot_spacing_cm1", "baseline_penalty", "noise_tolerance",
                "eta", "asymmetry"):
        payload[key] = float(payload[key])
    u0 = str(values.get("u0", "")).strip()
    payload["u0"] = float(u0) if u0 else None
    reference = str(values.get("reference_record_id", "")).strip()
    payload["reference_record_id"] = reference or None
    payload["window_cm1"] = [float(value) for value in window_cm1]
    payload["review_input_sha256"] = None
    return payload


def role_form_values(settings: Any, candidate_ids: Iterable[str]) -> dict[str, Any]:
    """Split applied bands into guided rows, retained extras and their order.

    A row is guided only when its role label is exactly a catalogue role and its
    identity is representable now: manual origin, or a candidate still present
    in the current review. Everything else — alias labels, custom roles, bands
    whose candidate left the review — is retained verbatim for the advanced row
    editor instead of being dropped or silently rewritten.
    """
    values = {role: dict(BLANK_ROLE_VALUES) for role, _ in ROLE_CATALOG}
    payload = _settings_payload(settings)
    if payload is None:
        return {"values": values, "extras": (), "order": ()}
    known = set(values)
    available = {str(item) for item in candidate_ids}
    extras: list[dict[str, Any]] = []
    order: list[str] = []
    for band in payload.get("bands", ()) or ():
        row = {str(key): value for key, value in dict(band).items()}
        role = str(row.get("role", ""))
        manual = str(row.get("origin", "automatic")).strip().casefold() == "manual"
        candidate_id = str(row.get("candidate_id", ""))
        representable = (
            role in known
            and not values[role]["use"]
            and (manual or candidate_id in available)
        )
        if not representable:
            order.append(f"#{len(extras)}")
            extras.append(row)
            continue
        low, high = (float(value) for value in row["bounds_cm1"])
        values[role] = {
            "use": True,
            "candidate": None if manual else candidate_id,
            "use_candidate_bounds": False,
            "low": low,
            "high": high,
            "confirmed_by": str(row.get("confirmed_by", "")),
            "origin": str(row.get("origin", "automatic")),
            "manual_candidate": candidate_id if manual else "",
            "rationale": str(row.get("rationale", "")),
            "center_mode": str(row.get("center_mode", "linear")),
            "width_mode": str(row.get("width_mode", "constant")),
        }
        order.append(role)
    return {"values": values, "extras": tuple(extras), "order": tuple(order)}


def assemble_band_rows(
    guided: Mapping[str, Mapping[str, Any]],
    extras: Sequence[Mapping[str, Any]],
    order: Sequence[str] = (),
) -> tuple[dict[str, Any], ...]:
    """Emit rows in the hydrated order, then any new rows in catalogue order."""
    rows: list[dict[str, Any]] = []
    used_roles: set[str] = set()
    used_extras: set[int] = set()
    for token in order:
        if token.startswith("#"):
            index = int(token[1:])
            if 0 <= index < len(extras) and index not in used_extras:
                rows.append(dict(extras[index]))
                used_extras.add(index)
        elif token in guided and token not in used_roles:
            rows.append(dict(guided[token]))
            used_roles.add(token)
    for role, _ in ROLE_CATALOG:
        if role in guided and role not in used_roles:
            rows.append(dict(guided[role]))
            used_roles.add(role)
    for role, row in guided.items():
        if role not in used_roles:
            rows.append(dict(row))
            used_roles.add(role)
    for index, row in enumerate(extras):
        if index not in used_extras:
            rows.append(dict(row))
    return tuple(rows)


# ---------------------------------------------------------------------------
# Intake ledger
# ---------------------------------------------------------------------------


class _PathRecord:
    """Reuse ``summary_cohort_id`` for a discovered path without a record."""

    def __init__(self, filepath: str) -> None:
        self.filepath = filepath


def _cohort_of(filepath: str) -> str:
    return summary_cohort_id(_PathRecord(filepath))


def _coverage(record: Any) -> str:
    values = getattr(record, "wavenumbers", None)
    if values is None or len(values) == 0:
        return "unavailable"
    return f"{float(min(values)):g}–{float(max(values)):g}"


def _voltage_label(record: Any) -> str:
    metadata = getattr(record, "metadata", {}) or {}
    label = metadata.get("voltage_label")
    if isinstance(label, str) and label.strip():
        return label
    voltage = getattr(record, "voltage", None)
    if voltage is None:
        return "unavailable"
    return f"{float(voltage):g} V"


def _metadata_note(record: Any) -> str:
    metadata = getattr(record, "metadata", {}) or {}
    parts = []
    for key in ("metal_group_path", "metal", "sam_compound", "intensity_units",
                "electrode_id", "reference_electrode"):
        value = metadata.get(key)
        if isinstance(value, str) and value.strip() and value.strip().lower() not in {
            "unknown", "none",
        }:
            parts.append(f"{key}={value}")
    unconfirmed = metadata.get("unconfirmed_fields") or ()
    if unconfirmed:
        parts.append("unconfirmed:" + ",".join(str(f) for f in unconfirmed))
    conflicts = metadata.get("metadata_conflicts")
    if conflicts:
        parts.append(f"conflicts={len(conflicts)}")
    overrides = metadata.get("user_overrides")
    if overrides:
        parts.append(f"user_overrides={len(overrides)}")
    return " · ".join(parts) if parts else tr(
        "No additional metadata recorded", "기록된 추가 메타데이터 없음"
    )


def admission_ledger_rows(admission: Any) -> tuple[dict[str, Any], ...]:
    """Row per discovered file: admitted records and excluded sources alike."""
    if admission is None:
        return ()
    rows: list[dict[str, Any]] = []
    for entry in getattr(admission, "loaded", ()):  # admitted
        record = entry.record
        rows.append({
            "file": Path(entry.filepath).name,
            "status": "admitted",
            "cohort": _cohort_of(entry.filepath),
            "spot": getattr(record, "spot_folder", "") or "unavailable",
            "voltage": _voltage_label(record),
            "coverage_cm1": _coverage(record),
            "metadata": _metadata_note(record),
            "reason": "",
            "path": entry.filepath,
        })
    for entry in getattr(admission, "skipped", ()):  # excluded
        rows.append({
            "file": Path(entry.filepath).name,
            "status": "excluded",
            "cohort": _cohort_of(entry.filepath),
            "spot": "unavailable",
            "voltage": "unavailable",
            "coverage_cm1": "unavailable",
            "metadata": "unavailable",
            "reason": entry.reason or "excluded",
            "path": entry.filepath,
        })
    rows.sort(key=lambda row: (row["status"] != "admitted", row["path"]))
    return tuple(rows)


def admission_counts(admission: Any) -> dict[str, Any]:
    if admission is None:
        return {"discovered": 0, "admitted": 0, "excluded": 0, "complete": False}
    discovered = len(getattr(admission, "discovered", ()))
    loaded = len(getattr(admission, "loaded", ()))
    skipped = len(getattr(admission, "skipped", ()))
    return {
        "discovered": discovered,
        "admitted": loaded,
        "excluded": skipped,
        "complete": bool(loaded) and not skipped,
    }


def cohort_choices(records: Iterable[Any]) -> dict[str, Any]:
    """Group records by the existing navigational cohort identity."""
    counts: dict[str, int] = {}
    for record in records:
        cohort = summary_cohort_id(record)
        counts[cohort] = counts.get(cohort, 0) + 1
    ids = tuple(sorted(counts))
    labels = {
        tr(
            f"{Path(cohort).name or cohort} · {counts[cohort]} "
            f"record{'' if counts[cohort] == 1 else 's'} · {cohort}",
            f"{Path(cohort).name or cohort} · {counts[cohort]}개 · {cohort}",
        ): cohort
        for cohort in ids
    }
    return {
        "ids": ids,
        "labels": labels,
        "counts": counts,
        "mixed": len(ids) > 1,
        "default": ids[0] if len(ids) == 1 else None,
    }


def spot_rows(records: Iterable[Any], spot_record_id) -> tuple[dict[str, Any], ...]:
    """SPOT rows inside one cohort; identity only, never a combination."""
    counts: dict[str, int] = {}
    voltages: dict[str, set[str]] = {}
    labels: dict[str, str] = {}
    for record in records:
        key = spot_record_id(record)
        counts[key] = counts.get(key, 0) + 1
        voltages.setdefault(key, set()).add(_voltage_label(record))
        # Label by the SPOT folder as written on disk: the qualified id's
        # trailing letter alone cannot tell "SPOT A1" from "SPOT A2".
        labels.setdefault(key, Path(record.filepath).parent.name)
    return tuple({
        "spot_id": key,
        "SPOT": labels[key],
        "원 스펙트럼 수": counts[key],
        "전위 수": len(voltages[key]),
    } for key in sorted(counts))


def common_coverage(records: Iterable[Any]) -> tuple[float, float] | None:
    """Return the native range every selected record measures, or None."""
    low = -float("inf")
    high = float("inf")
    seen = False
    for record in records:
        values = getattr(record, "wavenumbers", None)
        if values is None or len(values) == 0:
            return None
        seen = True
        low = max(low, float(min(values)))
        high = min(high, float(max(values)))
    if not seen or not low < high:
        return None
    return low, high


def voltage_ledger(records: Iterable[Any]) -> dict[str, Any]:
    """Classify explicit voltage evidence without trusting numeric placeholders."""
    categories = ("applied", "ocv", "non_applied", "unknown")
    labels: dict[str, set[str]] = {category: set() for category in categories}
    ids: dict[str, list[str]] = {category: [] for category in categories}
    for record in records:
        metadata = getattr(record, "metadata", {}) or {}
        kind = str(metadata.get("voltage_kind") or "").strip().casefold()
        raw_label = metadata.get("voltage_label")
        label = raw_label.strip() if isinstance(raw_label, str) else ""
        applied = metadata.get("is_voltage_applied")
        ambiguous = label.casefold() in {"unknown", "ambiguous"}
        if ambiguous or kind == "unknown" or applied not in (True, False, None):
            category = "unknown"
        elif kind == "ocv":
            category = "unknown" if applied is True else "ocv"
        elif kind == "none":
            category = "unknown" if applied is True else "non_applied"
        elif kind == "applied":
            category = "applied" if applied is True else "unknown"
        elif not kind and applied is True:
            category = "applied"
        elif not kind and applied is False:
            category = "non_applied"
        else:
            category = "unknown"
        display = label or (
            _voltage_label(record) if category == "applied" else
            "OCV" if category == "ocv" else
            tr("not applied", "미인가") if category == "non_applied" else "unknown"
        )
        labels[category].add(display)
        ids[category].append(str(record.filepath))
    return {
        **{category: tuple(sorted(labels[category])) for category in categories},
        **{f"{category}_records": len(ids[category]) for category in categories},
        **{f"{category}_record_ids": tuple(ids[category]) for category in categories},
    }


def metal_groups(records: Iterable[Any]) -> tuple[dict[str, Any], ...]:
    """Separate Au/Ag (or unknown) coverage; mixed metals are never pooled."""
    groups: dict[str, dict[str, Any]] = {}
    for record in records:
        metadata = getattr(record, "metadata", {}) or {}
        metal = metadata.get("metal_group_path") or metadata.get("metal") or "unknown"
        metal = str(metal).strip() or "unknown"
        values = getattr(record, "wavenumbers", None)
        low = float(min(values)) if values is not None and len(values) else float("nan")
        high = float(max(values)) if values is not None and len(values) else float("nan")
        group = groups.setdefault(metal, {"metal": metal, "records": 0,
                                          "low": low, "high": high})
        group["records"] += 1
        group["low"] = min(group["low"], low)
        group["high"] = max(group["high"], high)
    return tuple({
        "metal": group["metal"],
        "records": group["records"],
        "coverage_cm1": (group["low"], group["high"]),
    } for _, group in sorted(groups.items()))


# ---------------------------------------------------------------------------
# Potential-response review rows
# ---------------------------------------------------------------------------


def candidate_rows(review: Mapping[str, Any] | None) -> tuple[dict[str, Any], ...]:
    """Candidate ID, centre, derived bounds and flags from one review payload."""
    if not isinstance(review, Mapping):
        return ()
    candidate_set = review.get("candidate_set")
    candidates = (
        candidate_set.get("candidates", ())
        if isinstance(candidate_set, Mapping) else ()
    )
    rows: list[dict[str, Any]] = []
    for candidate in candidates:
        if not isinstance(candidate, Mapping):
            continue
        center = candidate.get("center_cm1")
        width = candidate.get("width_cm1")
        bounds: tuple[float, float] | None = None
        if isinstance(center, (int, float)) and isinstance(width, (int, float)):
            half = float(width) / 2.0
            bounds = (float(center) - half, float(center) + half)
        rows.append({
            "candidate_id": candidate.get("candidate_id"),
            "center_cm1": center,
            "width_cm1": width,
            "bounds_cm1": bounds,
            "support": candidate.get("support_record_count"),
            "total": candidate.get("total_record_count"),
            "flags": ", ".join(candidate.get("flags", ()) or ()),
        })
    return tuple(rows)


def candidate_choice_labels(rows: Sequence[Mapping[str, Any]]) -> dict[str, str]:
    """Dropdown labels that always show candidate ID and centre together."""
    labels: dict[str, str] = {}
    for row in rows:
        candidate_id = row.get("candidate_id")
        if not candidate_id:
            continue
        center = row.get("center_cm1")
        center_text = (
            f"{float(center):g} cm⁻¹" if isinstance(center, (int, float))
            else tr("center unknown", "중심 미상")
        )
        labels[f"{candidate_id} · {center_text}"] = str(candidate_id)
    return labels


def source_review_rows(review: Mapping[str, Any] | None) -> tuple[dict[str, Any], ...]:
    """Per-record source evidence: voltage, coverage, calibration and conflicts."""
    if not isinstance(review, Mapping):
        return ()
    source_review = review.get("source_review")
    if not isinstance(source_review, Mapping):
        return ()
    rows: list[dict[str, Any]] = []
    for row in source_review.get("records", ()) or ():
        if not isinstance(row, Mapping):
            continue
        evidence = row.get("metadata_evidence", {})
        evidence = evidence if isinstance(evidence, Mapping) else {}
        conflicts = evidence.get("conflicts", ())
        unverified = evidence.get("unverified", ())
        voltage = row.get("voltage")
        rows.append({
            "record": Path(str(row.get("record_id", ""))).name,
            "voltage": "OCV" if row.get("ocv") else (
                f"{float(voltage):g} V" if isinstance(voltage, (int, float)) else "unavailable"
            ),
            "calibration": evidence.get("calibration_status", "observed_profile_uncalibrated"),
            "conflicts": len(conflicts) if isinstance(conflicts, (list, tuple)) else str(conflicts),
            "unverified": ", ".join(unverified) if isinstance(unverified, (list, tuple)) else str(unverified),
            "raw_file_sha256": row.get("raw_file_sha256"),
        })
    for row in source_review.get("exclusions", ()) or ():
        if not isinstance(row, Mapping):
            continue
        rows.append({
            "record": Path(str(row.get("record_id", ""))).name,
            "voltage": tr("excluded", "제외"),
            "calibration": row.get("stage", "excluded"),
            "conflicts": 0,
            "unverified": str(row.get("reason", "excluded")),
            "raw_file_sha256": row.get("raw_file_sha256"),
        })
    return tuple(rows)


# ---------------------------------------------------------------------------
# Optional acquisition metadata (only fields the override schema already keeps)
# ---------------------------------------------------------------------------

METADATA_OVERRIDE_FIELDS: dict[str, str] = {
    "electrode_id": "text",
    "reference_electrode": "text",
    "laser_power_mw": "number",
    "integration_time_s": "number",
    "intensity_units": "text",
    "sam_compound": "text",
    "batch_id": "text",
    "sweep_id": "text",
    "acquisition_cohort": "text",
}


def metadata_override_payload(values: Mapping[str, Any]) -> dict[str, Any]:
    """Build an explicit ``{"*": {...}}`` override from entered fields only.

    Blank fields are omitted: the UI never fabricates acquisition metadata.
    """
    entered: dict[str, Any] = {}
    for key, value in values.items():
        if key not in METADATA_OVERRIDE_FIELDS:
            raise ValueError(tr(
                f"Unsupported metadata field: {key}",
                f"지원하지 않는 메타데이터 필드입니다: {key}",
            ))
        if value is None:
            continue
        text = str(value).strip()
        if not text:
            continue
        if METADATA_OVERRIDE_FIELDS[key] == "number":
            try:
                entered[key] = float(text)
            except ValueError as error:
                raise ValueError(tr(
                    f"{key} must be a number: {text!r}",
                    f"{key}는 숫자여야 합니다: {text!r}",
                )) from error
        else:
            entered[key] = text
    return {"*": entered} if entered else {}


# ---------------------------------------------------------------------------
# Approval and blocked-action reasons
# ---------------------------------------------------------------------------


def approval_summary(value: Any) -> dict[str, Any]:
    """Normalize whatever the workflow exposes as current approval evidence."""
    if value is None or value is False:
        return {"approved": False}
    if value is True:
        return {"approved": True}
    summary: dict[str, Any] = {"approved": True}
    for name in ("review_input_sha256", "settings_sha256",
                 "ancillary_bindings_sha256", "input_revision", "token"):
        if hasattr(value, name):
            summary[name] = getattr(value, name)
    return summary


def _form_changed_reason() -> str:
    return tr(
        "Settings changed during the calculation, so the evidence was discarded. "
        "Submit the settings again.",
        "계산 중 설정이 바뀌어 근거가 폐기되었습니다. 설정을 다시 제출하세요.",
    )


def intake_blocked_reason(*, busy: bool, submitted: Any) -> str | None:
    if busy:
        return tr(
            "Data can be loaded after the current calculation finishes or is cancelled.",
            "계산이 끝나거나 취소된 뒤에 자료를 불러올 수 있습니다.",
        )
    if submitted is None:
        return tr(
            "First submit «Apply settings · load data» in the form above.",
            "먼저 위 폼에서 «설정 적용 · 자료 불러오기»를 제출하세요.",
        )
    return None


def discover_blocked_reason(*, busy: bool, admission: Any, cohort_id: Any) -> str | None:
    if busy:
        return tr(
            "Candidates can be searched after the current calculation finishes or is cancelled.",
            "계산이 끝나거나 취소된 뒤에 후보를 탐색할 수 있습니다.",
        )
    if admission is None:
        return tr(
            "First load the data and check the admission ledger.",
            "먼저 자료를 불러와 admission ledger를 확인하세요.",
        )
    if not cohort_id:
        return tr(
            "Explicitly select an experiment folder (cohort) before the candidate search.",
            "후보 탐색 전에 실험 폴더(cohort)를 명시적으로 선택하세요.",
        )
    return None


def review_blocked_reason(*, busy: bool, form_blocked: bool, source: Any,
                          experiment_id: Any) -> str | None:
    if busy:
        return tr(
            "Raw data can be reviewed after the current calculation finishes or is cancelled.",
            "계산이 끝나거나 취소된 뒤에 원자료를 검토할 수 있습니다.",
        )
    if form_blocked:
        return _form_changed_reason()
    if not source:
        return tr(
            "First apply the potential-response source.",
            "먼저 potential-response source를 적용하세요.",
        )
    if not experiment_id:
        return tr(
            "Explicitly select an experiment before the candidate review.",
            "후보 검토 전에 실험(experiment)을 명시적으로 선택하세요.",
        )
    return None


def apply_blocked_reason(*, busy: bool, form_blocked: bool, review: Any) -> str | None:
    if busy:
        return tr(
            "Roles can be applied after the current calculation finishes or is cancelled.",
            "계산이 끝나거나 취소된 뒤에 역할을 적용할 수 있습니다.",
        )
    if form_blocked:
        return _form_changed_reason()
    if review is None:
        return tr(
            "Run the raw data and candidate review before applying roles.",
            "역할 적용 전에 원자료·후보 검토를 먼저 실행하세요.",
        )
    return None


def approve_blocked_reason(*, busy: bool, form_blocked: bool, review: Any,
                           settings: Any) -> str | None:
    reason = apply_blocked_reason(busy=busy, form_blocked=form_blocked, review=review)
    if reason is not None:
        return reason
    if settings is None:
        return tr(
            "Apply the roles and settings before approval.",
            "승인 전에 역할·설정을 적용하세요.",
        )
    return None


def run_blocked_reason(*, busy: bool, form_blocked: bool, review: Any,
                       settings: Any, approved: Any) -> str | None:
    reason = approve_blocked_reason(
        busy=busy, form_blocked=form_blocked, review=review, settings=settings,
    )
    if reason is not None:
        return reason
    if not approved:
        return tr(
            "Explicitly approve the current source, review and roles/settings before running.",
            "실행 전에 현재 source·review·역할/설정을 명시적으로 승인하세요.",
        )
    return None


def export_blocked_reason(*, busy: bool, result: Any, destination: str) -> str | None:
    if busy:
        return tr(
            "Results can be saved after the current calculation finishes or is cancelled.",
            "계산이 끝나거나 취소된 뒤에 저장할 수 있습니다.",
        )
    if result is None:
        return tr(
            "There is no result to save. Run the analysis first.",
            "저장할 결과가 없습니다. 먼저 분석을 실행하세요.",
        )
    if not str(destination or "").strip():
        return tr(
            "Enter a path for a new output folder.",
            "새 저장 폴더 경로를 입력하세요.",
        )
    return None


def validate_blocked_reason(*, busy: bool, result: Any, replicates: Any,
                            model_id: Any, valid_models: Sequence[str]) -> str | None:
    if busy:
        return tr(
            "Bootstrap can run after the current calculation finishes or is cancelled.",
            "계산이 끝나거나 취소된 뒤에 bootstrap을 실행할 수 있습니다.",
        )
    if result is None:
        return tr(
            "A potential-response result is required before bootstrap.",
            "bootstrap 전에 potential-response 결과가 필요합니다.",
        )
    if not (isinstance(replicates, (int, float)) and not isinstance(replicates, bool)
            and int(replicates) == replicates and replicates > 0):
        return tr(
            "The number of replicates must be an integer of 1 or more.",
            "복제 수는 1 이상의 정수여야 합니다.",
        )
    if model_id not in tuple(valid_models):
        return tr(
            "Select a model that was fitted in the current result.",
            "현재 결과에 적합된 모형을 선택하세요.",
        )
    return None


__all__ = [
    "ADVANCED_ROLE_FIELDS", "BACKGROUND_MODES", "BASIC_ROLE_FIELDS",
    "BLANK_ROLE_VALUES", "CC_ROLES", "CENTER_MODES", "METADATA_OVERRIDE_FIELDS",
    "RejectionRender", "WarningRender",
    "MODEL_CATALOG", "NOISE_MODELS", "OPTIONAL_ROLES", "ORIGINS", "ROLE_CATALOG",
    "ROLE_CONTROL_FIELDS", "SOURCE_MODES", "UNKNOWN_INTENSITY_UNIT",
    "UX_FONTS", "UX_SPACE", "UX_TOKENS",
    "WIDGET_OWNED_SETTINGS", "WIDTH_MODES",
    "admission_counts", "admission_ledger_rows", "applied_settings_rows",
    "approval_summary", "approve_blocked_reason", "apply_blocked_reason",
    "assemble_band_rows", "band_row_payload", "band_rows_to_form",
    "candidate_choice_labels", "candidate_rows", "cohort_choices",
    "browsed_path", "common_coverage", "design_tokens_css",
    "discover_blocked_reason", "display_intensity_unit", "export_blocked_reason",
    "format_candidate_flag_ko",
    "format_number_ko", "format_path_breadcrumb_ko", "format_path_notice_ko",
    "format_rejection_ko", "format_review_binding_ko", "format_status_ko",
    "format_warning_ko", "guided_band_row", "intake_blocked_reason", "json_payload",
    "metadata_override_payload",
    "metal_groups", "model_catalog", "model_choice_labels", "parse_extra_band_rows",
    "parse_settings_import", "potential_input_key", "potential_model_rows",
    "result_intensity_unit", "review_blocked_reason", "role_catalog",
    "role_form_values", "run_blocked_reason",
    "settings_field_defaults", "settings_form_values",
    "same_source", "settings_payload_from_values", "source_review_rows",
    "source_modes", "source_selection",
    "spot_rows", "summary_status", "token", "validate_blocked_reason",
    "voltage_ledger", "warning_digest",
]


def summary_status(provenance: Mapping[str, Any]) -> dict[str, Any]:
    """Descriptive-summary status: inclusion counts and SD availability."""
    n_spots = int(provenance.get("n_spots", 0) or 0)
    selected = provenance.get("selected_spot_ids", ()) or ()
    excluded = provenance.get("excluded_spot_ids", ()) or ()
    coverage = provenance.get("coverage_cm1", ()) or ()
    return {
        "n_spots": n_spots,
        "sd_available": n_spots > 1,
        "included_spots": len(selected),
        "excluded_spots": len(excluded),
        "included_records": int(provenance.get("n_selected_records", 0) or 0),
        "cohort_records": int(provenance.get("n_cohort_records", 0) or 0),
        "display_mode": str(provenance.get("display_mode", "raw")),
        "units": str(provenance.get("intensity_units", "units unknown")),
        "coverage_cm1": tuple(float(value) for value in coverage) if coverage else (),
        "uncertainty": str(provenance.get("uncertainty", "")),
        "unverified": (tuple(provenance["unverified_metadata"])
                       if provenance.get("unverified_metadata") is not None else None),
        "cohort": str(provenance.get("cohort", "")),
        "summary_sha256": provenance.get("summary_sha256"),
    }


def applied_settings_rows(settings: Any) -> tuple[dict[str, Any], ...]:
    """Flatten applied settings/bands for a compact evidence table."""
    if settings is None:
        return ()
    payload = settings.to_dict() if hasattr(settings, "to_dict") else dict(settings)
    rows = [
        {"항목": key, "값": json.dumps(value, ensure_ascii=False, allow_nan=False)}
        for key, value in sorted(payload.items())
        if key != "bands"
    ]
    for index, band in enumerate(payload.get("bands", ()) or ()):
        rows.append({
            "항목": f"bands[{index}]",
            "값": json.dumps(band, ensure_ascii=False, sort_keys=True, allow_nan=False),
        })
    return tuple(rows)


def potential_model_rows(payload: Mapping[str, Any]) -> tuple[dict[str, Any], ...]:
    """Expose the stored C model evidence in producer order.

    This is a presentation projection only.  In particular, it does not
    compare objectives, derive counts from histories, or fill a failed model's
    missing noise/optimizer fields from settings.  ``"unavailable"`` and
    ``"not recorded"`` therefore remain visible in rows rather than becoming
    zeroes or inferred convergence.
    """
    if not isinstance(payload, Mapping):
        return ()

    settings = payload.get("settings")
    settings = settings if isinstance(settings, Mapping) else {}
    declared_window = payload.get("window_cm1")
    if declared_window is None:
        declared_window = settings.get("window_cm1", "unavailable")
    groups = payload.get("groups", ())
    if not isinstance(groups, (list, tuple)):
        return ()

    def _recorded(mapping: Mapping[str, Any], key: str, missing: str) -> Any:
        value = mapping.get(key)
        return missing if value is None else value

    def _flags(model: Mapping[str, Any]) -> str:
        if "flags" not in model or model.get("flags") is None:
            return "not recorded"
        flags = model.get("flags")
        if isinstance(flags, (list, tuple)):
            return ", ".join(str(flag) for flag in flags) or "none recorded"
        return str(flags)

    def _ordered_record_ids(group: Mapping[str, Any],
                            model: Mapping[str, Any]) -> Any:
        if "record_ids" in group and group.get("record_ids") is not None:
            return group.get("record_ids")
        for owner in (group, model):
            records = owner.get("records")
            if not isinstance(records, (list, tuple)):
                continue
            ids = [
                record.get("record_id")
                for record in records
                if isinstance(record, Mapping) and record.get("record_id") is not None
            ]
            if ids:
                return ids
        return "unavailable"

    def _record_context(model: Mapping[str, Any]) -> Any:
        records = model.get("records")
        if not isinstance(records, (list, tuple)):
            return "not recorded"
        context: list[dict[str, Any]] = []
        for record in records:
            if not isinstance(record, Mapping):
                context.append({"record_id": "unavailable"})
                continue
            context.append({
                "record_id": _recorded(record, "record_id", "unavailable"),
                "native_indices": (
                    "recorded" if "native_indices" in record
                    and record.get("native_indices") is not None
                    else "not recorded"
                ),
                "raw_residual": (
                    "recorded" if "residual" in record
                    and record.get("residual") is not None
                    else "not recorded"
                ),
                "whitened_residual": (
                    "recorded" if "whitened_residual" in record
                    and record.get("whitened_residual") is not None
                    else "not recorded"
                ),
                "lag_pairs": (
                    "recorded" if "lag_pairs" in record
                    and record.get("lag_pairs") is not None
                    else "unavailable"
                ),
                "pair_diagnostics": (
                    "recorded" if "pair_diagnostics" in record
                    and record.get("pair_diagnostics") is not None
                    else "unavailable"
                ),
            })
        return context

    rows: list[dict[str, Any]] = []
    for group in groups:
        if not isinstance(group, Mapping):
            continue
        group_id = _recorded(group, "group_id", "unavailable")
        models = group.get("models", {})
        if not isinstance(models, Mapping):
            continue
        group_window = group.get("window_cm1", declared_window)
        for model_id, raw_model in models.items():
            model = raw_model if isinstance(raw_model, Mapping) else {}
            records = model.get("records")
            fit_records = (
                len(records) if isinstance(records, (list, tuple))
                else "not recorded"
            )
            covariance_available = (
                "not recorded"
                if "covariance" not in model
                else model.get("covariance") is not None
            )
            noise = model.get("noise")
            noise = noise if isinstance(noise, Mapping) else {}
            optimizer = model.get("optimizer")
            optimizer = optimizer if isinstance(optimizer, Mapping) else {}
            background = model.get("background")
            background = background if isinstance(background, Mapping) else {}
            record_ids = _ordered_record_ids(group, model)
            rows.append({
                "group_id": group_id,
                "model_id": model_id,
                "status": _recorded(model, "status", "unavailable"),
                "fit_records": fit_records,
                "covariance_available": covariance_available,
                "flags": _flags(model),
                "has_recorded_flags": bool(model.get("flags")),
                "wrss": _recorded(model, "wrss", "unavailable"),
                "penalty": _recorded(model, "penalty", "unavailable"),
                "objective": _recorded(model, "objective", "unavailable"),
                "logdet": _recorded(model, "logdet", "unavailable"),
                "neg2_log_likelihood": _recorded(
                    model, "neg2_log_likelihood", "unavailable"
                ),
                "aicc": _recorded(model, "aicc", "unavailable"),
                "bic": _recorded(model, "bic", "unavailable"),
                "n_points": _recorded(model, "n_points", "not recorded"),
                "n_parameters": _recorded(model, "n_parameters", "not recorded"),
                "information_criterion_scope": _recorded(
                    model, "information_criterion_scope", "not recorded"
                ),
                "record_ids": record_ids,
                "native_record_ids": record_ids,
                "declared_window_cm1": group_window,
                "window_cm1": group_window,
                "profile_id": _recorded(model, "profile_id", "not recorded"),
                "background": (
                    background if background else "not recorded"
                ),
                "background_method": _recorded(
                    background, "method", "not recorded"
                ),
                "noise_model": _recorded(noise, "model", "unavailable"),
                "noise_rho": _recorded(noise, "rho", "unavailable"),
                "noise_sigma": _recorded(noise, "sigma", "unavailable"),
                "noise_status": _recorded(noise, "status", "unavailable"),
                "noise_converged": _recorded(
                    noise, "converged", "not recorded"
                ),
                "declared_noise_max_iterations": _recorded(
                    settings, "noise_max_iterations", "not recorded"
                ),
                "optimizer_status": _recorded(
                    optimizer, "status", "unavailable"
                ),
                "optimizer_converged": _recorded(
                    optimizer, "converged", "not recorded"
                ),
                "optimizer_starts_requested": _recorded(
                    optimizer, "starts_requested", "not recorded"
                ),
                "optimizer_starts_evaluated": _recorded(
                    optimizer, "starts_evaluated", "not recorded"
                ),
                "optimizer_final_noise_starts": _recorded(
                    optimizer, "final_noise_starts", "not recorded"
                ),
                "optimizer_continuations": _recorded(
                    optimizer, "continuations", "not recorded"
                ),
                "optimizer_total_nfev": _recorded(
                    optimizer, "total_nfev", "not recorded"
                ),
                "declared_max_nfev": _recorded(
                    settings, "max_nfev", "not recorded"
                ),
                # Keep each producer-owned sequence separate.  In particular,
                # noise-history checks are not independent starts.
                "starts": (
                    model["starts"] if "starts" in model
                    and model.get("starts") is not None else "not recorded"
                ),
                "continuations": (
                    model["continuations"] if "continuations" in model
                    and model.get("continuations") is not None else "not recorded"
                ),
                "final_start_solutions": (
                    model["final_start_solutions"]
                    if "final_start_solutions" in model
                    and model.get("final_start_solutions") is not None
                    else "not recorded"
                ),
                "noise_history": (
                    noise["history"] if "history" in noise
                    and noise.get("history") is not None else "not recorded"
                ),
                "record_context": _record_context(model),
            })
    return tuple(rows)
