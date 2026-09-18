from __future__ import annotations

from copy import deepcopy
from dataclasses import fields
import json
from typing import Any

import pytest

from sers_core.marimo_potential_response_form import (
    POTENTIAL_RESPONSE_FORM_SCHEMA,
    new_potential_response_form,
    parse_potential_response_form,
    potential_response_form_from_settings,
)
from sers_core.potential_response_types import BandRole, PotentialResponseSettings


_REVIEW_SHA = "a" * 64
_OTHER_REVIEW_SHA = "b" * 64
_BAND_KEYS = {item.name for item in fields(BandRole)}
_SETTINGS_KEYS = {
    item.name for item in fields(PotentialResponseSettings) if item.name != "bands"
}


def _row(
    role: str,
    candidate_id: str,
    bounds_cm1: tuple[float, float],
    **changes: object,
) -> dict[str, Any]:
    value = BandRole(
        role=role,
        candidate_id=candidate_id,
        bounds_cm1=bounds_cm1,
        confirmed_by="analyst",
    ).to_dict()
    value.update(changes)
    return value


def _form_with(*bands: dict[str, Any]) -> dict[str, Any]:
    value = new_potential_response_form(review_input_sha256=_REVIEW_SHA)
    value["bands"] = list(bands)
    return value


def test_form_round_trip_preserves_every_setting_and_band_field() -> None:
    settings = PotentialResponseSettings(
        bands=(
            BandRole(
                role="custom shoulder",
                candidate_id="manual-shoulder",
                bounds_cm1=(1760.0, 1810.0),
                confirmed_by="reviewer one",
                center_mode="quadratic",
                width_mode="split_loglinear",
                origin="manual",
                rationale="visible shoulder retained by expert review",
            ),
            BandRole(
                role="CN",
                candidate_id="candidate-cn",
                bounds_cm1=(2205.0, 2270.0),
                confirmed_by="reviewer two",
                center_mode="free",
                width_mode="split_constant",
                origin="automatic",
                rationale="reviewed candidate",
            ),
        ),
        window_cm1=(1650.0, 2450.0),
        cc_window_cm1=(1880.0, 2090.0),
        models=("E3", "R_W"),
        background="polynomial_cubic",
        knot_spacing_cm1=83.0,
        baseline_penalty=0.25,
        noise_model="white",
        starts=4,
        max_nfev=1400,
        seed=42,
        noise_max_iterations=7,
        noise_tolerance=2e-5,
        u0=-0.2,
        reference_record_id="reference-record",
        review_input_sha256=_REVIEW_SHA,
        fwhm_bounds_cm1=(3.0, 120.0),
        slope_bounds_cm1_per_v=(-80.0, 90.0),
        curvature_bounds_cm1_per_v2=(-70.0, 75.0),
        width_slope_bounds_per_v=(-1.5, 1.75),
        q_bounds=(-9.0, 10.0),
        eta=0.4,
        eta_bounds=(0.1, 0.9),
        fit_eta=False,
        asymmetry=0.1,
        asymmetry_bounds=(-0.4, 0.6),
        fit_asymmetry=True,
        minimum_points=7,
    )

    form = potential_response_form_from_settings(settings)

    assert set(form) == {"schema_version", "settings", "bands"}
    assert form["schema_version"] == POTENTIAL_RESPONSE_FORM_SCHEMA
    assert set(form["settings"]) == _SETTINGS_KEYS
    assert all(set(row) == _BAND_KEYS for row in form["bands"])
    assert parse_potential_response_form(form).to_dict() == settings.to_dict()


def test_new_form_uses_complete_dataclass_defaults_and_validates_review_hash() -> None:
    form = new_potential_response_form(review_input_sha256=_REVIEW_SHA)

    expected = PotentialResponseSettings(
        bands=(BandRole("CN", "cn", (2200.0, 2260.0), "analyst"),),
        review_input_sha256=_REVIEW_SHA,
    ).to_dict()
    expected.pop("bands")
    assert form["schema_version"] == POTENTIAL_RESPONSE_FORM_SCHEMA
    assert set(form["settings"]) == _SETTINGS_KEYS
    assert form["settings"] == expected
    assert form["bands"] == []

    with pytest.raises(ValueError, match="lowercase SHA-256"):
        new_potential_response_form(review_input_sha256="A" * 64)


def test_form_rejects_unknown_or_omitted_retained_data() -> None:
    valid = _form_with(_row("CN", "cn", (2200.0, 2260.0)))

    cases: list[dict[str, Any]] = []
    for section, field in (
        (None, "bands"),
        ("settings", "minimum_points"),
        ("bands", "rationale"),
    ):
        candidate = deepcopy(valid)
        if section is None:
            candidate.pop(field)
        elif section == "settings":
            candidate["settings"].pop(field)
        else:
            candidate["bands"][0].pop(field)
        cases.append(candidate)

    for section, field in (
        (None, "extra"),
        ("settings", "extra_setting"),
        ("bands", "extra_role_policy"),
    ):
        candidate = deepcopy(valid)
        if section is None:
            candidate[field] = True
        elif section == "settings":
            candidate["settings"][field] = True
        else:
            candidate["bands"][0][field] = True
        cases.append(candidate)

    for candidate in cases:
        with pytest.raises(ValueError, match="[Mm]issing|[Uu]nknown"):
            parse_potential_response_form(candidate)


def test_form_rejects_unsupported_schema_and_shapes() -> None:
    valid = _form_with(_row("CN", "cn", (2200.0, 2260.0)))
    unsupported = deepcopy(valid)
    unsupported["schema_version"] = "sers-potential-response-form/v2"

    with pytest.raises(ValueError, match="Unsupported"):
        parse_potential_response_form(unsupported)
    with pytest.raises(TypeError, match="mapping"):
        parse_potential_response_form(json.loads("[]"))

    bad_settings = deepcopy(valid)
    bad_settings["settings"] = []
    with pytest.raises(TypeError, match="settings.*mapping"):
        parse_potential_response_form(bad_settings)

    bad_bands = deepcopy(valid)
    bad_bands["bands"] = "CN"
    with pytest.raises(TypeError, match="bands.*sequence"):
        parse_potential_response_form(bad_bands)


def test_optional_cn_and_2176_are_independently_valid() -> None:
    cn = _row("CN", "cn", (2200.0, 2260.0))
    band_2176 = _row("band_2176", "2176", (2140.0, 2190.0))

    for rows in ((cn,), (band_2176,), (cn, band_2176)):
        parsed = parse_potential_response_form(_form_with(*rows))
        assert [band.role for band in parsed.bands] == [row["role"] for row in rows]


@pytest.mark.parametrize(
    "roles",
    [
        ("CC_low",),
        ("CC_low", "CC_mid"),
        ("CC_mid", "CC_high"),
    ],
)
def test_partial_cc_triplets_are_rejected(roles: tuple[str, ...]) -> None:
    bounds = {
        "CC_low": (1910.0, 1950.0),
        "CC_mid": (1960.0, 2010.0),
        "CC_high": (2020.0, 2070.0),
    }
    rows = tuple(_row(role, role, bounds[role]) for role in roles)

    with pytest.raises(ValueError, match="selected together"):
        parse_potential_response_form(_form_with(*rows))

    complete = tuple(_row(role, role, bounds[role]) for role in bounds)
    assert len(parse_potential_response_form(_form_with(*complete)).bands) == 3


def test_form_rejects_alias_role_and_candidate_duplicates() -> None:
    alias_duplicates = _form_with(
        _row("low", "low-candidate", (1910.0, 1950.0)),
        _row("CC_low", "canonical-candidate", (1915.0, 1955.0)),
    )
    with pytest.raises(ValueError, match="role values must be unique"):
        parse_potential_response_form(alias_duplicates)

    candidate_duplicates = _form_with(
        _row("CN", "same-candidate", (2200.0, 2260.0)),
        _row("custom", "same-candidate", (2300.0, 2350.0)),
    )
    with pytest.raises(ValueError, match="candidate_id values must be unique"):
        parse_potential_response_form(candidate_duplicates)


def test_form_rejects_unconfirmed_and_unjustified_manual_roles() -> None:
    with pytest.raises(ValueError, match="confirmed_by"):
        parse_potential_response_form(
            _form_with(_row("CN", "cn", (2200.0, 2260.0), confirmed_by=""))
        )

    with pytest.raises(ValueError, match="rationale"):
        parse_potential_response_form(
            _form_with(
                _row(
                    "custom",
                    "manual-custom",
                    (2300.0, 2350.0),
                    origin="manual",
                    rationale="",
                )
            )
        )


def test_parser_binds_absent_review_hash_but_rejects_conflict() -> None:
    form = new_potential_response_form()
    form["bands"] = [_row("CN", "cn", (2200.0, 2260.0))]

    parsed = parse_potential_response_form(form, review_input_sha256=_REVIEW_SHA)
    assert parsed.review_input_sha256 == _REVIEW_SHA

    conflicting = deepcopy(form)
    conflicting["settings"]["review_input_sha256"] = _OTHER_REVIEW_SHA
    with pytest.raises(ValueError, match="conflict"):
        parse_potential_response_form(
            conflicting, review_input_sha256=_REVIEW_SHA
        )
