from __future__ import annotations

import json
from pathlib import Path

import pytest


def test_corpus_is_bounded_disjoint_and_immutable(tmp_path: Path) -> None:
    from sers_core.general_sers_corpus import generate_general_sers_corpus

    root = tmp_path / "corpus"
    manifest = generate_general_sers_corpus(root)
    assert manifest.schema_version == "general-sers-corpus/v2"
    assert 20 <= len(manifest.cases) <= 80
    assert len({case.case_id for case in manifest.cases}) == len(manifest.cases)
    assert len({case.seed for case in manifest.cases}) == len(manifest.cases)
    ranges = {
        "development": (100_000, 200_000),
        "calibration": (200_000, 300_000),
        "candidate": (300_000, 400_000),
        "holdout": (400_000, 500_000),
    }
    assert all(
        lower <= case.seed < upper
        for case in manifest.cases
        for lower, upper in (ranges[case.stratum],)
    )
    for relative, digest in manifest.asset_sha256s:
        import hashlib
        assert hashlib.sha256((root / relative).read_bytes()).hexdigest() == digest
    payload = json.loads((root / "corpus-manifest.json").read_text(encoding="utf-8"))
    assert payload["content_sha256"] == manifest.content_sha256
    with pytest.raises(FileExistsError):
        generate_general_sers_corpus(root)


def _load_case_assets(root: Path, case_id: str) -> list[tuple[list[float], list[float], dict[str, object]]]:
    manifest = json.loads((root / "corpus-manifest.json").read_text(encoding="utf-8"))
    case = next(item for item in manifest["cases"] if item["case_id"] == case_id)
    loaded = []
    for record_id in case["record_ids"]:
        rows = []
        for line in (root / record_id).read_text(encoding="utf-8").splitlines():
            fields = line.split()
            if len(fields) == 2:
                try:
                    rows.append((float(fields[0]), float(fields[1])))
                except ValueError:
                    pass
        truth_path = (root / record_id).with_suffix(".truth.json")
        loaded.append(([row[0] for row in rows], [row[1] for row in rows], json.loads(truth_path.read_text(encoding="utf-8"))))
    return loaded


def test_factor_labels_change_generated_arrays_and_truth(tmp_path: Path) -> None:
    from sers_core.general_sers_corpus import generate_general_sers_corpus

    root = tmp_path / "behavioral-corpus"
    generate_general_sers_corpus(root)
    uniform = _load_case_assets(root, "development-centered-strong")[0]
    nonuniform = _load_case_assets(root, "development-severe-nonuniform")[0]
    uniform_steps = [b - a for a, b in zip(uniform[0], uniform[0][1:])]
    nonuniform_steps = [b - a for a, b in zip(nonuniform[0], nonuniform[0][1:])]
    assert max(uniform_steps) / min(uniform_steps) < 1.001
    assert max(nonuniform_steps) / min(nonuniform_steps) > 1.10

    left = _load_case_assets(root, "development-left-boundary")[0][2]
    right = _load_case_assets(root, "development-right-boundary")[0][2]
    middle = _load_case_assets(root, "development-mid-domain")[0][2]
    assert left["components"][0]["center_cm1"] < middle["components"][0]["center_cm1"] < right["components"][0]["center_cm1"]

    shifted = _load_case_assets(root, "development-shifted-domain")[0][0]
    assert min(shifted) > min(uniform[0])
    left_truncated = _load_case_assets(root, "development-left-truncated")[0][0]
    right_truncated = _load_case_assets(root, "development-right-truncated")[0][0]
    assert min(left_truncated) > min(uniform[0])
    assert max(right_truncated) < max(uniform[0])

    shot = _load_case_assets(root, "calibration-shot-point-stress")[0][2]
    correlated = _load_case_assets(root, "calibration-ar1-point-stress")[0][2]
    assert shot["noise_identity"] == "poisson_shot"
    assert correlated["noise_identity"] == "ar1_correlated"
    subresolution = _load_case_assets(root, "development-sub-resolution")[0][2]
    separation = abs(subresolution["components"][0]["center_cm1"] - subresolution["components"][1]["center_cm1"])
    assert separation < subresolution["components"][0]["fwhm_cm1"]
    negative = _load_case_assets(root, "development-negative-band")[0]
    center_index = min(range(len(negative[0])), key=lambda index: abs(negative[0][index] - negative[2]["components"][0]["center_cm1"]))
    assert negative[1][center_index] < negative[2]["baseline_at_center"]
    step = _load_case_assets(root, "development-step-baseline")[0][2]
    assert step["baseline_right_limit"] - step["baseline_left_limit"] >= 50.0


def test_every_record_has_independent_seed_and_parameter_identity(tmp_path: Path) -> None:
    from sers_core.general_sers_corpus import generate_general_sers_corpus

    root = tmp_path / "seeded-corpus"
    manifest = generate_general_sers_corpus(root)
    truths = [truth for case in manifest.cases for _, _, truth in _load_case_assets(root, case.case_id)]
    seeds = [truth["record_seed"] for truth in truths]
    identities = [truth["parameter_identity"] for truth in truths]
    assert len(seeds) == len(set(seeds))
    assert len(identities) == len(set(identities))
    strong = [truth for truth in truths if truth["case_id"].endswith("centered-strong")]
    assert len({truth["parameter_identity"] for truth in strong}) == len(strong)
    assert len({truth["noise_realization_sha256"] for truth in strong}) == len(strong)


def test_truth_quantities_are_independent_generating_function_projections(tmp_path: Path) -> None:
    from sers_core.general_sers_corpus import generate_general_sers_corpus

    root = tmp_path / "truth-corpus"
    generate_general_sers_corpus(root)
    _, _, truth = _load_case_assets(root, "development-centered-strong")[0]
    component = truth["components"][0]
    assert component["fwhm_cm1"] != pytest.approx(2.0 * component["width_parameter_cm1"])
    assert component["fixed_support_area"] < component["full_domain_area"]
    assert truth["fixed_support_bounds_cm1"][0] < component["center_cm1"] < truth["fixed_support_bounds_cm1"][1]


def test_generator_is_independent_and_confirmatory_cells_have_sixty_cohorts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sers_core.models as production_models
    from sers_core.general_sers_corpus import generate_general_sers_corpus

    monkeypatch.setattr(
        production_models,
        "pseudo_voigt",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("production model used")),
    )
    root = tmp_path / "independent-corpus"
    manifest = generate_general_sers_corpus(root)
    confirmatory = {
        case.case_id: case for case in manifest.cases
        if case.stratum in ("calibration", "candidate", "holdout")
    }
    assert len(confirmatory["calibration-estimator-control"].record_ids) == 180
    assert len(confirmatory["calibration-realistic-core"].record_ids) == 180
    assert len(confirmatory["calibration-flat-null"].record_ids) == 180
    assert len(confirmatory["calibration-shot-point-stress"].record_ids) == 180
    assert len(confirmatory["calibration-ar1-point-stress"].record_ids) == 180
    assert len(confirmatory["calibration-width-drift-stress"].record_ids) == 180
    assert len(confirmatory["candidate-realistic-core"].record_ids) == 180
    assert len(confirmatory["candidate-flat-null"].record_ids) == 180
    assert len(confirmatory["holdout-estimator-control"].record_ids) == 180
    assert len(confirmatory["holdout-realistic-core"].record_ids) == 180
    assert len(confirmatory["holdout-flat-null"].record_ids) == 180
    for case in confirmatory.values():
        seeds = [_load_case_assets(root, case.case_id)[index][2]["record_seed"] for index in range(len(case.record_ids))]
        lower = {"calibration": 200_000, "candidate": 300_000, "holdout": 400_000}[case.stratum]
        assert len(seeds) == len(set(seeds))
        assert all(lower <= seed < lower + 100_000 for seed in seeds)


def test_noise_mechanisms_and_geometry_are_exactly_data_shaped(tmp_path: Path) -> None:
    from sers_core.general_sers_corpus import generate_general_sers_corpus

    root = tmp_path / "mechanism-corpus"
    generate_general_sers_corpus(root)
    _, shot_y, shot_truth = _load_case_assets(root, "calibration-shot-point-stress")[0]
    gain = shot_truth["noise_parameters"]["gain"]
    assert all(abs(value * gain - round(value * gain)) < 1e-8 for value in shot_y)
    _, _, ar_truth = _load_case_assets(root, "calibration-ar1-point-stress")[0]
    rho = ar_truth["noise_parameters"]["rho"]
    sigma = ar_truth["noise_parameters"]["stationary_sigma"]
    noise = ar_truth["noise_vector"]
    innovations = ar_truth["standard_normal_draws"]
    assert noise[0] == pytest.approx(sigma * innovations[0])
    for index in range(1, len(noise)):
        assert noise[index] == pytest.approx(
            rho * noise[index - 1]
            + sigma * (1.0 - rho**2) ** 0.5 * innovations[index]
        )
    x, _, subresolution = _load_case_assets(root, "development-sub-resolution")[0]
    separation = abs(
        subresolution["components"][0]["center_cm1"]
        - subresolution["components"][1]["center_cm1"]
    )
    assert separation < min(b - a for a, b in zip(x, x[1:]))
    domains = [asset[0] for asset in _load_case_assets(root, "development-no-common-domain")]
    assert max(min(values) for values in domains) > min(max(values) for values in domains)


def test_confirmatory_core_schedule_stays_inside_frozen_geometry(tmp_path: Path) -> None:
    from sers_core.general_sers_corpus import generate_general_sers_corpus

    root = tmp_path / "confirmatory-geometry"
    generate_general_sers_corpus(root)
    assets = _load_case_assets(root, "calibration-realistic-core")
    baselines = set()
    sampling_kinds = set()
    for x, _, truth in assets:
        component = truth["components"][0]
        fwhm = component["fwhm_cm1"]
        steps = [right - left for left, right in zip(x, x[1:])]
        samples = fwhm / max(steps)
        edge = min(
            component["center_cm1"] - min(x),
            max(x) - component["center_cm1"],
        ) / fwhm
        assert 9.0 <= samples <= 18.0
        assert 2.5 <= edge <= 8.0 + 1e-8
        assert max(steps) / min(steps) <= 1.04
        baselines.add(truth["baseline_identity"])
        sampling_kinds.add(truth["sampling_identity"])
    assert baselines == {"linear", "quadratic", "broad_fluorescence"}
    assert sampling_kinds == {"uniform", "mildly_nonuniform"}


def test_development_pairwise_overlap_snr_cases_change_arrays(tmp_path: Path) -> None:
    from sers_core.general_sers_corpus import generate_general_sers_corpus

    root = tmp_path / "pairwise-corpus"
    manifest = generate_general_sers_corpus(root)
    by_id = {case.case_id: case for case in manifest.cases}
    assert "development-overlap-weak" in by_id
    assert "development-overlap-strong" in by_id
    weak = _load_case_assets(root, "development-overlap-weak")[0]
    strong = _load_case_assets(root, "development-overlap-strong")[0]
    weak_truth = weak[2]
    strong_truth = strong[2]
    assert len(weak_truth["components"]) == len(strong_truth["components"]) == 2
    weak_separation = abs(
        weak_truth["components"][0]["center_cm1"]
        - weak_truth["components"][1]["center_cm1"]
    )
    assert weak_separation < weak_truth["components"][0]["fwhm_cm1"]
    assert weak_truth["target_snr"] < strong_truth["target_snr"]
    assert weak_truth["noise_realization_sha256"] != strong_truth["noise_realization_sha256"]


def test_confirmatory_numeric_schedules_are_disjoint_without_identity_fields(
    tmp_path: Path,
) -> None:
    from sers_core.general_sers_corpus import generate_general_sers_corpus

    root = tmp_path / "disjoint-schedules"
    generate_general_sers_corpus(root)

    def schedule(case_id: str) -> set[tuple[float, ...]]:
        rows = set()
        for _, _, truth in _load_case_assets(root, case_id):
            component = truth["components"][0]
            rows.add(
                (
                    component["center_cm1"],
                    component["fwhm_cm1"],
                    component["height"],
                    component["gaussian_sigma_cm1"],
                    component["lorentz_gamma_cm1"],
                    truth["target_snr"],
                )
            )
        return rows

    calibration = schedule("calibration-realistic-core")
    candidate = schedule("candidate-realistic-core")
    holdout = schedule("holdout-realistic-core")
    assert calibration.isdisjoint(candidate)
    assert calibration.isdisjoint(holdout)
    assert candidate.isdisjoint(holdout)


def test_flat_null_matches_realistic_core_nuisance_schedule(tmp_path: Path) -> None:
    from sers_core.general_sers_corpus import generate_general_sers_corpus

    root = tmp_path / "null-parity"
    generate_general_sers_corpus(root)
    core = _load_case_assets(root, "calibration-realistic-core")
    null = _load_case_assets(root, "calibration-flat-null")
    for (_, _, core_truth), (_, _, null_truth) in zip(core, null, strict=True):
        assert core_truth["baseline_identity"] == null_truth["baseline_identity"]
        assert core_truth["sampling_identity"] == null_truth["sampling_identity"]
        assert core_truth["noise_parameters"] == null_truth["noise_parameters"]
    severe = _load_case_assets(root, "development-severe-nonuniform")[0][2]
    assert severe["sampling_identity"] == "severely_nonuniform"


def test_confirmatory_cells_are_sixty_independent_three_potential_cohorts(
    tmp_path: Path,
) -> None:
    from sers_core.general_sers_corpus import generate_general_sers_corpus

    root = tmp_path / "cohort-corpus"
    manifest = generate_general_sers_corpus(root)
    assert manifest.schema_version == "general-sers-corpus/v2"
    confirmatory = [
        case
        for case in manifest.cases
        if case.stratum in ("calibration", "candidate", "holdout")
    ]
    assert "calibration-width-drift-stress" in {
        case.case_id for case in confirmatory
    }
    for case in confirmatory:
        assert len(case.cohort_ids) == 60
        assert len(case.record_ids) == 180
        assert len(case.designated_record_ids) == 60
        for cohort_index, cohort_id in enumerate(case.cohort_ids):
            cohort_records = [
                record_id for record_id in case.record_ids if f"/{cohort_id}/" in record_id
            ]
            assert len(cohort_records) == 3
            assert case.designated_record_ids[cohort_index] == cohort_records[
                cohort_index % 3
            ]


def test_confirmatory_shape_is_constant_within_and_varies_across_cohorts(
    tmp_path: Path,
) -> None:
    from sers_core.general_sers_corpus import generate_general_sers_corpus

    root = tmp_path / "cohort-shapes"
    generate_general_sers_corpus(root)
    for case_id in (
        "calibration-estimator-control",
        "calibration-realistic-core",
    ):
        assets = _load_case_assets(root, case_id)
        cohort_widths = []
        for offset in range(0, len(assets), 3):
            cohort = assets[offset : offset + 3]
            widths = [row[2]["components"][0]["fwhm_cm1"] for row in cohort]
            grids = [row[0] for row in cohort]
            assert widths[0] == pytest.approx(widths[1]) == pytest.approx(widths[2])
            assert grids[0] == grids[1] == grids[2]
            cohort_widths.append(widths[0])
        assert len(set(cohort_widths)) == 60

    drift = _load_case_assets(root, "calibration-width-drift-stress")
    first_widths = [row[2]["components"][0]["fwhm_cm1"] for row in drift[:3]]
    assert first_widths[0] < first_widths[1] < first_widths[2]
    assert first_widths[0] / first_widths[1] == pytest.approx(0.9)
    assert first_widths[2] / first_widths[1] == pytest.approx(1.1)


def test_subresolution_truth_separates_latent_terms_from_observable_envelope(
    tmp_path: Path,
) -> None:
    from sers_core.general_sers_corpus import generate_general_sers_corpus

    root = tmp_path / "observable-envelope"
    generate_general_sers_corpus(root)
    truth = _load_case_assets(root, "development-sub-resolution")[0][2]
    assert len(truth["latent_components"]) == 2
    assert len(truth["observable_envelope_components"]) == 1
    assert truth["estimand_metadata"] == {
        "claim_kind": "observable_band_envelope",
        "latent_resolution_claim": False,
    }
