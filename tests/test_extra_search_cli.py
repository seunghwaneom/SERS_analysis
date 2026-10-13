from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from sers_core.config import build_analysis_plan_draft, built_in_acquisition_profile
from sers_core.extra_search import EXTRA_SEARCH_SCHEMA
from sers_core.scenarios import analysis_plan_to_dict, load_analysis_plan
from sers_core.types import AnalysisPlanDraft


SCRIPT = Path(__file__).resolve().parents[1] / "SERS data analysis local.py"


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args, "--plot-scope", "none"],
        cwd=SCRIPT.parent,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
        timeout=120,
    )


@pytest.fixture(scope="module")
def assessed_case(tmp_path_factory):
    root = tmp_path_factory.mktemp("extra-search-cli")
    source = root / "synthetic-spectra"
    source.mkdir()
    x = np.linspace(2200.0, 2280.0, 321)
    for index, voltage in enumerate((0.0, 0.2, 0.4)):
        center = 2240.0 + 0.04 * index
        y = 20.0 + 80.0 * np.exp(-0.5 * ((x - center) / 1.25) ** 2)
        (source / f"synthetic_{voltage:.1f}V.asc").write_text(
            "\n".join(
                f"{point:.8f} {intensity:.12f}"
                for point, intensity in zip(x, y, strict=True)
            ),
            encoding="utf-8",
        )
    draft = build_analysis_plan_draft(
        lifecycle="needs_discovery",
        acquisition_profile=built_in_acquisition_profile(),
        preprocessing_provenance={},
    )
    profile = analysis_plan_to_dict(draft)["acquisition_profile"]
    profile["region_search"]["selection_policy"] = "explicit"
    profile_path = root / "explicit-profile.json"
    profile_path.write_text(json.dumps(profile), encoding="utf-8")
    prior_path = root / "assessment.json"
    assessed = _run_cli(
        "--data-root", str(source),
        "--acquisition-profile", str(profile_path),
        "--baseline-method", "endpoint",
        "--baseline-challengers", "",
        "--speed-profile", "fast",
        "--fit-attempts", "2",
        "--fit-maxfev", "1200",
        "--region", "2232", "2248",
        "--write-analysis-plan", str(prior_path),
    )
    assert assessed.returncode == 3, assessed.stdout
    prior = load_analysis_plan(prior_path)
    assert isinstance(prior, AnalysisPlanDraft)
    assert prior.lifecycle in {"assessed", "awaiting_decisions"}
    assert len(prior.recommendations) == 1
    return source, prior_path, prior


@pytest.mark.parametrize("lifecycle", ["assessed", "awaiting_decisions"])
def test_extra_search_reassesses_and_preserves_prior(assessed_case, tmp_path, lifecycle):
    source, original_path, original = assessed_case
    prior_path = original_path
    if lifecycle != original.lifecycle:
        prior = build_analysis_plan_draft(
            lifecycle=lifecycle,
            acquisition_profile=original.acquisition_profile,
            candidates=original.candidates,
            suggested_regions=original.suggested_regions,
            selected_regions=original.selected_regions,
            recommendations=original.recommendations,
            partial_decisions=original.partial_decisions,
            preprocessing_provenance=original.preprocessing_provenance,
        )
        prior_path = tmp_path / "prior.json"
        prior_path.write_text(json.dumps(analysis_plan_to_dict(prior)), encoding="utf-8")
    prior = load_analysis_plan(prior_path)
    prior_bytes = prior_path.read_bytes()
    output_path = tmp_path / "new.assessment.json"
    completed = _run_cli(
        "--data-root", str(source),
        "--analysis-plan", str(prior_path),
        "--extra-search", "2",
        "--write-analysis-plan", str(output_path),
    )
    assert completed.returncode == 3, completed.stdout
    new = load_analysis_plan(output_path)
    assert isinstance(new, AnalysisPlanDraft)
    assert new.lifecycle in {"assessed", "awaiting_decisions"}
    sidecar_path = output_path.with_suffix(".extra-search.json")
    comparison = json.loads(sidecar_path.read_text(encoding="utf-8"))
    prior_provenance = analysis_plan_to_dict(prior)["preprocessing_provenance"]
    new_provenance = analysis_plan_to_dict(new)["preprocessing_provenance"]
    prior_fitting = prior_provenance["fitting"]
    new_fitting = new_provenance["fitting"]
    assert comparison["schema"] == EXTRA_SEARCH_SCHEMA
    assert comparison["factor"] == 2
    assert comparison["prior_plan_sha256"] == hashlib.sha256(prior_bytes).hexdigest()
    assert comparison["prior_plan_content_sha256"] == prior.content_sha256
    assert comparison["new_plan_content_sha256"] == new.content_sha256
    for field in ("fit_attempts", "fit_maxfev"):
        assert comparison[field] == {
            "prior": prior_fitting[field],
            "new": 2 * prior_fitting[field],
        }
        assert new_fitting[field] == 2 * prior_fitting[field]
        assert new_fitting[f"assessment_{field}"] == 2 * prior_fitting[field]
    assert new.acquisition_profile == prior.acquisition_profile
    assert new.candidates == prior.candidates
    assert new.selected_regions == prior.selected_regions
    assert (
        new.recommendations[0].assessment_input_sha256
        != prior.recommendations[0].assessment_input_sha256
    )
    for field, value in prior_provenance.items():
        if field not in {"fitting", "optimization_audit"}:
            assert new_provenance[field] == value
    assert prior_path.read_bytes() == prior_bytes
    prefix = "STAGED_EXTRA_SEARCH: "
    summaries = [
        json.loads(line[len(prefix):])
        for line in completed.stdout.splitlines()
        if line.startswith(prefix)
    ]
    assert summaries == [{
        "factor": 2,
        "fit_attempts": new_fitting["fit_attempts"],
        "fit_maxfev": new_fitting["fit_maxfev"],
        "summary": comparison["summary"],
        "sidecar_path": str(sidecar_path.resolve()),
    }]


@pytest.mark.parametrize(
    ("case", "problem"),
    [
        ("factor", "FACTOR"),
        ("no_plan", "--analysis-plan"),
        ("no_output", "--write-analysis-plan"),
        ("same_output", "--write-analysis-plan"),
        ("existing_sidecar", "sidecar already exists"),
        ("decide", "--decide"),
        ("region", "--region"),
        ("region_width", "--region-width"),
        ("fit_attempts", "--fit-attempts"),
        ("fit_maxfev", "--fit-maxfev"),
        ("unassessed", "AnalysisPlanDraft"),
    ],
)
def test_extra_search_usage_guards(assessed_case, tmp_path, case, problem):
    source, prior_path, prior = assessed_case
    prior_bytes = prior_path.read_bytes()
    output_path = tmp_path / "new.json"
    args = ["--data-root", str(source), "--extra-search", "1" if case == "factor" else "2"]
    input_path = prior_path
    if case == "unassessed":
        draft = build_analysis_plan_draft(
            lifecycle="needs_discovery",
            acquisition_profile=prior.acquisition_profile,
            preprocessing_provenance=prior.preprocessing_provenance,
        )
        input_path = tmp_path / "unassessed.json"
        input_path.write_text(json.dumps(analysis_plan_to_dict(draft)), encoding="utf-8")
    if case != "no_plan":
        args.extend(["--analysis-plan", str(input_path)])
    if case != "no_output":
        args.extend([
            "--write-analysis-plan",
            str(prior_path if case == "same_output" else output_path),
        ])
    sidecar_path = output_path.with_suffix(".extra-search.json")
    if case == "existing_sidecar":
        sidecar_path.write_text("preserved sidecar", encoding="utf-8")
    conflicts = {
        "decide": ["--decide", prior.selected_regions[0].region_id, "gaussian", "1"],
        "region": ["--region", "2232", "2248"],
        "region_width": ["--region-width", "20"],
        "fit_attempts": ["--fit-attempts", "4"],
        "fit_maxfev": ["--fit-maxfev", "2400"],
    }
    args.extend(conflicts.get(case, []))
    completed = _run_cli(*args)
    assert completed.returncode == 2, completed.stdout
    assert problem in completed.stdout
    assert not output_path.exists()
    assert "STAGED_EXTRA_SEARCH: " not in completed.stdout
    assert prior_path.read_bytes() == prior_bytes
    if case == "existing_sidecar":
        assert sidecar_path.read_text(encoding="utf-8") == "preserved sidecar"
    else:
        assert not sidecar_path.exists()


def test_normal_plan_replay_stays_byte_identical(assessed_case, tmp_path):
    source, prior_path, _prior = assessed_case
    prior_bytes = prior_path.read_bytes()
    output_path = tmp_path / "normal.json"
    completed = _run_cli(
        "--data-root", str(source),
        "--analysis-plan", str(prior_path),
        "--write-analysis-plan", str(output_path),
    )
    assert completed.returncode == 3, completed.stdout
    assert output_path.read_bytes() == prior_bytes
    assert prior_path.read_bytes() == prior_bytes
    assert "STAGED_EXTRA_SEARCH: " not in completed.stdout
    assert not output_path.with_suffix(".extra-search.json").exists()
