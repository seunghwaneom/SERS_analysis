"""Fast synthetic checks for the frozen Stage 1 characterization runner."""

from collections import Counter

import numpy as np

from scripts.band_v2_stage1_operator import characterize, software_checks


def test_stage1_software_checks_pass_on_synthetic_grid():
    x = np.arange(2195.0, 2256.0 + 0.25, 0.5)
    rows, metadata = characterize(x)
    checks = software_checks(rows)

    assert metadata["case_count"] == 83
    assert len(rows) == 83 * 18
    assert Counter(row["family"] for row in rows) == {
        "translation": 36 * 18,
        "width": 8 * 18,
        "asymmetry": 4 * 18,
        "two_components": 15 * 18,
        "constant_background": 4 * 18,
        "linear_background": 4 * 18,
        "scaling": 4 * 18,
        "interaction": 3 * 18,
        "degenerate": 5 * 18,
    }
    assert checks["passed"]
    assert checks["zero_perturbation"]["n_evaluable"] == 4 * 18
    assert checks["zero_perturbation"]["maximum_absolute_change"] <= 1e-9
    assert checks["contained_symmetric_translation"]["maximum_absolute_error_cm1"] <= 1e-6
    assert all(row["passed"] for row in checks["contained_symmetric_translation"]["translations"])

    masked = [row for row in rows if row["case_id"] == "degenerate_masked_middle"]
    assert all(row["refusal_reason"] == "incomplete_window_support" for row in masked)
    one_point = [
        row for row in rows if row["case_id"] == "degenerate_one_point_run"
        and row["descriptor"].startswith("C_f")
    ]
    assert len(one_point) == 6
    assert all(row["selected_n_points"] == 1 for row in one_point)
    assert all(row["refusal_reason"] == "fewer_than_two_native_points" for row in one_point)
    tied = [
        row for row in rows if row["case_id"] == "degenerate_exact_maximum_ties"
        and row["descriptor"].startswith("C_f") and row["background"] == "B_none"
    ]
    assert len(tied) == 3
    assert all(row["selected_maximum_tie_count"] == 2 for row in tied)
