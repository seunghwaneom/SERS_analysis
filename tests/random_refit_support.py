"""Real synthetic ASC workflow shared by retry tests and explicit browser QA."""

from pathlib import Path

import numpy as np

from sers_core.models import pseudo_voigt
from sers_core.session_workflow import SessionWorkflow
from sers_core.types import ModelChoice


def build_withheld_workflow(
    root: Path, *, nonlinear: bool = True, include_control: bool = False,
    component_count: int = 1,
) -> SessionWorkflow:
    source = Path(root)
    x = np.linspace(2180.0, 2300.0, 121)
    rng = np.random.default_rng(918)
    for spot in ("A", "B") if include_control else ("A",):
        folder = source / f"Spot {spot}"
        folder.mkdir(parents=True)
        for voltage, displacement in zip(
            (-0.4, -0.2, 0.0, 0.2, 0.4), (0.0, 0.0, 4.0, 0.0, 0.0), strict=True,
        ):
            center = 2240.0 + voltage + (displacement if nonlinear and spot == "A" else 0.0)
            y = 40.0 + pseudo_voigt(x, 160.0, center, 3.0, 0.45)
            if component_count == 2:
                y += pseudo_voigt(x, 110.0, 2258.0 - voltage, 2.5, 0.35)
            y += rng.normal(0.0, 0.02, x.size)
            np.savetxt(folder / f"sample_{voltage:+.1f}V.asc", np.column_stack((x, y)))
    workflow = SessionWorkflow()
    workflow.configure(
        str(source), 2210.0, 2270.0, "endpoint",
        assessment_fit_attempts=1, assessment_fit_maxfev=120,
    )
    workflow.discover()
    candidates = tuple(
        min(workflow.draft.candidates.candidates, key=lambda item: abs(item.center_cm1 - center))
        for center in ((2240.0, 2258.0) if component_count == 2 else (2240.0,))
    )
    workflow.select_candidates(
        tuple(candidate.candidate_id for candidate in candidates), merge=component_count > 1,
    )
    workflow.assess()
    region = workflow.draft.selected_regions[0]
    workflow.decide(region.region_id, ModelChoice("pseudo_voigt", component_count))
    workflow.run_final()
    return workflow
