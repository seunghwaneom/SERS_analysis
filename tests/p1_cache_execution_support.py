from __future__ import annotations

from dataclasses import dataclass, replace
from hashlib import sha256
import json
from pathlib import Path
from typing import Literal

from sers_core._cpa_evidence_schema import (
    _EXECUTION_SCHEMA,
    _IDENTITY_SCHEMA,
)
from sers_core.config import AnalysisConfig, analysis_plan_content_sha256
from sers_core.explorer_redesign import _analysis_config
from sers_core.pipeline import _staged_preprocessing_provenance
from sers_core.types import (
    FrozenJsonMap,
    ResolvedAnalysisPlan,
    canonical_json_bytes,
    freeze_json_mapping,
)
from tests.p1_support import actual_cn_result


@dataclass(frozen=True, slots=True)
class CNExecutionFixture:
    config: AnalysisConfig
    plan: ResolvedAnalysisPlan


def cn_execution_fixture(root: Path) -> CNExecutionFixture:
    """Retain the real CN plan and exact config built for its numerical call."""
    result = actual_cn_result(root)
    plan = result.plan
    assert isinstance(plan, ResolvedAnalysisPlan)
    assert len(plan.selected_regions) == 1
    config = _analysis_config(
        str((root / "fixture-c-cn" / "cpa").resolve()),
        plan.acquisition_profile,
        source_kind="ui_override",
        provenance=plan.preprocessing_provenance,
    )
    return CNExecutionFixture(config, plan)


def numerical_revision(band: Literal["CC", "CN"]) -> FrozenJsonMap:
    """Build a closed synthetic revision input without claiming C3 acceptance."""
    marker = sha256(f"c2-revision:{band}".encode()).hexdigest()
    dependencies = {
        name: {"version": "c2-fixture", "build": None}
        for name in ("numpy", "scipy", "pybaselines", "numba", "llvmlite", "pentapy")
    }
    return freeze_json_mapping({
        "schema_version": "sers-cpa-numerical-revision/v1",
        "band": band,
        "sources": [{"path": "c2-fixture.py", "symbol": None, "sha256": marker}],
        "codec": {
            "execution_schema": _EXECUTION_SCHEMA,
            "identity_schema": _IDENTITY_SCHEMA,
            "evidence_schema": (
                "sers-cpa-cc-evidence/v1" if band == "CC" else "sers-cpa-cn-evidence/v1"
            ),
        },
        "python": {
            "implementation": "c2-fixture",
            "version": "0",
            "cache_tag": "c2-fixture",
            "compiler": "c2-fixture",
            "platform": "c2-fixture",
            "machine": "c2-fixture",
        },
        "dependencies": dependencies,
        "optional_backends": {"numba": False, "pentapy": False},
        "thread_environment": {},
    })


def plan_for_config(
    plan: ResolvedAnalysisPlan,
    config: AnalysisConfig,
) -> ResolvedAnalysisPlan:
    """Rebind a genuine plan to one deliberate config variation."""
    provenance = json.loads(canonical_json_bytes(plan.preprocessing_provenance))
    provenance.update(_staged_preprocessing_provenance(config))
    rebound = replace(
        plan,
        preprocessing_provenance=freeze_json_mapping(provenance),
        content_sha256="",
    )
    return replace(rebound, content_sha256=analysis_plan_content_sha256(rebound))
