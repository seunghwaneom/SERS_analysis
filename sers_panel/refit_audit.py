"""The iterative-refit audit, as summary text and as a downloadable record.

This is the one capability the notebook surface offered that the desktop app
does not: the recovery history as a file the analyst can keep. The desktop app
retains the same audit inside its recovery snapshot and plan provenance, but
has no download for it (docs/ITERATIVE_FIT_RECOVERY.md). Porting it here is
what makes retiring the notebook lossless.

The record's shape is unchanged from the notebook's, so a file saved before
this port and one saved after are the same kind of record; only the retired
surface name inside the schema identifier is gone.
"""

from __future__ import annotations

import json
from typing import Any

from sers_core.ui_text import tr

#: Names the record, and appears only inside the downloaded file -- never in a
#: plan or report hash, so renaming it moves nothing scientific. Audits saved
#: before 2026-09-18 carry "sers-marimo-iterative-refit-audit/v1" instead; the
#: payload beneath it is byte-for-byte the same shape, and the version stays at
#: v1 because the record did not change, only the retired surface name in its
#: identifier.
AUDIT_SCHEMA = "sers-iterative-refit-audit/v1"


def build_audit(draft: Any) -> dict[str, Any] | None:
    """The audit for a draft that actually attempted a retry, else ``None``."""
    if draft is None:
        return None
    from sers_core.scenarios import analysis_plan_to_dict

    payload = analysis_plan_to_dict(draft)
    iterative = payload.get("preprocessing_provenance", {}).get("iterative_refit")
    regions = iterative.get("regions", {}) if isinstance(iterative, dict) else {}
    completed = any(
        request.get("attempts")
        for requests in regions.values()
        for request in requests
    )
    if not completed:
        return None
    return {"schema": AUDIT_SCHEMA, "analysis_plan_draft": payload}


def summarize(audit: dict[str, Any]) -> str:
    """One line per region that retried: outcome, status, rounds, terminations."""
    provenance = audit["analysis_plan_draft"]["preprocessing_provenance"]
    regions = provenance["iterative_refit"]["regions"]
    summaries = []
    for region_id, requests in regions.items():
        attempts = [
            attempt for request in requests
            for attempt in request.get("attempts", [])
        ]
        if not attempts:
            continue
        latest = attempts[-1]
        matrices = [
            matrix
            for alternative in latest.get("alternatives", [])
            for matrix in alternative.get("matrices", [])
        ]
        rounds = [
            matrix.get("optimization_rounds") for matrix in matrices
            if matrix.get("optimization_rounds") is not None
        ]
        terminations = sorted(
            {str(matrix.get("optimization_termination")) for matrix in matrices}
        )
        round_text = (
            tr(f"up to {max(rounds)} rounds", f"최대 {max(rounds)}라운드") if rounds
            else tr("no round record", "라운드 기록 없음")
        )
        outcome, status = latest.get("outcome"), latest.get("status")
        summaries.append(tr(
            f"{region_id}: outcome {outcome} · status {status} · {round_text} · "
            f"termination {', '.join(terminations)}",
            f"{region_id}: 결과 {outcome} · 상태 {status} · {round_text} · "
            f"종료 {', '.join(terminations)}",
        ))
    return "\n".join(summaries)


def to_json_bytes(audit: dict[str, Any]) -> bytes:
    return json.dumps(
        audit, ensure_ascii=False, indent=2, allow_nan=False
    ).encode("utf-8")
