"""In-memory, provenance-bound exports of published exploratory peak searches.

These exports never read spectra or execute fitting, and are not reviewed
publication packages. Their digest detects accidental or external changes.
"""

from __future__ import annotations

import csv
from hashlib import sha256
import io
import json
from typing import Any, Mapping


EXPORT_SCHEMA = "sers-adaptive-peak-search-export/v1"


def _canonical(value: object) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _validated_result(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Detach JSON data before rendering or exporting the published snapshot."""
    if not isinstance(payload, Mapping):
        raise TypeError("An adaptive peak-search result mapping is required.")
    result = json.loads(_canonical(dict(payload)))
    required = ("schema", "region_id", "input_sha256", "evidence_sha256", "models", "policy")
    if any(name not in result for name in required):
        raise ValueError("Incomplete adaptive peak-search result.")
    if result["schema"] != "adaptive-peak-search/v1":
        raise ValueError("Unsupported adaptive peak-search result schema.")
    if not isinstance(result["region_id"], str) or not result["region_id"]:
        raise ValueError("Adaptive peak-search region identity is missing.")
    digest = result["input_sha256"]
    if not isinstance(digest, str) or len(digest) != 64 or any(
        character not in "0123456789abcdef" for character in digest
    ):
        raise ValueError("Adaptive peak-search input digest is invalid.")
    if not isinstance(result["models"], list) or not isinstance(result["policy"], dict):
        raise ValueError("Adaptive peak-search models and policy are invalid.")
    choices = []
    for model in result["models"]:
        if not isinstance(model, dict) or not isinstance(model.get("choice_id"), str):
            raise ValueError("Adaptive peak-search model identity is missing.")
        choices.append(model["choice_id"])
    if len(set(choices)) != len(choices):
        raise ValueError("Adaptive peak-search model identities must be unique.")
    from .adaptive_peak_search import validate_adaptive_peak_search_payload

    validate_adaptive_peak_search_payload(result)
    return result


def adaptive_peak_search_json(payload: Mapping[str, Any]) -> bytes:
    result = _validated_result(payload)
    return _canonical({
        "schema": EXPORT_SCHEMA,
        "result_sha256": sha256(_canonical(result)).hexdigest(),
        "result": result,
    }) + b"\n"


def read_adaptive_peak_search_json(data: bytes | str) -> dict[str, Any]:
    def reject_constant(value: str) -> None:
        raise ValueError(f"Non-finite JSON constant: {value}.")

    envelope = json.loads(data, parse_constant=reject_constant)
    if not isinstance(envelope, dict) or set(envelope) != {
        "schema", "result_sha256", "result",
    } or envelope.get("schema") != EXPORT_SCHEMA:
        raise ValueError("Unsupported adaptive peak-search export schema.")
    result = _validated_result(envelope["result"])
    if envelope["result_sha256"] != sha256(_canonical(result)).hexdigest():
        raise ValueError("Adaptive peak-search export digest mismatch.")
    return result


def adaptive_peak_search_csv(payload: Mapping[str, Any]) -> bytes:
    result = _validated_result(payload)
    result_digest = sha256(_canonical(result)).hexdigest()
    stream = io.StringIO(newline="")
    fields = (
        "region_id", "choice_id", "family", "component_count", "shape_policy",
        "aicc", "delta_aicc", "bic", "fit_success", "center_definition",
        "origin", "latent_component_count", "warning_codes", "quantification",
        "stability", "initialization_stability", "background_sensitivity",
        "input_sha256", "evidence_sha256", "result_sha256",
        "policy_json",
    )
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    background = result.get("background_sensitivity", {})
    for model in result["models"]:
        row = {name: model.get(name) for name in fields}
        row.update(
            region_id=result["region_id"],
            input_sha256=result["input_sha256"],
            evidence_sha256=result["evidence_sha256"],
            result_sha256=result_digest,
            policy_json=_canonical(result["policy"]).decode("utf-8"),
            warning_codes="; ".join(model.get("warning_codes", ())),
            quantification=_canonical(model.get(
                "quantification", result.get("quantification", {}),
            )).decode("utf-8"),
            stability=_canonical(next((item for item in result.get("stability", {}).get("models", ())
                                       if item.get("choice_id") == model["choice_id"]), {})).decode("utf-8"),
            initialization_stability=_canonical(model.get("initialization_stability", {})).decode("utf-8"),
            background_sensitivity=_canonical({
                "status": background.get("status", "not_computed"),
                "reference_mode": background.get("reference_mode", "linear"),
                "modes_summary": background.get("modes_summary", []),
                "model": next((item for item in background.get("models", ())
                               if item.get("choice_id") == model["choice_id"]), None),
            }).decode("utf-8"),
        )
        writer.writerow(row)
    return stream.getvalue().encode("utf-8-sig")
