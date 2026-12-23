"""Verify the result and its source, model and ancillary evidence."""
from __future__ import annotations

from copy import deepcopy
from typing import Any, Mapping

import numpy as np

from .potential_response_bindings import _cancel, verify_potential_response_ancillary_bindings
from .potential_response_review import (
    POTENTIAL_RESPONSE_REVIEW_SCHEMA,
    verify_potential_response_source_current,
)
from .potential_response_types import PotentialResponseResult, PotentialResponseSettings


def validate_potential_response_result(
    result: PotentialResponseResult,
    settings: PotentialResponseSettings,
    *,
    n_replicates: int = 0,
    block_size: int = 8,
    seed: int | None = None,
    shared_across_voltages: bool = False,
    model_id: str | None = None,
    cancel_check: Any = None,
) -> PotentialResponseResult:
    """Attach an explicit optional bootstrap ledger to a detached result.

    ``n_replicates=0`` is the default and records that validation was not
    requested.  Positive replicates use the residual moving-block protocol;
    every returned payload retains the original fitting provenance and remains
    an observed-profile, conditional result.
    """
    if not isinstance(result, PotentialResponseResult):
        raise TypeError("result must be PotentialResponseResult")
    if not isinstance(settings, PotentialResponseSettings):
        raise TypeError("settings must be PotentialResponseSettings")
    if type(n_replicates) is not int or n_replicates < 0:
        raise ValueError("n_replicates must be a non-negative integer")
    if type(block_size) is not int or block_size < 1:
        raise ValueError("block_size must be a positive integer")
    if seed is not None and (type(seed) is not int or seed < 0):
        raise ValueError("seed must be a non-negative integer or None")
    if type(shared_across_voltages) is not bool:
        raise TypeError("shared_across_voltages must be boolean")
    if model_id is not None and (not isinstance(model_id, str) or not model_id.strip()):
        raise ValueError("model_id must be a non-empty string or None")
    _cancel(cancel_check)
    payload = result.to_payload()
    payload_settings = payload.get("settings")
    if not isinstance(payload_settings, Mapping):
        raise ValueError("Potential-response result is missing frozen settings")
    payload_settings_hash = payload.get("settings_sha256")
    if payload_settings_hash != settings.settings_hash:
        raise ValueError(
            "Potential-response validation settings do not match the fitted result"
        )
    provenance = payload.get("provenance", {})
    if not isinstance(provenance, Mapping):
        raise ValueError("Potential-response result is missing provenance")
    input_sha256 = provenance.get("input_sha256", payload.get("input_sha256"))
    if (
        not isinstance(input_sha256, str)
        or len(input_sha256) != 64
        or any(character not in "0123456789abcdef" for character in input_sha256)
    ):
        raise ValueError("Potential-response result is missing a valid input_sha256")
    bound = getattr(settings, "review_input_sha256", None)
    if bound is not None and bound != input_sha256:
        raise ValueError(
            "Potential-response validation input hash does not match settings"
        )
    audit = payload.get("audit", payload.get("input_audit"))
    source_review = (
        {
            "schema_version": POTENTIAL_RESPONSE_REVIEW_SCHEMA,
            "input_sha256": input_sha256,
            "source_review": audit,
        }
        if isinstance(audit, Mapping)
        else None
    )
    if source_review is not None:
        verify_potential_response_source_current(
            source_review, cancel_check=cancel_check
        )
    ancillary = payload.get(
        "ancillary_bindings", provenance.get("ancillary_bindings", ())
    )
    if ancillary:
        if not isinstance(ancillary, (tuple, list)):
            raise ValueError("Potential-response ancillary_bindings must be an array")
        verify_potential_response_ancillary_bindings(
            ancillary, cancel_check=cancel_check
        )

    groups = payload.get("groups", [])
    if model_id is not None and isinstance(groups, list):
        missing_model = [
            str(group.get("group_id", "unknown"))
            for group in groups
            if isinstance(group, Mapping)
            and (
                not isinstance(group.get("models"), Mapping)
                or model_id not in group.get("models", {})
            )
        ]
        if missing_model:
            raise ValueError(
                f"Bootstrap model {model_id!r} is unavailable in groups: {missing_model}"
            )
    configuration: dict[str, Any] = {
        "method": "moving_block_residual_bootstrap",
        "n_replicates": n_replicates,
        "block_size": block_size,
        "seed": seed,
        "shared_across_voltages": shared_across_voltages,
        "model_id": model_id,
        "input_sha256": input_sha256,
        "settings_sha256": settings.settings_hash,
        "quantity_scope": "conditional_observed_profile_descriptive_not_mechanism_identification",
        "reference_covariance_status": "not_propagated_point_estimate_only_unless_bootstrap",
    }
    if n_replicates == 0:
        ledger: dict[str, Any] = {
            "status": "not_requested",
            "reason": "n_replicates_zero",
            "n_requested": 0,
            "replicates": [],
            "input_sha256": input_sha256,
            "settings_sha256": settings.settings_hash,
        }
    else:
        if shared_across_voltages and isinstance(groups, list):
            # Shared residual blocks only make sense when the selected model
            # sees the same native coordinate grid at every voltage.
            for group in groups:
                if not isinstance(group, Mapping):
                    continue
                models = group.get("models", {})
                if not isinstance(models, Mapping) or not models:
                    continue
                selected = (
                    models.get(model_id)
                    if model_id is not None
                    else next(iter(models.values()))
                )
                selected_records = (
                    selected.get("records", []) if isinstance(selected, Mapping) else []
                )
                reference_x: np.ndarray | None = None
                reference_indices: np.ndarray | None = None
                for record in (
                    selected_records if isinstance(selected_records, list) else []
                ):
                    if not isinstance(record, Mapping):
                        continue
                    x = np.asarray(record.get("x", ()), dtype=float)
                    indices = np.asarray(record.get("native_indices", ()), dtype=int)
                    if reference_x is None or reference_indices is None:
                        reference_x, reference_indices = x, indices
                    elif (
                        x.shape != reference_x.shape
                        or not np.array_equal(x, reference_x)
                        or indices.shape != reference_indices.shape
                        or not np.array_equal(indices, reference_indices)
                    ):
                        raise ValueError(
                            "shared_across_voltages requires compatible native grids"
                        )
        from .potential_response_uncertainty import moving_block_bootstrap

        _cancel(cancel_check)
        ledger = moving_block_bootstrap(
            payload,
            settings,
            n_replicates=n_replicates,
            block_size=block_size,
            seed=seed,
            shared_across_voltages=shared_across_voltages,
            model_id=model_id,
            cancel_check=cancel_check,
        )
        if not isinstance(ledger, Mapping):
            raise TypeError("moving_block_bootstrap returned an invalid ledger")
        ledger = dict(ledger)
    configuration["seed"] = ledger.get("seed", seed)
    configuration["model_id"] = ledger.get("model_id", model_id)
    validation = {
        "schema_version": "sers-potential-response-validation/v1",
        "status": (
            "not_requested"
            if n_replicates == 0
            else str(ledger.get("status", "available"))
        ),
        "configuration": configuration,
        "input_sha256": input_sha256,
        "settings_sha256": settings.settings_hash,
        "bootstrap_ledger": deepcopy(dict(ledger)),
        "calibration_status": "observed_profile_uncalibrated",
        "reference_covariance_status": "not_propagated_point_estimate_only_unless_bootstrap",
        "interval_claim": "none",
    }
    payload["validation"] = validation
    if source_review is not None:
        verify_potential_response_source_current(
            source_review, cancel_check=cancel_check
        )
    _cancel(cancel_check)
    return PotentialResponseResult(payload)
